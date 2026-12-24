"""External SD7(M) benchmark, day-blocked rollout; reuse R03 forecasting and audit functions.
No input bytes are published by this project; download the original release.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import hashlib,json,warnings
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from run_field_experiment import forecasts,feats,calibrate,evaluate,MODELS,HORIZONS,QUANTILES,EPS
P=Path(__file__).resolve().parents[1];D=P/'data';E=P/'evidence'; E.mkdir(exist_ok=True)
FILES={'PeMSD7_V_228.csv':'9731c9874a05b5ca88f482062760efb0cbf38816721969a072907fe381d6adb7','PeMSD7_W_228.csv':'c558c602b7937fb3ecb3835938fe8f61a34efa4c51e0ae3f61ed93ecc680060e'}
S=288;days=44;nt=24*S;nc=34*S;seed=7103; city='pems'; H=12
def checked(name):
    path=D/name; assert hashlib.sha256(path.read_bytes()).hexdigest()==FILES[name]
    return pd.read_csv(path,header=None).to_numpy(float)
raw=checked('PeMSD7_V_228.csv'); dist=checked('PeMSD7_W_228.csv')
assert raw.shape==(days*S,228) and dist.shape==(228,228)
assert np.all(np.isfinite(raw)) and np.isfinite(dist).all() and (dist>=0).all()
valid=(raw>0); keep=valid[:nt].mean(0)>=.80; nodes=np.flatnonzero(keep)
v=valid[:,keep]; raw=raw[:,keep]
s=np.nanquantile(np.where(v[:nt], raw[:nt], np.nan),.90,axis=0,method='linear'); assert np.all(s>0)
y=raw/s; n=len(s)
# Four closest distinct retained stations per row; stable ID tie break; union to symmetrize.
d=dist[np.ix_(keep,keep)].copy();np.fill_diagonal(d,np.inf)
a=np.zeros((n,n))
for i in range(n):
    j=np.argsort(d[i],kind='stable')[:4];a[i,j]=1
a=np.maximum(a,a.T); W=a/a.sum(1,keepdims=True); zones=a>0;np.fill_diagonal(zones,True);Z=zones/zones.sum(1,keepdims=True)
mus=np.nanmedian(np.where(v[:nt],y[:nt],np.nan).reshape(24,S,n),axis=0)
fallback=np.nanmedian(np.where(v[:nt],y[:nt],np.nan),axis=0); mus=np.where(np.isfinite(mus),mus,fallback)
x=np.empty_like(y)
for t in range(len(y)):
    # Published file contains weekdays only; reset on EVERY day boundary.
    if t%S==0:last=mus[0].copy();age=np.full(n,13)
    age=np.where(v[t],0,age+1);last=np.where(v[t],y[t],last)
    x[t]=np.where(v[t],y[t],np.where(age<=12,last,mus[t%S]))
assert np.isfinite(x).all()
# Fit transitions strictly within a weekday. No overnight/weekend join.
t=np.arange(nt);t=t[t%S>=2];X=x[t-1]; nbr=X@W.T; mu=mus[t%S];ok=v[t]
p=np.column_stack(((X-mu)[ok],(nbr-mu)[ok])); r=(y[t]-mu)[ok]
def obj(w):return np.mean((p@w-r)**2)
def jac(w):return 2*p.T@(p@w-r)/len(r)
res=minimize(obj,[.6,.1],jac=jac,bounds=((0,1),(0,1)),constraints=[dict(type='ineq',fun=lambda w:1-w.sum(),jac=lambda w:np.array([-1.,-1.]))],method='SLSQP',options=dict(ftol=1e-13,maxiter=100))
assert res.success and np.min(res.x)>=-EPS and res.x.sum()<=1+EPS
alpha,beta=np.clip(res.x,0,1)
if alpha+beta>1:alpha,beta=np.array([alpha,beta])/(alpha+beta)
A=alpha*np.eye(n)+beta*W
# Same feature family/training cap/seeded local neural architecture as R03.
X=feats(x[t-1],x[t-2],W,mu,t,S); Y=(y[t]-x[t-1]).ravel();ids=np.flatnonzero(ok.ravel()); rng=np.random.default_rng(seed)
if len(ids)>90000:ids=rng.choice(ids,90000,replace=False)
mlp=MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='adam',alpha=1e-5,batch_size=512,learning_rate_init=.002,max_iter=65,tol=1e-7,n_iter_no_change=10,random_state=seed)
with warnings.catch_warnings():warnings.simplefilter('ignore',ConvergenceWarning);mlp.fit(X[ids],Y[ids])
np.savez_compressed(E/'pems_field_model.npz',A=A,W=W,Z=Z,mus=mus,nodes=nodes,scale=s,**{f'W{i}':val for i,val in enumerate(mlp.coefs_)},**{f'b{i}':val for i,val in enumerate(mlp.intercepts_)})
def partition(part,lo,hi):
    starts=np.concatenate([np.arange(d*S+1,(d+1)*S-H,H) for d in range(lo,hi)])
    assert np.all((starts+H)//S==starts//S) and np.all((starts-1)//S==starts//S)
    pred=forecasts(x,mus,W,A,alpha,beta,mlp,starts,H,S);z=pred['Graph reference']
    weights=[Z]
    for j in range(1,H):weights.append(weights[-1]@A)
    rows=[]; gap=0.; viol=-np.inf; triangle=-np.inf; split_gap=0.
    for model, p in pred.items():
        defects=np.stack([p[:,j]-p[:,j-1]@A.T-(1-alpha-beta)*mus[(starts+j)%S] for j in range(1,H+1)],axis=1)
        for minute in HORIZONS:
            h=minute//5;t=starts+h;truth=y[t]@Z.T;pr=p[:,h]@Z.T;ref=z[:,h]@Z.T
            obs=v[t].astype(int)@zones.T==zones.sum(1); init=v[starts].astype(int)@zones.T==zones.sum(1)
            plus=np.zeros_like(pr);minus=np.zeros_like(pr);glob=np.zeros(len(starts));signed=np.zeros_like(pr)
            for j in range(1,h+1):
                w=weights[h-j]; df=defects[:,j-1];plus+=np.maximum(df,0)@w.T;minus+=np.maximum(-df,0)@w.T;signed+=df@w.T;glob+=(alpha+beta)**(h-j)*np.abs(df).max(1)
            local=plus+minus;glob=np.broadcast_to(glob[:,None],pr.shape);mismatch=abs(ref-truth);err=abs(pr-truth)
            gap=max(gap,float(np.max(abs((pr-ref)-signed))));split_gap=max(split_gap,float(np.max(abs(signed-plus+minus))))
            viol=max(viol,float(np.max(abs(pr-ref)-local)));triangle=max(triangle,float(np.max((err-local-mismatch)[obs])))
            assert np.all(abs(pr-ref)<=local+EPS) and np.all(local<=glob+EPS) and np.all(err[obs]<=local[obs]+mismatch[obs]+EPS)
            tab=pd.DataFrame(dict(city=city,partition=part,model=model,horizon_min=minute,origin=np.repeat(starts,n),day=np.repeat(starts//S+1,n),zone=np.tile(nodes,len(starts)),zone_size=np.tile(zones.sum(1),len(starts)),initial_zone_complete=init.ravel(),observed=obs.ravel(),prediction=pr.ravel(),reference=ref.ravel(),truth=truth.ravel(),local_bound=local.ravel(),global_bound=glob.ravel(),observed_model_mismatch=mismatch.ravel(),field_error=err.ravel(),model_disagreement=abs(pr-ref).ravel(),signed_defect=signed.ravel(),positive_defect=plus.ravel(),negative_defect=minus.ravel()))
            tab.loc[~tab.observed,['truth','observed_model_mismatch','field_error']]=np.nan
            rows.append(tab)
    return pd.concat(rows,ignore_index=True),dict(origin_count=len(starts),signed_identity_max_gap=gap,signed_split_max_gap=split_gap,max_bound_violation=viol,max_observed_triangle_violation=triangle)
cal,cqa=partition('calibration',24,34);test,tqa=partition('test',34,44)
ca=calibrate(cal); me,day=evaluate(test,ca)
# Actual per-query evidence retains origin/day and sign split; publish aggregates only.
pd.concat([cal,test],ignore_index=True).to_csv(E/'pems_queries.csv.gz',index=False,compression={'method':'gzip','mtime':0})
ca.to_csv(E/'pems_calibration.csv',index=False);me.to_csv(E/'pems_metrics.csv',index=False);day.to_csv(E/'pems_daily.csv',index=False)
r=test[(test.model=='Graph reference')&test.observed];bad=r[(r.prediction<=.7)!=(r.truth<=.7)]
bad.head(2).to_csv(E/'pems_counterexamples.csv',index=False)
qa=dict(source='PeMSD7(M)',shape=[12672,228],source_weekdays=44,source_positive_share=float(valid.mean()),retained_nodes=n,split_days=[24,10,10],sampling_min=5,graph='four nearest distinct stations, symmetric union',edges=int(a.sum()/2),median_zone_size=float(np.median(zones.sum(1))),min_zone_size=int(zones.sum(1).min()),max_zone_size=int(zones.sum(1).max()),alpha=float(alpha),beta=float(beta),neural_fit_rows=len(ids),neural_iterations=int(mlp.n_iter_),calibration=cqa,test=tqa,test_attempted=len(test),test_eligible=int(test.observed.sum()),zero_defect_wrong=len(bad),reference_eligible=len(r),source_sha256=FILES,no_cross_day=True)
(E/'pems_qa.json').write_text(json.dumps(qa,indent=2)+'\n');print(json.dumps(qa,indent=2),flush=True)
