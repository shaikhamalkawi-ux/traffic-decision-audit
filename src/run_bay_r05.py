"""R05 independent PEMS-BAY measurements, verified original DCRNN release.
All 180 complete days, chronological 108/36/36; one incomplete day excluded.
Uniform three-hour forecast origins, no midnight/gap crossing. No raw data published.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import hashlib,json,warnings
import h5py,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from run_field_experiment import forecasts, MODELS,HORIZONS,EPS
P=Path(__file__).resolve().parents[1];D=P/'R05_data';E=P/'evidence'; E.mkdir(exist_ok=True)
H5='65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f'
LOC_BLOB='b3e2471001f719e805ed4bae8d5d5e6262a1006a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D/'pems-bay.h5')==H5
b=(D/'graph_sensor_locations_bay.csv').read_bytes()
assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==LOC_BLOB
with h5py.File(D/'pems-bay.h5','r') as f:
    g=f['speed']; ids=g['axis0'][:]; assert np.array_equal(ids,g['block0_items'][:])
    t=pd.to_datetime(g['axis1'][:],unit='ns');raw=g['block0_values'][:]
assert raw.shape==(52116,325) and len(ids)==325 and len(np.unique(ids))==325 and t.is_monotonic_increasing and t.is_unique
loc=pd.read_csv(D/'graph_sensor_locations_bay.csv',header=None,names=['id','lat','lon']).set_index('id')
assert loc.index.is_unique and set(ids)==set(loc.index)
loc=loc.loc[ids]
S=288; H=12
# Read only numeric arrays using h5py, no pickle deserialization.
days=[]; day_arrays=[]; excluded=[]
for date in t.normalize().unique():
    mask=t.normalize()==date; ti=t[mask]
    expect=pd.date_range(date,periods=S,freq='5min')
    if not ti.equals(expect): excluded.append(dict(date=str(date.date()),rows=int(mask.sum())));continue
    days.append(str(date.date()));day_arrays.append(raw[mask])
raw=np.concatenate(day_arrays);del day_arrays
assert len(days)==180 and len(excluded)==1
ntd=108; ncd=144; nt=ntd*S; nc=ncd*S
valid=np.isfinite(raw)&(raw>0);keep=valid[:nt].mean(0)>=.8
ids=ids[keep]; raw=raw[:,keep]; v=valid[:,keep];n=len(ids);del valid
scale=np.nanquantile(np.where(v[:nt],raw[:nt],np.nan),.90,axis=0);assert np.all(scale>0)
y=raw/scale;del raw
# Coordinate-derived graph (not a claimed road connectivity graph); stable ties by sensor ID.
ll=np.radians(loc.loc[ids,['lat','lon']].to_numpy())
dlat=ll[:,None,0]-ll[None,:,0];dlon=ll[:,None,1]-ll[None,:,1]
dist=np.sin(dlat/2)**2+np.cos(ll[:,None,0])*np.cos(ll[None,:,0])*np.sin(dlon/2)**2
np.fill_diagonal(dist,np.inf);adj=np.zeros((n,n))
for i in range(n):
    near=np.lexsort((ids,dist[i]))[:4];adj[i,near]=1
adj=np.maximum(adj,adj.T);W=adj/adj.sum(1,keepdims=True);zones=adj>0;np.fill_diagonal(zones,True);Z=zones/zones.sum(1,keepdims=True)
mu=np.nanmedian(np.where(v[:nt],y[:nt],np.nan).reshape(ntd,S,n),axis=0)
fallback=np.nanmedian(np.where(v[:nt],y[:nt],np.nan),axis=0);mu=np.where(np.isfinite(mu),mu,fallback)
assert np.isfinite(mu).all()
x=np.empty_like(y)
for i in range(len(y)):
    if i%S==0:last=mu[0].copy();age=np.full(n,13)
    age=np.where(v[i],0,age+1);last=np.where(v[i],y[i],last)
    x[i]=np.where(v[i],y[i],np.where(age<=12,last,mu[i%S]))
assert np.isfinite(x).all() and (x>=0).all()
# Exact sufficient statistics over all positive training targets (no cross-day edges).
nbr=(csr_matrix(W)@x[:nt].T).T
tt=np.arange(nt);tt=tt[tt%S>=2]
Q=np.zeros((2,2));g=np.zeros(2);yy=0.;num=0
for batch in np.array_split(tt,24):
    mm=mu[batch%S]; ok=v[batch];a=(x[batch-1]-mm)[ok];b=(nbr[batch-1]-mm)[ok];z=(y[batch]-mm)[ok]
    A0=np.column_stack([a,b]); Q+=A0.T@A0;g+=A0.T@z;yy+=z@z;num+=len(z)
Q/=num;g/=num;yy/=num
res=minimize(lambda w:float(w@Q@w-2*g@w+yy),[.6,.1],jac=lambda w:2*(Q@w-g),bounds=((0,1),(0,1)),constraints=[dict(type='ineq',fun=lambda w:1-w.sum(),jac=lambda w:-np.ones(2))],method='SLSQP',options=dict(ftol=1e-13,maxiter=100))
assert res.success and np.min(res.x)>=-EPS and res.x.sum()<=1+EPS
alpha,beta=np.clip(res.x,0,1)
if alpha+beta>1:alpha,beta=np.array([alpha,beta])/(alpha+beta)
A=alpha*np.eye(n)+beta*W
# Seeded 90k uniform sample of positive training targets, equivalent feature family to R04.
rng=np.random.default_rng(7104); ok=np.flatnonzero(v[tt].ravel()); sample=rng.choice(ok,min(90000,len(ok)),replace=False);ts=tt[sample//n];js=sample%n
features=np.column_stack([x[ts-1,js],x[ts-2,js],x[ts-1,js]-x[ts-2,js],nbr[ts-1,js],nbr[ts-2,js],mu[ts%S,js],np.sin(2*np.pi*(ts%S)/S),np.cos(2*np.pi*(ts%S)/S)])
target=y[ts,js]-x[ts-1,js];del nbr
mlp=MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='adam',alpha=1e-5,batch_size=512,learning_rate_init=.002,max_iter=65,tol=1e-7,n_iter_no_change=10,random_state=7104)
with warnings.catch_warnings(): warnings.simplefilter('ignore',ConvergenceWarning);mlp.fit(features,target)
print('FIT',n,num,len(sample),alpha,beta,mlp.n_iter_,flush=True)
np.savez_compressed(E/'r05_bay_model.npz',A=A,W=W,Z=Z,mu=mu,ids=ids,scale=scale,**{f'W{i}':val for i,val in enumerate(mlp.coefs_)},**{f'b{i}':val for i,val in enumerate(mlp.intercepts_)})
weights=[Z]
for j in range(1,H): weights.append(weights[-1]@A)
def partition(part,lo,hi):
    # Data already grouped into complete days. Origins fixed 00:05,03:05,...21:05.
    starts=np.concatenate([np.arange(d*S+1,(d+1)*S-H,36) for d in range(lo,hi)])
    assert np.all(starts//S==(starts+H)//S) and np.all(starts//S==(starts-1)//S)
    ps=forecasts(x,mu,W,A,alpha,beta,mlp,starts,H,S); z=ps['Graph reference']; rows=[]
    identity=0.;bound=0.;tri=0.
    for m,p in ps.items():
        assert np.isfinite(p).all()
        defects=np.stack([p[:,j]-p[:,j-1]@A.T-(1-alpha-beta)*mu[(starts+j)%S] for j in range(1,H+1)],axis=1)
        for hmin in HORIZONS:
            h=hmin//5; future=starts+h; yq=y[future]@Z.T; pq=p[:,h]@Z.T; rq=z[:,h]@Z.T
            observed=v[future].astype(int)@zones.T==zones.sum(1)
            L=np.zeros_like(pq);G=np.zeros(len(starts));D0=np.zeros_like(pq)
            for j in range(1,h+1):
                df=defects[:,j-1];w=weights[h-j];L+=np.abs(df)@w.T;D0+=df@w.T;G+=(alpha+beta)**(h-j)*np.abs(df).max(1)
            G=np.broadcast_to(G[:,None],pq.shape)
            gap=np.max(np.abs(pq-rq-D0)); identity=max(identity,float(gap));bound=max(bound,float(np.max(np.abs(pq-rq)-L)),float(np.max(L-G)))
            assert gap<=EPS and (np.abs(pq-rq)<=L+EPS).all() and (L<=G+EPS).all()
            tri=max(tri,float(np.max((np.abs(pq-yq)-L-np.abs(rq-yq))[observed])))
            assert tri<=EPS
            tb=pd.DataFrame(dict(city='bay',partition=part,model=m,horizon_min=hmin,day=np.repeat(starts//S+1,n),origin=np.repeat(starts,n),zone=np.tile(ids,len(starts)),observed=observed.ravel(),prediction=pq.ravel(),reference=rq.ravel(),truth=yq.ravel(),local_bound=L.ravel(),global_bound=G.ravel(),signed_defect=D0.ravel()))
            tb.loc[~tb.observed,'truth']=np.nan;rows.append(tb)
    t=pd.concat(rows,ignore_index=True)
    print(part,len(t),int(t.observed.sum()),identity,flush=True)
    return t,dict(origins=len(starts),attempted=len(t),eligible=int(t.observed.sum()),identity_max_gap=identity,max_bound_violation=bound,max_triangle_violation=tri)
cal,cqa=partition('calibration',ntd,ncd);test,tqa=partition('test',ncd,len(days))
pd.concat([cal,test],ignore_index=True).to_parquet(E/'r05_bay_queries.parquet',index=False,compression='zstd')
qa=dict(source='PEMS-BAY official DCRNN',shape=[52116,325],time_first=str(t[0]),time_last=str(t[-1]),complete_days=len(days),excluded=excluded,split_days=[108,36,36],train_dates=[days[0],days[ntd-1]],cal_dates=[days[ntd],days[ncd-1]],test_dates=[days[ncd],days[-1]],retained_nodes=n,edges=int(adj.sum()/2),zone_size=[int(zones.sum(1).min()),float(np.median(zones.sum(1))),int(zones.sum(1).max())],source_sha256=H5,locations_git_blob=LOC_BLOB,locations_sha256=sha(D/'graph_sensor_locations_bay.csv'),reference_training_targets=num,neural_training_targets=len(sample),neural_iterations=mlp.n_iter_,alpha=float(alpha),beta=float(beta),calibration=cqa,test=tqa,zero_defect_reference_wrong=int(((test.model=='Graph reference')&test.observed&((test.prediction<=.7)!=(test.truth<=.7))).sum()),graph='four nearest coordinate stations per row, symmetric union; geographic proximity, not road connectivity',stride_minutes=180)
(E/'r05_bay_qa.json').write_text(json.dumps(qa,indent=2)+'\n');print(json.dumps(qa,indent=2),flush=True)
