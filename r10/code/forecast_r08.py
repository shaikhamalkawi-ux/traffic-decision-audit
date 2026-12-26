"""Train-only recursive traffic forecasters; immutable chronological splits and exact defect propagation."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,json,math,warnings,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import pyarrow as pa,pyarrow.parquet as pq
P=Path(__file__).resolve().parents[1];O=P/'results';SEEDS=[7104,7211,7333,7457,7589]
def run(src):
 z=np.load(O/f'{src}_prepared.npz',allow_pickle=False);sp=z['speed'];vv=z['volume'];ids=z['ids'];dates=z['dates'];step=int(z['step']);tr=int(z['train']);ca=int(z['cal']);S=1440//step;N=len(ids);T=len(sp);nt=tr*S;H=60//step
 valid=np.isfinite(sp)&np.isfinite(vv)&(sp>0)&(vv>0);scale=np.nanquantile(sp[:nt],.9,axis=0);vmed=np.nanmedian(vv[:nt],axis=0);vs=np.nanquantile(np.log1p(vv[:nt]),.9,axis=0);assert np.all(scale>0)&np.all(vs>0)
 y=sp/scale;v=np.log1p(vv)/vs
 def fill(a):
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning);m=np.nanmedian(a[:nt].reshape(tr,S,N),axis=0);fallback=np.nanmedian(a[:nt],axis=0)
  m=np.where(np.isfinite(m),m,fallback)
  out=np.empty_like(a)
  for i in range(T):
   if i%S==0:last=m[0].copy();age=np.full(N,H+1)
   ok=np.isfinite(a[i]);age=np.where(ok,0,age+1);last=np.where(ok,a[i],last);out[i]=np.where(ok,a[i],np.where(age<=H,last,m[i%S]))
  return out,m
 x,mu=fill(y);vfill,vm=fill(v);idx={k:i for i,k in enumerate(ids)};E=json.loads((O/f'{src}_edges_retained.json').read_text())
 W=np.zeros((N,N))
 for e in E: W[idx[str(e['downstream'])],idx[str(e['upstream'])]]=1
 def norm(a):
  a=a.copy();n=a.sum(1);a[np.flatnonzero(n==0),np.flatnonzero(n==0)]=1;return csr_matrix(a/a.sum(1,keepdims=True))
 Ws={'directed':norm(W),'symmetric':norm(np.maximum(W,W.T)),'isolated':csr_matrix(np.eye(N))}
 def neigh(X,W):return W.dot(X.T).T
 ts=np.arange(2,nt);ts=ts[ts%S>=2]
 def fit_ref(w):
  near=neigh(x[:nt],w);t=ts;mm=mu[t%S];ok=valid[t];m=np.column_stack(((x[t-1]-mm)[ok],(near[t-1]-mm)[ok]));target=(y[t]-mm)[ok];Q=m.T@m/len(target);g=m.T@target/len(target);c=target@target/len(target)
  opt=minimize(lambda a:float(a@Q@a-2*a@g+c),[.7,.1],jac=lambda a:2*(Q@a-g),bounds=[(0,1),(0,1)],constraints=[{'type':'ineq','fun':lambda a:1-a.sum(),'jac':lambda a:-np.ones(2)}],method='SLSQP');a=np.clip(opt.x,0,1);a=a/max(1,a.sum());return float(a[0]),float(a[1]),float(1-a.sum())
 refs={k:fit_ref(w) for k,w in Ws.items()}
 def G(x,t,k,offset=True):
  a,b,c=refs[k];out=a*x+b*neigh(x,Ws[k]);return out+(c*mu[t%S] if offset else 0)
 # Origins sampled every 2 hours, first origin after at least one lag; no day boundary crossing.
 starts={p:np.concatenate([np.arange(d*S+1,(d+1)*S-H,120//step) for d in range(lo,hi)]) for p,lo,hi in [('calibration',tr,tr+ca),('test',tr+ca,len(dates))]}
 rpath={}
 for part,t in starts.items():
  for k in Ws:
   a=[x[t]]
   for j in range(1,H+1):a.append(G(a[-1],t+j,k))
   rpath[part,k]=a
 # Feature layout: current/prior speed, change, current/prior neighbors, training clock median, sin, cos; optionally frozen available count.
 def F(cur,prev,vc,vp,t,W,with_volume):
  a=[cur,prev,cur-prev,neigh(cur,W),neigh(prev,W),mu[t%S],np.broadcast_to(np.sin(2*np.pi*(t%S)/S)[:,None],cur.shape),np.broadcast_to(np.cos(2*np.pi*(t%S)/S)[:,None],cur.shape)]
  if with_volume:a.extend([vc,vp,neigh(vc,W)])
  return np.stack(a,axis=-1)
 qa={'source':src,'ids':N,'resolution':step,'train_days':tr,'calibration_days':ca,'test_days':len(dates)-tr-ca,'seed_list':SEEDS,'fits':[],'reference_parameters':refs,'max_identity_gap':0.,'max_bound_violation':0.,'eligible_rows':{},'query_rows':0,'train_target_end':dates[tr-1],'calibration_start':dates[tr],'test_start':dates[tr+ca],'count_input':'observed at issue interval close or causal carry/diurnal fill, frozen for recursive horizon; target never input','directed_scope':'dataset evidence tier in intake'}
 out=O/f'{src}_queries.parquet';wr=None
 def emit(fam,variant,seed,est,w,hasvol):
  nonlocal wr
  for part,t in starts.items():
   forecast=[x[t]];vc=vfill[t];vp=vfill[t-1]
   for j in range(1,H+1):
    if fam=='Persistence':p=forecast[-1]
    elif fam=='Diurnal':p=mu[(t+j)%S]
    else:
     cur=forecast[-1];prev=x[t-1] if j==1 else forecast[-2];f=F(cur,prev,vc,vp,t+j,w,hasvol);p=np.maximum(0,cur+est.predict(f.reshape(-1,f.shape[-1])).reshape(cur.shape))
    forecast.append(p)
   d=np.zeros_like(forecast[0]);bound=d.copy();data=[]
   for j in range(1,H+1):
    fut=t+j;dd=forecast[j]-G(forecast[j-1],fut,'directed');d=G(d,fut,'directed',False)+dd;bound=G(bound,fut,'directed',False)+abs(dd)
    err=forecast[j]-rpath[part,'directed'][j];qa['max_identity_gap']=max(qa['max_identity_gap'],float(np.max(abs(err-d))));qa['max_bound_violation']=max(qa['max_bound_violation'],float(np.max(abs(err)-bound)))
    h=j*step
    if h not in [15,30,60]:continue
    eligible=valid[fut];obs=y[fut];assert np.isfinite(obs[eligible]).all()
    issue_cls=np.where(np.isfinite(vv[t]),np.where(vv[t]>vmed,1,0),-1);target_cls=np.where(np.isfinite(vv[fut]),np.where(vv[fut]>vmed,1,0),-1)
    q=pd.DataFrame({'source':src,'partition':part,'family':fam,'variant':variant,'seed':seed,'horizon':h,'day':np.repeat(dates[t//S],N),'origin_slot':np.repeat(t%S,N),'target_slot':np.repeat(fut%S,N),'node':np.tile(ids,len(t)),'eligible':eligible.ravel(),'pred':forecast[j].ravel(),'truth':obs.ravel(),'ref_directed':rpath[part,'directed'][j].ravel(),'ref_symmetric':rpath[part,'symmetric'][j].ravel(),'ref_isolated':rpath[part,'isolated'][j].ravel(),'local_bound':bound.ravel(),'issue_stratum':issue_cls.ravel(),'target_stratum':target_cls.ravel()})
    data.append(q);qa['eligible_rows'][part]=qa['eligible_rows'].get(part,0)+int(eligible.sum());qa['query_rows']+=len(q)
   tab=pa.Table.from_pandas(pd.concat(data,ignore_index=True),preserve_index=False);wr=wr or pq.ParquetWriter(out,tab.schema,compression='zstd');wr.write_table(tab)
 for f in ['Persistence','Diurnal']:emit(f,'baseline',0,None,Ws['directed'],False)
 # Fixed experimental variants: directed speed-only vs directed count feature; HGB isolates neighbor feature under volume.
 for variant,g,hasvol,families in [('directed_speed','directed',False,['HGB','MLP']),('directed_volume','directed',True,['HGB','MLP']),('isolated_volume','isolated',True,['HGB'])]:
  w=Ws[g];f=F(x[ts-1],x[ts-2],vfill[ts-1],vfill[ts-2],ts,w,hasvol);target=(y[ts]-x[ts-1]);good=np.flatnonzero(valid[ts].ravel());f=f.reshape(-1,f.shape[-1]);target=target.ravel()
  for seed in SEEDS:
   rng=np.random.default_rng(seed);ii=rng.choice(good,min(30000,len(good)),replace=False);XX=f[ii];YY=target[ii]
   for fam in families:
    est=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=23,learning_rate=.08,l2_regularization=.1,early_stopping=False,random_state=seed) if fam=='HGB' else MLPRegressor(hidden_layer_sizes=(32,32),activation='tanh',batch_size=512,learning_rate_init=.002,alpha=1e-5,max_iter=30,tol=1e-7,n_iter_no_change=8,random_state=seed)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore',ConvergenceWarning);est.fit(XX,YY)
    qa['fits'].append({'family':fam,'variant':variant,'seed':seed,'training_n':len(ii),'iterations':int(est.n_iter_)})
    emit(fam,variant,seed,est,w,hasvol);print(src,fam,variant,seed,'fit',flush=True)
  del f,target
 wr.close();assert qa['max_identity_gap']<1e-10 and qa['max_bound_violation']<1e-10
 (O/f'{src}_forecast_qa.json').write_text(json.dumps(qa,indent=2));print(src,'DONE',qa['query_rows'],qa['eligible_rows'],qa['max_identity_gap'],flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
