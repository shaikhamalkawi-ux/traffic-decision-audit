"""Inductive corridor/borough holdout with identical target zones for graph-off ablation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from run_r06 import *
from itertools import product
def graph(coords,ids):
 ll=np.radians(coords);d=ll[:,None,:]-ll[None,:,:];dist=np.sin(d[:,:,0]/2)**2+np.cos(ll[:,None,0])*np.cos(ll[None,:,0])*np.sin(d[:,:,1]/2)**2;np.fill_diagonal(dist,np.inf);n=len(ids);a=np.zeros((n,n))
 for i in range(n):a[i,np.lexsort((ids,dist[i]))[:min(4,n-1)]]=1
 a=np.maximum(a,a.T);W=a/a.sum(1,keepdims=True);z=a>0;np.fill_diagonal(z,True);Z=z/z.sum(1,keepdims=True);return W,Z,z
def transfer(source):
 raw,ids,coords,days,step,tr,ca,excluded,meta=load_uk() if source=='uk' else load_nyc();S=1440//step;H=60//step;nt=tr*S
 if source=='uk':
  m=json.loads((P/'R06_data/webtris_manifest.json').read_text());reg={a['site']['Id']:a['site']['Name'].split('/')[0] for a in m['reports']};origin='M602';held='M60'
 else:reg=meta['regions'];origin='Manhattan';held='Bronx'
 val=np.isfinite(raw)&(raw>0);src=np.array([reg[i]==origin for i in ids])&(val[:nt].mean(0)>=.80);dst=np.array([reg[i]==held for i in ids]);assert not (src&dst).any() and src.sum()>=5 and dst.sum()>=5
 # Source-region pooled q90 and time profile. Never use held-region data for fitting or normalization.
 scale=float(np.nanquantile(np.where(val[:nt,src],raw[:nt,src],np.nan),.90));base=raw[:,src]/scale;v=val[:,src];mu0=np.nanmedian(np.where(v[:nt],base[:nt],np.nan).reshape(tr,S,-1),axis=(0,2));assert np.isfinite(mu0).all()
 def sub(mask):
  v=val[:,mask];y=raw[:,mask]/scale;n=int(mask.sum());mu=np.broadcast_to(mu0[:,None],(S,n));x=np.empty_like(y)
  for i in range(len(y)):
   if i%S==0:last=mu[0].copy();age=np.full(n,H+1)
   age=np.where(v[i],0,age+1);last=np.where(v[i],y[i],last);x[i]=np.where(v[i],y[i],np.where(age<=H,last,mu[i%S]))
  W,Z,z=graph(coords[mask],ids[mask]);return v,y,mu,x,W,Z,z,ids[mask]
 train=sub(src);test=sub(dst);out=[];qa=[]
 for variant in ['graph','no_graph']:
  v,y,mu,x,W,Z,z,si=train; n=len(si);W=W if variant=='graph' else np.eye(n)
  tt=np.arange(nt);tt=tt[tt%S>=2];ok=v[tt];mu_t=mu[tt%S]
  X=np.column_stack([(x[tt-1]-mu_t)[ok],((x[tt-1]@W.T)-mu_t)[ok]]);Y=(y[tt]-mu_t)[ok]
  if variant=='graph':
   opt=minimize(lambda a:np.mean((X@a-Y)**2),[.6,.1],jac=lambda a:2*X.T@(X@a-Y)/len(Y),bounds=((0,1),(0,1)),constraints=[{'type':'ineq','fun':lambda a:1-a.sum()}],method='SLSQP');assert opt.success;a,b=np.clip(opt.x,0,1);a,b=(a,b) if a+b<=1 else np.array([a,b])/(a+b)
  else:a=float(np.clip(np.dot(X[:,0],Y)/np.dot(X[:,0],X[:,0]),0,1));b=0.
  def feats(cur,prev,W,mu,t):
   si=np.broadcast_to(np.sin(2*np.pi*(t%S)/S)[:,None],cur.shape);co=np.broadcast_to(np.cos(2*np.pi*(t%S)/S)[:,None],cur.shape)
   return np.stack([cur,prev,cur-prev,cur@W.T,prev@W.T,mu[t%S],si,co],axis=2).reshape(-1,8)
  Xall=feats(x[tt-1],x[tt-2],W,mu,tt);Yall=(y[tt]-x[tt-1]).ravel();idx=np.flatnonzero(ok.ravel());models=[('Persistence',0,None),('Graph reference',0,None)]
  for seed in SEEDS:
   rng=np.random.default_rng(seed);ii=rng.choice(idx,min(40000,len(idx)),replace=False)
   for family,model in [('MLP',MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='adam',batch_size=512,learning_rate_init=.002,max_iter=45,tol=1e-7,n_iter_no_change=10,random_state=seed)),('Histogram GBDT',HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.08,l2_regularization=.1,early_stopping=False,random_state=seed))]:
    with warnings.catch_warnings():warnings.simplefilter('ignore',ConvergenceWarning);model.fit(Xall[ii],Yall[ii])
    models.append((family,seed,model))
  print(source,variant,'fit',a,b,len(models),flush=True)
  sc=source+'_transfer_'+variant;tab=[]
  for part,dat,lo,hi in [('calibration',train,tr,ca),('test',test,ca,len(days))]:
   v,y,mu,x,W,Z,z,nodes=dat;n=len(nodes);W=W if variant=='graph' else np.eye(n);A=a*np.eye(n)+b*W
   starts=np.concatenate([np.arange(d*S+1+(180//step if d==lo else 0),(d+1)*S-H,180//step) for d in range(lo,hi)])
   ref=np.empty((len(starts),H+1,n));ref[:,0]=x[starts]
   for j in range(1,H+1):ref[:,j]=ref[:,j-1]@A.T+(1-a-b)*mu[(starts+j)%S]
   for m,seed,est in models:
    pred=ref.copy() if m=='Graph reference' else np.empty_like(ref);pred[:,0]=x[starts]
    if m!='Graph reference':
     for j in range(1,H+1):
      cur=pred[:,j-1];prev=x[starts-1] if j==1 else pred[:,j-2];pred[:,j]=cur if est is None else np.maximum(0,cur+est.predict(feats(cur,prev,W,mu,starts+j)).reshape(cur.shape))
    for hmin in HORIZONS:
     h=hmin//step;future=starts+h;ok=v[future].astype(int)@z.T==z.sum(1);yt=np.where(v[future],y[future],0)@Z.T;pt=pred[:,h]@Z.T;rt=ref[:,h]@Z.T;tab.append(pd.DataFrame({'source':sc,'partition':part,'model':m,'seed':seed,'horizon':hmin,'day':np.repeat(starts//S,n),'origin':np.repeat(starts,n),'zone':np.tile(nodes,len(starts)),'eligible':ok.ravel(),'pred':pt.ravel(),'ref':rt.ravel(),'truth':np.where(ok,yt,np.nan).ravel()}))
  df=pd.concat(tab,ignore_index=True);df.to_parquet(E/f'r06_{sc}_queries.parquet',index=False,compression='zstd')
  rec={'source':sc,'source_region':origin,'held_region':held,'source_sites':ids[src].tolist(),'held_sites':ids[dst].tolist(),'source_scale':scale,'alpha':float(a),'beta':float(b),'partition':df.groupby('partition').eligible.agg(['size','sum']).to_dict('index'),'held_region_used_in_fit_calibration':False,'target_zones_identical_graph_off':True,'seeds':SEEDS};qa.append(rec);print(rec,flush=True)
 (E/f'r06_{source}_transfer_qa.json').write_text(json.dumps(qa,indent=2))
if __name__=='__main__':
 import sys
 for city in sys.argv[1:] or ['uk']:transfer(city)
