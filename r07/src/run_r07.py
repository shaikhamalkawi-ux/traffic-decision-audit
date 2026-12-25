"""New R07 data only. Fixed late temporal test, Chicago external measurement. No R06 Bay/UK refit."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import pandas as pd,numpy as np,json,glob,math,time
from pathlib import Path
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from joblib import dump
import warnings,sys
P=Path(__file__).resolve().parents[1];E=P/'results';E.mkdir(exist_ok=True)
SEEDS=[7104,7211,7333,7457,7589];TAU=.7
def capday(df,dates,step,ids,valid):
 a=df.copy();a['stamp']=pd.to_datetime(a['time'],format='mixed').dt.floor(f'{step}min');a['value']=pd.to_numeric(a.speed,errors='coerce').where(valid)
 a['id']=a['id'].astype(str);pv=a.groupby(['stamp','id']).value.median().unstack('id');full=pd.date_range(dates[0],dates[-1]+pd.Timedelta(days=1),freq=f'{step}min',inclusive='left');pv=pv.reindex(index=full,columns=ids)
 return pv.loc[pv.index.normalize().isin(dates)].to_numpy()
def load_nyc():
 g=json.loads((E/'nyc_geometry.json').read_text());ids=list(g);coords=np.array([np.median(g[k]['latlon'],axis=0) for k in ids]);region=[g[k]['borough'] for k in ids]
 a=pd.read_parquet(P/'early_nyc.parquet').rename(columns={'link_id':'id','data_as_of':'time'})
 f=pd.concat([pd.read_csv(k,dtype={'link_id':str}) for k in sorted((P/'fresh').glob('nyc_*csv'))],ignore_index=True).rename(columns={'link_id':'id','data_as_of':'time'})
 for x in [a,f]:x['speed']=pd.to_numeric(x.speed,errors='coerce');x['travel_time']=pd.to_numeric(x.travel_time,errors='coerce')
 da=pd.date_range('2024-01-01','2024-04-30');da=da[da!=pd.Timestamp('2024-03-10')];df=pd.date_range('2024-05-01','2024-08-31')
 vals=np.vstack([capday(a,da,5,ids,(a.speed>0)&(a.travel_time>0)),capday(f,df,5,ids,(f.speed>0)&(f.travel_time>0))]);dates=da.append(df)
 return vals,ids,coords,region,dates,5,72,96,120,{'early_rows':len(a),'fresh_rows':len(f),'early_days':len(da),'fresh_days':len(df),'resolution':5}
def load_chicago():
 g=json.loads((P/'fresh/chicago_selected.json').read_text());ids=[r['segment_id'] for r in g];coords=np.array([[(float(r['start_latitude'])+float(r['end_latitude']))/2,(float(r['start_longitude'])+float(r['end_longitude']))/2] for r in g]);region=[r['street'] for r in g]
 a=pd.concat([pd.read_csv(P/'fresh'/f'chicago_{i}.csv',dtype={'segment_id':str}) for i in ids],ignore_index=True).rename(columns={'segment_id':'id'})
 a['speed']=pd.to_numeric(a.speed,errors='coerce');v=(a.speed>0)&(a.bus_count>0)&(a.message_count>0);dates=pd.date_range('2024-06-12','2024-08-31');raw=capday(a,dates,10,ids,v);n=len(dates)
 return raw,ids,coords,region,dates,10,int(.6*n),int(.8*n),n,{'raw_rows':len(a),'selected_streets':sorted(set(region)),'resolution':10,'negative_or_missing_excluded':int((~v).sum())}
def graph(coords):
 ll=np.radians(coords);diff=ll[:,None,:]-ll[None,:,:];dist=np.sin(diff[:,:,0]/2)**2+np.cos(ll[:,None,0])*np.cos(ll[None,:,0])*np.sin(diff[:,:,1]/2)**2;np.fill_diagonal(dist,np.inf);n=len(coords);adj=np.zeros((n,n))
 for i in range(n):adj[i,np.argsort(dist[i],kind='stable')[:min(4,n-1)]]=1
 adj=np.maximum(adj,adj.T);return adj/np.maximum(adj.sum(1,keepdims=True),1)
def run(source,data,ablate=True):
 raw,ids,coords,regions,dates,step,tr,ca,old_end,meta=data;S=1440//step;H=60//step;nt=tr*S
 valid=np.isfinite(raw)&(raw>0);avail=valid[:nt].mean(0);keep=avail>=.6;ids=np.array(ids);regions=np.array(regions);drop=ids[~keep].tolist();availability=dict(zip(ids.tolist(),[float(x) for x in avail]));ids=ids[keep];coords=coords[keep];regions=regions[keep];y=raw[:,keep];v=valid[:,keep];n=len(ids);assert n>=4
 scale=np.nanquantile(y[:nt],.9,axis=0);assert np.all(scale>0);y=y/scale
 mu=np.nanmedian(y[:nt].reshape(tr,S,n),axis=0);fallback=np.nanmedian(y[:nt],axis=0);mu=np.where(np.isfinite(mu),mu,fallback)
 x=np.empty_like(y)
 for i in range(len(y)):
  if i%S==0:last=mu[0].copy();age=np.full(n,H+1)
  age=np.where(v[i],0,age+1);last=np.where(v[i],y[i],last);x[i]=np.where(v[i],y[i],np.where(age<=H,last,mu[i%S]))
 W=graph(coords);I=np.eye(n);refW={'distance':W,'isolated':I} if ablate else {'distance':W}
 # Strict LION gate: no directed graph admitted unless minimum support verified. No false topology claim.
 if source=='nyc':
  f=E/'lion_mapmatch.json'
  if f.exists():
   g=json.loads(f.read_text())
   if g['passes']>=8 and len(g['edges_candidate'])>=3:
    # additional manual confirmation required; do not use here automatically
    print('candidate topology still requires directional confirmation',flush=True)
 def ref_fit(W):
  nr=x[:nt]@W.T;tt=np.arange(nt);tt=tt[tt%S>=2];mm=mu[tt%S];ok=v[tt];M=np.column_stack([(x[tt-1]-mm)[ok],(nr[tt-1]-mm)[ok]]);z=(y[tt]-mm)[ok]
  Q=M.T@M/len(z);g=M.T@z/len(z);c=z@z/len(z)
  opt=minimize(lambda a:float(a@Q@a-2*g@a+c),[.6,.1],jac=lambda a:2*(Q@a-g),bounds=((0,1),(0,1)),constraints=[{'type':'ineq','fun':lambda a:1-a.sum(),'jac':lambda a:-np.ones(2)}],method='SLSQP');a,b=np.clip(opt.x,0,1);a,b=(a,b) if a+b<=1 else np.array([a,b])/(a+b);return a*np.eye(n)+b*W,float(1-a-b),[float(a),float(b)]
 refs={k:ref_fit(M) for k,M in refW.items()}
 parts=[('calibration',tr,ca),('early_test',ca,old_end)]
 if old_end<len(dates):parts.append(('fresh_test',old_end,len(dates)))
 starts={p:np.concatenate([np.arange(d*S+1+(180//step if d==lo else 0),(d+1)*S-H,180//step) for d in range(lo,hi)]) for p,lo,hi in parts}
 # R07 link-level outcomes; same individual target and eligibility under all graph variants.
 refpred={}
 for p,t in starts.items():
  for k,(A,g,ab) in refs.items():
   R=np.empty((len(t),H+1,n));R[:,0]=x[t]
   for j in range(1,H+1):R[:,j]=R[:,j-1]@A.T+g*mu[(t+j)%S]
   refpred[p,k]=R
 rows=[];qa=dict(source=source,**meta,retained_ids=ids.tolist(),dropped_ids=drop,train_availability=availability,days=len(dates),split=[tr,ca-tr,old_end-ca,len(dates)-old_end],date_ranges={p:[str(dates[lo].date()),str(dates[hi-1].date())] for p,lo,hi in [('train',0,tr)]+parts},truth='individual link, relative speed <=0.7 of training q90',model_fit=[],
    reference_parameters={k:a[2] for k,a in refs.items()},max_identity_gap=0.,max_bound_violation=0.,valid_fraction=[float(v[:nt].mean()),float(v[nt:ca*S].mean()),float(v[ca*S:].mean())])
 horizons=[h for h in [15,30,60] if h%step==0]
 def emit(family,seed,predgraph,model,Wf):
  for part,t in starts.items():
   P0=np.empty((len(t),H+1,n));P0[:,0]=x[t]
   for j in range(1,H+1):
    fut=t+j;cur=P0[:,j-1];prev=x[t-1] if j==1 else P0[:,j-2]
    if family=='Persistence':P0[:,j]=cur
    elif family=='Diurnal':P0[:,j]=mu[fut%S]
    elif family=='Reference':P0[:,j]=refpred[part,predgraph][:,j]
    else:
     m=mu[fut%S];sin=np.broadcast_to(np.sin(2*np.pi*(fut%S)/S)[:,None],cur.shape);cos=np.broadcast_to(np.cos(2*np.pi*(fut%S)/S)[:,None],cur.shape);F=np.stack([cur,prev,cur-prev,cur@Wf.T,prev@Wf.T,m,sin,cos],axis=-1).reshape(-1,8)
     P0[:,j]=np.maximum(0,cur+model.predict(F).reshape(cur.shape))
   for refgraph,(A,g,ab) in refs.items():
    R=refpred[part,refgraph];defect=np.stack([P0[:,j]-P0[:,j-1]@A.T-g*mu[(t+j)%S] for j in range(1,H+1)],axis=1);weights=[np.eye(n)]
    for k in range(1,H):weights.append(weights[-1]@A)
    for hm in horizons:
     h=hm//step;future=t+h;pred=P0[:,h];r=R[:,h];truth=y[future];ok=v[future];delta=sum(defect[:,j-1]@weights[h-j].T for j in range(1,h+1));bd=sum(np.abs(defect[:,j-1])@weights[h-j].T for j in range(1,h+1))
     qa['max_identity_gap']=max(qa['max_identity_gap'],float(np.max(np.abs(pred-r-delta))));qa['max_bound_violation']=max(qa['max_bound_violation'],float(np.max(np.abs(pred-r)-bd)))
     frame=pd.DataFrame({'source':source,'partition':part,'model':family,'seed':seed,'pred_graph':predgraph,'ref_graph':refgraph,'horizon':hm,'day':np.repeat(dates[t//S].strftime('%Y-%m-%d'),n),'origin_slot':np.repeat(t%S,n),'target_slot':np.repeat(future%S,n),'link':np.tile(ids,len(t)),'region':np.tile(regions,len(t)),'eligible':ok.ravel(),'pred':pred.ravel(),'ref':r.ravel(),'truth':truth.ravel(),'local_bound':bd.ravel()});rows.append(frame)
 for family in ['Persistence','Diurnal','Reference']:emit(family,0,'distance',None,W)
 for pg,Wf in refW.items():
  tt=np.arange(nt);tt=tt[tt%S>=2];nr=x[:nt]@Wf.T
  for seed in SEEDS:
   rng=np.random.default_rng(seed);idx=np.flatnonzero(v[tt].ravel());idx=rng.choice(idx,min(40000,len(idx)),replace=False);ts=tt[idx//n];js=idx%n
   F=np.column_stack([x[ts-1,js],x[ts-2,js],x[ts-1,js]-x[ts-2,js],nr[ts-1,js],nr[ts-2,js],mu[ts%S,js],np.sin(2*np.pi*(ts%S)/S),np.cos(2*np.pi*(ts%S)/S)]);Y=y[ts,js]-x[ts-1,js]
   for fam,est in [('MLP',MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='adam',alpha=1e-5,batch_size=512,learning_rate_init=.002,max_iter=45,tol=1e-7,n_iter_no_change=10,random_state=seed)),('Histogram GBDT',HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.08,l2_regularization=.1,early_stopping=False,random_state=seed))]:
    with warnings.catch_warnings():warnings.simplefilter('ignore',ConvergenceWarning);est.fit(F,Y)
    qa['model_fit'].append({'graph':pg,'model':fam,'seed':seed,'n':len(Y),'iterations':int(est.n_iter_)})
    print(source,pg,fam,seed,'fit',flush=True)
    emit(fam,seed,pg,est,Wf)
 D=pd.concat(rows,ignore_index=True);assert qa['max_identity_gap']<1e-10;assert qa['max_bound_violation']<1e-10
 qa['query_rows']=len(D);qa['eligible']=D.groupby('partition').eligible.sum().astype(int).to_dict();D.to_parquet(E/f'r07_{source}_queries.parquet',index=False,compression='zstd');(E/f'r07_{source}_qa.json').write_text(json.dumps(qa,indent=2));print('DONE',source,qa['query_rows'],qa['eligible'],flush=True)
if __name__=='__main__':
 s=sys.argv[1];run(s,load_nyc() if s=='nyc' else load_chicago(),ablate=s=='nyc')
