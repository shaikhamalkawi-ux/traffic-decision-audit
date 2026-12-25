"""R06: fixed chronological evaluation on WebTRIS + PEMS-BAY, multi-seed MLP/HGB.
All train decisions use training rows only. Raw observations remain local/private.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,gzip,warnings
import h5py,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from joblib import dump
P=Path(__file__).resolve().parents[1];E=P/'evidence';E.mkdir(exist_ok=True)
SEEDS=[7104,7211,7333,7457,7589]; Q=.90; TAU=.70; HORIZONS=(15,30,60)
def sha(b):return hashlib.sha256(b).hexdigest()
def load_uk():
 D=P/'R06_data';m=json.loads((D/'webtris_manifest.json').read_text());assert sha((D/'sites.json').read_bytes())==m['site_metadata_sha256']
 dates=pd.date_range(m['date_start'],m['date_end'],freq='D');idx=pd.MultiIndex.from_product([dates,range(96)],names=['date','slot'])
 frames=[];coords=[];ids=[];excluded=[]
 for x in m['reports']:
  assert 'rows' in x,x
  b=gzip.decompress((D/x['file']).read_bytes());assert sha(b)==x['sha256_raw'];rows=json.loads(b)['Rows'];assert len(rows)==x['rows']
  a=pd.DataFrame(rows);a['date']=pd.to_datetime(a['Report Date']).dt.normalize();a['slot']=pd.to_numeric(a['Time Interval']);assert not a.duplicated(['date','slot']).any()
  col=pd.to_numeric(a['Avg mph'],errors='coerce');vol=pd.to_numeric(a['Total Volume'],errors='coerce');a['speed']=col.where((col>0)&(vol>0))
  a['present']=1; a=a.set_index(['date','slot']).reindex(idx)
  frames.append(a[['speed','present']]);coords.append([x['site']['Latitude'],x['site']['Longitude']]);ids.append(x['site']['Id'])
 present=np.column_stack([a.present.notna() for a in frames]).reshape(len(dates),96,-1);keep_day=present.all(axis=(1,2))
 for d,k,row in zip(dates,keep_day,present):
  if not k:excluded.append({'date':str(d.date()),'site_row_min':int(row.sum(0).min()),'site_row_max':int(row.sum(0).max())})
 raw=np.column_stack([a.speed for a in frames]).reshape(len(dates),96,-1)[keep_day].reshape(-1,len(ids))
 days=[str(d.date()) for d in dates[keep_day]]
 # fixed pre-declared fraction floors of complete-day count; exclude by structural availability, not speed
 tr=int(.60*len(days));cal=int(.80*len(days));return raw,np.array(ids),np.array(coords),days,15,tr,cal,excluded,{'source':'National Highways WebTRIS','raw_report_rows':sum(x['rows'] for x in m['reports']),'requested_sites':len(ids),'manifest_sha256':sha((D/'webtris_manifest.json').read_bytes())}
def load_bay():
 D=P/'R05_data'; assert sha((D/'pems-bay.h5').read_bytes())=='65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f'
 with h5py.File(D/'pems-bay.h5','r') as f:
  g=f['speed']; ids=g['axis0'][:]; t=pd.to_datetime(g['axis1'][:],unit='ns');raw=g['block0_values'][:]
 loc=pd.read_csv(D/'graph_sensor_locations_bay.csv',header=None,names=['id','lat','lon']).set_index('id').loc[ids]
 days=[];values=[];excluded=[]
 for d in t.normalize().unique():
  mask=t.normalize()==d
  if not t[mask].equals(pd.date_range(d,periods=288,freq='5min')):excluded.append({'date':str(d.date()),'rows':int(mask.sum())});continue
  days.append(str(d.date()));values.append(raw[mask])
 return np.concatenate(values),ids.astype(str),loc[['lat','lon']].to_numpy(),days,5,108,144,excluded,{'source':'DCRNN PEMS-BAY','requested_sites':len(ids),'raw_report_rows':int(len(t)*len(ids))}
def load_nyc():
 D=P/'R06_data'/'nyc';M=json.loads((D/'nyc_manifest.json').read_text());dates=pd.date_range(M['dates'][0],M['dates'][1],freq='D');days=dates[dates!=pd.Timestamp('2024-03-10')]
 full=pd.date_range(dates[0],dates[-1]+pd.Timedelta(days=1),freq='5min',inclusive='left');ids=[];coords=[];regions=[];arr=[];audit=[]
 for r in M['reports']:
  if 'rows' not in r:continue
  b=gzip.decompress((D/r['file']).read_bytes());assert sha(b)==r['sha256_raw'];a=pd.DataFrame(json.loads(b));assert len(a)==r['rows']
  sid=r['link']['link_id'];assert a.link_id.eq(sid).all();a['time']=pd.to_datetime(a.data_as_of);bad_time=int(a.time.isna().sum());assert bad_time==0
  a['value']=pd.to_numeric(a.speed,errors='coerce');travel=pd.to_numeric(a.travel_time,errors='coerce');valid=a.value.gt(0)&travel.gt(0);a['valid']=a.value.where(valid)
  duplicate=int(a.duplicated(['link_id','time']).sum());a['slot']=a.time.dt.floor('5min');multibin=int(a.duplicated('slot').sum());v=a.groupby('slot').valid.median().reindex(full)
  geo_bytes=(D/r['geometry_file']).read_bytes();assert sha(geo_bytes)==r['sha256_geometry'];geos=json.loads(geo_bytes);geo=max(geos,key=lambda g:int(g['n'])); tokens=geo['link_points'].split();pts=np.array([list(map(float,t.split(','))) for t in tokens if len(t.split(','))==2]);assert pts.shape[1]==2 and len(pts)>=2
  coords.append(np.median(pts,axis=0));ids.append(sid);regions.append(r['link']['borough']);arr.append(v.to_numpy());audit.append(dict(link=sid,borough=r['link']['borough'],raw=len(a),status_counts=a.status.value_counts().to_dict(),positive_valid_nonzero_status=int((valid&~a.status.eq('0')).sum()),zero_speed=int(a.value.eq(0).sum()),valid_raw=int(valid.sum()),duplicate_exact_timestamp=duplicate,extra_same_5min_bin=multibin,valid_bins=int(v.notna().sum()),geometry_variants=len(geos),incomplete_coordinate_tokens=len(tokens)-len(pts),dominant_geometry_rows=int(geo['n']),geometry_first=pts[0].tolist(),geometry_last=pts[-1].tolist(),geometry_length_approx_miles=float(np.sum(np.sqrt(np.sum((np.diff(pts,axis=0)*[69,69*np.cos(np.radians(pts[:,0].mean()))])**2,axis=1)))),median_speed_times_travel_div3600=float(np.median((a.value*travel/3600)[valid])) if valid.any() else None))
 raw=np.column_stack(arr).reshape(len(dates),288,-1);k=np.array([d!=pd.Timestamp('2024-03-10') for d in dates]);raw=raw[k];days=[str(d.date()) for d in dates[k]];tr=int(.6*len(days));ca=int(.8*len(days))
 (E/'r06_nyc_intake.json').write_text(json.dumps(audit,indent=2))
 return raw.reshape(-1,len(ids)),np.array(ids),np.array(coords),days,5,tr,ca,[{'date':'2024-03-10','reason':'US DST transition; floating local timestamp'}],{'source':'NYC DOT Traffic Speeds','raw_report_rows':sum(x.get('rows',0) for x in M['reports']),'requested_sites':len(M['reports']),'downloaded_sites':len(ids),'failed_link_ids':[x['link']['link_id'] for x in M['reports'] if 'rows' not in x],'regions':dict(zip(ids,regions)),'manifest_sha256':sha((D/'nyc_manifest.json').read_bytes()),'time_rule':'Floating source local wall-clock timestamp, 5-min floor; median positive speed with positive travel time within bin; STATUS documented as artifact (recorded, not a validity filter); DST transition excluded; source units retained; speed-times-travel compared with polyline length as a plausibility check; attachment does not explicitly specify units; normalized by train q90; missing retained for eligibility','geometry':'dominant link geometry from full date interval, coordinate medians used for proximity rather than verified physical connectivity; endpoints saved for audit'}
def run(source,data):
 raw,ids,coords,days,step,tr,ca,excluded,meta=data;S=1440//step;n0=len(ids);nt=tr*S;nc=ca*S;H=60//step
 valid=np.isfinite(raw)&(raw>0);min_train_valid=.60 if source=='nyc' else .80;keep=valid[:nt].mean(0)>=min_train_valid; dropped=ids[~keep].tolist();ids=ids[keep];coords=coords[keep];v=valid[:,keep];y=raw[:,keep];n=len(ids);assert n>=5
 scale=np.nanquantile(np.where(v[:nt],y[:nt],np.nan),.90,axis=0);assert np.all(scale>0);y=y/scale
 ll=np.radians(coords);diff=ll[:,None,:]-ll[None,:,:];dist=np.sin(diff[:,:,0]/2)**2+np.cos(ll[:,None,0])*np.cos(ll[None,:,0])*np.sin(diff[:,:,1]/2)**2
 np.fill_diagonal(dist,np.inf);adj=np.zeros((n,n))
 for i in range(n):adj[i,np.lexsort((ids,dist[i]))[:4]]=1
 adj=np.maximum(adj,adj.T);W=adj/adj.sum(1,keepdims=True);zones=adj>0;np.fill_diagonal(zones,True);Z=zones/zones.sum(1,keepdims=True)
 mu=np.nanmedian(np.where(v[:nt],y[:nt],np.nan).reshape(tr,S,n),axis=0);fallback=np.nanmedian(np.where(v[:nt],y[:nt],np.nan),axis=0);mu=np.where(np.isfinite(mu),mu,fallback);assert np.isfinite(mu).all()
 x=np.empty_like(y)
 for i in range(len(y)):
  if i%S==0:last=mu[0].copy();age=np.full(n,60//step+1)
  age=np.where(v[i],0,age+1);last=np.where(v[i],y[i],last);x[i]=np.where(v[i],y[i],np.where(age<=60//step,last,mu[i%S]))
 Ws=csr_matrix(W);nbr=(Ws@x[:nt].T).T;tt=np.arange(nt);tt=tt[tt%S>=2]
 Qm=np.zeros((2,2));g=np.zeros(2);yy=0.;num=0
 for batch in np.array_split(tt,24):
  mm=mu[batch%S];ok=v[batch];a=(x[batch-1]-mm)[ok];b=(nbr[batch-1]-mm)[ok];z=(y[batch]-mm)[ok];M=np.column_stack([a,b]);Qm+=M.T@M;g+=M.T@z;yy+=z@z;num+=len(z)
 Qm/=num;g/=num;yy/=num
 opt=minimize(lambda w:float(w@Qm@w-2*g@w+yy),[.6,.1],jac=lambda w:2*(Qm@w-g),bounds=((0,1),(0,1)),constraints=[dict(type='ineq',fun=lambda w:1-w.sum(),jac=lambda w:-np.ones(2))],method='SLSQP',options=dict(ftol=1e-13,maxiter=100));assert opt.success
 a,b=np.clip(opt.x,0,1);a,b=(a,b) if a+b<=1 else np.array([a,b])/(a+b);A=a*np.eye(n)+b*W
 def feat(cur,prev,t):
  nr=(Ws@cur.T).T;npv=(Ws@prev.T).T;m=mu[t%S];sin=np.broadcast_to(np.sin(2*np.pi*(t%S)/S)[:,None],cur.shape);cos=np.broadcast_to(np.cos(2*np.pi*(t%S)/S)[:,None],cur.shape)
  return np.stack((cur,prev,cur-prev,nr,npv,m,sin,cos),axis=-1).reshape(-1,8)
 def selected(seed):
  rng=np.random.default_rng(seed);ok=np.flatnonzero(v[tt].ravel());choose=rng.choice(ok,min(40000,len(ok)),replace=False);ts=tt[choose//n];js=choose%n
  f=np.column_stack([x[ts-1,js],x[ts-2,js],x[ts-1,js]-x[ts-2,js],nbr[ts-1,js],nbr[ts-2,js],mu[ts%S,js],np.sin(2*np.pi*(ts%S)/S),np.cos(2*np.pi*(ts%S)/S)])
  return f,y[ts,js]-x[ts-1,js]
 params=[]; models=[('Persistence',0,None),('Diurnal',0,None),('Graph reference',0,None)]
 for seed in SEEDS:
  X,Y=selected(seed)
  for family,est in [('MLP',MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='adam',alpha=1e-5,batch_size=512,learning_rate_init=.002,max_iter=45,tol=1e-7,n_iter_no_change=10,random_state=seed)),('Histogram GBDT',HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.08,l2_regularization=.1,early_stopping=False,random_state=seed))]:
   with warnings.catch_warnings():warnings.simplefilter('ignore',ConvergenceWarning);est.fit(X,Y)
   models.append((family,seed,est));params.append({'family':family,'seed':seed,'training_targets':len(Y),'iterations':int(est.n_iter_)});print(source,'FIT',family,seed,est.n_iter_,flush=True);dump(est,E/f'r06_{source}_{family.replace(" ","_")}_{seed}.joblib',compress=3)
 del nbr
 np.savez_compressed(E/f'r06_{source}_reference.npz',A=A,W=W,Z=Z,mu=mu,scale=scale,ids=ids)
 weights=[Z]
 for j in range(1,H):weights.append(weights[-1]@A)
 qa={'source':source,**meta,'analysis_days':len(days),'complete_days':len(days) if source!='nyc' else None,'excluded_days':excluded,'split_days':[tr,ca-tr,len(days)-ca],'date_ranges':[[days[0],days[tr-1]],[days[tr],days[ca-1]],[days[ca],days[-1]]],'retained_sites':n,'dropped_training_sites':dropped,'training_validity_threshold':min_train_valid,'training_site_availability':{str(k):float(z) for k,z in zip(data[1],valid[:nt].mean(0))},'graph_edges':int(adj.sum()/2),'valid_fractions':[float(v[:nt].mean()),float(v[nt:nc].mean()),float(v[nc:].mean())],'alpha':float(a),'beta':float(b),'training_reference_targets':num,'models':params,'horizons_min':HORIZONS,'origin_stride_minutes':180,'partition_boundary_gap_minutes':180,'partition':{}}
 tables=[]
 for part,lo,hi in [('calibration',tr,ca),('test',ca,len(days))]:
  starts=np.concatenate([np.arange(d*S+1+(180//step if d==lo else 0),(d+1)*S-H,180//step) for d in range(lo,hi)])
  assert starts[0]-(lo*S-1)>H
  reference=np.empty((len(starts),H+1,n));reference[:,0]=x[starts]
  for j in range(1,H+1):reference[:,j]=reference[:,j-1]@A.T+(1-a-b)*mu[(starts+j)%S]
  gap=bound=0.;total=eligible=0
  for family,seed,est in models:
   p=np.empty_like(reference);p[:,0]=x[starts]
   for j in range(1,H+1):
    t=starts+j
    if family=='Persistence':p[:,j]=p[:,j-1]
    elif family=='Diurnal':p[:,j]=mu[t%S]
    elif family=='Graph reference':p[:,j]=reference[:,j]
    else:
     cur=p[:,j-1];prev=x[starts-1] if j==1 else p[:,j-2];p[:,j]=np.maximum(0,cur+est.predict(feat(cur,prev,t)).reshape(cur.shape))
   defects=np.stack([p[:,j]-p[:,j-1]@A.T-(1-a-b)*mu[(starts+j)%S] for j in range(1,H+1)],axis=1)
   for hmin in HORIZONS:
    h=hmin//step; future=starts+h; obs=v[future].astype(int)@zones.T==zones.sum(1);truth=np.where(v[future],y[future],0)@Z.T;pred=p[:,h]@Z.T;ref=reference[:,h]@Z.T
    signed=np.zeros_like(pred);local=np.zeros_like(pred)
    for j in range(1,h+1):signed+=defects[:,j-1]@weights[h-j].T;local+=np.abs(defects[:,j-1])@weights[h-j].T
    gap=max(gap,float(np.max(abs(pred-ref-signed))));bound=max(bound,float(np.max(abs(pred-ref)-local)));assert gap<1e-10 and bound<1e-10
    total+=obs.size;eligible+=int(obs.sum());tb=pd.DataFrame({'source':source,'partition':part,'model':family,'seed':seed,'horizon':hmin,'day':np.repeat(starts//S,n),'origin':np.repeat(starts,n),'zone':np.tile(ids,len(starts)),'eligible':obs.ravel(),'pred':pred.ravel(),'ref':ref.ravel(),'truth':np.where(obs,truth,np.nan).ravel(),'local':local.ravel(),'signed':signed.ravel()});tables.append(tb)
  qa['partition'][part]={'attempted':total,'eligible':eligible,'origins':len(starts),'max_identity_gap':gap,'max_bound_violation':bound};print(source,part,total,eligible,gap,bound,flush=True)
 df=pd.concat(tables,ignore_index=True);df.to_parquet(E/f'r06_{source}_queries.parquet',index=False,compression='zstd');(E/f'r06_{source}_qa.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa),flush=True)
if __name__=='__main__':
 import sys
 for s in sys.argv[1:] or ['uk','bay']:run(s,load_uk() if s=='uk' else load_nyc() if s=='nyc' else load_bay())
