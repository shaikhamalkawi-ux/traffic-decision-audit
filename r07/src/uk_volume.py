"""New reanalysis of archived R06 queries and co-located WebTRIS volume, no forecast refit."""
from pathlib import Path
import gzip,json
import numpy as np,pandas as pd
from audit_r07 import q,sco,order,counts,metrics,COUNTS
P=Path(__file__).resolve().parents[1];E=P/'results';D=P/'restored/raw/R06_data';A=P/'restored/evidence/evidence'
m=json.loads((D/'webtris_manifest.json').read_text());r=np.load(A/'r06_uk_reference.npz');ids=[str(i) for i in r['ids']];dates=pd.date_range(m['date_start'],m['date_end']);idx=pd.MultiIndex.from_product([dates,range(96)],names=['date','slot']);frames=[];present=[]
for x in m['reports']:
 a=pd.DataFrame(json.loads(gzip.decompress((D/x['file']).read_bytes()))['Rows']);a['date']=pd.to_datetime(a['Report Date']).dt.normalize();a['slot']=pd.to_numeric(a['Time Interval']);a['v']=pd.to_numeric(a['Total Volume'],errors='coerce');a['present']=1;a=a.set_index(['date','slot']).reindex(idx);present.append(a.present.notna().to_numpy())
 if str(x['site']['Id']) in ids:frames.append((str(x['site']['Id']),a.v.to_numpy()))
kp=np.column_stack(present).reshape(len(dates),96,-1).all(axis=(1,2));vv=np.column_stack([dict(frames)[i] for i in ids]).reshape(len(dates),96,-1)[kp].reshape(-1,len(ids));Z=r['Z'];zonevol=np.where(np.isfinite(vv),vv,0)@Z.T;ok=np.isfinite(vv).astype(int)@(Z>0).T==(Z>0).sum(1);zonevol=np.where(ok,zonevol,np.nan);cut=np.nanmedian(zonevol[:71*96],axis=0)
d=pd.read_parquet(A/'r06_uk_queries.parquet');d=d[d.eligible].copy();zz=d.zone.astype(str).map({k:i for i,k in enumerate(ids)}).to_numpy();future=d.origin.to_numpy()+d.horizon.to_numpy()//15;d['volume']=zonevol[future,zz];d['cut']=cut[zz];C=d[d.partition=='calibration'];T=d[d.partition=='test'];rows=[]
for (mod,seed,h),g in T.groupby(['model','seed','horizon']):
 cg=C[(C.model==mod)&(C.seed==seed)&(C.horizon==h)];e=(cg.truth-cg.ref).to_numpy();rad=q(abs(e)),q(np.maximum(-e,0)),q(np.maximum(e,0)),q(np.maximum(-e,0),.95),q(np.maximum(e,0),.95);direct=q(abs(cg.pred-cg.truth))
 for day,z in g.groupby('day'):
  z=z.sort_values(['origin','zone']);p=z.pred.to_numpy();r=z.ref.to_numpy();y=z.truth.to_numpy();sc=sco(p,r,rad,direct);K=int(.9*len(z));vol=z.volume.to_numpy();ct=z.cut.to_numpy()
  for method in ['Directional','Minimax','Direct']:
   c,s=sc[method];rel=np.zeros(len(z),bool);rel[order(c,s)[:K]]=True
   for stratum,mask in [('low',np.isfinite(vol)&(vol<=ct)),('high',np.isfinite(vol)&(vol>ct)),('missing',~np.isfinite(vol))]:
    rows.append([mod,seed,h,day,method,stratum]+list(counts(p,y,rel,mask)))
cols=['model','seed','horizon','day','method','volume_stratum']+COUNTS;O=pd.DataFrame(rows,columns=cols);O.to_parquet(E/'r07_uk_volume_daily.parquet',index=False);M=metrics(O.groupby(['model','horizon','method','volume_stratum'],as_index=False)[COUNTS].sum());M.to_csv(E/'r07_uk_volume_metrics.csv',index=False)
print('UK archived query counts',len(T),'volume nonmissing',int(T.volume.notna().sum()),'cells',len(M))
(E/'r07_uk_volume_qa.json').write_text(json.dumps({'archived_query_rows_eligible':len(T),'volume_nonmissing_repeated_rows':int(T.volume.notna().sum()),'zone_volume':'target-time weighted mean among exact R06 zone members; training-only median per zone; retrospective covariate, not forecast input','new_model_fit':False,'complete_days':int(kp.sum())},indent=2))
