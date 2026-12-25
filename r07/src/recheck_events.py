"""Recompute same matched day rules for event strata, matching *within* partitions to avoid cross-split pairs."""
import numpy as np,pandas as pd,json,math
from pathlib import Path
from audit_r07 import event_join,q,sco,counts,order,metrics,COUNTS
P=Path(__file__).resolve().parents[1];E=P/'results'
d=pd.read_parquet(E/'r07_nyc_queries.parquet');d=d[d.eligible&(d.pred_graph=='distance')&(d.ref_graph=='distance')].copy();d=event_join(d);rows=[]
C=d[d.partition=='calibration'];T=d[d.partition!='calibration']
for (mod,seed,h),g in T.groupby(['model','seed','horizon'],sort=False):
 cg=C[(C.model==mod)&(C.seed==seed)&(C.horizon==h)];e=(cg.truth-cg.ref).to_numpy();rad=q(abs(e)),q(np.maximum(-e,0)),q(np.maximum(e,0)),q(np.maximum(-e,0),.95),q(np.maximum(e,0),.95);direct=q(abs(cg.pred-cg.truth).to_numpy())
 for (part,day),z in g.groupby(['partition','day'],sort=False):
  z=z.sort_values(['target_slot','link']);p=z.pred.to_numpy();r=z.ref.to_numpy();y=z.truth.to_numpy();sc=sco(p,r,rad,direct);K=math.floor(.9*len(p))
  for method in ['Directional','Minimax','Direct']:
   c,s=sc[method];rel=np.zeros(len(z),bool);rel[order(c,s)[:K]]=True
   for st in ['near','d50','d200','t30','t120','control7d','matched_event','matched_non_event','not_near']:
    mask=~z.near.to_numpy(bool) if st=='not_near' else z[st].to_numpy(bool);rows.append(['nyc',part,day,mod,int(seed),'distance','distance',h,st,method]+list(counts(p,y,rel,mask)))
cols=['source','partition','day','model','seed','pred_graph','ref_graph','horizon','stratum','method']+COUNTS
D=pd.DataFrame(rows,columns=cols);D.to_parquet(E/'r07_nyc_event_daily_checked.parquet',index=False);M=metrics(D.groupby([x for x in cols if x not in COUNTS+['day','seed']],as_index=False)[COUNTS].sum());M.to_csv(E/'r07_nyc_event_metrics_checked.csv',index=False)
# Day bootstrap descriptive (pool dependent seeds before resampling; near/non-event groups can have zero denominators)
rng=np.random.default_rng(20261226);out=[]
for key,z in D[(D.model.isin(['MLP','Histogram GBDT']))&(D.stratum.isin(['near','matched_event','matched_non_event','control7d']))].groupby(['partition','model','horizon','stratum']):
 a=z[z.method=='Minimax'].groupby('day')[COUNTS].sum();b=z[z.method=='Directional'].groupby('day')[COUNTS].sum().reindex(a.index);n=len(a);aa=a.to_numpy();bb=b.to_numpy()
 ii=rng.integers(0,n,size=(1500,n));A=aa[ii].sum(1);B=bb[ii].sum(1);ok=(A[:,0]>0)&(B[:,0]>0)
 if not ok.any():continue
 da=1000*A[ok,3]/A[ok,0]-1000*B[ok,3]/B[ok,0];lo,hi=np.quantile(da,[.025,.975]);den=aa[:,0].sum();out.append([*key,n,int((aa[:,0]>0).sum()),den,1000*(aa[:,3].sum()-bb[:,3].sum())/den if den else None,lo,hi])
pd.DataFrame(out,columns=['partition','model','horizon','stratum','days_total','days_with_support','eligible_repeated','fc_delta_minimax_minus_directional','lo','hi']).to_csv(E/'r07_nyc_event_bootstrap.csv',index=False)
print('event rows',len(D),'aggregate',len(M),flush=True)
