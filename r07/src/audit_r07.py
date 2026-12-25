"""R07 exact matched-day and calibration-only thresholds; test strata and day-block uncertainty."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
from pathlib import Path
import json,math,sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];E=P/'results';T=.7
COUNTS=['eligible','released','wrong','false_clear','false_alert','held','cost'];RNG=np.random.default_rng(20261226)
def q(x,r=.9):return np.quantile(x,r,method='higher')
def sco(p,r,rad,direct,ratio=5):
 b,l,u,jl,ju=rad;alert=p<=T
 def slack(lo,hi):return np.where(alert,T-r-hi,r-lo-T)-1e-12
 z=slack(l,u);zero=np.zeros(len(p),int);margin=abs(p-T)
 return {'Margin':(zero,margin),'Direct':(zero,margin-direct),'Symmetric':(zero,slack(b,b)),'Equal-tail':(zero,slack(jl,ju)),'Directional':(zero,z),'Minimax':(np.where(z>0,0,np.where(alert,1,ratio)),z)}
def order(c,s):return np.lexsort((np.arange(len(s)),-s,c))
def quota(c,s,g,K,target):
 # known-at-issue geography, lower/upper release share bounds +/-5 points; feasible correction only by integer rounding.
 groups=np.unique(g);sel=[];remain=[]
 for label in groups:
  ids=np.flatnonzero(g==label);o=ids[order(c[ids],s[ids])];L=int(np.floor(max(0,target-.05)*len(ids)));U=int(np.ceil(min(1,target+.05)*len(ids)));sel.extend(o[:L]);remain.extend(o[L:U])
 assert len(sel)<=K<=len(sel)+len(remain)
 a=np.asarray(remain,dtype=int);ret=sel+a[order(c[a],s[a])[:K-len(sel)]].tolist();mask=np.zeros(len(c),bool);mask[ret]=True;assert mask.sum()==K;return mask
def counts(p,y,rel,subset=None,ratio=5):
 if subset is None:subset=np.ones(len(p),bool)
 a=p<=T;wrong=a!=(y<=T);r=rel&subset;fc=int((r&wrong&~a).sum());fa=int((r&wrong&a).sum());n=int(subset.sum());k=int(r.sum())
 return (n,k,fc+fa,fc,fa,n-k,ratio*fc+fa)
def metrics(d):
 d=d.copy();d['coverage']=d.released/d.eligible.replace(0,np.nan);d['risk']=d.wrong/d.released.replace(0,np.nan);d['fc_per1000']=1000*d.false_clear/d.eligible.replace(0,np.nan);d['cost_per1000']=1000*d.cost/d.eligible.replace(0,np.nan);return d
# Defined retrospectively using incident times, not predictors.
def event_join(d):
 J=pd.read_parquet(E/'collision_link_matches.parquet');key=d[['partition','day','target_slot','link']].drop_duplicates().copy();key['timestamp']=pd.to_datetime(key.day)+pd.to_timedelta(key.target_slot*5,unit='min')
 for distance,win,name,shift in [(100,60,'near',0),(50,60,'d50',0),(200,60,'d200',0),(100,30,'t30',0),(100,120,'t120',0),(100,60,'control7d',7)]:
  key[name]=False
  for link,z in key.groupby('link'):
   c=J[(J.link==link)&(J.distance_m<=distance)].ts.sort_values().to_numpy(dtype='datetime64[ns]').astype('int64');c+=shift*86400*10**9
   if len(c)==0:continue
   ts=z.timestamp.to_numpy(dtype='datetime64[ns]').astype('int64');i=np.searchsorted(c,ts);lo=np.maximum(i-1,0);hi=np.minimum(i,len(c)-1);m=np.minimum(np.abs(ts-c[lo]),np.abs(ts-c[hi]))<=win*60*10**9;key.loc[z.index,name]=m
 key['control7d'] &= ~key.near
 # matched non-event stratum, exact link+weekday+slot, one nearest-date control per near outcome, without replacement.
 key['matched_non_event']=False;key['matched_event']=False;key['weekday']=key.timestamp.dt.dayofweek
 for _,z in key.groupby(['partition','link','weekday','target_slot']):
  near=z[z.near].sort_values('timestamp');pool=z[~z.near].copy()
  for i,row in near.iterrows():
   if pool.empty:break
   spread=(pool.timestamp-row.timestamp).abs();ok=spread<=pd.Timedelta(days=28)
   if not ok.any():continue
   j=spread[ok].idxmin();key.loc[j,'matched_non_event']=True;key.loc[i,'matched_event']=True;pool=pool.drop(index=j)
 # unique link-day-time supports, not repeated seed/model rows.
 (E/'event_query_support.json').write_text(json.dumps({'candidate_target_keys':len(key),'near_target_keys':int(key.near.sum()),'near_days':int(key.loc[key.near,'day'].nunique()),'matched_pairs':int(key.matched_event.sum()),'time_shift_keys':int(key.control7d.sum())},indent=2))
 return d.merge(key.drop(columns=['timestamp','weekday']),on=['partition','day','target_slot','link'],how='left',validate='many_to_one')
def run(src):
 d=pd.read_parquet(E/f'r07_{src}_queries.parquet');d=d[d.eligible].copy()
 if src=='nyc':d=event_join(d)
 col=['model','seed','pred_graph','ref_graph','horizon'];cal=d[d.partition=='calibration'];te=d[d.partition!='calibration'];groups=cal.groupby(col,sort=False);rows=[];ev=[];qa={'source':src,'calibration_eligible':len(cal),'test_eligible':len(te),'group_checks':0,'exact_quota_checks':0,'fixed_calibration_only':True}
 for key,tg in te.groupby(col,sort=False):
  m,seed,pg,rg,h=key;cg=groups.get_group(key).sort_values(['day','target_slot','link']);cp=cg.pred.to_numpy();cr=cg.ref.to_numpy();cy=cg.truth.to_numpy();e=cy-cr;rad=(q(abs(e)),q(np.maximum(-e,0)),q(np.maximum(e,0)),q(np.maximum(-e,0),.95),q(np.maximum(e,0),.95));direct=q(abs(cp-cy));ca=sco(cp,cr,rad,direct)
  cut={}
  for method,(c,s) in ca.items():
   i=order(c,s)[math.ceil(.9*len(s))-1];cut[method]=(c[i],s[i])
  primary=pg=='distance' and rg=='distance'
  targets=[.5,.7,.9,.95] if primary else [.9]
  for (part,day),z in tg.groupby(['partition','day'],sort=False):
   z=z.sort_values(['target_slot','link']);p=z.pred.to_numpy();r=z.ref.to_numpy();y=z.truth.to_numpy();reg=z.region.to_numpy();sc=sco(p,r,rad,direct);n=len(p);info=[src,part,day,m,int(seed),pg,rg,int(h)]
   for target in targets:
    K=math.floor(target*n)
    for method,(c,s) in sc.items():
     o=order(c,s);rel=np.zeros(n,bool);rel[o[:K]]=True;assert rel.sum()==K;qa['exact_quota_checks']+=1
     rows.append(info+['matched',target,method,5]+list(counts(p,y,rel)))
     if primary and target==.9 and method in ('Directional','Minimax','Direct') and src=='nyc':
      for st in ['near','d50','d200','t30','t120','control7d','matched_event','matched_non_event']:
       mask=z[st].to_numpy(bool);ev.append(info+[st,method]+list(counts(p,y,rel,mask)))
      ev.append(info+['not_near',method]+list(counts(p,y,rel,~z.near.to_numpy(bool))))
     if target==.9:
      c0,s0=cut[method];rr=(c<c0)|((c==c0)&(s>=s0));rows.append(info+['calibrated',.9,method,5]+list(counts(p,y,rr)))
    if target==.9:
     c,s=sc['Minimax'];rel=quota(c,s,reg,K,target);rows.append(info+['matched',target,'Stratified',5]+list(counts(p,y,rel)))
     if primary:
      for ratio in [1,2,10]:
       c,s=sco(p,r,rad,direct,ratio)['Minimax'];rr=np.zeros(n,bool);rr[order(c,s)[:K]]=True;rows.append(info+['matched',target,'Minimax',ratio]+list(counts(p,y,rr,ratio=ratio)))
   qa['group_checks']+=1
 cols=['source','partition','day','model','seed','pred_graph','ref_graph','horizon','mode','target','method','ratio']+COUNTS
 D=pd.DataFrame(rows,columns=cols)
 assert (D.wrong==D.false_clear+D.false_alert).all() and (D.released+D.held==D.eligible).all()
 assert (D[D['mode']=='matched'].groupby(cols[:8]+['target']).released.nunique()==1).all()
 D.to_parquet(E/f'r07_{src}_daily.parquet',index=False,compression='zstd')
 M=metrics(D.groupby([x for x in cols if x not in COUNTS+['day','seed']],as_index=False)[COUNTS].sum());M.to_csv(E/f'r07_{src}_metrics.csv',index=False)
 if ev:
  ec=cols[:8]+['stratum','method']+COUNTS;EV=pd.DataFrame(ev,columns=ec);EV.to_parquet(E/'r07_nyc_event_daily.parquet',index=False)
  A=metrics(EV.groupby([x for x in ec if x not in COUNTS+['day','seed']],as_index=False)[COUNTS].sum());A.to_csv(E/'r07_nyc_event_metrics.csv',index=False)
 # paired days; combine seeds before resampling; block length 1,3,7 sensitivity (circular blocks)
 B=[];dd=D[(D['mode']=='matched')&(D.target==.9)&(D.ratio==5)&(D.pred_graph=='distance')&(D.ref_graph=='distance')]
 def measure(x):
  return np.column_stack([1000*x[:,3]/np.maximum(x[:,0],1),100*x[:,2]/np.maximum(x[:,1],1),1000*x[:,6]/np.maximum(x[:,0],1)])
 for key,z in dd.groupby(['partition','model','horizon']):
  for comp in ['Directional','Direct','Stratified']:
   a=z[z.method=='Minimax'].groupby('day')[COUNTS].sum();b=z[z.method==comp].groupby('day')[COUNTS].sum().reindex(a.index);aa=a.to_numpy();bb=b.to_numpy();n=len(a);delta=(measure(aa.sum(0)[None,:])-measure(bb.sum(0)[None,:]))[0]
   for L in [1,3,7]:
    start=RNG.integers(0,n,(1500,math.ceil(n/L)));ii=((start[:,:,None]+np.arange(L))%n).reshape(1500,-1)[:,:n];diff=measure(aa[ii].sum(1))-measure(bb[ii].sum(1))
    for j,name in enumerate(['fc_per1000','risk_pp','cost_per1000']):
     lo,hi=np.quantile(diff[:,j],[.025,.975]);B.append([src,*key,comp,L,n,name,delta[j],lo,hi])
 pd.DataFrame(B,columns=['source','partition','model','horizon','comparator','block_days','days','measure','delta_minimax_minus_comp','lo','hi']).to_csv(E/f'r07_{src}_bootstrap.csv',index=False)
 qa['daily_cells']=len(D);qa['metric_cells']=len(M);qa['bootstrap_rows']=len(B)
 (E/f'r07_{src}_audit_qa.json').write_text(json.dumps(qa,indent=2));print('DONE',src,qa,flush=True)
if __name__=='__main__':run(sys.argv[1])
