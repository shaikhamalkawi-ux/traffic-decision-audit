"""Cost-sensitive robust quota-release experiment. Calibration-only cutoffs and retrospective exact-K."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,itertools,math
P=Path(__file__).resolve().parents[1];E=P/'evidence';T=.70;Q=.90;C=5;PADDING=1e-12;TARGETS=(.50,.70,.90,.95)
METHODS=['Forecast margin','Direct empirical','Signed symmetric','Equal-tail joint','Action-specific','Cost minimax']
def q(a,u):return float(np.quantile(a,u,method='higher'))
def radii(e):
 return q(abs(e),Q),q(np.maximum(-e,0),Q),q(np.maximum(e,0),Q),q(np.maximum(-e,0),(1+Q)/2),q(np.maximum(e,0),(1+Q)/2)
def scores(p,r,b,l,u,jl,ju,direct):
 a=p<=T
 def slack(lo,hi):return np.where(a,T-r-hi-PADDING,r-lo-T-PADDING)
 s=slack(b,b);j=slack(jl,ju);z=slack(l,u);c=np.where(z>0,0,np.where(a,1,C));zero=np.zeros(len(p),int);margin=abs(p-T)
 return {'Forecast margin':(zero,margin),'Direct empirical':(zero,margin-direct),'Signed symmetric':(zero,s),'Equal-tail joint':(zero,j),'Action-specific':(zero,z),'Cost minimax':(c,z)}
def order(c,s):return np.lexsort((np.arange(len(s)), -s, c))
def loss(p,y,keep):
 a=p<=T;wrong=a!=(y<=T);fc=int((keep&wrong&~a).sum());fa=int((keep&wrong&a).sum());k=int(keep.sum());n=len(p)
 return {'eligible':n,'released':k,'held':n-k,'wrong':fc+fa,'false_clear':fc,'false_alert':fa,'cost':C*fc+fa}
def cutoff(c,s,k):
 o=order(c,s);i=o[k-1];return int(c[i]),float(s[i])
def apply(c,s,ct):return (c<ct[0])|((c==ct[0])&(s>=ct[1]))
# Exhaustive optimality: every cost vector of sizes 1--7, every quota, all subsets.
checks=0
for n in range(1,8):
 for c0 in itertools.product((0,1,C),repeat=n):
  c=np.array(c0);s=np.arange(n,dtype=float)
  sorted_c=c[order(c,s)]
  for k in range(n+1):
   actual=int(sorted_c[:k].sum());opt=min(sum(c[i] for i in ii) for ii in itertools.combinations(range(n),k));assert actual==opt;checks+=1
rows=[];cal_rows=[];native=[];qa={'exhaustive_minimax_checks':checks,'false_clear_cost':C,'false_alert_cost':1,'q':Q,'threshold':T,'targets':TARGETS,'sources':{},'calibration_cutoffs_use_no_test_outcomes':True}
import sys
for file in sorted(E.glob('r06_*_queries.parquet')):
 src=file.name.removeprefix('r06_').removesuffix('_queries.parquet')
 if sys.argv[1:] and src not in sys.argv[1:]:continue
 d=pd.read_parquet(file,columns=['source','partition','model','seed','horizon','day','origin','zone','eligible','pred','ref','truth'])
 for c in ['source','partition','model','zone']:d[c]=d[c].astype('category')
 d=d[d.eligible].copy()
 cal=d[d.partition=='calibration'];te=d[d.partition=='test'];ref=cal[cal.model=='Graph reference'];source_group=0;cal_groups=cal.groupby(['horizon','model','seed'],sort=False,observed=True);test_groups=te.groupby(['horizon','model','seed'],sort=False,observed=True)
 for h in sorted(te.horizon.unique()):
  r0=ref[ref.horizon==h];e=(r0.truth-r0.ref).to_numpy();rr=radii(e);assert rr[1]<=rr[0]+PADDING and rr[2]<=rr[0]+PADDING
  for hh,m,seed in test_groups.groups.keys():
   if hh!=h:continue
   g=test_groups.get_group((hh,m,seed));cg=cal_groups.get_group((h,m,seed)).sort_values(['day','origin','zone'])
   cp=cg.pred.to_numpy();cr=cg.ref.to_numpy();cy=cg.truth.to_numpy();p0=g.pred.to_numpy();r00=g.ref.to_numpy();y0=g.truth.to_numpy();direct=q(abs(cp-cy),Q);cs=scores(cp,cr,*rr,direct)
   cut={};ncal=len(cp);assert ncal>0
   for rule,(cc,ss) in cs.items():
    for target in TARGETS:
     ct=cutoff(cc,ss,max(1,int(math.ceil(target*ncal))));cut[(rule,target)]=ct;nk=int(apply(cc,ss,ct).sum());cal_rows.append({'source':src,'model':m,'seed':int(seed),'horizon':int(h),'rule':rule,'target':target,'cut_cost':ct[0],'cut_slack':ct[1],'calibration_eligible':ncal,'calibration_released':nk})
   for day,z in g.groupby('day'):
    z=z.sort_values(['origin','zone']);p=z.pred.to_numpy();r=z.ref.to_numpy();y=z.truth.to_numpy();sc=scores(p,r,*rr,direct);n=len(p)
    rec={'source':src,'horizon':int(h),'day':int(day),'model':m,'seed':int(seed)}
    native.append({**rec,'rule':'Always',**loss(p,y,np.ones(n,bool))})
    for rule in ['Direct empirical','Signed symmetric','Equal-tail joint','Action-specific']:
     cc,ss=sc[rule];native.append({**rec,'rule':rule,**loss(p,y,ss>0)})
    for rule,(cc,ss) in sc.items():
     ord0=order(cc,ss)
     for target in TARGETS:
      k=int(math.floor(target*n));rel=np.zeros(n,bool);rel[ord0[:k]]=True
      a=loss(p,y,rel);assert a['released']==k;rows.append({**rec,'mode':'matched_day','rule':rule,'target':target,**a})
      rel2=apply(cc,ss,cut[(rule,target)]);rows.append({**rec,'mode':'calibrated_target','rule':rule,'target':target,**loss(p,y,rel2)})
     if rule=='Cost minimax': 
      worst=np.sort(cc);assert (cc[ord0]==worst).all()
    source_group+=1
 qa['sources'][src]={'calibration_eligible':int(len(cal)),'test_eligible':int(len(te)),'model_seed_horizon_day_groups':source_group}
 print(src,qa['sources'][src],flush=True);del d,cal,te,ref,cal_groups,test_groups
D=pd.DataFrame(rows);N=pd.DataFrame(native);A=pd.DataFrame(cal_rows)
cols=['eligible','released','held','wrong','false_clear','false_alert','cost']
def agg(df,keys):
 d=df.groupby(keys,as_index=False)[cols].sum();d['coverage']=d.released/d.eligible;d['risk']=d.wrong/d.released.replace(0,np.nan);d['miss_per_1000_eligible']=1000*d.false_clear/d.eligible;d['cost_per_1000_eligible']=1000*d.cost/d.eligible;return d
S=agg(D,['source','model','seed','horizon','mode','target','rule']);F=agg(D,['source','model','horizon','mode','target','rule']);J=agg(D,['source','model','mode','target','rule'])
N2=agg(N,['source','model','seed','horizon','rule'])
assert (S[S['mode']=='matched_day'].groupby(['source','model','seed','horizon','target']).released.nunique()==1).all()
for x,name in [(D,'quota_daily'),(A,'quota_calibration'),(S,'quota_metrics'),(F,'quota_family_horizon'),(J,'quota_family'),(N2,'quota_native')]:x.to_csv(E/f'r06_{name}.csv',index=False)
# Paired bootstrap of entire test days within source/model/horizon, pooling dependent seeds inside days.
rng=np.random.default_rng(20261225);boot=[]
x=D[(D['mode']=='matched_day')&(D.target==.90)]
for (src,model,h),z in x.groupby(['source','model','horizon']):
 piv=z.groupby(['day','rule'])[cols].sum().unstack('rule')
 for comp in ['Action-specific','Forecast margin','Signed symmetric','Equal-tail joint','Direct empirical']:
  a=piv.xs('Cost minimax',axis=1,level=1)[cols].to_numpy();b=piv.xs(comp,axis=1,level=1)[cols].to_numpy();n=len(a);assert n>0
  def measures(x):return np.column_stack([100*x[:,3]/np.maximum(x[:,1],1),1000*x[:,4]/x[:,0],1000*x[:,6]/x[:,0]])
  aa=a.sum(0)[None,:];bb=b.sum(0)[None,:];delta=(measures(aa)-measures(bb))[0]
  ii=rng.integers(0,n,size=(1500,n));ds=measures(a[ii].sum(1))-measures(b[ii].sum(1));lo,hi=np.quantile(ds,[.025,.975],axis=0)
  for i,nm in enumerate(['risk_percentage_points','miss_per_1000_eligible','weighted_cost_per_1000_eligible']):boot.append({'source':src,'model':model,'horizon':h,'comparator':comp,'measure':nm,'days':n,'bootstrap_replicates':1500,'delta_cost_minus_comparator':delta[i],'lower':lo[i],'upper':hi[i]})
pd.DataFrame(boot).to_csv(E/'r06_bootstrap.csv',index=False)
qa.update(dict(metric_cells=len(S),daily_cells=len(D),calibration_cells=len(A),paired_bootstrap_rows=len(boot),equal_count_verified=True,bootstrap_unit='whole day; seeds and zones remain grouped; descriptive percentile intervals; time series dependence not eliminated'))
(E/'r06_cost_qa.json').write_text(json.dumps(qa,indent=2));print(qa,flush=True)
