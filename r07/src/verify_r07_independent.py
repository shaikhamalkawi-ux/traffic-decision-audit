"""Independent scalar reconciliation; no imports from fit or audit modules."""
import pandas as pd,numpy as np,json,math
from pathlib import Path
P=Path(__file__).resolve().parents[1];E=P/'results';checks={}
C=['eligible','released','wrong','false_clear','false_alert','held','cost']
def high(values,p):
 a=sorted(values);return a[math.ceil((len(a)-1)*p)]
def one(src):
 A=pd.read_parquet(E/f'r07_{src}_daily.parquet');M=pd.read_csv(E/f'r07_{src}_metrics.csv');keys=[k for k in M.columns if k not in C+['coverage','risk','fc_per1000','cost_per1000']]
 G=A.groupby(keys,as_index=False)[C].sum().merge(M[keys+C],on=keys,validate='one_to_one',suffixes=('_a','_m'));assert len(G)==len(M)
 for c in C:assert (G[c+'_a']==G[c+'_m']).all()
 assert (A.wrong==A.false_clear+A.false_alert).all() and (A.eligible==A.released+A.held).all()
 d=pd.read_parquet(E/f'r07_{src}_queries.parquet');d=d[d.eligible&(d.pred_graph=='distance')&(d.ref_graph=='distance')&(d.seed==7104)&(d.horizon.isin([30,60]))]
 idx=A.set_index(['partition','day','model','horizon','seed','pred_graph','ref_graph','mode','target','method','ratio']);total=0;ties=0
 for (mod,h),z in d.groupby(['model','horizon']):
  ca=z[z.partition=='calibration'];e=[float(b)-float(a) for a,b in zip(ca.ref,ca.truth)];l=high([max(-x,0) for x in e],.9);u=high([max(x,0) for x in e],.9)
  for (part,day),g in z[z.partition!='calibration'].groupby(['partition','day']):
   g=g.sort_values(['target_slot','link']);rows=list(g.itertuples(index=False));n=len(rows);K=math.floor(.9*n)
   for method in ['Directional','Minimax']:
    def rank(i):
     rr=rows[i];alert=rr.pred<=.7;slack=(.7-rr.ref-u if alert else rr.ref-l-.7)-1e-12;worst=0 if slack>0 else 1 if alert else 5
     return (worst if method=='Minimax' else 0,-slack,i)
    selected=sorted(range(n),key=rank)[:K];fc=fa=0
    for i in selected:
     rr=rows[i];alert=rr.pred<=.7;true=rr.truth<=.7
     if alert and not true:fa+=1
     elif not alert and true:fc+=1
    row=idx.loc[(part,day,mod,h,7104,'distance','distance','matched',.9,method,5),C]
    assert tuple(row)==(n,K,fc+fa,fc,fa,n-K,5*fc+fa),(src,part,day,mod,h,method,tuple(row),(n,K,fc+fa,fc,fa,n-K,5*fc+fa))
    total+=1
 return {'aggregate_cells':len(M),'daily_rows':len(A),'scalar_rank_day_horizon_method_groups':total}
# Independent count source/geometry results; source counts are not error outcomes.
for s in ['chicago','nyc']:checks[s]=one(s)
Q=json.loads((E/'fresh_source_checks.json').read_text());assert len(Q['links'])==16 and all(q['match'] for q in Q['links']);checks['fresh_count_matches']=16
for rel in ['lion_mapmatch.json','lion_mapmatch_24b.json']:
 x=json.loads((E/rel).read_text());assert len(x['matches'])==16 and sum(q.get('pass',False) for q in x['matches'].values())==x['passes'];checks[rel]={'matches':x['passes'],'edges':len(x['edges_candidate'])}
(E/'r07_independent_qa.json').write_text(json.dumps(checks,indent=2));print(checks,flush=True)
