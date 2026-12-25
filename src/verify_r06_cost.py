"""Independent scalar re-read of exact-count cost policies plus full aggregate accounting."""
import csv,math,json
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1];E=P/'evidence'
D=pd.read_csv(E/'r06_quota_daily.csv');M=pd.read_csv(E/'r06_quota_metrics.csv');A=pd.read_csv(E/'r06_quota_calibration.csv')
assert (D.released+D.held==D.eligible).all() and (D.wrong==D.false_clear+D.false_alert).all() and (D.cost==5*D.false_clear+D.false_alert).all()
keys=['source','model','seed','horizon','mode','target','rule'];cols=['eligible','released','held','wrong','false_clear','false_alert','cost'];x=D.groupby(keys,as_index=False)[cols].sum();j=x.merge(M,on=keys,suffixes=('_x','_m'),validate='one_to_one');assert len(j)==len(M)==len(x)
for c in cols:assert (j[c+'_x']==j[c+'_m']).all()
assert (A.calibration_released>=A.target*A.calibration_eligible-1e-9).all()
checks=0
index_keys=['source','model','seed','horizon','day','mode','target','rule']
lookup=D.set_index(index_keys,verify_integrity=True)
def high(x,q):return sorted(x)[math.ceil((len(x)-1)*q)]
for src in D.source.unique():
 f=E/f'r06_{src}_queries.parquet';df=pd.read_parquet(f,filters=[('model','in',['Graph reference','MLP']),('seed','in',[0,7104]),('horizon','==',60)])
 r=df[(df.partition=='calibration')&(df.model=='Graph reference')&df.eligible]
 err=[float(y)-float(z) for y,z in zip(r.truth,r.ref)];lo=high([max(-z,0) for z in err],.90);hi=high([max(z,0) for z in err],.90)
 te=df[(df.partition=='test')&(df.model=='MLP')&df.eligible]
 for day,g in te.groupby('day'):
  g=g.sort_values(['origin','zone']);records=list(zip(g.pred,g.ref,g.truth))
  for target in [.90,.95]:
   for rule in ['Action-specific','Cost minimax']:
    def rank(i):
     p,r,y=records[i];a=p<=.70;sl=(.70-r-hi-1e-12 if a else r-lo-.70-1e-12);cat=(0 if sl>0 else 1 if a else 5) if rule=='Cost minimax' else 0;return cat,-sl,i
    k=math.floor(target*len(g));ii=sorted(range(len(g)),key=rank)[:k];fc=sum(records[i][0]>.7 and records[i][2]<=.7 for i in ii);fa=sum(records[i][0]<=.7 and records[i][2]>.7 for i in ii)
    z=lookup.loc[(src,'MLP',7104,60,day,'matched_day',target,rule)];assert (k,fc,fa)==(z.released,z.false_clear,z.false_alert);checks+=1
 print(src,'scalar matched counts verified',flush=True)
out={'full_daily_rows':len(D),'full_aggregate_cells':len(M),'calibration_rows':len(A),'independent_scalar_day_rule_checks':checks,'status':'PASS'}
(E/'r06_independent_qa.json').write_text(json.dumps(out,indent=2));print(out)
