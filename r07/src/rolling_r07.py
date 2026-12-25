from pathlib import Path
import numpy as np,pandas as pd,json,math,sys
from audit_r07 import q,sco,counts,metrics,COUNTS
P=Path(__file__).resolve().parents[1];E=P/'results'
def run(src):
 d=pd.read_parquet(E/f'r07_{src}_queries.parquet');d=d[d.eligible&(d.pred_graph=='distance')&(d.ref_graph=='distance')];rows=[]
 for (model,seed,h),z in d.groupby(['model','seed','horizon'],sort=False):
  c=z[z.partition=='calibration'];e=(c.truth-c.ref).to_numpy();b=q(abs(e));l=q(np.maximum(-e,0));u=q(np.maximum(e,0));err=abs(c.truth-c.pred).to_numpy();k=math.ceil((len(err)+1)*.9);cf=np.sort(err)[k-1] if k<=len(err) else np.inf
  hist=[(day,(s.truth-s.ref).to_numpy()) for day,s in c.groupby('day',sort=True)]
  for (day,part),s in z[z.partition!='calibration'].groupby(['day','partition'],sort=True):
   assert all(day0<day for day0,_ in hist)
   roll=np.concatenate([e0 for day0,e0 in hist[-14:]]) if hist else np.array([])
   rl=q(np.maximum(-roll,0)) if len(roll) else np.inf;ru=q(np.maximum(roll,0)) if len(roll) else np.inf
   p=s.pred.to_numpy();r=s.ref.to_numpy();y=s.truth.to_numpy();a=p<=.7
   rules={'Fixed directional':np.where(a,.7-r-u,r-l-.7)>1e-12,'Rolling directional':np.where(a,.7-r-ru,r-rl-.7)>1e-12,'Finite-rank direct':abs(p-.7)-cf>1e-12}
   for method,rel in rules.items():rows.append([src,part,day,model,seed,h,method]+list(counts(p,y,rel)))
   hist.append((day,y-r))
 cols=['source','partition','day','model','seed','horizon','method']+COUNTS;D=pd.DataFrame(rows,columns=cols);D.to_parquet(E/f'r07_{src}_rolling_daily.parquet',index=False)
 M=metrics(D.groupby(['source','partition','model','horizon','method'],as_index=False)[COUNTS].sum());M.to_csv(E/f'r07_{src}_rolling_metrics.csv',index=False);print(src,len(D),'completed-day only')
for s in sys.argv[1:] or ['nyc','chicago']:run(s)
