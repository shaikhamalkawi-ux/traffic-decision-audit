"""Calibration-only directional uncertainty, matched daily quotas, and paired day-block uncertainty."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,math
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
P=Path(__file__).resolve().parents[1];O=P/'results';TAU=.70
REFS=['ref_directed','ref_symmetric','ref_isolated']
def budgets(c,t,cond=False):
 lo=[];hi=[]
 for r in REFS:
  d=c.truth.to_numpy()-c[r].to_numpy()
  L=max(0,float(np.quantile(-d,.9,method='higher')));U=max(0,float(np.quantile(d,.9,method='higher')))
  lower=np.full(len(t),L);upper=np.full(len(t),U)
  if cond:
   for k in [-1,0,1]:
    dc=d[c.issue_stratum.to_numpy()==k];mask=t.issue_stratum.to_numpy()==k
    if len(dc)>=200:lower[mask]=max(0,np.quantile(-dc,.9,method='higher'));upper[mask]=max(0,np.quantile(dc,.9,method='higher'))
  lo.append(t[r].to_numpy()-lower);hi.append(t[r].to_numpy()+upper)
 return np.array(lo),np.array(hi)
def policies(c,t,ratio):
 lo,hi=budgets(c,t);cl,ch=budgets(c,t,True)
 p=t.pred.to_numpy();y=t.truth.to_numpy();alert=p<=TAU;wrong=(y<=TAU)!=alert
 def get(l,u,mode):
  s=np.where(alert,TAU-u,l-TAU);cost=np.where(s>1e-12,0,np.where(alert,1,ratio))
  return (s,np.zeros(len(s)) if mode=='directional' else cost, (y<l)|(y>u))
 return {'Direct':(abs(p-TAU),np.zeros(len(p)),np.zeros(len(p),bool)),
 'Directional':get(lo[0],hi[0],'directional'),'Minimax':get(lo[0],hi[0],'cost'),
 'Volume-minimax':get(cl[0],ch[0],'cost'),
 'Union-minimax':get(lo.min(0),hi.max(0),'cost'),
 'Union-volume-minimax':get(cl.min(0),ch.max(0),'cost'),
 'Symmetric-minimax':get(lo[1],hi[1],'cost'),'Isolated-minimax':get(lo[2],hi[2],'cost')}
def run(src):
 f=pq.ParquetFile(O/f'{src}_queries.parquet');rows=[];pred=[];strict=[];caldep=[];verify=0
 assert f.num_row_groups%2==0
 for k in range(0,f.num_row_groups,2):
  c0=f.read_row_group(k).to_pandas();t0=f.read_row_group(k+1).to_pandas()
  assert set(c0.partition)=={'calibration'} and set(t0.partition)=={'test'}
  key={v:t0[v].iloc[0] for v in ['source','family','variant','seed']}
  for h in [15,30,60]:
   c=c0[(c0.horizon==h)&c0.eligible].reset_index(drop=True);t=t0[(t0.horizon==h)&t0.eligible].reset_index(drop=True)
   assert len(c)>0 and len(t)>0 and c.day.max()<t.day.min()
   a=t.pred.to_numpy()<=TAU;y=t.truth.to_numpy()<=TAU;fc=(~a)&y;fa=a&(~y)
   pred.append({**key,'horizon':h,'n':len(t),'mae':np.mean(abs(t.pred-t.truth)),'rmse':np.sqrt(np.mean((t.pred-t.truth)**2)),'all_wrong':int((fc|fa).sum()),'all_fc':int(fc.sum()),'all_fa':int(fa.sum()),'issue_high':int((t.issue_stratum==1).sum()),'target_high':int((t.target_stratum==1).sum())})
   for ratio in ([1,2,5,10] if key['family']=='HGB' and key['variant']=='directed_volume' else [5]):
    pol=policies(c,t,ratio);cpo=policies(c,c,ratio) if ratio==5 else {}
    for name,(sl,cost,miss) in pol.items():
     if ratio!=5 and name not in ['Direct','Minimax','Volume-minimax','Union-volume-minimax']:continue
     if ratio==5 and name!='Direct':
      keep=sl>1e-12
      strict.append({**key,'horizon':h,'method':name,'eligible':len(t),'released':int(keep.sum()),'fc':int(fc[keep].sum()),'fa':int(fa[keep].sum()),'miscover':int(miss.sum())})
      cs,cc,_=cpo[name];ordering=np.lexsort((np.arange(len(c)),-cs,cc));cut=ordering[max(0,math.floor(.9*len(c))-1)]
      keep=(cost<cc[cut])|((cost==cc[cut])&(sl>=cs[cut]))
      caldep.append({**key,'horizon':h,'method':name,'eligible':len(t),'released':int(keep.sum()),'fc':int(fc[keep].sum()),'fa':int(fa[keep].sum())})
     for day,idx in t.groupby('day',sort=True).indices.items():
      idx=np.asarray(idx);order=idx[np.lexsort((idx,-sl[idx],cost[idx]))]
      for q in ([.5,.7,.9,.95] if key['family']=='HGB' and key['variant']=='directed_volume' and name in ['Direct','Minimax','Volume-minimax','Union-volume-minimax'] else [.9]):
       n=math.floor(q*len(idx));sel=order[:n];f1=int(fc[sel].sum());f2=int(fa[sel].sum())
       assert n==len(sel) and f1+f2<=n
       if verify<250:
        expected=sorted(idx,key=lambda i:(float(cost[i]),-float(sl[i]),int(i)))[:n];assert np.array_equal(sel,expected);verify+=1
       rows.append({**key,'horizon':h,'method':name,'ratio':ratio,'quota':q,'day':day,'eligible':len(idx),'released':n,'fc':f1,'fa':f2,'held':len(idx)-n,'cost':ratio*f1+f2,'interval_miss':int(miss[idx].sum()) if name!='Direct' else -1})
  print(src,key,'done',flush=True)
 d=pd.DataFrame(rows);d.to_csv(O/f'{src}_daily.csv.gz',index=False,compression='gzip')
 pd.DataFrame(pred).to_csv(O/f'{src}_predictive.csv',index=False)
 for name,r in [('strict',strict),('calibrated_cutoff',caldep)]:pd.DataFrame(r).to_csv(O/f'{src}_{name}.csv',index=False)
 g=['source','family','variant','horizon','method','ratio','quota'];a=d.groupby(g,as_index=False)[['eligible','released','fc','fa','held','cost','interval_miss']].sum()
 a['coverage']=a.released/a.eligible;a['risk']=(a.fc+a.fa)/a.released;a['fc_per1000_eligible']=1000*a.fc/a.eligible;a['cost_per1000_eligible']=1000*a.cost/a.eligible;a['interval_miscover']=np.where(a.method=='Direct',np.nan,a.interval_miss/a.eligible);a.to_csv(O/f'{src}_aggregate.csv',index=False)
 b=d[(d.family=='HGB')&(d.variant=='directed_volume')&(d.ratio==5)&(d.quota==.9)];out=[];rng=np.random.default_rng(808)
 for h in [30,60]:
  x=b[b.horizon==h].groupby(['day','method'])[['eligible','cost','fc','released']].sum().reset_index()
  for comp,base in [('Volume-minimax','Minimax'),('Union-volume-minimax','Volume-minimax'),('Union-volume-minimax','Direct'),('Minimax','Direct')]:
   m=x[x.method==comp].set_index('day');n=x[x.method==base].set_index('day');assert m.index.equals(n.index) and np.array_equal(m.eligible,n.eligible) and np.array_equal(m.released,n.released)
   diff=(m.cost-n.cost).to_numpy();den=m.eligible.to_numpy();fd=(m.fc-n.fc).to_numpy();N=len(den)
   for size in [1,3,7]:
    rr=np.concatenate([(rng.integers(0,N,(1500,1))+np.arange(size)[None,:])%N for _ in range(math.ceil(N/size))],axis=1)[:,:N];dist=1000*diff[rr].sum(1)/den[rr].sum(1);fc_dist=1000*fd[rr].sum(1)/den[rr].sum(1)
    out.append({'source':src,'horizon':h,'method':comp,'baseline':base,'block_days':size,'days':N,'replicates':1500,'delta_cost_per1000':1000*diff.sum()/den.sum(),'ci_low':np.quantile(dist,.025),'ci_high':np.quantile(dist,.975),'delta_fc_per1000':1000*fd.sum()/den.sum(),'fc_ci_low':np.quantile(fc_dist,.025),'fc_ci_high':np.quantile(fc_dist,.975)})
 pd.DataFrame(out).to_csv(O/f'{src}_bootstrap.csv',index=False)
 (O/f'{src}_audit_qa.json').write_text(json.dumps({'scalar_order_checks':verify,'daily_rows':len(d),'aggregate_rows':len(a),'quota_accounting':bool((d.eligible==d.released+d.held).all()),'loss_accounting':bool((d.cost==d.ratio*d.fc+d.fa).all()),'configuration_pairs':f.num_row_groups//2},indent=2))
 print(src,'AUDIT DONE',len(d),len(a),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
