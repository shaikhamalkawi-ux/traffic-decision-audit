"""Chronological adaptive and daily-block discrepancy guards; equal release counts."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,math
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];E=P/'evidence';F=P/'figures';F.mkdir(exist_ok=True)
Q=.90; T=.70; PAD=1e-12; W=14
rules=['Always','Forecast margin','Signed symmetric','Action-specific','Rolling directional','Daily-block maximum']
def eq_quant(x,q):return float(np.quantile(x,q,method='higher'))
def tail(e,q):
 return eq_quant(np.maximum(-e,0),q),eq_quant(np.maximum(e,0),q)
def rank_bound(scores,q):
 n=len(scores);k=math.ceil((n+1)*q)
 return float(np.sort(scores)[k-1]) if k<=n else float('inf')
def slack(p,r,l,u):
 alert=p<=T
 return np.where(alert,T-r-u-PAD,r-l-T-PAD)
def counts(w,release,cond,clear,err):
 return dict(eligible=len(w),released=int(release.sum()),wrong=int((w&release).sum()),false_clear=int((w&release&clear).sum()),false_alert=int((w&release&~clear).sum()),conditional_released=int((cond&release).sum()),conditional_wrong=int((cond&w&release).sum()),abs_error_sum=float(err.sum()))
def topk(score,allowed,k):
 # Stable order, unique origin/zone already sorted; no outcome input.
 idx=np.flatnonzero(allowed);out=np.zeros(len(score),bool)
 if k: out[idx[np.argsort(-score[idx],kind='stable')[:k]]]=True
 assert out.sum()==k
 return out
daily=[];equal=[];budget=[];summ=[];blocks=[];source_qa={}
sources=[s for s in ['uk','bay','nyc'] if (E/f'r06_{s}_queries.parquet').exists()]
for source in sources:
 f=E/f'r06_{source}_queries.parquet';df=pd.read_parquet(f,columns=['partition','model','seed','horizon','day','origin','zone','eligible','pred','ref','truth'])
 for c in ['partition','model','zone']:df[c]=df[c].astype('category')
 df=df[df.eligible].copy();df['day']=df.day.astype(int);ref=df[df.model=='Graph reference'];assert len(ref)>0;test_group=df[df.partition=='test'].groupby(['horizon','day'],sort=False)
 qa={'queries':int(len(df)),'static_release_nesting_failures':0,'conditional_wrong':0,'matching_count_failures':0,'rolling_lookahead_failures':0,'groups':0}
 for h in sorted(df.horizon.unique()):
  rr=ref[ref.horizon==h];cal=rr[rr.partition=='calibration'];test=rr[rr.partition=='test'];caldays=sorted(cal.day.unique());testdays=sorted(test.day.unique());assert max(caldays)<min(testdays)
  e0=(cal.truth-cal.ref).to_numpy();b=eq_quant(abs(e0),Q);l,u=tail(e0,Q);assert max(l,u)<=b+PAD
  allr=pd.concat([cal,test]);day_errors={int(d):(x.truth-x.ref).to_numpy() for d,x in allr.groupby('day')};histdays=sorted(day_errors)
  for day in testdays:
   hist=[d for d in histdays if d<day][-W:];assert len(hist)>0 and max(hist)<day
   ee=np.concatenate([day_errors[d] for d in hist]);rl,ru=tail(ee,Q);db=rank_bound(np.array([abs(day_errors[d]).max() for d in hist]),Q)
   ecur=day_errors[day];blocks.append({'source':source,'horizon':h,'day':int(day),'history_days':len(hist),'last_history_day':int(max(hist)),'block_bound':db,'day_max_error':float(abs(ecur).max()),'block_covered':bool(abs(ecur).max()<=db+PAD),'static_joint_fraction':float(np.mean(abs(ecur)<=b)),'rolling_joint_fraction':float(np.mean((ecur>=-rl)&(ecur<=ru)))})
   budget.append({'source':source,'horizon':h,'day':int(day),'static_symmetric':b,'static_lower':l,'static_upper':u,'rolling_lower':rl,'rolling_upper':ru,'day_block':db,'history_first':int(hist[0]),'history_last':int(hist[-1])})
   dd=test_group.get_group((h,day))
   for (m,seed),z in dd.groupby(['model','seed'],observed=True):
    z=z.sort_values(['origin','zone']);p=z.pred.to_numpy();r=z.ref.to_numpy();y=z.truth.to_numpy();n=len(z);e=y-r;w=(p<=T)!=(y<=T);clear=p>T;err=abs(p-y)
    s=slack(p,r,b,b);a=slack(p,r,l,u);v=slack(p,r,rl,ru);d=slack(p,r,db,db);marg=abs(p-T);assert not ((s>0)&(a<=0)).any()
    rec={'source':source,'horizon':int(h),'day':int(day),'model':m,'seed':int(seed)}
    cs=abs(e)<=b;ca=np.where(clear,e>=-l,e<=u);cv=np.where(clear,e>=-rl,e<=ru);cd=abs(e)<=db
    for method,score,release,cond in [('Always',marg,np.ones(n,bool),np.zeros(n,bool)),('Signed symmetric',s,s>0,cs),('Action-specific',a,a>0,ca),('Rolling directional',v,v>0,cv),('Daily-block maximum',d,d>0,cd)]:
     c=counts(w,release,cond,clear,err);assert not c['conditional_wrong'];daily.append({**rec,'rule':method,**c});qa['conditional_wrong']+=c['conditional_wrong'];assert not (method=='Daily-block maximum' and abs(ecur).max()<=db+PAD and c['wrong']>0)
    # Offline matched count: k=min of the three eligible certified release sets, not based on truth.
    # Marginal comparator is original forecast confidence, not a certificate.
    k=min(int((score>0).sum()) for score in (s,a,v))
    for method,score,allow,cond in [('Forecast margin',marg,np.ones(n,bool),np.zeros(n,bool)),('Signed symmetric',s,s>0,cs),('Action-specific',a,a>0,ca),('Rolling directional',v,v>0,cv)]:
     release=topk(score,allow,k);c=counts(w,release,cond,clear,err);assert c['released']==k and c['conditional_wrong']==0;equal.append({**rec,'rule':method,**c})
    qa['groups']+=1
 source_qa[source]=qa;print(source,qa,flush=True)
 del df,test_group,ref
D=pd.DataFrame(daily);M=pd.DataFrame(equal);B=pd.DataFrame(budget);C=pd.DataFrame(blocks)
for x,name in [(D,'daily'),(M,'equal_daily'),(B,'budgets'),(C,'block_coverage')]:x.to_csv(E/f'r06_{name}.csv',index=False)
cols=['eligible','released','wrong','false_clear','false_alert','conditional_released','conditional_wrong','abs_error_sum']
def aggregate(df,group):
 a=df.groupby(group,as_index=False)[cols].sum();a['coverage']=a.released/a.eligible;a['risk']=a.wrong/a.released.replace(0,np.nan);a['mae']=a.abs_error_sum/a.eligible;return a
A=aggregate(D,['source','model','seed','horizon','rule']);G=aggregate(M,['source','model','seed','horizon','rule'])
A.to_csv(E/'r06_metrics.csv',index=False);G.to_csv(E/'r06_equal_metrics.csv',index=False)
S=aggregate(D,['source','model','seed','rule']);J=aggregate(M,['source','model','seed','rule']);S.to_csv(E/'r06_summary.csv',index=False);J.to_csv(E/'r06_equal_summary.csv',index=False)
assert (G.groupby(['source','model','seed','horizon']).released.nunique()==1).all()
# Day-level coverage rank theorem: for every permutation of n distinct scores and uniform heldout index,
# count of heldout scores <= ceil((n+1)q)-th calibration score equals rank/(n+1). Ties are conservative.
checks=0
for n in range(1,61):
 for q in [.5,.7,.8,.9,.95,1.]:
  s=np.arange(n+1,dtype=float);hits=sum(s[i]<=rank_bound(np.delete(s,i),q) for i in range(n+1));assert hits>=math.ceil(q*(n+1));checks+=n+1
qa={'sources':source_qa,'rank_theorem_distinct_leave_one_out_checks':checks,'summary_cells':len(A),'equal_cells':len(G),'daily_cells':len(D),'equal_daily_cells':len(M),'block_days_horizons':len(C),'zero_conditional_wrong':bool(D.conditional_wrong.sum()==0 and M.conditional_wrong.sum()==0),'matching_count_exact':True,'q':Q,'tau':T,'rolling_completed_days':W,'same_k_is_offline_not_operational':True}
(E/'r06_audit_qa.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2),flush=True)
# Plot family-seed mean rates, not pooling as independently sampled evidence.
fig,axs=plt.subplots(len(sources),2,figsize=(8,2.7*len(sources)),layout='constrained')
for i,src in enumerate(sources):
 for j,(df,rs) in enumerate([(S,['Signed symmetric','Action-specific','Rolling directional','Daily-block maximum']),(J,['Forecast margin','Signed symmetric','Action-specific','Rolling directional'])]):
  ax=axs[i,j]
  for fam,col in [('MLP','#155ca0'),('Histogram GBDT','#cc632b')]:
   a=df[(df.source==src)&(df.model==fam)&df.rule.isin(rs)]
   for k,r in enumerate(rs):
    z=a[a.rule==r];yp=100*z.risk.to_numpy();xp=100*z.coverage.to_numpy()
    ax.scatter(xp,yp,c=col,marker=['o','s','^','D'][k],s=25,alpha=.85)
  ax.set_title({'uk':'UK WebTRIS','bay':'PEMS-BAY','nyc':'NYC DOT'}[src]+(' — native' if j==0 else ' — matched count'),fontsize=9);ax.set_xlabel('Release coverage (%)');ax.set_ylabel('Wrong / released (%)');ax.grid(alpha=.2)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],marker='o',color='#155ca0',linestyle='',label='MLP'),Line2D([0],[0],marker='o',color='#cc632b',linestyle='',label='Histogram GBDT'),Line2D([0],[0],marker='o',color='black',linestyle='',label='Symmetric/native; confidence/matched'),Line2D([0],[0],marker='s',color='black',linestyle='',label='Action/native; symmetric/matched'),Line2D([0],[0],marker='^',color='black',linestyle='',label='Rolling/native; action/matched'),Line2D([0],[0],marker='D',color='black',linestyle='',label='Block/native; rolling/matched')],loc='outside lower center',ncol=2,fontsize=6)
fig.savefig(F/'r06_risk_coverage.pdf');plt.close(fig)
print(S.to_string(index=False),flush=True);print(J.to_string(index=False),flush=True)
