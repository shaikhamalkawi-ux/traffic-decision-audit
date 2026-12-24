"""Action-specific one-sided discrepancy guards and equal-tail joint comparator.
Re-read R04 frozen queries and R05 independent PEMS-BAY holdout; never fit on test.
All arithmetic checks are finite deterministic evidence, not independent trials.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]; E=P/'evidence'; F=P/'figures';EPS=1e-10
QS=(.5,.7,.8,.9,.95,1.);TS=(.6,.7,.8)
METHODS=['Always','Residual only','Direct empirical','Exact difference + budget','Local+observed-budget','Global+observed-budget','Signed reference + budget','Action-specific one-sided','Equal-tail joint']
def qhigher(a,q):return float(np.quantile(a,q,method='higher'))
def pred_release(p,r,lo,hi,t):
    a=p<=t
    return (a&(r+hi+EPS<=t))|(~a&(r-lo-EPS>t))
# Independent scalar endpoint/boundary checks on integer grid, exact arithmetic (no pad).
def exact_guard(p,r,l,u,t):return (p<=t and r+u<=t) or (p>t and r-l>t)
endpoint_checks=0
for p in range(-2,3):
 for r in range(-2,3):
  for l in range(4):
   for u in range(4):
    for t in range(-2,3):
     endpoint_checks+=1
     # Integer endpoints suffice because label is monotone on closed interval.
     agree=all((z<=t)==(p<=t) for z in [r-l,r+u])
     assert agree==exact_guard(p,r,l,u,t)
rows=[];budgets=[];primary=[];days=[];checks={}
cols=['city','partition','model','horizon_min','day','observed','prediction','reference','truth','local_bound','global_bound']
for filename in ['field_queries.csv.gz','pems_queries.csv.gz','r05_bay_queries.parquet']:
    df=pd.read_parquet(E/filename,columns=cols) if filename.endswith('parquet') else pd.read_csv(E/filename,usecols=cols)
    summary=df.groupby(['city','partition'])['observed'].agg(['size','sum'])
    for city in df.city.unique():
      cc=checks.setdefault(city,dict(test_attempted=int(summary.loc[(city,'test'),'size']),test_eligible=int(summary.loc[(city,'test'),'sum']),cal_attempted=int(summary.loc[(city,'calibration'),'size']),cal_eligible=int(summary.loc[(city,'calibration'),'sum']),groups=0,comparisons=0,nesting_violations=0,conditional_wrong=0,calibration_checks=0,zero_defect_reference_wrong=0))
      z=df[(df.city==city)&df.observed]
      cal=z[z.partition=='calibration'];test=z[z.partition=='test']
      for h in sorted(test.horizon_min.unique()):
        ref=cal[(cal.horizon_min==h)&(cal.model=='Graph reference')]
        e=(ref.truth-ref.reference).to_numpy();assert len(e)>0 and np.isfinite(e).all()
        calh={}
        for q in QS:
          b=qhigher(np.abs(e),q);l=qhigher(np.maximum(-e,0),q);u=qhigher(np.maximum(e,0),q)
          q2=(1+q)/2;lj=qhigher(np.maximum(-e,0),q2);uj=qhigher(np.maximum(e,0),q2)
          low=float((e>=-l).mean());upper=float((e<=u).mean());joint=float(((e>=-lj)&(e<=uj)).mean())
          sym=float((np.abs(e)<=b).mean());onejoint=float(((e>=-l)&(e<=u)).mean())
          assert l<=b and u<=b and lj>=l and uj>=u and min(low,upper,sym,joint)+1e-12>=q
          assert onejoint+1e-12>=max(0.,2*q-1)
          cc['calibration_checks']+=1
          calh[q]=(b,l,u,lj,uj)
          budgets.append(dict(city=city,horizon_min=h,quantile=q,n=len(e),symmetric=b,one_lower=l,one_upper=u,joint_lower=lj,joint_upper=uj,symmetric_cal_coverage=sym,one_lower_cal_coverage=low,one_upper_cal_coverage=upper,one_joint_cal_coverage=onejoint,joint_cal_coverage=joint))
        for m,g in test[test.horizon_min==h].groupby('model'):
          cg=cal[(cal.horizon_min==h)&(cal.model==m)]
          ce=np.abs((cg.truth-cg.prediction).to_numpy());assert len(ce)==len(e)
          p=g.prediction.to_numpy();r=g.reference.to_numpy();y=g.truth.to_numpy();L=g.local_bound.to_numpy();G=g.global_bound.to_numpy();D=np.abs(p-r);err=y-r;dy=g.day.to_numpy()
          assert np.isfinite(np.stack([p,r,y,L,G])).all() and (D<=L+EPS).all() and (L<=G+EPS).all()
          cc['groups']+=1
          for t in TS:
            alert=p<=t; wrong=(alert!=(y<=t))
            if m=='Graph reference' and t==.7:cc['zero_defect_reference_wrong']+=int(wrong.sum())
            def record(name,q,released,safe=None,base=None):
               nr=int(released.sum());nw=int((released&wrong).sum());fc=int((released&wrong&~alert).sum());fa=int((released&wrong&alert).sum())
               rc=int((released&safe).sum()) if safe is not None else None
               wc=int((released&safe&wrong).sum()) if safe is not None else None
               if safe is not None:cc['conditional_wrong']+=wc;assert wc==0
               row=dict(city=city,model=m,horizon_min=h,method=name,quantile=q,threshold=t,evaluable=len(g),released=nr,wrong=nw,false_clear=fc,false_alert=fa,coverage=nr/len(g),risk=nw/nr if nr else np.nan,conditional_released=rc,conditional_wrong=wc,extra_vs_signed=int((released&~base).sum()) if base is not None else None,lost_vs_signed=int((~released&base).sum()) if base is not None else None)
               rows.append(row)
               if t==.7 and q==.9 and name in METHODS[6:]:
                 primary.append(row)
                 for dd in np.unique(dy):
                    mask=dy==dd;a=released&mask;n=int(a.sum());w=int((a&wrong).sum())
                    days.append(dict(city=city,model=m,horizon_min=h,day=int(dd),method=name,eligible=int(mask.sum()),released=n,wrong=w,false_clear=int((a&wrong&~alert).sum()),false_alert=int((a&wrong&alert).sum())))
            record('Always',0,np.ones(len(g),bool))
            record('Residual only',0,(p+L+EPS<=t)|(p-L-EPS>t))
            for q,(b,l,u,lj,uj) in calh.items():
              cb=qhigher(ce,q);safesym=np.abs(err)<=b
              glob=(p+G+b+EPS<=t)|(p-G-b-EPS>t);loc=(p+L+b+EPS<=t)|(p-L-b-EPS>t);ex=(p+D+b+EPS<=t)|(p-D-b-EPS>t)
              sg=pred_release(p,r,b,b,t);act=pred_release(p,r,l,u,t);jt=pred_release(p,r,lj,uj,t)
              safeact=np.where(alert,err<=u,err>=-l);safejt=(err>=-lj)&(err<=uj)
              # Each condition refers to an observation discrepancy, not to the sign/label decision itself.
              bad=int((glob&~loc).sum()+(loc&~ex).sum()+(ex&~sg).sum()+(sg&~act).sum()+(jt&~act).sum())
              cc['comparisons']+=len(g);cc['nesting_violations']+=bad;assert bad==0
              record('Direct empirical',q,(p+cb<=t)|(p-cb>t))
              record('Global+observed-budget',q,glob,safesym);record('Local+observed-budget',q,loc,safesym);record('Exact difference + budget',q,ex,safesym)
              record('Signed reference + budget',q,sg,safesym,sg);record('Action-specific one-sided',q,act,safeact,sg);record('Equal-tail joint',q,jt,safejt,sg)
      print('verified',city,cc,flush=True)
    del df, z,cal,test
d=pd.DataFrame(rows);d.to_csv(E/'r05_metrics.csv',index=False)
pd.DataFrame(budgets).to_csv(E/'r05_budget_audit.csv',index=False)
pd.DataFrame(primary).to_csv(E/'r05_primary_accounting.csv',index=False)
pd.DataFrame(days).to_csv(E/'r05_day.csv',index=False)
# Explicitly recheck frozen R04 primary signed counts, independent of R05 result.
prior=pd.read_csv(E/'signed_primary_accounting.csv')
p=d[(d.threshold==.7)&(d['quantile']==.9)&(d.method=='Signed reference + budget')&(d.city!='bay')]
j=p.merge(prior,on=['city','model','horizon_min'],validate='one_to_one')
assert len(j)==36 and (j.released==j.signed_release).all() and (j.wrong==j.signed_wrong).all() and (j.conditional_released==j.conditional_signed_releases).all()
assert len(d)==6336 and not d.duplicated(['city','model','horizon_min','method','quantile','threshold']).any()
qa=dict(endpoint_checks=endpoint_checks,prior_r04_primary_groups_reproduced=len(j),aggregate_cells=len(d),sources=checks,total_comparisons=sum(x['comparisons'] for x in checks.values()),nesting_violations=sum(x['nesting_violations'] for x in checks.values()),conditional_wrong=sum(x['conditional_wrong'] for x in checks.values()))
(E/'r05_audit_qa.json').write_text(json.dumps(qa,indent=2)+'\n')
pk=d[(d.threshold==.7)&((d['quantile']==.9)|(d['quantile']==0))].groupby(['city','model','method'])[['evaluable','released','wrong','false_clear','false_alert']].sum().reset_index()
pk['coverage']=pk.released/pk.evaluable;pk['risk']=pk.wrong/pk.released.replace(0,np.nan);pk.to_csv(E/'r05_main_summary.csv',index=False)
print(pk[pk.model=='Local neural'].to_string(index=False),flush=True);print(json.dumps(qa,indent=2),flush=True)
# Four-panel paired risk-coverage curves with common fixed thresholds, not selective tuning.
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,4,figsize=(7.2,2.6),sharey=False)
styles={'Signed reference + budget':('#333','o','Signed symmetric'),'Action-specific one-sided':('#a31e42','P','Action-specific'),'Equal-tail joint':('#147f76','s','Equal-tail joint'),'Direct empirical':('#a76727','v','Direct empirical')}
for ax,city,nm in zip(axs,['sz','los','pems','bay'],['Shenzhen','Los-loop','PeMSD7(M)','PEMS-BAY']):
 for method,(color,mark,lab) in styles.items():
    a=d[(d.city==city)&(d.model=='Local neural')&(d.method==method)&(d.threshold==.7)].groupby('quantile')[['released','wrong','evaluable']].sum()
    cov=100*a.released/a.evaluable;risk=100*a.wrong/a.released.replace(0,np.nan)
    ax.plot(cov,risk,c=color,marker=mark,ms=3,lw=1,label=lab)
    if np.isfinite(risk.loc[.9]):ax.scatter(cov.loc[.9],risk.loc[.9],edgecolors=color,facecolors='none',s=35,lw=1)
 ax.set_title(nm);ax.set_xlabel('Coverage (%)');ax.grid(alpha=.18);ax.set_xlim(-3,103)
axs[0].set_ylabel('Wrong / released (%)');handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.015))
fig.tight_layout(rect=[0,.17,1,1]);fig.savefig(F/'r05_risk_coverage.pdf',bbox_inches='tight');plt.close(fig)
