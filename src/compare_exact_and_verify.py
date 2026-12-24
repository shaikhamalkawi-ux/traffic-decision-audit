"""Add exact signed-disagreement comparator to the frozen field run; independently verify query accounting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];E=P/'evidence';F=P/'figures'
q=pd.read_csv(E/'field_queries.csv.gz');c=pd.read_csv(E/'field_calibration_budgets.csv');m=pd.read_csv(E/'field_metrics.csv');
t=q[(q.partition=='test')&q.observed].copy()
assert len(t)==316040 and len(q[q.partition=='test'])==339072
assert t.groupby(['city','model']).size().to_dict()=={(c,m):n for c,n in [('sz',49823),('los',29187)] for m in ('Persistence','Diurnal','Graph reference','Local neural')}
# Audit the stored numerical identity and both bounds independently from the metrics routine.
assert np.allclose(t.model_disagreement,abs(t.prediction-t.reference),rtol=0,atol=1e-12)
assert np.allclose(t.observed_model_mismatch,abs(t.reference-t.truth),rtol=0,atol=1e-12)
assert np.allclose(t.field_error,abs(t.prediction-t.truth),rtol=0,atol=1e-12)
assert (t.model_disagreement<=t.local_bound+1e-10).all() and (t.local_bound<=t.global_bound+1e-10).all()
assert (t.field_error<=t.local_bound+t.observed_model_mismatch+1e-10).all()
rows=[]
for (city,model,h),a in t.groupby(['city','model','horizon_min']):
    for _,b in c[(c.city==city)&(c.horizon_min==h)&(c.model=='shared')].iterrows():
        rad=a.model_disagreement+b.budget+1e-10
        for tau in [.6,.7,.8]:
            release=(a.prediction+rad<=tau)|(a.prediction-rad>tau)
            wrong=release&((a.prediction<=tau)!=(a.truth<=tau))
            nr=int(release.sum());nw=int(wrong.sum())
            rows.append(dict(city=city,model=model,horizon_min=h,method='Exact difference + budget',quantile=b['quantile'],threshold=tau,evaluable=len(a),released=nr,wrong=nw,false_clear=int((wrong&(a.prediction>tau)).sum()),false_alert=int((wrong&(a.prediction<=tau)).sum()),coverage=nr/len(a),risk=nw/nr if nr else np.nan,interval_misses=int((a.field_error>rad+1e-10).sum())))
ex=pd.DataFrame(rows);ex.to_csv(E/'field_exact_comparator.csv',index=False)
# Ensure counts agree with stored test metrics for chosen method at all city/model/horizon combinations.
for _,b in m[(m.threshold==.7)&(m.method=='Local+observed-budget')&(m['quantile']==.9)].iterrows():
    a=t[(t.city==b.city)&(t.model==b.model)&(t.horizon_min==b.horizon_min)]
    bud=c[(c.city==b.city)&(c.horizon_min==b.horizon_min)&(c.model=='shared')&(c['quantile']==.9)].budget.iloc[0]
    rad=a.local_bound+bud+1e-10; release=(a.prediction+rad<=.7)|(a.prediction-rad>.7); wrong=release&((a.prediction<=.7)!=(a.truth<=.7))
    assert (int(release.sum()),int(wrong.sum()),len(a))==(b.released,b.wrong,b.evaluable)
# Conditional field-release implication: zero violations when realized reference mismatch is within budget.
viol=0; wrongs=0; safe_releases=0
for (city,model,h),a in t.groupby(['city','model','horizon_min']):
    bud=c[(c.city==city)&(c.horizon_min==h)&(c.model=='shared')&(c['quantile']==.9)].budget.iloc[0]
    rad=a.local_bound+bud+1e-10
    release=(a.prediction+rad<=.7)|(a.prediction-rad>.7)
    wrong=release&((a.prediction<=.7)!=(a.truth<=.7)); safe=a.observed_model_mismatch<=bud
    viol+=int((wrong&safe).sum());wrongs+=int(wrong.sum());safe_releases+=int((safe&release).sum())
assert viol==0
qa={'test_attempted':339072,'test_eligible':316040,'recomputed_local_metric_groups':24,'conditional_release_violations':viol,'releases_with_mismatch_within_budget':safe_releases,'wrong_releases_with_mismatch_outside_budget':wrongs,'max_local_minus_global':float((t.local_bound-t.global_bound).max()),'max_disagreement_minus_local':float((t.model_disagreement-t.local_bound).max())}
(E/'field_independent_accounting.json').write_text(json.dumps(qa,indent=2)+'\n')
print(qa)
allm=pd.concat([m,ex],ignore_index=True)
summary=allm[(allm.threshold==.7)&((allm['quantile']==.9)|(allm['quantile']==0))].groupby(['city','model','method'])[['evaluable','released','wrong']].sum();summary['coverage']=summary.released/summary.evaluable;summary['risk']=summary.wrong/summary.released;summary.to_csv(E/'field_main_with_exact.csv');print(summary.loc[(slice(None),'Local neural',slice(None)),:].to_string())
# Fixed quantile risk--coverage curves. Distinguish exact model difference from the absolute contribution bound.
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),sharey=True)
methods={'Direct empirical':('#ad6426','o','Direct empirical'), 'Exact difference + budget':('#74399a','v','Exact + budget'), 'Local+observed-budget':('#147f76','s','Local + budget'), 'Global+observed-budget':('#496f9b','^','Global + budget')}
for ax,city,name in zip(axs,['sz','los'],['Shenzhen','Los Angeles']):
    dat=allm[(allm.city==city)&(allm.model=='Local neural')&(allm.threshold==.7)]
    for met,(color,mark,label) in methods.items():
        g=dat[dat.method==met].groupby('quantile')[['released','wrong','evaluable']].sum(); cov=100*g.released/g.evaluable; risk=100*g.wrong/g.released.replace(0,np.nan)
        ax.plot(cov,risk,c=color,marker=mark,lw=1.3,ms=4,label=label)
        if np.isfinite(risk.loc[.9]):ax.scatter(cov.loc[.9],risk.loc[.9],edgecolors=color,s=64,facecolors='none',lw=1.2)
    for met,mark,color in [('Always','x','#333333'),('Residual only','D','#9d3e51')]:
        g=dat[dat.method==met];nr=g.released.sum();ax.scatter(100*nr/g.evaluable.sum(),100*g.wrong.sum()/nr,c=color,marker=mark,label=met,s=35)
    ax.set_title(name);ax.set_xlabel('Released / eligible (%)');ax.grid(alpha=.2);ax.set_xlim(-3,103)
axs[0].set_ylabel('Wrong / released (%)'); handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=8.2,bbox_to_anchor=(.5,-.024));fig.tight_layout(rect=[0,.18,1,1]);fig.savefig(F/'field_risk_coverage.pdf',bbox_inches='tight');plt.close(fig)
