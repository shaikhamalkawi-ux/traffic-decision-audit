"""R04: exact signed-reference label preservation and maximality under the discrepancy interval.
Re-read the complete archived query records; no model refits or retrospective selection.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import numpy as np, pandas as pd, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];E=P/'evidence';F=P/'figures'
EPS=1e-10
def intervals(p,r,b,t):
    # No label replacement. Return the original prediction label only when every
    # possible observation in the padded reference interval has that label.
    alg=p<=t; return (alg&(r+b+EPS<=t))|(~alg&(r-b-EPS>t))
# Symbolic edge and finite-grid checks, including equality and opposite labels.
assert intervals(np.array([.6]),np.array([.5]),.1,.7)[0]
assert not intervals(np.array([.8]),np.array([.5]),.1,.7)[0]
assert not intervals(np.array([.7]),np.array([.7]),0,.7)[0] # padding deliberately holds exact boundary
rows=[]; primary=[]; qa={}; exact=[];daily=[]
for filename,calname in [('field_queries.csv.gz','field_calibration_budgets.csv'),('pems_queries.csv.gz','pems_calibration.csv')]:
    # Load only needed columns; stored reference and identity were verified in run.
    cols=['city','partition','model','horizon_min','day','observed','prediction','reference','truth','local_bound','global_bound','model_disagreement','observed_model_mismatch']
    t=pd.read_csv(E/filename,usecols=cols);t=t[(t.partition=='test')&t.observed].copy()
    c=pd.read_csv(E/calname)
    for (city,model,h),g in t.groupby(['city','model','horizon_min']):
        p=g.prediction.to_numpy(); r=g.reference.to_numpy(); y=g.truth.to_numpy(); L=g.local_bound.to_numpy(); G=g.global_bound.to_numpy(); d=np.abs(p-r); mm=np.abs(r-y)
        assert np.allclose(d,g.model_disagreement,atol=1e-12,rtol=0)
        assert np.allclose(mm,g.observed_model_mismatch,atol=1e-12,rtol=0)
        assert np.all(d<=L+EPS) and np.all(L<=G+EPS)
        check=qa.setdefault(city,dict(groups=0,comparisons=0,nesting_violations=0,conditional_wrong=0,conditional_releases=0,primary_releases=0,primary_wrong=0,primary_budget_exceedance_releases=0,primary_label_conflict_holds=0,primary_budget_boundary_holds=0,test_eligible=0,strict_extra_primary=0))
        check['groups']+=1;check['test_eligible']+=len(g)
        for _,b in c[(c.city==city)&(c.horizon_min==h)&(c.model=='shared')].iterrows():
            B=float(b.budget);q=float(b['quantile'])
            for tau in [.6,.7,.8]:
                label=p<=tau; true=y<=tau; safe=mm<=B
                glob=(p+G+B+EPS<=tau)|(p-G-B-EPS>tau)
                loc=(p+L+B+EPS<=tau)|(p-L-B-EPS>tau)
                ex=(p+d+B+EPS<=tau)|(p-d-B-EPS>tau)
                sg=intervals(p,r,B,tau)
                # Exact signed interval lies inside both symmetric centered intervals.
                # Due to floating-point evaluation, explicitly record rather than hide any boundary violation.
                bad=int((glob&~loc).sum()+(loc&~ex).sum()+(ex&~sg).sum())
                wrong=sg&(label!=true)
                check['comparisons']+=len(g);check['nesting_violations']+=bad;check['conditional_wrong']+=int((wrong&safe).sum())
                assert bad==0 and not (wrong&safe).any()
                def record(name,release):
                    w=release&(label!=true);nr=int(release.sum());nw=int(w.sum())
                    return dict(city=city,model=model,horizon_min=h,method=name,quantile=q,threshold=tau,evaluable=len(g),released=nr,wrong=nw,false_clear=int((w&~label).sum()),false_alert=int((w&label).sum()),coverage=nr/len(g),risk=nw/nr if nr else np.nan)
                rows.append(record('Signed reference + budget',sg))
                if city=='pems':exact.append(record('Exact difference + budget',ex))
                if q==.9 and tau==.7:
                    conflict=(label!=(r<=tau)); uncertain=~sg&~conflict
                    assert not (sg&conflict).any()
                    check['conditional_releases']+=int((sg&safe).sum());check['primary_releases']+=int(sg.sum());check['primary_wrong']+=int(wrong.sum());check['primary_budget_exceedance_releases']+=int((sg&~safe).sum());check['primary_label_conflict_holds']+=int(conflict.sum());check['primary_budget_boundary_holds']+=int(uncertain.sum());check['strict_extra_primary']+=int((sg&~ex).sum())
                    primary.append(dict(city=city,model=model,horizon_min=h,eligible=len(g),global_release=int(glob.sum()),local_release=int(loc.sum()),exact_release=int(ex.sum()),signed_release=int(sg.sum()),signed_wrong=int(wrong.sum()),conditional_signed_releases=int((sg&safe).sum()),conditional_wrong=int((wrong&safe).sum()),label_conflict_holds=int(conflict.sum()),budget_boundary_holds=int(uncertain.sum()),signed_extra=int((sg&~ex).sum()),extra_wrong=int((wrong&~ex).sum())))
                    for day,dg in g.groupby('day'):
                        pp=dg.prediction.to_numpy();rr=dg.reference.to_numpy();yy=dg.truth.to_numpy();ss=intervals(pp,rr,B,tau)
                        daily.append(dict(city=city,model=model,horizon_min=h,day=int(day),eligible=len(dg),released=int(ss.sum()),wrong=int((ss&((pp<=tau)!=(yy<=tau))).sum())))
    del t
out=pd.DataFrame(rows);out.to_csv(E/'signed_metrics.csv',index=False);pd.DataFrame(exact).to_csv(E/'pems_exact_comparator.csv',index=False);pd.DataFrame(primary).to_csv(E/'signed_primary_accounting.csv',index=False);pd.DataFrame(daily).to_csv(E/'signed_daily.csv',index=False)
(E/'signed_qa.json').write_text(json.dumps(qa,indent=2)+'\n')
allm=pd.concat([pd.read_csv(E/f) for f in ['field_metrics.csv','field_exact_comparator.csv','pems_metrics.csv','pems_exact_comparator.csv','signed_metrics.csv']],ignore_index=True)
group=allm[(allm.threshold==.7)&((allm['quantile']==.9)|(allm['quantile']==0))].groupby(['city','model','method'])[['evaluable','released','wrong']].sum().reset_index();group['coverage']=group.released/group.evaluable;group['risk']=group.wrong/group.released.replace(0,np.nan);group.to_csv(E/'r04_main_summary.csv',index=False)
print(group[group.model=='Local neural'].to_string(index=False),flush=True);print(json.dumps(qa,indent=2),flush=True)
# Compact 3-panel comparative figure; R03 analysis retained without changing prior data.
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(7.15,2.8),sharey=True)
methods={'Direct empirical':('#ad6426','o','Direct empirical'),'Exact difference + budget':('#74399a','v','Exact + budget'),'Local+observed-budget':('#147f76','s','Local + budget'),'Global+observed-budget':('#496f9b','^','Global + budget'),'Signed reference + budget':('#222222','P','Signed + budget')}
for ax,city,label in zip(axs,['sz','los','pems'],['Shenzhen','Los-loop','PeMSD7(M)']):
    dat=allm[(allm.city==city)&(allm.model=='Local neural')&(allm.threshold==.7)]
    for method,(col,mark,lab) in methods.items():
        g=dat[dat.method==method].groupby('quantile')[['released','wrong','evaluable']].sum();cov=100*g.released/g.evaluable; risk=100*g.wrong/g.released.replace(0,np.nan)
        ax.plot(cov,risk,c=col,marker=mark,lw=1.15,ms=3.5,label=lab)
        if np.isfinite(risk.loc[.9]):ax.scatter(cov.loc[.9],risk.loc[.9],edgecolors=col,s=45,facecolors='none',lw=1.2)
    for method,mark,col in [('Always','x','#333333'),('Residual only','D','#9d3e51')]:
        g=dat[dat.method==method]; nr=g.released.sum();ax.scatter(100*nr/g.evaluable.sum(),100*g.wrong.sum()/nr,c=col,marker=mark,label=method,s=24)
    ax.set_title(label);ax.set_xlabel('Coverage (%)');ax.grid(alpha=.17);ax.set_xlim(-3,103)
axs[0].set_ylabel('Wrong / released (%)');handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=7.5,bbox_to_anchor=(.5,-.015));fig.tight_layout(rect=[0,.18,1,1]);fig.savefig(F/'r04_risk_coverage.pdf',bbox_inches='tight');plt.close(fig)
