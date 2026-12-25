from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];E=P/'results';O=P/'paper';T=O/'tables';T.mkdir(exist_ok=True)
ny=pd.read_csv(E/'r07_nyc_metrics.csv');ch=pd.read_csv(E/'r07_chicago_metrics.csv');boot=pd.read_csv(E/'r07_nyc_bootstrap.csv')
def primary(d):return d[(d.pred_graph=='distance')&(d.ref_graph=='distance')&(d['mode']=='matched')&(d.ratio==5)]
def cell(d,part,fam,h,method,target=.9):
 r=primary(d);r=r[(r.partition==part)&(r.model==fam)&(r.horizon==h)&(r.method==method)&(r.target==target)];assert len(r)==1
 return r.iloc[0]
def p(v):return f'{v:.2f}'
def line(x):return ' & '.join(map(str,x))+r'\\'+'\n'
with (T/'primary.tex').open('w') as w:
 for source,d,part in [('NYC',ny,'fresh_test'),('Chicago',ch,'early_test')]:
  for fam in ['MLP','Histogram GBDT']:
   for h in [30,60]:
    a=cell(d,part,fam,h,'Directional');b=cell(d,part,fam,h,'Minimax');c=cell(d,part,fam,h,'Direct')
    assert a.eligible==b.eligible==c.eligible and a.released==b.released==c.released
    w.write(line([source,'MLP' if fam=='MLP' else 'HGB',h,f'{int(a.eligible):,}',f'{int(a.released):,}',f'{int(a.false_clear):,}/ {int(b.false_clear):,}',f'{p(100*a.risk)}/ {p(100*b.risk)}',f'{p(a.cost_per1000)}/ {p(b.cost_per1000)}',p(c.cost_per1000)]))
with (T/'bootstrap.tex').open('w') as w:
 for h in [15,30,60]:
  for L in [1,3,7]:
   g=boot[(boot.partition=='fresh_test')&(boot.model=='MLP')&(boot.horizon==h)&(boot.comparator=='Directional')&(boot.block_days==L)]
   a=[]
   for metric in ['fc_per1000','risk_pp','cost_per1000']:
    r=g[g.measure==metric].iloc[0];a.append(f'{r.delta_minimax_minus_comp:.2f} [{r.lo:.2f}, {r.hi:.2f}]')
   w.write(line([h,L,*a]))
ev=pd.read_csv(E/'r07_nyc_event_metrics_checked.csv');ev=ev[(ev.partition=='fresh_test')&(ev.model=='MLP')&(ev.horizon==60)]
with (T/'events.tex').open('w') as w:
 for st,label in [('near','Near'),('not_near','Not near'),('matched_event','Matched near'),('matched_non_event','Matched non-event'),('control7d','Shifted control')]:
  a=ev[(ev.stratum==st)&(ev.method=='Directional')].iloc[0];b=ev[(ev.stratum==st)&(ev.method=='Minimax')].iloc[0]
  w.write(line([label,f'{int(a.eligible):,}',f'{int(a.released):,}/{int(b.released):,}',f'{int(a.false_clear):,}/{int(b.false_clear):,}',f'{p(100*a.risk)}/{p(100*b.risk)}']))
with (T/'ablation.tex').open('w') as w:
 for pg in ['distance','isolated']:
  for rg in ['distance','isolated']:
   x=ny[(ny.partition=='fresh_test')&(ny.model=='MLP')&(ny.horizon==60)&(ny.pred_graph==pg)&(ny.ref_graph==rg)&(ny['mode']=='matched')&(ny.target==.9)&(ny.ratio==5)&(ny.method=='Minimax')].iloc[0]
   w.write(line([pg,rg,f'{int(x.released):,}',p(100*x.risk),p(x.fc_per1000),p(x.cost_per1000)]))
# Figure exact actual coverage x-axis.
fig,axes=plt.subplots(2,2,figsize=(8,5.25),sharex='col')
colors={'Direct':'#617589','Directional':'#1f6c8d','Minimax':'#b96125'}
for j,(d,part,name) in enumerate([(ny,'fresh_test','NYC: May–Aug, 60 min'),(ch,'early_test','Chicago: Aug 15–31, 60 min')]):
 sub=primary(d);sub=sub[(sub.partition==part)&(sub.model=='MLP')&(sub.horizon==60)]
 for method in colors:
  x=sub[sub.method==method].sort_values('coverage')
  axes[0,j].plot(100*x.coverage,100*x.risk,'o-',label=method,color=colors[method],ms=4,lw=1.5)
  axes[1,j].plot(100*x.coverage,x.fc_per1000,'o-',color=colors[method],ms=4,lw=1.5)
 axes[0,j].set_title(name,fontsize=10);axes[1,j].set_xlabel('Actual issued (%)')
 for ax in axes[:,j]:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0,0].set_ylabel('Wrong / issued (%)');axes[1,0].set_ylabel('False CLEAR / 1,000 eligible');axes[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(O/'figures/r07_risk_coverage.pdf');plt.close(fig)
