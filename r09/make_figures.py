from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
ROOT=Path(__file__).resolve().parent
RESULTS=ROOT.parent/'r08/results'
(ROOT/'figures').mkdir(exist_ok=True)
# The four plotted series and data points are identical to the original plot.
series=[('Direct','#30343b','o','Direct','-'),('Minimax','#174c7e','s','Minimax','--'),('Volume-minimax','#98551e','^','Volume',':'),('Union-volume-minimax','#126450','D','Union + volume','-.')]
matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':'#171717','axes.edgecolor':'#171717','xtick.color':'#171717','ytick.color':'#171717','pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(7.0,2.70),layout='constrained')
for ax,source,title in zip(axes,['uk','pems08','aarhus'],['(a) UK M4/M5','(b) PeMS08','(c) Aarhus']):
 d=pd.read_csv(RESULTS/f'{source}_aggregate.csv').query("family=='HGB' and variant=='directed_volume' and horizon==60 and ratio==5")
 for method,color,marker,label,ls in series:
  x=d[d.method==method].sort_values('quota')
  ax.plot(100*x.coverage,x.cost_per1000_eligible,marker=marker,color=color,label=label,lw=1.8,ms=4,linestyle=ls)
 ax.set_xticks([50,60,70,80,90])
 ax.set_yticks({'uk':list(range(20,141,20)),'pems08':list(range(10,51,10)),'aarhus':list(range(200,901,100))}[source])
 ax.autoscale_view()
 ax.set_title(title,fontsize=9.5,fontweight='bold')
 ax.set_xlabel('Realized coverage (%)',fontsize=8.5)
 ax.grid(alpha=.17)
 ax.tick_params(labelsize=8,width=1)
 for label in ax.get_xticklabels()+ax.get_yticklabels():label.set_fontweight('medium')
 for spine in ax.spines.values():spine.set_linewidth(.9)
axes[0].set_ylabel('Weighted loss / 1,000 eligible',fontsize=8.5)
h,l=axes[0].get_legend_handles_labels()
# Figure-level legend avoids covering any line or marker.
fig.legend(h,l,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
fig.savefig(ROOT/'figures/r08_risk_coverage.pdf')
plt.close(fig)
# Conceptual schematic (no empirical points, axis values, or new results).
fig,ax=plt.subplots(figsize=(3.48,2.35));ax.set_xlim(0,10);ax.set_ylim(0,8);ax.axis('off')
threshold=5.25
ax.plot([threshold,threshold],[5.40,6.85],color='#333',lw=1.5,ls='--')
ax.plot([threshold,threshold],[2.80,4.35],color='#333',lw=1.5,ls='--')
ax.text(threshold,7.1,r'$\tau$',ha='center',va='bottom',fontsize=10)
ax.text(2.6,7.3,'ALERT side',ha='center',weight='bold',fontsize=9,color='#174c7e')
ax.text(7.7,7.3,'CLEAR side',ha='center',weight='bold',fontsize=9,color='#4b4b4b')
for y,x1,x2,c in [(5.95,.8,1.9,'#174c7e'),(5.95,2.65,4.15,'#174c7e'),(3.25,1.2,3.6,'#98551e'),(3.25,5.65,7.6,'#98551e')]:
 ax.plot([x1,x2],[y,y],lw=3.2,color=c,solid_capstyle='round')
 ax.plot([x1,x2],[y,y],'.',color=c,ms=6)
ax.text(0.7,6.35,'Reference union A',fontsize=9,weight='bold')
ax.text(4.15,5.46,r'$b\leq\tau$',fontsize=9,ha='right',color='#174c7e')
ax.text(.7,4.75,'Original ALERT: certified',fontsize=9,color='#174c7e')
ax.text(.7,3.65,'Reference union B',fontsize=9,weight='bold')
ax.text(7.6,2.85,r'$b>\tau$',ha='right',fontsize=9,color='#98551e')
ax.text(.7,2.0,'Original ALERT: not certified',fontsize=9,color='#98551e')
ax.annotate('',xy=(9.4,.75),xytext=(.65,.75),arrowprops={'arrowstyle':'->','lw':1.1,'color':'#333'})
ax.text(5,.15,'Possible normalized observation',ha='center',fontsize=8.5)
fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.04)
fig.savefig(ROOT/'figures/certificate.pdf')
