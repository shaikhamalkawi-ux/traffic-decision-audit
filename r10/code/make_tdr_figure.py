from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
(P/'paper/figures').mkdir(parents=True,exist_ok=True)
r=pd.read_csv(P/'results/tdr_reversals.csv' if (P/'results/tdr_reversals.csv').exists() else P/'results/tdr_reversals.csv.gz')
fig,axs=plt.subplots(1,3,figsize=(7.05,2.0),layout='constrained',sharey=True)
for ax,src,title in zip(axs,['uk','pems08','aarhus'],['UK','PeMS08','Aarhus']):
 d=r[(r.source==src)&(r.horizon==60)&(r['mode']=='daily_eligible')&(r.method=='Minimax')].pivot(index='ratio',columns='quota',values='reversals')
 im=ax.imshow(d,vmin=0,vmax=36,cmap='YlGnBu',aspect='auto')
 for i in range(d.shape[0]):
  for j in range(d.shape[1]):
   v=d.iloc[i,j];ax.text(j,i,str(int(v)),ha='center',va='center',color='white' if v>=21 else '#121212',fontsize=8)
 ax.set_xticks(range(len(d.columns)),[f'{v:.0%}' for v in d.columns],fontsize=8);ax.set_yticks(range(len(d.index)),d.index,fontsize=8);ax.set_title(title,fontsize=10);ax.set_xlabel('Daily release quota',fontsize=8)
axs[0].set_ylabel('False CLEAR cost ratio',fontsize=8)
fig.colorbar(im,ax=axs,label='Reversed pairs (of 36)',shrink=.86,pad=.02)
fig.savefig(P/'paper/figures/tdr_reversals.pdf')
