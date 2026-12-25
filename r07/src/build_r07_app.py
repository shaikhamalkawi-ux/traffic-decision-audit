from pathlib import Path
import pandas as pd,json,numpy as np
P=Path(__file__).resolve().parents[1];E=P/'results';O=P/'public/docs'
rows=[]
for src in ['nyc','chicago']:
 d=pd.read_csv(E/f'r07_{src}_metrics.csv')
 # app options: primary matched and fixed target; ablation 90 curves still available
 for x in d[d.ratio==5].to_dict('records'):
  rows.append([x[k] for k in ['source','partition','model','pred_graph','ref_graph','horizon','mode','target','method','eligible','released','wrong','false_clear','false_alert','held','cost']])
ev=[]
d=pd.read_csv(E/'r07_nyc_event_metrics_checked.csv')
for x in d.to_dict('records'):
 ev.append([x[k] for k in ['partition','model','horizon','stratum','method','eligible','released','wrong','false_clear','false_alert','held','cost']])
v=[]
for x in pd.read_csv(E/'r07_uk_volume_metrics.csv').to_dict('records'):v.append([x[k] for k in ['model','horizon','volume_stratum','method','eligible','released','wrong','false_clear','false_alert','held','cost']])
payload={'columns':['source','partition','model','predGraph','refGraph','horizon','mode','target','method','eligible','released','wrong','falseClear','falseAlert','held','cost'],'rows':rows,'eventColumns':['partition','model','horizon','stratum','method','eligible','released','wrong','falseClear','falseAlert','held','cost'],'eventRows':ev,'volumeColumns':['model','horizon','stratum','method','eligible','released','wrong','falseClear','falseAlert','held','cost'],'volumeRows':v}
(O/'r07_data.js').write_text('/* Derived aggregate R07 rows; no third-party raw observations. */\nconst R07_DATA = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+';\nif(typeof module!=="undefined")module.exports=R07_DATA;\n')
print(len(rows),len(ev),len(v))
