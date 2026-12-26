from pathlib import Path
import pandas as pd,numpy as np,json,gzip,base64
P=Path(__file__).resolve().parents[1];O=P/'results';D=(P/'public/docs/r10_data' if (P/'public').exists() else P.parent/'docs/r10_data');D.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(O/'tdr_aggregate.csv')
cols=['model','horizon','mode','method','ratio','quota','candidates','eligible','issued','scored_issued','fc','fa','cost','MAE','RMSE']
# Compact aggregate only, with full prediction-error precision.
for s,g in a.groupby('source'):
 rows=g[cols].to_numpy().tolist()
 blob=base64.b64encode(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)).decode()
 (D/f'{s}.js').write_text(f'window.TDR_DATA=window.TDR_DATA||{{}};window.TDR_DATA[{json.dumps(s)}]={json.dumps(blob)};\n')
 print(s,len(rows),len(blob))
