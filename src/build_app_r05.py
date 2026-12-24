import csv,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
cities=['sz','los','pems','bay'];models=['Persistence','Diurnal','Graph reference','Local neural'];methods=['Always','Residual only','Direct empirical','Exact difference + budget','Local+observed-budget','Global+observed-budget','Signed reference + budget','Action-specific one-sided','Equal-tail joint']
data=[]
with (P/'evidence'/'r05_metrics.csv').open() as stream:
 for r in csv.DictReader(stream):
  data.append([cities.index(r['city']),models.index(r['model']),int(r['horizon_min']),methods.index(r['method']),float(r['quantile']),float(r['threshold']),int(r['evaluable']),int(r['released']),int(r['wrong']),int(r['false_clear']),int(r['false_alert'])])
assert len(data)==6336 and len({tuple(a[:6]) for a in data})==len(data)
assert all(0<=a[8]<=a[7]<=a[6] and a[9]+a[10]==a[8] for a in data)
(P/'docs'/'data.js').write_text('window.AUDIT_DATA='+json.dumps(data,separators=(',',':'))+';\n')
print('VERIFIED',len(data),'aggregate cells')
