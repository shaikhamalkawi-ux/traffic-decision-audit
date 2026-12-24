"""Generate compact browser data from verified aggregate test metrics."""
import csv,json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
cities=['sz','los','pems']; models=['Persistence','Diurnal','Graph reference','Local neural']
methods=['Always','Residual only','Direct empirical','Exact difference + budget','Local+observed-budget','Global+observed-budget','Signed reference + budget']
data=[]
for f in ('field_metrics.csv','field_exact_comparator.csv','pems_metrics.csv','pems_exact_comparator.csv','signed_metrics.csv'):
    with (P/'evidence'/f).open() as stream:
        for r in csv.DictReader(stream):
            data.append([cities.index(r['city']),models.index(r['model']),int(r['horizon_min']),methods.index(r['method']),float(r['quantile']),float(r['threshold']),int(r['evaluable']),int(r['released']),int(r['wrong'])])
assert len(data)==3456
assert all(0<=a[8]<=a[7]<=a[6] for a in data)
assert len({tuple(a[:6]) for a in data})==len(data)
for c,n in [(0,49823),(1,29187),(2,157320)]:
    assert sum(a[6] for a in data if a[0]==c and a[1]==3 and a[3]==0 and a[5]==.7)==n
(P/'docs'/'data.js').write_text('window.AUDIT_DATA='+json.dumps(data,separators=(',',':'))+';\n',encoding='utf-8')
print('Verified',len(data),'aggregate cells; generated docs/data.js')
