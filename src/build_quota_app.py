from pathlib import Path
import csv,json
P=Path(__file__).resolve().parents[1];E=P/'evidence'
cols=['source','model','horizon','mode','target','rule','eligible','released','held','wrong','false_clear','false_alert','cost']
rows=[]
for r in csv.DictReader(open(E/'r06_quota_family_horizon.csv')):
 rows.append([r[k] if k in ('source','model','mode','rule') else float(r[k]) if k=='target' else int(r[k]) for k in cols])
(P/'docs/r06_quota_data.js').write_text('const QUOTA_DATA='+json.dumps(rows,separators=(',',':'))+';\nif(typeof module!=="undefined")module.exports=QUOTA_DATA;\n')
