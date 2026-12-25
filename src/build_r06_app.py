from pathlib import Path
import csv,json
P=Path(__file__).resolve().parents[1]; E=P/'evidence'
fields=['source','model','seed','horizon','rule','eligible','released','wrong','false_clear','false_alert','conditional_released','conditional_wrong']
def load(n):
 rows=[]
 for r in csv.DictReader(open(E/n)):
  rows.append([r[k] if k in ['source','model','rule'] else int(r[k]) for k in fields])
 return rows
b=list(csv.DictReader(open(E/'r06_block_coverage.csv')))
data={'columns':fields,'native':load('r06_metrics.csv'),'matched':load('r06_equal_metrics.csv'),'blocks':b,'qa':json.loads((E/'r06_audit_qa.json').read_text()),'sources':{s:json.loads((E/f'r06_{s}_qa.json').read_text()) for s in ['uk','bay','nyc'] if (E/f'r06_{s}_qa.json').exists()}}
(P/'docs/r06_data.js').write_text('const R06_DATA='+json.dumps(data,separators=(',',':'))+';\nif(typeof module!=="undefined")module.exports=R06_DATA;\n')
