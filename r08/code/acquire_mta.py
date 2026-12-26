import urllib.parse, urllib.request, json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parents[1];I=P/'inputs'
base='https://data.ny.gov/resource/ebfx-2m7v.csv'
where="date >= '2024-01-01T00:00:00' AND date < '2024-09-01T00:00:00' AND ((facility_id='23' AND direction='Southbound to Queens') OR (facility_id='28' AND direction='Northbound to Manhattan') OR (facility_id='28' AND direction='Southbound to Brooklyn') OR (facility_id='22' AND direction='Eastbound to Bronx or Queens'))"
q={'$select':'date,hour,facility_id,facility,direction,sum(traffic_count) as volume,count(*) as component_rows','$where':where,'$group':'date,hour,facility_id,facility,direction','$order':'date,hour,facility_id,direction','$limit':50000}
u=base+'?'+urllib.parse.urlencode(q)
with urllib.request.urlopen(u,timeout=100) as r:b=r.read()
(I/'mta_hourly.csv').write_bytes(b)
q2={'$select':'facility_id,direction,sum(traffic_count) as volume,count(*) as records','$where':where,'$group':'facility_id,direction','$order':'facility_id,direction','$limit':100}
u2=base.replace('.csv','.json')+'?'+urllib.parse.urlencode(q2)
with urllib.request.urlopen(u2,timeout=60) as r:c=r.read()
(I/'mta_source_totals.json').write_bytes(c)
import pandas as pd
d=pd.read_csv(I/'mta_hourly.csv');assert len(d)<50000 and not d.duplicated(['date','hour','facility_id','direction']).any()
ref=pd.DataFrame(json.loads(c));rc=d.groupby(['facility_id','direction'])[['volume','component_rows']].sum().reset_index();ref.facility_id=ref.facility_id.astype(int);ref.volume=ref.volume.astype(int);ref.records=ref.records.astype(int);v=rc.merge(ref,on=['facility_id','direction']);assert len(v)==len(ref) and (v.volume_x==v.volume_y).all() and (v.component_rows==v.records).all()
meta={'url':u,'independent_sum_url':u2,'rows':len(d),'sha256':hashlib.sha256(b).hexdigest(),'source_totals_sha256':hashlib.sha256(c).hexdigest(),'sum_checks':v.to_dict('records')};(I/'mta_manifest.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
