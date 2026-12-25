"""Official NYC DOT historical speed snapshot, fixed January 2024 cohort."""
from pathlib import Path
import requests,json,hashlib,gzip,time,concurrent.futures
P=Path(__file__).resolve().parents[1];D=P/'R06_data'/'nyc';D.mkdir(parents=True,exist_ok=True)
U='https://data.cityofnewyork.us/resource/i4gi-tjb9.json'; V='https://data.cityofnewyork.us/api/views/i4gi-tjb9.json'
def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(url,params=None):
 for i in range(3):
  try:
   r=requests.get(url,params=params,timeout=180);r.raise_for_status();return r.content,r.url
  except Exception:
   if i==2:raise
   time.sleep(3)
where0="data_as_of between '2024-01-01T00:00:00' and '2024-01-02T00:00:00'"
if not (D/'metadata.json').exists():(D/'metadata.json').write_bytes(fetch(V)[0])
if not (D/'links_sample.json').exists():(D/'links_sample.json').write_bytes(fetch(U,{'$select':'link_id,borough,link_name,count(*) as n','$where':where0,'$group':'link_id,borough,link_name','$limit':200})[0])
link=json.loads((D/'links_sample.json').read_text());sel=[]
for borough in ['Manhattan','Bronx']:
 cand=sorted([x for x in link if x['borough']==borough],key=lambda x:int(x['link_id']))
 sel.extend(cand[:8])
assert len(sel)==16 and len({x['link_id'] for x in sel})==16
try:
 meta=json.loads((D/'metadata.json').read_text());asset=meta['metadata']['attachments'][0]['assetId'];b,url=fetch('https://data.cityofnewyork.us/api/views/i4gi-tjb9/files/'+asset);(D/'metadata_trafficspeeds.pdf').write_bytes(b);print('metadata attachment',len(b),flush=True)
except Exception as e:print('metadata attachment not available',e,flush=True)
def get(x):
 i=x['link_id'];where=f"link_id='{i}' and data_as_of >= '2024-01-01T00:00:00' and data_as_of < '2024-05-01T00:00:00'"
 try:
  raw,url=fetch(U,{'$select':'link_id,data_as_of,speed,status,travel_time,borough','$where':where,'$order':'data_as_of,id','$limit':50000});obj=json.loads(raw);assert len(obj)<50000
  geom,gurl=fetch(U,{'$select':'link_id,link_points,borough,count(*) as n','$where':where,'$group':'link_id,link_points,borough','$limit':200});geo=json.loads(geom); assert len(geo)<200
  a=D/f'nyc_{i}.json.gz';a.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0)); b=D/f'nyc_geom_{i}.json';b.write_bytes(geom)
  r={'link':x,'url':url,'geometry_url':gurl,'rows':len(obj),'geometry_variants':len(geo),'sha256_raw':sha(raw),'sha256_geometry':sha(geom),'file':a.name,'geometry_file':b.name}
 except Exception as e:r={'link':x,'error':str(e)}
 print(i,r.get('rows',r.get('error')),r.get('geometry_variants'),flush=True);return r
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:reports=list(ex.map(get,sel))
M={'source_url':'https://data.cityofnewyork.us/d/i4gi-tjb9','api':U,'dates':['2024-01-01','2024-04-30'],'selection':'8 lowest numeric link IDs each in Manhattan and Bronx among source links on 2024-01-01; selected without speed outcomes','metadata_sha256':sha((D/'metadata.json').read_bytes()),'selection_sha256':sha((D/'links_sample.json').read_bytes()),'reports':reports,'license':'NYC Open Data public data; provider terms apply; no raw redistribution by this project'}
(D/'nyc_manifest.json').write_text(json.dumps(M,indent=2));print('total',sum(r.get('rows',0) for r in reports),flush=True)
