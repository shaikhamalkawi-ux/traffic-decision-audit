"""Retry failed fixed link report requests with one-month chunks; do not substitute sites."""
from pathlib import Path
import json,gzip,hashlib,requests,concurrent.futures
P=Path(__file__).resolve().parents[1];D=P/'R06_data/nyc';M=json.loads((D/'nyc_manifest.json').read_text());U=M['api']
def sha(b):return hashlib.sha256(b).hexdigest()
def get(url,p):
 r=requests.get(url,params=p,timeout=65);r.raise_for_status();return r.content,r.url
def retry(x):
 if 'rows'in x:return x
 i=x['link']['link_id'];rows=[];urls=[]
 try:
  for a,b in [('01','02'),('02','03'),('03','04'),('04','05')]:
   w=f"link_id='{i}' and data_as_of >= '2024-{a}-01T00:00:00' and data_as_of < '2024-{b}-01T00:00:00'"
   r,u=get(U,{'$select':'link_id,data_as_of,speed,status,travel_time,borough','$where':w,'$order':'data_as_of,id','$limit':15000});rr=json.loads(r);assert len(rr)<15000;rows+=rr;urls.append({'url':u,'sha256_response':sha(r),'rows':len(rr)});(D/f'nyc_{i}_{a}_response.json.gz').write_bytes(gzip.compress(r,mtime=0))
  w=f"link_id='{i}' and data_as_of >= '2024-01-01T00:00:00' and data_as_of < '2024-05-01T00:00:00'"
  geo,gurl=get(U,{'$select':'link_id,link_points,borough,count(*) as n','$where':w,'$group':'link_id,link_points,borough','$limit':200})
  r=json.dumps(rows,separators=(',',':')).encode();a=D/f'nyc_{i}.json.gz';a.write_bytes(gzip.compress(r,mtime=0));f=D/f'nyc_geom_{i}.json';f.write_bytes(geo)
  return {'link':x['link'],'recovery_from':x['error'],'chunk_responses':urls,'geometry_url':gurl,'rows':len(rows),'geometry_variants':len(json.loads(geo)),'sha256_raw':sha(r),'sha256_geometry':sha(geo),'file':a.name,'geometry_file':f.name}
 except Exception as e:return {**x,'retry_error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:out=list(ex.map(retry,M['reports']))
M['reports']=out;(D/'nyc_manifest.json').write_text(json.dumps(M,indent=2));print([(r['link']['link_id'],r.get('rows',r.get('retry_error'))) for r in out],flush=True)
