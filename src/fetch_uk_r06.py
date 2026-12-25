"""Acquire official National Highways WebTRIS daily reports, fixed site/date cohort."""
from pathlib import Path
import json,math,hashlib,gzip,requests,concurrent.futures,time
P=Path(__file__).resolve().parents[1]; D=P/'R06_data'; D.mkdir(exist_ok=True)
BASE='https://webtris.nationalhighways.co.uk/api/v1.0'
def digest(b):return hashlib.sha256(b).hexdigest()
def fetch(url,params=None):
 for attempt in range(3):
  try:
   r=requests.get(url,params=params,timeout=120);r.raise_for_status();return r.content,r.url
  except Exception:
   if attempt==2:raise
   time.sleep(2)
if not (D/'sites.json').exists(): (D/'sites.json').write_bytes(fetch(BASE+'/sites')[0])
meta=(D/'sites.json').read_bytes(); sites=json.loads(meta)['sites']; a=next(x for x in sites if x['Id']=='5688')
z=[x for x in sites if x['Status']=='Active' and x['Name'].split('/')[0] in ('M602','M60','M62') and x['Latitude'] is not None and x['Longitude'] is not None]
z.sort(key=lambda x:((x['Latitude']-a['Latitude'])**2+((x['Longitude']-a['Longitude'])*math.cos(math.radians(a['Latitude'])))**2,int(x['Id'])))
sel=[]; names=set()
for v in z:
 if v['Name'] not in names: sel.append(v);names.add(v['Name'])
 if len(sel)==16:break
def get(site):
 sid=site['Id'];p=D/f'webtris_{sid}.json.gz'
 params={'sites':sid,'start_date':'01012024','end_date':'30042024','page':1,'page_size':20000}
 try:
  raw,url=fetch(BASE+'/reports/daily',params);obj=json.loads(raw);rows=obj.get('Rows',[]);assert len(rows)==obj['Header']['row_count'],(sid,len(rows),obj['Header']); assert all(x['Site Name']==site['Name'] for x in rows)
  p.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))
  result={'site':site,'url':url,'rows':len(rows),'sha256_raw':digest(raw),'file':p.name,'sha256_gzip':digest(p.read_bytes())}
 except Exception as exc: result={'site':site,'error':str(exc)}
 print(sid,result.get('rows',result.get('error')),flush=True);return result
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex: reports=list(ex.map(get,sel))
manifest={'api':BASE,'source_license':'National Highways open data; see official terms','site_metadata_sha256':digest(meta),'selection':'16 nearest distinct named Active M602/M60/M62 sites to metadata anchor 5688 using equirectangular degree distance; deterministic tie ID; no speed outcome used','date_start':'2024-01-01','date_end':'2024-04-30','reports':reports}
(D/'webtris_manifest.json').write_text(json.dumps(manifest,indent=2));print('SUCCESS',sum('rows' in x for x in reports),sum(x.get('rows',0) for x in reports),flush=True)
