from pathlib import Path
import urllib.request,urllib.parse,json,concurrent.futures,hashlib,zipfile
P=Path(__file__).resolve().parents[1];D=P/'fresh';m=json.loads((D/'download_manifest.json').read_text())
def fn(k):
 files=m[k];first=files[0];base='https://data.cityofnewyork.us/resource/i4gi-tjb9.json';w=f"link_id='{k}' AND data_as_of>='2024-05-01T00:00:00' AND data_as_of<'2024-09-01T00:00:00'";p={'$select':'count(*)','$where':w};o={'link':k,'downloaded':sum(x.get('rows',0) for x in files)}
 try:
  with urllib.request.urlopen(base+'?'+urllib.parse.urlencode(p),timeout=30) as r:o['count']=int(json.load(r)[0]['count']);o['match']=o['count']==o['downloaded']
 except Exception as e:o['count_error']=repr(e)
 p={'$select':'link_points','$where':w,'$limit':1}
 try:
  with urllib.request.urlopen(base+'?'+urllib.parse.urlencode(p),timeout=30) as r:o['geometry_sample']=json.load(r)[0].get('link_points')
 except Exception as e:o['geometry_error']=repr(e)
 return o
def lion():
 url='https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/lion/nyclion_24b.zip';p=D/'nyclion_24b.zip';o={'url':url}
 try:
  with urllib.request.urlopen(url,timeout=75) as r,p.open('wb') as w:
   while b:=r.read(1<<20):w.write(b)
  with zipfile.ZipFile(p) as z:assert not z.testzip();z.extractall(P/'restored/lion24b')
  o.update(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 except Exception as e:o['error']=repr(e)
 return o
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
 l=ex.submit(lion);rows=list(ex.map(fn,[k for k in m if k.isdigit()]));d={'links':rows,'lion24b':l.result()}
(P/'results/fresh_source_checks.json').write_text(json.dumps(d,indent=2));print('count match',sum(x.get('match',False) for x in rows),'of',len(rows),'lion24b',d['lion24b'],flush=True)
