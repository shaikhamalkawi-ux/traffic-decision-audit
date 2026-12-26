import urllib.request,urllib.parse,json,gzip,hashlib,concurrent.futures,time
from pathlib import Path
P=Path(__file__).resolve().parents[1];I=P/'inputs';O=P/'results';D=I/'webtris';D.mkdir(exist_ok=True)
S=json.loads((O/'uk_all_chain_sites.json').read_text());start='01062024';end='31082024'
def work(s):
 sid=s['Id']
 existing=I/'webtris_manifest.json'
 if existing.exists():
  prior={v['site']:v for v in json.loads(existing.read_text())['reports'] if v.get('status')=='downloaded'}
  if sid in prior and (D/prior[sid]['file']).exists():return prior[sid]
 q=urllib.parse.urlencode({'sites':sid,'start_date':start,'end_date':end,'page':1,'page_size':20000})
 for host in ['webtris.nationalhighways.co.uk','webtris.highwaysengland.co.uk']:
  url='https://'+host+'/api/v1.0/reports/daily?'+q
  for _ in range(2):
   try:
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'R08 traffic research'}),timeout=90) as r:b=r.read()
    j=json.loads(b);rows=j['Rows'];n=len(rows)
    if n>8832 or n==0:raise ValueError(f'rows={n}')
    filename='site_'+sid+'.json.gz';(D/filename).write_bytes(gzip.compress(b,mtime=0))
    result={'site':sid,'name':s['Name'],'url':url,'rows':n,'sha256_raw':hashlib.sha256(b).hexdigest(),'sha256_gzip':hashlib.sha256((D/filename).read_bytes()).hexdigest(),'file':filename,'status':'downloaded','json_keys':list(j),'row_keys':list(rows[0])};print(sid,s['Name'],n,'OK',flush=True);return result
   except Exception as e:err=repr(e);time.sleep(1)
 print(sid,s['Name'],'FAIL',err,flush=True);return {'site':sid,'name':s['Name'],'status':'failed','error':err}
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as e:
 r=list(e.map(work,S))
(I/'webtris_manifest.json').write_text(json.dumps({'date_start':'2024-06-01','date_end':'2024-08-31','reports':r},indent=2))
print('TOTAL',sum(x.get('rows',0) for x in r),'files',sum(x['status']=='downloaded' for x in r),flush=True)
