"""Official sources; raw cached locally, no outcome-based link selection."""
from pathlib import Path
import urllib.request,urllib.parse,json,hashlib,concurrent.futures,csv,io,time
P=Path(__file__).resolve().parents[1];D=P/'fresh';D.mkdir(exist_ok=True)
m=json.loads((P/'restored/public/nyc_manifest_r06.json').read_text())
ids=[str(x['link']['link_id']) for x in m['reports']]
def get(base,params,name,timeout=45):
 url=base+'?'+urllib.parse.urlencode(params);p=D/name
 for i in range(2):
  try:
   with urllib.request.urlopen(url,timeout=timeout) as r:raw=r.read()
   rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))); assert rows and len(rows)<int(params.get('$limit','50000'))
   p.write_bytes(raw);return dict(file=p.name,url=url,rows=len(rows),sha256=hashlib.sha256(raw).hexdigest())
  except Exception as e:err=repr(e)
 return dict(file=name,url=url,error=err)
def speed(id):
 base='https://data.cityofnewyork.us/resource/i4gi-tjb9.csv';w=f"link_id='{id}' AND data_as_of>='2024-05-01T00:00:00' AND data_as_of<'2024-09-01T00:00:00'"
 params={'$select':'link_id,data_as_of,speed,status,travel_time,borough','$where':w,'$limit':50000}
 a=get(base,params,f'nyc_{id}_MayAug.csv',timeout=45)
 if 'error' not in a:return [a]
 out=[]
 for month in range(5,9):
  b=params.copy();b['$where']=f"link_id='{id}' AND data_as_of>='2024-{month:02}-01T00:00:00' AND data_as_of<'2024-{month+1:02}-01T00:00:00'";out.append(get(base,b,f'nyc_{id}_{month}.csv',timeout=30))
 return out
def crash():
 return get('https://data.cityofnewyork.us/resource/h9gi-nx95.csv',{'$select':'collision_id,crash_date,crash_time,latitude,longitude,borough','$where':"crash_date>='2024-05-01T00:00:00' AND crash_date<'2024-09-01T00:00:00'",'$limit':50000},'NYC_crashes_MayAug.csv',timeout=75)
def chicago():
 # Metadata says regular coverage begins Jun 11. 16 lowest IDs in named arterial corridors selected from first week location metadata, no speed outcomes.
 base='https://data.cityofchicago.org/resource/4g9f-3jbs.csv'
 spec={'$select':'segment_id,street,direction,start_latitude,start_longitude,end_latitude,end_longitude','$where':"time>='2024-06-12T00:00:00' AND time<'2024-06-13T00:00:00'",'$group':'segment_id,street,direction,start_latitude,start_longitude,end_latitude,end_longitude','$limit':10000}
 s=get(base,spec,'chicago_segment_inventory.csv',timeout=80)
 if 'error' in s:return [s]
 rows=list(csv.DictReader((D/s['file']).open())); rows=[r for r in rows if r['segment_id'] and r['street'] and r['start_latitude'] and r['start_longitude'] and r['end_latitude'] and r['end_longitude']]
 # fixed arterial corridor sample, up to 8 links each selected by ID; no speeds inspected.
 streets=sorted({r['street'] for r in rows if len([x for x in rows if x['street']==r['street']])>=8})
 if len(streets)<2:return [s,{'error':'not enough candidate corridors'}]
 selected=[]
 for street in streets[:2]:
  selected += sorted([r for r in rows if r['street']==street],key=lambda r:int(r['segment_id']))[:8]
 (D/'chicago_selected.json').write_text(json.dumps(selected,indent=2))
 def link(r):
  sid=r['segment_id'];return get(base,{'$select':'time,segment_id,speed,bus_count,message_count','$where':f"segment_id={sid} AND time>='2024-06-12T00:00:00' AND time<'2024-09-01T00:00:00'",'$limit':20000},f'chicago_{sid}.csv',timeout=45)
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as e:return [s]+list(e.map(link,selected))
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
 jobs={ex.submit(speed,id):id for id in ids};jobs[ex.submit(crash)]='crashes';jobs[ex.submit(chicago)]='chicago';o={}
 for fut in concurrent.futures.as_completed(jobs):
  k=jobs[fut]
  try:o[k]=fut.result()
  except Exception as e:o[k]={'error':repr(e)}
  print(k,[(a.get('file'),a.get('rows'),a.get('error')) for a in o[k]] if isinstance(o[k],list) else o[k],flush=True)
  (D/'download_manifest.json').write_text(json.dumps(o,indent=2))
