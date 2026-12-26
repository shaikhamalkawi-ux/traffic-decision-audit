from pathlib import Path
import csv,json,hashlib,re,urllib.request,gzip,concurrent.futures,math
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];I=P/'inputs';O=P/'results';D=I/'aarhus';D.mkdir(exist_ok=True)
m=pd.read_csv(I/'aarhus_metadata.csv');assert not m.REPORT_ID.duplicated().any();available={int(x) for x in re.findall(r'href="trafficData(\d+)\.csv"',(I/'aarhus_index.raw').read_bytes().decode('latin1'))};m=m[m.REPORT_ID.isin(available)&(m.DISTANCE_IN_METERS>0)].copy();m=m[m.ROAD_TYPE=='MAJOR_ROAD'];R={int(r.REPORT_ID):r for r in m.itertuples(index=False)}
def dist(lat1,lon1,lat2,lon2):return math.hypot((lat1-lat2)*110574,(lon1-lon2)*111320*math.cos(math.radians((lat1+lat2)/2)))
edges=[];adj={i:set() for i in R}
for i,a in R.items():
 for j,b in R.items():
  if i==j or a.POINT_2_NAME!=b.POINT_1_NAME or a.POINT_1_NAME==b.POINT_2_NAME:continue
  d=dist(a.POINT_2_LAT,a.POINT_2_LNG,b.POINT_1_LAT,b.POINT_1_LNG)
  if d>35:continue
  edges.append({'upstream':str(i),'downstream':str(j),'shared_detector':str(a.POINT_2_NAME),'coordinate_delta_m':d,'scope':'provider observation endpoint identity; no legal turn or lane verification'});adj[i].add(j);adj[j].add(i)
# largest weak component, BFS degree priority with numeric tie, before reading any speed/count files
seen=set();components=[]
for n in sorted(adj):
 if n in seen:continue
 q=[n];seen.add(n);c=[]
 for k in q:
  c.append(k)
  for u in sorted(adj[k]):
   if u not in seen:seen.add(u);q.append(u)
 components.append(c)
component=max(components,key=lambda c:(len(c),-min(c)));root=min(component,key=lambda n:(-len(adj[n]),n));q=[root];seen={root}
for k in q:
 for u in sorted(adj[k],key=lambda n:(-len(adj[n]),n)):
  if u not in seen:seen.add(u);q.append(u)
ids=q[:40];selected=m[m.REPORT_ID.isin(ids)].copy();selected.to_csv(O/'aarhus_selected.csv',index=False);edges=[e for e in edges if int(e['upstream']) in ids and int(e['downstream']) in ids];(O/'aarhus_edges.json').write_text(json.dumps(edges,indent=2))
base='http://iot.ee.surrey.ac.uk:8080/datasets/traffic/traffic_feb_june/'
def get(id):
 url=base+f'trafficData{id}.csv'
 try:
  with urllib.request.urlopen(url,timeout=60) as r:b=r.read()
  fn=f'trafficData{id}.csv.gz';(D/fn).write_bytes(gzip.compress(b,mtime=0));print(id,len(b),'OK',flush=True);return {'id':str(id),'url':url,'file':fn,'bytes':len(b),'sha256_raw':hashlib.sha256(b).hexdigest(),'status':'downloaded'}
 except Exception as e:print(id,repr(e),flush=True);return {'id':str(id),'url':url,'status':'failed','error':repr(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as e:r=list(e.map(get,ids))
(I/'aarhus_manifest.json').write_text(json.dumps({'source':'CityPulse, University of Surrey, Aarhus COWI Bluetooth observation links','selection':'largest weak component of endpoint-certified arcs, degree-tied BFS 40, before inspecting sensor outcomes','metadata_url':'http://iot.ee.surrey.ac.uk:8080/datasets/traffic/trafficMetaData.csv','component_size':len(component),'selected_ids':list(map(str,ids)),'metadata_edges_selected':len(edges),'files':r},indent=2))
