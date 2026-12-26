"""Pre-outcome direction-certified mainline path matching. No distance-only links."""
from pathlib import Path
import json,math,heapq,re,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];I=P/'inputs';O=P/'results';S=json.loads((I/'webtris.raw').read_text())['sites']
B={'m4':(51.37,-1.31,51.54,-.83),'m5':(51.47,-2.68,51.66,-2.35)}
all_selected=[];all_chain=[];all_edges=[];ledger=[];edge=[];mapqa={}
def xy(lat,lon,lat0):return np.array([lon*111320*math.cos(math.radians(lat0)),lat*110574])
def shortest(adj,start,goal):
 if start==goal:return 0.,[start]
 dist={start:0.};prev={};h=[(0.,start)]
 while h:
  d,u=heapq.heappop(h)
  if d!=dist[u]:continue
  if u==goal:
   path=[u]
   while u!=start:u=prev[u];path.append(u)
   return d,path[::-1]
  for v,w in adj.get(u,{}).items():
   if d+w<dist.get(v,float('inf')):dist[v]=d+w;prev[v]=u;heapq.heappush(h,(d+w,v))
 return float('inf'),[]
def path(a,b,adj):
 if a['u']==b['u'] and a['v']==b['v'] and b['t']>a['t']+1e-8:
  return (b['t']-a['t'])*a['length'],[a['u'],a['v']],True
 d,pp=shortest(adj,a['v'],b['u'])
 if not pp:return float('inf'),[],False
 # all internal exact node transitions unique along this restricted motorway/carriageway graph
 unique=all(len(adj.get(n,{}))==1 for n in pp[:-1])
 return (1-a['t'])*a['length']+d+b['t']*b['length'],[a['u']]+pp+[b['v']],unique
for road,box in B.items():
 lat0=(box[0]+box[2])/2;f=I/f'osm_{road}_meta.json'
 if not f.exists():f=I/f'osm_{road}_current.json'
 J=json.loads(f.read_text());ways=J['elements'];timestamps=[w.get('timestamp') for w in ways];hist=bool(timestamps and all(t is not None and t<='2024-06-01T00:00:00Z' for t in timestamps));mapqa[road]={'source_file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'way_count':len(ways),'historical_version_verified':hist,'latest_way_timestamp':max((v or '' for v in timestamps),default=''),'groups':{}}
 for c in ['A','B']:
  car=[w for w in ways if w.get('tags',{}).get('ref')==road.upper() and w['tags'].get('highway')=='motorway' and w['tags'].get('carriageway_ref')==c and w['tags'].get('oneway') in ['yes','1','-1']]
  adj={};segs=[]
  for w in car:
   nodes=w['nodes'];geo=w['geometry']
   if w['tags']['oneway']=='-1':nodes=nodes[::-1];geo=geo[::-1]
   for u,v,a,b in zip(nodes,nodes[1:],geo,geo[1:]):
    x=xy(a['lat'],a['lon'],lat0);y=xy(b['lat'],b['lon'],lat0);dist=float(np.linalg.norm(y-x))
    if dist<=.001:continue
    adj.setdefault(u,{})[v]=dist;segs.append((u,v,x,y,dist,w['id']))
  candidates=[s for s in S if s.get('Status')=='Active' and re.fullmatch(road.upper()+r'/\d+'+c,s.get('Name') or '') and 'priority 1 on link' in (s.get('Description') or '') and box[0]+.008<s['Latitude']<box[2]-.008 and box[1]+.008<s['Longitude']<box[3]-.008]
  matches=[]
  for s in candidates:
   desc=s['Description'];direct=desc.split(';')[-1].strip().lower();z=xy(s['Latitude'],s['Longitude'],lat0)
   vec={'eastbound':np.array([1,0]),'westbound':np.array([-1,0]),'northbound':np.array([0,1]),'southbound':np.array([0,-1])}.get(direct)
   if vec is None:continue
   ranked=[]
   for u,v,x,y,d,w in segs:
    slope=float(np.dot((y-x)/d,vec))
    if slope<.12:continue
    t=float(np.clip(np.dot(z-x,y-x)/d**2,0,1));snap=x+t*(y-x);dd=float(np.linalg.norm(z-snap))
    ranked.append((dd,u,v,t,d,w,snap,slope))
   if not ranked:continue
   ranked.sort(key=lambda a:(a[0],a[5],a[1]));dd,u,v,t,d,w,snap,sl=ranked[0]
   ambiguous=any(r[0]<=dd+5 and np.linalg.norm(r[6]-snap)>12 and not ({u,v}&{r[1],r[2]}) for r in ranked[1:])
   record={**s,'road':road,'carriageway':c,'direction':direct,'way':w,'u':u,'v':v,'t':t,'length':d,'snap_m':dd,'heading_cos':sl,'ambiguous':bool(ambiguous),'pass':bool(dd<=35 and not ambiguous),'map_historical':hist}
   ledger.append(record)
   if record['pass']:matches.append(record)
  # long connected chain via all directed path relationships (order station geometries, path certificates)
  C=len(matches);D={}
  for a in matches:
   for b in matches:
    if a['Id']!=b['Id']:
     d,n,u=path(a,b,adj)
     if u and 20<d<60000:D[(a['Id'],b['Id'])]=(d,n)
  # choose start with max reachable set; deterministic tie by station ID; no speed outcomes
  if not matches:continue
  starts=sorted(matches,key=lambda a:(-sum((a['Id'],b['Id']) in D for b in matches),int(a['Id'])))
  start=starts[0];chain=[start]+sorted([b for b in matches if (start['Id'],b['Id']) in D],key=lambda b:D[(start['Id'],b['Id'])][0])
  # ensure consecutive certified edge; prune branches deterministically
  linear=[chain[0]]
  for b in chain[1:]:
   if (linear[-1]['Id'],b['Id']) in D:linear.append(b)
  pos=np.array([0]+[D[(start['Id'],b['Id'])][0] for b in linear[1:]])
  # evenly spaced in path distance, unique, max 8
  sel=[]
  for x in np.linspace(0,pos[-1],min(8,len(pos))):
   for j in np.argsort(abs(pos-x),kind='stable'):
    if j not in sel:sel.append(int(j));break
  selected=[linear[j] for j in sorted(sel)]
  all_chain.extend(linear)
  for a,b in zip(linear,linear[1:]):
   d,n,unique=path(a,b,adj);rev,_,_=path(b,a,adj);assert unique and d>0 and np.isfinite(d) and not np.isfinite(rev)
   all_edges.append({"upstream":a["Id"],"downstream":b["Id"],"road":road,"carriageway":c,"direction":a["direction"],"distance_m":d,"nodes":n,"reverse_reachable":False,"map_historical":hist})
  for a,b in zip(selected,selected[1:]):
   d,n,unique=path(a,b,adj);rev,_,_=path(b,a,adj);assert unique and d>0 and np.isfinite(d) and not np.isfinite(rev)
   edge.append({'upstream':a['Id'],'downstream':b['Id'],'road':road,'carriageway':c,'direction':a['direction'],'distance_m':d,'nodes':n,'reverse_reachable':False,'map_historical':hist})
  all_selected.extend(selected);mapqa[road]['groups'][c]={'candidate_sites':len(candidates),'passed_sites':len(matches),'connected_chain':len(linear),'selected':len(selected),'edges':max(0,len(selected)-1),'snap_max_m':max((a['snap_m'] for a in selected),default=None),'span_m':float(pos[-1])}
  print(road,c,mapqa[road]['groups'][c],[(x['Id'],x['Name'],round(x['snap_m'],1)) for x in selected],flush=True)
(O/'uk_all_chain_sites.json').write_text(json.dumps(all_chain,indent=2));(O/'uk_all_chain_edges.json').write_text(json.dumps(all_edges,indent=2));(O/'uk_site_match_ledger.json').write_text(json.dumps(ledger,indent=2));(O/'uk_selected_sites.json').write_text(json.dumps(all_selected,indent=2));(O/'uk_directed_edges.json').write_text(json.dumps(edge,indent=2));(O/'uk_map_qa.json').write_text(json.dumps(mapqa,indent=2));assert len(all_selected)>=16 and len(edge)>=12
