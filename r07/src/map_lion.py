"""Execute with system Python/GDAL. Conservatively verify paths and node level/direction; no false junctions from proximity."""
from osgeo import ogr,osr
import numpy as np,json,math,sys
from pathlib import Path
P=Path(__file__).resolve().parents[1];E=P/'results';g=json.loads((E/'nyc_geometry.json').read_text());release=sys.argv[1] if len(sys.argv)>1 else '24a';folder='lion' if release=='24a' else 'lion24b';ds=ogr.Open(str(P/'restored'/folder/'lion/lion.gdb'));l=ds.GetLayerByName('lion')
src=osr.SpatialReference();src.ImportFromEPSG(4326);src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);dst=l.GetSpatialRef();dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);tr=osr.CoordinateTransformation(src,dst)
# Geodatabase US survey feet. Distances in metres.
unit=dst.GetLinearUnits()
def pxy(latlon):
 return np.array([tr.TransformPoint(lon,lat)[:2] for lat,lon in latlon])
def sample(xy,step=25):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))*unit];t=np.linspace(0,d[-1],max(2,int(d[-1]/step)+1));return np.column_stack([np.interp(t,d,xy[:,i]) for i in range(2)])
def point(a):
 p=ogr.Geometry(ogr.wkbPoint);p.AddPoint_2D(float(a[0]),float(a[1]));return p
def node(f,k):return (f.GetField('NodeID'+k),f.GetField('NodeLevel'+('F' if k=='From' else 'T')))
# Name matching conservative common tokens. Several bridges/tunnels span outside NYC data.
aliases={'4329472':['LINCOLN TUNNEL'],'4329473':['LINCOLN TUNNEL'],'4329507':['LINCOLN TUNNEL'],'4329508':['LINCOLN TUNNEL'],'4456450':['FDR','FRANKLIN D ROOSEVELT','TRIBOROUGH','ROBERT F KENNEDY','RFK'],'4456452':['FDR','FRANKLIN D ROOSEVELT','TRIBOROUGH','ROBERT F KENNEDY','RFK'],'4456494':['WEST STREET','BROOKLYN BATTERY','HUGH L CAREY'],'4456501':['BROOKLYN BATTERY','HUGH L CAREY'],'4456496':['BRONX WHITESTONE','WHITESTONE BRIDGE'],'4456498':['HUTCHINSON','BRONX WHITESTONE','WHITESTONE BRIDGE'],'4616228':['MAJOR DEEGAN','NEW YORK STATE THRUWAY'],'4616246':['BRUCKNER'],'4616247':['BRUCKNER'],'4616250':['HUTCHINSON'],'4616252':['BRONX RIVER'],'4616255':['MAJOR DEEGAN','TRIBOROUGH','ROBERT F KENNEDY']}
out={};projected={}
for sid,x in g.items():
 xy=pxy(x['latlon']);s=sample(xy);projected[sid]=xy.tolist();pad=200/unit;l.SetSpatialFilterRect(float(s[:,0].min()-pad),float(s[:,1].min()-pad),float(s[:,0].max()+pad),float(s[:,1].max()+pad));l.ResetReading();roads=[]
 for f in l:
  # only vehicular directions; no pedestrian/nonstreet feature; plus route name compatibility.
  direction=f.GetField('TrafDir');name=(str(f.GetField('Street'))+' '+str(f.GetField('SAFStreetName'))).upper()
  if direction not in ('W','A','T') or not any(a in name for a in aliases.get(sid,[])):continue
  geom=f.GetGeometryRef()
  if geom is None:continue
  roads.append((str(f.GetField('SegmentID')),name,node(f,'From'),node(f,'To'),direction,geom.Clone()))
 if not roads:
  out[sid]={'road_candidates':0,'pass':False,'reason':'no compatible vehicular name candidates'};continue
 near=[];dist=[];second=[]
 for a in s:
  p=point(a);vv=sorted([(float(p.Distance(r[-1]))*unit,i) for i,r in enumerate(roads)],key=lambda z:z[0]);dist.append(vv[0][0]);near.append(vv[0][1]);second.append(vv[1][0]-vv[0][0] if len(vv)>1 else 9999)
 seq=[near[0]]+[v for u,v in zip(near,near[1:]) if u!=v]
 # Resolve directed trail via level-specific endpoints. If geometry supports both directions, no unique path.
 def states(i):
  r=roads[i];return [(r[2],r[3])] if r[4]=='W' else [(r[3],r[2])] if r[4]=='A' else [(r[2],r[3]),(r[3],r[2])]
 def trail(q):
  end={b for a,b in states(q[0]) if a[0] and b[0]};start={a for a,b in states(q[0]) if a[0] and b[0]}
  # track exact allowed start and end pairs; node levels cannot be missing
  paths={(a,b) for a,b in states(q[0]) if all(a) and all(b)}
  for i in q[1:]:paths={(x,b) for x,y in paths for a,b in states(i) if y==a and all(a) and all(b)}
  return list(paths)
 forward=trail(seq);reverse=trail(seq[::-1]);dist=np.array(dist);amb=np.mean(np.array(second)<5)
 # A path only considered verified if >=2 contiguous road features, median & endpoints & high 90% proximity and unique orientation;
 # report orientation of source polyline unknown unless route direction confirmed, so connectivity is candidate only.
 geompass=bool(np.median(dist)<=30 and max(dist[0],dist[-1])<=75 and np.quantile(dist,.9)<=60)
 trailpass=bool(len(seq)>=2 and (len(forward)+len(reverse)==1) and amb<=.20)
 passed=geompass and trailpass
 out[sid]={'road_candidates':len(roads),'samples':len(s),'median_m':float(np.median(dist)),'p90_m':float(np.quantile(dist,.9)),'endpoints_m':[float(dist[0]),float(dist[-1])],'ambiguity_lt5m_fraction':float(amb),'sequence_features':len(seq),'unique_directional_trail':trailpass,'geom_pass':geompass,'pass':passed,'candidate_path':[(roads[i][0],roads[i][1],roads[i][2],roads[i][3],roads[i][4]) for i in seq],'forward_paths':forward,'reverse_paths':reverse}
 print(sid,out[sid]['median_m'],out[sid]['endpoints_m'],len(seq),passed,flush=True)
l.SetSpatialFilter(None)
# Build directed endpoint matches only from passed paths, check node levels. Direction is the unique permitted trail, not assumed from polyline order.
edges=[]
for a,va in out.items():
 if not va.get('pass'):continue
 aa=(va['forward_paths']+va['reverse_paths'])[0]
 for b,vb in out.items():
  if a==b or not vb.get('pass'):continue
  bb=(vb['forward_paths']+vb['reverse_paths'])[0]
  if aa[1]==bb[0]:edges.append([a,b])
(E/('lion_mapmatch.json' if release=='24a' else 'lion_mapmatch_'+release+'.json')).write_text(json.dumps({'crs':dst.GetName(),'metres_per_unit':unit,'matches':out,'edges_candidate':edges,'passes':sum(x.get('pass',False) for x in out.values()),'gate':'>=8 links and >=3 directed inter-link connections; additional manual validation required'},indent=2));(E/('nyc_projected_ft.json' if release=='24a' else 'nyc_projected_ft_'+release+'.json')).write_text(json.dumps(projected))
print('passes',sum(x.get('pass',False) for x in out.values()),'edges',edges,flush=True)
