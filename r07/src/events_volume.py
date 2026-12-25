"""Retrospective event context; geometry only, no label leakage. ATR location-only preflight."""
import numpy as np,pandas as pd,json,re
from pathlib import Path
P=Path(__file__).resolve().parents[1];E=P/'results'
g=json.loads((E/'nyc_geometry.json').read_text())
a=pd.read_csv(next((P/'restored/crashes').glob('*.csv')));b=pd.read_csv(P/'fresh/NYC_crashes_MayAug.csv')
c=pd.concat([a,b],ignore_index=True);c['ts']=pd.to_datetime(c.crash_date.str[:10]+' '+c.crash_time.astype(str),format='mixed',errors='coerce');c['latitude']=pd.to_numeric(c.latitude,errors='coerce');c['longitude']=pd.to_numeric(c.longitude,errors='coerce');valid=c.ts.notna()&c.latitude.between(40.45,41)&c.longitude.between(-74.3,-73.65);c=c[valid].drop_duplicates('collision_id').copy()
def project(x):return (np.asarray(x)-[40.7,-74.])*[111195.,111195.*np.cos(np.radians(40.7))]
def distance(points,poly):
 points=np.asarray(points);a=poly[:-1];b=poly[1:];r=b-a;rr=np.sum(r*r,axis=1);good=rr>0;a=a[good];r=r[good];rr=rr[good];out=[]
 for pp in np.array_split(points,max(1,len(points)//3000)):
  v=pp[:,None,:]-a[None,:,:];t=np.clip((v*r).sum(-1)/rr,0,1);out.extend(np.sqrt(np.min(((v-t[:,:,None]*r)**2).sum(-1),axis=1)))
 return np.asarray(out)
pts=project(c[['latitude','longitude']].to_numpy());links=[];stats=[]
for sid,x in g.items():
 d=distance(pts,project(x['latlon']));q=c.loc[d<=200,['collision_id','ts']].copy();q['distance_m']=d[d<=200];q['link']=sid;links.append(q);stats.append({'link':sid,'50m':int((d<=50).sum()),'100m':int((d<=100).sum()),'200m':int((d<=200).sum())})
J=pd.concat(links,ignore_index=True);J.to_parquet(E/'collision_link_matches.parquet',index=False)
meta={'early_raw':len(a),'late_raw':len(b),'finite_coordinate_and_time_unique':len(c),'primary_distance_m':100,'primary_window_min':60,'linked_unique_100m':int(J[J.distance_m<=100].collision_id.nunique()),'link_event_pairs_100m':int((J.distance_m<=100).sum()),'by_link':stats,'scope':'Approximate local metric equirectangular distance to DOT polyline; retrospective crash proximity not adjudicated congestion or causal/known-at-issue.'}
# ATR sample geometry as NY State Plane ft, infer same CRS from magnitude and official metadata; no direction/name accepted by proximity alone.
v=pd.read_csv(P.parent/'R07_preflight/NYC_ATR_2024_JanApr.csv')
loc=v[['segmentid','street','direction','boro','wktgeom']].drop_duplicates().copy()
x=loc.wktgeom.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float);pg=json.loads((E/'nyc_projected_ft.json').read_text());XY=x.to_numpy();ds=np.column_stack([distance(XY,np.asarray(pg[k]))*.304800609601219 for k in pg]);ok=np.isfinite(ds).all(1);loc['nearest_link']=[list(pg)[i] for i in np.argmin(np.where(np.isfinite(ds),ds,np.inf),axis=1)];loc['nearest_distance_m']=np.min(ds,axis=1);loc['within100m']=loc.nearest_distance_m<=100
loc.to_csv(E/'atr_location_preflight.csv',index=False);meta['atr_rows']=len(v);meta['atr_distinct_segmentid']=int(v.segmentid.nunique());meta['atr_location_direction_rows']=len(loc);meta['atr_100m_location_direction_rows']=int(loc.within100m.sum());meta['atr_station_link_id_equivalence_verified']=False
meta['atr_close_candidates']=loc.loc[loc.within100m,['segmentid','street','direction','nearest_link','nearest_distance_m']].to_dict('records')
(E/'event_volume_qa.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2),flush=True)
