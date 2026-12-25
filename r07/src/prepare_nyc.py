"""Immutable early source and new link, real observations; geometric intake independent of outcomes."""
import json,gzip,hashlib,glob
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];D=P/'restored/raw/R06_data/nyc';E=P/'results'
m=json.loads((D/'nyc_manifest.json').read_text());geos={};rows=[];aud=[]
for r in m['reports']:
 sid=str(r['link']['link_id']);name=r['link']['link_name']
 if 'rows' in r:
  b=gzip.decompress((D/r['file']).read_bytes());assert hashlib.sha256(b).hexdigest()==r['sha256_raw'];a=pd.DataFrame(json.loads(b));assert len(a)==r['rows'];gb=(D/r['geometry_file']).read_bytes();assert hashlib.sha256(gb).hexdigest()==r['sha256_geometry'];g=max(json.loads(gb),key=lambda t:int(t['n']))['link_points']
 else:
  fs=sorted((P/'restored/missing').glob('*.csv'));a=pd.concat([pd.read_csv(f,dtype={'link_id':str}) for f in fs]);assert len(a)==30348;g=a.link_points.value_counts().index[0]
 a['link_id']=a.link_id.astype(str);assert a.link_id.eq(sid).all()
 pts=[list(map(float,t.split(','))) for t in g.split() if len(t.split(','))==2]
 geos[sid]={'name':name,'borough':r['link']['borough'],'latlon':pts}
 rows.append(a[['link_id','data_as_of','speed','travel_time','status','borough']]);aud.append({'id':sid,'records':len(a),'geom_points':len(pts)})
early=pd.concat(rows,ignore_index=True);assert len(early)==484728
for col in ["speed","travel_time","status"]:early[col]=pd.to_numeric(early[col],errors="coerce")
early.to_parquet(P/'early_nyc.parquet',index=False,compression='zstd')
(E/'nyc_geometry.json').write_text(json.dumps(geos,indent=2));(E/'early_intake.json').write_text(json.dumps(aud,indent=2))
print(len(early),len(geos))
