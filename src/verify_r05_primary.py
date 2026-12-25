"""Independent recomputation of the two R05 published-primary Bay counts from frozen query records."""
from pathlib import Path
import numpy as np,pandas as pd,json
P=Path(__file__).resolve().parents[1];E=P/'evidence';d=pd.read_parquet(E/'r05_bay_queries.parquet')
d=d[d.observed];out={}
for h in [15,30,60]:
 c=d[(d.partition=='calibration')&(d.model=='Graph reference')&(d.horizon_min==h)];t=d[(d.partition=='test')&(d.model=='Local neural')&(d.horizon_min==h)]
 err=(c.truth-c.reference).to_numpy();p=t.prediction.to_numpy();r=t.reference.to_numpy();y=t.truth.to_numpy();a=p<=.7;wrong=a!=(y<=.7);q=lambda x:np.quantile(x,.9,method="higher");b=q(abs(err));l=q(np.maximum(-err,0));u=q(np.maximum(err,0))
 for name,lo,hi in [('symmetric',b,b),('directional',l,u)]:
  release=np.where(a,r+hi+1e-10<=.7,r-lo-1e-10>.7);z=out.setdefault(name,{'eligible':0,'released':0,'wrong':0});z['eligible']+=len(t);z['released']+=int(release.sum());z['wrong']+=int((release&wrong).sum())
assert (out['symmetric']['released'],out['symmetric']['wrong'])==(259848,2580)
assert (out['directional']['released'],out['directional']['wrong'])==(267565,3657)
(E/'r06_r05_reproduction.json').write_text(json.dumps(out,indent=2));print(out)
