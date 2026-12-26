"""Independent graph replay, scalar decision theorem, and cross-file arithmetic."""
from pathlib import Path
import json,itertools,math
from collections import defaultdict,deque
import numpy as np,pandas as pd,pyarrow.parquet as pq
P=Path(__file__).resolve().parents[1];I=P/'inputs';O=P/'results'
sites={s['Id']:s for s in json.loads((O/'uk_all_chain_sites.json').read_text())};edges=json.loads((O/'uk_all_chain_edges.json').read_text());ret=json.loads((O/'uk_edges_retained.json').read_text());graphs=defaultdict(set);ways={}
for road in ['m4','m5']:
 for w in json.loads((I/f'osm_{road}_meta.json').read_text())['elements']:
  assert w['timestamp']<='2024-06-01T00:00:00Z'
  t=w['tags'];c=t.get('carriageway_ref')
  if t.get('ref')!=road.upper() or t.get('highway')!='motorway' or c not in ['A','B'] or t.get('oneway') not in ['yes','1','-1']:continue
  n=w['nodes'][::-1] if t['oneway']=='-1' else w['nodes'];graphs[road,c].update(zip(n,n[1:]));ways[w['id']]=(road,c,set(zip(n,n[1:])))
for s in sites.values():
 road,c,G=ways[s['way']];assert (road,c)==(s['road'],s['carriageway']) and (s['u'],s['v']) in G and s['snap_m']<=35 and s['heading_cos']>=.12 and not s['ambiguous']
def reach(G,start,end):
 a=defaultdict(set)
 for u,v in G:a[u].add(v)
 todo=[start];seen=set()
 while todo:
  n=todo.pop()
  if n==end:return True
  if n not in seen:seen.add(n);todo.extend(a[n]-seen)
 return False
direct={}
for e in edges:
 a,b=sites[e['upstream']],sites[e['downstream']];assert a['road']==b['road']==e['road'] and a['carriageway']==b['carriageway']==e['carriageway'] and a['direction']==b['direction']
 G=graphs[e['road'],e['carriageway']];n=e['nodes'];assert n[0]==a['u'] and n[-1]==b['v'] and all((u,v) in G for u,v in zip(n,n[1:])) and e['distance_m']>0
 assert not reach(G,b['v'],a['u']);direct[a['Id'],b['Id']]=e
for e in ret:
 p=e['segment_witnesses'];assert p[0][0]==e['upstream'] and p[-1][1]==e['downstream'] and all(a[1]==b[0] for a,b in zip(p,p[1:]));assert abs(sum(direct[tuple(a)]['distance_m'] for a in p)-e['distance_m'])<1e-7
# Exact interval extrema and monotonicity, exhaustive finite endpoint grid with threshold equality.
intervals=[(a,b) for a in [-1.,0.,.7,1.] for b in [-1.,0.,.7,1.] if a<=b];ncheck=0
for seq in itertools.product(intervals,repeat=3):
 for pred in [.4,.7,.9]:
  for ratio in [1,2,5,10]:
   alert=pred<=.7;lo=min(x[0] for x in seq);hi=max(x[1] for x in seq)
   def loss(v):return (0 if v<=.7 else 1) if alert else (ratio if v<=.7 else 0)
   exact=max(loss(v) for i in seq for v in i);formula=(int(hi>.7) if alert else ratio*int(lo<=.7));assert exact==formula
   before=max(loss(v) for i in seq[:2] for v in i);assert formula>=before;ncheck+=1
# Enumerated quota optima vs sorted costs, no inference about observed truth from interval budgets.
rng=np.random.default_rng(804);quota=0
for _ in range(500):
 n=int(rng.integers(2,10));cost=rng.choice([0,1,5],n);q=int(rng.integers(1,n+1));assert sum(sorted(cost)[:q])==min(sum(cost[list(a)]) for a in itertools.combinations(range(n),q));quota+=1
qa={'uk_original_path_checks':len(edges),'uk_retained_path_checks':len(ret),'uk_station_metadata_checks':len(sites),'interval_theorem_cases':ncheck,'quota_exhaustive_cases':quota,'sources':{}}
for s in ['uk','pems08','aarhus']:
 d=pd.read_csv(O/f'{s}_daily.csv.gz');a=pd.read_csv(O/f'{s}_aggregate.csv');g=['source','family','variant','horizon','method','ratio','quota'];num=['eligible','released','fc','fa','held','cost','interval_miss'];r=d.groupby(g)[num].sum().sort_index();t=a.set_index(g)[num].sort_index();pd.testing.assert_frame_equal(r,t)
 assert np.array_equal(d.released,np.floor(d.quota*d.eligible).astype(int));assert (d.fc+d.fa<=d.released).all();assert (d.eligible==d.released+d.held).all();assert (d.cost==d.ratio*d.fc+d.fa).all()
 f=json.loads((O/f'{s}_forecast_qa.json').read_text());par=pq.ParquetFile(O/f'{s}_queries.parquet');assert par.metadata.num_rows==f['query_rows'];assert f['max_identity_gap']<1e-10 and f['max_bound_violation']<1e-10
 qa['sources'][s]={'daily_rows':len(d),'aggregate_rows':len(a),'query_rows':par.metadata.num_rows,'fits':len(f['fits']),'aggregate_numeric_cells':len(a)*len(num),'max_identity_gap':f['max_identity_gap'],'max_bound_violation':f['max_bound_violation']}
(O/'independent_qa.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2))
