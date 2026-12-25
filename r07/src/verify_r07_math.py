"""R07 protocol: deterministic independent numerical/enumeration checks, not traffic model experiments."""
from itertools import combinations, product
import json
from pathlib import Path
import numpy as np

rng=np.random.default_rng(7107)
# e_j=A_j e_{j-1}+d_j; each A_j nonnegative/substochastic, aligned initial state.
# v_j=w^T A_h ... A_{j+1}; signed attributed discrepancy and component-wise sharp box.
max_identity=0.; max_bound_violation=0.; max_sharp_error=0.; instances=0; strict_local=0
for n,h in product([2,3,5,8],[1,2,3,4,6]):
    for _ in range(30):
        w=rng.random(n);w/=w.sum(); mats=[]; envelopes=[]; defects=[]
        for j in range(h):
            A=rng.random((n,n));A*=rng.uniform(.1,1.,(n,1))/A.sum(axis=1,keepdims=True);mats.append(A)
            lo=rng.random(n);hi=rng.random(n);envelopes.append((lo,hi));defects.append(rng.uniform(-lo,hi))
        e=np.zeros(n)
        for A,d in zip(mats,defects):e=A@e+d
        vs=[None]*h;v=w.copy()
        for j in reversed(range(h)):
            vs[j]=v.copy();v=v@mats[j]
        signed=sum(v@d for v,d in zip(vs,defects));lower=-sum(v@lo for v,(lo,hi) in zip(vs,envelopes));upper=sum(v@hi for v,(lo,hi) in zip(vs,envelopes))
        extreme_lo=np.zeros(n);extreme_hi=np.zeros(n)
        for A,(lo,hi) in zip(mats,envelopes):extreme_lo=A@extreme_lo-lo;extreme_hi=A@extreme_hi+hi
        max_identity=max(max_identity,abs(float(w@e-signed)))
        max_bound_violation=max(max_bound_violation,float(lower-signed),float(signed-upper))
        max_sharp_error=max(max_sharp_error,abs(float(w@extreme_lo-lower)),abs(float(w@extreme_hi-upper)))
        # independently compare with a scalar row-sum bound using upper envelope max
        g=0.
        for A,(lo,hi) in zip(mats,envelopes):g=float(np.max(A.sum(axis=1)))*g+float(np.max(hi))
        assert upper<=g+1e-12
        strict_local+=int(upper<g-1e-12);instances+=1
assert max_identity<1e-11 and max_bound_violation<1e-11 and max_sharp_error<1e-11

# If groups are known when forecast issued, require lower/upper group release counts.
# For each group select its L_g least-loss items. Use cheapest remaining marginal costs globally subject to U_g.
# Compare every candidate subset with greedy result for small instances.
def greedy(cost,g,L,U,K):
    sel=[];used=[0]*len(L);remain=[]
    for k in range(len(L)):
        indices=sorted([i for i,z in enumerate(g) if z==k],key=lambda i:(cost[i],i))
        sel.extend(indices[:L[k]]); used[k]=L[k]; remain.extend(indices[L[k]:U[k]])
    remain.sort(key=lambda i:(cost[i],i))
    for i in remain:
        if len(sel)==K:break
        k=g[i]
        if used[k]<U[k]:sel.append(i);used[k]+=1
    return tuple(sel)
quota_cases=0; candidate_subsets=0
for _ in range(250):
    n=8;g=tuple(int(x) for x in [0,0,0,1,1,1,2,2]);cost=[int(x) for x in rng.choice([0,1,2,5,10],size=n)]
    sizes=[g.count(k) for k in range(3)]
    L=[int(rng.integers(0,s+1)) for s in sizes];U=[int(rng.integers(l,s+1)) for l,s in zip(L,sizes)]
    for K in range(sum(L),sum(U)+1):
        result=greedy(cost,g,L,U,K);cts=[sum(g[i]==k for i in result) for k in range(3)];assert len(result)==K and all(l<=c<=u for l,c,u in zip(L,cts,U))
        v=float(sum(cost[i] for i in result));vals=[]
        for S in combinations(range(n),K):
            c=[sum(g[i]==k for i in S) for k in range(3)];candidate_subsets+=1
            if all(l<=x<=u for l,x,u in zip(L,c,U)):vals.append(sum(cost[i] for i in S))
        assert vals and v==min(vals);quota_cases+=1
result={'status':'PASS','purpose':'finite checks of conditional results; not proof or field evidence','rng_seed':7107,'time_varying_graph_cases':instances,'max_signed_identity_abs_error':max_identity,'max_bound_violation':max_bound_violation,'max_box_endpoint_abs_error':max_sharp_error,'upper_local_strictly_better_than_row_sum_bound':strict_local,'stratified_quota_cases':quota_cases,'candidate_subsets_enumerated':candidate_subsets,'limitations':['Conditional on aligned reference/forecast start and declared nonnegative matrices and independent coordinate defect box.','Quota result assumes disjoint groups, feasible integer lower/upper quotas, fixed cost, and additive robust objective; no empirical risk guarantee.','If group labels unavailable at issue time, group quotas cannot be implemented prospectively.']}
Path(__file__).with_name('R07_math_prechecks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
