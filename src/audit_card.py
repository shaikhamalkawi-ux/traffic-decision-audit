"""Standalone localized decision audit and matched semantic controls.
Registry fields are trusted execution records, not claims supplied by a caller.
No reference rollout is required by audit_query.
"""
from pathlib import Path
import hashlib, json, copy
import numpy as np
from run_experiment import E,N,T,LAM,R,TAU,operator
def digest(a):
    a=np.asarray(a,dtype="<f8",order="C")
    return hashlib.sha256(str(a.shape).encode()+b"|"+a.tobytes()).hexdigest()
def register(p,b,x0,h,z):
    return dict(trajectory_sha256=digest(p),boundary_sha256=digest(b),initial_sha256=digest(x0),
        operator="LWR-Godunov-quadratic-open-1D",mode="closed-rollout",
        cells=N,steps=T,cfl=LAM,units="normalized-density",
        horizon=h,zone=z,zone_width=R,threshold=TAU)
def audit_query(record,registry,p,b,x0):
    """Return ERROR, EXCLUDED, HOLD, or an admitted binary decision.
    registry must be supplied independently by the execution/custody layer."""
    if not isinstance(record,dict) or set(record)!=set(registry):
        return {"status":"ERROR","reason":"schema"}
    if any(type(record[k]) is not type(registry[k]) or record[k]!=registry[k] for k in registry):
        return {"status":"EXCLUDED","reason":"record_registry_mismatch"}
    if p.shape!=(T+1,N) or b.shape!=(T,2) or x0.shape!=(N,):
        return {"status":"EXCLUDED","reason":"shape"}
    if not all((np.all(np.isfinite(a)) and np.all((a>=0)&(a<=1))) for a in (p,b,x0)):
        return {"status":"EXCLUDED","reason":"domain"}
    if (digest(p)!=record["trajectory_sha256"] or digest(b)!=record["boundary_sha256"] or digest(x0)!=record["initial_sha256"] or not np.array_equal(p[0],x0)):
        return {"status":"EXCLUDED","reason":"artifact_binding"}
    h,z=record["horizon"],record["zone"]
    if record["operator"]!="LWR-Godunov-quadratic-open-1D" or record["mode"]!="closed-rollout" or record["cells"]!=N or record["steps"]!=T or record["cfl"]!=LAM or record["units"]!="normalized-density" or record["zone_width"]!=R or record["threshold"]!=TAU or h not in (5,10,20) or z not in range(N//R):
        return {"status":"EXCLUDED","reason":"operator_or_query_scope"}
    lo=z*R; hi=lo+R
    rad=0.
    for j in range(1,h+1):
        d=np.abs(p[j]-operator(p[j-1:j],b[j-1:j])[0])
        rad+=d[max(0,lo-(h-j)):min(N,hi+(h-j))].sum()/R
    rad+=1e-12 # floating-point guard, not verified interval arithmetic
    m=p[h,lo:hi].mean()
    status="ALERT" if m-rad>=TAU else "CLEAR" if m+rad<TAU else "HOLD"
    return {"status":status,"mean":float(m),"radius":float(rad)}
def main():
    ar=np.load(E/"rollouts.npz")
    p=ar["shift_limited_flux_mlp"][0]
    b=ar["shift_boundary"][0]
    x0=ar["shift_reference"][0,0]
    expected=register(p,b,x0,20,0)
    cases=[("valid",expected.copy(),p,b,x0,None)]
    for field,val in [("mode","teacher-forced"),("operator","central-difference"),("cfl",.6),("units","vehicles-per-km"),("horizon",10),("zone",1),("threshold",.5),("trajectory_sha256","0"*64),("boundary_sha256","0"*64)]:
        mut=expected.copy(); mut[field]=val
        cases.append(("change_"+field,mut,p,b,x0,"EXCLUDED"))
    mut=expected.copy(); del mut["mode"]
    cases.append(("missing_mode",mut,p,b,x0,"ERROR"))
    p2=p.copy(); p2[3,0]+=.00001
    cases.append(("replace_prediction_bytes",expected.copy(),p2,b,x0,"EXCLUDED"))
    b2=b.copy(); b2[1,0]+=.00001
    cases.append(("replace_boundary_bytes",expected.copy(),p,b2,x0,"EXCLUDED"))
    x2=x0.copy(); x2[0]+=.00001
    cases.append(("replace_initial_bytes",expected.copy(),p,b,x2,"EXCLUDED"))
    results=[]
    for name,record,pp,bb,xx,wanted in cases:
        got=audit_query(record,expected,pp,bb,xx)
        assert (got["status"] in ("ALERT","CLEAR","HOLD") if wanted is None else got["status"]==wanted)
        results.append(dict(case=name,expected=wanted or "ADMISSIBLE",**got))
    # Independent recomputation of every shifted/nominal limited-flux query using the actual contract.
    n=wrong=release=hold=excluded=0
    for part in ("nominal","shift"):
        preds=ar[part+"_limited_flux_mlp"]; boundaries=ar[part+"_boundary"]; refs=ar[part+"_reference"]
        for i,pp in enumerate(preds):
            for h in (5,10,20):
                for z in range(N//R):
                    r=register(pp,boundaries[i],refs[i,0],h,z)
                    ans=audit_query(r,r.copy(),pp,boundaries[i],refs[i,0])
                    n+=1
                    if ans["status"] in ("ALERT","CLEAR"):
                        release+=1
                        y=refs[i,h,z*R:(z+1)*R].mean()>=TAU
                        wrong+=int((ans["status"]=="ALERT")!=y)
                    elif ans["status"]=="HOLD": hold+=1
                    else: excluded+=1
    assert wrong==0 and excluded==0
    (E/"card_checks.json").write_text(json.dumps(dict(matched_controls=results,limited_flux_queries=n,released=release,held=hold,excluded=excluded,wrong=wrong),indent=2)+"\n")
    print(n,release,hold,excluded,wrong)
if __name__=="__main__": main()
