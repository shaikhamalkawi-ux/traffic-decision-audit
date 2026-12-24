"""Reproduce the bounded traffic-forecast audit experiment.
Python 3; all traffic fields are generated, not measured.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys, csv, json, hashlib, warnings, platform
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/"evidence"; F=ROOT/"figures"
E.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
N=48; T=20; LAM=.7; R=8; TAU=.60
HORIZONS=(5,10,20); SEEDS={"train":6001,"calibration":6002,"nominal":6003,"shift":6004,"checks":6005}
SIZES={"train":180,"calibration":100,"nominal":200,"shift":200}
def q(u): return u*(1-u)
def flow(a,b):
    return np.minimum(q(np.minimum(a,.5)),q(np.maximum(b,.5)))
def ghost_windows(x,b):
    v=np.concatenate([b[:,0:1],x,b[:,1:2]],axis=1)
    return v[:,:-2],v[:,1:-1],v[:,2:]
def operator(x,b):
    l,c,r=ghost_windows(x,b)
    return c-LAM*(flow(c,r)-flow(l,c))
def reference_scalar(x,b):
    # Independent loop implementation, used for arithmetic audit spot checks.
    ext=[float(b[0]),*map(float,x),float(b[1])]
    def flux(a,b):
        d=a*(1-a) if a<=.5 else .25
        s=b*(1-b) if b>=.5 else .25
        return min(d,s)
    Q=np.array([flux(ext[j],ext[j+1]) for j in range(N+1)])
    return np.asarray(x)-LAM*np.diff(Q)
def dataset(part):
    rng=np.random.default_rng(SEEDS[part]); size=SIZES[part]; shift=part=="shift"
    x=np.empty((size,N)); b=np.empty((size,T,2))
    for i in range(size):
        k=int(rng.integers(4,8) if shift else rng.integers(2,5))
        cut=np.sort(rng.choice(np.arange(1,N),k-1,replace=False))
        # Independent scenario generation; shifted group has thinner queues and more extreme states.
        values=rng.uniform(.025,.975,k) if shift else rng.uniform(.10,.90,k)
        x[i]=np.repeat(values,np.diff(np.r_[0,cut,N]))
        for j in range(2):
            if shift:
                z=rng.uniform(.025,.975,4)
                changes=np.sort(rng.choice(np.arange(1,T),3,replace=False))
            else:
                z=rng.uniform(.1,.9,2)
                changes=np.array([rng.integers(5,16)])
            b[i,:,j]=np.repeat(z,np.diff(np.r_[0,changes,T]))
    ref=np.empty((size,T+1,N)); ref[:,0]=x
    for t in range(T): ref[:,t+1]=operator(ref[:,t],b[:,t])
    assert np.all((ref>=0)&(ref<=1))
    return ref,b
def train(ref,b):
    x=ref[:,:-1].reshape(-1,N); bn=b.reshape(-1,2)
    l,c,r=ghost_windows(x,bn)
    rng=np.random.default_rng(6201)
    sel=rng.choice(l.size,60000,replace=False)
    X=np.stack((l,c,r),axis=-1).reshape(-1,3); Y=(ref[:,1:]-ref[:,:-1]).ravel()
    direct=MLPRegressor(hidden_layer_sizes=(32,32),activation="tanh",solver="adam",
        alpha=1e-6,batch_size=512,learning_rate_init=.002,max_iter=75,
        random_state=6202,tol=1e-7,n_iter_no_change=12)
    direct.fit(X[sel],Y[sel])
    inputs=np.stack((c[:,:-1],c[:,1:]),axis=-1).reshape(-1,2)
    labels=flow(inputs[:,0],inputs[:,1])
    s=rng.choice(len(labels),60000,replace=False)
    flux=MLPRegressor(hidden_layer_sizes=(32,32),activation="tanh",solver="adam",
        alpha=1e-6,batch_size=512,learning_rate_init=.002,max_iter=75,
        random_state=6203,tol=1e-7,n_iter_no_change=12)
    flux.fit(inputs[s],labels[s])
    return direct,flux,{"direct_iterations":direct.n_iter_,"flux_iterations":flux.n_iter_,
        "direct_training_mse":float(np.mean((direct.predict(X[sel])-Y[sel])**2)),
        "flux_training_mse":float(np.mean((flux.predict(inputs[s])-labels[s])**2))}
def forecast(ref,b,model,direct,flux):
    p=np.empty_like(ref); p[:,0]=ref[:,0]
    for t in range(T):
        x=p[:,t]; bn=b[:,t]
        if model=="Persistence": y=x.copy()
        elif model=="Direct MLP":
            l,c,r=ghost_windows(x,bn)
            y=np.clip(x+direct.predict(np.stack((l,c,r),axis=-1).reshape(-1,3)).reshape(x.shape),0,1)
        elif model in ("Flux MLP","Limited flux MLP"):
            f=flux.predict(np.stack((x[:,:-1],x[:,1:]),axis=-1).reshape(-1,2)).reshape(len(x),N-1)
            f=np.clip(f,0,.25)
            if model=="Limited flux MLP":
                f=np.minimum(f,np.minimum(x[:,:-1]/LAM,(1-x[:,1:])/LAM))
            f=np.column_stack((flow(bn[:,0],x[:,0]),f,flow(x[:,-1],bn[:,1])))
            y=x-LAM*np.diff(f,axis=1) # no state clipping: preserve telescoping
        p[:,t+1]=y
    return p
def residual(p,b):
    return np.stack([p[:,t+1]-operator(p[:,t],b[:,t]) for t in range(T)],axis=1)
def vals(p,ref,b,part,model):
    d=residual(p,b); ab=np.abs(d)
    admissible=np.all(np.isfinite(p)&(p>=0)&(p<=1),axis=(1,2))
    assert p.shape==ref.shape and np.array_equal(p[:,0],ref[:,0]) and b.shape==(len(p),T,2)
    assert np.all(np.isfinite(b)&(b>=0)&(b<=1))
    rows=[]
    for h in HORIZONS:
        for z in range(N//R):
            lo=z*R; hi=lo+R
            exact=ref[:,h,lo:hi].mean(1); pred=p[:,h,lo:hi].mean(1)
            # Each defect at output time j lies inside its backward light cone from the query zone.
            cone=np.zeros(len(p))
            for j in range(1,h+1):
                width=h-j
                cone+=ab[:,j-1,max(0,lo-width):min(N,hi+width)].sum(1)
            cone/=R
            glob=ab[:,:h,:].sum(axis=(1,2))/R
            # Deliberately non-certifying heuristic: cancellation-prone signed mass imbalance.
            mass=np.abs(d[:,:h,:].sum(2)).sum(1)/R
            for i in range(len(p)):
                rows.append(dict(part=part,model=model,case=i,horizon=h,zone=z,truth=float(exact[i]),prediction=float(pred[i]),error=float(abs(pred[i]-exact[i])),
                    local=float(cone[i]),global_bound=float(glob[i]),mass_abs=float(mass[i]),admitted=bool(admissible[i])))
    return rows,d,admissible
def summary(rows,guards,fields):
    out=[]
    for (part,model,h),rr in fields.items():
        n=len(rr); admissible=np.array([x["admitted"] for x in rr])
        y=np.array([x["truth"] for x in rr]); p=np.array([x["prediction"] for x in rr]); err=np.abs(y-p)
        for method in ("Always","Empirical95","Mass-only","Global","Local-cone"):
            radii={"Always":np.zeros(n),"Empirical95":np.repeat(guards[(model,h)],n),
                "Mass-only":np.array([x["mass_abs"] for x in rr]),
                "Global":np.array([x["global_bound"] for x in rr]),
                "Local-cone":np.array([x["local"] for x in rr])}
            rad=radii[method]+(1e-12 if method in ("Global","Local-cone") else 0.)
            # All methods observe the same finite-state gate; threshold is strict on CLEAR side.
            release=admissible&((p-rad>=TAU)|(p+rad<TAU))
            false=release&((p>=TAU)!=(y>=TAU))
            out.append(dict(part=part,model=model,horizon=h,method=method,n=n,admissible=int(admissible.sum()),
                released=int(release.sum()),wrong=int(false.sum()),coverage=float(release.mean()),
                conditional_error=float(false.sum()/release.sum()) if release.any() else None,
                zone_mae=float(err[admissible].mean()) if admissible.any() else None,interval_misses=int((admissible&(err>rad+1e-10)).sum()),
                mean_radius=float(rad[admissible].mean()) if admissible.any() else None))
    return out
def write_csv(name,data):
    with (E/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def main():
    warnings.filterwarnings("ignore",category=ConvergenceWarning)
    train_ref,train_b=dataset("train")
    direct,flux,training=train(train_ref,train_b)
    # Record trained weights as deterministic evidence without pickle.
    arrays={}
    for name,reg in (("direct",direct),("flux",flux)):
        for j,(w,b) in enumerate(zip(reg.coefs_,reg.intercepts_)):
            arrays[f"{name}_W{j}"]=w; arrays[f"{name}_b{j}"]=b
    np.savez_compressed(E/"weights.npz",**arrays)
    models=("Persistence","Direct MLP","Flux MLP","Limited flux MLP")
    rows=[]; fields={}; diagnostics=[]; example=None; archive={}
    for part in ("calibration","nominal","shift"):
        ref,b=dataset(part)
        archive[part+"_reference"]=ref; archive[part+"_boundary"]=b
        for m in models:
            p=forecast(ref,b,m,direct,flux)
            archive[part+"_"+m.lower().replace(" ","_")]=p
            rr,d,admit=vals(p,ref,b,part,m); rows+=rr
            for h in HORIZONS:
                fields[(part,m,h)]=[x for x in rr if x["horizon"]==h]
            diagnostics.append(dict(part=part,model=m,admitted=int(admit.sum()),n=len(p),
               field_mae_h20=float(np.abs(p[admit,T]-ref[admit,T]).mean()) if admit.any() else None,
               mean_abs_local_step_defect=float(np.abs(d[admit]).mean()) if admit.any() else None,
               max_abs_mass_step_defect=float(np.abs(d[admit].sum(2)).max()) if admit.any() else None))
            if part=="shift" and m=="Flux MLP":
                example=(ref,b,p)
    np.savez_compressed(E/"rollouts.npz",**archive)
    guards={}
    for m in models:
        for h in HORIZONS:
            er=[x["error"] for x in fields[("calibration",m,h)] if x["admitted"]]
            guards[(m,h)]=float(np.quantile(er,.95,method="higher"))
    metrics=summary(rows,guards,{k:v for k,v in fields.items() if k[0]!="calibration"})
    write_csv("zone_queries.csv",rows); write_csv("metrics.csv",metrics); write_csv("diagnostics.csv",diagnostics)
    # Machine-readable per-case QA and stress scenario. Conservative exchange exactly swaps two regions
    # at the final time in one exact reference forecast; mass cancels while local alert flips.
    ref,b=dataset("shift")
    chosen=None
    for i in range(len(ref)):
        means=ref[i,T].reshape(-1,R).mean(1)
        for a in range(N//R):
            for c in range(a+1,N//R):
                if (means[a]>=TAU)!=(means[c]>=TAU):
                    chosen=(i,a,c); break
            if chosen: break
        if chosen: break
    assert chosen is not None
    i,a,c=chosen
    p=ref[i:i+1].copy()
    p[0,T,a*R:(a+1)*R],p[0,T,c*R:(c+1)*R]=p[0,T,c*R:(c+1)*R].copy(),p[0,T,a*R:(a+1)*R].copy()
    stress,d,admit=vals(p,ref[i:i+1],b[i:i+1],"counterexample","Region exchange")
    zrows=[x for x in stress if x["horizon"]==T and x["zone"] in (a,c)]
    assert np.max(np.abs(d.sum(2)))<1e-12 and len(zrows)==2
    assert all((r["truth"]>=TAU)!=(r["prediction"]>=TAU) for r in zrows)
    assert all(r["error"]<=r["local"]+1e-12 and r["prediction"]-r["local"]<TAU<=r["prediction"]+r["local"] for r in zrows)
    write_csv("conservative_exchange.csv",zrows)
    rng=np.random.default_rng(SEEDS["checks"])
    ncheck=1000; x=rng.uniform(0,1,(ncheck,N)); y=rng.uniform(0,1,(ncheck,N)); bc=rng.uniform(0,1,(ncheck,2))
    gx=operator(x,bc); gy=operator(y,bc)
    scalar_gap=max(np.abs(gx[i]-reference_scalar(x[i],bc[i])).max() for i in range(ncheck))
    contraction_gap=np.max(np.abs(gx-gy).sum(1)-np.abs(x-y).sum(1))
    boundary_gap=np.max(np.abs((gx-x).sum(1)-LAM*(flow(bc[:,0],x[:,0])-flow(x[:,-1],bc[:,1]))))
    valid=[r for r in rows if r["admitted"]]
    max_loc=max(r["error"]-r["local"] for r in valid)
    max_glob=max(r["error"]-r["global_bound"] for r in valid)
    assert scalar_gap<1e-14 and contraction_gap<=1e-12 and boundary_gap<1e-12 and max_loc<=1e-10 and max_glob<=1e-10
    assert all(m["wrong"]==0 for m in metrics if m["method"] in ("Global","Local-cone"))
    qa=dict(seed=SEEDS,settings=dict(N=N,T=T,lambda_cfl=LAM,zone_width=R,tau=TAU,horizons=HORIZONS,counts=SIZES),
        training=training,software=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),
        scalar_checks=ncheck,scalar_max_abs_gap=float(scalar_gap),contraction_max_gap=float(contraction_gap),mass_identity_max_abs_gap=float(boundary_gap),
        admitted_queries=len(valid),local_max_error_minus_radius=float(max_loc),global_max_error_minus_radius=float(max_glob),
        exchange_case=i,exchange_zones=[a,c],exchange_mass_max=float(np.abs(d.sum(2)).max()),
        calibrated_radii={f"{k[0]}-H{k[1]}":v for k,v in guards.items()})
    (E/"qa.json").write_text(json.dumps(qa,indent=2)+"\n")
    # Main paper figure: coverage vs wrong decisions with counts reported in accompanying table.
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.8),sharey=True)
    methods=["Always","Empirical95","Mass-only","Global","Local-cone"]
    colors=["#9a9a9a","#cd842b","#af3e55","#557da6","#16827a"]
    for ax,part in zip(axes,("nominal","shift")):
        xx=np.arange(len(models)); width=.15
        for k,method in enumerate(methods):
            ms=[next(m for m in metrics if m["part"]==part and m["model"]==model and m["horizon"]==20 and m["method"]==method) for model in models]
            bars=ax.bar(xx+(k-2)*width,[100*r["coverage"] for r in ms],width,color=colors[k],label=method)
            for bar,r in zip(bars,ms):
                if r["wrong"]: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,str(r["wrong"]),ha="center",va="bottom",fontsize=6.8,color="#8d1b26")
        ax.set_title("Nominal scenarios" if part=="nominal" else "Shifted scenarios"); ax.set_xticks(xx,models,rotation=20,ha="right")
        ax.set_ylim(0,116); ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylabel("Released queries (%)")
    handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.015),ncol=5,frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.13,1,1]); fig.savefig(F/"decision_coverage.pdf",bbox_inches="tight"); plt.close(fig)
    # Show exact mass cancellation and local deviation on the selected stress case.
    fig,ax=plt.subplots(figsize=(3.5,2.3))
    ax.step(np.arange(N)+.5,ref[i,T],where="mid",label="Reference",color="#173b65",lw=1.6)
    ax.step(np.arange(N)+.5,p[0,T],where="mid",label="Exchanged prediction",color="#c2583f",ls="--",lw=1.4)
    for z in (a,c): ax.axvspan(z*R,(z+1)*R,color="#c2583f",alpha=.12)
    ax.axhline(TAU,color="gray",ls=":",lw=1,label="Zone alert threshold")
    ax.set(xlim=(0,N),ylim=(0,1),xlabel="Cell",ylabel="Normalized density")
    ax.legend(ncol=2,fontsize=7.3,loc="upper center",frameon=False,bbox_to_anchor=(.5,1.24)); fig.tight_layout()
    fig.savefig(F/"mass_exchange.pdf",bbox_inches="tight"); plt.close(fig)
    print(json.dumps(qa,indent=2)); print("EXPERIMENT COMPLETE")
if __name__=="__main__": main()
