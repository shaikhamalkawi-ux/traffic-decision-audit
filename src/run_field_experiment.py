"""Two released T-GCN real road-speed benchmarks; all data files integrity-pinned.
The graph/reference bound is exact in real arithmetic. Observational budgets are empirical.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import hashlib, json, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/"evidence"; D=ROOT/"data"; F=ROOT/"figures"
E.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
CONFIG={"sz":dict(name="Shenzhen",step=15,days=31,train=17,cal=6,n=156,seed=7101),
        "los":dict(name="Los Angeles",step=5,days=7,train=4,cal=1,n=207,seed=7102)}
BLOBS={"sz_speed.csv":"9f6331326e34f1e323b84fb91b781250c77a232c","sz_adj.csv":"b9dd5d9d22f2a8aa65cccd3019c194a8cd088ef7",
       "los_speed.csv":"9bd844e313205d354e27c3b2517b5b89f1c7c715","los_adj.csv":"578c2576a29b8546b35bafd37382e1539b8ebb09"}
HORIZONS=(15,30,60)
QUANTILES=(.50,.70,.80,.90,.95,1.)
MODELS=("Persistence","Diurnal","Graph reference","Local neural")
EPS=1e-10
def blob(p):
    b=p.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def load(city):
    cfg=CONFIG[city]; slots=1440//cfg["step"]; T=cfg["days"]*slots; nt=cfg["train"]*slots; nc=(cfg["train"]+cfg["cal"])*slots
    sf=D/(city+"_speed.csv"); af=D/(city+"_adj.csv")
    for f in (sf,af):
        assert blob(f)==BLOBS[f.name],f"Source integrity: {f}"
    df=pd.read_csv(sf); raw=df.to_numpy(float); adj=pd.read_csv(af,header=None).to_numpy(float)
    assert raw.shape==(T,cfg["n"]) and adj.shape==(cfg["n"],cfg["n"])
    assert np.all(np.isfinite(adj)) and np.all(adj>=0)
    valid=np.isfinite(raw)&(raw>0)
    keep=valid[:nt].mean(0)>=.80
    assert np.all(valid[:nt,keep].sum(0)>0)
    nodes=np.array(df.columns.astype(str))[keep]; raw_selected=raw[:,keep]
    v=valid[:,keep]; y=raw_selected.copy()
    # Keep training-only q90 normalization. Zero-coded entries not positive observations.
    s=np.nanquantile(np.where(v[:nt],y[:nt],np.nan),.90,axis=0,method="linear")
    assert np.all(s>0)
    y=y/s
    # Symmetrize source graph by max (no inference about traffic direction).
    a=adj[np.ix_(keep,keep)]; a=np.maximum(a,a.T); np.fill_diagonal(a,0)
    zone=(a>0).astype(float); np.fill_diagonal(zone,1)
    Z=zone/zone.sum(1,keepdims=True)
    W=a.copy(); isolated=W.sum(1)==0; W[np.where(isolated)[0],np.where(isolated)[0]]=1
    W/=W.sum(1,keepdims=True)
    # Deterministic time-of-day median from positive training observations.
    rawtrain=np.where(v[:nt],y[:nt],np.nan)
    mus=np.nanmedian(rawtrain.reshape(cfg["train"],slots,-1),axis=0)
    fallback=np.nanmedian(rawtrain,axis=0)
    mus=np.where(np.isfinite(mus),mus,fallback)
    x=np.empty_like(y); age=np.zeros(y.shape[1],dtype=int)
    last=mus[0].copy()
    # Carry forward only up to 60 minutes; then training-only seasonal median.
    maxage=60//cfg["step"]
    x0_imputed=np.zeros_like(v)
    for t in range(T):
        age=np.where(v[t],0,age+1); last=np.where(v[t],y[t],last)
        x[t]=np.where(v[t],y[t],np.where(age<=maxage,last,mus[t%slots]))
        x0_imputed[t]=~v[t]
    assert np.all(np.isfinite(x)) and np.all(x>=0)
    return cfg,slots,nt,nc,nodes,raw_selected,v,y,x,muS(mus),W,Z,dict(
        source_shape=list(raw.shape),source_zeros=int((raw==0).sum()),kept_nodes=int(keep.sum()),
        dropped_nodes=int((~keep).sum()),training_positive_min=float(valid[:nt,keep].mean(0).min()),
        isolated_nodes=int(isolated.sum()),zones=len(nodes),min_zone_size=int(zone.sum(1).min()),
        median_zone_size=float(np.median(zone.sum(1))),max_zone_size=int(zone.sum(1).max()),
        source_graph_positive_directed_entries=int(np.sum(adj>0)),sym_graph_edges=int(np.sum(a>0)//2),
        per_node_scale_min=float(s.min()),per_node_scale_max=float(s.max()),
        calibration_days=cfg["cal"],test_days=cfg["days"]-cfg["train"]-cfg["cal"],
        selected_train_positive_share=float(v[:nt].mean()),selected_cal_positive_share=float(v[nt:nc].mean()),selected_test_positive_share=float(v[nc:].mean()))
def muS(x): return x
def seasonal(mus,t): return mus[np.asarray(t)%len(mus)]
def fit_reference(x,y,v,mus,W,nt):
    X=x[1:nt-1]; n=X@W.T; mu=seasonal(mus,np.arange(2,nt))
    Y=y[2:nt]; ok=v[2:nt]
    p=np.column_stack(((X-mu)[ok],(n-mu)[ok]))
    r=(Y-mu)[ok]
    def objective(w): return float(np.mean((p@w-r)**2))
    def jac(w): return 2*p.T@(p@w-r)/len(r)
    res=minimize(objective,[.60,.10],jac=jac,bounds=((0,1),(0,1)),constraints=[dict(type="ineq",fun=lambda w:1-w.sum(),jac=lambda w:np.array([-1.,-1.]))],
            method="SLSQP",options=dict(ftol=1e-13,maxiter=100))
    assert res.success and np.min(res.x)>=-EPS and res.x.sum()<=1+EPS
    a,b=np.clip(res.x,0,1)
    if a+b>1: a,b=np.array([a,b])/(a+b)
    A=a*np.eye(len(W))+b*W
    return A,float(a),float(b),objective([a,b])

def feats(cur,prev,W,mu,t,slots):
    nbr=cur@W.T; nbrprev=prev@W.T
    t=np.asarray(t).reshape(-1)
    # t is target time; time-of-day is known at forecast issue.
    sin=np.broadcast_to(np.sin(2*np.pi*(t%slots)/slots)[:,None],cur.shape)
    cos=np.broadcast_to(np.cos(2*np.pi*(t%slots)/slots)[:,None],cur.shape)
    return np.stack((cur,prev,cur-prev,nbr,nbrprev,mu,sin,cos),axis=-1).reshape(-1,8)
def fit_neural(x,y,v,mus,W,nt,slots,seed):
    t=np.arange(2,nt)
    X=feats(x[t-1],x[t-2],W,seasonal(mus,t),t,slots)
    Y=(y[t]-x[t-1]).ravel(); ok=v[t].ravel()
    ids=np.flatnonzero(ok); rng=np.random.default_rng(seed)
    if len(ids)>90000: ids=rng.choice(ids,90000,replace=False)
    model=MLPRegressor(hidden_layer_sizes=(48,48),activation="tanh",solver="adam",alpha=1e-5,
        batch_size=512,learning_rate_init=.002,max_iter=65,tol=1e-7,n_iter_no_change=10,random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning); model.fit(X[ids],Y[ids])
    return model,len(ids)
def forecasts(x,mus,W,A,alpha,beta,mlp,starts,H,slots):
    n=len(W); out={m:np.empty((len(starts),H+1,n)) for m in MODELS}
    for m in MODELS: out[m][:,0]=x[starts]
    for j in range(1,H+1):
        t=starts+j; mu=seasonal(mus,t)
        out["Persistence"][:,j]=out["Persistence"][:,j-1]
        out["Diurnal"][:,j]=mu
        out["Graph reference"][:,j]=out["Graph reference"][:,j-1]@A.T+(1-alpha-beta)*mu
        p=out["Local neural"]; cur=p[:,j-1]; prev=x[starts-1] if j==1 else p[:,j-2]
        p[:,j]=np.maximum(0,cur+mlp.predict(feats(cur,prev,W,mu,t,slots)).reshape(cur.shape))
    return out
def make_partition(city,part,lo,hi,cfg,slots,nodes,v,y,x,mus,W,Z,A,a,b,mlp,zero_valid=False):
    step=cfg["step"]; H=60//step
    # Non-overlapping maximal-horizon origins hourly from start; final origin must have complete time support.
    starts=np.arange(lo,hi-H,H)
    # Avoid use of the next partition's target. Init can use prior data from earlier partitions.
    assert np.all(starts>=1) and starts[-1]+H<hi
    pred=forecasts(x,mus,W,A,a,b,mlp,starts,H,slots)
    qref=pred["Graph reference"]
    # Nonnegative zone propagation weights; L-infinity global comparator uses beta+a.
    zones=Z>0
    weights=[Z]
    for j in range(1,H): weights.append(weights[-1]@A)
    rows=[]
    max_bound_violation=-np.inf; max_field_violation=-np.inf; max_identity_gap=0.
    for m in MODELS:
        p=pred[m]; assert np.all(np.isfinite(p))
        defects=np.stack([p[:,j]-p[:,j-1]@A.T-(1-a-b)*seasonal(mus,starts+j) for j in range(1,H+1)],axis=1)
        for minute in HORIZONS:
            h=minute//step
            truth=y[starts+h]@Z.T; pr=p[:,h]@Z.T; ref=qref[:,h]@Z.T
            valid_target=(v[starts+h] if not zero_valid else np.isfinite(y[starts+h])&(y[starts+h]>=0))
            valid_zone=valid_target.astype(int)@zones.T==zones.sum(1)
            init_complete=v[starts].astype(int)@zones.T==zones.sum(1)
            bp=np.zeros_like(pr); bg=np.zeros(len(starts)); prop=np.zeros_like(pr)
            for j in range(1,h+1):
                w=weights[h-j]; bp+=np.abs(defects[:,j-1])@w.T
                prop+=defects[:,j-1]@w.T
                bg+=((a+b)**(h-j))*np.max(np.abs(defects[:,j-1]),axis=1)
            bg=np.broadcast_to(bg[:,None],pr.shape)
            delta=np.abs(pr-ref); mismatch=np.abs(ref-truth); err=np.abs(pr-truth)
            max_bound_violation=max(max_bound_violation,float(np.max(delta-bp)))
            max_identity_gap=max(max_identity_gap,float(np.max(np.abs((pr-ref)-prop))))
            max_field_violation=max(max_field_violation,float(np.max((err-bp-mismatch)[valid_zone])))
            assert np.all(delta<=bp+EPS) and np.all(bp<=bg+EPS)
            assert np.all(err[valid_zone]<=(bp+mismatch)[valid_zone]+EPS)
            ix=np.indices(pr.shape)
            tab=pd.DataFrame(dict(city=city,partition=part,model=m,horizon_min=minute,
                origin=np.repeat(starts,len(nodes)),day=np.repeat(starts//slots+1,len(nodes)),zone=np.tile(nodes,len(starts)),
                zone_size=np.tile(zones.sum(1),len(starts)),initial_zone_complete=init_complete.ravel(),
                observed=valid_zone.ravel(),prediction=pr.ravel(),reference=ref.ravel(),truth=truth.ravel(),
                local_bound=bp.ravel(),global_bound=bg.ravel(),
                observed_model_mismatch=mismatch.ravel(),field_error=err.ravel(),model_disagreement=delta.ravel()))
            # Missing targets are not reference labels and must not enter metrics.
            tab.loc[~tab.observed,["truth","observed_model_mismatch","field_error"]]=np.nan
            rows.append(tab)
    qa=dict(origin_count=len(starts),first_origin=int(starts[0]),last_origin=int(starts[-1]),
        max_bound_violation=max_bound_violation,max_observed_triangle_violation=max_field_violation,
        signed_identity_max_gap=max_identity_gap)
    return pd.concat(rows,ignore_index=True),qa

def calibrate(cal):
    # Pooled over time origins and overlapping zones, per city/horizon. Not exchangeable trials.
    good=cal[cal.observed]
    ref=good[good.model=="Graph reference"]
    qrows=[]
    for (city,h),r in ref.groupby(["city","horizon_min"]):
        for q in QUANTILES:
            qrows.append(dict(city=city,horizon_min=h,model="shared",quantile=q,
                              n=len(r),budget=float(np.quantile(r.observed_model_mismatch,q,method="higher"))))
    for (city,h,m),r in good.groupby(["city","horizon_min","model"]):
        for q in QUANTILES:
            qrows.append(dict(city=city,horizon_min=h,model=m,quantile=q,n=len(r),budget=float(np.quantile(r.field_error,q,method="higher"))))
    return pd.DataFrame(qrows)
def method_eval(g,budget,threshold,method,q):
    obs=g.observed.to_numpy(bool); pred=g.prediction.to_numpy(); y=g.truth.to_numpy(); ref=g.reference.to_numpy()
    loc=g.local_bound.to_numpy(); glob=g.global_bound.to_numpy()
    p_label=pred<=threshold # slower than threshold -> alert
    y_label=y<=threshold
    mm=g.observed_model_mismatch.to_numpy()
    if method=="Always": radius=np.zeros(len(g))
    elif method=="Residual only": radius=loc+EPS
    elif method=="Direct empirical": radius=np.full(len(g),budget)
    elif method=="Local+observed-budget": radius=loc+budget+EPS
    elif method=="Global+observed-budget": radius=glob+budget+EPS
    else: raise ValueError(method)
    release=obs&((pred+radius<=threshold)|(pred-radius>threshold))
    wrong=release&(p_label!=y_label)
    false_clear=wrong&(~p_label)&y_label; false_alert=wrong&p_label&(~y_label)
    total=int(obs.sum()); nr=int(release.sum()); nw=int(wrong.sum())
    return dict(method=method,quantile=q,threshold=threshold,attempted=len(g),evaluable=total,
                target_alerts=int((obs&y_label).sum()),released=nr,wrong=nw,false_clear=int(false_clear.sum()),false_alert=int(false_alert.sum()),
                coverage=nr/total if total else np.nan, risk=nw/nr if nr else np.nan,
                absolute_coverage=nr/len(g),
                interval_misses=int((obs&(g.field_error.to_numpy()>radius+EPS)).sum()),
                mean_radius=float(np.mean(radius[obs])) if total else np.nan,
                mae=float(np.nanmean(g.field_error)),mismatch_budget_exceedances=int((obs&(mm>budget+EPS)).sum()) if "observed-budget" in method else None)
def evaluate(test,cals):
    output=[]; daily=[]
    for (city,m,h),g in test.groupby(["city","model","horizon_min"]):
        tbase=dict(city=city,model=m,horizon_min=h)
        for tau in (.60,.70,.80):
            for method in ("Always","Residual only"):
                output.append(tbase|method_eval(g,0,tau,method,0.))
            for q in QUANTILES:
                for method in ("Direct empirical","Local+observed-budget","Global+observed-budget"):
                    key=m if method=="Direct empirical" else "shared"
                    budget=float(cals[(cals.city==city)&(cals.horizon_min==h)&(cals.model==key)&(cals["quantile"]==q)].budget.iloc[0])
                    output.append(tbase|method_eval(g,budget,tau,method,q))
            # Day-level error and coverage at main setting; days are not treated as IID.
            for d,dg in g.groupby("day"):
                if tau!=.70: continue
                for method in ("Always","Residual only","Direct empirical","Local+observed-budget","Global+observed-budget"):
                    key=m if method=="Direct empirical" else "shared"
                    budget=float(cals[(cals.city==city)&(cals.horizon_min==h)&(cals.model==key)&(cals["quantile"]==.90)].budget.iloc[0]) if method not in ("Always","Residual only") else 0.
                    daily.append(tbase|{"day":int(d)}|method_eval(dg,budget,tau,method,.90 if method not in ("Always","Residual only") else 0.))
    return pd.DataFrame(output),pd.DataFrame(daily)

def main():
    qa={}; tables=[]; cals=[]; sens=[]; dailyall=[]; allmetrics=[]; sample_rows=[]
    for city in CONFIG:
        cfg,slots,nt,nc,nodes,raw,v,y,x,mus,W,Z,info=load(city)
        A,a,b,obj=fit_reference(x,y,v,mus,W,nt)
        mlp,nfit=fit_neural(x,y,v,mus,W,nt,slots,cfg["seed"])
        assert np.all(A>=0) and np.all(A.sum(1)<=1+EPS)
        # A, Z, training data semantics and trained weights archived.
        np.savez_compressed(E/(city+"_field_model.npz"),A=A,W=W,Z=Z,mus=mus,nodes=nodes,
            **{f"W{i}":val for i,val in enumerate(mlp.coefs_)},**{f"b{i}":val for i,val in enumerate(mlp.intercepts_)})
        cal,cqa=make_partition(city,"calibration",nt,nc,cfg,slots,nodes,v,y,x,mus,W,Z,A,a,b,mlp)
        test,tqa=make_partition(city,"test",nc,len(y),cfg,slots,nodes,v,y,x,mus,W,Z,A,a,b,mlp)
        ca=calibrate(cal); me,day=evaluate(test,ca)
        # Sensitivity of zero-coded target treatment: preserve fits and forecast inputs; recalibrate with zero as a valid target.
        if city=="sz":
            cz,_=make_partition(city,"calibration",nt,nc,cfg,slots,nodes,v,y,x,mus,W,Z,A,a,b,mlp,zero_valid=True)
            tz,_=make_partition(city,"test",nc,len(y),cfg,slots,nodes,v,y,x,mus,W,Z,A,a,b,mlp,zero_valid=True)
            zm,_=evaluate(tz,calibrate(cz)); zm.to_csv(E/"sz_zero_target_sensitivity.csv",index=False)
        qa[city]=info|dict(train_rows=nt,calibration_rows=nc-nt,test_rows=len(y)-nc,
                alpha=a,beta=b,anchor=1-a-b,training_ref_mse=obj,neural_fit_rows=nfit,
                neural_iterations=int(mlp.n_iter_),calibration=cqa,test=tqa,
                valid_test_queries_per_model=int(test[(test.model=="Graph reference")].observed.sum()),
                attempted_test_queries_per_model=int((test.model=="Graph reference").sum()),
                complete_initial_zone_test_evaluable=int(test[(test.model=="Graph reference")&test.observed].initial_zone_complete.sum()))
        tables.append(pd.concat([cal,test],ignore_index=True)); cals.append(ca); allmetrics.append(me); dailyall.append(day)
        # Positive-control check: operator-consistent reference has effectively zero defect; wrong measured decisions can still occur.
        r=test[(test.model=="Graph reference")&test.observed].copy()
        wrong=r[(r.prediction<=.7)!=(r.truth<=.7)].sort_values(["horizon_min","origin","zone"])
        if len(wrong): sample_rows.append(wrong.head(1))
        print(city,qa[city],flush=True)
    query=pd.concat(tables,ignore_index=True); metrics=pd.concat(allmetrics,ignore_index=True)
    query.to_csv(E/"field_queries.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(cals).to_csv(E/"field_calibration_budgets.csv",index=False)
    pd.concat(dailyall).to_csv(E/"field_daily_metrics.csv",index=False)
    metrics.to_csv(E/"field_metrics.csv",index=False)
    pd.concat(sample_rows).to_csv(E/"field_counterexamples.csv",index=False)
    (E/"field_qa.json").write_text(json.dumps(qa,indent=2)+"\n")
    # Main paper table, pooled over horizons within each city/forecast. Main 0.70 threshold and q=.90.
    main=metrics[(metrics.threshold==.7)&((metrics["quantile"]==.9)|(metrics["quantile"]==0))]
    group=main.groupby(["city","model","method"])[["attempted","evaluable","released","wrong","false_clear","false_alert","interval_misses"]].sum().reset_index()
    group["coverage"]=group.released/group.evaluable; group["risk"]=group.wrong/group.released
    group.to_csv(E/"field_main_summary.csv",index=False)
    # Coverage-risk plot: neural forecast at all horizons. Mark q=.90; show no-release as undefined.
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.65),sharey=True)
    methods={"Direct empirical":("#bc7430","o"),"Local+observed-budget":("#147f76","s"),"Global+observed-budget":("#496f9b","^")}
    for ax,(city,cfg) in zip(axs,CONFIG.items()):
        dat=metrics[(metrics.city==city)&(metrics.model=="Local neural")&(metrics.threshold==.7)]
        for m,(col,mark) in methods.items():
            g=dat[dat.method==m].groupby("quantile")[["released","wrong","evaluable"]].sum()
            cov=100*g.released/g.evaluable; risk=100*g.wrong/g.released.replace(0,np.nan)
            ax.plot(cov,risk,color=col,marker=mark,lw=1.3,ms=4,label=m)
            if np.isfinite(risk.loc[.9]):
                ax.scatter(cov.loc[.9],risk.loc[.9],color=col,s=65,facecolors="none",lw=1.3)
        for met,marker,col in [("Always","x","#333333"),("Residual only","D","#9d3e51")]:
            g=dat[dat.method==met]; re=g.released.sum(); ev=g.evaluable.sum(); wr=g.wrong.sum()
            ax.scatter(100*re/ev,100*wr/re,marker=marker,color=col,label=met,s=33)
        ax.set_title(cfg["name"]); ax.set_xlabel("Released / evaluable (%)"); ax.grid(alpha=.2); ax.set_xlim(-3,103)
    axs[0].set_ylabel("Wrong / released (%)")
    h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=7.7,bbox_to_anchor=(.5,-.033))
    fig.tight_layout(rect=[0,.15,1,1]); fig.savefig(F/"field_risk_coverage.pdf",bbox_inches="tight"); plt.close(fig)
    print("FIELD EXPERIMENT COMPLETE",flush=True)
if __name__=="__main__": main()
