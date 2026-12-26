"""TDR-Bench R10: independent, model-agnostic decision evaluation.
Inputs: row-level forecast and common reference/observation records, disjoint
calibration/test, stable keys. No model training is required for evaluation.
"""
from pathlib import Path
import itertools,sys,json,hashlib,math
import numpy as np, pandas as pd
import pyarrow.parquet as pq
P=Path(__file__).resolve().parents[1]; O=P/'results'
TAU=.70; QUOTAS=(.50,.70,.90,.95,1.); RATIOS=(1,2,5,10)
KEY=['partition','day','origin_slot','node','horizon']
REFS=['ref_directed','ref_symmetric','ref_isolated']
MODES=('daily_eligible','issue_all')
METHODS=('Margin','Minimax','Union','EmpiricalRisk','ForecastInterval')
def check_frame(d):
    need=set(KEY+REFS+['eligible','pred','truth'])
    if not need<=set(d):raise ValueError(f'missing fields: {need-set(d)}')
    if d[KEY].isna().any().any() or d.duplicated(KEY).any():raise ValueError('invalid/duplicate query keys')
    if set(d.partition)!={'calibration','test'}:raise ValueError('both calibration and test required')
    if d.eligible.dtype!=bool:raise ValueError('eligible must be boolean')
    if d[d.partition=='calibration'].day.max()>=d[d.partition=='test'].day.min():raise ValueError('chronological split violated')
    if not np.isfinite(d[['pred']+REFS].to_numpy()).all():raise ValueError('invalid forecasts/references')
    if not np.isfinite(d.loc[d.eligible,'truth']).all():raise ValueError('eligible observation invalid')
    return d.sort_values(KEY,kind='stable').reset_index(drop=True)
def check_common(a,b):
    for col in KEY+REFS+['eligible','truth']:
        if not a[col].equals(b[col]):raise ValueError(f'model supports differ: {col}')
def calibration(c,t,tau):
    c=c[c.eligible]; assert len(c)
    p=t.pred.to_numpy(); a=p<=tau; margin=abs(p-tau)
    L=[];U=[]
    for r in REFS:
        d=c.truth-c[r];L.append(t[r].to_numpy()-max(0,np.quantile(-d,.9,method='higher')));U.append(t[r].to_numpy()+max(0,np.quantile(d,.9,method='higher')))
    l=np.stack(L);u=np.stack(U)
    ss=np.where(a,tau-u[0],l[0]-tau);su=np.where(a,tau-u.max(0),l.min(0)-tau)
    sc=np.abs(c.pred-c.truth); rad=np.quantile(sc,.90,method='higher'); sf=margin-rad
    # Calibration-frequency baseline: original-label risk in label-specific
    # empirical margin quintiles, Laplace smoothing; fallback to label then all.
    cm=abs(c.pred.to_numpy()-tau); ca=c.pred.to_numpy()<=tau; cw=ca!=(c.truth.to_numpy()<=tau); prob=np.empty(len(t))
    for label in (True,False):
        idx=ca==label; mask=a==label
        if not idx.any():prob[mask]=(cw.sum()+1)/(len(cw)+2);continue
        edges=np.unique(np.quantile(cm[idx],[.2,.4,.6,.8])); bins=np.searchsorted(edges,cm,side='right');btest=np.searchsorted(edges,margin,side='right')
        for b in range(len(edges)+1):
            chosen=idx&(bins==b)
            if chosen.sum()<30:chosen=idx
            prob[mask&(btest==b)]=(cw[chosen].sum()+1)/(chosen.sum()+2)
    return a,margin,ss,su,prob,sf
def run_frame(d,name,source,tau=TAU,quotas=QUOTAS,ratios=RATIOS):
    d=check_frame(d); out=[]; err=[]
    for h in sorted(d.horizon.unique()):
        c=d[(d.partition=='calibration')&(d.horizon==h)];t=d[(d.partition=='test')&(d.horizon==h)].reset_index(drop=True)
        a,margin,ss,su,prob,sf=calibration(c,t,tau); elig=t.eligible.to_numpy(); y=t.truth.to_numpy(); fc=elig&(~a)&(y<=tau);fa=elig&a&(y>tau); ae=np.where(elig,abs(t.pred.to_numpy()-y),0)
        # Stable key order before every tie break. For issue_all, selection
        # receives only issue records + calibration output, never future eligibility.
        days=t.day.to_numpy(); dayid,dayix=np.unique(days,return_inverse=True);D=len(dayid)
        for i,day in enumerate(dayid):
            q=dayix==i;n=int(elig[q].sum())
            err.append(dict(source=source,model=name,horizon=h,day=day,eligible=n,abs_error=float(ae[q].sum()),squared_error=float(np.square(ae[q]).sum())))
        ix_day=[np.flatnonzero(dayix==i) for i in range(D)]; orig=t.origin_slot.to_numpy()
        sets={'daily_eligible':[(j,ix[elig[ix]]) for j,ix in enumerate(ix_day)],
              'issue_all':[(j,ix[orig[ix]==o]) for j,ix in enumerate(ix_day) for o in np.unique(orig[ix])]}
        for ratio in ratios:
            maxcost=np.where(a,1,ratio)
            policies={'Margin':(np.zeros(len(t)),margin),'Minimax':(np.where(ss>1e-12,0,maxcost),ss),
                      'Union':(np.where(su>1e-12,0,maxcost),su),'EmpiricalRisk':(prob*maxcost,margin),'ForecastInterval':(np.where(sf>1e-12,0,maxcost),sf)}
            for method,(cost,slack) in policies.items():
                for mode,groups in sets.items():
                    # stats: candidate count, eligible, issued, eligible-issued, FC, FA
                    base=np.zeros((len(quotas),D,6),dtype=np.int64)
                    for j,ix in groups:
                        if not len(ix):continue
                        order=ix[np.lexsort((ix,-slack[ix],cost[ix]))]
                        for qidx,q in enumerate(quotas):
                            k=math.floor(q*len(ix));s=order[:k]
                            base[qidx,j]+=len(ix),elig[ix].sum(),k,elig[s].sum(),fc[s].sum(),fa[s].sum()
                    for qidx,q in enumerate(quotas):
                        for j,day in enumerate(dayid):
                            n,ne,r,re,f1,f2=map(int,base[qidx,j]);assert 0<=f1+f2<=re<=r<=n and re<=ne<=n
                            out.append(dict(source=source,model=name,horizon=h,day=day,mode=mode,method=method,ratio=ratio,quota=q,candidates=n,eligible=ne,issued=r,scored_issued=re,fc=f1,fa=f2,cost=ratio*f1+f2))
    return pd.DataFrame(out),pd.DataFrame(err)
def frames(source):
    f=pq.ParquetFile(O/f'{source}_queries.parquet');base=None
    for k in range(0,f.num_row_groups,2):
        d=pd.concat([f.read_row_group(k).to_pandas(),f.read_row_group(k+1).to_pandas()],ignore_index=True)
        fam,variant,seed=d[['family','variant','seed']].iloc[0]
        if seed not in (0,7104):continue
        d=check_frame(d)
        if base is None:base=d.copy()
        else:check_common(base,d)
        name=fam if seed==0 else fam+'-'+variant.replace('directed_','').replace('isolated_volume','isolated')
        yield name,d
    for model in ('STAEformer','GraphWaveNet'):
        p=O/f'{source}_{model}_predictions.parquet'
        if not p.exists():continue
        new=pd.read_parquet(p)
        d=base.drop(columns=['pred']).merge(new,on=KEY,validate='one_to_one',how='left').rename(columns={'new_pred':'pred'})
        d=check_frame(d);check_common(base,d);yield model,d
def aggregate(d,e):
    k=['source','model','horizon','mode','method','ratio','quota'];a=d.groupby(k,as_index=False)[['candidates','eligible','issued','scored_issued','fc','fa','cost']].sum()
    pe=e.groupby(['source','model','horizon'],as_index=False)[['eligible','abs_error','squared_error']].sum()
    pe['MAE']=pe.abs_error/pe.eligible;pe['RMSE']=np.sqrt(pe.squared_error/pe.eligible)
    a=a.merge(pe[['source','model','horizon','MAE','RMSE']],on=['source','model','horizon'],validate='many_to_one')
    a['issued_fraction']=a.issued/a.candidates;a['scored_fraction']=a.scored_issued/a.eligible;a['loss_1000']=1000*a.cost/a.eligible;a['loss_1000_scored']=1000*a.cost/a.scored_issued.replace(0,np.nan)
    return a
def reversals(a):
    rows=[]
    group=['source','horizon','mode','method','ratio','quota']
    for key,g in a.groupby(group,sort=True):
        # MAE over all eligible; conditional decision loss on same common population.
        # Compare rankings within one common policy and operating point.
        pairs=list(itertools.combinations(g.itertuples(index=False),2));opp=ties=0
        for x,y in pairs:
            p=x.MAE-y.MAE;l=x.loss_1000-y.loss_1000
            if abs(p)<=1e-12 or abs(l)<=1e-12:ties+=1
            elif p*l<0:opp+=1
        rows.append(dict(zip(group,key),models=len(g),pairs=len(pairs),ties=ties,reversals=opp,reversal_fraction=opp/max(1,len(pairs)-ties),mae_best=g.sort_values(['MAE','model']).model.iloc[0],loss_best=g.sort_values(['loss_1000','model']).model.iloc[0]))
    return pd.DataFrame(rows)
def paired(d,e):
    # All pairs, prespecified main operating point. Dependence across days:
    # circular blocks length three, 1500 resamples. Exploratory (no multiplicity adjustment).
    k=(d['mode']=='daily_eligible')&(d.method=='Minimax')&(d.ratio==5)&(d.quota==.90)
    rows=[];rng=np.random.default_rng(1010)
    for (s,h),g in d[k].groupby(['source','horizon']):
        for m,n in itertools.combinations(sorted(g.model.unique()),2):
            x=g[g.model==m].sort_values('day');y=g[g.model==n].sort_values('day')
            ex=e[(e.source==s)&(e.horizon==h)&(e.model==m)].sort_values('day');ey=e[(e.source==s)&(e.horizon==h)&(e.model==n)].sort_values('day')
            assert np.array_equal(x.day,y.day) and np.array_equal(x.day,ex.day) and np.array_equal(x.eligible,y.eligible) and np.array_equal(x.scored_issued,y.scored_issued)
            den=x.eligible.to_numpy();ae=ex.abs_error.to_numpy()-ey.abs_error.to_numpy();co=x.cost.to_numpy()-y.cost.to_numpy();N=len(den)
            ii=np.concatenate([(rng.integers(0,N,(1500,1))+np.arange(3))%N for _ in range(math.ceil(N/3))],1)[:,:N]; dp=ae[ii].sum(1)/den[ii].sum(1);dl=1000*co[ii].sum(1)/den[ii].sum(1)
            p=ae.sum()/den.sum();l=1000*co.sum()/den.sum()
            rows.append(dict(source=s,horizon=h,model_a=m,model_b=n,delta_mae=p,delta_loss=l,mae_lo=np.quantile(dp,.025),mae_hi=np.quantile(dp,.975),loss_lo=np.quantile(dl,.025),loss_hi=np.quantile(dl,.975),reversal=bool(p*l<0),joint_opposite_fraction=float(np.mean(dp*dl<0)),days=N))
    return pd.DataFrame(rows)
def main():
    ds=[];es=[]
    for s in ('uk','pems08','aarhus'):
        for model,d in frames(s):
            a,e=run_frame(d,model,s);ds.append(a);es.append(e);print(s,model,len(a),flush=True)
    d=pd.concat(ds,ignore_index=True);e=pd.concat(es,ignore_index=True);a=aggregate(d,e);r=reversals(a);b=paired(d,e)
    d.to_csv(O/'tdr_daily.csv.gz',index=False,compression='gzip');e.to_csv(O/'tdr_predictive_daily.csv',index=False);a.to_csv(O/'tdr_aggregate.csv',index=False);r.to_csv(O/'tdr_reversals.csv',index=False);b.to_csv(O/'tdr_paired.csv',index=False)
    print('DONE',len(d),len(a),len(r),len(b))
def cli():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',nargs='+',help='One CSV or parquet per model, each filename stem is its model name; identical query identities/references/observations required.')
    parser.add_argument('--output',default='tdr_output',help='Output directory for independent evaluation')
    parser.add_argument('--source',default='external')
    parser.add_argument('--tau',type=float,default=TAU,help='Prespecified low-value threshold in same units as prediction')
    args=parser.parse_args()
    if not args.input:main();return
    if not np.isfinite(args.tau):raise ValueError('invalid threshold')
    o=Path(args.output);o.mkdir(parents=True,exist_ok=True);ds=[];es=[];base=None
    for path in args.input:
        f=Path(path);d=check_frame(pd.read_parquet(f) if f.suffix=='.parquet' else pd.read_csv(f,dtype={'node':str,'day':str}))
        if base is None:base=d
        else:check_common(base,d)
        a,e=run_frame(d,f.stem,args.source,args.tau);ds.append(a);es.append(e)
    d=pd.concat(ds);e=pd.concat(es);a=aggregate(d,e)
    a.to_csv(o/'aggregate.csv',index=False);reversals(a).to_csv(o/'reversals.csv',index=False);d.to_csv(o/'daily.csv',index=False)
if __name__=='__main__':cli()
