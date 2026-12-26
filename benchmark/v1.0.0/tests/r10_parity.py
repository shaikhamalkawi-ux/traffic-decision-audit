import importlib.util,sys,pathlib,pandas as pd, numpy as np,subprocess,json
p=pathlib.Path(sys.argv[1]); spec=importlib.util.spec_from_file_location('old',p); old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
root=pathlib.Path(__file__).resolve().parents[1];count=0;maxdiff=0
for name,tau,d in [('tank_low',10,'low'),('air_indicator_high',50,'high'),('uci_co_day_ahead',2,'high')]:
    f=root/'examples'/f'{name}.csv';a=pd.read_csv(f,dtype={'item':str,'horizon':str,'batch':str,'date':str})
    a=a.rename(columns={'date':'day','batch':'origin_slot','item':'node','forecast':'pred','observed':'truth','ref_1':'ref_directed','ref_2':'ref_symmetric','ref_3':'ref_isolated'})
    a.eligible=a.eligible.astype(bool)
    s=1 if d=='low' else -1
    for k in ['pred','truth']+old.REFS:a[k]*=s
    ds=[];es=[]
    for m,g in a.groupby('model'):
        x,e=old.run_frame(g,m,name,s*tau,quotas=(.5,.9,1.),ratios=(1,5));ds.append(x);es.append(e)
    x=old.aggregate(pd.concat(ds),pd.concat(es))
    for (q,r,method,mode),g in x.groupby(['quota','ratio','method','mode']):
        j=json.loads(subprocess.check_output(['node',str(root/'cli.mjs'),str(f),str(tau),d,str(q),str(r),method,mode],text=True))
        for row in j['rows']:
            z=g[g.model==row['model']].iloc[0]
            for k,k2 in [('candidates','candidates'),('eligible','eligible'),('issued','issued'),('scored_issued','scored_issued'),('missed','fc'),('false_alarms','fa'),('cost','cost'),('MAE','MAE'),('RMSE','RMSE'),('issued_fraction','issued_fraction'),('scored_fraction','scored_fraction'),('loss_1000','loss_1000'),('loss_1000_scored','loss_1000_scored')]:
                v=row[k];w=z[k2];assert v is None and pd.isna(w) or np.isclose(v,w,rtol=1e-11,atol=1e-11),(name,q,r,method,mode,row['model'],k,v,w)
                if v is not None:maxdiff=max(maxdiff,abs(v-w))
                count+=1
    print(name,'PASS',flush=True)
print('PASS',count,'field comparisons; max absolute difference',maxdiff)
