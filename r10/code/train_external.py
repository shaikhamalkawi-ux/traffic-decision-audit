"""Resource-constrained runs of upstream STAEformer and Graph WaveNet.
Original source retrieved separately; architecture retained, Graph WaveNet Conv1d
typos repaired for four-dimensional tensors. No upstream code redistributed.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys,json,hashlib,types,time,warnings
from pathlib import Path
import numpy as np,pandas as pd,torch
P=Path(__file__).resolve().parents[1]; O=P/'results'; V=P/'vendor'
SEED=7104; EPOCHS=5; BATCH=8
def load_upstream(name):
    p=V/name; code=p.read_text()
    # summary is only used under __main__; avoid torchinfo requirement.
    code=code.replace('from torchinfo import summary','')
    if name=='model.py': code=code.replace('nn.Conv1d(', 'nn.Conv2d(')
    module=types.ModuleType('vendor_'+name[:-3]);exec(compile(code,str(p),'exec'),module.__dict__);return module
def prepare(src):
    z=np.load(O/f'{src}_prepared.npz'); sp=z['speed']; vv=z['volume']; ids=z['ids']; dates=z['dates']; step=int(z['step']); tr=int(z['train']); ca=int(z['cal']); S=1440//step; H=60//step; T,N=sp.shape; nt=tr*S
    valid=np.isfinite(sp)&np.isfinite(vv)&(sp>0)&(vv>0)
    y=sp/np.nanquantile(sp[:nt],.9,axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); m=np.nanmedian(y[:nt].reshape(tr,S,N),axis=0); fb=np.nanmedian(y[:nt],axis=0)
    m=np.where(np.isfinite(m),m,fb); x=np.empty_like(y)
    for i in range(T):
        if i%S==0:last=m[0].copy();age=np.full(N,H+1)
        ok=np.isfinite(y[i]);age=np.where(ok,0,age+1);last=np.where(ok,y[i],last);x[i]=np.where(ok,y[i],np.where(age<=H,last,m[i%S]))
    starts={p:np.concatenate([np.arange(d*S+1,(d+1)*S-H,120//step) for d in range(lo,hi)]) for p,lo,hi in [('train',0,tr),('calibration',tr,tr+ca),('test',tr+ca,len(dates))]}
    def make(t):
        # pad at day start only (earlier observation at midnight); no following timestamps.
        hist=np.maximum(t[:,None]-np.arange(H-1,-1,-1), (t//S*S)[:,None])
        a=np.stack([x[hist],np.broadcast_to((hist%S/S)[:,:,None],(len(t),H,N)),np.broadcast_to(pd.DatetimeIndex(dates).dayofweek.to_numpy()[hist//S][:,:,None],(len(t),H,N))],axis=-1)
        j=t[:,None]+np.arange(1,H+1);mask=valid[j]
        b=np.where(mask,y[j],0)
        return tuple(torch.from_numpy(q.astype('float32')) for q in (a,b,mask))
    return z,ids,dates,starts,make,S,H,N
def run(src,model):
    torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED)
    z,ids,dates,starts,make,S,H,N=prepare(src); idx={str(k):i for i,k in enumerate(ids)}; W=np.zeros((N,N),np.float32)
    for e in json.loads((O/f'{src}_edges_retained.json').read_text()): W[idx[str(e['upstream'])],idx[str(e['downstream'])]]=1
    def norm(A):
        A=A+np.eye(N,dtype=np.float32);return torch.tensor(A/A.sum(1,keepdims=True))
    if model=='STAEformer':
        net=load_upstream('STAEformer.py').STAEformer(num_nodes=N,in_steps=H,out_steps=H,steps_per_day=S,input_dim=1,input_embedding_dim=8,tod_embedding_dim=4,dow_embedding_dim=4,adaptive_embedding_dim=16,feed_forward_dim=64,num_heads=4,num_layers=1,dropout=.1)
        def predict(X):return net(X).squeeze(-1)
    else:
        net=load_upstream('model.py').gwnet(torch.device('cpu'),N,dropout=.1,supports=[norm(W),norm(W.T)],gcn_bool=True,addaptadj=True,in_dim=2,out_dim=H,residual_channels=16,dilation_channels=16,skip_channels=32,end_channels=64,blocks=2,layers=2)
        def predict(X):return net(X[...,:2].permute(0,3,2,1))[:,:,:,-1]
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    X,Y,M=make(starts['train']); gen=torch.Generator().manual_seed(SEED); logs=[]
    for epoch in range(EPOCHS):
        net.train(); num=den=0
        for ix in torch.randperm(len(X),generator=gen).split(BATCH):
            opt.zero_grad();p=predict(X[ix]);m=M[ix];err=(p-Y[ix]).square()*m
            loss=err.sum()/m.sum().clamp_min(1);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
            num+=float(err.sum().detach());den+=float(m.sum())
        logs.append(num/den);print(src,model,epoch+1,logs[-1],flush=True)
    net.eval();rows=[]
    with torch.no_grad():
        for part in ('calibration','test'):
            t=starts[part]; X,Y,M=make(t); pred=torch.cat([predict(b) for b in X.split(BATCH)]).clamp_min(0).numpy()
            assert np.isfinite(pred).all()
            for mins in (15,30,60):
                h=mins//int(z['step'])
                rows.append(pd.DataFrame({'partition':part,'day':np.repeat(dates[t//S],N),'origin_slot':np.repeat(t%S,N),'node':np.tile(ids,len(t)),'horizon':mins,'new_pred':pred[:,h-1,:].ravel()}))
    pd.concat(rows).to_parquet(O/f'{src}_{model}_predictions.parquet',index=False)
    (O/f'{src}_{model}_train.json').write_text(json.dumps({'model':model,'source':src,'seed':SEED,'epochs':EPOCHS,'batch':BATCH,'train_origins':len(starts['train']),'calibration_origins':len(starts['calibration']),'test_origins':len(starts['test']),'train_mse':logs,'parameters':sum(p.numel() for p in net.parameters()),'torch':torch.__version__,'vendor_sha256':hashlib.sha256((V/('STAEformer.py' if model=='STAEformer' else 'model.py')).read_bytes()).hexdigest(),'schedule':'fixed 5 epochs; train-only masked MSE; reduced widths, history 60 min, direct output, speed-only; no validation tuning'},indent=2))
if __name__=='__main__':
    for src in sys.argv[2:]:run(src,sys.argv[1])
