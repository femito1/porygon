"""Exploratory: does a small trained reader of the imagined games choose better than their plain average?
Inputs: imagined games against two opponents. Trained on true results against those two. Judged against the third. Folds by seed."""
import numpy as np, torch, torch.nn as nn, sys
torch.set_num_threads(8)
d=np.load("d.npz"); top=d["top"].astype(bool); T=d["t"].astype(np.float64); v=d["v"].astype(np.float32); seed=d["seed"]; n=len(top)
w=np.where(top,d["high"]/top.sum(),d["others"]/(~top).sum()); w/=w.mean()
A,B=d["wa"],d["wb"]; D=A-B                                  # n,3,8,12
us=np.unique(seed); perm=np.random.default_rng(1).permutation(len(us)); fold=dict(zip(us,perm%5)); f=np.array([fold[s] for s in seed])
g=np.random.default_rng(0); groups=[np.flatnonzero(seed==s) for s in us]
bs=[np.concatenate([groups[j] for j in g.integers(0,len(us),len(us))]) for _ in range(1000)]
def ci(x):
    q=[np.average(x[i],weights=w[i]) for i in bs]; return f"{np.average(x,weights=w):+.2f} [{np.quantile(q,.025):+.2f},{np.quantile(q,.975):+.2f}]"
def ridge(X,y,tr,va,lams=(1,10,100,1e3,1e4,1e5)):
    """lam picked by an inner split on squared error"""
    inner=(f[tr]==(f[va][0]+1)%5); a,b=tr[~inner],tr[inner]
    def fit(ix,l):
        m=np.average(X[ix],0,w[ix]); s=X[ix].std(0)+1e-6; Z=np.c_[(X[ix]-m)/s,np.ones(len(ix))]; R=l*np.eye(Z.shape[1]); R[-1,-1]=0
        c=np.linalg.solve(Z.T@(Z*w[ix,None])+R,Z.T@(w[ix]*y[ix])); return lambda i:np.c_[(X[i]-m)/s,np.ones(len(i))]@c
    best=min(lams,key=lambda l:np.average((fit(a,l)(b)-y[b])**2,weights=w[b])); return fit(tr,best)(va)
class Net(nn.Module):
    def __init__(s,h=32):
        super().__init__(); s.e=nn.Sequential(nn.Linear(38,h),nn.GELU(),nn.Linear(h,h),nn.GELU()); s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(4*h+2,h),nn.GELU(),nn.Linear(h,1)); nn.init.zeros_(s.o[-1].weight); nn.init.zeros_(s.o[-1].bias)
    def forward(s,x,m,z):   # x n,2,8,38  m mask
        h=s.e(x)*m[...,None]; c=m.sum(2,keepdim=True).clamp(min=1); mu=h.sum(2)/c; sd=((h**2).sum(2)/c-mu**2).clamp(min=1e-6).sqrt()
        return s.o(torch.cat([mu.flatten(1),sd.flatten(1),z],1))[:,0]
def net(x,m,z,y,base,tr,va,rep):
    """learns a correction to the fitted threshold; stops by an inner split"""
    torch.manual_seed(rep); inner=(f[tr]==(f[va][0]+1+rep%4)%5); a,b=torch.tensor(tr[~inner]),torch.tensor(tr[inner]); r=torch.tensor((y-base)/30,dtype=torch.float32); W=torch.tensor(w,dtype=torch.float32)
    N=Net(); o=torch.optim.AdamW(N.parameters(),1e-3,weight_decay=.1); best=(1e9,None); bad=0
    for ep in range(40):
        N.train()
        for i in a[torch.randperm(len(a))].split(256):
            l=(W[i]*(N(x[i],m[i],z[i])-r[i])**2).mean(); o.zero_grad(); l.backward(); o.step()
        N.eval()
        with torch.no_grad(): e=(W[b]*(N(x[b],m[b],z[b])-r[b])**2).mean().item()
        if e<best[0]: best=(e,{k:t.clone() for k,t in N.state_dict().items()}); bad=0
        else:
            bad+=1
            if bad>=6: break
    N.load_state_dict(best[1]); N.eval()
    with torch.no_grad(): return N(x[va],m[va],z[va]).numpy()*30
name=["S","P4","G9s"]
for use,out in (((0,1),2),((0,2),1),((1,2),0)):
    use=list(use); y=T[:,use].mean(1); dd=D[:,use]; aa,bb=A[:,use],B[:,use]
    flat=lambda t:np.nanmean(dd[:,:,:,t].reshape(n,-1),1)
    cols=[]
    for o in (0,1):
        for t in (0,1,3,7,11): cols+= [np.nanmean(dd[:,o,:,t],1),np.nanstd(dd[:,o,:,t],1)]
        cols+=[np.nanmin(dd[:,o,:,1],1),np.nanmax(dd[:,o,:,1],1),np.nanmean(bb[:,o,:,1],1)-v,np.nanmean(aa[:,o,:,1],1)-v,np.nanmean(dd[:,o,:,1]>0,1)]
    cols+=[np.minimum(cols[2],cols[17]),np.abs(cols[2]-cols[17]),v,v*(1-v),flat(1)*v,flat(1)*(1-v)]
    X=np.nan_to_num(np.stack(cols,1)).astype(np.float64); one=flat(1)[:,None].astype(np.float64)
    mask=~np.isnan(dd).any(-1); raw=np.concatenate([np.nan_to_num(dd)*4,np.nan_to_num(bb-v[:,None,None,None])*4,np.nan_to_num(aa-v[:,None,None,None])*4],-1)
    raw=np.concatenate([raw,np.broadcast_to(np.eye(2)[None,:,None],(n,2,8,2))],-1).astype(np.float32)
    x,m,z=torch.tensor(raw),torch.tensor(mask.astype(np.float32)),torch.tensor(np.c_[v,flat(1)*4].astype(np.float32))
    P={k:np.zeros(n) for k in ("threshold","ridge","net")}
    for k in range(5):
        tr,va=np.flatnonzero(f!=k),np.flatnonzero(f==k)
        P["threshold"][va]=ridge(one,y,tr,va,(1,)); P["ridge"][va]=ridge(X,y,tr,va)
        base=ridge(one,y,tr,np.r_[va,tr],(1,)) if False else None
        mm=np.average(one[tr,0],weights=w[tr]); cv=np.average((one[tr,0]-mm)*y[tr],weights=w[tr])/np.average((one[tr,0]-mm)**2,weights=w[tr]); base=np.average(y[tr],weights=w[tr])+cv*(one[:,0]-mm)
        P["net"][va]=base[va]+np.mean([net(x,m,z,y,base,tr,va,r) for r in range(4)],0)
    G={"average after turn 1":flat(0)>0,"average after turn 2":flat(1)>0,"average after turn 8":flat(7)>0,"average after turn 12":flat(11)>0,**{k:p>0 for k,p in P.items()}}
    print(f"\nimagined + trained: {name[use[0]]}+{name[use[1]]}; judged on {name[out]} | on the two trained",flush=True)
    W={k:np.where(q[:,None],T,0) for k,q in G.items()}
    for k,q in G.items():
        c=np.cov(P[k],T[:,out],aweights=w) if k in P else None; r="" if c is None else f" corr with unseen {c[0,1]/np.sqrt(c[0,0]*c[1,1]):+.3f}"
        print(f"  {k:22s} plays it {np.average(q,weights=w):.2f}  {ci(W[k][:,out])} | {ci(W[k][:,use].mean(1))}{r}")
    for k in ("ridge","net"): print(f"  {k} minus threshold: unseen {ci((W[k]-W['threshold'])[:,out])} | trained {ci((W[k]-W['threshold'])[:,use].mean(1))}",flush=True)
