"""Control: did the students fit the positions they were trained on, and can the trainer overfit a small set at all?"""
import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from porygon.v2.model import batch_to_tensors, load
from scripts.netv2_ledger.distill2 import read, reliability, targets
L=Path(sys.argv[1]); dev='cuda'; torch.manual_seed(0)
have=[k for k in range(320) if (L/'labels'/f'{k}.npz').exists()]
def prep(ks):
    d=read([L/'labels'/f'{k}.npz' for k in ks]); d['t']=targets(d['prior'],d['menu'],d['q'],.04/reliability(d['prior'],d['menu'],d['halves'])); return d
def bt(d,j): return batch_to_tensors({n:d['obs'][n][j].copy() for n in d['obs'].dtype.names},dev)
@torch.no_grad()
def ev(net,d):
    net.eval(); P=[]; ce=[]
    for b in range(0,len(d['value']),1024):
        j=np.arange(b,min(b+1024,len(d['value']))); lg=net(bt(d,j),aux=False)['logits'].float()
        P.append(torch.softmax(2*lg,-1).cpu().numpy()); lp=F.log_softmax(lg,-1).clamp_min(-1e4); ce.append(-(torch.from_numpy(d['t'][j]).to(dev)*lp).sum(1).cpu().numpy())
    return np.concatenate(P),float(np.concatenate(ce).mean())
def gain(d,p1,p0):
    m=d['menu']>=0; at=np.maximum(d['menu'],0); a1,a0=(np.where(m,np.take_along_axis(z,at,1),0) for z in (p1,p0)); q=np.where(m,d['q'],0); s=a0.sum(1)
    return float((s*((a1/a1.sum(1,keepdims=True)-a0/s[:,None])*q).sum(1)).mean()), float((s*(np.where(m,q,-1).max(1)-(a0/s[:,None]*q).sum(1))).mean())
sets={'train 0-39 (seen by all)':prep([k for k in have if k<40][:15]),'held out 330-339':prep(range(330,340))}
par={}
for n,d in sets.items():
    p0,ce=ev(load(L/'net.pt',dev),d); par[n]=p0; ent=float(-(d['t']*np.log(np.maximum(d['t'],1e-30))).sum(1).mean()); print(n,len(d['value']),'parent ce',round(ce,4),'floor',round(ent,4),flush=True)
for f in ('all-3e-5','all-1e-4','top-1e-4','curve-40'):
    net=load(L/'nets'/f'{f}.pt',dev)
    for n,d in sets.items():
        p,ce=ev(net,d); g,b=gain(d,p,par[n]); print(f'{f:9s} {n:26s} ce {ce:.4f} gain {g:.5f} of {b:.5f} = {100*g/b:.1f}%',flush=True)
d=prep(have[:4]); net=load(L/'net.pt',dev); p0,ce=ev(net,d); print('overfit set',len(d['value']),'ce',round(ce,4)); N=len(d['value'])
opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=0.); r=np.random.default_rng(0)
for e in range(1,61):
    net.train(); o=r.permutation(N)
    for b in range(0,N-255,256):
        j=np.sort(o[b:b+256]); lp=F.log_softmax(net(bt(d,j),aux=False)['logits'],-1).clamp_min(-1e4); l=-(torch.from_numpy(d['t'][j]).to(dev)*lp).sum(1).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
    if e in (1,3,10,20,40,60): 
        p,ce=ev(net,d); g,b=gain(d,p,p0); h=sets['held out 330-339']; ph,ch=ev(net,h); gh,bh=gain(h,ph,par['held out 330-339']); print(f'overfit epoch {e}: own ce {ce:.4f} gain {100*g/b:.1f}% | held out ce {ch:.4f} gain {100*gh/bh:.1f}%',flush=True)
