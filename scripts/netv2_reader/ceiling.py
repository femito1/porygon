"""Exploratory: what would PERFECT foresight of turn t be worth? c_t(a,b) = expected critic difference after t turns, over hidden teams, luck and replies of the simulated opponents.
Noise of the 8 stored worlds is removed with independent halves, so this is the limit of infinitely many imagined games (= a loop that predicts E[critic after t] without error).
T = true result of a minus b (points, noisy). Explained sd s_t = cov(c_t,T)/sd_true(c_t); gain a decision if a is played when the prediction is above 0: E[max(0, m + s Z)]."""
import sys, numpy as np
from math import erf, sqrt, pi, exp
d=np.load(sys.argv[1]); top=d["top"].astype(bool); T=d["t"].astype(float); D=(d["wa"]-d["wb"]).astype(float); seed=d["seed"]; n=len(top)
w=np.where(top,d["high"]/top.sum(),d["others"]/(~top).sum()); w/=w.mean()
us=np.unique(seed); G=[np.flatnonzero(seed==s) for s in us]; g=np.random.default_rng(0)
R=[np.arange(n)]+[np.concatenate([G[j] for j in g.integers(0,len(us),len(us))]) for _ in range(400)]
def cov(x,y,i): W=w[i]; return np.average((x[i]-np.average(x[i],weights=W))*(y[i]-np.average(y[i],weights=W)),weights=W)
Phi=lambda z:.5*(1+erf(z/sqrt(2))); gain=lambda m,s:m*Phi(m/s)+s*exp(-.5*(m/s)**2)/sqrt(2*pi)
q=lambda v,f="{:.2f}":(f+" ["+f+", "+f+"]").format(v[0],*np.nanquantile(v[1:],[.025,.975]))
N=["S","P4","G9s"]; H=[0,1,2,3,5,7,11]
agree={(a,b):np.array([cov(T[:,a],T[:,b],i) for i in R]) for a,b in ((0,1),(0,2),(1,2))}
for k,v in agree.items(): print("agreed true variance (points^2)",N[k[0]],N[k[1]],q(v,"{:.1f}"))
print("mean of T",[round(np.average(T[:,o],weights=w),2) for o in range(3)])
for use in ((0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)):
    for t in H:
        h1=np.nanmean(np.stack([np.nanmean(D[:,o,:4,t],1) for o in use],1),1); h2=np.nanmean(np.stack([np.nanmean(D[:,o,4:,t],1) for o in use],1),1); ok=~np.isnan(h1+h2)
        h1,h2=np.where(ok,h1,0)*100,np.where(ok,h2,0)*100; W0=w.copy(); w=w*ok
        c=(h1+h2)/2; vt=np.array([cov(h1,h2,i) for i in R]); va=cov(c,c,R[0])
        out=[]
        for o in range(3):
            s=np.array([cov(c,T[:,o],i) for i in R])/np.sqrt(vt); m=np.array([np.average(T[i,o],weights=w[i]) for i in R])
            out.append((f"{N[o]}{'' if o in use else '*'}: s {s[0]:.2f}, gain "+q(np.array([gain(a,b) if b>0 else 0 for a,b in zip(m,s)]))))
        print(f"{'+'.join(N[o] for o in use):9s} turn {t+1:2d} | sd true {sqrt(vt[0]):5.2f} signal/noise at these worlds {vt[0]/(va-vt[0]):.2f} | "+" | ".join(out),flush=True); w=W0
