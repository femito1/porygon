"""Is there a better rule than "take the highest score" for the search? The 2,972 BLIND positions hold two independent searches of every legal move: choose with one, judge with the other, both ways.
run in a folder with blind/*.jsonl (council/blind-20261217/main)"""
import json,glob,numpy as np,collections
R=[json.loads(l) for f in sorted(glob.glob('blind/*.jsonl')) for l in open(f)]; R=[r for r in R if r['status']=='ok']; print(len(R), collections.Counter(len(r['a']) for r in R).most_common(3))
games=np.unique([r['game'] for r in R],return_inverse=True)[1]; n=games.max()+1
K=[sorted(r['a'],key=int) for r in R]
P=[np.maximum([r['prior'][k] for k in ks],1e-12) for r,ks in zip(R,K)]; A=[np.array([r['a'][k] for k in ks]) for r,ks in zip(R,K)]; B=[np.array([r['b'][k] for k in ks]) for r,ks in zip(R,K)]
kind=[np.array([2 if 'tera' in r['names'][k] else 0 if 'switch' in r['names'][k] else 1 for k in ks]) for r,ks in zip(R,K)]
rng=np.random.default_rng(0); W=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(1000)])
def ci(x):
    s=np.bincount(games,x,n); c=np.bincount(games,minlength=n); b=(W@s)/(W@c); return f"{100*x.mean():+.3f} [{100*np.quantile(b,.025):+.3f},{100*np.quantile(b,.975):+.3f}]"
def val(rule):  # both directions: choose on one run, judge on the other, against FREE's choice of the same run
    g=np.zeros(len(R)); base=np.zeros(len(R)); ch=np.zeros(len(R))
    for X,Y,d in ((A,B,0),(B,A,1)):
        for i in range(len(R)):
            j=rule(i,X[i],d); f=X[i].argmax(); m=P[i].argmax(); g[i]+=(Y[i][j]-Y[i][f])/2; base[i]+=(Y[i][j]-Y[i][m])/2; ch[i]+=(j!=f)/2
    return g,base,ch
def show(name,rule):
    g,b,c=val(rule); print(f"{name:44s} minus FREE {ci(g)}  minus top prior {ci(b)}  differs {100*c.mean():.1f}%"); return g
show('FREE',lambda i,x,d:x.argmax()); show('top prior',lambda i,x,d:P[i].argmax())
show('min prior 1%',lambda i,x,d:np.where(P[i]>=.01,x,-9).argmax())
for t in (.0025,.005,.01,.015,.02,.03,.04): show(f'lead {t} asked of moves under 1%',lambda i,x,d:(x-t*(P[i]<.01)).argmax())
for t in (.001,.002,.003,.005,.0075,.01): show(f'+{t} log prior',lambda i,x,d:(x+t*np.log(P[i])).argmax())
for t in (.001,.002,.003,.005): show(f'+{t} log max(prior,1e-4)',lambda i,x,d:(x+t*np.log(np.maximum(P[i],1e-4))).argmax())
# best linear estimate of the other run, within position, cross-fitted by game (5 folds)
def feats(i,x):
    o=np.argsort(-x); r=np.empty(len(x)); r[o]=np.arange(len(x)); lp=np.log(P[i]); s=R[i]['v']; m=P[i].argmax(); z=x-x.mean(); l=x-x[m]
    k=kind[i]; return np.c_[z,l,np.maximum(l,0),lp/10,(lp/10)**2,(P[i]<.01)*1.,P[i],(k==0)*1.,(k==2)*1.,z*lp/10,np.maximum(l,0)*lp/10,(k==0)*lp/10,(k==2)*lp/10,(k==2)*z,(k==0)*z,r==0,(k==2)*s,(k==0)*s]
fold=games%5; w=[]
for f in range(5):
    XX=[];YY=[]
    for i in np.flatnonzero(fold!=f):
        for X,Y in ((A,B),(B,A)):
            F=feats(i,X[i]); XX.append(F-F.mean(0)); YY.append(Y[i]-Y[i].mean())
    XX=np.concatenate(XX);YY=np.concatenate(YY); w.append(np.linalg.solve(XX.T@XX+1e-2*np.eye(XX.shape[1]),XX.T@YY))
print('weights',np.round(w[0],3))
show('fitted estimate (cross-fitted)',lambda i,x,d:(feats(i,x)@w[fold[i]]).argmax())
# noise of one mean, and what the pick is worth with perfect knowledge (shrunk)
d=np.concatenate([a-a.mean()-(b-b.mean()) for a,b in zip(A,B)]); print('sd of one mean (within position)',d.std()/2**.5)
both=[ (a-a.mean())*(b-b.mean()) for a,b in zip(A,B)]; print('sd of true differences', np.concatenate(both).mean()**.5)
for lo,hi in ((0,.005),(.005,.01),(.01,.02),(.02,.04),(.04,.08),(.08,1)):
    v=[];
    for X,Y in ((A,B),(B,A)):
        for i in range(len(R)):
            j=X[i].argmax(); c=np.where(P[i]>=.01,X[i],-9).argmax()
            if P[i][j]<.01 and lo<=X[i][j]-X[i][c]<hi: v.append(Y[i][j]-Y[i][c])
    v=np.array(v); print(f'rare pick leads by {lo}-{hi}: n {len(v)/2:.0f}, other run {100*v.mean():+.2f} ± {196*v.std()/len(v)**.5:.2f}')
