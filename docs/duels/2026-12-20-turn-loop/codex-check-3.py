"""Independent world-index estimates. Run with OPENBLAS_NUM_THREADS=1 and .venv/bin/python."""
from pathlib import Path
from math import sqrt, ceil
from statistics import NormalDist
import numpy as np

data = np.load(Path.home()/'.cache/porygon/reader/d.npz')
top, seed, target = data['top'], data['seed'], data['t']
w = np.where(top, data['high']/top.sum(), data['others']/(~top).sum())
delta = 100*(data['wa'][:,:2].astype(float)-data['wb'][:,:2])
ok = np.isfinite(delta).all((1,2,3))
print('rows', ok.sum())
delta, target, seed, w = delta[ok], target[ok], seed[ok], w[ok]
groups = np.unique(seed)
weights = np.vstack([w, w*(groups[:,None]!=seed)])
weights /= weights.sum(axis=1,keepdims=True)
def report(x):
    return np.round([x[0],sqrt(len(groups)-1)*x[1:].std()],4)
def cov(x,y):
    return weights@(x*y)-(weights@x)*(weights@y)
def signal(x,y):
    # Average centered covariance over all ordered distinct world indices.
    mx,my=x.mean(1),y.mean(1)
    whole=cov(mx,my)
    same=(weights@(x*y).mean(1)-((weights@x)*(weights@y)).mean(1))
    return (x.shape[1]*whole-same)/(x.shape[1]-1)
c1 = delta[...,0].mean(1)
for h in [2,4,8]:
    drift = delta[...,h-1]-delta[...,0]
    s,p = drift[:,0],drift[:,1]
    mix = (s+p)/2
    variances = [signal(x,y) for x,y in ((s,s),(p,p),(s,p),(mix,mix),(s-p,s-p))]
    print(h,'Var S, P4, cov, mixture, difference',*[report(x) for x in variances])
    print('Var c1, cov(c1, drift)',report(signal(c1,c1)),report(signal(c1,mix)))
    for i,x in enumerate([s,p,mix]):
        base = delta[:,i,:,0] if i<2 else c1
        # Comparing two fixed predictions against independent paired outcomes cancels label noise.
        y = target[:,i]
        sq=signal(x,x)+(weights@x.mean(1))**2
        improve=2*(weights@(x.mean(1)*y)-signal(base,x)-(weights@base.mean(1))*(weights@x.mean(1)))-sq
        print('judge',i,'mean',report(weights@x.mean(1)),'MSE saved',report(improve))
        if h==4 and i<2:
            other = p if i==0 else s
            increase = 2*(weights@(other.mean(1)*y)-signal(base,other)-(weights@base.mean(1))*(weights@other.mean(1)))-signal(other,other)-(weights@other.mean(1))**2
            print('opposite drift MSE saved, own minus opposite',report(increase), report(improve-increase))
    within=weights@drift.var(2,ddof=1).mean(1)
    print('per-pair noise, ratio to cov, MC8 rms balanced independent',
          report(within),report(within/variances[2]),report(np.sqrt(within/8)))
    if h==4:
        assert 15<variances[2][0]<21
        print('population mean square',report(variances[3]+(weights@mix.mean(1))**2))
print('K at .95 per stage')
for h in [1,2,3,4,6,8,12]:
    y=delta[...,h-1].mean(1)
    z=y.mean(1)
    z=(z-weights[0]@z)/sqrt(cov(z,z)[0])
    spread=cov(y.mean(1),target[:,2])[0]/sqrt(signal(y,y)[0])
    print(h,spread,[round(weights[0]@np.maximum(weights[0]@target[:,2]+z*spread*r*.95**(h-1),0),4) for r in (1,sqrt(.2))])
normal=NormalDist()
for n in (929,3713):
    print('power',n,[normal.cdf(x*sqrt(n)/2.45-1.645) for x in (.1,.2)])
print('n for .1',ceil(((1.645+.842)*2.45/.1)**2))
width, tokens=64,24
step=2*(8*tokens*width**2+2*tokens**2*width)
heads=14*257*64+28*64+2*192*64+4*64+258*64+13*64
print('MACs',step,heads,(step+heads)*96,(step+heads)*96/33933312)
print('step optimizations',44e6/(4096*3),'forced roots',44e6/36.7)

# Width-limited counterexample, and branch-noise counterexample.
x=np.linspace(0,1,17)
v=x.copy()
for _ in range(4):
    v=2*np.maximum(v,0)-4*np.maximum(v-.5,0)
assert np.allclose(v,np.arange(len(x))%2)
print('iid 8-branch rms, survival example',10/sqrt(8),.5*10,.5*.5*10)
print('paired test cost optimum',sqrt(16.7*53**2/(.2*13**2)))
sd=.35*sqrt(.2*(13**2+53**2/37))
print('SD, stop threshold',sd,1.645*sd/sqrt(3713))
print('paired interval sensitivity',normal.inv_cdf(.9)*1.25/1.96)
print('builder fidelity threshold',.138*.21/.15)
