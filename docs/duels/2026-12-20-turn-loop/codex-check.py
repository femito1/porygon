"""Run with OPENBLAS_NUM_THREADS=1 .venv/bin/python .../codex-check.py"""
from math import erf, exp, pi, sqrt, log
from pathlib import Path
from statistics import NormalDist
import numpy as np

d = np.load(Path.home()/'.cache/porygon/reader/d.npz')
top, seed, T = d['top'], d['seed'], d['t'][:, 2]
w = np.where(top, d['high']/top.sum(), d['others']/(~top).sum())
w /= w.sum()
groups, g = np.unique(seed, return_inverse=True)
G = len(groups)
print(len(T), G, top.sum(), d['high'], d['others'], 1/(w@w))
W = np.vstack([w, w*(g != np.arange(G)[:, None])])
W /= W.sum(1, keepdims=True)
a,b = [100*d[k][:,:2].astype(float) for k in ('wa','wb')]
D = a-b
print('incomplete', np.where(np.isnan(D[...,0])))
H = [1,2,3,4,6,8,12]
def gain(m,s):
    z = m/s
    return m*(1+erf(z/sqrt(2)))/2+s*exp(-z*z/2)/sqrt(2*pi)

def report(x):
    return np.round([x[0], sqrt(G-1)*x[1:].std()], 4)

def cov(x,y):
    return W@(x*y)-(W@x)*(W@y)

def avg(x,k=8):
    return np.nanmean(x[:,:,:k],2).mean(1)

def signal(x):
    l,r = avg(x,4),avg(x[:,:,4:])
    return cov((l+r)/2,T)/np.sqrt(cov(l,r))

def fit(x):
    slopes = cov(x,T)/cov(x,x)
    return (W@T)[:,None] + slopes[:,None]*(x-(W@x)[:,None])

scores = {}
for h in H:
    x = D[...,h-1]
    c = avg(x)
    s = signal(x)
    scores[h] = s
    slope = s**2/cov(c,T)
    upper = (W*((W@T)[:,None]+slope[:,None]*(c-(W@c)[:,None])).clip(min=0)).sum(1)
    normal = np.array([gain(m,v) for m,v in zip(W@T,s)])
    print("Jensen",h,report(upper),report(upper-normal),"cov half difference",report(cov(avg(x,4)-avg(x[:,:,4:]),T)))
    print('turn',h,'s & jackknife SE',report(s))
    for k in [2,4,8]:
        z = avg(x,k)
        f = fit(z)
        sf = cov(z,T)/np.sqrt(cov(z,z))
        gauss = np.array([gain(m,v) for m,v in zip(W@T,sf)])
        empirical = (W*f.clip(min=0)).sum(1)
        threshold = (W*(f>0)*T).sum(1)
        held = f[g+1,np.arange(len(T))]
        # Fixed bins in points, estimate their conditional means excluding each test seed.
        bins = np.digitize(z,[-20,-10,-5,-2,0,2,5,10,20])
        sums = (W[1:]*T) @ np.eye(10)[bins]
        print('worlds/type',k,'finite s, normal, positive affine, actual, raw, CV affine, CV bins',
              np.round([sf[0],gauss[0],empirical[0],threshold[0],w@(T*(z>0)),w@(T*(held>0)),w@(T*(sums[g,bins]>0))],4),
              'affine-normal',report(empirical-gauss),'actual-normal',report(threshold-gauss))
    if h in (1,2,4,12):
        for name,mask in [('top',top),('others',~top),('all',np.ones(len(T),bool))]:
            wt = mask*w/(mask@w)
            l,r = avg(x,4),avg(x[:,:,4:])
            def cv(p,q):
                return wt@(p*q)-(wt@p)*(wt@q)
            print(name,'m, s, raw',wt@T,cv((l+r)/2,T)/sqrt(cv(l,r)),wt@(T*(c>0)))
        complete = np.isfinite(x).all((1,2))
        u = x[complete].mean(1)
        mat = np.cov(u.T,aweights=w[complete],ddof=0)
        idx = np.arange(8)
        print('alternative split s',signal(x[:,:,np.r_[idx[::2],idx[1::2]]])[0],
              'all offdiag var', (mat.sum()-mat.trace())/56,
              'half var',cov(avg(x,4),avg(x[:,:,4:]))[0])
        print('one pair noise, independent by type')
        for j in range(2):
            def noise(y):
                return w @ np.nanvar(y[:,j,:,h-1],axis=1,ddof=1)
            print(noise(D),noise(a)+noise(b))
assert np.allclose([scores[h][0] for h in H],[5.75,6.42,6.71,7,7.1,7.14,7.29],atol=.006)
for h in H:
    print(h,'minus 4',report(scores[h]-scores[4]))
for r in [1,.5,.4,.3]:
    print(r,[round(gain(w@T,r*scores[h][0]),5) for h in H])
p = log(5.37/3.33)/log(4)
for target in [10,20]:
    n = 161588*(target/5.37)**(1/p)
    print(p,target,n,n*24.7)

norm = NormalDist()
for h,snr in zip(H,[10.17,4.37,2.82,2.09,1.43,1.13,.77]):
    r = sqrt(.0537*(3.2/(1+h/snr))**p)
    print('h,r,rs,loop',h,r,r*scores[h][0],scores[h][0]*.95**(h-1))
mu = 6.42*sqrt(.0537*(3.2/(1+2/4.37))**p)
scale = mu/norm.inv_cdf(.9)
def abs_quantile(q):
    lo,hi = 0,6.42
    for _ in range(60):
        x = (lo+hi)/2
        if norm.cdf((x-mu)/scale)-norm.cdf((-x-mu)/scale) < q:
            lo = x
        else:
            hi = x
    return 100*(hi/13)**2
print('share',mu,scale,[abs_quantile(q) for q in (.1,.5,.9)], norm.cdf((mu-13*sqrt(.02))/scale)+norm.cdf((-13*sqrt(.02)-mu)/scale))
factor = 2.473*.175*.8
for transfer in (1,.5,0):
    m = mu*factor*transfer
    sd = sqrt((factor*scale*transfer)**2+(.0125*100/1.96)**2)
    print('game',m,sd,m-1.28155*sd,m+1.28155*sd,norm.cdf(m/sd),norm.cdf((m-2)/sd))
for k in [1,8,17,37]:
    sd = .35*sqrt(.2*(13**2+53**2/k))
    n = ((1.645+.842)*sd/.2)**2
    print('kill',k,sd,n,(16.7+.2*k)*n)
se = sd/sqrt(929)
print('threshold and power',1.645*se,norm.cdf(.20/se-1.645))
assert .79 < norm.cdf(.20/se-1.645) < .81
