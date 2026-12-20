"""Run with OPENBLAS_NUM_THREADS=1 .venv/bin/python from repository root."""
from math import sqrt, log
from statistics import NormalDist
from pathlib import Path
import numpy as np

d = np.load(Path.home()/'.cache/porygon/reader/d.npz')
print(d.files)
top, t = d['top'], d['t'][:,2]
w = np.where(top, d['high']/top.sum(), d['others']/(~top).sum())
w /= w.sum()
groups = np.unique(d['seed'])
W = np.vstack([w, w*(groups[:,None]!=d['seed'])])
W /= W.sum(1,keepdims=True)
D = 100*(d['wa'][:,:2].astype(float)-d['wb'][:,:2])
def report(x):
    return np.round([x[0],sqrt(len(groups)-1)*x[1:].std()],5)
def cov(x,y):
    return W@(x*y)-(W@x)*(W@y)
def halves(x):
    return [np.nanmean(xx,2) for xx in np.split(x,2,axis=2)]
def mix(x):
    return [xx.mean(1) for xx in halves(x)]
def cross(x,y):
    return (cov(x[0],y[1])+cov(x[1],y[0]))/2

x1 = mix(D[...,0])
v1 = cross(x1,x1)
for h in [1,2,3,4,8,12]:
    y = D[...,h-1]
    l,r = halves(y)
    x = mix(y)
    z = np.mean(x,axis=0)
    v = cross(x,x)
    s = cov(t,z)/np.sqrt(v)
    noise = w@np.nanvar(y,axis=2,ddof=1).mean(1)
    gap = W@((l[:,0]-l[:,1])*(r[:,0]-r[:,1]))
    print('turn',h,'variance',report(v),'signal',report(s),'noise',noise,'type gap MSE',report(gap),'random rho',report((noise+gap/4)/v))
    c = cross(x1,x)
    print('residual after first',report(v-c**2/v1),'correlation',report(c/np.sqrt(v1*v)))
    if h==1:
        s1=s
    print('orthogonality defect',report(s1*s*c/np.sqrt(v1*v)-s1**2))
    std = (z-w@z)/sqrt(cov(z,z)[0])
    shape = lambda r,m=w@t: w@np.maximum(0,m+r*s[0]*std)
    a,b=0,1
    for _ in range(50):
        mid=(a+b)/2
        if shape(mid)<.5*shape(1):
            a=mid
        else:
            b=mid
    print('abs, zero margin, rare, half r², capture at .143',w@abs(std),shape(1,0),shape(1),b*b,shape(sqrt(.143))/shape(1))
    if h==2:
        abs2=w@abs(std)
    if h==1:
        def cap(u,ratio):
            return (w@np.maximum(0,ratio*std-u))/(w@np.maximum(0,std-u))
        start=sqrt(.054*(210637*.885/(161588/3.2))**.345)
        print('margin .47 capture',start,cap(.47,start))
        print('empirical half multiple', (b*b/.054)**(1/.345))
assert abs(s1[0]-5.75)<.01

for k in (10,24):
    j=8+2*k
    table=14*j*139*64+14*256*32+j*256*32+768*32+k*128*256+2*j*32
    aux=7*1025*256+2*k*897*256
    print('MAC',k,j,table,aux,(table+aux)/33933312)
for tau in [110,169]:
    ratio=326*18.6/(11*(1+16/10.17))
    print('terminal',tau, tau/5.75**2*ratio**(-.345),log(tau/5.75**2)/log(ratio))
for h,s,snr in zip([2,4,8],[6.42,7,7.14],[4.37,2.09,1.13]):
    print('label relative',h,(s/5.75)**2*((2+9*(2*h-1))*(1+16/snr)/(11*(1+16/10.17)))**(-.345))
print('ratio',40e6/2.57/(161588/3.2))
norm=NormalDist()
for p in (0,.1,.2,.345):
    r2=.054*(4e6/2.57/(161588/3.2))**p
    se=2*sqrt(r2*2.57)*(1-r2/2.57)/sqrt(80000)
    print('test',p,r2,se,norm.cdf((r2-.1)/se))
print('match n',[(2.8*sd/1.5)**2 for sd in [50*sqrt(2),50,100]])
print('rho iid',norm.cdf(.01/.0064),norm.cdf(.01/.009))
mu=6.42*sqrt(.0537*(3.2/(1+2/4.37))**.345)
sigma=mu/norm.inv_cdf(.9)
fac=2.473*.175*abs2
for x in [1,.5,0]:
    m=fac*mu*x
    sd=sqrt((fac*x*sigma)**2+(1.25/1.96)**2)
    print('forecast',m,m-1.28155*sd,m+1.28155*sd,norm.cdf(m/sd),norm.cdf((m-2)/sd))

# Test the builder's capture model with the referee's measured-shape proxy.
z1 = np.mean(x1,axis=0)
z1 = (z1-w@z1)/sqrt(cov(z1,z1)[0])
idx = np.argsort(z1)
zsorted = z1[idx]
def tail(y):
    return np.r_[np.cumsum(y[idx][::-1])[::-1],0]
sz, sw = tail(w*z1), tail(w)
def pos(u,r):
    i = np.searchsorted(zsorted,u/r)
    return r*sz[i]-u*sw[i]
def margin(rr, target):
    lo,hi = np.zeros_like(rr), rr*zsorted[-1]
    for _ in range(30):
        mid = (lo+hi)/2
        keep = pos(mid,rr)>target*pos(mid,1)
        lo = np.where(keep,mid,lo)
        hi = np.where(keep,hi,mid)
    return lo
# Check monotonicity around the fitted values, since tails can have kinks.
grid = np.linspace(0,4,4001)
vals = pos(grid,start)/pos(grid,1)
print('margin crossings',grid[:-1][np.diff(vals>.032)])
u0=margin(np.array(start),.032)
print('fit margin, smaller capture',u0,pos(u0,start*(40/239)**(.345/2))/pos(u0,1))
rng=np.random.default_rng(0)
n=50000
p=np.clip(rng.normal(.345,.10,n),.05,.60)
p[rng.random(n)<.15]=0
noise=np.exp(rng.uniform(log(1.57),log(10),n))
design=np.exp(rng.uniform(0,log(3),n))
base=.054*np.exp(rng.normal(0,.4,n))
def r_at(ne):
    return np.sqrt(np.minimum(.6,base*(ne/(161588/3.2))**p))
r0=r_at(210637*.885)
r1=r_at(40e6/design/(1+noise))
target=np.minimum(.032*np.exp(rng.normal(0,.4,n)),.9*r0)
u=margin(r0,target)
capture=pos(u,r1)/pos(u,1)
print('max margin fit residual',np.max(abs(pos(u,r0)/pos(u,1)-target)))
harm=rng.normal(-.2,.6,n)
parent=capture*rng.normal(8.3,.6,n)+harm
fp0=capture*np.maximum(0,rng.normal(5.56,1.83,n))
live=rng.triangular(0,.2,.6,n)*fp0+rng.normal(-.1,.5,n)
for name,y in [('capture',100*capture),('share13',100*r_at(40e6/design/2.57)**2*s1[0]**2/169),('share110',100*r_at(40e6/design/2.57)**2*s1[0]**2/110),('parent',parent),('FP',fp0+harm),('live',live)]:
    print(name,np.quantile(y,[.5,.1,.9]),(y>0).mean(),(y>=2).mean())
# Recompute rare share from round one for comparison.
def cdf(x):
    a=13*sqrt(x/100)
    return norm.cdf((a-mu)/sigma)-norm.cdf((-a-mu)/sigma)
for quant in [.5,.1,.9]:
    lo,hi=0,100*(6.42/13)**2
    for _ in range(40):
        mid=(lo+hi)/2
        if cdf(mid)<quant:
            lo=mid
        else:
            hi=mid
    print('rare share',quant,hi)
print('P >= 2',1-cdf(2))
print('active 10% normal delta SE',sqrt(10)*.00355658)
print('power at n=4356',norm.cdf(1.5*sqrt(4356)/(50*sqrt(2))-1.96)+norm.cdf(-1.5*sqrt(4356)/(50*sqrt(2))-1.96))
assert np.max(abs(pos(u,r0)/pos(u,1)-target))<1e-7
# A restricted sharing test. Average horizons 1 and 2 to estimate horizon 2.
startD,endD = D[...,0],D[...,1]
def avg_var(y):
    return W@np.nanvar(y,axis=2,ddof=1).mean(1)/2
delta=mix(endD-startD)
bias=W@(delta[0]*delta[1])/4
saving=avg_var(endD)-avg_var((startD+endD)/2)
print('squared bias, saving for one world per type, break-even worlds per type',report(bias),report(saving),report(saving/bias))
print('effects for 4,8,16',*[report(saving/k-bias) for k in (4,8,16)])
