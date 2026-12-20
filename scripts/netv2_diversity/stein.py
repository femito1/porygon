# Error rates of the stage 1 rule when the run-to-run spread is NOT known beforehand (Stein 1945, two stages).
# Every seed gives one number, L_j = [(H - O) vs G9s + (S - O) vs P4] / 2. The first n0 values give its spread s; s alone fixes n; the mean of n values decides.
# No equal-variance or correlation assumption: only that L_j is about normal. Run score on a judge = run luck of size sd, shared between the two judges with
# correlation rho; `odd` makes the luck of the two changed arms that many times larger than the control's.
import numpy as np
TA={3:2.353,4:2.132,5:2.015}; TB={3:.978,4:.941,5:.920}; DELTA=1.
def trial(rng,gain,sd,rho,n0,cap,odd=1.):
    def L(n):
        z=sd*(np.sqrt(rho)*rng.normal(size=(n,3,1))+np.sqrt(1-rho)*rng.normal(size=(n,3,2))); z[:,1:]*=odd  # seed, arm O/H/S, judge human/scratch
        return gain+(z[:,1,1]-z[:,0,1]+z[:,2,0]-z[:,0,0])/2
    x=L(n0); s=x.std(ddof=1); n=min(cap,max(n0,int(np.ceil(((TA[n0-1]+TB[n0-1])*s/DELTA)**2))))
    m=np.concatenate([x,L(n-n0)]).mean(); h=TA[n0-1]*s/np.sqrt(n)
    return n,('YES' if m-h>0 else 'NO' if m+h<DELTA else 'OPEN')
if __name__=='__main__':
    N=20000
    for n0 in (4,5,6):
        print(f'n0 = {n0}, at most 16 seeds\nsd   rho odd gain | YES   NO    OPEN  | seeds: mean, median, 90th percentile, share at the cap')
        for sd,odd in ((.3,1.),(.47,1.),(.7,1.),(1.03,1.),(.47,2.)):
            for rho in (0.,1.):
                for gain in (0.,1.,2.):
                    rng=np.random.default_rng(1); R=[trial(rng,gain,sd,rho,n0,16,odd) for _ in range(N)]; v=[r[1] for r in R]; ns=np.array([r[0] for r in R])
                    print(f'{sd:.2f} {rho:.0f}   {odd:.0f}   {gain:.0f}    | '+' '.join('%.3f'%(v.count(k)/N) for k in('YES','NO','OPEN')),f'| {ns.mean():.1f} {int(np.median(ns))} {int(np.quantile(ns,.9))} {(ns==16).mean():.2f}')
