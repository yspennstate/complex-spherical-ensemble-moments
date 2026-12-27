"""Finite-size checks of the complex spherical formulas, deterministic.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B sphere_check.py
"""
import math
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.special import gammaln, digamma, betainc
import scipy

mp.mp.dps = 55
print("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B sphere_check.py")
print("seed none (deterministic), dps",mp.mp.dps,"mpmath",mp.__version__,"numpy",np.__version__,"scipy",scipy.__version__)

# Verify the inverse representation by subtracting H(0) and integrating
# each remaining monomial. This permits negative real parts without
# integrating separately divergent terms.
errors = []
for n in [1,2,3,8,20]:
    N = n-1
    for x,y in [(0,0),(0,1),(1j,-1j),(.7+1j,-.4j),(1.2,2.3)]:
        x,y = mp.mpc(x),mp.mpc(y)
        a = 1/mp.sqrt((1+abs(x)**2)*(1+abs(y)**2))
        b = a*x.conjugate()*y
        for s in map(mp.mpc,[0,1,-.99,.75j,-.6+1.3j,3.5-.2j]):
            pref = mp.gamma(n+1+s)/mp.gamma(n+1)
            exact = pref*sum(mp.binomial(N,j)*a**(N-j)*b**j*mp.gamma(j+1)
                             /mp.gamma(j+1+s) for j in range(n))
            # Joining the two split integrals retains the H(0) term.
            sub = (a+b)**N + sum(mp.binomial(N,j)*(a+b)**(N-j)*(-b)**j*s/(s+j)
                                  for j in range(1,n))
            inv = pref*sub/mp.gamma(1+s)
            errors.append(abs(inv-exact)/(1+abs(exact)))
print("inverse n=1,2,3,8,20 x,y=5 pairs s=0,1,-.99,.75i,-.6+1.3i,3.5-.2i cases",
      len(errors),"max scaled error",mp.nstr(max(errors),6))
assert max(errors)<mp.mpf("1e-42")

# Exact antipodal interaction from the integral of u^s (1-u)^t.
s,t = mp.mpc(-.87,.5), mp.mpc(.6,-1.2)
print("antipodal s=-.87+.5i t=.6-1.2i: n, abs(interaction / exp(-s*t) - 1)")
for n in [1,2,3,10,100,1000,10000]:
    q = n*(mp.loggamma(n+1+s)+mp.loggamma(n+1+t)-mp.loggamma(n+1+s+t)-mp.loggamma(n+1))
    err = abs(mp.exp(q+s*t)-1)
    print(n,mp.nstr(err,9))
assert err<mp.mpf(".001")

# Exact polynomial moments at three non-antipodal points, s_i=1.
# The Gram matrix uses coefficients of prod(z-p_i) in the monomial basis.
pts = [0, .5j, 1.2-.4j]
L = [1+abs(p)**2 for p in pts]
coef = np.polynomial.polynomial.polyfromroots(pts)
k = len(pts)
lim = sum(-1-math.log(abs(pts[i]-pts[j])**2/(L[i]*L[j]))
          for i in range(k) for j in range(i))
print("three points 0,i/2,1.2-.4i exponents s=1,1,1")
print("n log(det ratio) limiting log ratio error")
for n in (1,2,3,8,32,64,128,256,512):
    if Path("STOP").exists():
        raise SystemExit("STOP")
    N = n-1
    j = np.arange(n)
    lb = gammaln(n)-gammaln(j+1)-gammaln(n-j)
    # Matrix of multiplication from degree N to degree N+k.
    C = np.zeros((n+k,n),dtype=complex)
    for i,ci in enumerate(coef):
        row = j+i
        lc = gammaln(n+k)-gammaln(row+1)-gammaln(n+k-row)
        C[row,j] = ci*np.sqrt(n/(n+k)/np.prod(L))*np.exp((lb-lc)/2)
    gram = C.conj().T@C
    phase,logdet = np.linalg.slogdet(gram)
    assert abs(phase-1)<1.e-8
    ratio = logdet-k*(gammaln(n+1)-n*math.log(n+1))
    print(n,*[format(v,".10g") for v in (ratio,lim,ratio-lim)])
assert abs(ratio-lim)<.02

# Radial beta covariance. Split log max(R(1-u),(1-R)u) at u=R.
# Integrate its two pieces against a beta(a,b) law using parameter
# derivatives of the incomplete beta integral with one shape held fixed.
def phi(a,b,R):
    step=2.e-5
    prob=betainc(a,b,R)
    dlb=(betainc(a,b+step,R)-betainc(a,b-step,R))/(2*step)
    dla=(betainc(a+step,b,R)-betainc(a-step,b,R))/(2*step)
    return (prob*(np.log(R)+digamma(b)-digamma(a+b))+dlb
            +(1-prob)*(np.log1p(-R)+digamma(a)-digamma(a+b))-dla)

print("beta covariance via centered parameter differences steps 2e-5,2e-3")
print("squared distance R, n, covariance, -1-log R")
for R in (.2,.5,.9):
    for n in (1,2,4,16,64,256):
        a = np.arange(1,n+1,dtype=float)
        b = n+1-a
        h = .002
        cov = np.sum(phi(a+h,b,R)-phi(a-h,b,R))/(2*h)
        target = -1-math.log(R)
        print(R,n,format(cov,".8g"),format(target,".8g"))
    assert abs(cov-target)<.012
print("All deterministic checks passed.")
