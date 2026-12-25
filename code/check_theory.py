"""Numerical checks of every formal statement (exhaustive on small instances, Monte Carlo + LP elsewhere)."""
import itertools, math, numpy as np; from scipy.optimize import linprog; from scipy.stats import binom, hypergeom; from capsim import breach, safe_pool
r = np.random.default_rng(0); ok = True
def chk(n, c): global ok; ok &= bool(c); print(("PASS " if c else "FAIL ")+n)
# P1 exact leverage of rules: inclusion probability of a top-ranked client, by enumeration
n, K = 8, 3
for d in range(K, n+1):            # power-of-d: uniform d-subset, then top K
    p = np.mean([0 in sorted(D)[:K] for D in itertools.combinations(range(n), d)]); chk(f"power-of-d leverage d/K (d={d})", abs(p*n/K-d/K) < 1e-12)
for m in range(K, n+1): p = np.mean([0 in D for D in itertools.combinations(range(m), K)]); chk(f"refine leverage N/m (m={m})", abs(p*n/K-n/m) < 1e-12)
# P2 E[B] <= lev*b*K/n for random selectors (random mixtures over subsets, every malicious set)
subs = list(itertools.combinations(range(7), 3)); worst = -9
for _ in range(400):
    w = r.dirichlet([.05]*len(subs)); pi = np.array([sum(q for q, s in zip(w, subs) if i in s) for i in range(7)]); lev = pi.max()*7/3
    for b in range(1, 7):
        for M in itertools.combinations(range(7), b): worst = max(worst, sum(q*len(set(s) & set(M)) for q, s in zip(w, subs))-lev*b*3/7)
chk("E[B] <= lev*b*K/N", worst < 1e-9)
# P3 leverage alone does not control the tail: block selector
N, K, b, f = 100, 10, 10, 4; q = .2; pi_top = q+(1-q)*0; lev = max(q, (1-q)*K/(N-K))*N/K; chk(f"block selector: leverage {lev:.2f} but breach {q} vs refine {hypergeom.sf(f, round(N/lev), b, K):.3f}", q > hypergeom.sf(f, round(N/lev), b, K))
# P4 optimality of refine-then-random: LP
for _ in range(200):
    N = int(r.integers(6, 30)); K = int(r.integers(2, N//2+1)); m = int(r.integers(K, N+1)); u = np.sort(r.random(N))[::-1]
    lp = -linprog(-u, A_eq=np.ones((1, N)), b_eq=[K], bounds=[(0, K/m)]*N, method="highs").fun
    if abs(lp-K*u[:m].mean()) > 1e-7: ok = False; print("FAIL LP", N, K, m)
chk("refine-then-random attains the LP optimum (200 random instances)", ok)
# P5 monotone in m, worst case is 'all malicious in the pool', Chernoff form valid
mono = all(breach(N, m+1, K, f, rho) <= breach(N, m, K, f, rho)+1e-12 for N, K, f in ((60, 20, 8), (150, 40, 17), (300, 40, 17)) for rho in (.05, .1, .2, .3) for m in range(K, N)); chk("breach non-increasing in pool size", mono)
chk("more malicious in pool is stochastically worse", all(hypergeom.sf(f, 90, b+1, 40) >= hypergeom.sf(f, 90, b, 40)-1e-12 for b in range(90) for f in range(40)))
D = lambda a, p: a*math.log(a/p)+(1-a)*math.log((1-a)/(1-p))
chk("Chernoff-KL upper bound", all(hypergeom.sf(f, m, b, 40) <= math.exp(-40*D((f+1)/40, b/m))+1e-12 for m in (60, 90, 150) for b in range(1, m) for f in (10, 17) if b/m < (f+1)/40))
# P6 Monte Carlo of the certificate including feasibility filter with lying vehicles
N, K, f, rho = 300, 40, 17, .1; nf = 200; m, c = safe_pool(N, nf, K, f, rho, 1e-2); T = 200000; b = r.binomial(N, rho, T); B = r.hypergeometric(np.minimum(b, m), m-np.minimum(b, m), K); p = (B > f).mean(); chk(f"certificate MC m={m} exact={breach(N,m,K,f,rho):.4f} mc={p:.4f}", abs(p-breach(N, m, K, f, rho)) < 1e-3)
# leverage budget x*
def xstar(K, f, d): 
    lo, hi = 0., 1.
    for _ in range(60): mid = (lo+hi)/2; lo, hi = (mid, hi) if binom.sf(f, K, mid) <= d else (lo, mid)
    return lo
for K, f in ((20, 8), (30, 12), (40, 17), (60, 26), (100, 45), (200, 92)): print("budget K=%d f=%d x*=%.3f" % (K, f, xstar(K, f, 1e-3)), [(N, round(rho*N/safe_pool(N, N, K, f, rho, 1e-3)[0], 3)) for N in (150, 300, 1000) for rho in (.1,) if N >= K])
print("ALL PASS" if ok else "SOME FAIL")
