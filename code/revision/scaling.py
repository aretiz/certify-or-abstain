import sys, json, time; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from dual_embed import robust_lp
def V_rob(N, r, L, U, p0, a):
    return robust_lp(N, [L, U], alpha=a, p0=p0, r=r, eps=0.0)['V']
def V_iid(N, L, U, p0, a):
    # boundary program under independence: max b0.phi s.t. bL.phi<=a, bU.phi<=a
    t = np.arange(N+1); b0, bL, bU = binom.pmf(t,N,p0), binom.pmf(t,N,L), binom.pmf(t,N,U)
    res = linprog(-b0, A_ub=np.vstack([bL,bU]), b_ub=[a,a], bounds=(0,1), method="highs")
    return -res.fun
def nstar(f, rho, n0=50):
    lo, hi = n0, n0
    while f(hi) < rho: lo, hi = hi, int(hi*1.5)+1
    while hi - lo > 1:
        mid = (lo+hi)//2
        if f(mid) >= rho: hi = mid
        else: lo = mid
    return hi
settings = []
for a in (0.005, 0.01, 0.02, 0.05, 0.1): settings.append(("alpha", dict(L=0.025,U=0.075,p0=0.05,a=a,rho=0.75)))
settings += [("p0=0.2", dict(L=0.15,U=0.25,p0=0.2,a=0.01,rho=0.75)),
             ("asym", dict(L=0.03,U=0.08,p0=0.05,a=0.01,rho=0.75)),
             ("rho=0.5", dict(L=0.025,U=0.075,p0=0.05,a=0.01,rho=0.5)),
             ("rho=0.9", dict(L=0.025,U=0.075,p0=0.05,a=0.01,rho=0.9))]
out = []
for tag, s in settings:
    row = dict(tag=tag, **s)
    row["inf"] = nstar(lambda N: V_iid(N, s['L'], s['U'], s['p0'], s['a']), s['rho'])
    for r in (6, 5, 4, 3, 2):
        t0 = time.time()
        try: row[r] = nstar(lambda N: V_rob(N, r, s['L'], s['U'], s['p0'], s['a']), s['rho'], n0=row['inf'])
        except Exception as e: row[r] = f"fail: {e}"
        print(tag, s, "r", r, row[r], f"{time.time()-t0:.0f}s", flush=True)
    out.append(row); json.dump(out, open("scaling.json","w"), indent=1)
    print(row, flush=True)
