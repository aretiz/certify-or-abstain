import numpy as np, sys, time
from dual_embed import robust_lp
def Vb(N, r, L, U, p0, alpha):
    return robust_lp(N, [L, U], alpha=alpha, p0=p0, r=r, eps=1e-9)['V']
def smallest(r, L, U, p0, alpha, lo, hi, target=0.75):
    # assumes monotone in N (sample augmentation); verify neighbours afterwards
    while lo < hi:
        m = (lo + hi) // 2
        if Vb(m, r, L, U, p0, alpha) >= target: hi = m
        else: lo = m + 1
    return lo
if __name__ == "__main__":
    cases = {
      "r5": (5, 0.025, 0.075, 0.05, 0.01, 1000, 3000),
      "r4": (4, 0.025, 0.075, 0.05, 0.01, 1000, 3000),
      "r3": (3, 0.025, 0.075, 0.05, 0.01, 2000, 20000),
      "r2": (2, 0.025, 0.075, 0.05, 0.01, 2000, 20000),
    }
    for k in sys.argv[1:]:
        r, L, U, p0, a, lo, hi = cases[k]
        t = time.time()
        n = smallest(r, L, U, p0, a, lo, hi)
        print(f"{k}: smallest N with boundary-only V>=0.75 is {n}: V(N-1)={Vb(n-1,r,L,U,p0,a):.6f}, V(N)={Vb(n,r,L,U,p0,a):.6f}  [{time.time()-t:.0f}s]", flush=True)
