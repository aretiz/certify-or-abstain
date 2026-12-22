import sys, time, json; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.set_int_max_str_digits(0)
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from momentlp import ff_matrix

def W(phi, M, q):
    """worst-case E phi(T) over Pi_r(q), via the dual (r+1 variables); returns upper value."""
    r = M.shape[0]-1; qs = q**np.arange(r+1); A = (M/qs[:,None]).T
    for meth in ("highs-ds","highs-ipm","highs"):
        res = linprog(np.ones(r+1), A_ub=-A, b_ub=-phi, bounds=[(None,None)]*(r+1), method=meth)
        if res.status == 0: return res.fun
    raise RuntimeError("dual failed")

def ind(N, c1, c2):
    phi = np.zeros(N+1); phi[c1:c2+1] = 1.0; return phi

def best_interval(N, r, L, U, p0, alpha, M=None, c1range=None):
    M = ff_matrix(N, r) if M is None else M
    ok = lambda c1, c2: W(ind(N,c1,c2), M, L) <= alpha and W(ind(N,c1,c2), M, U) <= alpha
    best = (0.0, None)
    rng = range(int(L*N)+1, int(np.ceil(U*N))) if c1range is None else range(max(int(L*N)+1, c1range[0]), c1range[1]+1)
    for c1 in rng:
        if not ok(c1, c1): continue
        lo, hi = c1, int(np.ceil(U*N))
        while lo < hi:                       # largest c2 with ok(c1, c2)
            mid = (lo+hi+1)//2
            if ok(c1, mid): lo = mid
            else: hi = mid-1
        ret = binom.cdf(lo, N, p0) - binom.cdf(c1-1, N, p0)
        if ret > best[0]: best = (ret, (c1, lo))
    return best

def halfline_gate(N, r, L, U, p0, alpha, M=None):
    M = ff_matrix(N, r) if M is None else M
    x = np.arange(N+1)
    lo, hi = int(L*N), int(np.ceil(U*N))            # smallest c1 with W(1{T>=c1},L)<=alpha
    while lo < hi:
        mid = (lo+hi)//2
        if W((x>=mid).astype(float), M, L) <= alpha: hi = mid
        else: lo = mid+1
    c1 = lo
    lo, hi = int(L*N), int(np.ceil(U*N))            # largest c2 with W(1{T<=c2},U)<=alpha
    while lo < hi:
        mid = (lo+hi+1)//2
        if W((x<=mid).astype(float), M, U) <= alpha: lo = mid
        else: hi = mid-1
    c2 = lo
    ret = binom.cdf(c2, N, p0) - binom.cdf(c1-1, N, p0) if c2 >= c1 else 0.0
    return ret, (c1, c2)
