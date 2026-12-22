"""
Exact certification under r-wise independence: moment linear programmes.

W_r(phi, q) = max_w  sum_x phi(x) w_x
              s.t.   w >= 0,  sum_x w_x (x)_s/(N)_s = q^s,  s = 0..r
Dual:        min_c  sum_s c_s q^s   s.t.  sum_s c_s (x)_s/(N)_s >= phi(x)  for all x.

Floating-point LPs (HiGHS) locate supports and dual polynomials; every reported
number is then re-derived in exact rational arithmetic.
"""
from fractions import Fraction as F
from math import comb
import numpy as np
from scipy.optimize import linprog

# ---------------------------------------------------------------- float layer
def ff_matrix(N, r):
    """rows s=0..r, cols x=0..N:  (x)_s/(N)_s  (float)."""
    x = np.arange(N + 1, dtype=float)
    M = np.ones((r + 1, N + 1))
    for s in range(1, r + 1):
        M[s] = M[s - 1] * (x - (s - 1)) / (N - (s - 1))
    return M

def primal(phi, M, q):
    """worst-case E[phi(T)] over L_r(q); returns value and law w (float)."""
    r = M.shape[0] - 1
    qs = q ** np.arange(r + 1)
    A = M / qs[:, None]                       # scale rows so RHS = 1
    res = linprog(-np.asarray(phi, float), A_eq=A, b_eq=np.ones(r + 1),
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return -res.fun, res.x

def dual(phi, M, q):
    """dual polynomial coefficients c (normalised basis): min sum c_s q^s."""
    r = M.shape[0] - 1
    qs = q ** np.arange(r + 1)
    # variables d_s = c_s q^s  (scaled);  constraint sum_s d_s M[s,x]/q^s >= phi(x)
    A = (M / qs[:, None]).T
    res = linprog(np.ones(r + 1), A_ub=-A, b_ub=-np.asarray(phi, float),
                  bounds=[(None, None)] * (r + 1), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x / qs                          # c_s

def binom_pmf(N, p):
    from scipy.stats import binom
    return binom.pmf(np.arange(N + 1), N, p)

# ---------------------------------------------------------------- exact layer
def ff_exact(x, s, N):
    num = 1; den = 1
    for i in range(s):
        num *= (x - i); den *= (N - i)
    return F(num, den)

def exact_law(w_float, N, r, q, tol=1e-12):
    """re-solve the moment system on the float support in exact arithmetic."""
    q = F(q)
    S = [int(x) for x in np.nonzero(w_float > tol)[0]]
    k = len(S)
    rows = [[ff_exact(x, s, N) for x in S] + [q ** s] for s in range(r + 1)]
    # Gaussian elimination on (r+1) x (k+1) augmented system
    A = [row[:] for row in rows]; m = len(A); piv = []
    rr = 0
    for c in range(k):
        p = next((i for i in range(rr, m) if A[i][c] != 0), None)
        if p is None: continue
        A[rr], A[p] = A[p], A[rr]
        inv = 1 / A[rr][c]
        A[rr] = [v * inv for v in A[rr]]
        for i in range(m):
            if i != rr and A[i][c] != 0:
                f = A[i][c]; A[i] = [a - f * b for a, b in zip(A[i], A[rr])]
        piv.append(c); rr += 1
        if rr == m: break
    for i in range(rr, m):
        if A[i][k] != 0:
            raise ValueError("inconsistent support")
    if len(piv) < k:
        raise ValueError("support not affinely independent")
    w = {S[c]: A[i][k] for i, c in enumerate(piv)}
    if any(v < 0 for v in w.values()):
        raise ValueError("negative weight in exact re-solve")
    # verify constraints
    for s in range(r + 1):
        assert sum(v * ff_exact(x, s, N) for x, v in w.items()) == q ** s
    return w

def rationalise(v, den=10**12):
    return F(int(round(v * den)), den)

def exact_dual_bound(phi_exact, c_float, N, r, q):
    """rationalise c, repair to dominate phi on the grid exactly, return (c, B(q))."""
    c = [rationalise(v, 10**15) for v in c_float]
    worst = F(0)
    for x in range(N + 1):
        pi = sum(c[s] * ff_exact(x, s, N) for s in range(r + 1))
        gap = phi_exact[x] - pi
        if gap > worst: worst = gap
    c[0] += worst
    q = F(q)
    return c, sum(c[s] * q ** s for s in range(r + 1))

def binom_exact(N, p):
    p = F(p)
    return [F(comb(N, x)) * p ** x * (1 - p) ** (N - x) for x in range(N + 1)]
