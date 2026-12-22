import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from math import comb
from scipy.optimize import linprog
from scipy.stats import binom
from certify import exact_law

def stirling2(n):
    S = [[0]*(n+1) for _ in range(n+1)]; S[0][0] = 1
    for i in range(1, n+1):
        for k in range(1, i+1): S[i][k] = k*S[i-1][k] + S[i-1][k-1]
    return S

def W_bounds(phi, N, r, q, maxit=80, cert=False):
    """Exact bounds on W_r(phi,q) = sup over Pi_r(q) of E phi(T), phi 0/1 numpy array.
    Dual in the centred basis z=(t-m)/sc; cutting planes with exact violation checks."""
    qf = float(q); m = int(round(N*qf)); sc = max(1, int(round(np.sqrt(N*qf*(1-qf)))))
    t_all = np.arange(N+1); z_all = (t_all - m)/sc
    pmf = binom.pmf(t_all, N, qf)
    e = np.array([np.sum(pmf * z_all**j) for j in range(r+1)])
    edges = set(int(v) for v in np.nonzero(np.diff(phi))[0]); edges |= {v+1 for v in edges}
    S = set(int(v) for v in np.clip(np.round(np.linspace(m-10*sc, m+10*sc, 8*r+8)), 0, N)) | edges | {0}
    St2 = stirling2(r)
    EtK = [sum(St2[k][s]*F(1) for s in range(0)) for k in range(r+1)]
    # exact raw moments of Bin(N,q): E T^k = sum_s S2(k,s) (N)_s q^s
    ff = [F(1)]
    for s in range(1, r+1): ff.append(ff[-1]*(N-s+1)*q)
    ET = [sum(St2[k][s]*ff[s] for s in range(k+1)) for k in range(r+1)]
    best = None; bestS = None
    for it in range(maxit):
        Sl = np.array(sorted(S)); A = np.vstack([((Sl-m)/sc)**j for j in range(r+1)]).T
        rs = np.maximum(1.0, np.abs((Sl-m)/sc)**r)            # row scaling keeps coefficients O(1)
        res = linprog(e, A_ub=-A/rs[:,None], b_ub=-phi[Sl]/rs, bounds=[(None,None)]*(r+1), method="highs")
        if res.status != 0: break
        a = [F(float(v)) for v in res.x]
        # power-basis coefficients in t: pi(t) = sum_j a_j ((t-m)/sc)^j
        b = [F(0)]*(r+1)
        for j, aj in enumerate(a):
            if aj == 0: continue
            for k in range(j+1):
                b[k] += aj * comb(j, k) * F(-m)**(j-k) / F(sc)**j
        # exact evaluation at all integers via common denominator
        D = 1
        from math import gcd
        for bk in b: D = D*bk.denominator//gcd(D, bk.denominator)
        B = [int(bk*D) for bk in b]
        vmax, xmax, viol = None, None, []
        for x in range(N+1):
            v = 0
            for k in range(r, -1, -1): v = v*x + B[k]
            g = F(int(phi[x])*D - v, D)
            viol.append((g, x))
        vmax = max(viol)[0]
        up = sum(b[k]*ET[k] for k in range(r+1)) + max(F(0), vmax)
        if best is None or up < best:
            best, bestS = up, sorted(S)
            bestb = list(b); bestb[0] += max(F(0), vmax)
        if vmax <= F(1, 10**14): break
        new = {x for g, x in sorted(viol, reverse=True)[:4] if g > 0} - S
        if not new: break
        S |= new
    lo = None; law = None
    try:
        Sl = np.array(bestS); A = np.vstack([((Sl-m)/sc)**j for j in range(r+1)])
        # primal on S: max sum phi w s.t. sum_t w_t z_t^j = e_j
        res2 = linprog(-phi[Sl], A_eq=A, b_eq=e, bounds=(0,None), method="highs")
        w = np.zeros(N+1); w[Sl] = res2.x
        law = exact_law(w, N, r, q); lo = sum(F(int(phi[x]))*p for x, p in law.items())
    except Exception: law = None
    if cert: return lo, best, bestb, law
    return lo, best
