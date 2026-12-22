"""Cluster-structured pairwise attacks for the NASA designs (exact).

Class C_2^exch(p; n, m): n independent clusters of m binary outcomes; within a cluster the law is
exchangeable with P(Y=1)=p and zero pairwise correlation, i.e. the cluster count K has
E K = m p and E K(K-1) = m(m-1) p^2.  Such a vector is pairwise independent, hence in L_2(p).
For each design (n, m) and each count t in the independence (TOST) gate we maximise, over all
vertices of the moment polytope (supports of size <= 3), the boundary tail
    P_L(T >= t)  and  P_U(T <= t),    T = K_1 + ... + K_n.
A vertex tail above alpha is an explicit law in the class under which the observed count has
robust p-value above alpha.  No vertex above alpha is recorded as unresolved.
"""
import sys, json, itertools, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from math import factorial, lcm
from scipy.stats import binom
from scipy.signal import fftconvolve

L, U, ALPHA = F(1, 40), F(3, 40), F(1, 100)

def vertices(m, p):
    pf = float(p); out = []
    b = [F(1), m * p, m * (m - 1) * p * p]
    for size in (1, 2, 3):
        for S in itertools.combinations(range(m + 1), size):
            A = np.array([[1.0] * size, list(map(float, S)), [k * (k - 1.0) for k in S]])
            bf = np.array([1.0, m * pf, m * (m - 1) * pf * pf])
            x, *_ = np.linalg.lstsq(A, bf, rcond=None)
            if np.abs(A @ x - bf).max() > 1e-9 or x.min() < -1e-12:
                continue
            # exact solve
            if size == 3:
                a_, b_, c_ = S
                M = [[F(1)] * 3, [F(a_), F(b_), F(c_)], [F(a_ * (a_ - 1)), F(b_ * (b_ - 1)), F(c_ * (c_ - 1))]]
                w = solve3(M, b)
            else:
                w = None
                # size 1/2: overdetermined, check exactly
                if size == 1:
                    k = S[0]; w = [F(1)] if (k == m * p and k * (k - 1) == b[2]) else None
                else:
                    a_, c_ = S
                    wc = (m * p - a_) / (c_ - a_); wa = 1 - wc
                    if wa * a_ * (a_ - 1) + wc * c_ * (c_ - 1) == b[2]:
                        w = [wa, wc]
            if w is None or min(w) < 0:
                continue
            out.append((S, w))
    return out

def solve3(M, b):
    # Cramer's rule in exact arithmetic
    def det(A):
        return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
    D = det(M)
    if D == 0:
        return None
    w = []
    for j in range(3):
        Mj = [row[:] for row in M]
        for i in range(3):
            Mj[i][j] = b[i]
        w.append(det(Mj) / D)
    return w

def conv_power(pmf, n):
    res = np.array([1.0]); base = pmf.copy()
    while n:
        if n & 1:
            res = fftconvolve(res, base) if len(res) * len(base) > 20000 else np.convolve(res, base)
        n >>= 1
        if n:
            base = fftconvolve(base, base) if len(base) ** 2 > 20000 else np.convolve(base, base)
    return np.clip(res, 0, None)

def exact_tail(S, w, n, t, side):
    """Exact P(T >= t) (side 'lower', null p=L) or P(T <= t) (side 'upper', null p=U)."""
    k = len(S); D = 1
    for x in w:
        D = lcm(D, x.denominator)
    num = [int(x * D) for x in w]
    fn = factorial(n); tot = 0
    for comp in _compositions(n, k):
        s = sum(c * v for c, v in zip(comp, S))
        if (side == 'lower' and s >= t) or (side == 'upper' and s <= t):
            term = fn
            for c in comp:
                term //= factorial(c)
            for c, a in zip(comp, num):
                term *= a ** c
            tot += term
    return F(tot, D ** n)

def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a

def _compositions(n, k):
    if k == 1:
        yield (n,); return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest

def iid_gate(N):
    t = np.arange(N + 1)
    ok = (binom.sf(t - 1, N, float(L)) <= float(ALPHA)) & (binom.cdf(t, N, float(U)) <= float(ALPHA))
    idx = np.nonzero(ok)[0]
    return (int(idx[0]), int(idx[-1])) if len(idx) else None

def design(n, m):
    N = n * m; gate = iid_gate(N)
    res = {'n': n, 'm': m, 'N': N, 'iid_gate': gate}
    best = {}
    for side, p in (('lower', L), ('upper', U)):
        V = vertices(m, p)
        tails = []
        for S, w in V:
            pmf = np.zeros(m + 1)
            for k, x in zip(S, w):
                pmf[k] = float(x)
            dist = conv_power(pmf, n)
            dist = np.concatenate([dist, np.zeros(N + 1 - len(dist))])[:N + 1]
            tail = np.cumsum(dist[::-1])[::-1] if side == 'lower' else np.cumsum(dist)
            tails.append(tail)
        T = np.array(tails)
        best[side] = (T.max(axis=0), T.argmax(axis=0), V)
        res['vertices_' + side] = len(V)
    c1, c2 = gate
    per_t = {}
    for t in range(c1, c2 + 1):
        vl = best['lower'][0][t]; vu = best['upper'][0][t]
        side = 'lower' if vl >= vu else 'upper'
        per_t[t] = (float(vl), float(vu), side)
    res['per_t'] = per_t
    res['best'] = best
    return res

if __name__ == '__main__':
    out = {}
    for name, n in (('MSL', 22), ('SMAP', 42)):
        for m in (30, 40, 50):
            t0 = time.time(); r = design(n, m)
            att = [t for t, (vl, vu, s) in r['per_t'].items() if max(vl, vu) > float(ALPHA) * (1 + 1e-9)]
            una = [t for t in r['per_t'] if t not in att]
            print(name, n, m, 'N', r['N'], 'gate', r['iid_gate'], 'vertices', r['vertices_lower'], r['vertices_upper'],
                  'attacked', (min(att), max(att)) if att else None, len(att), 'unresolved', (min(una), max(una)) if una else None, len(una),
                  '%.1fs' % (time.time() - t0), flush=True)
            out[f'{name}_m{m}'] = {'n': n, 'm': m, 'N': r['N'], 'iid_gate': r['iid_gate'],
                                   'per_t': {t: v for t, v in r['per_t'].items()}}
    json.dump(out, open('nasa_c2_float.json', 'w'), indent=1)
