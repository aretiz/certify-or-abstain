"""
Exact certificates for N*_r (smallest N at which a randomised count rule is valid
over the whole composite null {p<=L} U {p>=U} under r-wise independence and has
nominal i.i.d. retention >= target at p0).

LOWER certificate at N-1 (no valid rule reaches the target):
    exact null laws w_L in L_r(L), w_U in L_r(U) and multipliers lam >= 0 with
    alpha*(lam_L+lam_U) + sum_x (b0(x) - lam_L w_L(x) - lam_U w_U(x))_+  <  target.
    (Neyman-Pearson / LP weak duality.)  Together with sample augmentation this
    excludes every N <= N-1.
UPPER certificate at N (a valid rule reaches the target):
    a rational rule phi with exact retention >= target, and a cover of
    [0,L] U [U,1] by intervals I, each with a polynomial pi_I of degree <= r such that
    pi_I(x) >= phi(x) for x = 0..N (checked exactly) and
    B_I(q) = sum_s c_s q^s <= alpha on I (checked exactly by Bernstein coefficients).
"""
from fractions import Fraction as F
import sys as _s; _s.set_int_max_str_digits(0)
from math import comb, gcd
import numpy as np, json, time, sys
from scipy.optimize import linprog
from dual_embed import robust_lp
from momentlp import ff_matrix

HOPT = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)

# ------------------------------------------------------------------ exact helpers
def binom_exact_int(N, p):
    """exact Bin(N,p) pmf: integer numerators over the common denominator b^N."""
    a, b = p.numerator, p.denominator
    nums = []; c = 1
    pa = [1]
    for x in range(N): pa.append(pa[-1] * a)
    pb = [1]
    for x in range(N): pb.append(pb[-1] * (b - a))
    for x in range(N + 1):
        nums.append(c * pa[x] * pb[N - x])
        c = c * (N - x) // (x + 1)
    return nums, b ** N

def binom_exact(N, p):
    nums, den = binom_exact_int(N, p)
    return [F(v, den) for v in nums]

def falling(x, s):
    v = 1
    for i in range(s): v *= (x - i)
    return v

def poly_int_values(c, N, r):
    """exact values pi(x) = sum_s c_s (x)_s/(N)_s for x=0..N, as Fractions (vectorised in ints)."""
    D = 1
    for v in c: D = D * v.denominator // gcd(D, v.denominator)
    n = [int(v * D) for v in c]
    Nr = falling(N, r)
    R = [Nr // falling(N, s) for s in range(r + 1)]
    coef = [n[s] * R[s] for s in range(r + 1)]
    den = D * Nr
    vals = []
    for x in range(N + 1):
        tot = 0; f = 1
        for s in range(r + 1):
            tot += coef[s] * f
            f *= (x - s)
        vals.append(tot)
    return vals, den      # pi(x) = vals[x]/den

def bernstein_max(c, a, b):
    """upper bound on max_{q in [a,b]} sum_s c_s q^s (exact)."""
    r = len(c) - 1
    h = b - a
    # e_k = coefficient of t^k in sum_s c_s (a + h t)^s
    e = [F(0)] * (r + 1)
    for s, cs in enumerate(c):
        for k in range(s + 1):
            e[k] += cs * comb(s, k) * a ** (s - k) * h ** k
    beta = [sum(F(comb(j, k), comb(r, k)) * e[k] for k in range(j + 1)) for j in range(r + 1)]
    return max(beta)

# ------------------------------------------------------------------ lower certificate
def _solve_basis(w, N, r, q, S, B):
    rest = [x for x in S if x not in B]
    wr = {x: F(float(w[x])) for x in rest}
    rows = []
    for s in range(r + 1):
        rhs = q ** s - sum(v * F(falling(x, s), falling(N, s)) for x, v in wr.items())
        rows.append([F(falling(x, s), falling(N, s)) for x in B] + [rhs])
    A = [row[:] for row in rows]; k = len(B)
    for col in range(k):
        p = next((i for i in range(col, k) if A[i][col] != 0), None)
        if p is None: return None
        A[col], A[p] = A[p], A[col]
        inv = 1 / A[col][col]; A[col] = [v * inv for v in A[col]]
        for i in range(k):
            if i != col and A[i][col] != 0:
                f = A[i][col]; A[i] = [u - f * v for u, v in zip(A[i], A[col])]
    sol = {B[i]: A[i][k] for i in range(k)}
    if any(v < 0 for v in sol.values()): return None
    law = dict(wr); law.update(sol)
    return {x: v for x, v in law.items() if v != 0}

def exact_law(w, N, r, q):
    """exact law in L_r(q) close to the float count law w."""
    S = [int(x) for x in np.nonzero(w > 1e-13 * w.max())[0]]
    if len(S) <= r + 1:
        cands = [S]
    else:
        big = [x for x in S if w[x] > 1e-3 * w.max()]
        cands = []
        # spread-out bases among heavy atoms (well conditioned), then heaviest, then random
        for pool in (big, S):
            if len(pool) >= r + 1:
                idx = np.linspace(0, len(pool) - 1, r + 1).round().astype(int)
                cands.append(sorted(set(pool[i] for i in idx)))
        cands.append(sorted(sorted(S, key=lambda x: -w[x])[:r + 1]))
        rs = np.random.RandomState(0)
        for _ in range(60):
            cands.append(sorted(rs.choice(big if len(big) >= r + 1 else S, r + 1, replace=False).tolist()))
    for B in cands:
        if len(B) < min(r + 1, len(S)): continue
        law = _solve_basis(w, N, r, q, S, B)
        if law is not None:
            for s in range(r + 1):
                assert sum(v * F(falling(x, s), falling(N, s)) for x, v in law.items()) == q ** s
            return law
    raise ValueError("could not exactify law")

def lower_certificate(N, r, L, U, p0, alpha, target=F(3, 4), Q=None):
    Q = [L, U] if Q is None else Q
    o = robust_lp(N, [float(q) for q in Q], alpha=float(alpha), p0=float(p0), r=r, eps=0.0)
    lam = o['lam']; mu = o['mu']
    laws, lams, qused = [], [], []
    for k, q in enumerate(Q):
        if lam[k] <= 1e-7: continue          # inactive constraint: drop its law (bound grows by <= lam_k)
        w = mu[k] / lam[k]
        laws.append(exact_law(w, N, r, q)); lams.append(F(float(lam[k]))); qused.append(q)
    b0n, b0d = binom_exact_int(N, p0)
    S = set().union(*[set(l) for l in laws])
    bound = alpha * sum(lams) + 1 - F(sum(b0n[x] for x in S), b0d)
    for x in S:
        v = F(b0n[x], b0d) - sum(lm * l.get(x, 0) for lm, l in zip(lams, laws))
        if v > 0: bound += v
    return dict(N=N, r=r, bound=bound, ok=bound < target, lams=lams, laws=laws, qs=qused, V_float=o['V'])

# ------------------------------------------------------------------ upper certificate
def dual_poly(phi, M, q, r):
    qs = q ** np.arange(r + 1)
    A = (M / qs[:, None]).T
    res = linprog(np.ones(r + 1), A_ub=-A, b_ub=-phi, bounds=[(None, None)] * (r + 1),
                  method="highs", options=HOPT)
    if res.status != 0: return None
    return res.x / qs

def upper_certificate(N, r, L, U, p0, alpha, target=F(3, 4), kappa=2e-5, verbose=False,
                      qfloor=None, Q=None):
    t0 = time.time()
    Q = [L, U] if Q is None else Q
    o = robust_lp(N, [float(q) for q in Q], alpha=float(alpha) * (1 - kappa), p0=float(p0), r=r, eps=1e-9)
    phif = np.clip(o['phi'], 0, 1); phif[phif < 1e-12] = 0
    phi = [F(float(v)) for v in phif]
    b0n, b0d = binom_exact_int(N, p0)
    Dphi0 = 1
    for v in phi: Dphi0 = Dphi0 * v.denominator // gcd(Dphi0, v.denominator)
    ret = F(sum(int(p * Dphi0) * b for p, b in zip(phi, b0n) if p != 0), Dphi0 * b0d)
    if ret < target:
        return dict(ok=False, reason=f"retention {float(ret)} < target", phi_float=phif)
    M = ff_matrix(N, r)
    # exact phi on common denominator for fast comparison
    Dphi = 1
    for v in phi: Dphi = Dphi * v.denominator // gcd(Dphi, v.denominator)
    phin = [int(v * Dphi) for v in phi]
    pieces = []; failed = []
    def cert_piece(a, b, qrep):
        c = dual_poly(phif, M, float(qrep), r)
        if c is None: return None
        c = [F(float(v)) for v in c]
        vals, den = poly_int_values(c, N, r)
        # violation v = max_x phi(x) - pi(x)
        worst = F(0)
        for x in range(N + 1):
            if phin[x] == 0 and vals[x] >= 0: continue
            g = F(phin[x], Dphi) - F(vals[x], den)
            if g > worst: worst = g
        c[0] += worst
        bm = bernstein_max(c, a, b)
        return (c, bm) if bm <= alpha else None
    def cover(a, b, side, depth=0):
        qrep_list = [b, a] if side == "lo" else [a, b]
        for qrep in qrep_list:
            if qrep == 0 or qrep == 1: continue
            if qfloor is not None and float(qrep) < qfloor: continue
            res = cert_piece(a, b, qrep)
            if res is not None:
                pieces.append(dict(a=a, b=b, qrep=qrep, c=res[0], bmax=res[1])); return True
        if depth > 18:
            failed.append((a, b)); return False
        m = F(round(float((a + b) / 2) * 10**7), 10**7)
        if not (a < m < b): m = (a + b) / 2
        return cover(a, m, side, depth + 1) and cover(m, b, side, depth + 1)
    # first piece near q = 0: pi(x) = (x)_r/(x_lo)_r dominates phi (phi = 0 below x_lo, <= 1 above)
    # and gives B(q) = (N)_r q^r/(x_lo)_r  (a factorial-moment Markov bound).
    x_lo = min(x for x in range(N + 1) if phi[x] > 0)
    c0 = [F(0)] * r + [F(falling(N, r), falling(x_lo, r))]
    qs0 = F(0)
    for k in range(1, 2000):
        cand = F(k, 100000)
        if cand >= L or c0[r] * cand ** r > alpha: break
        qs0 = cand
    q_start = F(0)
    if qs0 > 0:
        pieces.append(dict(a=F(0), b=qs0, qrep=None, c=c0, bmax=c0[r] * qs0 ** r)); q_start = qs0
    # initial partition
    lo_pts = sorted(set([q_start] + [F(k, 1000) for k in range(1, 1000) if q_start < F(k, 1000) < L] + [L]))
    lo_pts = [p for i, p in enumerate(lo_pts) if i == 0 or i == len(lo_pts) - 1 or i % 2 == 0]
    hi_pts = sorted(set([U] + [U + F(k, 1000) for k in range(1, 60)] + [F(k, 100) for k in range(1, 101) if F(k, 100) > U + F(59, 1000)] ))
    ok = True
    for a, b in zip(lo_pts[:-1], lo_pts[1:]):
        if not cover(a, b, "lo"): ok = False; break
    if ok:
        for a, b in zip(hi_pts[:-1], hi_pts[1:]):
            if not cover(a, b, "hi"): ok = False; break
    if verbose: print(f"   upper cert N={N} r={r}: ok={ok} pieces={len(pieces)} retention={float(ret):.6f} ({time.time()-t0:.0f}s)")
    return dict(ok=ok, N=N, r=r, retention=ret, phi=phi, pieces=pieces, phi_float=phif, Q=Q, failed=failed)

def to_json(cert, path):
    def fr(v): return [v.numerator, v.denominator]
    out = {k: v for k, v in cert.items() if k in ("N", "r")}
    if "laws" in cert:
        out["bound"] = fr(cert["bound"]); out["lams"] = [fr(v) for v in cert["lams"]]
        out["qs"] = [fr(v) for v in cert["qs"]]
        out["laws"] = [{str(x): fr(v) for x, v in l.items()} for l in cert["laws"]]
    if "pieces" in cert:
        out["retention"] = fr(cert["retention"])
        out["phi"] = {str(x): fr(v) for x, v in enumerate(cert["phi"]) if v != 0}
        out["pieces"] = [dict(a=fr(p["a"]), b=fr(p["b"]), c=[fr(v) for v in p["c"]]) for p in cert["pieces"]]
    json.dump(out, open(path, "w"))

if __name__ == "__main__":
    L, U, p0, a = F(1, 40), F(3, 40), F(1, 20), F(1, 100)
    t = time.time()
    lc = lower_certificate(1517, 4, L, U, p0, a)
    print("lower N=1517 r=4:", lc['ok'], float(lc['bound']), f"supports {[sorted(l) for l in lc['laws']]}", f"{time.time()-t:.0f}s")
