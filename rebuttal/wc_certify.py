"""
Rebuttal extension: exact sample sizes when retention is required in the WORST CASE
over L_r(p0), instead of under the nominal independent model.

    N^wc_r = smallest N such that some count rule phi is valid over the composite null
             under r-wise independence AND  min_{w in Pi_r(p0)} sum_x phi(x) w(x) >= rho.

By LP duality (the mirror image of Proposition 1),
    min_{w in Pi_r(p0)} sum phi w  =  max { sum_s d_s p0^s : sum_s d_s (x)_s/(N)_s <= phi(x) for all x }.
So worst-case retention is certified by a polynomial lying BELOW phi, exactly as validity
is certified by polynomials lying above it. Lemma 1 (symmetrisation) and Theorem 1(c)
(sample augmentation) carry over unchanged, see README.md in this folder.

LOWER certificate at N-1: an exact law v in Pi_r(p0), exact null laws w_k in Pi_r(q_k)
and multipliers lam_k >= 0 with
    alpha * sum_k lam_k + sum_x ( v(x) - sum_k lam_k w_k(x) )_+  <  rho.
For any valid phi, worst-case retention <= sum phi v <= this bound.  (Same form as the
paper's lower certificate, with the binomial replaced by v.)

UPPER certificate at N: rule phi, interval cover of the null with dominating polynomials
(as in the paper), plus coefficients d of one polynomial with d(x) <= phi(x) for all x
and sum_s d_s p0^s >= rho.

This file imports the unchanged helpers of ../code and does not modify them.
"""
import os, sys, json, time
sys.set_int_max_str_digits(0)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

import numpy as np
from fractions import Fraction as F
from math import gcd
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import hstack, vstack, identity, csr_matrix

try:
    from momentlp import ff_matrix, binom_pmf, primal
    from certify import (exact_law, binom_exact_int, poly_int_values, bernstein_max,
                         dual_poly, falling)
except ModuleNotFoundError as e:
    sys.exit(f"Could not load the paper's code ({e}).\n"
             f"Put certify.py, dual_embed.py and momentlp.py from the supplementary code folder in:\n"
             f"  {os.path.normpath(os.path.join(HERE, '..', 'code'))}")

HOPT = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
CONTRACTS = {"baseline": (F(1, 40), F(3, 40), F(1, 20), F(1, 100)),
             "alpha05":  (F(1, 40), F(3, 40), F(1, 20), F(1, 20)),
             "narrow":   (F(3, 100), F(7, 100), F(1, 20), F(1, 100)),
             "wide":     (F(1, 50), F(2, 25), F(1, 20), F(1, 100))}
RHO = F(3, 4)


# ------------------------------------------------------------------ float LP
def robust_lp_wc(N, Q, alpha, p0, r, eps=1e-9):
    """max worst-case retention at p0 over rules valid at every q in Q (inner sups dualised).
    Variables: phi (N+1), d_q (r+1 per q, scaled d_{q,s} = c_s q^s), e (r+1, scaled e_s = c_s p0^s)."""
    Q = np.asarray(Q, float); nQ = len(Q); k = r + 1
    M = ff_matrix(N, r); N1 = N + 1
    nvar = N1 + nQ * k + k
    I = identity(N1, format="csr")
    rows, rhs = [], []
    for j, q in enumerate(Q):                       # phi(x) - pi_q(x) <= 0
        B = csr_matrix(-(M / (q ** np.arange(k))[:, None]).T)
        rows.append(hstack([I, csr_matrix((N1, j * k)), B,
                            csr_matrix((N1, (nQ - j - 1) * k + k))]))
        rhs.append(np.zeros(N1))
    E = csr_matrix((M / (p0 ** np.arange(k))[:, None]).T)
    rows.append(hstack([-I, csr_matrix((N1, nQ * k)), E]))   # ell(x) - phi(x) <= 0
    rhs.append(np.zeros(N1))
    for j in range(nQ):                             # sum_s d_{q,s} <= alpha
        row = np.zeros(nvar); row[N1 + j * k: N1 + (j + 1) * k] = 1
        rows.append(csr_matrix(row)); rhs.append(np.array([alpha]))
    A = vstack(rows, format="csr"); b = np.concatenate(rhs)
    c = np.zeros(nvar); c[:N1] = eps; c[N1 + nQ * k:] = -1.0
    bounds = [(0, 1)] * N1 + [(None, None)] * (nQ * k + k)
    bounds[0] = (0, alpha); bounds[N] = (0, alpha)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs", options=HOPT)
    if res.status != 0:
        raise RuntimeError(res.message)
    phi = res.x[:N1].copy()
    marg = -res.ineqlin.marginals
    mu = marg[:nQ * N1].reshape(nQ, N1)
    v = marg[nQ * N1:(nQ + 1) * N1]                 # least-favourable law at p0
    lam = marg[(nQ + 1) * N1:]
    V = float(res.x[N1 + nQ * k:].sum())
    return dict(phi=phi, V=V, mu=mu, v=v, lam=lam, M=M, Q=Q)


# ------------------------------------------------------------------ lower certificate
def lower_certificate_wc(N, r, L, U, p0, alpha, target=RHO):
    o = robust_lp_wc(N, [float(L), float(U)], float(alpha), float(p0), r, eps=0.0)
    laws, lams, qs = [], [], []
    for j, q in enumerate([L, U]):
        if o['lam'][j] <= 1e-7:
            continue
        laws.append(exact_law(o['mu'][j] / o['lam'][j], N, r, q))
        lams.append(F(float(o['lam'][j]))); qs.append(q)
    vf = np.clip(o['v'], 0, None); vf = vf / vf.sum()
    v = exact_law(vf, N, r, p0)
    S = set(v).union(*[set(w) for w in laws])
    bound = alpha * sum(lams)
    for x in S:
        t = v.get(x, F(0)) - sum(l * w.get(x, 0) for l, w in zip(lams, laws))
        if t > 0:
            bound += t
    return dict(N=N, r=r, bound=bound, ok=bound < target, lams=lams, laws=laws, qs=qs,
                v=v, V_float=o['V'])


# ------------------------------------------------------------------ full-null cutting plane
def _scan(phi, M, L, U, step=0.001):
    qs = np.unique(np.concatenate([[1e-5, 1e-4, 3e-4, 1e-3], np.arange(0.002, L, step), [L, U], np.arange(U + step, 0.6, step), np.arange(0.6, 0.999, 0.01), [0.999, 0.9999]]))
    vals = []
    for q in qs:
        try: vals.append(primal(phi, M, q)[0])
        except Exception: vals.append(np.nan)
    return qs, np.array(vals)

def cutting_plane_wc(N, r, L, U, p0, alpha, kappa, maxit=30):
    Lf, Uf = float(L), float(U)
    Q = [L, U]
    for _ in range(maxit):
        o = robust_lp_wc(N, [float(q) for q in Q], float(alpha) * (1 - kappa), float(p0), r)
        phi = np.clip(o['phi'], 0, 1)
        qs, vals = _scan(phi, o['M'], Lf, Uf)
        added = False
        for side in ("lo", "hi"):
            mask = (qs <= Lf) if side == "lo" else (qs >= Uf)
            vv = np.where(mask, vals, -1); j = int(np.nanargmax(vv))
            if vv[j] > float(alpha) * (1 + 1e-9):
                a, b = qs[max(j - 1, 0)], qs[min(j + 1, len(qs) - 1)]
                a, b = (a, min(b, Lf)) if side == "lo" else (max(a, Uf), b)
                f = lambda q: -primal(phi, o['M'], q)[0]
                qstar = minimize_scalar(f, bounds=(a, b), method="bounded",
                                        options=dict(xatol=1e-7)).x
                qr = F(round(qstar * 10**6), 10**6)
                if qr not in Q:
                    Q.append(qr); added = True
        if not added:
            return Q, o
    return Q, o


# ------------------------------------------------------------------ upper certificate
def under_poly(phif, phi_exact_num, D, N, r, p0):
    """exact d with d(x) <= phi(x) for all x; returns (d, sum_s d_s p0^s)."""
    M = ff_matrix(N, r); k = r + 1; p0f = float(p0)
    A = (M / (p0f ** np.arange(k))[:, None]).T
    res = linprog(-np.ones(k), A_ub=A, b_ub=phif, bounds=[(None, None)] * k,
                  method="highs", options=HOPT)
    if res.status != 0:
        return None, None
    d = [F(float(v)) for v in res.x / p0f ** np.arange(k)]
    vals, den = poly_int_values(d, N, r)
    excess = F(0)                                   # max_x ell(x) - phi(x)
    for x in range(N + 1):
        g = F(vals[x], den) - F(phi_exact_num[x], D)
        if g > excess:
            excess = g
    d[0] -= excess                                  # shift down: now ell <= phi everywhere
    return d, sum(d[s] * F(p0) ** s for s in range(k))

def cover_null(phif, phin, Dphi, N, r, L, U, alpha):
    """paper's interval cover, unchanged in logic (see certify.upper_certificate)."""
    M = ff_matrix(N, r); pieces = []; failed = []
    def piece(a, b, qrep):
        c = dual_poly(phif, M, float(qrep), r)
        if c is None: return None
        c = [F(float(v)) for v in c]
        vals, den = poly_int_values(c, N, r)
        worst = F(0)
        for x in range(N + 1):
            if phin[x] == 0 and vals[x] >= 0: continue
            g = F(phin[x], Dphi) - F(vals[x], den)
            if g > worst: worst = g
        c[0] += worst
        bm = bernstein_max(c, a, b)
        return (c, bm) if bm <= alpha else None
    def cover(a, b, side, depth=0):
        for qrep in ([b, a] if side == "lo" else [a, b]):
            if qrep in (0, 1): continue
            res = piece(a, b, qrep)
            if res is not None:
                pieces.append(dict(a=a, b=b, c=res[0], bmax=res[1])); return True
        if depth > 18:
            failed.append((a, b)); return False
        m = F(round(float((a + b) / 2) * 10**7), 10**7)
        if not (a < m < b): m = (a + b) / 2
        return cover(a, m, side, depth + 1) and cover(m, b, side, depth + 1)
    x_lo = min(x for x in range(N + 1) if phin[x] > 0)
    qs0 = F(0)
    c0 = [F(0)] * r + [F(falling(N, r), falling(x_lo, r))] if falling(x_lo, r) > 0 else None
    for kk in (range(1, 2000) if c0 is not None else []):
        cand = F(kk, 100000)
        if cand >= L or c0[r] * cand ** r > alpha: break
        qs0 = cand
    q_start = F(0)
    if qs0 > 0:
        pieces.append(dict(a=F(0), b=qs0, c=c0, bmax=c0[r] * qs0 ** r)); q_start = qs0
    lo_pts = sorted(set([q_start] + [F(k, 1000) for k in range(1, 1000) if q_start < F(k, 1000) < L] + [L]))
    lo_pts = [p for i, p in enumerate(lo_pts) if i in (0, len(lo_pts) - 1) or i % 2 == 0]
    hi_pts = sorted(set([U] + [U + F(k, 1000) for k in range(1, 60)]
                        + [F(k, 100) for k in range(1, 101) if F(k, 100) > U + F(59, 1000)]))
    for a, b in zip(lo_pts[:-1], lo_pts[1:]):
        if not cover(a, b, "lo"): return False, pieces, failed
    for a, b in zip(hi_pts[:-1], hi_pts[1:]):
        if not cover(a, b, "hi"): return False, pieces, failed
    return True, pieces, failed

def upper_certificate_wc(N, r, L, U, p0, alpha, target=RHO):
    for kappa in (2e-5, 2e-6, 4e-7):
        Q, o = cutting_plane_wc(N, r, L, U, p0, alpha, kappa)
        phif = np.clip(o['phi'], 0, 1); phif[phif < 1e-12] = 0
        phi = [F(float(v)) for v in phif]
        D = 1
        for v in phi: D = D * v.denominator // gcd(D, v.denominator)
        phin = [int(v * D) for v in phi]
        d, wc = under_poly(phif, phin, D, N, r, p0)
        if d is None or wc < target:
            continue
        ok, pieces, failed = cover_null(phif, phin, D, N, r, L, U, alpha)
        if ok:
            b0n, b0d = binom_exact_int(N, p0)
            nom = F(sum(pn * b for pn, b in zip(phin, b0n) if pn), D * b0d)
            return dict(ok=True, N=N, r=r, phi=phi, pieces=pieces, d=d, wc_retention=wc,
                        nominal_retention=nom, interior=[q for q in Q if q not in (L, U)])
    return dict(ok=False, N=N, r=r)


# ------------------------------------------------------------------ io and driver
def _fr(v): return [v.numerator, v.denominator]

def save(cert, path, contract):
    out = dict(contract=contract, N=cert["N"], r=cert["r"], kind="worst_case_retention")
    if "laws" in cert:
        out.update(type="lower", bound=_fr(cert["bound"]), lams=[_fr(v) for v in cert["lams"]],
                   qs=[_fr(v) for v in cert["qs"]],
                   laws=[{str(x): _fr(v) for x, v in w.items()} for w in cert["laws"]],
                   v={str(x): _fr(val) for x, val in cert["v"].items()})
    else:
        out.update(type="upper", wc_retention=_fr(cert["wc_retention"]),
                   nominal_retention=_fr(cert["nominal_retention"]),
                   phi={str(x): _fr(v) for x, v in enumerate(cert["phi"]) if v != 0},
                   d=[_fr(v) for v in cert["d"]],
                   pieces=[dict(a=_fr(p["a"]), b=_fr(p["b"]), c=[_fr(v) for v in p["c"]])
                           for p in cert["pieces"]])
    with open(path, "w") as f:
        json.dump(out, f)

def boundary_value(N, r, L, U, p0, alpha):
    return robust_lp_wc(N, [float(L), float(U)], float(alpha), float(p0), r)['V']

def find_N(r, L, U, p0, alpha, lo, hi):
    while lo < hi:
        m = (lo + hi) // 2
        if boundary_value(m, r, L, U, p0, alpha) >= float(RHO): hi = m
        else: lo = m + 1
    return lo

if __name__ == "__main__":
    # usage: python3 wc_certify.py baseline 4 1000 4000
    name, r, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    L, U, p0, a = CONTRACTS[name]
    os.makedirs(os.path.join(HERE, "certs"), exist_ok=True)
    t = time.time()
    N = find_N(r, L, U, p0, a, lo, hi)
    print(f"{name} r={r}: boundary program gives N={N} [{time.time()-t:.0f}s]", flush=True)
    lc = lower_certificate_wc(N - 1, r, L, U, p0, a)
    print(f"  LOWER N={N-1} ok={lc['ok']} bound={float(lc['bound']):.8f}", flush=True)
    if lc['ok']:
        save(lc, os.path.join(HERE, "certs", f"{name}_r{r}_wc_lower_N{N-1}.json"), name)
    for NN in (N, N + 1, N + 2, N + 3):
        uc = upper_certificate_wc(NN, r, L, U, p0, a)
        if uc['ok']:
            print(f"  UPPER N={NN} ok=True wc_retention={float(uc['wc_retention']):.7f} "
                  f"nominal={float(uc['nominal_retention']):.7f} pieces={len(uc['pieces'])} "
                  f"interior={[float(q) for q in uc['interior']]}", flush=True)
            save(uc, os.path.join(HERE, "certs", f"{name}_r{r}_wc_upper_N{NN}.json"), name)
            break
        print(f"  UPPER N={NN} failed", flush=True)
    print(f"== {name} r={r} done in {time.time()-t:.0f}s", flush=True)
