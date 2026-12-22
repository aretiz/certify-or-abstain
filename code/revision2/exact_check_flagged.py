#!/usr/bin/env python3
"""Exact check of sample sizes flagged by the deterministic scan at any order (Appendix E).

    python3 code/revision2/exact_check_flagged.py 3 11927 11928
    python3 code/revision2/exact_check_flagged.py 5 1977 1978

For each N: (1) solve det_milp.best_det(N, r), the mixed-integer program over all 0/1 rules
valid at L and U, with a 600 s limit; (2) find the worst case laws in Pi_r(L) and Pi_r(U) for the returned
rule and re-solve it in exact rational arithmetic (certify.exact_law); (3) because every rule
that accepts a count t carries at least that law's mass w(t) at U, each support count with
w(t) > alpha must be rejected by every valid rule, so (4) re-solve the program with those
counts forced to zero. If that optimum is below 0.75, no deterministic rule reaches the target
at this N. Floating point except step (2), which is exact.
"""
import os, sys, json, time
import numpy as np
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import det_milp
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.stats import binom
from momentlp import ff_matrix, primal
from certify import exact_law

L, U, P0, AL = 0.025, 0.075, 0.05, 0.01
LU = {"L": F(1, 40), "U": F(3, 40)}

def best_det_fixed(N, r, zero=(), tol=1e-13, time_limit=600):
    """det_milp.best_det with the listed counts forced to zero."""
    t = np.arange(N + 1); b = binom.pmf(t, N, P0)
    act = np.nonzero(b > tol)[0]; nb = len(act)
    rows, lbs, ubs = [], [], []
    nvar = nb + 2 * (r + 1)
    for k, q in enumerate((L, U)):
        m = N * q; sc = np.sqrt(N * q * (1 - q)); z = (t - m) / sc
        pm = binom.pmf(t, N, q); e = np.array([np.sum(pm * z ** j) for j in range(r + 1)])
        off = nb + k * (r + 1)
        Z = np.vstack([z ** j for j in range(r + 1)]).T
        rs = np.maximum(1.0, np.abs(z) ** r)
        A = np.zeros((N + 1, nvar)); A[:, off:off + r + 1] = Z / rs[:, None]
        A[act, np.arange(nb)] -= 1.0 / rs[act]
        rows.append(A); lbs.append(np.zeros(N + 1)); ubs.append(np.full(N + 1, np.inf))
        E = np.zeros((1, nvar)); E[0, off:off + r + 1] = e
        rows.append(E); lbs.append([-np.inf]); ubs.append([AL])
    A = np.vstack(rows); lb = np.concatenate(lbs); ub = np.concatenate(ubs)
    c = np.zeros(nvar); c[:nb] = -b[act]
    integ = np.zeros(nvar); integ[:nb] = 1
    lo = np.r_[np.zeros(nb), -np.inf * np.ones(2 * (r + 1))]
    hi = np.r_[np.ones(nb), np.inf * np.ones(2 * (r + 1))]
    pos = {int(x): i for i, x in enumerate(act)}
    for x in zero:
        if x in pos: hi[pos[x]] = 0.0
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=Bounds(lo, hi),
               options=dict(mip_rel_gap=1e-9, time_limit=time_limit))
    phi = np.zeros(N + 1); phi[act] = np.round(res.x[:nb]) if res.x is not None else 0
    return (-res.fun if res.x is not None else None), res.status, phi

def runs(phi):
    a = np.nonzero(phi)[0]
    if not len(a): return []
    cuts = np.nonzero(np.diff(a) > 1)[0] + 1
    return [[int(s[0]), int(s[-1])] for s in np.split(a, cuts)]

def exact_worst(phi, N, r, side):
    M = ff_matrix(N, r)
    val, w = primal(phi, M, float(LU[side]))
    law = exact_law(w, N, r, LU[side])
    size = sum(v for x, v in law.items() if phi[x] > 0.5)
    return val, law, size

out = {}
ORDER = int(sys.argv[1])
for N in [int(a) for a in sys.argv[2:]]:
    r = ORDER; rec = {}
    t0 = time.time()
    v, st, phi = best_det_fixed(N, r)
    rec["milp"] = dict(retention=v, status=int(st), accept=runs(phi), seconds=round(time.time() - t0, 1))
    forced = set()
    for side in ("L", "U"):
        val, law, size = exact_worst(phi, N, r, side)
        bad = sorted(x for x, p in law.items() if p > F(1, 100) and phi[x] > 0.5)
        forced.update(bad)
        rec[side] = dict(lp_size=val, exact_size=float(size), exceeds_alpha=bool(size > F(1, 100)),
                         support=sorted(law), mass_of_accepted_support={str(x): float(p) for x, p in law.items() if phi[x] > 0.5},
                         counts_every_valid_rule_must_reject=bad)
    t0 = time.time()
    v2, st2, phi2 = best_det_fixed(N, r, zero=sorted(forced))
    rec["refit"] = dict(forced_zero=sorted(forced), retention=v2, status=int(st2), accept=runs(phi2),
                        seconds=round(time.time() - t0, 1))
    out[N] = rec
    print(json.dumps({N: rec}, indent=1), flush=True)
json.dump(out, open(os.path.join(HERE, f"exact_check_r{ORDER}.json"), "w"), indent=1)
