#!/usr/bin/env python3
"""Order-five deterministic half-line gates recomputed with an accurate worst-case error.

    python3 code/revision2/order5_gates.py              # all four contracts

The original gate search (code/revision/det.py, function W) evaluates the worst case error
through a floating-point dual linear program. At order five that dual overstates the error at L
by about 30% (for example 0.011464 against the exact 0.008754 for T >= 75 at N = 1977), so the
gates it found are valid but not minimal. Here the worst case error of each half-line is taken
from the primal linear program (momentlp.primal), the smallest N below the previously reported
gate whose half-line gate reaches retention 0.75 is located, and that gate is certified in exact
rational arithmetic: a repaired dual polynomial bounds each half-line error from above and an
exact law in the moment polytope attains the bound from below. Order four is unaffected (the
float dual agrees with exact arithmetic there).
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
import numpy as np
from fractions import Fraction as F
from scipy.stats import binom
from multiprocessing import Pool
from momentlp import ff_matrix, primal, dual
from certify import poly_int_values, dual_poly, exact_law

R = 5
CONTRACTS = {  # name: (L, U, alpha, randomised N*_5, previously reported gate N)
    "baseline": (F(1, 40), F(3, 40), F(1, 100), 1498, 1993),
    "alpha05":  (F(1, 40), F(3, 40), F(1, 20), 768, 1002),
    "narrow":   (F(3, 100), F(7, 100), F(1, 100), 2277, 2996),
    "wide":     (F(1, 50), F(2, 25), F(1, 100), 1078, 1437),
}
P0, RHO = 0.05, 0.75

def W(phi, M, q):
    return primal(phi, M, float(q))[0]

def gate(N, L, U, a):
    M = ff_matrix(N, R); x = np.arange(N + 1)
    lo, hi = int(float(L) * N), int(np.ceil(float(U) * N))
    while lo < hi:                       # smallest c1 with W(1{T >= c1}, L) <= alpha
        mid = (lo + hi) // 2
        if W((x >= mid).astype(float), M, L) <= float(a): hi = mid
        else: lo = mid + 1
    c1 = lo
    lo, hi = int(float(L) * N), int(np.ceil(float(U) * N))
    while lo < hi:                       # largest c2 with W(1{T <= c2}, U) <= alpha
        mid = (lo + hi + 1) // 2
        if W((x <= mid).astype(float), M, U) <= float(a): lo = mid
        else: hi = mid - 1
    c2 = lo
    ret = float(binom.cdf(c2, N, P0) - binom.cdf(c1 - 1, N, P0)) if c1 <= c2 else 0.0
    return c1, c2, ret

def exact_bounds(phi, N, q):
    """exact upper bound (repaired dual polynomial) and exact lower bound (exact law)."""
    M = ff_matrix(N, R); best = None
    for fn in (lambda: dual(phi, M, float(q)), lambda: dual_poly(phi, M, float(q), R)):
        try: c = fn()
        except Exception: continue
        if c is None: continue
        c = [F(float(v)) for v in c]; vals, den = poly_int_values(c, N, R)
        c[0] += max(max(F(int(phi[t])) - F(vals[t], den) for t in range(N + 1)), F(0))
        b = sum(c[s] * q ** s for s in range(R + 1)); best = b if best is None or b < best else best
    v, w = primal(phi, M, float(q)); law = exact_law(w, N, R, q)
    lo = sum(p for t, p in law.items() if phi[t] > 0.5)
    return best, lo

def job(args):
    name, N = args
    L, U, a, _, _ = CONTRACTS[name]
    c1, c2, ret = gate(N, L, U, a)
    return name, N, c1, c2, ret

if __name__ == "__main__":
    names = sys.argv[1:] or list(CONTRACTS)
    out = {}
    tasks = []
    for name in names:
        L, U, a, nstar, old = CONTRACTS[name]
        tasks += [(name, N) for N in range(max(nstar, int(0.93 * old)), old)]
    t0 = time.time()
    with Pool(os.cpu_count() or 2) as pool:
        res = pool.map(job, tasks, chunksize=4)
    for name in names:
        L, U, a, nstar, old = CONTRACTS[name]
        rows = sorted((N, c1, c2, ret) for nm, N, c1, c2, ret in res if nm == name)
        hits = [r for r in rows if r[3] >= RHO]
        rec = dict(scanned=[rows[0][0], rows[-1][0]], previous_gate_N=old,
                   largest_retention_below_first_hit=None, hits=[list(h) for h in hits])
        if hits:
            N, c1, c2, ret = hits[0]
            rec["largest_retention_below_first_hit"] = max([r[3] for r in rows if r[0] < N], default=None)
            x = np.arange(N + 1)
            up1, lo1 = exact_bounds((x >= c1).astype(float), N, L)
            up0, lo0 = exact_bounds((x >= c1 - 1).astype(float), N, L)
            up2, lo2 = exact_bounds((x <= c2).astype(float), N, U)
            up3, lo3 = exact_bounds((x <= c2 + 1).astype(float), N, U)
            rec["first"] = dict(N=N, gate=[c1, c2], retention=ret,
                                lower_side=dict(error_upper=float(up1), error_lower=float(lo1), certified=bool(up1 <= a)),
                                upper_side=dict(error_upper=float(up2), error_lower=float(lo2), certified=bool(up2 <= a)),
                                one_count_wider=dict(lower_side_error_lower=float(lo0), upper_side_error_lower=float(lo3),
                                                     both_exceed_alpha=bool(lo0 > a and lo3 > a)))
        out[name] = rec
        print(name, json.dumps(rec.get("first", rec)), flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    json.dump(out, open(os.path.join(HERE, "order5_gates.json"), "w"), indent=1)
