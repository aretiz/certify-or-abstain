#!/usr/bin/env python3
"""Write exact certificates for the recomputed order-five gates (order5_gates.json) in the
format of certs/deterministic_gates.json, so that code/verify.py checks them:

    python3 code/revision2/make_order5_gate_certs.py
    python3 code/verify.py certs/deterministic_gates_order5.json

Each gate {c1, ..., c2} at sample size N gets two records. The lower record bounds
W_5(1{T >= c1}, L) and the upper record W_5(1{T <= c2}, U) by a polynomial that dominates the
half-line indicator at every count 0..N (power basis, exact rationals), and each carries an exact
law in the moment polytope that attains the bound from below. By Proposition 5 the two boundary
bounds give validity over the complete composite null.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(HERE, "..")]
import numpy as np
from fractions import Fraction as F
from momentlp import ff_matrix, primal, dual
from certify import poly_int_values, dual_poly, exact_law, falling

R = 5
CONTRACTS = {"baseline": (F(1, 40), F(3, 40), F(1, 100), "primary"),
             "alpha05": (F(1, 40), F(3, 40), F(1, 20), "alpha05"),
             "narrow": (F(3, 100), F(7, 100), F(1, 100), "narrow"),
             "wide": (F(1, 50), F(2, 25), F(1, 100), "wide")}
P0 = F(1, 20)

def stirling1(n):
    """signed Stirling numbers of the first kind: (t)_s = sum_k s1[s][k] t^k."""
    s1 = [[0] * (n + 1) for _ in range(n + 1)]; s1[0][0] = 1
    for m in range(n):
        for k in range(1, m + 2):
            s1[m + 1][k] = s1[m][k - 1] - m * s1[m][k]
    return s1

def dominating_poly(phi, N, q):
    """exact factorial-basis coefficients c with sum_s c_s (t)_s/(N)_s >= phi(t) on 0..N, smallest bound."""
    M = ff_matrix(N, R); best = None
    for fn in (lambda: dual(phi, M, float(q)), lambda: dual_poly(phi, M, float(q), R)):
        try: c = fn()
        except Exception: continue
        if c is None: continue
        c = [F(float(v)) for v in c]; vals, den = poly_int_values(c, N, R)
        c[0] += max(max(F(int(phi[t])) - F(vals[t], den) for t in range(N + 1)), F(0))
        b = sum(c[s] * q ** s for s in range(R + 1))
        if best is None or b < best[0]: best = (b, c)
    return best

def to_power(c, N):
    s1 = stirling1(R)
    return [sum(c[s] * s1[s][k] / falling(N, s) for s in range(k, R + 1)) for k in range(R + 1)]

def fr(v): return [v.numerator, v.denominator]

res = json.load(open(os.path.join(HERE, "order5_gates.json")))
out = []
for name, rec in res.items():
    if "first" not in rec: continue
    L, U, a, label = CONTRACTS[name]
    N = rec["first"]["N"]; c1, c2 = rec["first"]["gate"]
    x = np.arange(N + 1)
    for side, q, phi, xx in (("lower", L, (x >= c1).astype(float), c1), ("upper", U, (x <= c2).astype(float), c2)):
        bound, c = dominating_poly(phi, N, q)
        assert bound <= a, (name, side, float(bound))
        v, w = primal(phi, ff_matrix(N, R), float(q)); law = exact_law(w, N, R, q)
        out.append({"case": f"gate {label} r=5 N={N}", "N": N, "x": int(xx), "r": R, "side": side, "q": fr(q),
                    "alpha": fr(a), "poly_power_coeffs": [fr(v) for v in to_power(c, N)], "upper": float(bound),
                    "law": {str(t): fr(p) for t, p in law.items()},
                    "gate": [int(c1), int(c2)], "p0": fr(P0), "contract": name})
        print(f"{name}: N={N} gate {c1}-{c2} {side}: exact bound {float(bound):.7f}, exact law {float(sum(p for t, p in law.items() if phi[t] > 0.5)):.7f}")
path = os.path.join(ROOT, "certs", "deterministic_gates_order5.json")
json.dump(out, open(path, "w"))
print("wrote", os.path.relpath(path, ROOT), len(out), "records")
