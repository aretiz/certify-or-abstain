"""Export the Table 1 counterexamples as exact, verifiable JSON: rule, boundary dual
polynomials (error <= alpha at L and U), interior witness law and its exact error."""
import sys, json; sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from dual_embed import robust_lp
from momentlp import ff_matrix, primal, dual
from certify import exact_law, poly_int_values
from scipy.optimize import minimize_scalar
def fr(v): return [v.numerator, v.denominator]
def exact_dual(phiQ, phif, N, r, q):
    c = [F(float(v)) for v in dual(phif, ff_matrix(N, r), float(q))]
    vals, den = poly_int_values(c, N, r)
    worst = max(F(0), max(phiQ[x] - F(vals[x], den) for x in range(N + 1)))
    c[0] += worst
    return c, sum(c[s] * q ** s for s in range(r + 1))
def export(tag, N, r, L, U, p0, alpha, eps, ranges, out):
    o = robust_lp(N, [float(L), float(U)], alpha=float(alpha), p0=float(p0), r=r, eps=eps)
    phif = np.clip(o['phi'], 0, 1); phif[phif < 1e-13] = 0
    # shrink slightly so that boundary errors are certified strictly below alpha
    phif = phif * (1 - 1e-6)
    phiQ = [F(float(v)) for v in phif]
    M = ff_matrix(N, r)
    rec = dict(N=N, r=r, L=fr(L), U=fr(U), alpha=fr(alpha), phi={str(x): fr(v) for x, v in enumerate(phiQ) if v})
    for name, q in (("L", L), ("U", U)):
        c, B = exact_dual(phiQ, phif, N, r, q)
        rec["dual_" + name] = [fr(v) for v in c]; rec["bound_" + name] = float(B)
    wit = []
    for a, b in ranges:
        res = minimize_scalar(lambda q: -primal(phif, M, q)[0], bounds=(a, b), method="bounded", options=dict(xatol=1e-7))
        q = F(round(res.x * 10**5), 10**5)
        v, w = primal(phif, M, float(q))
        law = exact_law(w, N, r, q)
        size = sum(phiQ[x] * p for x, p in law.items())
        wit.append(dict(q=fr(q), law={str(x): fr(p) for x, p in law.items()}, size=float(size), ratio=float(size / alpha)))
    rec["witnesses"] = wit
    json.dump(rec, open(out, "w"))
    print(tag, "boundary bounds", rec["bound_L"], rec["bound_U"], "witnesses", [(float(F(*w['q'])), round(w['size'], 5), round(w['ratio'], 2)) for w in wit])
import os; os.makedirs("witnesses", exist_ok=True)
export("baseline vertex", 1518, 4, F(1,40), F(3,40), F(1,20), F(1,100), 0.0, [(0.002, 0.025), (0.075, 0.2)], "witnesses/baseline_r4_vertex_N1518.json")
export("alpha05 minmass", 774, 4, F(1,40), F(3,40), F(1,20), F(1,20), 1e-9, [(0.002, 0.025), (0.075, 0.2)], "witnesses/alpha05_r4_minmass_N774.json")
