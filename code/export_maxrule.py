"""Exact witness for the maximal boundary-optimal rule min(1, pi_L, pi_U) at N=1518, r=4 (Table 1)."""
import sys, json; sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from dual_embed import robust_lp
from momentlp import ff_matrix, primal, dual
from certify import exact_law, poly_int_values
def fr(v): return [v.numerator, v.denominator]
def exact_dual(phiQ, phif, N, r, q):
    c = [F(float(v)) for v in dual(phif, ff_matrix(N, r), float(q))]
    vals, den = poly_int_values(c, N, r)
    worst = max(F(0), max(phiQ[x] - F(vals[x], den) for x in range(N + 1)))
    c[0] += worst
    return c, sum(c[s] * q ** s for s in range(r + 1))
N, r = 1518, 4; L, U, p0, alpha = F(1,40), F(3,40), F(1,20), F(1,100)
M = ff_matrix(N, r)
o = robust_lp(N, [float(L), float(U)], alpha=float(alpha), p0=float(p0), r=r, eps=0.0)
phi = np.clip(o['phi'], 0, 1)
cL = dual(phi, M, float(L)); cU = dual(phi, M, float(U))
phif = np.clip(np.minimum(np.minimum(cL @ M, cU @ M), 1), 0, 1)
phif = np.maximum(phif, phi); phif[phif < 1e-13] = 0
phif = phif * (1 - 1e-6)
phiQ = [F(float(v)) for v in phif]
rec = dict(N=N, r=r, L=fr(L), U=fr(U), alpha=fr(alpha), phi={str(x): fr(v) for x, v in enumerate(phiQ) if v})
for name, q in (("L", L), ("U", U)):
    c, B = exact_dual(phiQ, phif, N, r, q)
    rec["dual_" + name] = [fr(v) for v in c]; rec["bound_" + name] = float(B)
wit = []
for q in (F(1375, 100000), F(10125, 100000)):
    v, w = primal(phif, M, float(q))
    law = exact_law(w, N, r, q)
    size = sum(phiQ[x] * p for x, p in law.items())
    wit.append(dict(q=fr(q), law={str(x): fr(p) for x, p in law.items()}, size=float(size), ratio=float(size / alpha)))
rec["witnesses"] = wit
json.dump(rec, open("witnesses/baseline_r4_maximal_N1518.json", "w"))
print("maximal rule: boundary bounds", rec["bound_L"], rec["bound_U"], "retention-check later; witnesses", [(float(F(*x['q'])), round(x['size'], 6), round(x['ratio'], 2)) for x in wit])
