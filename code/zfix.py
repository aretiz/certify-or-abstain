"""Re-certify pieces of an even-order upper certificate so that every dual polynomial is also
nonnegative at all integers outside {0..N} (validity against the Z-relaxed adversary)."""
import json, sys
sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from scipy.optimize import linprog
from zcheck import fr, to_power, shift, nonneg_halfline_integers
from certify import poly_int_values, bernstein_max, falling
path = sys.argv[1]; alpha = F(sys.argv[2])
d = json.load(open(path)); N, r = d["N"], d["r"]
phi = np.zeros(N + 1)
phiQ = [F(0)] * (N + 1)
for x, v in d["phi"].items(): phiQ[int(x)] = fr(v); phi[int(x)] = float(fr(v))
M = N
xs = np.arange(-M, N + M + 1, dtype=float)
def ffrow(s):
    v = np.ones_like(xs)
    for i in range(s): v = v * (xs - i) / (N - i)
    return v
Mx = np.vstack([ffrow(s) for s in range(r + 1)])
phix = np.zeros_like(xs); phix[M:M + N + 1] = phi
def zdual(q):
    qs = q ** np.arange(r + 1)
    A = (Mx / qs[:, None]).T
    res = linprog(np.ones(r + 1), A_ub=-A, b_ub=-phix, bounds=[(None, None)] * (r + 1), method="highs",
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    return None if res.status else res.x / qs
def zok(c):
    p = to_power(c, N)
    return nonneg_halfline_integers(shift(p, F(-1), -1)) and nonneg_halfline_integers(shift(p, F(N + 1), 1))
Dphi = 1
from math import gcd
for v in phiQ: Dphi = Dphi * v.denominator // gcd(Dphi, v.denominator)
def repair(c):
    vals, den = poly_int_values(c, N, r)
    worst = F(0)
    for x in range(N + 1):
        g = phiQ[x] - F(vals[x], den)
        if g > worst: worst = g
    c = list(c); c[0] += worst; return c
def cert_interval(a, b, depth=0):
    for qrep in (b, a, (a + b) / 2):
        if qrep <= 0 or qrep >= 1: continue
        cf = zdual(float(qrep))
        if cf is None: continue
        c = repair([F(float(v)) for v in cf])
        if bernstein_max(c, a, b) <= alpha and zok(c): return [dict(a=a, b=b, c=c)]
    if depth > 14: raise RuntimeError(f"cannot cover [{float(a)},{float(b)}]")
    m = (a + b) / 2
    return cert_interval(a, m, depth + 1) + cert_interval(m, b, depth + 1)
new, fixed = [], 0
for piece in d["pieces"]:
    c = [fr(v) for v in piece["c"]]
    if zok(c): new.append(dict(a=fr(piece["a"]), b=fr(piece["b"]), c=c)); continue
    fixed += 1
    new += cert_interval(fr(piece["a"]), fr(piece["b"]))
def frj(v): return [v.numerator, v.denominator]
d["pieces"] = [dict(a=frj(p["a"]), b=frj(p["b"]), c=[frj(v) for v in p["c"]]) for p in new]
json.dump(d, open(path, "w"))
print(f"{path}: re-certified {fixed} pieces; now {len(new)} pieces; all nonneg outside grid: {all(zok(p['c']) for p in new)}")
