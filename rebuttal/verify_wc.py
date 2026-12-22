#!/usr/bin/env python3
"""
Stand-alone verifier for the worst-case-retention certificates (rebuttal extension).
Standard library only. No solver is trusted.

    python3 rebuttal/verify_wc.py                      # every certificate in rebuttal/certs
    python3 rebuttal/verify_wc.py rebuttal/certs/*.json  # or name the files (patterns also work on Windows)

LOWER (N, r): exact law v in Pi_r(p0), exact null laws w_k in Pi_r(q_k), multipliers lam_k >= 0,
    alpha * sum_k lam_k + sum_x ( v(x) - sum_k lam_k w_k(x) )_+  <  rho.
  For any valid rule phi:  min_{w in Pi_r(p0)} E_w phi  <=  E_v phi  <=  bound  <  rho.

UPPER (N, r): rule phi with an interval cover of the null by dominating polynomials
  (checked exactly as in ../code/verify.py), plus coefficients d with
    sum_s d_s (x)_s/(N)_s <= phi(x)  for x = 0..N   and   sum_s d_s p0^s >= rho.
  Then E_w phi >= sum_s d_s p0^s >= rho for every w in Pi_r(p0), i.e. for every
  r-wise independent law with marginal p0.
"""
import os, sys, json, glob
from fractions import Fraction as F
from math import gcd
sys.set_int_max_str_digits(0)
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, "..", "code"))
sys.path.insert(0, CODE)
try:
    import verify as V                               # paper's verifier, unchanged
except ModuleNotFoundError as e:
    sys.exit(f"Could not load the paper's verifier ({e}).\n"
             f"Put verify.py from the supplementary code folder in:\n  {CODE}")

def fr(v): return F(int(v[0]), int(v[1]))

def check_law(w, N, r, q):
    assert all(v >= 0 for v in w.values()), "negative weight"
    assert all(0 <= x <= N for x in w), "atom outside 0..N"
    for s in range(r + 1):
        m = sum(v * F(V.falling(x, s), V.falling(N, s)) for x, v in w.items())
        assert m == q ** s, f"factorial moment {s} fails"

def check_lower(d, L, U, p0, alpha):
    N, r = d["N"], d["r"]
    lams = [fr(v) for v in d["lams"]]; qs = [fr(v) for v in d["qs"]]
    laws = [{int(x): fr(v) for x, v in w.items()} for w in d["laws"]]
    v = {int(x): fr(val) for x, val in d["v"].items()}
    assert all(l >= 0 for l in lams), "negative multiplier"
    check_law(v, N, r, p0)
    for q, w in zip(qs, laws):
        assert q <= L or q >= U, "law not in the null"
        check_law(w, N, r, q)
    S = set(v).union(*[set(w) for w in laws])
    bound = alpha * sum(lams)
    for x in S:
        t = v.get(x, F(0)) - sum(l * w.get(x, 0) for l, w in zip(lams, laws))
        if t > 0: bound += t
    assert bound < V.RHO, f"bound {float(bound)} not below rho"
    return bound

def check_under(d, p0):
    N, r = d["N"], d["r"]
    phi = [F(0)] * (N + 1)
    for x, v in d["phi"].items(): phi[int(x)] = fr(v)
    c = [fr(v) for v in d["d"]]
    for x in range(N + 1):
        ell = sum(c[s] * F(V.falling(x, s), V.falling(N, s)) for s in range(r + 1))
        assert ell <= phi[x], f"lower polynomial exceeds phi at x={x}"
    wc = sum(c[s] * p0 ** s for s in range(r + 1))
    assert wc >= V.RHO, f"worst-case retention {float(wc)} < rho"
    return wc

if __name__ == "__main__":
    # no arguments: every certificate next to this script; patterns are expanded here,
    # because PowerShell and cmd pass "*.json" through unexpanded
    args = sys.argv[1:] or [os.path.join(HERE, "certs", "*.json")]
    paths = []
    for a in args:
        paths += sorted(glob.glob(a)) if glob.has_magic(a) else [a]
    if not paths:
        sys.exit("No certificate files found.")
    for path in paths:
        d = json.load(open(path))
        L, U, p0, alpha = V.CONTRACTS[d["contract"]]
        name = os.path.basename(path)
        if d["type"] == "lower":
            b = check_lower(d, L, U, p0, alpha)
            print(f"LOWER {name}: VERIFIED  worst-case retention of every valid rule <= {float(b):.8f}")
        else:
            ok, nom, worst, npieces = V.check_upper(d, L, U, p0, alpha)   # validity + nominal
            wc = check_under(d, p0)
            print(f"UPPER {name}: VERIFIED  worst-case retention >= {float(wc):.8f}, "
                  f"nominal {float(nom):.8f}, max size {float(worst):.6f} over {npieces} intervals")
