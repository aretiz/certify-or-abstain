import json, glob, sys; sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from wexact2 import W_bounds
CON = {"primary":(F(1,40),F(3,40),F(1,100)), "alpha05":(F(1,40),F(3,40),F(1,20)), "narrow":(F(3,100),F(7,100),F(1,100)), "wide":(F(1,50),F(2,25),F(1,100))}
fr = lambda v: [v.numerator, v.denominator]
out = []
for f in sorted(glob.glob("det_*_r*.json")):
    d = json.load(open(f)); con, r, N = d["contract"], d["r"], d["N_det"]; c1, c2 = d["gate"]
    L, U, a = CON[con]; t = np.arange(N+1)
    lo1, up1, b1, law1 = W_bounds((t >= c1).astype(float), N, r, L, cert=True)
    lo2, up2, b2, law2 = W_bounds((t <= c2).astype(float), N, r, U, cert=True)
    ok = up1 <= a and up2 <= a
    for side, x, q, b, up in (("lower", c1, L, b1, up1), ("upper", c2, U, b2, up2)):
        out.append(dict(case=f"gate {con} r={r} N={N}", N=N, x=x, r=r, side=side, q=fr(q), alpha=fr(a), poly_power_coeffs=[fr(v) for v in b], upper=float(up)))
    print(con, r, N, (c1, c2), "p-(c1) <=", float(up1), "p+(c2) <=", float(up2), "VALID" if ok else "NOT CERTIFIED", flush=True)
json.dump(out, open("gate_certs.json", "w"))
