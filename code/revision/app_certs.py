import json, sys; sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from wexact2 import W_bounds
L, U, AL = F(1,40), F(3,40), F(1,100)
fr = lambda v: [v.numerator, v.denominator]
R = json.load(open("rorder2.json"))
extra = {"PTB pos2": {7: "lower"}, "PTB pos6": {7: "lower"}}   # odd order decided by exact lower bound
out = []
for name, d in R.items():
    N, x = d["N"], d["x"]; t = np.arange(N+1)
    for row in d["rows"]:
        r = row["r"]
        for side, q, phi in (("lower", L, (t >= x).astype(float)), ("upper", U, (t <= x).astype(float))):
            lo, up, b, law = W_bounds(phi, N, r, q, cert=True)
            rec = dict(case=name, N=N, x=x, r=r, side=side, q=fr(q), alpha=fr(AL),
                       poly_power_coeffs=[fr(v) for v in b], upper=float(up))
            if law is not None: rec.update(law={str(k): fr(v) for k, v in law.items()}, lower=float(lo))
            out.append(rec)
        print(name, r, row["status"], flush=True)
json.dump(out, open("app_pvalue_certs.json", "w"))
print(len(out), "records")
