import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fractions import Fraction as F
from wexact2 import W_bounds
L, U, AL = F(1,40), F(3,40), F(1,100)
cases = [("PTB pos%d"%i, 1877, x) for i,x in enumerate([82,106,108,98,101,99,108,114,105,90])] + \
        [("MSL innovation",660,31),("MSL rolling max",660,34),("SMAP innovation",1260,54),("SMAP rolling max",1260,53),("Qwen obs-level",9000,436)]
res = {}
for name, N, x in cases:
    t = np.arange(N+1); a = (t >= x).astype(float); b = (t <= x).astype(float)
    rows = []
    for r in range(2, 17):
        l1, u1 = W_bounds(a, N, r, L); l2, u2 = W_bounds(b, N, r, U)
        up = max(u1, u2); lo = max([v for v in (l1, l2) if v is not None], default=None)
        status = "CERT" if up <= AL else ("ABST" if (lo is not None and lo > AL) else "unresolved")
        rows.append(dict(r=r, p_lo=None if l1 is None else float(l1), p_lo_up=float(u1), p_hi=None if l2 is None else float(l2), p_hi_up=float(u2), status=status))
        print(f"{name:17s} r={r:2d}  p- <= {float(u1):.6f}  p+ <= {float(u2):.6f}  max lower {None if lo is None else round(float(lo),6)}  {status}", flush=True)
        if status == "CERT": break
    res[name] = dict(N=N, x=x, rows=rows)
    json.dump(res, open("rorder2.json","w"), indent=1)
