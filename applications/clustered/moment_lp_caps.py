#!/usr/bin/env python3
"""Aggregate two-moment relaxation of Proposition 3: for each case and cap kappa, maximise P(T>=x) at L and
P(T<=x) at U over count laws on {0..N} with E T = N p and (N)_2 p^2 <= E(T)_2 <= (N)_2 p^2 + N(m-1) kappa p(1-p).
Reports the largest grid kappa at which both maxima are <= alpha (floating point, HiGHS)."""
import json, numpy as np
from scipy.optimize import linprog
L, U, AL = 0.025, 0.075, 0.01
GRID = [0.0, 0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.10, 0.20, 0.50, 0.68, 1.0]
CASES = [("ptbxl_pooled_10_positions_secondary", 1877, 10, 1011), ("qwen32b_gsm8k", 180, 50, 436),
         ("smap_abs_m30", 42, 30, 54), ("smap_rolling_m30", 42, 30, 53), ("msl_abs_m30", 22, 30, 31), ("msl_rolling_m30", 22, 30, 34)]
def worst(N, m, p, kap, event):
    t = np.arange(N + 1, dtype=float); f2 = t * (t - 1); base = N * (N - 1) * p * p
    res = linprog(-event, A_eq=np.vstack([np.ones(N + 1), t]), b_eq=[1, N * p],
                  A_ub=np.vstack([f2, -f2]), b_ub=[base + N * (m - 1) * kap * p * (1 - p), -base], bounds=(0, None), method="highs")
    return -res.fun
out = []
for name, G, m, x in CASES:
    N = G * m; t = np.arange(N + 1)
    ok = [k for k in GRID if max(worst(N, m, L, k, (t >= x).astype(float)), worst(N, m, U, k, (t <= x).astype(float))) <= AL]
    out.append(dict(case=name, clusters=G, cluster_size=m, observed=x, largest_certified_grid_kappa=max(ok) if ok else None))
    print(out[-1], flush=True)
json.dump(dict(grid=GRID, results=out), open("outputs/moment_lp_caps.json", "w"), indent=1)
