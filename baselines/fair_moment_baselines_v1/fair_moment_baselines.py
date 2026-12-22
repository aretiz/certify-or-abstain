#!/usr/bin/env python3
"""One-sided Cantelli (pairwise) and fourth-moment Markov (four-wise) gates for the primary contract.
Each gate is calibrated separately at L and U with exact rational bounds; the coupling of Proposition 5 extends
each boundary bound to its null half-line. Scans N upward and reports the first N whose gate has nominal
binomial retention >= 0.75 (Table 5, Appendix A.5). Requires scipy for the retention only."""
import json, csv
from fractions import Fraction as F
from scipy.stats import binom
L, U, P0, AL, RHO = F(1, 40), F(3, 40), 0.05, F(1, 100), 0.75
def var(N, q): return N * q * (1 - q)
def mu4(N, q): v = q * (1 - q); return 3 * (N * v) ** 2 + N * v * (1 - 6 * v)
def cantelli(N, q, a): s2 = var(N, q); return s2 / (s2 + a * a)
def markov4(N, q, a): return mu4(N, q) / a ** 4
def gate(N, bound):
    c1 = int(N * L) + 1
    while bound(N, L, c1 - N * L) > AL: c1 += 1
    c2 = int(N * U)                                           # largest integer below N U
    if c2 == N * U: c2 -= 1
    while bound(N, U, N * U - c2) > AL: c2 -= 1
    return c1, c2
def retention(N, g): return float(binom.cdf(g[1], N, P0) - binom.cdf(g[0] - 1, N, P0)) if g[0] <= g[1] else 0.0
out = []
for name, order, bound, start in (("Cantelli", 2, cantelli, 1), ("fourth-moment Markov", 4, markov4, 1)):
    N = start
    while retention(N, gate(N, bound)) < RHO: N += 1
    g = gate(N, bound); gp = gate(N - 1, bound)
    rec = dict(bound=name, order=order, first_N=N, gate=list(g), retention=retention(N, g),
               lower_boundary_bound=str(bound(N, L, g[0] - N * L)), upper_boundary_bound=str(bound(N, U, N * U - g[1])),
               retention_at_N_minus_1=retention(N - 1, gp))
    out.append(rec); print(rec)
json.dump(out, open("fair_moment_baselines.json", "w"), indent=1)
with open("fair_moment_baselines.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
