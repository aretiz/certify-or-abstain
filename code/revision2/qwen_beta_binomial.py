"""Qwen question 3: 180 prompts x 50 generations, beta-binomial prompt counts with correlation 0.68.
Validity is required only under the beta-binomial laws at L and U. Reports the exact half-line gate, the one-sided gate, and
the maximal retention of any rule based on the total count T (randomised or not) by linear programming.
The beta-binomial law is not invariant under permutations of units across clusters, so rules that use
the cluster sums are not covered.
Floating point. Output: results/qwen_beta_binomial.json"""
import json
import numpy as np
from scipy.stats import betabinom
from scipy.signal import fftconvolve
from scipy.optimize import linprog
G, m, k, L, U, P0, A = 180, 50, 0.68, 0.025, 0.075, 0.05, 0.01
s = 1 / k - 1
def total(p):
    b = betabinom.pmf(np.arange(m + 1), m, p * s, (1 - p) * s); r = np.array([1.0]); n = G
    while n:
        if n & 1: r = fftconvolve(r, b)
        n >>= 1
        if n: b = fftconvolve(b, b)
    r = np.clip(r, 0, None); return r / r.sum()
fL, fU, f0 = total(L), total(U), total(P0); t = np.arange(len(f0))
lo = int(t[np.cumsum(fL[::-1])[::-1] <= A][0]); hi = int(t[np.cumsum(fU) <= A][-1])
lp = linprog(-f0, A_ub=np.vstack([fL, fU]), b_ub=[A, A], bounds=(0, 1), method='highs')
out = {'clusters': G, 'cluster_size': m, 'kappa': k, 'gate': [lo, hi], 'gate_nonempty': lo <= hi,
       'max_retention_any_count_rule': -lp.fun, 'one_sided_gate': [0, hi], 'one_sided_retention': float(f0[:hi + 1].sum())}
json.dump(out, open('results/qwen_beta_binomial.json', 'w'), indent=1); print(out)
