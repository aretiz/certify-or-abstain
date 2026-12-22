#!/usr/bin/env python3
"""Restricted wild cluster bootstrap TOST (Webb six-point weights, 399 draws) for the Table 12 settings.
For the intercept-only model with equal cluster sizes, CR2 with Bell-McCaffrey degrees of freedom equals the
cluster-t TOST already reported, so this adds the standard few-cluster bootstrap correction. Writes wcb_results.json."""
import numpy as np, json, math
from scipy.stats import norm
L, U, P0, AL, R, B, SEED = 0.025, 0.075, 0.05, 0.01, 4000, 399, 20260927
rng = np.random.default_rng(SEED)
W = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
def draw(model, par, G, m, p):
    if model == 'beta-binomial':
        a, b = p * (1 / par - 1), (1 - p) * (1 / par - 1); return rng.binomial(m, rng.beta(a, b, size=(R, G))) / m
    x = rng.standard_normal((R, G)); cnt = (x > norm.ppf(1 - p)).astype(float)
    for _ in range(1, m):
        x = par * x + math.sqrt(1 - par ** 2) * rng.standard_normal((R, G)); cnt += x > norm.ppf(1 - p)
    return cnt / m
def side(X, null, sign):
    G = X.shape[1]; out = np.zeros(len(X), bool)
    for s in range(0, len(X), 200):
        x = X[s:s + 200]; se = x.std(1, ddof=1) / math.sqrt(G) + 1e-15
        tobs = sign * (x.mean(1) - null) / se
        u = x - null; v = W[rng.integers(0, 6, (len(x), B, G))]
        xs = null + v * u[:, None, :]
        tst = sign * (xs.mean(2) - null) / (xs.std(2, ddof=1) / math.sqrt(G) + 1e-15)
        p = (1 + (tst >= tobs[:, None]).sum(1)) / (B + 1)
        out[s:s + 200] = p <= AL
    return out
res = []
for model, par, G, m in (('beta-binomial', 0.02, 20, 50), ('beta-binomial', 0.02, 50, 50), ('beta-binomial', 0.1, 50, 50),
                         ('beta-binomial', 0.02, 150, 50), ('AR(1)', 0.9, 42, 30), ('AR(1)', 0.9, 150, 30)):
    row = dict(model=model, parameter=par, clusters=G, cluster_size=m)
    for lab, p in (('error_at_U', U), ('error_at_L', L), ('retention_at_p0', P0)):
        X = draw(model, par, G, m, p); row[lab] = float((side(X, L, +1) & side(X, U, -1)).mean())
    res.append(row); print(row, flush=True)
json.dump(dict(alpha=AL, replications=R, bootstrap=B, seed=SEED, weights='Webb six-point', results=res), open('wcb_results.json', 'w'), indent=1)
