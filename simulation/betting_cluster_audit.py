#!/usr/bin/env python3
"""Betting (testing-by-betting) audit of cluster rates, Waudby-Smith and Ramdas (2024), for the Table 12 settings.
Clusters are independent, so the cluster rates X_g in [0,1] are independent with mean p under every within-cluster
law. For H0: p <= L the capital K_t = prod (1 + lam_i (X_i - L)) with predictable lam_i in [0, c/L] is a nonnegative
supermartingale, and Ville's inequality makes 'certify the lower side if max_t K_t >= 1/alpha' a level-alpha test;
the upper side uses (U - X_i). The audit certifies when both sides do (intersection-union). aGRAPA bets
follow Waudby-Smith and Ramdas; clusters are processed in a fixed random order. Writes betting_results.json."""
import numpy as np, json, math
from scipy.stats import norm
L, U, P0, AL, R, SEED, C = 0.025, 0.075, 0.05, 0.01, 4000, 20260926, 0.5
rng = np.random.default_rng(SEED)
def draw(model, par, G, m, p):
    if model == 'beta-binomial':
        a, b = p * (1 / par - 1), (1 - p) * (1 / par - 1); return rng.binomial(m, rng.beta(a, b, size=(R, G))) / m
    x = rng.standard_normal((R, G)); cnt = (x > norm.ppf(1 - p)).astype(float)
    for _ in range(1, m):
        x = par * x + math.sqrt(1 - par ** 2) * rng.standard_normal((R, G)); cnt += x > norm.ppf(1 - p)
    return cnt / m
def side(X, null, sign):
    """sign=+1 tests mean <= null (certify lower side); sign=-1 tests mean >= null.
    aGRAPA bets (Waudby-Smith and Ramdas, 2024): lam_t = (mu_{t-1}-null)/(s2_{t-1}+(mu_{t-1}-null)^2), clipped to
    [0, c/null] (or [0, c/(1-null)]); prior pseudo-observation mu_0 = p0, s2_0 = p0(1-p0), fixed before the data."""
    Rn, G = X.shape; logK = np.zeros(Rn); best = np.zeros(Rn)
    Y = sign * (X - null)                      # the bet is on E Y > 0
    mu, s2, n = np.full(Rn, sign * (P0 - null)), np.full(Rn, P0 * (1 - P0)), 1.0
    cap = C / (null if sign > 0 else 1 - null)
    for t in range(G):
        lam = np.clip(mu / (s2 + mu ** 2), 0, cap)
        y = Y[:, t]; logK += np.log1p(lam * y); best = np.maximum(best, logK)
        s2 = (s2 * n + (y - mu) ** 2) / (n + 1); mu = (mu * n + y) / (n + 1); n += 1
    return best >= math.log(1 / AL)
def audit(X): return side(X, L, +1) & side(X, U, -1)
res = []
for model, par, G, m in (('beta-binomial', 0.02, 20, 50), ('beta-binomial', 0.02, 50, 50), ('beta-binomial', 0.1, 50, 50),
                         ('beta-binomial', 0.02, 150, 50), ('AR(1)', 0.9, 42, 30), ('AR(1)', 0.9, 150, 30)):
    row = dict(model=model, parameter=par, clusters=G, cluster_size=m)
    for lab, p in (('error_at_U', U), ('error_at_L', L), ('retention_at_p0', P0)): row[lab] = float(audit(draw(model, par, G, m, p)).mean())
    res.append(row); print(row, flush=True)
# larger designs, to show where betting starts to certify
for G in (300, 400, 500, 600):
    row = dict(model='beta-binomial', parameter=0.02, clusters=G, cluster_size=50, retention_at_p0=float(audit(draw('beta-binomial', 0.02, G, 50, P0)).mean()))
    res.append(row); print(row, flush=True)
json.dump(dict(alpha=AL, replications=R, seed=SEED, bet_cap=C, results=res), open('betting_results.json', 'w'), indent=1)
