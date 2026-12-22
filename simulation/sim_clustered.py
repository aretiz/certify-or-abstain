"""Simulation of Appendix G: certification rates of standard clustered procedures and of the finite-sample
audits of Propositions 2 and 5 under non-adversarial clustered dependence (primary contract).
Usage: python3 sim_clustered.py  (numpy, scipy; about five minutes on one core; writes sim_results.json)"""
import numpy as np, json
from scipy.stats import binom, norm, t as tdist, multivariate_normal
L, U, P0, AL = 0.025, 0.075, 0.05, 0.01
R, B, SEED = 4000, 400, 20260925
rng = np.random.default_rng(SEED)
def tost_gate(n):
    x = np.arange(n + 1); ok = (binom.sf(x - 1, n, L) <= AL) & (binom.cdf(x, n, U) <= AL); i = np.nonzero(ok)[0]
    return (i[0], i[-1]) if len(i) else (1, 0)
def bernstein(T, N, m, kap):
    """Proposition 3: certify iff both one-sided Bernstein bounds are at most alpha."""
    a, b = T - N * L, N * U - T
    VL, VU = N * L * (1 - L) * (1 + (m - 1) * kap), N * U * (1 - U) * (1 + (m - 1) * kap)
    with np.errstate(divide='ignore', invalid='ignore'):
        bl = np.where(a > 0, np.exp(-a ** 2 / (2 * (VL + m * (1 - L) * a / 3))), 1.0)
        bu = np.where(b > 0, np.exp(-b ** 2 / (2 * (VU + m * U * b / 3))), 1.0)
    return (bl <= AL) & (bu <= AL)
def ar_icc(phi, m, p):
    """average within-cluster correlation of thresholded stationary Gaussian AR(1) windows"""
    c = norm.ppf(1 - p); tot = 0.0
    for lag in range(1, m):
        r = phi ** lag; both = multivariate_normal(cov=[[1, r], [r, 1]]).cdf([-c, -c])   # P(Z1>c, Z2>c)
        tot += 2 * (m - lag) * (both - p * p) / (p * (1 - p))
    return tot / (m * (m - 1))
def draw(model, par, G, m, p):
    if model == 'beta-binomial':
        a, b = p * (1 / par - 1), (1 - p) * (1 / par - 1); return rng.binomial(m, rng.beta(a, b, size=(R, G)))
    e = rng.standard_normal((R, G, m)); x = np.empty_like(e); x[..., 0] = e[..., 0]
    for j in range(1, m): x[..., j] = par * x[..., j - 1] + np.sqrt(1 - par ** 2) * e[..., j]
    return (x > norm.ppf(1 - p)).sum(-1)
def decide(K, G, m, kap):
    N = G * m; T = K.sum(1); ph = T / N; out = {}
    c1, c2 = tost_gate(N); out['iid TOST'] = (T >= c1) & (T <= c2)
    se = np.sqrt(((K - m * ph[:, None]) ** 2).sum(1) / (G * (G - 1))) / m; q = tdist.ppf(1 - AL, G - 1)
    out['cluster-t TOST'] = (ph - q * se > L) & (ph + q * se < U)
    msb = m * ((K / m - ph[:, None]) ** 2).sum(1) / (G - 1); msw = (K * (1 - K / m)).sum(1) / (G * (m - 1))
    icc = np.clip((msb - msw) / (msb + (m - 1) * msw + 1e-12), 0, 1)
    neff = np.maximum(1, np.round(N / (1 + (m - 1) * icc))).astype(int); xe = np.round(ph * neff).astype(int)
    de = np.zeros(R, bool)
    for n in np.unique(neff):
        g = tost_gate(n); s = neff == n; de[s] = (xe[s] >= g[0]) & (xe[s] <= g[1])
    out['design-effect TOST'] = de
    bs = np.empty((R, B))
    for r in range(R): bs[r] = K[r][rng.integers(0, G, (B, G))].sum(1) / N
    out['cluster bootstrap'] = (np.quantile(bs, AL, axis=1) > L) & (np.quantile(bs, 1 - AL, axis=1) < U)
    out['Bernstein, true cap'] = bernstein(T, N, m, kap)
    out['Bernstein, cap 1'] = bernstein(T, N, m, 1.0)
    g = tost_gate(G); y = rng.binomial(1, K / m).sum(1); out['one unit per cluster'] = (y >= g[0]) & (y <= g[1])
    return {k: float(v.mean()) for k, v in out.items()}
res = []
for model, par, G, m in (('beta-binomial', 0.02, 20, 50), ('beta-binomial', 0.02, 50, 50), ('beta-binomial', 0.1, 50, 50),
                         ('beta-binomial', 0.02, 150, 50), ('AR(1)', 0.9, 42, 30), ('AR(1)', 0.9, 150, 30)):
    kap = par if model == 'beta-binomial' else max(ar_icc(par, m, p) for p in (L, U, P0))
    row = dict(model=model, parameter=par, clusters=G, cluster_size=m, cap=round(kap, 4))
    for lab, p in (('at_U', U), ('at_L', L), ('at_p0', P0)): row[lab] = decide(draw(model, par, G, m, p), G, m, kap)
    res.append(row); print(json.dumps(row), flush=True)
json.dump(dict(replications=R, bootstrap=B, seed=SEED, alpha=AL, results=res), open('sim_results.json', 'w'), indent=1)
