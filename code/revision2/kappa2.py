"""Sufficient side via increasing-convex (stop-loss) dominance.  psi(t)=sup_F E(K-t)_+ over rate laws F on [0,1]
with mean q and E pi^2 <= q^2+kappa q(1-q) (LP on a fine rate grid); K* has stop-loss transform psi; sum of G
copies dominates T in icx order, so P(T>=c) <= min_a E(S*-a)_+/(c-a).  Lower tail symmetric (decreasing convex order)."""
import numpy as np, json
from scipy.optimize import linprog
from scipy.stats import binom
from kappa import tails, cpow, nominal, gate, L, U, p0, AL, RHO
GRID = np.linspace(0, 1, 1201)
from functools import lru_cache
@lru_cache(None)
def star(m, kap, q, side):
    if side == 'upper': return star(m, kap, 1 - q, 'lower')[::-1].copy()
    k = np.arange(m + 1); B = binom.pmf(k[:, None], m, GRID[None, :])          # (m+1) x grid
    s2 = q * q + kap * q * (1 - q)
    Aeq = np.vstack([np.ones_like(GRID), GRID]); beq = [1, q]; Aub = [GRID ** 2]; bub = [s2]
    psi = np.zeros(m + 2)
    for t in range(-1, m + 1):
        h = (B * np.maximum(k - t, 0)[:, None]).sum(0)
        r = linprog(-h, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
        psi[t + 1] = -r.fun
    # psi[j] = sup E(K-(j-1))_+ (lower) or sup E((j-1)-K)_+ (upper), j=0..m+1; pmf = second difference
    P = np.r_[psi, 0.0]; pmf = P[:-2] - 2 * P[1:-1] + P[2:]
    pmf = np.clip(pmf[: m + 1], 0, None); return pmf / pmf.sum()
def icx_bound(m, kap, G, q, side):
    d = cpow(star(m, kap, q, side), G)[: G * m + 1]; N = len(d) - 1; x = np.arange(N + 1)
    if side == 'lower':
        sf = np.cumsum(d[::-1])[::-1]; E = np.r_[np.cumsum(sf[::-1])[::-1][1:], 0.0]   # E(S-a)_+ for a=0..N
    else:
        cdf = np.cumsum(d); E = np.r_[0.0, np.cumsum(cdf)[:-1]]                          # E(a-S)_+ for a=0..N
    mu = G * m * q; sd = np.sqrt(G * m * q * (1 - q) * (1 + (m - 1) * kap)) + 1
    out = np.ones(N + 1)
    cs = np.arange(max(0, int(mu - 12 * sd)), min(N, int(mu + 12 * sd)) + 1)
    for c in cs:
        a = np.arange(max(0, c - int(8 * sd) - 5), c) if side == 'lower' else np.arange(c + 1, min(N, c + int(8 * sd) + 5) + 1)
        if len(a): out[c] = min(1.0, np.min(E[a] / np.abs(c - a)))
    if side == 'lower': out[: cs[0]] = 1.0; out[cs[-1] + 1:] = out[cs[-1]]
    else: out[cs[-1] + 1:] = 1.0; out[: cs[0]] = out[cs[0]]
    return out
def req_hi(m, kap):
    f = lambda G: gate(icx_bound(m, kap, G, L, 'lower'), icx_bound(m, kap, G, U, 'upper'))
    ok = lambda G: (lambda g: g is not None and g[0] <= g[1] and nominal(m, kap, G)[g[0]:g[1] + 1].sum() >= RHO)(f(G))
    lo, hi = 1, 8
    while not ok(hi): lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2; lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi
if __name__ == '__main__':
    R = json.load(open('kappa_req.json'))
    for key in R:
        m, kap = key.split('_'); m, kap = int(m), float(kap)
        R[key] = [R[key][0], req_hi(m, kap), R[key][2]]; print(m, kap, R[key], flush=True)
    json.dump(R, open('kappa_req2.json', 'w'))
