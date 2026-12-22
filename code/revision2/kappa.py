"""Random-effects cluster model M_kappa(p): K_g | pi_g ~ Bin(m, pi_g), clusters independent,
E pi = p, Var pi <= kappa p(1-p).  Half-line gates (one-sided reduction holds in this class).
Lower bound on the worst-case tail: explicit two-point rate laws (exact convolution).
Upper bound: Chernoff with the per-cluster sup of E z^K (two-point laws with maximal variance)."""
import numpy as np, json, sys
from scipy.stats import binom, betabinom
from scipy.signal import fftconvolve
L, U, p0, AL, RHO = 0.025, 0.075, 0.05, 0.01, 0.75
def twopoint(mu, s, n=24):
    """two-point rate laws with mean mu and variance s: atoms (x, y), weight w on y"""
    ylo = mu + s / mu
    out = []
    for y in np.unique(np.concatenate([np.linspace(min(ylo, 1), 1, n), [1.0, min(ylo, 1)]])):
        x = mu - s / (y - mu); w = (mu - x) / (y - x)
        if x < -1e-12 or not (0 <= w <= 1): continue
        out.append((max(x, 0.0), y, w))
    return out
def cpow(pmf, G):
    r = np.array([1.0]); b = pmf.copy()
    while G:
        if G & 1: r = np.clip(fftconvolve(r, b), 0, None)
        G >>= 1
        if G: b = np.clip(fftconvolve(b, b), 0, None)
    return r
def tails(m, kap, G, q, side):
    """max over the two-point family of P(T>=c) (side lower, q=L) or P(T<=c) (side upper, q=U), all c"""
    s = kap * q * (1 - q); k = np.arange(m + 1); best = None
    laws = twopoint(q, s) if s > 0 else [(q, q, 1.0)]
    for x, y, w in laws:
        pmf = w * binom.pmf(k, m, y) + (1 - w) * binom.pmf(k, m, x)
        d = cpow(pmf, G)[: G * m + 1]
        t = np.cumsum(d[::-1])[::-1] if side == 'lower' else np.cumsum(d)
        best = t if best is None else np.maximum(best, t)
    return best
def chernoff(m, kap, G, q, side):
    s = kap * q * (1 - q); c = np.arange(G * m + 1)
    laws = twopoint(q, s) if s > 0 else [(q, q, 1.0)]
    zs = np.exp(np.linspace(0.01, 3, 300)) if side == 'lower' else np.exp(-np.linspace(0.01, 3, 300))
    best = np.ones(G * m + 1)
    for z in zs:
        M = max(w * (1 + y * (z - 1)) ** m + (1 - w) * (1 + x * (z - 1)) ** m for x, y, w in laws)
        best = np.minimum(best, np.exp(G * np.log(M) - c * np.log(z)))
    return best
def nominal(m, kap, G):
    k = np.arange(m + 1)
    pmf = binom.pmf(k, m, p0) if kap == 0 else betabinom.pmf(k, m, p0 * (1 / kap - 1), (1 - p0) * (1 / kap - 1)) if kap < 1 else np.r_[1 - p0, np.zeros(m - 1), p0]
    return cpow(pmf, G)[: G * m + 1]
def gate(lo_tail, up_tail):
    ok1 = np.nonzero(lo_tail <= AL)[0]; ok2 = np.nonzero(up_tail <= AL)[0]
    if not len(ok1) or not len(ok2): return None
    return int(ok1[0]), int(ok2[-1])
def ret(m, kap, G, g):
    if g is None or g[0] > g[1]: return 0.0
    d = nominal(m, kap, G); return float(d[g[0]: g[1] + 1].sum())
def req(m, kap, kind, Gmax=4000):
    f = (lambda G: gate(tails(m, kap, G, L, 'lower'), tails(m, kap, G, U, 'upper'))) if kind == 'lo' else \
        (lambda G: gate(chernoff(m, kap, G, L, 'lower'), chernoff(m, kap, G, U, 'upper')))
    ok = lambda G: ret(m, kap, G, f(G)) >= RHO
    lo, hi = 1, 8
    while not ok(hi): lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi
if __name__ == '__main__':
    res = {}
    for m in (10, 50):
        for kap in (0.0, 0.01, 0.05, 0.2, 1.0):
            a, b = req(m, kap, 'lo'), req(m, kap, 'hi')
            de = int(np.ceil(943 * (1 + (m - 1) * kap) / m))
            res[f'{m}_{kap}'] = (a, b, de); print(m, kap, 'G gate in', [a, b], 'design-effect rule', de, flush=True)
    json.dump(res, open('kappa_req.json', 'w'))
