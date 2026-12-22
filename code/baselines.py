"""Baselines: nominal retention and worst-case error over the composite null, under
independence, four-wise and pairwise independence, at a common clustered design
(N = 1518 units = 46 clusters x 33 observations), contract [0.025, 0.075], alpha = 0.01."""
import sys, json
sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from scipy.stats import binom, beta, norm
from scipy.optimize import minimize_scalar
from momentlp import ff_matrix, primal
from certify import exact_law
N, G, m = 1518, 46, 33
L, U, p0, AL = 0.025, 0.075, 0.05, 0.01
x = np.arange(N + 1)
M = {r: ff_matrix(N, r) for r in (2, 4)}
b0 = binom.pmf(x, N, p0)

def gate_to_phi(lo, hi):
    phi = np.zeros(N + 1)
    if lo <= hi: phi[lo:hi + 1] = 1
    return phi
def exact_tost():                       # exact binomial one-sided tests at level alpha each
    sf = binom.sf(x - 1, N, L); cd = binom.cdf(x, N, U)
    lo = int(np.argmax(sf <= AL)); hi = int(np.nonzero(cd <= AL)[0][-1]); return gate_to_phi(lo, hi)
def cp99():                             # 99% two-sided Clopper-Pearson interval inside [L,U]
    phi = np.zeros(N + 1)
    for t in range(1, N):
        lo = beta.ppf(0.005, t, N - t + 1); hi = beta.ppf(0.995, t + 1, N - t)
        phi[t] = float(lo >= L and hi <= U)
    return phi
def wald99():
    z = norm.ppf(0.995); ph = x / N; se = np.sqrt(ph * (1 - ph) / N)
    return ((ph - z * se >= L) & (ph + z * se <= U)).astype(float)
def wilson99():
    z = norm.ppf(0.995); ph = x / N; den = 1 + z * z / N
    c = (ph + z * z / (2 * N)) / den; h = z * np.sqrt(ph * (1 - ph) / N + z * z / (4 * N * N)) / den
    return ((c - h >= L) & (c + h <= U)).astype(float)
def clustered99(R=20000, seed=0):       # CR1 sandwich SE with G clusters of m, 99% two-sided
    rng = np.random.default_rng(seed); z = norm.ppf(0.995)
    g = np.zeros(N + 1); se_mc = np.zeros(N + 1)
    for t in range(int(0.02 * N), int(0.08 * N) + 1):
        K = rng.multivariate_hypergeometric([m] * G, t, size=R)
        ph = t / N
        se = np.sqrt(G / (G - 1) * ((K - m * ph) ** 2).sum(axis=1) / N ** 2)
        ok = (ph - z * se >= L) & (ph + z * se <= U)
        g[t] = ok.mean(); se_mc[t] = ok.std() / np.sqrt(R)
    return g, se_mc

def worst(phi, r, exact=True):
    """sup over the null of W_r(phi, q): grid + local refinement, exact witness at the maximiser."""
    best = (0.0, None)
    for side, (a, b) in (("lo", (0.002, L)), ("hi", (U, 0.30))):
        qs = np.linspace(a, b, 120); vals = [primal(phi, M[r], q)[0] for q in qs]
        i = int(np.argmax(vals)); lo_, hi_ = qs[max(i - 1, 0)], qs[min(i + 1, len(qs) - 1)]
        res = minimize_scalar(lambda q: -primal(phi, M[r], q)[0], bounds=(lo_, hi_), method="bounded", options=dict(xatol=1e-8))
        q, v = (res.x, -res.fun) if -res.fun > vals[i] else (qs[i], vals[i])
        if side == "lo": q = min(q, L)
        else: q = max(q, U)
        if v > best[0]: best = (v, q)
    v, q = best
    if exact and v > AL:
        qr = F(round(q * 10**6), 10**6)
        qr = min(qr, F(1, 40)) if q <= L else max(qr, F(3, 40))
        _, w = primal(phi, M[r], float(qr))
        law = exact_law(w, N, r, qr)
        v = float(sum(F(float(phi[k])) * p for k, p in law.items())); q = float(qr)
    return v, q
def indep_size(phi):
    qs = np.concatenate([np.linspace(0.0005, L, 200), np.linspace(U, 0.3, 400)])
    return max(float(phi @ binom.pmf(x, N, q)) for q in qs)

rows = []
def add(name, phi, note=""):
    ret = float(phi @ b0); si = indep_size(phi)
    w4, q4 = worst(phi, 4); w2, q2 = worst(phi, 2)
    rows.append(dict(name=name, retention=ret, indep=si, w4=w4, q4=q4, w2=w2, q2=q2, note=note))
    print(f"{name:34s} ret {ret:.4f}  indep {si:.4f}  order4 {w4:.4f} ({w4/AL:.1f}x @ {q4:.4f})  order2 {w2:.4f} ({w2/AL:.1f}x @ {q2:.4f}) {note}", flush=True)

add("Exact binomial TOST", exact_tost())
add("Clopper-Pearson 99% inside [L,U]", cp99())
add("Wald 99% inside [L,U]", wald99())
add("Wilson 99% inside [L,U]", wilson99())
g, se = clustered99()
add("Clustered SE (CR1), 99%", g, note=f"(max MC s.e. of g {se.max():.4f})")
cert = json.load(open("certs/baseline_r4_upper_N1518.json"))
phi_opt = np.zeros(N + 1)
for k, v in cert["phi"].items(): phi_opt[int(k)] = int(v[0]) / int(v[1])
add("Ours: optimal randomised, order 4", phi_opt)
# deterministic one-sided order-4 gate at N = 1518
def onesided(r=4):
    def pm(c):
        ph = np.zeros(N + 1); ph[c:] = 1; return primal(ph, M[r], L)[0]
    def pp(c):
        ph = np.zeros(N + 1); ph[:c + 1] = 1; return primal(ph, M[r], U)[0]
    lo = 40
    while pm(lo) > AL: lo += 1
    hi = 130
    while pp(hi) > AL: hi -= 1
    return gate_to_phi(lo, hi), lo, hi
phi_g, lo, hi = onesided()
add(f"Ours: one-sided gate [{lo},{hi}], order 4", phi_g)
json.dump(rows, open("baselines.json", "w"), indent=1)
