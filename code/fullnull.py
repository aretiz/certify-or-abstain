"""Cutting-plane over null rates: add interior-null rates at which the current rule is invalid."""
import numpy as np
from fractions import Fraction as F
from dual_embed import robust_lp
from momentlp import ff_matrix, primal
from scipy.optimize import minimize_scalar

def scan(phi, M, L, U, step=0.001, qmin=0.002, qmax=0.6):
    qs = np.unique(np.concatenate([np.arange(qmin, L, step), [L, U], np.arange(U + step, qmax, step)]))
    vals = []
    for q in qs:
        try: vals.append(primal(phi, M, q)[0])
        except Exception: vals.append(np.nan)
    return qs, np.array(vals)

def local_max(phi, M, a, b):
    f = lambda q: -primal(phi, M, q)[0]
    res = minimize_scalar(f, bounds=(a, b), method="bounded", options=dict(xatol=1e-7))
    return res.x, -res.fun

def cutting_plane(N, r, L, U, p0, alpha, Q0=None, kappa=2e-5, maxit=30, verbose=False):
    Lf, Uf = float(L), float(U)
    Q = list(Q0) if Q0 else [L, U]
    for it in range(maxit):
        o = robust_lp(N, [float(q) for q in Q], alpha=float(alpha) * (1 - kappa), p0=float(p0), r=r, eps=1e-9)
        phi = np.clip(o['phi'], 0, 1)
        qs, vals = scan(phi, o['M'], Lf, Uf)
        added = []
        for side in ("lo", "hi"):
            mask = (qs <= Lf) if side == "lo" else (qs >= Uf)
            v = np.where(mask, vals, -1)
            j = int(np.nanargmax(v))
            if v[j] > float(alpha) * (1 + 1e-9):
                a, b = qs[max(j - 1, 0)], qs[min(j + 1, len(qs) - 1)]
                if side == "lo": b = min(b, Lf)
                else: a = max(a, Uf)
                qstar, vstar = local_max(phi, o['M'], a, b)
                qr = F(round(qstar * 10**6), 10**6)
                if qr not in Q: Q.append(qr); added.append((float(qr), round(vstar, 5)))
        if verbose: print(f"    N={N} it={it} V={o['V']:.6f} |Q|={len(Q)} added={added}", flush=True)
        if not added: return Q, o['V'], phi
    return Q, o['V'], phi
