#!/usr/bin/env python3
"""Best deterministic rule at order r over ALL 0/1 rules phi on {0..N} (not only interval gates): mixed-integer
program maximising nominal retention subject to validity at L and U (a necessary condition for complete-null
validity). Validity at q is expressed by its dual: a degree-r polynomial pi(t) >= phi(t) on {0..N} whose
expectation under any law in Pi_r(q) (fixed by binomial moments) is at most alpha. Floating point (HiGHS)."""
import sys, json, time, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.stats import binom
L, U, P0, AL, RHO = 0.025, 0.075, 0.05, 0.01, 0.75
def best_det(N, r, tol=1e-13):
    t = np.arange(N + 1); b = binom.pmf(t, N, P0)
    act = np.nonzero(b > tol)[0]; nb = len(act); excluded = float(b.sum() - b[act].sum())
    rows, lbs, ubs = [], [], []
    nvar = nb + 2 * (r + 1)
    for k, q in enumerate((L, U)):
        m = N * q; sc = np.sqrt(N * q * (1 - q)); z = (t - m) / sc
        pm = binom.pmf(t, N, q); e = np.array([np.sum(pm * z ** j) for j in range(r + 1)])
        off = nb + k * (r + 1)
        Z = np.vstack([z ** j for j in range(r + 1)]).T
        rs = np.maximum(1.0, np.abs(z) ** r)                     # row scaling
        # pi(t) - phi(t) >= 0 for all t
        A = np.zeros((N + 1, nvar)); A[:, off:off + r + 1] = Z / rs[:, None]
        A[act, np.arange(nb)] -= 1.0 / rs[act]
        rows.append(A); lbs.append(np.zeros(N + 1)); ubs.append(np.full(N + 1, np.inf))
        E = np.zeros((1, nvar)); E[0, off:off + r + 1] = e
        rows.append(E); lbs.append([-np.inf]); ubs.append([AL])
    A = np.vstack(rows); lb = np.concatenate(lbs); ub = np.concatenate(ubs)
    c = np.zeros(nvar); c[:nb] = -b[act]
    integ = np.zeros(nvar); integ[:nb] = 1
    bnd = Bounds(np.r_[np.zeros(nb), -np.inf * np.ones(2 * (r + 1))], np.r_[np.ones(nb), np.inf * np.ones(2 * (r + 1))])
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=bnd,
               options=dict(mip_rel_gap=1e-9, time_limit=120))
    phi = np.zeros(N + 1); phi[act] = np.round(res.x[:nb]) if res.x is not None else 0
    return -res.fun if res.x is not None else None, excluded, res.status, phi
if __name__ == '__main__':
    r, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out = {}
    for N in range(lo, hi + 1):
        t0 = time.time(); v, ex, st, phi = best_det(N, r)
        acc = np.nonzero(phi)[0]
        out[N] = dict(best=v, excluded_mass=ex, status=int(st), accept=[int(acc.min()), int(acc.max())] if len(acc) else None,
                      contiguous=bool(len(acc) and acc.max() - acc.min() + 1 == len(acc)))
        print(N, round(v, 6) if v is not None else None, out[N]['accept'], out[N]['contiguous'], st, '%.1fs' % (time.time() - t0), flush=True)
    json.dump(out, open(f'det_milp_r{r}_{lo}_{hi}.json', 'w'))
