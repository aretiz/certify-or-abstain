"""Optimal randomised count rule, robust over L_r(q) for every q in a finite set Q.
The inner supremum is dualised, so the LP is exact for the given Q:
    max  b0.phi - eps*sum(phi)
    s.t. phi(x) <= sum_s d_{q,s} M[s,x]/q^s   for all q in Q, x
         sum_s d_{q,s} <= alpha                for all q in Q
         0 <= phi <= 1
Row duals give least-favourable laws (mu_{q,.}/lambda_q) and multipliers lambda_q."""
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack, identity, csr_matrix
from momentlp import ff_matrix, binom_pmf

def robust_lp(N, Q, alpha=0.01, p0=0.05, r=4, eps=1e-9, xmax=None, verbose=False):
    Q = np.asarray(Q, float); nQ = len(Q)
    M = ff_matrix(N, r)
    b0 = binom_pmf(N, p0)
    N1 = N + 1
    nvar = N1 + nQ * (r + 1)
    blocks = []
    rows_A = []; rhs = []
    I = identity(N1, format="csr")
    for k, q in enumerate(Q):
        qs = q ** np.arange(r + 1)
        B = csr_matrix(-(M / qs[:, None]).T)                   # N1 x (r+1)
        left = I
        pad_l = csr_matrix((N1, k * (r + 1)))
        pad_r = csr_matrix((N1, (nQ - k - 1) * (r + 1)))
        rows_A.append(hstack([left, pad_l, B, pad_r]))
        rhs.append(np.zeros(N1))
    for k in range(nQ):
        row = np.zeros(nvar); row[N1 + k*(r+1): N1 + (k+1)*(r+1)] = 1
        rows_A.append(csr_matrix(row)); rhs.append(np.array([alpha]))
    A = vstack(rows_A, format="csr"); b = np.concatenate(rhs)
    c = np.concatenate([-b0 + eps, np.zeros(nQ * (r + 1))])
    ub_phi = np.ones(N1)
    if xmax is not None: ub_phi[xmax+1:] = 0
    bounds = [(0, u) for u in ub_phi] + [(None, None)] * (nQ * (r + 1))
    t = time.time()
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0: raise RuntimeError(res.message)
    phi = res.x[:N1].copy()
    # counts with negligible nominal mass carry no retention; zeroing them can only lower every error
    phi[b0 < 1e-15] = 0.0
    d = res.x[N1:].reshape(nQ, r + 1)
    marg = -res.ineqlin.marginals
    mu = marg[:nQ * N1].reshape(nQ, N1)
    lam = marg[nQ * N1:]
    if verbose: print(f"   LP solved in {time.time()-t:.1f}s")
    return dict(phi=phi, V=float(b0 @ phi), d=d, mu=mu, lam=lam, M=M, b0=b0, Q=Q)
