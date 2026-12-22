"""Theorem 3 in action: boundary-programme retention when the adversary's count law may use
integers in [-M, N+M]. Odd orders lose their advantage as M grows."""
import numpy as np, sys
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, identity
from scipy.stats import binom
def V_ext(N, r, M, L=0.025, U=0.075, p0=0.05, alpha=0.01):
    xs = np.arange(-M, N + M + 1, dtype=float); n = len(xs)
    rows = []
    for q in (L, U):
        R = np.ones((r + 1, n))
        for s in range(1, r + 1): R[s] = R[s - 1] * (xs - (s - 1)) / (N - (s - 1)) / q
        rows.append(R)
    b0 = np.zeros(n); b0[M:M + N + 1] = binom.pmf(np.arange(N + 1), N, p0)
    I = identity(n, format="csr"); blocks = []; rhs = []
    for k, R in enumerate(rows):
        B = csr_matrix(-R.T)
        pads = [csr_matrix((n, (r + 1) * j)) for j in range(2)]
        blocks.append(hstack([I, B, csr_matrix((n, r + 1))] if k == 0 else [I, csr_matrix((n, r + 1)), B]))
        rhs.append(np.zeros(n))
    for k in range(2):
        row = np.zeros(n + 2 * (r + 1)); row[n + k * (r + 1): n + (k + 1) * (r + 1)] = 1
        blocks.append(csr_matrix(row)); rhs.append(np.array([alpha]))
    A = vstack(blocks, format="csr"); bb = np.concatenate(rhs)
    ub = np.zeros(n); ub[M:M + N + 1] = 1
    bounds = [(0, u) for u in ub] + [(None, None)] * (2 * (r + 1))
    res = linprog(np.concatenate([-b0, np.zeros(2 * (r + 1))]), A_ub=A, b_ub=bb, bounds=bounds, method="highs")
    return -res.fun if res.status == 0 else float("nan")
for N, (ro, re) in [(1498, (5, 4)), (7958, (3, 2))]:
    print(f"N={N}: even order r={re} on {{0..N}}: {V_ext(N, re, 0):.6f}")
    for M in (0, 20, 100, 400, 1500):
        print(f"   odd order r={ro}, support [-{M}, N+{M}]: retention {V_ext(N, ro, M):.6f}   | even r={re}: {V_ext(N, re, M):.6f}", flush=True)
