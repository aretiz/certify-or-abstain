import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, identity
from scipy.stats import binom
def V_ext(N, r, Ml, Mr, L=0.025, U=0.075, p0=0.05, alpha=0.01):
    xs = np.arange(-Ml, N + Mr + 1, dtype=float); n = len(xs)
    rows = []
    for q in (L, U):
        R = np.ones((r + 1, n))
        for s in range(1, r + 1): R[s] = R[s - 1] * (xs - (s - 1)) / (N - (s - 1)) / q
        rows.append(R)
    b0 = np.zeros(n); b0[Ml:Ml + N + 1] = binom.pmf(np.arange(N + 1), N, p0)
    I = identity(n, format="csr"); blocks = []; rhs = []
    for k, R in enumerate(rows):
        B = csr_matrix(-R.T)
        blocks.append(hstack([I, B, csr_matrix((n, r + 1))] if k == 0 else [I, csr_matrix((n, r + 1)), B])); rhs.append(np.zeros(n))
    for k in range(2):
        row = np.zeros(n + 2 * (r + 1)); row[n + k * (r + 1): n + (k + 1) * (r + 1)] = 1
        blocks.append(csr_matrix(row)); rhs.append(np.array([alpha]))
    A = vstack(blocks, format="csr"); bb = np.concatenate(rhs)
    ub = np.zeros(n); ub[Ml:Ml + N + 1] = 1
    res = linprog(np.concatenate([-b0, np.zeros(2 * (r + 1))]), A_ub=A, b_ub=bb, bounds=[(0, u) for u in ub] + [(None, None)] * (2 * (r + 1)), method="highs")
    return -res.fun
N=1498
print("r=4 on {0..N}:", round(V_ext(N,4,0,0),6))
for Ml,Mr in [(0,0),(1500,0),(0,1500),(1500,1500)]:
    print(f"r=5 support [-{Ml}, N+{Mr}]: {V_ext(N,5,Ml,Mr):.6f}")
