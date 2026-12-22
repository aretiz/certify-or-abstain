import numpy as np
from scipy.stats import binom
def best_iid(N, L, U, p0, a):
    best = 0
    # c1 = smallest with P_L(T>=c1)<=a ; c2 = largest with P_U(T<=c2)<=a  (TOST gate = optimal interval: boundary reduction holds)
    t = np.arange(N+1)
    c1 = int(np.argmax(binom.sf(t-1, N, L) <= a)); c2 = int(np.nonzero(binom.cdf(t, N, U) <= a)[0].max())
    return (binom.cdf(c2, N, p0) - binom.cdf(c1-1, N, p0)) if c2 >= c1 else 0.0, (c1, c2)
for name,(L,U,a) in {"primary":(0.025,0.075,0.01),"alpha05":(0.025,0.075,0.05),"narrow":(0.03,0.07,0.01),"wide":(0.02,0.08,0.01)}.items():
    N = 100
    while best_iid(N, L, U, 0.05, a)[0] < 0.75: N += 1
    print(name, "deterministic independent N =", N, best_iid(N, L, U, 0.05, a))
