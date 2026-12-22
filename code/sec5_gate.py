import sys; sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from momentlp import ff_matrix, primal, dual
from certify import binom_exact_int, poly_int_values, exact_law, bernstein_max
from scipy.stats import binom
L, U, P0, AL = 0.025, 0.075, 0.05, 0.01
def onesided_gate(N, r=4):
    M = ff_matrix(N, r)
    def pminus(x):  # W_r({T>=x}, L)
        phi = np.zeros(N+1); phi[x:] = 1; return primal(phi, M, L)[0]
    def pplus(x):   # W_r({T<=x}, U)
        phi = np.zeros(N+1); phi[:x+1] = 1; return primal(phi, M, U)[0]
    lo = int(N*L); 
    while pminus(lo) > AL: lo += 1
    hi = int(N*U)
    while pplus(hi) > AL: hi -= 1
    ret = binom.cdf(hi, N, P0) - binom.cdf(lo-1, N, P0) if lo <= hi else 0
    return lo, hi, ret, pminus(lo), pminus(lo-1), pplus(hi), pplus(hi+1)
for N in [1993,1994,1995,1996,1997,2000]:
    lo,hi,ret,a,a1,b,b1 = onesided_gate(N)
    print(f"N={N}: gate [{lo},{hi}] retention {ret:.5f}   p-(lo)={a:.5f} p-(lo-1)={a1:.5f}  p+(hi)={b:.5f} p+(hi+1)={b1:.5f}")
