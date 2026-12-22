"""Check that the dual polynomials of an upper certificate are >= 0 at every integer
outside {0,...,N}. If so, the certificate also proves validity against the relaxed
adversary that may place count mass on any integer (the Z-relaxation of Theorem 3)."""
import json, sys, glob
from fractions import Fraction as F
from math import comb
sys.set_int_max_str_digits(0)
def fr(v): return F(int(v[0]), int(v[1]))
def falling_poly(s):
    """coefficients (power basis, ascending) of (x)_s = x(x-1)...(x-s+1)"""
    p = [F(1)]
    for i in range(s):
        q = [F(0)] * (len(p) + 1)
        for j, a in enumerate(p):
            q[j + 1] += a; q[j] -= i * a
        p = q
    return p
def to_power(c, N):
    r = len(c) - 1; out = [F(0)] * (r + 1)
    fN = [1]
    for s in range(1, r + 1): fN.append(fN[-1] * (N - s + 1))
    for s, cs in enumerate(c):
        for j, a in enumerate(falling_poly(s)): out[j] += cs * a / fN[s]
    return out
def shift(p, t, sign):
    """coefficients of Q(y) = P(t + sign*y)"""
    d = len(p) - 1; out = [F(0)] * (d + 1)
    for i, a in enumerate(p):
        for k in range(i + 1):
            out[k] += a * comb(i, k) * t ** (i - k) * sign ** k
    return out
def ev(p, y): return sum(a * y ** i for i, a in enumerate(p))
def bern_min(p, a, b):
    d = len(p) - 1; h = b - a
    e = [F(0)] * (d + 1)
    for s, cs in enumerate(p):
        for k in range(s + 1): e[k] += cs * comb(s, k) * a ** (s - k) * h ** k
    return min(sum(F(comb(j, k), comb(d, k)) * e[k] for k in range(j + 1)) for j in range(d + 1))
def nonneg_halfline_integers(q):
    """Q(y) >= 0 for all integers y >= 0 ?"""
    while len(q) > 1 and q[-1] == 0: q = q[:-1]
    if all(a >= 0 for a in q): return True
    if q[-1] < 0: return False
    Y = 1 + max(abs(a / q[-1]) for a in q[:-1])
    stack = [(F(0), F(Y))]; depth = 0
    while stack:
        a, b = stack.pop()
        if bern_min(q, a, b) >= 0: continue
        if b - a < 1:   # check integers in [a,b]
            import math
            for y in range(math.ceil(a), math.floor(b) + 1):
                if ev(q, y) < 0: return False
            continue
        m = (a + b) / 2; stack += [(a, m), (m, b)]
    return True
if __name__ == "__main__":
    for path in sorted(glob.glob("certs/*_upper_*.json")):
        d = json.load(open(path)); N, r = d["N"], d["r"]
        bad = 0
        for piece in d["pieces"]:
            p = to_power([fr(v) for v in piece["c"]], N)
            left = shift(p, F(-1), -1)          # x = -1 - y
            right = shift(p, F(N + 1), 1)       # x = N + 1 + y
            if not (nonneg_halfline_integers(left) and nonneg_halfline_integers(right)): bad += 1
        print(f"{path}: r={r} N={N} pieces={len(d['pieces'])} failing outside {{0..N}}: {bad}")
