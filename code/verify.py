#!/usr/bin/env python3
"""
Stand-alone verifier for the certificates of
  "Certify or Abstain: Auditing Thresholded Decisions Under Dependence".
Uses only the Python standard library (integers and fractions). No solver is trusted.

  python3 verify.py certs/baseline_r4_lower_N1517.json certs/baseline_r4_upper_N1518.json
  python3 verify.py --integers certs/*_upper_*.json   # Theorem 3: even-order certificates hold on all integers

LOWER certificate (N, r): exact count laws w_k in Pi_r(q_k) with q_k in the null and
multipliers lam_k >= 0 such that
    alpha * sum_k lam_k + sum_x ( b_{p0}(x) - sum_k lam_k w_k(x) )_+  <  rho.
Then no rule of the N observations (count-based or not) is valid over the
composite null under r-wise independence and has nominal retention >= rho.

UPPER certificate (N, r): a rule phi: {0..N} -> [0,1] with exact nominal retention >= rho
and a cover of [0,L] u [U,1] by intervals [a,b], each with coefficients c_0..c_r such that
    pi(x) = sum_s c_s (x)_s/(N)_s >= phi(x)    for x = 0..N,       and
    sum_s c_s q^s <= alpha                      for q in [a,b]   (Bernstein coefficients).
Then E_P phi(T) <= alpha for every r-wise independent P with marginal q in the null.
"""
import json, sys
from fractions import Fraction as F
from math import comb, gcd
sys.set_int_max_str_digits(0)

CONTRACTS = {"baseline": (F(1,40), F(3,40), F(1,20), F(1,100)),
             "alpha05":  (F(1,40), F(3,40), F(1,20), F(1,20)),
             "narrow":   (F(3,100), F(7,100), F(1,20), F(1,100)),
             "wide":     (F(1,50), F(2,25), F(1,20), F(1,100))}
RHO = F(3, 4)

def fr(v): return F(int(v[0]), int(v[1]))
def falling(x, s):
    v = 1
    for i in range(s): v *= (x - i)
    return v

def binom_int(N, p):
    a, b = p.numerator, p.denominator
    nums, c = [], 1
    pa = [1]; pb = [1]
    for _ in range(N): pa.append(pa[-1] * a); pb.append(pb[-1] * (b - a))
    for x in range(N + 1):
        nums.append(c * pa[x] * pb[N - x]); c = c * (N - x) // (x + 1)
    return nums, b ** N

def check_lower(d, L, U, p0, alpha):
    N, r = d["N"], d["r"]
    lams = [fr(v) for v in d["lams"]]; qs = [fr(v) for v in d["qs"]]
    laws = [{int(x): fr(v) for x, v in l.items()} for l in d["laws"]]
    assert all(l >= 0 for l in lams), "negative multiplier"
    for q, w in zip(qs, laws):
        assert q <= L or q >= U, "law not in the null"
        assert all(v >= 0 for v in w.values()), "negative weight"
        assert all(0 <= x <= N for x in w)
        for s in range(r + 1):
            assert sum(v * F(falling(x, s), falling(N, s)) for x, v in w.items()) == q ** s, f"moment {s} fails"
    b0n, b0d = binom_int(N, p0)
    S = set().union(*[set(w) for w in laws])
    bound = alpha * sum(lams) + 1 - F(sum(b0n[x] for x in S), b0d)
    for x in S:
        v = F(b0n[x], b0d) - sum(l * w.get(x, 0) for l, w in zip(lams, laws))
        if v > 0: bound += v
    return bound < RHO, bound

def bernstein_max(c, a, b):
    r = len(c) - 1; h = b - a
    e = [F(0)] * (r + 1)
    for s, cs in enumerate(c):
        for k in range(s + 1):
            e[k] += cs * comb(s, k) * a ** (s - k) * h ** k
    return max(sum(F(comb(j, k), comb(r, k)) * e[k] for k in range(j + 1)) for j in range(r + 1))

def check_upper(d, L, U, p0, alpha):
    N, r = d["N"], d["r"]
    phi = [F(0)] * (N + 1)
    for x, v in d["phi"].items(): phi[int(x)] = fr(v)
    assert all(0 <= v <= 1 for v in phi)
    b0n, b0d = binom_int(N, p0)
    D = 1
    for v in phi: D = D * v.denominator // gcd(D, v.denominator)
    phin = [int(v * D) for v in phi]
    ret = F(sum(pn * b for pn, b in zip(phin, b0n) if pn), D * b0d)
    assert ret >= RHO, f"retention {float(ret)} < rho"
    pieces = [(fr(p["a"]), fr(p["b"]), [fr(c) for c in p["c"]]) for p in d["pieces"]]
    # coverage of [0,L] and [U,1]
    lo = sorted([p for p in pieces if p[1] <= L], key=lambda p: p[0])
    hi = sorted([p for p in pieces if p[0] >= U], key=lambda p: p[0])
    assert len(lo) + len(hi) == len(pieces)
    assert lo[0][0] == 0 and lo[-1][1] == L and all(u[1] == v[0] for u, v in zip(lo, lo[1:])), "lower side not covered"
    assert hi[0][0] == U and hi[-1][1] == 1 and all(u[1] == v[0] for u, v in zip(hi, hi[1:])), "upper side not covered"
    Nr = falling(N, r); R = [Nr // falling(N, s) for s in range(r + 1)]
    worst = F(0)
    for a, b, c in pieces:
        Dc = 1
        for v in c: Dc = Dc * v.denominator // gcd(Dc, v.denominator)
        coef = [int(c[s] * Dc) * R[s] for s in range(r + 1)]
        den = Dc * Nr
        for x in range(N + 1):          # pi(x) >= phi(x)  <=>  P(x)*D >= phin[x]*den
            tot, f = 0, 1
            for s in range(r + 1):
                tot += coef[s] * f; f *= (x - s)
            assert tot * D >= phin[x] * den, f"polynomial fails to dominate phi at x={x} on [{a},{b}]"
        bm = bernstein_max(c, a, b)
        assert bm <= alpha, f"size bound {float(bm)} > alpha on [{a},{b}]"
        worst = max(worst, bm)
    return True, ret, worst, len(pieces)

def check_witness(d, p0):
    """Table 1: a rule whose boundary errors are certified <= alpha, with nominal retention >= rho,
    and exact interior-null laws under which its error exceeds alpha."""
    N, r = d["N"], d["r"]; L, U, alpha = fr(d["L"]), fr(d["U"]), fr(d["alpha"])
    phi = [F(0)] * (N + 1)
    for x, v in d["phi"].items(): phi[int(x)] = fr(v)
    assert all(0 <= v <= 1 for v in phi)
    b0n, b0d = binom_int(N, p0)
    ret = sum(phi[x] * F(b0n[x], b0d) for x in range(N + 1) if phi[x])
    assert ret >= RHO, "retention below rho"
    for name, q in (("L", L), ("U", U)):
        c = [fr(v) for v in d["dual_" + name]]
        for x in range(N + 1):
            pi = sum(c[s] * F(falling(x, s), falling(N, s)) for s in range(r + 1))
            assert pi >= phi[x], f"dual at {name} fails to dominate at x={x}"
        assert sum(c[s] * q ** s for s in range(r + 1)) <= alpha, f"boundary error at {name} not certified"
    out = []
    for w in d["witnesses"]:
        q = fr(w["q"]); law = {int(x): fr(v) for x, v in w["law"].items()}
        assert (q <= L or q >= U) and all(v >= 0 for v in law.values())
        for s in range(r + 1):
            assert sum(v * F(falling(x, s), falling(N, s)) for x, v in law.items()) == q ** s
        size = sum(phi[x] * v for x, v in law.items())
        assert size > alpha
        out.append((float(q), float(size), float(size / alpha)))
    return ret, out

def _falling_poly(s):
    p = [F(1)]
    for i in range(s):
        q = [F(0)] * (len(p) + 1)
        for j, a in enumerate(p):
            q[j + 1] += a; q[j] -= i * a
        p = q
    return p
def _to_power(c, N):
    r = len(c) - 1; out = [F(0)] * (r + 1); fN = [1]
    for s in range(1, r + 1): fN.append(fN[-1] * (N - s + 1))
    for s, cs in enumerate(c):
        for j, a in enumerate(_falling_poly(s)): out[j] += cs * a / fN[s]
    return out
def _shift(p, t, sign):
    d = len(p) - 1; out = [F(0)] * (d + 1)
    for i, a in enumerate(p):
        for k in range(i + 1): out[k] += a * comb(i, k) * t ** (i - k) * sign ** k
    return out
def _bern_min(p, a, b):
    d = len(p) - 1; h = b - a; e = [F(0)] * (d + 1)
    for s, cs in enumerate(p):
        for k in range(s + 1): e[k] += cs * comb(s, k) * a ** (s - k) * h ** k
    return min(sum(F(comb(j, k), comb(d, k)) * e[k] for k in range(j + 1)) for j in range(d + 1))
def _nonneg_integers_halfline(q):
    """Q(y) >= 0 for every integer y >= 0 (Bernstein subdivision, exact)."""
    while len(q) > 1 and q[-1] == 0: q = q[:-1]
    if all(a >= 0 for a in q): return True
    if q[-1] < 0: return False
    Y = 1 + max(abs(a / q[-1]) for a in q[:-1]); stack = [(F(0), F(Y))]
    while stack:
        a, b = stack.pop()
        if _bern_min(q, a, b) >= 0: continue
        if b - a < 1:
            lo = -((-a.numerator) // a.denominator); hi = b.numerator // b.denominator
            if any(sum(c * y ** i for i, c in enumerate(q)) < 0 for y in range(lo, hi + 1)): return False
            continue
        m = (a + b) / 2; stack += [(a, m), (m, b)]
    return True
def check_integers(d):
    """every piece polynomial >= 0 at all integers outside {0..N}: validity against integer-supported laws"""
    N = d["N"]
    for piece in d["pieces"]:
        p = _to_power([fr(v) for v in piece["c"]], N)
        if not (_nonneg_integers_halfline(_shift(p, F(-1), -1)) and _nonneg_integers_halfline(_shift(p, F(N + 1), 1))):
            return False
    return True

def _stirling2(n):
    S = [[0] * (n + 1) for _ in range(n + 1)]; S[0][0] = 1
    for i in range(1, n + 1):
        for k in range(1, i + 1): S[i][k] = k * S[i - 1][k] + S[i - 1][k - 1]
    return S
def check_pvalue(d):
    """Robust one-sided p-value of an observed count x at order r (Section 5 and Appendix D).
    side 'lower': W_r(1{T>=x}, q) with q = L;  side 'upper': W_r(1{T<=x}, q) with q = U.
    Upper bound: a polynomial pi(t) = sum_k b_k t^k >= phi(t) on 0..N, whose expectation under any law with the
    first r factorial moments of Bin(N,q) is sum_k b_k E T^k.  Lower bound (if present): an exact law in Pi_r(q)."""
    N, r, q = d["N"], d["r"], fr(d["q"])
    L, U, p0, alpha = CONTRACTS[d["contract"]]
    assert fr(d["alpha"]) == alpha, "level does not match the contract"
    if d["side"] == "lower":
        x = d["x"]; assert q == L, "lower-null p-value must be evaluated at L"; phi = lambda t: 1 if t >= x else 0
    elif d["side"] == "upper":
        x = d["x"]; assert q == U, "upper-null p-value must be evaluated at U"; phi = lambda t: 1 if t <= x else 0
    else:
        c1, c2 = d["interval"]; assert q in (L, U), "boundary size must be evaluated at L or U"
        phi = lambda t: 1 if c1 <= t <= c2 else 0
    b = [fr(v) for v in d["poly_power_coeffs"]]
    D = 1
    for v in b: D = D * v.denominator // gcd(D, v.denominator)
    B = [int(v * D) for v in b]
    for t in range(N + 1):
        val = 0
        for k in range(len(B) - 1, -1, -1): val = val * t + B[k]
        assert val >= phi(t) * D, f"polynomial fails to dominate at t={t}"
    S2 = _stirling2(len(b) - 1); ff = [F(1)]
    for s in range(1, len(b)): ff.append(ff[-1] * (N - s + 1) * q)
    assert len(b) - 1 <= r
    upper = sum(b[k] * sum(S2[k][s] * ff[s] for s in range(k + 1)) for k in range(len(b)))
    lower = None
    if "law" in d:
        w = {int(t): fr(v) for t, v in d["law"].items()}
        assert all(v >= 0 for v in w.values()) and all(0 <= t <= N for t in w)
        for s in range(r + 1):
            assert sum(v * F(falling(t, s), falling(N, s)) for t, v in w.items()) == q ** s, f"moment {s} fails"
        lower = sum(v for t, v in w.items() if phi(t))
    return lower, upper

def check_nasa(d):
    """NASA subsampled designs (Appendix F): n independent channels of m windows, N = n m.
    (i)  independence gate [c1, c2] of exact TOST, checked with exact binomial tails;
    (ii) order-4 gate from robust p-value certificates at its endpoints (the p-values are monotone in x);
    (iii) attacks: a law on the channel count K with support <= 3, E K = m q and E K(K-1) = m(m-1) q^2, q = L or U.
         Windows of a channel are exchangeable given K and channels are independent, so the vector is pairwise
         independent with Bernoulli(q) marginals.  The exact tail of the n-fold convolution at the count t must exceed alpha."""
    L, U, p0, alpha = CONTRACTS[d["contract"]]
    n, m = d["clusters"], d["cluster_size"]; N = n * m; assert d["N"] == N
    c1, c2 = d["iid_gate"]
    ln, ld = binom_int(N, L); un, ud = binom_int(N, U)
    upL = lambda t: F(sum(ln[t:]), ld)            # P_L(T >= t)
    loU = lambda t: F(sum(un[:t + 1]), ud)        # P_U(T <= t)
    assert upL(c1) <= alpha < upL(c1 - 1) and loU(c2) <= alpha < loU(c2 + 1), "independence gate endpoints"
    got = {}
    for rec in d["r4_records"]:
        assert rec["r"] == 4 and rec["N"] == N and rec["contract"] == d["contract"]
        lo, up = check_pvalue(rec)
        got[(rec["side"], rec["x"])] = "cert" if up <= alpha else ("abst" if lo is not None and lo > alpha else "open")
    if d["r4_gate"] is not None:
        d1, d2 = d["r4_gate"]
        assert got.get(("lower", d1)) == "cert" and got.get(("lower", d1 - 1)) == "abst", "order-4 lower endpoint"
        assert got.get(("upper", d2)) == "cert" and got.get(("upper", d2 + 1)) == "abst", "order-4 upper endpoint"
    else:
        s = d["r4_empty_split"]
        assert got.get(("lower", s - 1)) == "abst" and got.get(("upper", s)) == "abst", "order-4 gate empty"
    seen = set()
    for a in d["attacks"]:
        t = a["t"]; assert c1 <= t <= c2 and t not in seen; seen.add(t)
        q = L if a["side"] == "lower" else U
        S = a["support"]; w = [fr(v) for v in a["weights"]]
        assert len(S) == len(w) <= 3 and all(0 <= k <= m for k in S) and all(v >= 0 for v in w)
        assert sum(w) == 1 and sum(k * v for k, v in zip(S, w)) == m * q
        assert sum(k * (k - 1) * v for k, v in zip(S, w)) == m * (m - 1) * q * q, "zero within-channel correlation"
        D = 1
        for v in w: D = D * v.denominator // gcd(D, v.denominator)
        pmf = [0] * (m + 1)
        for k, v in zip(S, w): pmf[k] = int(v * D)
        dist = [1]
        for _ in range(n):
            new = [0] * (len(dist) + m)
            for i, x in enumerate(dist):
                if x:
                    for k in S: new[i + k] += x * pmf[k]
            dist = new
        tail = F(sum(dist[t:]) if a["side"] == "lower" else sum(dist[:t + 1]), D ** n)
        assert tail == fr(a["tail"]) and tail > alpha, "attack tail"
    assert seen | set(d["unresolved_counts"]) == set(range(c1, c2 + 1)) and not (seen & set(d["unresolved_counts"]))
    return (c1, c2), d["r4_gate"], sorted(seen)

def _ranges(xs):
    out, xs = [], sorted(xs)
    for x in xs:
        if out and x == out[-1][1] + 1: out[-1][1] = x
        else: out.append([x, x])
    return ", ".join(f"{a}-{b}" if a < b else f"{a}" for a, b in out) or "none"

if __name__ == "__main__":
    integers = "--integers" in sys.argv
    for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        d = json.load(open(path))
        if isinstance(d, dict) and "nasa_designs" in d:   # NASA subsampled designs
            for des in d["nasa_designs"]:
                g, g4, att = check_nasa(des)
                print(f"{path}: NASA {des['dataset']:4s} {des['clusters']}x{des['cluster_size']} N={des['N']}: independence gate {g[0]}-{g[1]}, "
                      f"order-4 gate {'empty' if g4 is None else f'{g4[0]}-{g4[1]}'}, overturned by pairwise cluster laws: {_ranges(att)}  VERIFIED")
            continue
        if isinstance(d, list):                      # robust p-value certificates of the applications
            res = {}
            for rec in d:
                lo, up = check_pvalue(rec); al = fr(rec["alpha"])
                k = (rec["case"], rec["r"]); cur = res.setdefault(k, [F(0), F(0), al])
                cur[0] = max(cur[0], up)
                if lo is not None: cur[1] = max(cur[1], lo)
            gates = {}
            for rec in d:
                if "gate" in rec and rec["case"] not in gates:   # exact nominal retention of a deterministic gate
                    c1, c2 = rec["gate"]; sides = {(s["side"], s["x"]) for s in d if s["case"] == rec["case"]}
                    assert sides == {("lower", c1), ("upper", c2)}, "gate needs both endpoint p-values"
                    b0n, b0d = binom_int(rec["N"], CONTRACTS[rec["contract"]][2])
                    gates[rec["case"]] = F(sum(b0n[c1:c2 + 1]), b0d)
            if all(rec["side"] == "interval" for rec in d):     # boundary sizes of fixed gates (Table 3)
                for rec in d:
                    lo, up = check_pvalue(rec)
                    print(f"{path}: {rec['case']:30s} r={rec['r']} q={float(fr(rec['q'])):.3f} gate {rec['interval']}: "
                          f"size in [{float(lo):.7f}, {float(up):.7f}]  VERIFIED")
                continue
            for (case, r), (up, lo, al) in res.items():
                if case in gates:
                    ok = up <= al and gates[case] >= RHO
                    print(f"{path}: {case:28s} gate valid (max half-line p-value <= {float(up):.6f}), retention={float(gates[case]):.6f}  {'VERIFIED' if ok else 'FAILED'}")
                    continue
                dec = "CERTIFY" if up <= al else ("ABSTAIN" if lo > al else "unresolved")
                print(f"{path}: {case:18s} r={r:2d}  max robust p-value in [{float(lo):.6f}, {float(up):.6f}]  {dec}  VERIFIED")
            continue
        name = path.split("/")[-1].split("_")[0]
        if "witnesses" in d:
            ret, out = check_witness(d, CONTRACTS[name][2])
            print(f"{path}: WITNESS N={d['N']} r={d['r']}  boundary errors <= alpha, retention={float(ret):.6f}; interior errors " +
                  ", ".join(f"p={q:.5f}: {v:.4f} ({k:.1f} x alpha)" for q, v, k in out) + "  VERIFIED")
            continue
        L, U, p0, alpha = CONTRACTS[name]
        if "laws" in d:
            ok, bound = check_lower(d, L, U, p0, alpha)
            print(f"{path}: LOWER N={d['N']} r={d['r']}  bound={float(bound):.9f}  {'VERIFIED' if ok else 'FAILED'}")
        else:
            ok, ret, worst, k = check_upper(d, L, U, p0, alpha)
            extra = ""
            if integers:
                extra = "  valid on all integers: " + ("YES" if check_integers(d) else "no")
            print(f"{path}: UPPER N={d['N']} r={d['r']}  retention={float(ret):.9f}  max size bound={float(worst):.9f}  pieces={k}  VERIFIED{extra}")
