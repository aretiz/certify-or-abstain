import sys; sys.set_int_max_str_digits(0)
import numpy as np, json
from fractions import Fraction as F
from momentlp import ff_matrix, primal, dual
from dual_embed import robust_lp
from certify import binom_exact_int, poly_int_values, exact_law
from scipy.optimize import minimize_scalar

def exact_size(phi_f, N, r, q):
    """exact witness: law in L_r(q) and exact E[phi] (phi rationalised from floats)."""
    M = ff_matrix(N, r)
    v, w = primal(phi_f, M, float(q))
    law = exact_law(w, N, r, q)
    phiQ = {x: F(float(phi_f[x])) for x in law}
    return sum(phiQ[x] * p for x, p in law.items()), law

def exact_upper(phi_f, N, r, q):
    M = ff_matrix(N, r)
    c = dual(phi_f, M, float(q))
    c = [F(float(v)) for v in c]
    vals, den = poly_int_values(c, N, r)
    phiQ = [F(float(v)) for v in phi_f]
    worst = max(F(0), max(phiQ[x] - F(vals[x], den) for x in range(N + 1)))
    c[0] += worst
    return sum(c[s] * F(q) ** s for s in range(r + 1)), c, vals, den

def locmax(phi, M, a, b):
    res = minimize_scalar(lambda q: -primal(phi, M, q)[0], bounds=(a, b), method="bounded", options=dict(xatol=1e-7))
    return res.x, -res.fun

out = {}
def study(tag, N, r, L, U, p0, alpha, eps, lo_rng, hi_rng):
    o = robust_lp(N, [float(L), float(U)], alpha=float(alpha), p0=float(p0), r=r, eps=eps)
    phi = np.clip(o['phi'], 0, 1); phi[phi < 1e-13] = 0
    M = o['M']
    bL = float(exact_upper(phi, N, r, L)[0]); bU = float(exact_upper(phi, N, r, U)[0])
    res = dict(N=N, r=r, retention=o['V'], boundary_size_L=bL, boundary_size_U=bU)
    for side, (a, b) in (("lower", lo_rng), ("upper", hi_rng)):
        qs, vs = locmax(phi, M, a, b)
        qr = F(round(qs * 10**5), 10**5)
        val, law = exact_size(phi, N, r, qr)
        res[side] = dict(q=float(qr), size=float(val), ratio=float(val / alpha), support=[min(law), max(law)], atoms=len(law))
    out[tag] = res
    print(tag, json.dumps(res))
    return phi, M

# (1) headline contract: solver vertex vs minimal-mass rule at N = 1518
phiB, M = study("baseline_vertex_N1518", 1518, 4, F(1,40), F(3,40), F(1,20), F(1,100), 0.0, (0.002, 0.025), (0.075, 0.2))
phiA, _ = study("baseline_minmass_N1518", 1518, 4, F(1,40), F(3,40), F(1,20), F(1,100), 1e-9, (0.002, 0.025), (0.075, 0.2))
# free counts for the minimal-mass rule
cL = exact_upper(phiA, 1518, 4, F(1,40)); cU = exact_upper(phiA, 1518, 4, F(3,40))
piL = [F(v, cL[3]) for v in cL[2]]; piU = [F(v, cU[3]) for v in cU[2]]
free = [x for x in range(1519) if piL[x] >= 1 and piU[x] >= 1]
runs = []
for x in free:
    if runs and x == runs[-1][1] + 1: runs[-1][1] = x
    else: runs.append([x, x])
print("free counts (pi_L>=1 and pi_U>=1) for minimal-mass rule at N=1518:", runs)
out["free_runs_N1518"] = runs
# (2) alpha = 0.05 contract, minimal-mass rule at N = 774
study("alpha05_minmass_N774", 774, 4, F(1,40), F(3,40), F(1,20), F(1,20), 1e-9, (0.002, 0.025), (0.075, 0.2))
# (3) wide contract r=5, minimal-mass rule at N = 1078
study("wide_r5_minmass_N1078", 1078, 5, F(1,50), F(2,25), F(1,20), F(1,100), 1e-9, (0.003, 0.02), (0.08, 0.2))
# (4) i.i.d. gate at N=943 under r=4, exact boundary witnesses
N=943; M=ff_matrix(N,4); phi=np.zeros(N+1); phi[36:53]=1
for q in (F(1,40), F(3,40)):
    val, law = exact_size(phi, N, 4, q)
    print("iid gate N=943 [36,52] at q=", float(q), "exact size", float(val), "support", sorted(law))
    out[f"iid_gate_q{float(q)}"] = dict(size=float(val), support=sorted(law))
json.dump(out, open("sec3_results.json", "w"), indent=1)
np.save("phi_vertex_1518.npy", phiB); np.save("phi_minmass_1518.npy", phiA)
