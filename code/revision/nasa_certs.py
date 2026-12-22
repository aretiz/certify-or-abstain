"""Exact NASA design certificates: independence gates, order-4 gates, cluster-structured pairwise attacks."""
import sys, json, time; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); sys.set_int_max_str_digits(0)
import numpy as np
from fractions import Fraction as F
from nasa_c2 import design, exact_tail, L, U, ALPHA
from wexact2 import W_bounds
fr = lambda v: [v.numerator, v.denominator]
R4 = json.load(open('nasa_r4gate.json'))

def prec(N, x, side, r=4, want='cert'):
    t = np.arange(N+1)
    q, phi = (L, (t >= x).astype(float)) if side == 'lower' else (U, (t <= x).astype(float))
    lo, up, b, law = W_bounds(phi, N, r, q, cert=True)
    rec = dict(case=f'NASA N={N} x={x} {side}', N=N, x=x, r=r, side=side, q=fr(q), alpha=fr(ALPHA), contract='baseline',
               poly_power_coeffs=[fr(v) for v in b], upper=float(up))
    if law is not None: rec.update(law={str(k): fr(v) for k, v in law.items()}, lower=float(lo))
    if want == 'cert': assert up <= ALPHA, (N, x, side, float(up))
    else: assert law is not None and lo > ALPHA, (N, x, side, lo)
    return rec

out = []
for name, n in (('MSL', 22), ('SMAP', 42)):
    for m in (30, 40, 50):
        t0 = time.time(); r = design(n, m); N = n*m; c1, c2 = r['iid_gate']
        d1, d2 = R4[f'{n}_{m}']['r4_gate']
        rec = dict(dataset=name, clusters=n, cluster_size=m, N=N, contract='baseline', iid_gate=[c1, c2])
        recs = []
        if d2 is not None and d1 <= d2:
            rec['r4_gate'] = [d1, d2]
            recs += [prec(N, d1, 'lower'), prec(N, d1-1, 'lower', want='abst'), prec(N, d2, 'upper'), prec(N, d2+1, 'upper', want='abst')]
        else:
            rec['r4_gate'] = None
            recs += [prec(N, d1-1, 'lower', want='abst'), prec(N, d1, 'upper', want='abst')]
            rec['r4_empty_split'] = d1
        rec['r4_records'] = recs
        attacks, unresolved = [], []
        for t in range(c1, c2+1):
            vl, vu = r['best']['lower'][0][t], r['best']['upper'][0][t]
            side = 'lower' if vl >= vu else 'upper'
            val, idx, V = r['best'][side][0][t], r['best'][side][1][t], r['best'][side][2]
            if val <= float(ALPHA)*(1+1e-9): unresolved.append(t); continue
            S, w = V[idx]; tail = exact_tail(S, w, n, t, side)
            assert tail > ALPHA
            attacks.append(dict(t=t, side=side, support=list(S), weights=[fr(x) for x in w], tail=fr(tail), tail_float=float(tail)))
        rec['attacks'] = attacks; rec['unresolved_counts'] = unresolved
        out.append(rec)
        print(name, m, 'iid', [c1, c2], 'r4', rec['r4_gate'], 'attacks', len(attacks), 'unresolved', unresolved[:1], unresolved[-1:], '%.1fs' % (time.time()-t0), flush=True)
json.dump({'description': 'NASA SMAP/MSL subsampled designs: independence gates, order-4 gates and cluster-structured pairwise attacks (Appendix F)',
           'alpha': [1, 100], 'nasa_designs': out}, open('nasa_designs.json', 'w'))
# run order: nasa_c2.py, nasa_r4gate.py, nasa_certs.py (from this directory); copy nasa_designs.json to certs/
