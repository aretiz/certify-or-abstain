import numpy as np, json
from kappa import tails, nominal, gate, L, U, AL
from kappa2 import icx_bound
G, m, k = 180, 50, 0.68
def ret(g):
    return 0.0 if g is None or g[0] > g[1] else float(nominal(m, k, G)[g[0]:g[1]+1].sum())
ga = gate(tails(m, k, G, L, 'lower'), tails(m, k, G, U, 'upper'))          # optimistic (necessary) gate
gb = gate(icx_bound(m, k, G, L, 'lower'), icx_bound(m, k, G, U, 'upper'))  # sufficient gate
print('G=180 kappa=.68: attack gate', ga, 'retention upper bound', round(ret(ga), 4), '| sufficient gate', gb, round(ret(gb), 4))
# nominal law alone: probability that the observed rate falls in (L,U) at all
d = nominal(m, k, G); N = G * m; t = np.arange(N + 1)
print('P_nominal(L < T/N < U) =', round(float(d[(t > N * L) & (t < N * U)].sum()), 4))
from kappa import req
print('necessary G at kappa=.68 (half-line gates):', req(m, k, 'lo'))
