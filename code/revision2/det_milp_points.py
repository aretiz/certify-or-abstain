import sys, json, numpy as np
from det_milp import best_det
r = int(sys.argv[1]); Ns = [int(x) for x in sys.argv[2:]]; out = {}
for N in Ns:
    v, ex, st, phi = best_det(N, r); acc = np.nonzero(phi)[0]
    out[N] = dict(best=v, status=int(st), accept=[int(acc.min()), int(acc.max())] if len(acc) else None,
                  contiguous=bool(len(acc) and acc.max() - acc.min() + 1 == len(acc)))
    print(N, out[N], flush=True)
json.dump(out, open(f'det_milp_points_r{r}.json', 'w'))
