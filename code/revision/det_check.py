import sys, json, time
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det import best_interval, halfline_gate
CON = {"primary":(0.025,0.075,0.01), "alpha05":(0.025,0.075,0.05), "narrow":(0.03,0.07,0.01), "wide":(0.02,0.08,0.01)}
con, r = sys.argv[1], int(sys.argv[2]); L, U, a = CON[con]
d = json.load(open(f"det_{con}_r{r}.json")); n0, nd = d["Nstar_rand"], d["N_det"]
worst = (0, None); t0 = time.time()
for N in range(n0, nd):
    g = halfline_gate(N, r, L, U, 0.05, a)
    c1 = g[1][0]
    bi = best_interval(N, r, L, U, 0.05, a, c1range=(c1-12, c1+12))
    if bi[0] > worst[0]: worst = (bi[0], N, bi[1])
    if bi[0] >= 0.75: print("FOUND interval reaching target below N_det:", N, bi, flush=True)
out = dict(contract=con, r=r, range=[n0, nd-1], best_interval_retention_max=worst, secs=time.time()-t0)
json.dump(out, open(f"detcheck_{con}_r{r}.json", "w")); print(out, flush=True)
