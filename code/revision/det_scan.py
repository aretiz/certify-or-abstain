import sys, json, time
from det import *
from scipy.stats import binom
CON = {"primary":(0.025,0.075,0.01), "alpha05":(0.025,0.075,0.05), "narrow":(0.03,0.07,0.01), "wide":(0.02,0.08,0.01)}
NSTAR = {("primary",5):1498,("primary",4):1518,("primary",3):7958,("primary",2):8173,
         ("alpha05",5):768,("alpha05",4):774,("alpha05",3):1589,("alpha05",2):1648,
         ("narrow",5):2277,("narrow",4):2311,("narrow",3):11737,("narrow",2):12002,
         ("wide",5):1078,("wide",4):1090,("wide",3):5832,("wide",2):6021}
con, r = sys.argv[1], int(sys.argv[2]); L, U, a = CON[con]; p0 = 0.05; rho = 0.75
n0 = NSTAR[(con, r)]
def g(N): return halfline_gate(N, r, L, U, p0, a)
t0 = time.time()
# geometric search for an N with retention >= rho, then bisection, then exhaustive downward window
lo, hi = n0, n0
while g(hi)[0] < rho: lo, hi = hi, int(hi*1.25)+1
while hi - lo > 1:
    mid = (lo+hi)//2
    if g(mid)[0] >= rho: hi = mid
    else: lo = mid
Nbest = hi
window = 150 if r <= 3 else 10**9
start = max(n0, Nbest - window)
first = None
for N in range(start, Nbest+1):
    ret, gate = g(N)
    if ret >= rho: first = (N, ret, gate); break
N, ret, gate = first
c1g = gate[0]
bi = best_interval(N, r, L, U, p0, a, c1range=(c1g-12, c1g+4) if r <= 3 else None)
bprev = best_interval(N-1, r, L, U, p0, a, c1range=(c1g-12, c1g+4) if r <= 3 else None)
out = dict(contract=con, r=r, Nstar_rand=n0, N_det=N, gate=gate, retention=ret, scan_start=start, exhaustive=(start==n0),
           best_interval_at_Ndet=[bi[0], bi[1]], best_interval_at_Ndet_minus1=[bprev[0], bprev[1]], secs=time.time()-t0)
print(json.dumps(out), flush=True)
json.dump(out, open(f"det_{con}_r{r}.json","w"))
