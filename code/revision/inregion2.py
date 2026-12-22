import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, identity
from momentlp import ff_matrix, binom_pmf, primal
import sys as _s
N, r, L, U, p0, AL = int(_s.argv[1]), int(_s.argv[2]), float(_s.argv[3]), float(_s.argv[4]), 0.05, float(_s.argv[5])
M = ff_matrix(N, r); b0 = binom_pmf(N, p0); N1 = N+1
allowed = np.array([(L < t/N < U) for t in range(N1)])
def lp(obj, ret_min=None):
    """max obj.phi s.t. boundary validity at L,U (dual-embedded), phi supported in (LN,UN), [retention >= ret_min]."""
    rows=[]; rhs=[]; nv = N1 + 2*(r+1)
    for k,q in enumerate((L,U)):
        qs=q**np.arange(r+1); B=csr_matrix(-(M/qs[:,None]).T)
        pads=[csr_matrix((N1,k*(r+1))), csr_matrix((N1,(1-k)*(r+1)))]
        rows.append(hstack([identity(N1,format='csr'), pads[0], B, pads[1]])); rhs.append(np.zeros(N1))
        row=np.zeros(nv); row[N1+k*(r+1):N1+(k+1)*(r+1)]=1; rows.append(csr_matrix(row)); rhs.append([AL])
    if ret_min is not None:
        row=np.zeros(nv); row[:N1]=-b0; rows.append(csr_matrix(row)); rhs.append([-ret_min])
    A=vstack(rows,format='csr'); b=np.concatenate([np.atleast_1d(v) for v in rhs])
    c=np.concatenate([-obj, np.zeros(2*(r+1))])
    bnds=[(0, 1 if allowed[t] else 0) for t in range(N1)]+[(None,None)]*(2*(r+1))
    res=linprog(c,A_ub=A,b_ub=b,bounds=bnds,method='highs')
    return res.x[:N1] if res.status==0 else None
phi0 = lp(b0)
print("in-region optimal retention", b0@phi0)
best=(0,None)
for q in [L*f for f in (0.16,0.32,0.48,0.64,0.8,0.92,0.96,0.99)] + [U*f for f in (1.01,1.04,1.07,1.13,1.2,1.33,1.6,2.0,2.7)]:
    phi=phi0.copy(); val=None
    for it in range(15):
        v, w = primal(np.clip(phi,0,1), M, q)
        phin = lp(w, ret_min=0.75)
        if phin is None: break
        vn,_ = primal(np.clip(phin,0,1), M, q)
        if val is not None and vn <= val + 1e-9: phi = phin; val = vn; break
        phi, val = phin, vn
    print(f"q={q}: max interior error found {val:.5f}  ({val/AL:.2f} alpha)", flush=True)
    if val > best[0]: best=(val,q)
print("best", best)
