import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from fractions import Fraction as F
from wexact2 import W_bounds
L,U,A=F(1,40),F(3,40),F(1,100)
def pl(N,x,r=4):
    phi=np.zeros(N+1,dtype=int); phi[x:]=1; return W_bounds(phi,N,r,L)
def pu(N,x,r=4):
    phi=np.zeros(N+1,dtype=int); phi[:x+1]=1; return W_bounds(phi,N,r,U)
out={}
for n in (22,42):
  for m in (30,40,50):
    N=n*m; g=json.load(open('nasa_c2_float.json'))[f"{'MSL' if n==22 else 'SMAP'}_m{m}"]['iid_gate']
    lo_end=None; hi_end=None; amb=[]
    for x in range(g[0], g[1]+1):
        l,u=pl(N,x)
        if u<=A: lo_end=x; break
        if l is None or l<=A: amb.append(('L',x,l,u))
    for x in range(g[1], g[0]-1, -1):
        l,u=pu(N,x)
        if u<=A: hi_end=x; break
        if l is None or l<=A: amb.append(('U',x,l,u))
    print(n,m,N,'iid',g,'r4 gate',lo_end,hi_end,'ambiguous',[(a,b,float(c) if c else None,float(d)) for a,b,c,d in amb],flush=True)
    out[f'{n}_{m}']={'N':N,'iid_gate':g,'r4_gate':[lo_end,hi_end]}
json.dump(out,open('nasa_r4gate.json','w'),indent=1)
