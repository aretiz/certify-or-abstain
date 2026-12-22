# smallest N at which the deterministic one-sided order-4 gate reaches retention 0.75
import numpy as np
from momentlp import ff_matrix, primal
from scipy.stats import binom
L,U,P0,AL=0.025,0.075,0.05,0.01
def gate(N, r=4):
    M = ff_matrix(N, r)
    def pm(x):
        phi=np.zeros(N+1); phi[x:]=1; return primal(phi,M,L)[0]
    def pp(x):
        phi=np.zeros(N+1); phi[:x+1]=1; return primal(phi,M,U)[0]
    lo=int(N*0.037); 
    while pm(lo)>AL: lo+=1
    while lo>0 and pm(lo-1)<=AL: lo-=1
    hi=int(N*0.055)
    while pp(hi)>AL: hi-=1
    while pp(hi+1)<=AL: hi+=1
    return lo,hi,binom.cdf(hi,N,P0)-binom.cdf(lo-1,N,P0)
hits=[]
for N in range(1518,1997):
    lo,hi,ret=gate(N)
    if ret>=0.75: hits.append((N,lo,hi,ret))
print("N with one-sided gate retention>=0.75 in [1518,1996]:", hits[:10])
