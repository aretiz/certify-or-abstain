import numpy as np, json
from scipy.stats import binom
from momentlp import ff_matrix, primal
L,U=0.025,0.075
N=943; out={}
lo=np.round(np.arange(0.006,0.025+1e-12,0.00025),6); hi=np.round(np.arange(0.075,0.140+1e-12,0.0005),6)
M4=ff_matrix(N,4); M2=ff_matrix(N,2)
for name,(c1,c2) in (("tost",(36,52)),("cp",(38,50))):
    phi=np.zeros(N+1); phi[c1:c2+1]=1
    d={}
    for side,qs in (("lo",lo),("hi",hi)):
        d[side]=dict(q=qs.tolist(),
                     iid=[float(binom.cdf(c2,N,q)-binom.cdf(c1-1,N,q)) for q in qs],
                     w4=[float(primal(phi,M4,q)[0]) for q in qs],
                     w2=[float(primal(phi,M2,q)[0]) for q in qs])
    out[name]=d; print(name, "max w4", max(d['lo']['w4']+d['hi']['w4']), "max w2", max(d['lo']['w2']+d['hi']['w2']), flush=True)
json.dump(out,open("fig3_data.json","w"))
