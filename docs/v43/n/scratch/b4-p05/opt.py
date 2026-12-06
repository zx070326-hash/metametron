"""Enumerate material orderings (len 1-3), DE on thicknesses; objective = in-band max R dB with OOB penalty."""
import sys, itertools, numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0])
from check import r_of
from scipy.optimize import differential_evolution
f_in = np.linspace(3,5,201)
g = np.concatenate([np.linspace(0.05, 50, 1500)])
MATS = ["foam","fr4_like","lossy_dielectric_A","ferrite_A","ferrite_B"]
DMAX = 9.4
def obj(x, seq):
    d = np.asarray(x)
    tot = d.sum()
    des = [{"material":m,"d":float(t)} for m,t in zip(seq,d)]
    R = np.abs(r_of(des,f_in))**2
    v = 10*np.log10(R.max())
    oob = (np.abs(r_of(des,g))-0.6).max()
    pen = 0.0
    if tot > DMAX: pen += 100*(tot-DMAX)
    if oob > 0: pen += 1000*oob + 5
    return v + pen
res=[]
for L in (1,2,3):
    for seq in itertools.product(MATS, repeat=L):
        if any(seq[i]==seq[i+1] for i in range(L-1)): continue
        if L>1 and "foam" in seq[1:]: continue
        r = differential_evolution(obj, [(0.05,DMAX)]*L, args=(seq,), seed=1, maxiter=60, popsize=15, tol=1e-6, polish=True)
        res.append((r.fun, seq, [round(float(t),3) for t in r.x]))
res.sort()
for r in res[:25]: print(r)
