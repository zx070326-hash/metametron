import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0] if "/" in __file__ else ".")
from check import r_of, r_bare
f_in = np.linspace(3,5,401)
g = np.linspace(1.0, 50, 4000)
for m in ["fr4_like","ferrite_A","ferrite_B","lossy_dielectric_A"]:
    best=None
    for d in np.arange(0.2, 9.61, 0.02):
        des=[{"material":m,"d":float(d)}]
        R=np.abs(r_of(des,f_in))**2; rdb=10*np.log10(R.max())
        oob=(np.abs(r_of(des,g))-0.6).max()
        if best is None or rdb<best[0]: best=(rdb,d,oob)
    print(m, best)
