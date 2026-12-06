import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0])
from check import r_of
des=json.loads(sys.argv[1])
for lo,hi in [(1e-4,1),(1,3),(3,5),(5,10),(10,20),(20,35),(35,50)]:
    g=np.linspace(lo,hi,20001); a=np.abs(r_of(des,g))
    i=a.argmax(); print(f"[{lo},{hi}] max|r|={a.max():.6f} at {g[i]:.4f}  min|r|={a.min():.4f}  maxR_dB={20*np.log10(a.max()):.2f}")
