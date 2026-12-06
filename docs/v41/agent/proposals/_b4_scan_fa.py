import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
f_lo, f_hi, r = 2.0, 3.0, -10.0
dn = d_nm(r, f_lo, f_hi)
print("d_nm", dn)
conds = [(0, "TE"), (15, "TE"), (15, "TM"), (30, "TE"), (30, "TM"), (45, "TE"), (45, "TM"), (60, "TE"), (60, "TM")]
print("d    eta   " + " ".join(f"{t}{p}" for t, p in conds))
for d in list(np.arange(4.30, 5.70, 0.05)):
    ws = [wdb([{"material": "ferrite_A", "d": float(d)}], f_lo, f_hi, 201, t, p) for t, p in conds]
    print(f"{d:.2f} {dn/d:.3f} " + " ".join(f"{w:6.2f}" for w in ws))
