import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_std_check import *
t1 = task("near_bound_design", 2.0, 4.0, -10.0, 0.185)
w1 = [{"sheet_g": 1.188}, {"material": "foam", "d": 23.55}]
c1 = [[{"sheet_g": 1.1631}, {"material": "foam", "d": 24.4}],                    # unconstrained Salisbury optimum (over budget)
      [{"sheet_g": 1.16}, {"material": "foam", "d": t1["d_allowed"]}],           # b3-p01 sheet, spacer filled to the budget
      [{"sheet_g": 1.2288}, {"material": "foam", "d": 22.4}],                    # thinner than the single-sheet frontier
      [{"material": "ferrite_A", "d": 4.371}],
      [{"material": "fr4_like", "d": 5.9925}, {"material": "lossy_dielectric_A", "d": 7.7659}],
      [{"sheet_g": 1.188}, {"material": "foam", "d": 24.6}, {"material": "foam", "d": -1.0}]]
show("P1", t1, w1, c1)
t2 = task("near_bound_design", 2.0, 4.0, -10.0, 0.05)
w2 = [{"sheet_g": 1.163}, {"material": "foam", "d": 24.4}]
g73, w73 = sal_best_g(73.0, 2, 4)
print("3/4-wave salisbury", g73, w73)
c2 = [[{"sheet_g": 1.163}, {"material": "foam", "d": t2["d_allowed"]}],
      [{"sheet_g": round(g73, 4)}, {"material": "foam", "d": 73.0}],
      [{"material": "ferrite_A", "d": 4.371}],
      [{"sheet_g": 1.163}, {"material": "foam", "d": 24.4}, {"material": "foam", "d": 64.0}],
      [{"sheet_g": 1.163}, {"material": "foam", "d": 90.0}, {"material": "foam", "d": -65.6}]]
show("P2", t2, w2, c2)
t3 = task("near_bound_design", 4.0, 16.0, -10.0, 0.20)
w3 = [{"sheet_g": 0.6447}, {"material": "foam", "d": 7.3139}, {"sheet_g": 1.1005}, {"material": "foam", "d": 7.3144}]
s = t3["d_allowed"] / (7.3139 + 7.3144)
c3 = [[{"sheet_g": 1.729}, {"material": "foam", "d": 7.3142}],
      [{"sheet_g": 0.745}, {"material": "foam", "d": 6.3389}, {"material": "ferrite_A", "d": 3.079}],
      [{"material": "fr4_like", "d": 2.5683}, {"material": "lossy_dielectric_A", "d": 4.2224}],
      [{"material": "lossy_dielectric_A", "d": 4.0528}, {"material": "ferrite_A", "d": 0.5155}],
      [{"sheet_g": 0.6447}, {"material": "foam", "d": round(7.3139 * s, 4)}, {"sheet_g": 1.1005}, {"material": "foam", "d": round(7.3144 * s, 4) - 0.0001}],
      w3 + [{"material": "foam", "d": 2.0}],
      w3 + [{"material": "foam", "d": 3.0}, {"material": "foam", "d": -2.5}]]
show("P3", t3, w3, c3)
t6 = task("near_bound_design", 2.0, 3.0, -10.0, 0.63)
w6 = [{"material": "ferrite_A", "d": 4.59}]
c6 = [[{"material": "ferrite_A", "d": 4.76}],
      [{"material": "ferrite_A", "d": 4.40}],
      [{"sheet_g": 3.38}, {"material": "foam", "d": 4.6}],
      [{"material": "ferrite_B", "d": 4.6}],
      [{"material": "ferrite_A", "d": 4.95}, {"material": "foam", "d": -0.4}],
      [{"material": "ferrite_A", "d": 4.59}, {"material": "foam", "d": 0.1}]]
show("P6", t6, w6, c6)
for name in ("magnetic", "magnetic_sheet", "ferriteAB", "mag2_sheet"):
    des, w = ag.search(name, 2.0, 3.0, t6["d_allowed"], seed=3, maxiter=60, popsize=12, n=48)
    print("P6 family", name, round(w, 3), [{k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()} for e in des])
