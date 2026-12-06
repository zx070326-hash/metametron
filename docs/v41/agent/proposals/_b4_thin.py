import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_gatecheck as gc
import numpy as np
mod = gc.load(Path(__file__).resolve().parent / "modules" / "b4-p05.py")
task = mod.make_task(mod.PARAMS)
for dthin in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 0.0):
    for order in ("front", "back"):
        des = [{"material": "fr4_like", "d": dthin}, {"material": "lossy_dielectric_A", "d": 0.97}]
        if order == "back":
            des = des[::-1]
        lhs, rhs = mod.bound_terms(task, des)
        print(dthin, order, round(lhs / rhs, 7), round(rhs, 5))
