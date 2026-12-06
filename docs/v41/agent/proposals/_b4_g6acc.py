import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import agent_gatecheck as gc
import numpy as np
mod = gc.load(Path(__file__).resolve().parent / "modules" / "b4-p05.py")
tmm = mod.tmm
task = mod.make_task(mod.PARAMS); es = 16.0


def integ(stack, nk, nu, lmin_f, lmid_f, simpson=False):
    r0 = mod._r0(es)
    nd = max(mod._optical_scale(stack, 1e-3), mod._optical_scale(stack, 1e3))
    lam_min, lam_mid, lam_max = lmin_f * nd, lmid_f * nd, 1e7 * nd
    k = np.linspace(1.0 / lam_mid, 1.0 / lam_min, nk)
    lam1 = 1.0 / k[::-1]
    f1 = np.log(r0 / np.clip(np.abs(mod._refl(stack, lam1, es)["r"]), 1e-300, None))
    u = np.linspace(math.log(lam_mid), math.log(lam_max), nu)
    lam2 = np.exp(u)
    f2 = np.log(r0 / np.clip(np.abs(mod._refl(stack, lam2, es)["r"]), 1e-300, None))
    # integrate region 1 in k: int f dlam = int f / k^2 dk
    g1 = (f1 / lam1 ** -2)[::-1] if False else None
    kk = 1.0 / lam1
    a1 = float(np.trapezoid(f1 * lam1 ** 2 * 1.0, -kk)) if False else float(np.trapezoid(f1, lam1))
    if simpson:
        from scipy.integrate import simpson as S
        a1 = float(-S(f1 * lam1 ** 2, x=kk))
        a2 = float(S(f2 * lam2, x=u))
    else:
        a2 = float(np.trapezoid(f2 * lam2, u))
    tail_hi = float(np.mean(f1[: len(f1) // 20])) * lam_min
    tail_lo = float(f2[-1]) * lam_max
    return a1, a2, tail_hi, tail_lo


for des in ([{"material": "ferrite_A", "d": 14.168}], [{"material": "ferrite_A", "d": 11.352}], [{"material": "lossy_dielectric_A", "d": 1.125}],
            [{"material": "fr4_like", "d": 0.26}]):
    st = tmm.build_stack(des, mod.CATALOG)
    rhs = 2 * math.pi**2 * mod._weight_sum(st, es)
    for args in ((200001, 60001, 1e-3, 4.0, False), (200001, 60001, 1e-3, 4.0, True), (800001, 60001, 1e-3, 4.0, False), (200001, 240001, 1e-3, 4.0, False),
                 (200001, 60001, 1e-3, 1.0, False), (200001, 60001, 1e-3, 1.0, True), (400001, 60001, 1e-4, 1.0, True)):
        a1, a2, th, tl = integ(st, *args)
        print(des[0]["material"][:8], args, "ratio", round((a1 + a2 + th + tl) / rhs, 7), "parts", round(a1 / rhs, 5), round(a2 / rhs, 5), round(th / rhs, 6), round(tl / rhs, 7), flush=True)
