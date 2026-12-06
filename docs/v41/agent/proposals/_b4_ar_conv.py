import sys, math; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
from _b4_ar_sumrule import rhs


def integ(stack, es, nd, lo_f, nk, ntail, mid=50, exit_pec=False):
    r0 = 1.0 if exit_pec else abs((1 - math.sqrt(es)) / (1 + math.sqrt(es)))
    lo, hi = lo_f * nd, 1e7 * nd
    k = np.linspace(1.0 / (mid * nd), 1.0 / lo, nk)
    lam1 = 1.0 / k[::-1]
    u = np.linspace(math.log(mid * nd), math.log(hi), ntail)
    lam2 = np.exp(u)
    tot = 0.0
    for lam in (lam1, lam2):
        r = tmm.reflect(stack, lam, exit="pec" if exit_pec else {"eps": es})["r"]
        f = np.log(r0 / np.clip(np.abs(r), 1e-300, None))
        tot += float(np.trapezoid(f, lam))
    return tot


for des, es in (([{"material": "fr4_like", "d": 1.2}], 9.0), ([{"material": "ferrite_A", "d": 1.47}], 9.0),
                ([{"material": "fr4_like", "d": 3.0}], 1e12)):
    st = tmm.build_stack(des, CAT)
    nd = sum(math.sqrt(abs(tmm.static_value(l["eps"]) * tmm.static_value(l.get("mu", 1.0)))) * l["d"] for l in st)
    pec = es > 1e6
    R = 2 * math.pi**2 * tmm.stack_mu_static_thickness(st) if pec else rhs(st, es)
    for lo_f, nk, ntail, mid in ((1e-3, 400000, 20000, 50), (1e-3, 1600000, 80000, 50), (1e-4, 1600000, 80000, 50), (1e-3, 400000, 20000, 500), (1e-3, 400000, 200000, 5)):
        L = integ(st, es, nd, lo_f, nk, ntail, mid, exit_pec=pec)
        print(des[0]["material"], es, lo_f, nk, ntail, mid, "ratio", round(L / R, 6), flush=True)
