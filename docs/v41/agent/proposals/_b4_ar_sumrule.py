"""Scratch (batch 4): numerical check of a substrate-backed (no PEC) Rozanov-type sum rule.
Claim: passive causal stack on a lossless half-space eps_sub > 1 (normal incidence, no static conductivity):
    int_0^inf ln(|r0|/|r(lam)|) dlam = 2 pi^2 sum_i d_i (mu_s,i eps_sub - eps_s,i)/(eps_sub - 1)  - (zero terms >= 0)
with r0 = (1 - sqrt(eps_sub))/(1 + sqrt(eps_sub))."""
import sys, math; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *


def full_int(stack, es, nd):
    r0 = abs((1 - math.sqrt(es)) / (1 + math.sqrt(es)))
    lo, hi = 1e-3 * nd, 1e6 * nd
    # piecewise: dense linear-in-1/lam sampling where oscillations live, log grid for the tail
    k = np.linspace(1.0 / (50 * nd), 1.0 / lo, 400000)   # wavenumber-like grid (1/lam), oscillation period ~ 1/(2 n d)
    lam1 = 1.0 / k[::-1]
    lam2 = np.exp(np.linspace(math.log(50 * nd), math.log(hi), 20000))
    tot = 0.0
    for lam in (lam1, lam2):
        r = tmm.reflect(stack, lam, exit={"eps": es})["r"]
        f = np.log(r0 / np.clip(np.abs(r), 1e-300, None))
        tot += float(np.trapezoid(f, lam))
    return tot


def rhs(stack, es):
    s = 0.0
    for l in stack:
        mu, ep = tmm.static_value(l.get("mu", 1.0)), tmm.static_value(l["eps"])
        s += float(l["d"]) * (mu * es - ep) / (es - 1)
    return 2 * math.pi**2 * s


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    mats = ["foam", "fr4_like", "lossy_dielectric_A", "ferrite_A", "ferrite_B"]
    for es in (4.0, 9.0, 16.0):
        for _ in range(6):
            des = [{"material": str(rng.choice(mats)), "d": float(np.exp(rng.uniform(np.log(0.2), np.log(8))))} for _ in range(int(rng.integers(1, 4)))]
            st = tmm.build_stack(des, CAT)
            nd = sum(math.sqrt(abs(tmm.static_value(l["eps"]) * tmm.static_value(l.get("mu", 1.0)))) * l["d"] for l in st)
            R = rhs(st, es)
            L = full_int(st, es, nd)
            print(f"eps_sub {es:4.1f} rhs {R:9.4f} lhs {L:9.4f} ratio {L/R if R else float('nan'):8.5f}", [(e['material'][:6], round(e['d'], 2)) for e in des], flush=True)
