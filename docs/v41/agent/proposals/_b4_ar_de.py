"""Scratch (batch 4): what can catalog coatings do on a lossless eps_sub half-space (no PEC, no sheets)?"""
import sys, math, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _b4_probe import *
from scipy.optimize import differential_evolution
ES = float(sys.argv[1]); f_lo, f_hi = float(sys.argv[2]), float(sys.argv[3])
r0db = 20 * math.log10(abs((1 - math.sqrt(ES)) / (1 + math.sqrt(ES))))
print("bare |r0|^2 dB", round(r0db, 3), flush=True)
W = {m: (tmm.static_value(tmm.material(CAT["materials"][m].get("mu", {"model": "const", "value": 1.0}))) * ES
         - tmm.static_value(tmm.material(CAT["materials"][m]["eps"]))) / (ES - 1) for m in CAT["materials"]}
print("weights", {k: round(v, 3) for k, v in W.items()})


def wdb_sub(des, n=121):
    lam = C / np.linspace(f_lo, f_hi, n)
    R = tmm.reflect(tmm.build_stack(des, CAT), lam, exit={"eps": ES})["R"]
    return 10 * math.log10(max(float(np.max(R)), 1e-30))


def decode(mats, x, d):
    tot = d / (1 + math.exp(-x[0])); w = np.exp(x[1:] - x[1:].max()); w /= w.sum()
    return [{"material": m, "d": float(tot * wi)} for m, wi in zip(mats, w)]


def search(mats, d, seed=3):
    res = differential_evolution(lambda x: wdb_sub(decode(mats, x, d), 61), [(-4, 4)] * (1 + len(mats)), maxiter=60, popsize=12,
                                 seed=seed, tol=1e-5, polish=True)
    des = decode(mats, res.x, d)
    return des, wdb_sub(des, 401)


TEMPL = [["fr4_like"], ["lossy_dielectric_A"], ["ferrite_A"], ["ferrite_B"], ["fr4_like", "lossy_dielectric_A"], ["lossy_dielectric_A", "fr4_like"],
         ["ferrite_B", "ferrite_A"], ["ferrite_A", "fr4_like"], ["ferrite_B", "fr4_like"], ["fr4_like", "ferrite_A"], ["fr4_like", "ferrite_B"],
         ["foam", "fr4_like"], ["lossy_dielectric_A", "ferrite_A"], ["fr4_like", "ferrite_B", "ferrite_A"]]
for d in [float(x) for x in sys.argv[4].split(",")]:
    for mats in TEMPL:
        des, w = search(mats, d)
        rhs = 2 * math.pi**2 * sum(e["d"] * W[e["material"]] for e in des)
        print(f"d {d:6.2f} {'+'.join(m[:8] for m in mats):34s} worst {w:7.2f} dB  sumw*d {rhs/(2*math.pi**2):6.3f}",
              [(e['material'][:8], round(e['d'], 3)) for e in des], flush=True)
