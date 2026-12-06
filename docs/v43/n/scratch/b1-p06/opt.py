"""Minimax optimizer over all 2^k +/-5% drift corners for PEC-backed absorber topologies.

Fast vectorized TMM (same equations as public tmm_whitebox.reflect, normal incidence, PEC).
Usage: python opt.py  -> runs DE for several topologies, prints worst-corner max R (dB).
"""
import itertools, json, math, pathlib, sys
import importlib.util
import numpy as np
from scipy.optimize import differential_evolution, minimize

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("tmm", ROOT / "public" / "scripts" / "tmm_whitebox.py")
tmm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tmm)
CAT = tmm.load_catalog(str(ROOT / "public" / "assets" / "rf_absorber_materials.json"))
TASK = json.loads((ROOT / "TASK.json").read_text())
F_LO, F_HI, RDB, DMAX = TASK["f_lo"], TASK["f_hi"], TASK["r_db_max"], TASK["d_allowed"]
GMIN, GMAX = CAT["sheet"]["g_min"], CAT["sheet"]["g_max"]
TOL = 0.05


def mat_tables(lam):
    out = {}
    for name, m in CAT["materials"].items():
        eps = tmm.material(m["eps"]); mu = tmm.material(m.get("mu", {"model": "const", "value": 1.0}))
        e = tmm._eval(eps, lam); u = tmm._eval(mu, lam)
        kz = tmm._kz_norm(e, u, 0.0)
        y = kz / u
        out[name] = (kz, y)
    return out


class Problem:
    def __init__(self, topo, nf=161, tol=TOL):
        self.topo = topo  # list of material names or 'sheet'
        self.k = len(topo)
        self.f = np.linspace(F_LO, F_HI, nf)
        self.lam = tmm.C_MM_GHZ / self.f
        self.k0 = 2 * np.pi / self.lam
        self.tabs = mat_tables(self.lam)
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=self.k)))
        self.mult = np.vstack([np.ones((1, self.k)), 1.0 + tol * signs])  # nominal + corners

    def R(self, x, mult=None):
        """x: (k,) nominal params. returns R array (ncorner, nf)."""
        mult = self.mult if mult is None else mult
        P = mult * x[None, :]  # (nc, k)
        nc = P.shape[0]; nf = self.f.size
        m11 = np.ones((nc, nf), complex); m12 = np.zeros((nc, nf), complex)
        m21 = np.zeros((nc, nf), complex); m22 = np.ones((nc, nf), complex)
        for j, t in enumerate(self.topo):
            if t == "sheet":
                g = P[:, j][:, None] * np.ones((1, nf))
                a11, a12, a21, a22 = 1.0, 0.0, g, 1.0
            else:
                kz, y = self.tabs[t]
                delta = kz[None, :] * self.k0[None, :] * P[:, j][:, None]
                c, s = np.cos(delta), np.sin(delta)
                a11, a12, a21, a22 = c, -1j * s / y[None, :], -1j * y[None, :] * s, c
            m11, m12, m21, m22 = m11 * a11 + m12 * a21, m11 * a12 + m12 * a22, m21 * a11 + m22 * a21, m21 * a12 + m22 * a22
        r = (m12 - m22) / (m12 + m22)
        return np.abs(r) ** 2

    def bounds(self):
        b = []
        for t in self.topo:
            if t == "sheet":
                b.append((GMIN / (1 - TOL) * 1.0001, GMAX / (1 + TOL) * 0.9999))
            else:
                b.append((0.05, DMAX))
        return b

    def thick(self, x):
        return sum(x[j] for j, t in enumerate(self.topo) if t != "sheet")

    def obj(self, x, dmax=DMAX):
        R = self.R(np.asarray(x))
        worst = 10 * np.log10(R.max() + 1e-30)
        pen = max(0.0, self.thick(x) - dmax) * 100.0
        return worst + pen


def run(topo, seed=0, maxiter=400, popsize=30, dmax=DMAX * 0.995):
    pb = Problem(topo)
    res = differential_evolution(lambda x: pb.obj(x, dmax), pb.bounds(), seed=seed, maxiter=maxiter,
                                 popsize=popsize, tol=1e-8, polish=False, updating="deferred", workers=1)
    x = res.x
    r2 = minimize(lambda x: pb.obj(x, dmax), x, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    if r2.fun < res.fun:
        x = r2.x
    return pb, x, pb.obj(x, dmax)


if __name__ == "__main__":
    topos = [
        ["ferrite_A"],
        ["lossy_dielectric_A", "ferrite_A"],
        ["ferrite_B", "ferrite_A"],
        ["sheet", "foam", "ferrite_A"],
        ["foam", "sheet", "foam", "ferrite_A"],
        ["sheet", "foam", "sheet", "foam"],
        ["sheet", "foam", "sheet", "foam", "sheet", "foam"],
        ["lossy_dielectric_A", "ferrite_B", "ferrite_A"],
        ["foam", "lossy_dielectric_A", "ferrite_A"],
        ["sheet", "foam", "sheet", "ferrite_A"],
    ]
    sel = sys.argv[1:]
    for topo in topos:
        pb, x, v = run(topo)
        print(f"{v:8.3f} dB  thick={pb.thick(x):.3f}  topo={topo}  x={np.round(x, 4).tolist()}", flush=True)
