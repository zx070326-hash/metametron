"""Commons court adapter for planar wave absorbers (v4.4). Readable by everyone; used by `lawcourt.py`.

What the court needs from a domain, and nothing more:
  OBSERVABLES / observable(name, setting, design)   evaluator-backed functionals a law may bound (the claimant never
                                                    supplies the left-hand side)
  assumption_checkers()                             executable meaning of the ontology assumption names
  sample(rng, space, n) / encode(setting, design, space)   designs and settings for falsification and attacks
  task_view(spec)                                   a public task spec in court terms (setting, probes, required, budget)
  grid / quantity                                   pointwise quantities for approximation claims

Setting: {"theta_deg": float, "pol": "TE" | "TM", "exit": "pec" | {"eps": float, "mu": float}}  ("vacuum" = {"eps": 1}).
Design (from the incidence side): {"material": catalog name, "d": mm} | {"eps": model spec, "mu": model spec, "d": mm}
| {"sheet_g": g}. Model specs are those of `tmm_whitebox.material` (const | debye | lorentz): causal and passive by
construction, so random synthetic layers let the court test a law beyond the catalog.

Observables
  ln_r_rel  ∫_0^∞ ln(|r_bare(λ)| / |r(λ)|) dλ in mm, r_bare = reflection of the bare backing at the same setting
            (PEC: |r_bare| = 1, so this is |∫ ln|r| dλ|, the left side of Rozanov's bound)
  ln_r_dc   ∫_0^∞ ln(|r(∞)| / |r(λ)|) dλ, referenced to the SAME structure's static (λ -> ∞) reflection; equals ln_r_rel
            unless the stack changes the DC reflection (a resistive sheet on a dielectric half-space does)
  ln_t      ∫_0^∞ ln(1 / |t(λ)|) dλ in mm for a stack between vacuum half-spaces (exit must be vacuum)
An integral whose integrand does not vanish at long wavelength does not exist; the observable is then nan and the court
leaves that (setting, design) out of the hearing (counted as divergent).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_ca_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, inv = _load("tmm_whitebox"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
DOMAIN = "metamaterials"
OBSERVABLES = ("ln_r_rel", "ln_r_dc", "ln_t")
DIVERGE = 1e-6   # |integrand| at the longest wavelength above this: the integral does not exist (returned as nan)


def evaluator_hash() -> str:
    h = hashlib.sha256()
    for f in ("tmm_whitebox.py", "invariants.py", "court_adapter.py", "quad.py"):
        h.update((_HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    h.update((_HERE.parent / "assets" / "rf_absorber_materials.json").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ designs ------------------------------------------------------------------
def _exit(setting: dict):
    e = setting.get("exit", "pec")
    if e == "vacuum":
        return {"eps": 1.0, "mu": 1.0}
    return e


def build(design: list) -> list[dict]:
    """JSON design -> tmm stack (raises on anything malformed)."""
    if not isinstance(design, list):
        raise TypeError("design must be a list")
    out = []
    for e in design:
        if not isinstance(e, dict):
            raise TypeError("entry must be a dict")
        if "sheet_g" in e:
            g = float(e["sheet_g"])
            if not math.isfinite(g) or g < 0:
                raise ValueError("bad sheet")
            out.append({"kind": "sheet", "g": g})
            continue
        d = float(e["d"])
        if not math.isfinite(d) or d < 0:
            raise ValueError("bad thickness")
        if "material" in e:
            m = CATALOG["materials"][e["material"]]
            eps, mu = tmm.material(m["eps"]), tmm.material(m.get("mu", {"model": "const", "value": 1.0}))
        else:
            eps, mu = tmm.material(e["eps"]), tmm.material(e.get("mu", {"model": "const", "value": 1.0}))
        out.append({"kind": "layer", "d": d, "eps": eps, "mu": mu})
    return out


def static(design: list) -> list[dict]:
    """Per entry: kind, d, static eps and mu (sheets: g). Convenience for claim authors."""
    out = []
    for e, l in zip(design, build(design)):
        if l["kind"] == "sheet":
            out.append({"kind": "sheet", "g": l["g"]})
        else:
            out.append({"kind": "layer", "d": l["d"], "eps_s": tmm.static_value(l["eps"]), "mu_s": tmm.static_value(l["mu"])})
    return out


def _thick(design: list) -> float:
    return float(sum(float(e.get("d", 0.0)) for e in design if "sheet_g" not in e))


def _nmax(stack: list[dict]) -> float:
    n = 1.0
    for l in stack:
        if l["kind"] == "layer":
            n = max(n, math.sqrt(abs(tmm.static_value(l["eps"]) * tmm.static_value(l["mu"]))))
    return n


# ------------------------------------------------------------------ observables ------------------------------------------------------------------
# Quadrature: scripts/quad.py (domain-neutral; identical in every commons). This file supplies the integrand, the optical
# thickness L that sets the oscillation period in k = 1/λ, and the long-wavelength end.
Q = _load("quad")
CLIP = Q.CLIP


def _n_opt(stack: list[dict]) -> float:
    L = 0.0
    for l in stack:
        if l["kind"] == "layer":
            n = 1.0
            for x in (np.array([1e-6]), np.array([1e6])):  # static (λ large) and high-frequency values
                e, m = (l["eps"](x)[0] if callable(l["eps"]) else l["eps"]), (l["mu"](x)[0] if callable(l["mu"]) else l["mu"])
                n = max(n, abs(np.sqrt(complex(e) * complex(m))))
            L += n * float(l["d"])
    return max(L, 1e-6)


def _ev(x, lam):
    v = x(lam) if callable(x) else x
    return np.broadcast_to(np.asarray(v, dtype=complex), lam.shape).astype(complex)


def reflect_stable(stack, lam, setting) -> np.ndarray:
    """Complex r by impedance recursion with tan δ (the characteristic-matrix product in tmm_whitebox overflows when a
    thick lossy layer makes Im δ large; tan δ -> ±i stays finite). Algebraically identical; cross-checked in tests."""
    lam = np.atleast_1d(np.asarray(lam, float))
    th, pol = float(setting.get("theta_deg", 0.0)), str(setting.get("pol", "TE"))
    s2 = math.sin(math.radians(th)) ** 2
    k0 = 2 * np.pi / lam
    one = np.ones_like(lam, complex)
    z_of = lambda eps, mu, kz: (mu / kz) if pol == "TE" else (kz / eps)  # noqa: E731  (impedance E/H = 1 / admittance)
    kz0 = np.sqrt(one - s2 + 0j)
    z0 = z_of(one, one, kz0)
    ex = _exit(setting)
    if ex == "pec":
        Z = np.zeros_like(one)
    else:
        ee, me = _ev(ex.get("eps", 1.0), lam), _ev(ex.get("mu", 1.0), lam)
        kze = np.sqrt(ee * me - s2 + 0j); kze = np.where(np.imag(kze) < 0, -kze, kze)
        Z = z_of(ee, me, kze)
    for l in reversed(list(stack)):
        if l["kind"] == "sheet":
            g = _ev(l["g"], lam)
            Z = Z / (1.0 + g * Z)
        else:
            e, m = _ev(l["eps"], lam), _ev(l["mu"], lam)
            kz = np.sqrt(e * m - s2 + 0j); kz = np.where(np.imag(kz) < 0, -kz, kz)
            zl = z_of(e, m, kz)
            t = np.tan(kz * k0 * float(l["d"]))
            Z = zl * (Z - 1j * zl * t) / (zl - 1j * Z * t)
    return (Z - z0) / (Z + z0)


def _response(stack, lam, setting, which):
    if which == "r":
        return reflect_stable(stack, lam, setting)
    th, pol = float(setting.get("theta_deg", 0.0)), str(setting.get("pol", "TE"))
    return tmm.reflect(stack, lam, exit=_exit(setting), theta_deg=th, pol=pol)["t"]


def _f(name, stack, lam, setting, r_ref):
    if name == "ln_t":
        return -np.log(np.clip(np.abs(_response(stack, lam, setting, "t")), CLIP, None))
    r = np.abs(_response(stack, lam, setting, "r"))
    return np.log(np.clip(r_ref(lam), CLIP, None)) - np.log(np.clip(r, CLIP, None))


def observable_full(name: str, setting: dict, design: list) -> tuple[float, float]:
    """(value, scale): value = the observable; scale = ∫ |integrand| dλ (the court judges excess against it)."""
    if name not in OBSERVABLES:
        raise KeyError(name)
    stack = build(design)
    ex = _exit(setting)
    if name == "ln_t" and ex == "pec":
        raise ValueError("ln_t needs a transmitting exit")
    c = math.cos(math.radians(float(setting.get("theta_deg", 0.0))))
    L = _n_opt(stack)
    lam_hi = 1e6 * L / max(c, 0.02) ** 2
    if name == "ln_r_rel":
        r_ref = (lambda lam: np.ones_like(lam)) if ex == "pec" else (lambda lam: np.abs(_response([], lam, setting, "r")))
    elif name == "ln_r_dc":
        r_dc = abs(_response(stack, np.array([lam_hi]), setting, "r")[0])
        r_ref = lambda lam: np.full(lam.shape, r_dc)  # noqa: E731
    else:
        r_ref = None
    val, scale, _ = Q.integrate(lambda lam: _f(name, stack, lam, setting, r_ref), L, lam_hi, diverge=DIVERGE)
    return val, scale


def observable(name: str, setting: dict, design: list) -> float:
    return observable_full(name, setting, design)[0]


def grid(name: str, setting: dict, design: list) -> np.ndarray:
    """Frequency grid (GHz) for approximation claims on the pointwise quantity `name`."""
    return np.linspace(0.2, 20.0, 60)


def quantity(name: str, setting: dict, design: list, f_ghz) -> np.ndarray:
    """Pointwise quantities: R_db = 10 log10 |r|^2 ; A = 1 - |r|^2 - T."""
    f = np.asarray(f_ghz, float)
    o = tmm.reflect(build(design), C / f, exit=_exit(setting), theta_deg=float(setting.get("theta_deg", 0.0)), pol=str(setting.get("pol", "TE")))
    if name == "R_db":
        return 10 * np.log10(np.clip(o["R"], 1e-30, None))
    if name == "A":
        return o["A"]
    raise KeyError(name)


# ------------------------------------------------------------------ assumptions ------------------------------------------------------------------
def _parses(s: dict, d: list) -> bool:
    try:
        build(d)
        return True
    except Exception:  # noqa: BLE001
        return False


def _passive(s: dict, d: list) -> bool:
    try:
        return bool(inv.materials_passive(build(d), np.linspace(1.0, 2000.0, 64))[0])
    except Exception:  # noqa: BLE001
        return False


def _nonmagnetic(s: dict, d: list) -> bool:
    try:
        for l in build(d):
            if l["kind"] == "layer":
                mu = l["mu"]
                if abs(tmm.static_value(mu) - 1.0) > 1e-9 or np.max(np.abs(np.asarray(mu(np.array([1.0, 30.0, 300.0])) if callable(mu) else mu) - 1.0)) > 1e-9:
                    return False
        return True
    except Exception:  # noqa: BLE001
        return False


def assumption_checkers() -> dict:
    """Ontology assumption names that have an executable meaning in this world (planar TMM stacks of causal passive
    Debye/Lorentz/const layers and real resistive sheets are linear, time-invariant, causal, reciprocal, isotropic)."""
    world = lambda s, d: _parses(s, d)  # noqa: E731
    return {
        "linear": world, "time_invariant": world, "causal": world, "reciprocal": world, "isotropic": world, "planar_layered": world,
        "passive": _passive,
        "pec_backed": lambda s, d: _exit(s) == "pec",
        "normal_incidence": lambda s, d: abs(float(s.get("theta_deg", 0.0))) < 1e-12,
        "nonmagnetic": _nonmagnetic,
    }


# ------------------------------------------------------------------ sampling ------------------------------------------------------------------
def _pick(v, rng, kind=float):
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and kind is float:
        return float(rng.uniform(v[0], v[1]))
    if isinstance(v, (list, tuple)):
        return v[int(rng.integers(len(v)))]
    return v


def sample_setting(rng, space: dict) -> dict:
    th = space.get("theta_deg", 0.0)
    if isinstance(th, (list, tuple)) and len(th) == 2 and rng.random() < 0.15:
        th_v = float(th[1])  # endpoints are where angle laws usually break
    else:
        th_v = float(_pick(th, rng))
    pol = _pick(space.get("pol", "TE"), rng, str)
    ex = _pick(space.get("exit", "pec"), rng, object) if isinstance(space.get("exit", "pec"), list) else space.get("exit", "pec")
    if isinstance(ex, dict):
        ex = {"eps": float(_pick(ex.get("eps", 4.0), rng)), "mu": float(_pick(ex.get("mu", 1.0), rng))}
    return {"theta_deg": th_v, "pol": pol, "exit": ex}


def _rand_layer(rng, magnetic: bool, catalog_only: bool) -> dict:
    d = float(np.exp(rng.uniform(math.log(0.05), math.log(8.0))))
    names = [n for n, m in CATALOG["materials"].items() if magnetic or m.get("mu", {"model": "const"})["model"] == "const"]
    if catalog_only or rng.random() < 0.4:
        return {"material": str(rng.choice(names)), "d": d}
    u = rng.random()
    if u < 0.25:
        eps = {"model": "const", "value": float(rng.uniform(1.0, 12.0))}
    elif u < 0.4:
        # resonant (wire-medium / ENZ-like) permittivity with eps_inf < 1: the electric dual of the split-ring corner
        ei = float(rng.uniform(0.15, 1.0))
        eps = {"model": "lorentz", "x_inf": ei, "x_s": float(ei + rng.uniform(0.0, 10.0)), "f0_ghz": float(np.exp(rng.uniform(math.log(0.3), math.log(20.0)))),
               "gamma_ghz": float(np.exp(rng.uniform(math.log(0.3), math.log(20.0))))}
    else:
        ei = float(rng.uniform(1.0, 6.0))
        eps = {"model": "debye", "eps_inf": ei, "eps_s": float(ei + rng.uniform(0.0, 20.0)), "f_relax_ghz": float(np.exp(rng.uniform(math.log(0.3), math.log(60.0))))}
    if magnetic and rng.random() < 0.6:
        # ferrite-like (mu_inf = 1) or split-ring-like (Pendry: mu(0) >= mu(inf) = 1 - F < 1); the latter is the corner where a
        # layer can turn evanescent at high frequency under oblique incidence (v4.4: hidden assumption of the oblique TM law)
        x_inf = 1.0 if rng.random() < 0.6 else float(rng.uniform(0.15, 1.0))
        mu = {"model": "lorentz", "x_inf": x_inf, "x_s": float(x_inf + rng.uniform(0.0, 5.0)), "f0_ghz": float(np.exp(rng.uniform(math.log(0.3), math.log(20.0)))),
              "gamma_ghz": float(np.exp(rng.uniform(math.log(0.3), math.log(20.0))))}
    else:
        mu = {"model": "const", "value": 1.0}
    return {"eps": eps, "mu": mu, "d": d}


def sample_design(rng) -> list:
    magnetic, sheets, catalog_only = rng.random() < 0.55, rng.random() < 0.45, rng.random() < 0.3
    out: list = []
    for _ in range(int(rng.integers(1, 5))):
        if sheets and rng.random() < 0.5:
            out.append({"sheet_g": float(np.exp(rng.uniform(math.log(0.05), math.log(6.0))))})
        out.append(_rand_layer(rng, magnetic, catalog_only))
    return out


def sample(rng, space: dict, n: int) -> list:
    return [(sample_setting(rng, space or {}), sample_design(rng)) for _ in range(n)]


def encode(setting: dict, design: list, space: dict):
    """Attack vector: log thicknesses, log sheet conductances, and (when the space gives a range) the angle and exit eps."""
    x, slots = [], []
    for i, e in enumerate(design):
        if "sheet_g" in e:
            x.append(math.log(max(float(e["sheet_g"]), 1e-6))); slots.append((i, "sheet_g"))
        else:
            x.append(math.log(max(float(e["d"]), 1e-6))); slots.append((i, "d"))
    th = (space or {}).get("theta_deg", 0.0)
    th_rng = tuple(th) if isinstance(th, (list, tuple)) and len(th) == 2 and all(isinstance(v, (int, float)) for v in th) else None
    if th_rng:
        x.append(float(setting.get("theta_deg", 0.0)) / 10.0)
    ex = setting.get("exit", "pec")
    ex_sp = (space or {}).get("exit", "pec")
    eps_rng = tuple(ex_sp["eps"]) if isinstance(ex_sp, dict) and isinstance(ex_sp.get("eps"), (list, tuple)) else None
    if isinstance(ex, dict) and eps_rng:
        x.append(math.log(float(ex["eps"])))

    def decode(v):
        v = list(np.asarray(v, float))
        d2 = [dict(e) for e in design]
        for (i, key), val in zip(slots, v):
            d2[i][key] = float(np.clip(np.exp(val), 1e-4, 50.0 if key == "d" else 6.0))
        s2 = dict(setting)
        j = len(slots)
        if th_rng:
            s2["theta_deg"] = float(np.clip(v[j] * 10.0, th_rng[0], th_rng[1])); j += 1
        if isinstance(ex, dict) and eps_rng:
            s2["exit"] = dict(ex, eps=float(np.clip(np.exp(v[j]), eps_rng[0], eps_rng[1])))
        return s2, d2
    return np.asarray(x, float), decode


# ------------------------------------------------------------------ tasks ------------------------------------------------------------------
def task_view(spec: dict) -> dict:
    """A public design-task spec in court terms. `layers` are the probe designs (one unit-thickness layer per allowed
    material, plus a sheet probe when sheets are allowed): an assumption holds for the task iff it holds on every probe."""
    th = float(spec.get("incidence_angle_deg", spec.get("theta_deg", 0.0)) or 0.0)
    pol = str(spec.get("polarization", spec.get("pol", "TE")) or "TE")
    back = spec.get("backing")
    ex = {"eps": float(back.get("eps_sub", 1.0)), "mu": float(back.get("mu_sub", 1.0))} if isinstance(back, dict) and "eps_sub" in back else "pec"
    cons = spec.get("constituents") or {}
    mats = cons.get("materials") or list(CATALOG["materials"])
    sheets = not (isinstance(cons.get("sheets"), str) and "not allowed" in cons["sheets"])
    layers = [{"material": m, "d": 1.0} for m in mats]
    probes = [[l] for l in layers] + ([[{"sheet_g": 1.0}, layers[0]]] if sheets else [])
    f_lo, f_hi, r_db = float(spec["f_lo"]), float(spec["f_hi"]), float(spec["r_db_max"])
    lam_lo, lam_hi = C / f_hi, C / f_lo
    r_max = 10 ** (r_db / 20.0)
    if ex == "pec":
        req = abs(math.log(r_max)) * (lam_hi - lam_lo)
    else:
        r0 = abs(tmm.reflect([], np.array([lam_hi]), exit=ex, theta_deg=th, pol=pol)["r"][0])
        f_c = None
        oob = spec.get("out_of_band")
        if isinstance(oob, str) and "never" in oob and "f_hi" in oob:
            import re
            m = re.search(r"<=\s*([0-9.]+)\s*\*\s*f_hi", oob)
            f_c = float(m.group(1)) * f_hi if m else None
        req = None if f_c is None else math.log(r0 / r_max) * (lam_hi - lam_lo) + (C / f_c) * math.log(r0)
    return {"setting": {"theta_deg": th, "pol": pol, "exit": ex}, "observable": "ln_r_rel", "required": req,
            "layers": layers, "probes": probes, "d_allowed": float(spec["d_allowed"])}
