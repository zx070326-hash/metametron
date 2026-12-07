"""Commons court adapter for planar ACOUSTIC absorbers (v4.4). Same interface as packs/metamaterials/public/scripts/
court_adapter.py; only the physics differs. Readable by everyone; used by `lawcourt.py`.

Setting: {"theta_deg": float, "exit": "rigid" | {"rho": float, "kappa": float}}   ("air" = {"rho": 1, "kappa": 1})
Design (from the incidence side): {"material": catalog name, "d": mm} | {"rho": model spec, "kappa": model spec, "d": mm}
| {"mpp_r": r, "mpp_m": m_mm} (micro-perforated panel, a series impedance). Model specs: tmm_acoustic.material
(const | debye | lorentz | drude); random synthetic layers let the court test a law beyond the catalog.

Observables (lengths in mm)
  ln_r_rel  ∫_0^∞ ln(|r_bare(λ)| / |r(λ)|) dλ, r = pressure reflection; rigid: |r_bare| = 1 -> |∫ ln|r| dλ|
  ln_r_dc   ∫_0^∞ ln(|r(∞)| / |r(λ)|) dλ, referenced to the structure's own static reflection
  ln_t      ∫_0^∞ ln(1 / |t(λ)|) dλ for a stack between air half-spaces
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_caa_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm, inv = _load("tmm_acoustic"), _load("invariants")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_KHZ
DOMAIN = "acoustics"
OBSERVABLES = ("ln_r_rel", "ln_r_dc", "ln_t")
DIVERGE = 1e-6


def evaluator_hash() -> str:
    h = hashlib.sha256()
    for f in ("tmm_acoustic.py", "invariants.py", "court_adapter.py", "quad.py"):
        h.update((_HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    h.update((_HERE.parent / "assets" / "acoustic_materials.json").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _exit(setting: dict):
    e = setting.get("exit", "rigid")
    if e == "air":
        return {"rho": 1.0, "kappa": 1.0}
    return e


def build(design: list) -> list[dict]:
    if not isinstance(design, list):
        raise TypeError("design must be a list")
    out = []
    for e in design:
        if not isinstance(e, dict):
            raise TypeError("entry must be a dict")
        if "mpp_r" in e:
            r, m = float(e["mpp_r"]), float(e.get("mpp_m", 0.0))
            if not (math.isfinite(r) and math.isfinite(m)) or r < 0 or m < 0:
                raise ValueError("bad sheet")
            out.append({"kind": "sheet", "z": tmm.mpp(r, m)})
            continue
        d = float(e["d"])
        if not math.isfinite(d) or d < 0:
            raise ValueError("bad thickness")
        if "material" in e:
            ms = CATALOG["materials"][e["material"]]
            rho, kap = tmm.material(ms["rho"]), tmm.material(ms["kappa"])
        else:
            rho, kap = tmm.material(e["rho"]), tmm.material(e["kappa"])
        out.append({"kind": "layer", "d": d, "rho": rho, "kappa": kap})
    return out


def static(design: list) -> list[dict]:
    """Per entry: kind, d, static rho (inf for a viscous porous layer) and static kappa (sheets: r, m)."""
    out = []
    for e, l in zip(design, build(design)):
        if l["kind"] == "sheet":
            out.append({"kind": "sheet", "r": float(e["mpp_r"]), "m": float(e.get("mpp_m", 0.0))})
        else:
            out.append({"kind": "layer", "d": l["d"], "rho_s": tmm.static_value(l["rho"]), "kappa_s": tmm.static_value(l["kappa"])})
    return out


def _thick(design: list) -> float:
    return float(sum(float(e.get("d", 0.0)) for e in design if "mpp_r" not in e))


# ------------------------------------------------------------------ observables ------------------------------------------------------------------
# Quadrature: scripts/quad.py (domain-neutral; identical in every commons). This file supplies the integrand, the optical
# thickness L that sets the oscillation period in k = 1/λ, and the long-wavelength end.
Q = _load("quad")
CLIP = Q.CLIP


def _n_opt(stack: list[dict]) -> float:
    """Optical thickness from the high-frequency (oscillating) regime: |sqrt(rho kappa)| at very short wavelength, with
    the static compressibility of resonant layers; a viscous (drude) density is diffusive, not oscillating, at long λ."""
    L = 0.0
    hf = np.array([1e-6])
    for l in stack:
        if l["kind"] == "layer":
            r = l["rho"](hf)[0] if callable(l["rho"]) else l["rho"]
            k = l["kappa"](hf)[0] if callable(l["kappa"]) else l["kappa"]
            ks = tmm.static_value(l["kappa"])
            n = max(1.0, abs(np.sqrt(complex(r) * complex(k))), abs(np.sqrt(complex(r) * ks)))
            L += n * float(l["d"])
    return max(L, 1e-6)


def _ev(x, lam):
    v = x(lam) if callable(x) else x
    return np.broadcast_to(np.asarray(v, dtype=complex), lam.shape).astype(complex)


def reflect_stable(stack, lam, setting) -> np.ndarray:
    """Complex pressure r by admittance recursion with tan δ (overflow-safe; algebraically the tmm_acoustic result)."""
    lam = np.atleast_1d(np.asarray(lam, float))
    s2 = math.sin(math.radians(float(setting.get("theta_deg", 0.0)))) ** 2
    k0 = 2 * np.pi / lam
    one = np.ones_like(lam, complex)
    y0 = np.sqrt(one - s2 + 0j)                       # normal admittance of air (v/p, normalized): cos θ
    ex = _exit(setting)
    if ex == "rigid":
        Y = np.zeros_like(one)
    else:
        re_, ke = _ev(ex.get("rho", 1.0), lam), _ev(ex.get("kappa", 1.0), lam)
        kze = np.sqrt(re_ * ke - s2 + 0j); kze = np.where(np.imag(kze) < 0, -kze, kze)
        Y = kze / re_
    for l in reversed(list(stack)):
        if l["kind"] == "sheet":
            Y = Y / (1.0 + _ev(l["z"], lam) * Y)
        else:
            r_, k_ = _ev(l["rho"], lam), _ev(l["kappa"], lam)
            kz = np.sqrt(r_ * k_ - s2 + 0j); kz = np.where(np.imag(kz) < 0, -kz, kz)
            yl = kz / r_
            t = np.tan(kz * k0 * float(l["d"]))
            Y = yl * (Y - 1j * yl * t) / (yl - 1j * Y * t)
    return (y0 - Y) / (y0 + Y)


def _response(stack, lam, setting, which):
    if which == "r":
        return reflect_stable(stack, lam, setting)
    return tmm.reflect(stack, lam, exit=_exit(setting), theta_deg=float(setting.get("theta_deg", 0.0)))["t"]


def _f(name, stack, lam, setting, r_ref):
    if name == "ln_t":
        return -np.log(np.clip(np.abs(_response(stack, lam, setting, "t")), CLIP, None))
    r = np.abs(_response(stack, lam, setting, "r"))
    return np.log(np.clip(r_ref(lam), CLIP, None)) - np.log(np.clip(r, CLIP, None))


def observable_full(name: str, setting: dict, design: list) -> tuple[float, float]:
    if name not in OBSERVABLES:
        raise KeyError(name)
    stack = build(design)
    ex = _exit(setting)
    if name == "ln_t" and ex == "rigid":
        raise ValueError("ln_t needs a transmitting exit")
    c = math.cos(math.radians(float(setting.get("theta_deg", 0.0))))
    L = _n_opt(stack)
    lam_hi = 1e6 * L / max(c, 0.02) ** 2
    if name == "ln_r_rel":
        r_ref = (lambda lam: np.ones_like(lam)) if ex == "rigid" else (lambda lam: np.abs(_response([], lam, setting, "r")))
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
    return np.linspace(0.05, 5.0, 60)


def quantity(name: str, setting: dict, design: list, f_khz) -> np.ndarray:
    f = np.asarray(f_khz, float)
    o = tmm.reflect(build(design), C / f, exit=_exit(setting), theta_deg=float(setting.get("theta_deg", 0.0)))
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
        return bool(inv.materials_passive(build(d), np.linspace(10.0, 20000.0, 64))[0])
    except Exception:  # noqa: BLE001
        return False


def assumption_checkers() -> dict:
    world = lambda s, d: _parses(s, d)  # noqa: E731
    return {
        "linear": world, "time_invariant": world, "causal": world, "reciprocal": world, "isotropic": world, "planar_layered": world,
        "passive": _passive,
        "rigid_backed": lambda s, d: _exit(s) == "rigid",
        "normal_incidence": lambda s, d: abs(float(s.get("theta_deg", 0.0))) < 1e-12,
    }


# ------------------------------------------------------------------ sampling ------------------------------------------------------------------
def sample_setting(rng, space: dict) -> dict:
    th = space.get("theta_deg", 0.0)
    if isinstance(th, (list, tuple)) and len(th) == 2:
        th_v = float(th[1]) if rng.random() < 0.15 else float(rng.uniform(th[0], th[1]))
    else:
        th_v = float(th)
    ex = space.get("exit", "rigid")
    if isinstance(ex, list):
        ex = ex[int(rng.integers(len(ex)))]
    if isinstance(ex, dict):
        pick = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
        ex = {"rho": pick(ex.get("rho", 1.0)), "kappa": pick(ex.get("kappa", 1.0))}
    return {"theta_deg": th_v, "exit": ex}


def _rand_layer(rng, catalog_only: bool) -> dict:
    d = float(np.exp(rng.uniform(math.log(1.0), math.log(150.0))))
    if catalog_only or rng.random() < 0.4:
        return {"material": str(rng.choice(list(CATALOG["materials"]))), "d": d}
    u = rng.random()
    if u < 0.45:   # porous-like: viscous density, thermally relaxing compressibility
        phi = float(rng.uniform(0.3, 1.0)); a = float(rng.uniform(1.0, 3.0))
        rho = {"model": "drude", "x_inf": a / phi, "f_v_khz": float(np.exp(rng.uniform(math.log(0.1), math.log(30.0))))}
        kap = {"model": "debye", "x_inf": phi, "x_s": float(phi * rng.uniform(1.0, 2.5)), "f_r_khz": float(np.exp(rng.uniform(math.log(0.05), math.log(10.0))))}
    elif u < 0.75:  # resonant compressibility
        ki = float(rng.uniform(0.2, 1.0))
        rho = {"model": "const", "value": float(rng.uniform(0.5, 5.0))}
        kap = {"model": "lorentz", "x_inf": ki, "x_s": float(ki + rng.uniform(0.0, 3.0)), "f0_khz": float(np.exp(rng.uniform(math.log(0.05), math.log(5.0)))),
               "gamma_khz": float(np.exp(rng.uniform(math.log(0.02), math.log(3.0))))}
    else:          # plain fluid
        rho = {"model": "const", "value": float(rng.uniform(0.5, 5.0))}
        kap = {"model": "const", "value": float(rng.uniform(0.2, 2.0))}
    return {"rho": rho, "kappa": kap, "d": d}


def sample_design(rng) -> list:
    sheets, catalog_only = rng.random() < 0.45, rng.random() < 0.3
    out: list = []
    for _ in range(int(rng.integers(1, 5))):
        if sheets and rng.random() < 0.5:
            out.append({"mpp_r": float(np.exp(rng.uniform(math.log(0.1), math.log(6.0)))), "mpp_m": float(rng.uniform(0.0, 20.0))})
        out.append(_rand_layer(rng, catalog_only))
    return out


def sample(rng, space: dict, n: int) -> list:
    return [(sample_setting(rng, space or {}), sample_design(rng)) for _ in range(n)]


def encode(setting: dict, design: list, space: dict):
    x, slots = [], []
    for i, e in enumerate(design):
        if "mpp_r" in e:
            x.append(math.log(max(float(e["mpp_r"]), 1e-6))); slots.append((i, "mpp_r"))
            x.append(math.log(max(float(e.get("mpp_m", 0.0)), 1e-3))); slots.append((i, "mpp_m"))
        else:
            x.append(math.log(max(float(e["d"]), 1e-6))); slots.append((i, "d"))
    th = (space or {}).get("theta_deg", 0.0)
    th_rng = tuple(th) if isinstance(th, (list, tuple)) and len(th) == 2 else None
    if th_rng:
        x.append(float(setting.get("theta_deg", 0.0)) / 10.0)

    def decode(v):
        v = list(np.asarray(v, float))
        d2 = [dict(e) for e in design]
        for (i, key), val in zip(slots, v):
            hi = {"d": 500.0, "mpp_r": 6.0, "mpp_m": 20.0}[key]
            d2[i][key] = float(np.clip(np.exp(val), 1e-3, hi))
        s2 = dict(setting)
        if th_rng:
            s2["theta_deg"] = float(np.clip(v[len(slots)] * 10.0, th_rng[0], th_rng[1]))
        return s2, d2
    return np.asarray(x, float), decode


# ------------------------------------------------------------------ tasks ------------------------------------------------------------------
def task_view(spec: dict) -> dict:
    th = float(spec.get("incidence_angle_deg", spec.get("theta_deg", 0.0)) or 0.0)
    cons = spec.get("constituents") or {}
    mats = cons.get("materials") or list(CATALOG["materials"])
    sheets = not (isinstance(cons.get("sheets"), str) and "not allowed" in cons["sheets"])
    layers = [{"material": m, "d": 1.0} for m in mats]
    probes = [[l] for l in layers] + ([[{"mpp_r": 1.0, "mpp_m": 1.0}, layers[0]]] if sheets else [])
    f_lo, f_hi, r_db = float(spec["f_lo"]), float(spec["f_hi"]), float(spec["r_db_max"])
    req = abs(math.log(10 ** (r_db / 20.0))) * (C / f_lo - C / f_hi)
    return {"setting": {"theta_deg": th, "exit": "rigid"}, "observable": "ln_r_rel", "required": req,
            "layers": layers, "probes": probes, "d_allowed": float(spec["d_allowed"])}
