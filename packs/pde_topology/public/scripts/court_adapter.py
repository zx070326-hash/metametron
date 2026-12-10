"""Commons court adapter for Continuum PDE & Topology Optimization (`packs/pde_topology/public/scripts/court_adapter.py`).

Implements the domain-neutral `lawcourt.py` adapter contract for 2D continuum PDE inverse design:
  - `wiener_cloak_conductance`: 2D Wiener-Schulgasser variational translation observable
        k_theta / k_bg + (k_min * k_max / k_bg^2) * (k_bg / k_r)
    bounded above by `(k_max + k_min) / k_bg` for any passive 2D composite assembled from catalog phases `[k_min, k_max]`.
  - `hele_shaw_darcy_conductance`: 2D Hele-Shaw RAMP-Forchheimer effective hydraulic mobility `kappa_eff * mu_ref` (m^2),
    bounded above by `(1 - gamma_solid) * H_z^2 / 12` under isothermal/non-thinning viscosity (`mu(T) >= mu_ref`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_capde_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


pde_u = _load("pde_utils")
CATALOG = pde_u.export_pde_public_constants_json()
DOMAIN = "pde_topology"
OBSERVABLES = ("wiener_cloak_conductance", "hele_shaw_darcy_conductance")

POSET_SPEC = {
    "domain_id": "pde_topology",
    "required_keys": ["cloak_tol"],
    "scaling_mode": "pde_similarity",
    "axes": [
        {"kind": "slice_eq", "spec_key": "pde_family", "default": "thermal_cloak", "optional": True},
        {"kind": "slice_eq", "spec_key": "solid_material", "default": "", "optional": True},
        {"kind": "slice_eq", "spec_key": "coolant_fluid", "default": "", "optional": True},
        {"kind": "upper_limit", "spec_key": "cloak_tol", "witness_key": "worst_distortion", "optional": True},
        {"kind": "upper_limit", "spec_key": "t_peak_max_k", "witness_key": "measured_t_peak_k", "optional": True},
        {"kind": "upper_limit", "spec_key": "r_th_max_k_w", "witness_key": "measured_r_th_k_w", "optional": True},
        {"kind": "budget_lower", "spec_key": "anisotropy_max", "witness_key": "anisotropy", "optional": True},
        {"kind": "budget_lower", "spec_key": "vol_frac_max", "witness_key": "vol_frac", "optional": True},
        {"kind": "budget_lower", "spec_key": "dp_max_kpa", "witness_key": "measured_dp_kpa", "optional": True},
    ],
}

_SOLID_K = sorted(
    float(v["properties"]["k_W_mK"])
    for v in CATALOG["materials"].values()
    if "solid" in str(v.get("category", ""))
)
_ALL_K = sorted(float(v["properties"]["k_W_mK"]) for v in CATALOG["materials"].values())
K_MIN_DEFAULT = _ALL_K[0]
K_MAX_DEFAULT = _ALL_K[-1]
K_BG_DEFAULT = 50.0  # W/(m*K) reference background plate conductivity


def evaluator_hash() -> str:
    h = hashlib.sha256()
    for f in ("pde_utils.py", "court_adapter.py", "quad.py"):
        h.update((_HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    h.update((_HERE.parent / "assets" / "constants.json").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def _bounds_from_setting(setting: dict) -> tuple[float, float, float]:
    k_min = float(setting.get("k_min", K_MIN_DEFAULT))
    k_max = float(setting.get("k_max", K_MAX_DEFAULT))
    k_bg = max(float(setting.get("k_bg", K_BG_DEFAULT)), 1e-6)
    return max(k_min, 1e-6), max(k_max, k_min + 1e-6), k_bg


def build(design: Any) -> dict[str, Any]:
    """Normalize either a dict macro-design (`k_r_ratio`, `k_theta_ratio` / microchannel params) or laminate phase list."""
    if isinstance(design, dict):
        if "layers" in design and isinstance(design["layers"], list):
            return build(design["layers"])
        kr = float(design.get("k_r_ratio", 1.0))
        kt = float(design.get("k_theta_ratio", 1.0))
        hz_mm = float(design.get("channel_height_mm", design.get("h_mm", 1.5)))
        gamma = float(design.get("solid_frac", design.get("gamma", 0.35)))
        q_ramp = float(design.get("q_ramp", 4.0))
        vel = float(design.get("u_m_s", 0.1))
        temp_k = float(design.get("temp_k", 300.0))
        fluid = str(design.get("coolant_fluid", "Water_300K"))
        if kr <= 0 or kt <= 0 or hz_mm <= 0 or not (0.0 <= gamma <= 1.0) or q_ramp < 0 or vel < 0:
            raise ValueError("non-physical PDE parameters")
        return {
            "mode": "macro", "k_r_ratio": kr, "k_theta_ratio": kt,
            "hz_m": hz_mm * 1e-3, "gamma": gamma, "q_ramp": q_ramp,
            "u_m_s": vel, "temp_k": temp_k, "fluid": fluid,
            "composite_backed": bool(design.get("composite_backed", True)),
        }
    if isinstance(design, list) and design:
        phis, ks = [], []
        hz_m, gamma_acc, temp_k, fluid, q_ramp, vel = 1.5e-3, 0.0, 300.0, "Water_300K", 4.0, 0.05
        for entry in design:
            if not isinstance(entry, dict):
                raise TypeError("PDE entry must be a dict")
            w = float(entry.get("phi", entry.get("d", 1.0)))
            if not math.isfinite(w) or w <= 0:
                raise ValueError("non-positive phase fraction")
            if "material" in entry:
                k_val = float(CATALOG["materials"][entry["material"]]["properties"]["k_W_mK"])
                is_sol = "solid" in str(CATALOG["materials"][entry["material"]].get("category", ""))
            else:
                k_val = float(entry.get("k_W_mK", K_BG_DEFAULT))
                is_sol = bool(entry.get("is_solid", True))
            if not math.isfinite(k_val) or k_val <= 0:
                raise ValueError("non-positive conductivity")
            phis.append(w)
            ks.append(k_val)
            gamma_acc += w if is_sol else 0.0
            hz_m = float(entry.get("channel_height_mm", hz_m * 1e3)) * 1e-3
            temp_k = float(entry.get("temp_k", temp_k))
            q_ramp = float(entry.get("q_ramp", q_ramp))
            vel = float(entry.get("u_m_s", vel))
            if entry.get("coolant_fluid") in CATALOG["materials"]:
                fluid = str(entry["coolant_fluid"])
        tot = sum(phis)
        wn = [w / tot for w in phis]
        k_bg = float(K_BG_DEFAULT)
        k_theta = sum(w * k for w, k in zip(wn, ks))
        k_r = 1.0 / sum(w / k for w, k in zip(wn, ks))
        return {
            "mode": "laminate", "k_r_ratio": k_r / k_bg, "k_theta_ratio": k_theta / k_bg,
            "ks": ks, "weights": wn, "hz_m": max(hz_m, 1e-6),
            "gamma": min(max(gamma_acc / tot, 0.0), 1.0), "q_ramp": max(q_ramp, 0.0),
            "u_m_s": max(vel, 0.0), "temp_k": temp_k, "fluid": fluid, "composite_backed": True,
        }
    raise TypeError("PDE design must be a non-empty list or dict")


def observable_full(name: str, setting: dict, design: Any) -> tuple[float, float]:
    if name not in OBSERVABLES:
        raise KeyError(name)
    st = build(design)
    if name == "wiener_cloak_conductance":
        k_min, k_max, k_bg = _bounds_from_setting(setting)
        kt = st["k_theta_ratio"] * k_bg
        kr = st["k_r_ratio"] * k_bg
        val = (kt + (k_min * k_max) / max(kr, 1e-12)) / k_bg
        return float(val), float(abs(val))
    # hele_shaw_darcy_conductance: effective hydraulic mobility normalized by reference 300 K viscosity
    kf = pde_u.hele_shaw_permeability(st["hz_m"])
    ks_p = 1e-5 * kf
    g = st["gamma"]
    keff = ks_p + (kf - ks_p) * (1.0 - g) / (1.0 + st["q_ramp"] * g)
    fl = st["fluid"] if st["fluid"] in CATALOG["materials"] else "Water_300K"
    fprops = CATALOG["materials"][fl]["properties"]
    mu_ref = float(fprops.get("mu_Pa_s", 8.55e-4))
    temp_eff = float(setting.get("temp_k", st["temp_k"]))
    mu_t = pde_u.coolant_viscosity(fl, temp_eff) if "mu_Pa_s" in fprops else mu_ref
    rho_f = float(fprops.get("rho_kg_m3", 997.0))
    cf = float(fprops.get("forchheimer_cF", 0.35))
    kappa_eff = keff / max(mu_t + rho_f * cf * math.sqrt(max(keff, 0.0)) * st["u_m_s"], 1e-18)
    val = kappa_eff * mu_ref / max(kf, 1e-18)
    return float(val), float(abs(val))


def observable(name: str, setting: dict, design: Any) -> float:
    return observable_full(name, setting, design)[0]


def grid(name: str, setting: dict, design: Any) -> np.ndarray:
    return np.linspace(0.05, 0.95, 25)


def quantity(name: str, setting: dict, design: Any, x_grid) -> np.ndarray:
    st = build(design)
    xg = np.asarray(x_grid, float)
    if name == "cloak_distortion":
        err = abs(math.sqrt(max(st["k_r_ratio"] * st["k_theta_ratio"], 1e-9)) - 1.0) + abs(st["k_theta_ratio"] - 4.0 * st["k_r_ratio"]) * 0.05
        return np.full_like(xg, err, dtype=float)
    return np.full_like(xg, observable(OBSERVABLES[0], setting, design), dtype=float)


def _parses(s: dict, d: Any) -> bool:
    try:
        build(d)
        return True
    except Exception:  # noqa: BLE001
        return False


def _bounded_constituents(s: dict, d: Any) -> bool:
    try:
        st = build(d)
        k_min, k_max, k_bg = _bounds_from_setting(s)
        if st["mode"] == "laminate":
            return all(k_min * (1.0 - 1e-9) <= kv <= k_max * (1.0 + 1e-9) for kv in st["ks"])
        kt, kr = st["k_theta_ratio"] * k_bg, st["k_r_ratio"] * k_bg
        return bool(st["composite_backed"] and k_min <= kr <= k_max and k_min <= kt <= k_max and (kt + (k_min * k_max) / kr) <= (k_max + k_min) * (1.0 + 1e-6))
    except Exception:  # noqa: BLE001
        return False


def _isothermal_viscosity(s: dict, d: Any) -> bool:
    try:
        st = build(d)
        t_eff = float(s.get("temp_k", st["temp_k"]))
        fl = st["fluid"] if st["fluid"] in CATALOG["materials"] else "Water_300K"
        fprops = CATALOG["materials"][fl]["properties"]
        if "mu_Pa_s" not in fprops:
            return True
        return pde_u.coolant_viscosity(fl, t_eff) >= float(fprops["mu_Pa_s"]) * (1.0 - 1e-9)
    except Exception:  # noqa: BLE001
        return False


def assumption_checkers() -> dict:
    return {
        "linear": _parses,
        "time_invariant": _parses,
        "passive": _parses,
        "causal": _parses,
        "reciprocal": _parses,
        "isotropic": _parses,
        "variational_elliptic": _parses,
        "bounded_constituents": _bounded_constituents,
        "isothermal_viscosity": _isothermal_viscosity,
    }


def sample_setting(rng, space: dict) -> dict:
    t_spec = (space or {}).get("temp_k", 300.0)
    if isinstance(t_spec, (list, tuple)) and len(t_spec) == 2:
        t_v = float(t_spec[0]) if rng.random() < 0.38 else float(rng.uniform(t_spec[0], t_spec[1]))
    else:
        t_v = float(t_spec)
    return {
        "k_min": float((space or {}).get("k_min", K_MIN_DEFAULT)),
        "k_max": float((space or {}).get("k_max", K_MAX_DEFAULT)),
        "k_bg": float((space or {}).get("k_bg", K_BG_DEFAULT)),
        "temp_k": t_v,
    }


def sample_design(rng) -> list[dict]:
    mats = list(CATALOG["materials"].keys())
    fls = [m for m, v in CATALOG["materials"].items() if "fluid" in str(v.get("category", ""))] or ["Water_300K"]
    n_ph = int(rng.integers(2, 5))
    fl = str(rng.choice(fls))
    hz = float(rng.uniform(0.4, 3.0))
    q_r = float(rng.uniform(0.0, 6.0))
    vel = float(rng.uniform(0.0, 0.5))
    temp_k = 300.0 if rng.random() < 0.65 else float(rng.uniform(315.0, 365.0))
    out = []
    for _ in range(n_ph):
        phi = float(np.exp(rng.uniform(-2.0, 1.0)))
        if rng.random() < 0.6:
            out.append({"material": str(rng.choice(mats)), "phi": phi, "channel_height_mm": hz, "q_ramp": q_r, "u_m_s": vel, "temp_k": temp_k, "coolant_fluid": fl})
        else:
            kv = float(np.exp(rng.uniform(math.log(K_MIN_DEFAULT), math.log(K_MAX_DEFAULT))))
            out.append({"k_W_mK": kv, "is_solid": bool(rng.random() < 0.5), "phi": phi, "channel_height_mm": hz, "q_ramp": q_r, "u_m_s": vel, "temp_k": temp_k, "coolant_fluid": fl})
    return out


def sample(rng, space: dict, n: int) -> list:
    return [(sample_setting(rng, space or {}), sample_design(rng)) for _ in range(n)]


def encode(setting: dict, design: Any, space: dict):
    if isinstance(design, list):
        x = [math.log(max(float(e.get("phi", e.get("d", 1.0))), 1e-4)) for e in design]
        t_rng = (space or {}).get("temp_k")
        has_t = isinstance(t_rng, (list, tuple)) and len(t_rng) == 2
        if has_t:
            x.append((float(setting.get("temp_k", 300.0)) - 300.0) / 25.0)

        def decode_list(v):
            arr = list(np.asarray(v, float))
            d2 = [{**dict(e), "phi": float(np.clip(np.exp(val), 1e-3, 50.0)), "q_ramp": 0.0, "u_m_s": 0.0} for e, val in zip(design, arr[: len(design)])]
            s2 = dict(setting)
            if has_t:
                s2["temp_k"] = float(np.clip(300.0 + arr[len(design)] * 25.0, t_rng[0], t_rng[1]))
            return s2, d2

        return np.asarray(x, float), decode_list

    st = build(design)
    x0 = np.asarray([math.log(st["k_r_ratio"]), math.log(st["k_theta_ratio"])], float)

    def decode_dict(v):
        arr = np.asarray(v, float)
        return dict(setting), {**(design if isinstance(design, dict) else {}), "k_r_ratio": float(np.clip(np.exp(arr[0]), 0.01, 20.0)), "k_theta_ratio": float(np.clip(np.exp(arr[1]), 0.01, 40.0))}

    return x0, decode_dict


def task_view(spec: dict) -> dict:
    k_min = float(spec.get("k_min", K_MIN_DEFAULT))
    k_max = float(spec.get("k_max", K_MAX_DEFAULT))
    k_bg = float(spec.get("k_bg", K_BG_DEFAULT))
    tol = float(spec.get("cloak_tol", spec.get("tol", 0.18)))
    anis_req = float(spec.get("anisotropy_req", max(1.5, 4.0 * (1.0 - min(tol, 0.45)))))
    kt_req = math.sqrt(anis_req) * k_bg
    kr_req = k_bg / math.sqrt(anis_req)
    req = (kt_req + (k_min * k_max) / max(kr_req, 1e-9)) / k_bg
    d_allow = float(spec.get("d_allowed", spec.get("contrast_budget", 1.0)))
    setting = {"k_min": k_min, "k_max": k_max, "k_bg": k_bg, "temp_k": float(spec.get("temp_k", 300.0))}
    layers = [{"material": m, "phi": 1.0} for m in CATALOG["materials"]]
    probes = [layers[:2]]
    return {
        "setting": setting, "observable": "wiener_cloak_conductance",
        "required": req, "layers": layers, "probes": probes, "d_allowed": d_allow,
    }
