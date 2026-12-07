"""White-box planar acoustic solver (commons: readable by generator AND solver).

Plane waves in air hitting a stack of equivalent-fluid layers and zero-thickness series-impedance sheets (micro-perforated
panels), rigid-backed or ending on a semi-infinite fluid, at oblique incidence. Time dependence exp(-i*omega*t); passive
media have Im(rho) >= 0 and Im(kappa) >= 0; a passive sheet has Re(z) >= 0.

Normalization: every layer is described by its RELATIVE density rho = rho_layer / rho_air and RELATIVE compressibility
kappa = C_layer / C_air (C_air = 1 / (rho_air c_air^2), the adiabatic compressibility of air). Air is rho = kappa = 1.
Sheet impedances are normalized by rho_air c_air. Lengths and wavelengths share one unit (mm); frequency in kHz is
derived as 343.0 / lambda_mm (c_air = 343 m/s).

Layer spec: {"kind": "layer", "d": mm, "rho": complex | callable(lam)->complex, "kappa": complex | callable}
            {"kind": "sheet", "z": complex | callable}   series impedance: pressure jumps by z * normal velocity
Exit: "rigid" (normal velocity vanishes) or {"rho": ..., "kappa": ...} (semi-infinite fluid).

Material models (all causal, passive by construction):
  const   value
  debye   x(f) = x_inf + (x_s - x_inf) / (1 - i f / f_r)                       (thermal relaxation of kappa; static x_s)
  lorentz x(f) = x_inf + (x_s - x_inf) f0^2 / (f0^2 - f^2 - i gamma f)          (resonator-loaded layers; static x_s)
  drude   x(f) = x_inf (1 + i f_v / f)                                          (viscous flow resistance of rho; static inf)
  mpp     z(f) = r - i (2 pi / lambda) m                                        (sheet: resistance + mass length m in mm)
For a rigid-frame porous layer of porosity phi, tortuosity a and flow resistivity s: rho = drude(a/phi, f_v) with
f_v = s phi / (2 pi rho_air a), kappa = debye(phi, gamma phi, f_th) with gamma = 1.4: adiabatic at high frequency
(kappa = phi), isothermal at low frequency (kappa = gamma phi).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

C_MM_KHZ = 343.0  # c_air in mm*kHz
GAMMA = 1.4


def freq_khz(lam_mm):
    return C_MM_KHZ / np.asarray(lam_mm, dtype=float)


def _tag(fn, static):
    fn.static_value = static  # type: ignore[attr-defined]
    return fn


def debye(x_inf: float, x_s: float, f_r_khz: float) -> Callable:
    return _tag(lambda lam: x_inf + (x_s - x_inf) / (1.0 - 1j * freq_khz(lam) / f_r_khz), float(x_s))


def lorentz(x_inf: float, x_s: float, f0_khz: float, gamma_khz: float) -> Callable:
    def fn(lam):
        f = freq_khz(lam)
        return x_inf + (x_s - x_inf) * f0_khz ** 2 / (f0_khz ** 2 - f ** 2 - 1j * gamma_khz * f)
    return _tag(fn, float(x_s))


def drude(x_inf: float, f_v_khz: float) -> Callable:
    return _tag(lambda lam: x_inf * (1.0 + 1j * f_v_khz / freq_khz(lam)), math.inf if f_v_khz > 0 else float(x_inf))


def mpp(r: float, m_mm: float) -> Callable:
    """Series impedance of a micro-perforated panel: resistance r plus a mass reactance (mass length m in mm)."""
    return _tag(lambda lam: r - 1j * (2 * np.pi / np.asarray(lam, float)) * m_mm, float(r))


def static_value(x: Any) -> float:
    if callable(x):
        sv = getattr(x, "static_value", None)
        if sv is None:
            raise ValueError("callable material lacks .static_value")
        return float(sv)
    return float(np.real(x))


def _eval(x: Any, lam: np.ndarray) -> np.ndarray:
    v = x(lam) if callable(x) else x
    return np.broadcast_to(np.asarray(v, dtype=complex), lam.shape).astype(complex)


def _kz(rho, kappa, s2):
    kz = np.sqrt(rho * kappa - s2 + 0j)
    return np.where(np.imag(kz) < 0, -kz, kz)


def reflect(stack: Sequence[dict], lam, *, exit: Any = "rigid", theta_deg: float = 0.0) -> dict:
    """Complex pressure reflection r, transmission t, powers R, T, A over wavelengths `lam` (incident from air)."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    s2 = math.sin(math.radians(theta_deg)) ** 2
    k0 = 2.0 * np.pi / lam
    one = np.ones_like(lam, complex)
    z0 = 1.0 / _kz(one, one, s2)                       # normal specific impedance of air: 1 / cos(theta)
    # state vector (v, p) at each interface; layer matrix maps exit-side state to incidence side
    m11, m12, m21, m22 = one.copy(), np.zeros_like(one), np.zeros_like(one), one.copy()
    for layer in stack:
        if layer.get("kind", "layer") == "sheet":
            z = _eval(layer["z"], lam)
            a11, a12, a21, a22 = one, np.zeros_like(z), z, one
        else:
            rho, kap = _eval(layer["rho"], lam), _eval(layer["kappa"], lam)
            kz = _kz(rho, kap, s2)
            zl = rho / kz
            delta = kz * k0 * float(layer["d"])
            c, s = np.cos(delta), np.sin(delta)
            a11, a12, a21, a22 = c, -1j * s / zl, -1j * zl * s, c
        m11, m12, m21, m22 = m11 * a11 + m12 * a21, m11 * a12 + m12 * a22, m21 * a11 + m22 * a21, m21 * a12 + m22 * a22
    if isinstance(exit, str) and exit.lower() == "rigid":
        b, cc = m12, m22                                   # v_exit = 0, p_exit = 1
        r = (z0 * b - cc) / (z0 * b + cc)
        r = -r                                             # pressure reflection (rigid wall: r = +1)
        t = np.zeros_like(r); T = np.zeros(lam.shape)
    else:
        rho_e, kap_e = _eval(exit.get("rho", 1.0), lam), _eval(exit.get("kappa", 1.0), lam)
        ze = rho_e / _kz(rho_e, kap_e, s2)
        b, cc = m11 + m12 * ze, m21 + m22 * ze             # exit state (v, p) = (1, ze): an outgoing wave only
        r = (cc - z0 * b) / (cc + z0 * b)
        p_inc = (cc + z0 * b) / 2.0
        t = ze / p_inc                                     # transmitted / incident pressure
        T = np.real(ze) / (np.abs(p_inc) ** 2 * np.real(1.0 / z0))
    R = np.abs(r) ** 2
    return {"r": r, "t": t, "R": R, "T": T, "A": 1.0 - R - T}


def stack_kappa_static_thickness(stack: Sequence[dict]) -> float:
    return float(sum(static_value(l["kappa"]) * float(l["d"]) for l in stack if l.get("kind", "layer") != "sheet"))


def material(spec: dict) -> Any:
    m = spec["model"]
    if m == "const":
        v = spec["value"]
        return complex(v) if isinstance(v, (int, float, complex)) else complex(*v)
    if m == "debye":
        return debye(spec["x_inf"], spec["x_s"], spec["f_r_khz"])
    if m == "lorentz":
        return lorentz(spec["x_inf"], spec["x_s"], spec["f0_khz"], spec["gamma_khz"])
    if m == "drude":
        return drude(spec["x_inf"], spec["f_v_khz"])
    raise ValueError(f"unknown model {m!r}")


def load_catalog(path: str | None = None) -> dict:
    import json, pathlib
    p = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parents[1] / "assets" / "acoustic_materials.json"
    return json.loads(p.read_text(encoding="utf-8"))


def build_stack(layers: Sequence[dict], catalog: dict | None = None) -> list[dict]:
    """JSON design -> stack. Entries: {"material": name, "d": mm} | {"mpp_r": r, "mpp_m": m_mm}."""
    cat = (catalog or load_catalog())["materials"]
    out: list[dict] = []
    for e in layers:
        if "mpp_r" in e:
            out.append({"kind": "sheet", "z": mpp(float(e["mpp_r"]), float(e.get("mpp_m", 0.0)))})
        else:
            ms = cat[e["material"]]
            out.append({"kind": "layer", "d": float(e["d"]), "rho": material(ms["rho"]), "kappa": material(ms["kappa"]), "material": e["material"]})
    return out


def self_test() -> dict[str, bool]:
    lam = np.linspace(50.0, 2000.0, 64)
    ok: dict[str, bool] = {}
    ok["rigid_r_plus_one"] = bool(np.allclose(reflect([], lam)["r"], 1.0))
    st = [{"d": 31.0, "rho": 3.0, "kappa": 0.5}, {"d": 17.0, "rho": 1.0, "kappa": 1.0}]
    for th in (0.0, 35.0):
        o = reflect(st, lam, exit={"rho": 2.0, "kappa": 0.7}, theta_deg=th)
        ok[f"energy_{int(th)}"] = bool(np.allclose(o["R"] + o["T"], 1.0, atol=1e-10))
    o = reflect([], lam, exit={"rho": 4.0, "kappa": 0.25})
    ok["normal_interface"] = bool(np.allclose(o["r"], (4 * 1 - 1) / (4 * 1 + 1)))   # z = rho/sqrt(rho kappa) = 4 -> r = (4-1)/(4+1)
    lam0 = 400.0
    o = reflect([{"kind": "sheet", "z": 1.0}, {"d": lam0 / 4, "rho": 1.0, "kappa": 1.0}], np.array([lam0]))
    ok["quarter_wave_resistive_screen"] = bool(o["R"][0] < 1e-12)
    st = [{"d": 40.0, "rho": drude(1.0 / 0.98, 1.3), "kappa": debye(0.98, GAMMA * 0.98, 0.2)}]
    o = reflect(st, lam, theta_deg=40.0)
    ok["passive_A_in_0_1"] = bool(np.all((o["A"] > -1e-12) & (o["A"] < 1 + 1e-12)))
    return ok


if __name__ == "__main__":
    print(self_test())
