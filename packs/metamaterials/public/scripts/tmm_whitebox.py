"""White-box planar wave solver (commons: readable by generator AND solver).

Characteristic-matrix transfer-matrix method for stacks of (eps, mu) layers and
zero-thickness resistive sheets, oblique TE/TM, PEC-backed or semi-infinite exit.

Conventions (match PACK.md): time dependence exp(-i*omega*t); passive media have
Im(eps) >= 0 and Im(mu) >= 0; lengths and wavelengths in the SAME unit (mm by
default for RF, um for optics); frequency in GHz is derived as 299.792458 / lambda_mm.

Layer spec (dict):
  {"kind": "layer", "d": thickness, "eps": complex | callable(lam)->complex, "mu": ...}
  {"kind": "sheet", "g": normalized sheet conductance (Z0 * sigma_s), may be complex | callable}
Exit: "pec" or {"eps": ..., "mu": ...} (semi-infinite).

Dispersion helpers are causal and passive by construction (Debye, Lorentz, Drude).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

C_MM_GHZ = 299.792458  # c in mm*GHz


def freq_ghz(lam_mm: np.ndarray | float) -> np.ndarray:
    return C_MM_GHZ / np.asarray(lam_mm, dtype=float)


def debye(eps_inf: float, eps_s: float, f_relax_ghz: float) -> Callable[[np.ndarray], np.ndarray]:
    """eps(f) = eps_inf + (eps_s - eps_inf) / (1 - i f / f_r); static value eps_s."""
    def fn(lam_mm: np.ndarray) -> np.ndarray:
        f = freq_ghz(lam_mm)
        return eps_inf + (eps_s - eps_inf) / (1.0 - 1j * f / f_relax_ghz)
    fn.static_value = float(eps_s)  # type: ignore[attr-defined]
    return fn


def lorentz(x_inf: float, x_s: float, f0_ghz: float, gamma_ghz: float) -> Callable[[np.ndarray], np.ndarray]:
    """x(f) = x_inf + (x_s - x_inf) f0^2 / (f0^2 - f^2 - i gamma f); static value x_s (use for mu or eps)."""
    def fn(lam_mm: np.ndarray) -> np.ndarray:
        f = freq_ghz(lam_mm)
        return x_inf + (x_s - x_inf) * f0_ghz**2 / (f0_ghz**2 - f**2 - 1j * gamma_ghz * f)
    fn.static_value = float(x_s)  # type: ignore[attr-defined]
    return fn


def static_value(x: Any) -> float:
    """Static (f -> 0) real value of a material parameter; constants return Re(x)."""
    if callable(x):
        sv = getattr(x, "static_value", None)
        if sv is None:
            raise ValueError("callable material lacks .static_value; cannot evaluate bounds")
        return float(sv)
    return float(np.real(x))


def _eval(x: Any, lam: np.ndarray) -> np.ndarray:
    v = x(lam) if callable(x) else x
    return np.broadcast_to(np.asarray(v, dtype=complex), lam.shape).astype(complex)


def _kz_norm(eps: np.ndarray, mu: np.ndarray, s2: float) -> np.ndarray:
    kz = np.sqrt(eps * mu - s2 + 0j)
    return np.where(np.imag(kz) < 0, -kz, kz)  # decaying/outgoing branch


def _admittance(eps: np.ndarray, mu: np.ndarray, kz: np.ndarray, pol: str) -> np.ndarray:
    return kz / mu if pol == "TE" else eps / kz


def reflect(stack: Sequence[dict], lam: np.ndarray | float, *, exit: Any = "pec",
            theta_deg: float = 0.0, pol: str = "TE") -> dict[str, np.ndarray]:
    """Return complex r, t and power R, T, A over wavelengths `lam` (incident from vacuum)."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    s2 = np.sin(np.deg2rad(theta_deg)) ** 2
    k0 = 2.0 * np.pi / lam
    y0 = _admittance(np.ones_like(lam, complex), np.ones_like(lam, complex), _kz_norm(np.ones_like(lam, complex), np.ones_like(lam, complex), s2), pol)
    m11 = np.ones_like(lam, complex); m12 = np.zeros_like(lam, complex)
    m21 = np.zeros_like(lam, complex); m22 = np.ones_like(lam, complex)
    for layer in stack:
        if layer.get("kind", "layer") == "sheet":
            g = _eval(layer["g"], lam)
            a11, a12, a21, a22 = np.ones_like(g), np.zeros_like(g), g, np.ones_like(g)
        else:
            eps, mu = _eval(layer["eps"], lam), _eval(layer.get("mu", 1.0), lam)
            kz = _kz_norm(eps, mu, s2)
            y = _admittance(eps, mu, kz, pol)
            delta = kz * k0 * float(layer["d"])
            c, s = np.cos(delta), np.sin(delta)
            a11, a12, a21, a22 = c, -1j * s / y, -1j * y * s, c
        m11, m12, m21, m22 = m11 * a11 + m12 * a21, m11 * a12 + m12 * a22, m21 * a11 + m22 * a21, m21 * a12 + m22 * a22
    if isinstance(exit, str) and exit.lower() == "pec":
        b, cc = m12, m22
        r = (y0 * b - cc) / (y0 * b + cc)
        t = np.zeros_like(r)
        T = np.zeros(lam.shape)
    else:
        eps_e, mu_e = _eval(exit.get("eps", 1.0), lam), _eval(exit.get("mu", 1.0), lam)
        ys = _admittance(eps_e, mu_e, _kz_norm(eps_e, mu_e, s2), pol)
        b, cc = m11 + m12 * ys, m21 + m22 * ys
        r = (y0 * b - cc) / (y0 * b + cc)
        t = 2.0 * y0 / (y0 * b + cc)
        T = np.real(ys) / np.real(y0) * np.abs(t) ** 2
    R = np.abs(r) ** 2
    return {"r": r, "t": t, "R": R, "T": T, "A": 1.0 - R - T}


def stack_mu_static_thickness(stack: Sequence[dict]) -> float:
    """Sum_i mu_s,i * d_i (sheets contribute 0) — the right-hand side of the Rozanov bound / 2pi^2."""
    return float(sum(static_value(l.get("mu", 1.0)) * float(l["d"]) for l in stack if l.get("kind", "layer") != "sheet"))


def material(spec: dict) -> Any:
    """Build eps/mu from a JSON model spec: {"model": "const"|"debye"|"lorentz", ...}."""
    m = spec["model"]
    if m == "const":
        return complex(spec["value"]) if isinstance(spec["value"], (int, float, complex)) else complex(*spec["value"])
    if m == "debye":
        return debye(spec["eps_inf"], spec["eps_s"], spec["f_relax_ghz"])
    if m == "lorentz":
        return lorentz(spec["x_inf"], spec["x_s"], spec["f0_ghz"], spec["gamma_ghz"])
    raise ValueError(f"unknown material model {m!r}")


def load_catalog(path: str | None = None) -> dict:
    import json, pathlib
    p = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parents[1] / "assets" / "rf_absorber_materials.json"
    return json.loads(p.read_text(encoding="utf-8"))


def build_stack(layers: Sequence[dict], catalog: dict | None = None) -> list[dict]:
    """JSON design -> solver stack. Design entries: {"material": name, "d": mm} or {"sheet_g": g}."""
    cat = (catalog or load_catalog())["materials"]
    out: list[dict] = []
    for e in layers:
        if "sheet_g" in e:
            out.append({"kind": "sheet", "g": float(e["sheet_g"])})
        else:
            mspec = cat[e["material"]]
            out.append({"kind": "layer", "d": float(e["d"]), "eps": material(mspec["eps"]),
                        "mu": material(mspec.get("mu", {"model": "const", "value": 1.0})), "material": e["material"]})
    return out


def self_test() -> dict[str, bool]:
    lam = np.linspace(5.0, 50.0, 64)
    ok: dict[str, bool] = {}
    # 1) bare PEC reflects totally with r = -1
    ok["pec_r_minus_one"] = bool(np.allclose(reflect([], lam)["r"], -1.0))
    # 2) lossless slab on lossless substrate conserves energy (both polarizations, oblique)
    st = [{"d": 3.1, "eps": 4.0}, {"d": 1.7, "eps": 2.25, "mu": 1.0}]
    for pol in ("TE", "TM"):
        o = reflect(st, lam, exit={"eps": 2.25}, theta_deg=35.0, pol=pol)
        ok[f"energy_{pol}"] = bool(np.allclose(o["R"] + o["T"], 1.0, atol=1e-10))
    # 3) single interface reproduces Fresnel at normal incidence
    o = reflect([], lam, exit={"eps": 4.0})
    ok["fresnel"] = bool(np.allclose(o["r"], (1 - 2) / (1 + 2)))
    # 4) quarter-wave AR coating: n1 = sqrt(n_sub) gives R = 0 at design wavelength
    n_sub, lam0 = 2.0, 20.0
    o = reflect([{"d": lam0 / (4 * np.sqrt(n_sub)), "eps": n_sub}], np.array([lam0]), exit={"eps": n_sub**2})
    ok["quarter_wave_ar"] = bool(o["R"][0] < 1e-12)
    # 5) Salisbury screen: 377-ohm sheet (g = 1) at lambda/4 above PEC absorbs fully
    o = reflect([{"kind": "sheet", "g": 1.0}, {"d": lam0 / 4, "eps": 1.0}], np.array([lam0]))
    ok["salisbury"] = bool(o["R"][0] < 1e-12)
    # 6) passive lossy stack over PEC: 0 <= A <= 1
    st = [{"d": 2.0, "eps": debye(3.0, 12.0, 4.0), "mu": lorentz(1.0, 3.0, 2.0, 3.0)}]
    o = reflect(st, lam)
    ok["passive_A_in_0_1"] = bool(np.all((o["A"] > -1e-12) & (o["A"] < 1 + 1e-12)))
    return ok


if __name__ == "__main__":
    print(self_test())
