"""Self-contained physically exact metamaterial problem-family generators & LLM hook protocol.

Implements 4 genuinely hard, method-neutral metamaterial problem families using Backward
Witness-First Carving (`y* -> x`):
  1. `phononic_bandgap_1d`: Exact 1D multi-layer Bloch-Floquet transfer-matrix dispersion
     balancing broadband stopband gap-to-midgap ratio, low effective density, high static
     Reuss axial modulus, finite lab solid catalog, and +/-5-8% thickness tolerance corners.
  2. `thermal_photonic_selective_stack`: Exact Parratt Fresnel multilayer TMM with dispersive
     complex refractive indices (Drude/Lorentz/Sellmeier) on realistic lossy Al reflector,
     balancing AM1.5 solar reflectance, 8-13 um atmospheric emissivity, 0-60 deg oblique
     stability, total stack thickness cap, and +/-6-9% deposition drift corners.
  3. `auxetic_reentrant_lattice`: Exact 2D periodic Timoshenko beam-frame FEM homogenization
     of a rib-reinforced re-entrant auxetic cell with shear-corrected Euler-Engesser strut
     buckling & yield, balancing negative Poisson's ratio, specific stiffness, relative
     density, buckling reserve, and +/-7-10% additive-manufacturing erosion/swell corners.
  4. `ventilated_acoustic_metasurface`: Exact two-port coupled acoustic transfer matrix of
     an ultra-subwavelength ventilated barrier with 4 asymmetric micro-perforated coiled-space
     Fabry-Perot resonators (Maa/Stinson Bessel thermoviscous losses), balancing broadband
     low-frequency absorption, transmission loss, open ventilation area, subwavelength
     depth (<= lambda_max / 15), coiled volume packing, and +/-5-8% tolerance corners.

Every generated `verify.py` is 100% standalone (pure Python/NumPy/SciPy, zero `metron.*`
imports) and embeds an analytical/conservation `self_test()`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import jv

from metron.generator.open_world.schema import (
    ConceptPrimitive,
    VerifierAuditReport,
    assert_method_neutral,
)
from metron.generator.open_world.verifier_audit import (
    audit_verifier_package,
    run_verifier_single,
)

ALL_PHYSICS_FAMILIES: tuple[str, ...] = (
    "phononic_bandgap_1d",
    "thermal_photonic_selective_stack",
    "auxetic_reentrant_lattice",
    "ventilated_acoustic_metasurface",
)

FAMILY_SUBDOMAINS: dict[str, str] = {
    "phononic_bandgap_1d": "acoustic_phononic",
    "thermal_photonic_selective_stack": "thermal_radiative",
    "auxetic_reentrant_lattice": "mechanical_architected",
    "ventilated_acoustic_metasurface": "acoustic_phononic",
}


@dataclass(frozen=True)
class HardnessConfig:
    """Continuous & structural difficulty knobs for backward witness-first synthesis."""

    hardness_level: int = 1
    target_tightness: float = 0.72
    perturbation_frac: float = 0.05
    n_coupled_objectives: int = 3
    de_cliche_seed: int = 0

    def escalate(self) -> HardnessConfig:
        """Return a strictly harder configuration for the next escalation round."""
        next_tight = min(0.95, max(self.target_tightness + 0.12, 1.0 - 0.45 * (1.0 - self.target_tightness)))
        next_pert = min(0.10, round(self.perturbation_frac + 0.015, 4))
        next_obj = min(4, self.n_coupled_objectives + 1)
        return HardnessConfig(
            hardness_level=self.hardness_level + 1,
            target_tightness=round(next_tight, 4),
            perturbation_frac=next_pert,
            n_coupled_objectives=next_obj,
            de_cliche_seed=self.de_cliche_seed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardness_level": self.hardness_level,
            "target_tightness": self.target_tightness,
            "perturbation_frac": self.perturbation_frac,
            "n_coupled_objectives": self.n_coupled_objectives,
            "de_cliche_seed": self.de_cliche_seed,
        }


@dataclass(frozen=True)
class SynthesizedDraft:
    """Pre-audit synthesized task package containing problem spec, standalone verify.py, and witness."""

    family_id: str
    subdomain: str
    title: str
    concept_tags: tuple[str, ...]
    literature_anchors: tuple[str, ...]
    problem_statement: str
    candidate_schema: dict[str, Any]
    verifier_source: str
    witness_solution: dict[str, Any]
    witness_metrics: dict[str, Any]
    hardness: HardnessConfig
    metadata: dict[str, Any] = field(default_factory=dict)


class ExternalTaskSynthesizer(Protocol):
    """Protocol allowing external LLM proposers to synthesize novel metamaterial tasks."""

    def __call__(
        self,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
    ) -> SynthesizedDraft: ...


def synthesize_from_llm_hook(
    hook: ExternalTaskSynthesizer | Callable[[tuple[ConceptPrimitive, ...], HardnessConfig, int], SynthesizedDraft],
    concepts: tuple[ConceptPrimitive, ...] | list[ConceptPrimitive],
    hardness: HardnessConfig,
    *,
    seed: int = 42,
    audit_random_samples: int = 64,
    timeout_sec: float = 10.0,
    max_random_pass_rate: float = 0.10,
) -> tuple[SynthesizedDraft, VerifierAuditReport, dict[str, Any]]:
    """Invoke an external LLM synthesizer hook and run full neutrality & 5-gate verification."""
    concept_tuple = tuple(concepts)
    draft = hook(concept_tuple, hardness, seed)
    assert_method_neutral(draft.title, field_name="title")
    assert_method_neutral(draft.problem_statement, field_name="problem_statement")

    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=audit_random_samples,
        seed=seed,
        timeout_sec=timeout_sec,
        max_random_pass_rate=max_random_pass_rate,
    )
    witness_eval = run_verifier_single(
        draft.verifier_source,
        draft.witness_solution,
        timeout_sec=timeout_sec,
        skip_ast_check=not audit.g1_ast_safe,
    ) if audit.g1_ast_safe else {"ok": False, "report": {}}
    return draft, audit, witness_eval.get("report", {})


def _concept_metadata(
    concepts: tuple[ConceptPrimitive, ...],
    default_tags: tuple[str, ...] | str,
    default_anchors: tuple[str, ...] | str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    tags = [default_tags] if isinstance(default_tags, str) else list(default_tags)
    anchors = [default_anchors] if isinstance(default_anchors, str) else list(default_anchors)
    for c in concepts:
        if c.concept_id and c.concept_id not in tags:
            tags.append(c.concept_id)
        for t in c.tags:
            if t not in tags:
                tags.append(t)
        if c.literature_ref and c.literature_ref not in anchors:
            anchors.append(c.literature_ref)
    return tuple(tags), tuple(anchors)


# ===========================================================================
# FAMILY 1: 1D Multi-Layer Phononic Bandgap Laminate (Bloch-Floquet TMM)
# ===========================================================================

_PHONONIC_CATALOG: dict[str, tuple[float, float]] = {
    # material_id: (density kg/m^3, longitudinal wave speed m/s)
    "tungsten": (19300.0, 5220.0),
    "lead": (11340.0, 2160.0),
    "steel_304": (7900.0, 5790.0),
    "titanium_ti64": (4430.0, 6100.0),
    "silicon_carbide": (3210.0, 12200.0),
    "aluminum_6061": (2700.0, 6320.0),
    "epoxy_structural": (1220.0, 2650.0),
    "pmma": (1180.0, 2730.0),
    "polycarbonate": (1200.0, 2270.0),
    "silicone_elastomer": (1080.0, 1050.0),
}

_PHONONIC_VERIFY_TEMPLATE = '''"""Standalone verifier: 1D Multi-Layer Elastic Phononic Bandgap Laminate."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

CATALOG = {
    "tungsten": (19300.0, 5220.0),
    "lead": (11340.0, 2160.0),
    "steel_304": (7900.0, 5790.0),
    "titanium_ti64": (4430.0, 6100.0),
    "silicon_carbide": (3210.0, 12200.0),
    "aluminum_6061": (2700.0, 6320.0),
    "epoxy_structural": (1220.0, 2650.0),
    "pmma": (1180.0, 2730.0),
    "polycarbonate": (1200.0, 2270.0),
    "silicone_elastomer": (1080.0, 1050.0),
}


def _cell_transfer_half_trace_and_det(rhos, cs, ds_m, freqs_hz):
    w = 2.0 * np.pi * freqs_hz
    m00 = np.ones_like(w, dtype=np.float64)
    m01 = np.zeros_like(w, dtype=np.float64)
    m10 = np.zeros_like(w, dtype=np.float64)
    m11 = np.ones_like(w, dtype=np.float64)
    for rho, c, d in zip(rhos, cs, ds_m):
        z = rho * c
        kd = (w / c) * d
        ck = np.cos(kd)
        sk = np.sin(kd)
        t00 = ck
        t01 = sk / z
        t10 = -z * sk
        t11 = ck
        n00 = t00 * m00 + t01 * m10
        n01 = t00 * m01 + t01 * m11
        n10 = t10 * m00 + t11 * m10
        n11 = t10 * m01 + t11 * m11
        m00, m01, m10, m11 = n00, n01, n10, n11
    half_tr = 0.5 * (m00 + m11)
    det = m00 * m11 - m01 * m10
    return half_tr, det


def _eval_corner(rhos, cs, ds_mm, f_center_hz, freqs_hz, atten_thresh):
    ds_m = np.asarray(ds_mm, dtype=np.float64) * 1e-3
    a_m = float(np.sum(ds_m))
    rho_eff = float(np.sum(np.asarray(rhos) * ds_m) / a_m)
    moduli_gpa = (np.asarray(rhos) * (np.asarray(cs) ** 2)) * 1e-9
    reuss_gpa = float(1.0 / np.sum((ds_m / a_m) / moduli_gpa))
    half_tr, _ = _cell_transfer_half_trace_and_det(rhos, cs, ds_m, freqs_hz)
    in_gap = np.abs(half_tr) >= atten_thresh

    idx_c = int(np.argmin(np.abs(freqs_hz - f_center_hz)))
    if not bool(in_gap[idx_c]):
        gap_ratio = 0.0
        f_lo = float(f_center_hz)
        f_hi = float(f_center_hz)
    else:
        lo = idx_c
        while lo > 0 and bool(in_gap[lo - 1]):
            lo -= 1
        hi = idx_c
        n_f = len(freqs_hz)
        while hi + 1 < n_f and bool(in_gap[hi + 1]):
            hi += 1
        f_lo = float(freqs_hz[lo])
        f_hi = float(freqs_hz[hi])
        gap_ratio = float(2.0 * (f_hi - f_lo) / max(f_hi + f_lo, 1e-9))

    return {
        "gap_ratio": gap_ratio,
        "f_lo_khz": f_lo * 1e-3,
        "f_hi_khz": f_hi * 1e-3,
        "rho_eff": rho_eff,
        "E_eff_gpa": reuss_gpa,
        "a_mm": a_m * 1e3,
    }


def self_test():
    freqs = np.linspace(15e3, 280e3, 180)
    # 1. Exact unimodularity det(M) == 1 on asymmetric 4-layer stack
    rhos = [3210.0, 1200.0, 4430.0, 1220.0]
    cs = [12200.0, 2270.0, 6100.0, 2650.0]
    ds = [0.0022, 0.0031, 0.0018, 0.0027]
    _, det = _cell_transfer_half_trace_and_det(rhos, cs, ds, freqs)
    det_err = float(np.max(np.abs(det - 1.0)))

    # 2. Homogeneous medium analytical check: 0.5*Tr(M) == cos(w*a/c)
    rhos_h = [2700.0, 2700.0, 2700.0]
    cs_h = [6320.0, 6320.0, 6320.0]
    ds_h = [0.002, 0.003, 0.004]
    ht_h, _ = _cell_transfer_half_trace_and_det(rhos_h, cs_h, ds_h, freqs)
    exact_h = np.cos((2.0 * np.pi * freqs / 6320.0) * sum(ds_h))
    homog_err = float(np.max(np.abs(ht_h - exact_h)))

    # 3. Exact 2-layer Rytov analytical dispersion match
    r1, c1, d1 = 7900.0, 5790.0, 0.0035
    r2, c2, d2 = 1180.0, 2730.0, 0.0052
    ht_2, _ = _cell_transfer_half_trace_and_det([r1, r2], [c1, c2], [d1, d2], freqs)
    w = 2.0 * np.pi * freqs
    z1, z2 = r1 * c1, r2 * c2
    rytov = np.cos(w * d1 / c1) * np.cos(w * d2 / c2) - 0.5 * (z1 / z2 + z2 / z1) * np.sin(w * d1 / c1) * np.sin(w * d2 / c2)
    rytov_err = float(np.max(np.abs(ht_2 - rytov)))

    passed = (det_err < 1e-10) and (homog_err < 1e-10) and (rytov_err < 1e-10)
    return {
        "passed": bool(passed),
        "det_err": det_err,
        "homog_err": homog_err,
        "rytov_err": rytov_err,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["candidate must be a dict"]}

    n_layers = int(CONFIG["n_layers"])
    mats = candidate.get("materials")
    thks = candidate.get("thicknesses_mm")
    if not isinstance(mats, list) or not isinstance(thks, list) or len(mats) != n_layers or len(thks) != n_layers:
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["invalid array lengths"]}

    rhos = []
    cs = []
    ds_nom = []
    d_lo = float(CONFIG["d_min_mm"])
    d_hi = float(CONFIG["d_max_mm"])
    for m, d in zip(mats, thks):
        if m not in CATALOG:
            return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"material": -1.0}, "metrics": {}, "reasons": [f"unknown material: {m}"]}
        if not isinstance(d, (int, float)) or isinstance(d, bool) or not math.isfinite(float(d)):
            return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"thickness": -1.0}, "metrics": {}, "reasons": ["non-finite thickness"]}
        df = float(d)
        rhos.append(CATALOG[m][0])
        cs.append(CATALOG[m][1])
        ds_nom.append(df)

    bound_margin = min(min(d - d_lo for d in ds_nom), min(d_hi - d for d in ds_nom))
    if bound_margin < 0.0:
        return {"passed": False, "primary_score": 0.0, "min_margin": float(bound_margin), "margins": {"bounds": float(bound_margin)}, "metrics": {}, "reasons": ["thickness out of bounds"]}

    eps = float(CONFIG["perturbation_frac"])
    f_center_hz = float(CONFIG["f_center_khz"]) * 1e3
    freqs_hz = np.linspace(float(CONFIG["f_scan_lo_khz"]) * 1e3, float(CONFIG["f_scan_hi_khz"]) * 1e3, int(CONFIG["n_freq"]))
    atten_thresh = float(CONFIG["atten_thresh"])

    corners = [
        [1.0] * n_layers,
        [1.0 - eps] * n_layers,
        [1.0 + eps] * n_layers,
        [1.0 + eps if i % 2 == 0 else 1.0 - eps for i in range(n_layers)],
        [1.0 - eps if i % 2 == 0 else 1.0 + eps for i in range(n_layers)],
    ]
    evals = [
        _eval_corner(rhos, cs, [d * s for d, s in zip(ds_nom, scales)], f_center_hz, freqs_hz, atten_thresh)
        for scales in corners
    ]
    nom = evals[0]
    wc_gap = min(e["gap_ratio"] for e in evals)
    wc_rho = max(e["rho_eff"] for e in evals)
    wc_E = min(e["E_eff_gpa"] for e in evals)
    wc_a = max(e["a_mm"] for e in evals)

    gap_target = float(CONFIG["target_gap_ratio"])
    rho_max = float(CONFIG["max_rho_eff"])
    E_min = float(CONFIG["min_E_eff_gpa"])
    a_max = float(CONFIG["max_cell_a_mm"])

    margins = {
        "wc_gap_ratio": (wc_gap - gap_target) / max(gap_target, 0.1),
        "wc_rho_eff": (rho_max - wc_rho) / max(rho_max, 100.0),
        "wc_E_eff_gpa": (wc_E - E_min) / max(E_min, 1.0),
        "wc_cell_a_mm": (a_max - wc_a) / max(a_max, 1.0),
    }
    if int(CONFIG.get("min_distinct_materials", 2)) > 1:
        n_dist = len(set(mats))
        min_dist = int(CONFIG["min_distinct_materials"])
        margins["distinct_materials"] = float(n_dist - min_dist)

    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    return {
        "passed": passed,
        "primary_score": float(wc_gap),
        "nominal_score": float(nom["gap_ratio"]),
        "worst_case_score": float(wc_gap),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "nominal_gap_ratio": float(nom["gap_ratio"]),
            "wc_gap_ratio": float(wc_gap),
            "wc_rho_eff_kg_m3": float(wc_rho),
            "wc_E_eff_gpa": float(wc_E),
            "wc_cell_a_mm": float(wc_a),
            "nominal_f_lo_khz": float(nom["f_lo_khz"]),
            "nominal_f_hi_khz": float(nom["f_hi_khz"]),
        },
        "reasons": reasons,
    }
'''


def _phononic_eval_fast(
    mats: list[str],
    ds_nom: list[float],
    f_center_hz: float,
    freqs_hz: np.ndarray,
    eps: float,
    atten_thresh: float,
) -> dict[str, float]:
    rhos = np.array([_PHONONIC_CATALOG[m][0] for m in mats], dtype=np.float64)
    cs = np.array([_PHONONIC_CATALOG[m][1] for m in mats], dtype=np.float64)
    moduli_gpa = (rhos * (cs**2)) * 1e-9
    n = len(mats)
    w = 2.0 * np.pi * freqs_hz
    idx_c = int(np.argmin(np.abs(freqs_hz - f_center_hz)))
    n_f = len(freqs_hz)

    corners = (
        np.ones(n),
        np.full(n, 1.0 - eps),
        np.full(n, 1.0 + eps),
        np.array([1.0 + eps if i % 2 == 0 else 1.0 - eps for i in range(n)]),
        np.array([1.0 - eps if i % 2 == 0 else 1.0 + eps for i in range(n)]),
    )
    ds_arr = np.asarray(ds_nom, dtype=np.float64)
    gaps = []
    rhos_eff = []
    Es_eff = []
    as_mm = []
    for sc in corners:
        ds_m = ds_arr * sc * 1e-3
        a_m = float(np.sum(ds_m))
        rhos_eff.append(float(np.sum(rhos * ds_m) / a_m))
        Es_eff.append(float(1.0 / np.sum((ds_m / a_m) / moduli_gpa)))
        as_mm.append(a_m * 1e3)
        m00 = np.ones(n_f, dtype=np.float64)
        m01 = np.zeros(n_f, dtype=np.float64)
        m10 = np.zeros(n_f, dtype=np.float64)
        m11 = np.ones(n_f, dtype=np.float64)
        for i in range(n):
            z = rhos[i] * cs[i]
            kd = (w / cs[i]) * ds_m[i]
            ck = np.cos(kd)
            sk = np.sin(kd)
            n00 = ck * m00 + (sk / z) * m10
            n01 = ck * m01 + (sk / z) * m11
            n10 = (-z * sk) * m00 + ck * m10
            n11 = (-z * sk) * m01 + ck * m11
            m00, m01, m10, m11 = n00, n01, n10, n11
        in_gap = np.abs(0.5 * (m00 + m11)) >= atten_thresh
        if not bool(in_gap[idx_c]):
            gaps.append(0.0)
        else:
            lo = idx_c
            while lo > 0 and bool(in_gap[lo - 1]):
                lo -= 1
            hi = idx_c
            while hi + 1 < n_f and bool(in_gap[hi + 1]):
                hi += 1
            gaps.append(float(2.0 * (freqs_hz[hi] - freqs_hz[lo]) / (freqs_hz[hi] + freqs_hz[lo])))

    return {
        "nominal_gap": gaps[0],
        "wc_gap": min(gaps),
        "wc_rho": max(rhos_eff),
        "wc_E": min(Es_eff),
        "wc_a": max(as_mm),
    }


def synthesize_phononic_bandgap_1d(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for 1D multi-layer elastic phononic bandgap laminate."""
    hc = hardness or HardnessConfig()
    # Operating band depends deterministically on de_cliche_seed so escalation tightens the SAME problem
    rng = np.random.default_rng(10007 + 101 * hc.de_cliche_seed)

    # De-clichéd operating frequency center and constraints
    f_center_khz = round(float(rng.uniform(92.0, 158.0)), 1)
    f_scan_lo_khz = round(f_center_khz * 0.25, 1)
    f_scan_hi_khz = round(f_center_khz * 2.45, 1)
    n_freq = 220
    freqs_hz = np.linspace(f_scan_lo_khz * 1e3, f_scan_hi_khz * 1e3, n_freq)
    f_center_hz = f_center_khz * 1e3
    atten_thresh = 1.12  # cosh(alpha*a) >= 1.12 -> genuine attenuation stopband
    n_layers = 4
    d_min_mm, d_max_mm = 0.6, 8.5

    # Tight structural bounds enforced during witness search
    rho_search_cap = 2650.0 if hc.n_coupled_objectives >= 3 else 3100.0
    E_search_floor = 12.5 if hc.n_coupled_objectives >= 3 else 9.5
    a_search_cap = round(float(2100.0 / f_center_khz), 2)  # scales naturally with wavelength
    min_distinct = 3 if hc.hardness_level >= 2 else 2

    motifs = [
        ["silicon_carbide", "epoxy_structural", "titanium_ti64", "pmma"],
        ["silicon_carbide", "polycarbonate", "aluminum_6061", "epoxy_structural"],
        ["silicon_carbide", "epoxy_structural", "silicon_carbide", "polycarbonate"],
        ["steel_304", "epoxy_structural", "silicon_carbide", "pmma"],
    ]
    if min_distinct >= 3:
        motifs = [m for m in motifs if len(set(m)) >= 3]

    best_score = -1e9
    best_cand: dict[str, Any] | None = None
    best_eval: dict[str, float] | None = None

    bounds = [(d_min_mm, min(d_max_mm, a_search_cap * 0.55))] * n_layers

    for m_idx, mats in enumerate(motifs):
        def objective(x: np.ndarray) -> float:
            ev = _phononic_eval_fast(mats, x.tolist(), f_center_hz, freqs_hz, hc.perturbation_frac, atten_thresh)
            pen = 0.0
            if ev["wc_rho"] > rho_search_cap:
                pen += 4.0 * ((ev["wc_rho"] - rho_search_cap) / rho_search_cap) + 0.5
            if ev["wc_E"] < E_search_floor:
                pen += 4.0 * ((E_search_floor - ev["wc_E"]) / E_search_floor) + 0.5
            if ev["wc_a"] > a_search_cap:
                pen += 4.0 * ((ev["wc_a"] - a_search_cap) / a_search_cap) + 0.5
            return -(ev["wc_gap"] - pen)

        res = differential_evolution(
            objective,
            bounds=bounds,
            seed=int(seed + 17 * m_idx + 3 * hc.hardness_level),
            maxiter=24,
            popsize=8,
            tol=1e-3,
            polish=False,
        )
        # Fast Nelder-Mead local polish
        pol = minimize(
            objective,
            res.x,
            method="Nelder-Mead",
            options={"maxiter": 60, "xatol": 1e-3, "fatol": 1e-4},
        )
        x_opt = np.clip(pol.x if pol.fun < res.fun else res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        ev = _phononic_eval_fast(mats, x_opt.tolist(), f_center_hz, freqs_hz, hc.perturbation_frac, atten_thresh)
        feasible_bonus = 0.0
        if ev["wc_rho"] <= rho_search_cap and ev["wc_E"] >= E_search_floor and ev["wc_a"] <= a_search_cap:
            feasible_bonus = 2.0
        score = feasible_bonus + ev["wc_gap"]
        if score > best_score:
            best_score = score
            best_cand = {"materials": list(mats), "thicknesses_mm": [round(float(v), 4) for v in x_opt]}
            best_eval = _phononic_eval_fast(mats, best_cand["thicknesses_mm"], f_center_hz, freqs_hz, hc.perturbation_frac, atten_thresh)

    assert best_cand is not None and best_eval is not None

    # Backward Pareto Frontier Carving: carve targets strictly feasible for witness y*
    t = float(np.clip(hc.target_tightness, 0.15, 0.95))
    # Gap target carved closely below witness wc_gap while keeping safe margin >= 0.015
    gap_margin = max(0.018, best_eval["wc_gap"] * (0.28 * (1.0 - t) + 0.025))
    target_gap_ratio = round(max(0.18, best_eval["wc_gap"] - gap_margin), 4)
    # Secondary constraints tightened monotonically with t
    rho_headroom = 0.04 + 0.24 * (1.0 - t)
    E_headroom = 0.04 + 0.24 * (1.0 - t)
    a_headroom = 0.04 + 0.20 * (1.0 - t)
    max_rho_eff = round(best_eval["wc_rho"] * (1.0 + rho_headroom), 1)
    min_E_eff_gpa = round(best_eval["wc_E"] * (1.0 - E_headroom), 2)
    max_cell_a_mm = round(best_eval["wc_a"] * (1.0 + a_headroom), 2)

    config = {
        "n_layers": n_layers,
        "d_min_mm": d_min_mm,
        "d_max_mm": d_max_mm,
        "f_center_khz": f_center_khz,
        "f_scan_lo_khz": f_scan_lo_khz,
        "f_scan_hi_khz": f_scan_hi_khz,
        "n_freq": n_freq,
        "atten_thresh": atten_thresh,
        "perturbation_frac": hc.perturbation_frac,
        "target_gap_ratio": target_gap_ratio,
        "max_rho_eff": max_rho_eff,
        "min_E_eff_gpa": min_E_eff_gpa,
        "max_cell_a_mm": max_cell_a_mm,
        "min_distinct_materials": min_distinct,
    }
    verifier_source = _PHONONIC_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema = {
        "type": "object",
        "required": ["materials", "thicknesses_mm"],
        "properties": {
            "materials": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "string", "enum": sorted(_PHONONIC_CATALOG.keys())},
                "description": "Ordered 1D unit-cell layer materials from the laboratory solid catalog.",
            },
            "thicknesses_mm": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "number", "minimum": d_min_mm, "maximum": d_max_mm},
                "unit": "mm",
                "description": "Nominal thickness (mm) of each sublayer in the periodic unit cell.",
            },
        },
    }

    catalog_rows = "\n".join(
        f"  - `{k}`: density = {v[0]:.0f} kg/m^3, longitudinal wave speed c_L = {v[1]:.0f} m/s, "
        f"P-wave modulus M = {v[0]*v[1]**2*1e-9:.2f} GPa"
        for k, v in sorted(_PHONONIC_CATALOG.items())
    )
    pert_pct = hc.perturbation_frac * 100.0
    problem_statement = (
        f"## Broadband Robust Elastic Phononic Bandgap Laminate Design ({f_center_khz:.1f} kHz)\n\n"
        f"Design a {n_layers}-layer periodic 1D elastic laminate unit cell using materials from the "
        f"laboratory catalog below. Under exact longitudinal-wave Bloch-Floquet transfer-matrix "
        f"dispersion (`cos(q*a) = 0.5 * Tr(M(omega))`), the unit cell must open a deep continuous "
        f"attenuation stopband (`|0.5 * Tr(M)| >= {atten_thresh:.2f}`) spanning the target operating "
        f"frequency `f_center = {f_center_khz:.1f} kHz` while simultaneously staying lightweight, "
        f"mechanically stiff under static axial compression, and compact.\n\n"
        f"### Hard Physical & Manufacturing Requirements (Worst-Case Across +/-{pert_pct:.1f}% Layer Thickness Drift)\n"
        f"Every requirement below must hold simultaneously across the nominal laminate AND all 4 "
        f"worst-case thickness manufacturing corners (uniform -{pert_pct:.1f}%, uniform +{pert_pct:.1f}%, "
        f"and both alternating +/-{pert_pct:.1f}% odd/even layer-drift patterns):\n"
        f"1. **Stopband Gap-to-Midgap Ratio**: continuous stopband enclosing `{f_center_khz:.1f} kHz` "
        f"must achieve worst-case `2*(f_hi - f_lo)/(f_hi + f_lo) >= {target_gap_ratio:.4f}` "
        f"(scanned across `{f_scan_lo_khz:.1f}` to `{f_scan_hi_khz:.1f} kHz`).\n"
        f"2. **Effective Volumetric Mass Density**: worst-case `rho_eff <= {max_rho_eff:.1f} kg/m^3`.\n"
        f"3. **Static Effective Axial Reuss Modulus**: worst-case `E_eff = (sum(d_i / (a * M_i)))^-1 >= {min_E_eff_gpa:.2f} GPa`.\n"
        f"4. **Unit-Cell Lattice Period**: worst-case total thickness `a = sum(d_i) <= {max_cell_a_mm:.2f} mm`, "
        f"with each layer thickness in `[{d_min_mm:.1f}, {d_max_mm:.1f}] mm` and at least "
        f"`{min_distinct}` distinct catalog materials.\n\n"
        f"### Laboratory Material Catalog\n{catalog_rows}\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    tags, anchors = _concept_metadata(
        concepts,
        ("bloch_floquet_tmm", "phononic_stopband", "stiffness_density_pareto", "minmax_thickness_robustness"),
        ("Rytov (1956) Acoustical properties of a thinly laminated medium; Hussein et al., Appl. Mech. Rev. 66 (2014)"),
    )
    return SynthesizedDraft(
        family_id="phononic_bandgap_1d",
        subdomain=FAMILY_SUBDOMAINS["phononic_bandgap_1d"],
        title=f"Robust {n_layers}-Layer Elastic Phononic Bandgap Laminate ({f_center_khz:.1f} kHz)",
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=best_cand,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# FAMILY 2: Dispersive Thermal-Photonic Selective Multilayer Stack (Parratt TMM)
# ===========================================================================

_PHOTONIC_MATERIALS: tuple[str, ...] = ("sio2", "si3n4", "al2o3", "tio2", "hfo2", "mgf2", "zns")

_PHOTONIC_VERIFY_TEMPLATE = '''"""Standalone verifier: Dispersive Thermal-Photonic Selective Multilayer Stack."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

MATERIALS = ("sio2", "si3n4", "al2o3", "tio2", "hfo2", "mgf2", "zns")


def _lorentz_eps(lam_um, eps_inf, oscillators):
    w = 1.0 / np.maximum(lam_um, 1e-6)  # wavenumber in um^-1
    eps = np.full_like(w, eps_inf, dtype=np.complex128)
    for f_osc, lam0, gamma_um in oscillators:
        w0 = 1.0 / lam0
        g = gamma_um / (lam0 * lam0)
        eps = eps + (f_osc * (w0 * w0)) / (w0 * w0 - w * w - 1j * g * w)
    return eps


def _complex_index(mat, lam_um):
    lam = np.asarray(lam_um, dtype=np.float64)
    if mat == "sio2":
        eps = _lorentz_eps(lam, 2.12, [(0.68, 9.25, 0.72), (0.35, 12.4, 1.4), (0.75, 21.0, 2.5)])
        n = np.sqrt(eps)
    elif mat == "si3n4":
        eps = _lorentz_eps(lam, 3.92, [(1.35, 11.4, 2.3), (0.45, 9.8, 1.5)])
        n = np.sqrt(eps)
    elif mat == "al2o3":
        eps = _lorentz_eps(lam, 3.06, [(1.20, 12.9, 1.8), (0.50, 16.5, 2.4)])
        n = np.sqrt(eps)
    elif mat == "tio2":
        eps = _lorentz_eps(lam, 5.75, [(0.18, 0.31, 0.025), (1.10, 18.0, 4.5)])
        n = np.sqrt(eps)
    elif mat == "hfo2":
        eps = _lorentz_eps(lam, 4.05, [(0.12, 0.24, 0.02), (1.40, 16.2, 3.5)])
        n = np.sqrt(eps)
    elif mat == "mgf2":
        eps = _lorentz_eps(lam, 1.90, [(0.55, 22.0, 3.0)])
        n = np.sqrt(eps)
    elif mat == "zns":
        eps = _lorentz_eps(lam, 5.15, [(0.15, 0.32, 0.02), (0.85, 31.0, 4.0)])
        n = np.sqrt(eps)
    elif mat == "al_real":
        # Realistic Drude + 0.82 um interband absorption dip (gives bare Al R_solar ~ 0.86-0.88)
        w = 1.0 / np.maximum(lam, 1e-6)  # um^-1
        wp = 11.8  # plasma wavenumber um^-1
        gd = 0.095
        eps_drude = 1.0 - (wp * wp) / (w * w + 1j * gd * w)
        # Interband Lorentz resonance at 0.82 um
        w0 = 1.0 / 0.82
        g0 = 0.30
        eps_ib = (5.2 * (w0 * w0)) / (w0 * w0 - w * w - 1j * g0 * w)
        n = np.sqrt(eps_drude + eps_ib)
    else:
        raise ValueError(f"Unknown material: {mat}")
    # Enforce Im(n) >= 0 and Re(n) >= 0
    return np.where(np.imag(n) < 0, -n, n)


def _parratt_rt(n_stack, d_um, lam_um, theta0_rad, pol, compute_t=False):
    # n_stack shape: (M+2, L) where 0=air, 1..M=layers, M+1=substrate
    sin0 = n_stack[0] * math.sin(theta0_rad)
    q = np.sqrt(n_stack * n_stack - sin0 * sin0 + 0j)
    flip = (np.imag(q) < 0) | ((np.imag(q) == 0) & (np.real(q) < 0))
    q = np.where(flip, -q, q)

    if pol == "s":
        r_int = (q[:-1] - q[1:]) / (q[:-1] + q[1:])
        t_int = (2.0 * q[:-1]) / (q[:-1] + q[1:])
    else:
        n2 = n_stack * n_stack
        r_int = (n2[1:] * q[:-1] - n2[:-1] * q[1:]) / (n2[1:] * q[:-1] + n2[:-1] * q[1:])
        t_int = (2.0 * n_stack[:-1] * n_stack[1:] * q[:-1]) / (n2[1:] * q[:-1] + n2[:-1] * q[1:])

    n_layers = len(d_um)
    R_eff = r_int[-1].copy()
    T_eff = t_int[-1].copy() if compute_t else None
    k0 = 2.0 * np.pi / lam_um
    for j in range(n_layers, 0, -1):
        delta = k0 * q[j] * d_um[j - 1]
        exp_i = np.exp(1j * delta)
        phi = exp_i * exp_i
        denom = 1.0 + r_int[j - 1] * R_eff * phi
        if compute_t:
            T_eff = (t_int[j - 1] * T_eff * exp_i) / denom
        R_eff = (r_int[j - 1] + R_eff * phi) / denom

    R = np.real(R_eff * np.conj(R_eff))
    if not compute_t:
        return R
    if pol == "s":
        factor = np.real(q[-1]) / np.maximum(np.real(q[0]), 1e-12)
    else:
        factor = np.real(q[-1] / (n_stack[-1] * n_stack[-1])) / np.maximum(
            np.real(q[0] / (n_stack[0] * n_stack[0])), 1e-12
        )
        factor = factor * np.abs(n_stack[-1] / n_stack[0]) ** 2
    T = np.real(T_eff * np.conj(T_eff)) * factor
    return R, T


def _solar_weights(lam_um):
    # AM1.5G spectral irradiance proxy (5778K Planck + O2/H2O atmospheric absorption bands)
    c2 = 14388.0  # um*K
    w = (lam_um ** -5) / np.expm1(c2 / (lam_um * 5778.0))
    # H2O / O2 absorption dips around 0.94, 1.13, 1.38, 1.87 um
    att = (
        1.0
        - 0.35 * np.exp(-((lam_um - 0.94) / 0.04) ** 2)
        - 0.55 * np.exp(-((lam_um - 1.13) / 0.05) ** 2)
        - 0.85 * np.exp(-((lam_um - 1.38) / 0.07) ** 2)
        - 0.85 * np.exp(-((lam_um - 1.87) / 0.09) ** 2)
    )
    w = np.maximum(w * att, 0.0)
    return w / np.sum(w)


def _planck_weights(lam_um, temp_k):
    c2 = 14388.0
    w = (lam_um ** -5) / np.expm1(c2 / (lam_um * temp_k))
    return w / np.sum(w)


def _eval_stack_corner(mats, ds_nm, lam_sol, w_sol, lam_ir, w_ir, angles_deg):
    d_um = np.asarray(ds_nm, dtype=np.float64) * 1e-3
    n_sol = np.vstack(
        [np.ones_like(lam_sol, dtype=np.complex128)]
        + [_complex_index(m, lam_sol) for m in mats]
        + [_complex_index("al_real", lam_sol)]
    )
    n_ir = np.vstack(
        [np.ones_like(lam_ir, dtype=np.complex128)]
        + [_complex_index(m, lam_ir) for m in mats]
        + [_complex_index("al_real", lam_ir)]
    )

    r_sol_ang = []
    eps_ir_ang = []
    ang_weights = []
    for deg in angles_deg:
        th = math.radians(deg)
        rs = 0.5 * (_parratt_rt(n_sol, d_um, lam_sol, th, "s") + _parratt_rt(n_sol, d_um, lam_sol, th, "p"))
        ri = 0.5 * (_parratt_rt(n_ir, d_um, lam_ir, th, "s") + _parratt_rt(n_ir, d_um, lam_ir, th, "p"))
        r_sol_ang.append(float(np.sum(w_sol * rs)))
        eps_ir_ang.append(float(np.sum(w_ir * (1.0 - ri))))
        # Hemispherical cosine-sine weight with small floor at 0 deg
        ang_weights.append(max(0.15, math.sin(th) * math.cos(th)))

    aw = np.asarray(ang_weights, dtype=np.float64)
    aw /= np.sum(aw)
    r_sol_hemi = float(np.sum(aw * np.asarray(r_sol_ang)))
    eps_ir_hemi = float(np.sum(aw * np.asarray(eps_ir_ang)))
    r_sol_oblique = float(r_sol_ang[-1])
    eps_ir_oblique = float(eps_ir_ang[-1])
    fom = eps_ir_hemi - 2.5 * (1.0 - r_sol_hemi)
    return {
        "r_sol_hemi": r_sol_hemi,
        "eps_ir_hemi": eps_ir_hemi,
        "r_sol_oblique": r_sol_oblique,
        "eps_ir_oblique": eps_ir_oblique,
        "fom": float(fom),
        "total_nm": float(np.sum(ds_nm)),
    }


def self_test():
    lam = np.linspace(0.45, 1.6, 30)
    # 1. Exact energy conservation R + T == 1 for lossless 3-layer stack in air at oblique 42 deg
    n_lossless = np.vstack([
        np.ones_like(lam, dtype=np.complex128),
        np.full_like(lam, 1.45 + 0j, dtype=np.complex128),
        np.full_like(lam, 2.30 + 0j, dtype=np.complex128),
        np.full_like(lam, 1.65 + 0j, dtype=np.complex128),
        np.ones_like(lam, dtype=np.complex128),
    ])
    d_test = np.array([0.12, 0.08, 0.15])
    rs, ts = _parratt_rt(n_lossless, d_test, lam, math.radians(42.0), "s", compute_t=True)
    rp, tp = _parratt_rt(n_lossless, d_test, lam, math.radians(42.0), "p", compute_t=True)
    energy_err = float(max(np.max(np.abs(rs + ts - 1.0)), np.max(np.abs(rp + tp - 1.0))))

    # 2. Brewster angle exact zero reflection for TM polarization (air -> n=1.5)
    lam1 = np.array([0.55])
    n_br = np.array([[1.0 + 0j], [1.5 + 0j]])
    r_brewster = float(_parratt_rt(n_br, np.array([]), lam1, math.atan(1.5), "p")[0])

    # 3. Quarter-wave antireflection coating exact zero at design wavelength
    n1 = math.sqrt(1.5)
    d_qw = np.array([0.55 / (4.0 * n1)])
    n_qw = np.array([[1.0 + 0j], [n1 + 0j], [1.5 + 0j]])
    r_qw = float(_parratt_rt(n_qw, d_qw, lam1, 0.0, "s")[0])

    passed = (energy_err < 1e-11) and (r_brewster < 1e-12) and (r_qw < 1e-12)
    return {
        "passed": bool(passed),
        "energy_err": energy_err,
        "brewster_rp": r_brewster,
        "qw_ar_r": r_qw,
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["candidate must be a dict"]}

    n_layers = int(CONFIG["n_layers"])
    mats = candidate.get("materials")
    thks = candidate.get("thicknesses_nm")
    if not isinstance(mats, list) or not isinstance(thks, list) or len(mats) != n_layers or len(thks) != n_layers:
        return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["invalid array lengths"]}

    d_lo = float(CONFIG["d_min_nm"])
    d_hi = float(CONFIG["d_max_nm"])
    ds_nom = []
    for m, d in zip(mats, thks):
        if m not in MATERIALS:
            return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"material": -1.0}, "metrics": {}, "reasons": [f"unknown material: {m}"]}
        if not isinstance(d, (int, float)) or isinstance(d, bool) or not math.isfinite(float(d)):
            return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"thickness": -1.0}, "metrics": {}, "reasons": ["non-finite thickness"]}
        ds_nom.append(float(d))

    bound_margin = min(min(d - d_lo for d in ds_nom), min(d_hi - d for d in ds_nom))
    if bound_margin < 0.0:
        return {"passed": False, "primary_score": -1.0, "min_margin": float(bound_margin), "margins": {"bounds": float(bound_margin)}, "metrics": {}, "reasons": ["thickness out of bounds"]}

    lam_sol = np.linspace(0.35, 2.50, 44)
    w_sol = _solar_weights(lam_sol)
    lam_ir = np.linspace(float(CONFIG["ir_lo_um"]), float(CONFIG["ir_hi_um"]), 36)
    w_ir = _planck_weights(lam_ir, float(CONFIG["ambient_temp_k"]))
    angles = list(CONFIG["angles_deg"])
    eps = float(CONFIG["perturbation_frac"])

    corners = [
        [1.0] * n_layers,
        [1.0 - eps] * n_layers,
        [1.0 + eps] * n_layers,
        [1.0 + eps if i % 2 == 0 else 1.0 - eps for i in range(n_layers)],
        [1.0 - eps if i % 2 == 0 else 1.0 + eps for i in range(n_layers)],
    ]
    evals = [
        _eval_stack_corner(mats, [d * s for d, s in zip(ds_nom, sc)], lam_sol, w_sol, lam_ir, w_ir, angles)
        for sc in corners
    ]
    nom = evals[0]
    wc_r_sol = min(e["r_sol_hemi"] for e in evals)
    wc_eps_ir = min(e["eps_ir_hemi"] for e in evals)
    wc_r_obl = min(e["r_sol_oblique"] for e in evals)
    wc_eps_obl = min(e["eps_ir_oblique"] for e in evals)
    wc_fom = min(e["fom"] for e in evals)
    wc_total_nm = max(e["total_nm"] for e in evals)

    margins = {
        "wc_r_solar": (wc_r_sol - float(CONFIG["min_r_solar"])) / 0.1,
        "wc_eps_ir": (wc_eps_ir - float(CONFIG["min_eps_ir"])) / 0.1,
        "wc_eps_ir_oblique": (wc_eps_obl - float(CONFIG["min_eps_ir_oblique"])) / 0.1,
        "wc_r_solar_oblique": (wc_r_obl - float(CONFIG["min_r_solar_oblique"])) / 0.1,
        "wc_total_thickness": (float(CONFIG["max_total_nm"]) - wc_total_nm) / max(float(CONFIG["max_total_nm"]), 500.0),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    return {
        "passed": passed,
        "primary_score": float(wc_fom),
        "nominal_score": float(nom["fom"]),
        "worst_case_score": float(wc_fom),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "wc_r_solar": float(wc_r_sol),
            "wc_eps_ir": float(wc_eps_ir),
            "wc_r_solar_oblique": float(wc_r_obl),
            "wc_eps_ir_oblique": float(wc_eps_obl),
            "wc_fom": float(wc_fom),
            "nominal_fom": float(nom["fom"]),
            "wc_total_nm": float(wc_total_nm),
        },
        "reasons": reasons,
    }
'''


def _photonic_lorentz(lam_um: np.ndarray, eps_inf: float, oscillators: list[tuple[float, float, float]]) -> np.ndarray:
    w = 1.0 / np.maximum(lam_um, 1e-6)
    eps = np.full_like(w, eps_inf, dtype=np.complex128)
    for f_osc, lam0, gamma_um in oscillators:
        w0 = 1.0 / lam0
        g = gamma_um / (lam0 * lam0)
        eps = eps + (f_osc * (w0 * w0)) / (w0 * w0 - w * w - 1j * g * w)
    return eps


def _photonic_n(mat: str, lam_um: np.ndarray) -> np.ndarray:
    if mat == "sio2":
        n = np.sqrt(_photonic_lorentz(lam_um, 2.12, [(0.68, 9.25, 0.72), (0.35, 12.4, 1.4), (0.75, 21.0, 2.5)]))
    elif mat == "si3n4":
        n = np.sqrt(_photonic_lorentz(lam_um, 3.92, [(1.35, 11.4, 2.3), (0.45, 9.8, 1.5)]))
    elif mat == "al2o3":
        n = np.sqrt(_photonic_lorentz(lam_um, 3.06, [(1.20, 12.9, 1.8), (0.50, 16.5, 2.4)]))
    elif mat == "tio2":
        n = np.sqrt(_photonic_lorentz(lam_um, 5.75, [(0.18, 0.31, 0.025), (1.10, 18.0, 4.5)]))
    elif mat == "hfo2":
        n = np.sqrt(_photonic_lorentz(lam_um, 4.05, [(0.12, 0.24, 0.02), (1.40, 16.2, 3.5)]))
    elif mat == "mgf2":
        n = np.sqrt(_photonic_lorentz(lam_um, 1.90, [(0.55, 22.0, 3.0)]))
    elif mat == "zns":
        n = np.sqrt(_photonic_lorentz(lam_um, 5.15, [(0.15, 0.32, 0.02), (0.85, 31.0, 4.0)]))
    else:
        w = 1.0 / np.maximum(lam_um, 1e-6)
        wp, gd = 11.8, 0.095
        eps_drude = 1.0 - (wp * wp) / (w * w + 1j * gd * w)
        w0 = 1.0 / 0.82
        eps_ib = (5.2 * (w0 * w0)) / (w0 * w0 - w * w - 1j * 0.30 * w)
        n = np.sqrt(eps_drude + eps_ib)
    return np.where(np.imag(n) < 0, -n, n)


def _photonic_parratt_r(n_stack: np.ndarray, d_um: np.ndarray, lam_um: np.ndarray, theta0_rad: float, pol: str) -> np.ndarray:
    sin0 = n_stack[0] * math.sin(theta0_rad)
    q = np.sqrt(n_stack * n_stack - sin0 * sin0 + 0j)
    flip = (np.imag(q) < 0) | ((np.imag(q) == 0) & (np.real(q) < 0))
    q = np.where(flip, -q, q)
    if pol == "s":
        r_int = (q[:-1] - q[1:]) / (q[:-1] + q[1:])
    else:
        n2 = n_stack * n_stack
        r_int = (n2[1:] * q[:-1] - n2[:-1] * q[1:]) / (n2[1:] * q[:-1] + n2[:-1] * q[1:])
    R_eff = r_int[-1].copy()
    k0 = 2.0 * np.pi / lam_um
    for j in range(len(d_um), 0, -1):
        phi = np.exp(2j * k0 * q[j] * d_um[j - 1])
        R_eff = (r_int[j - 1] + R_eff * phi) / (1.0 + r_int[j - 1] * R_eff * phi)
    return np.real(R_eff * np.conj(R_eff))


def synthesize_thermal_photonic_selective_stack(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for dispersive thermal-photonic selective multilayer stack."""
    hc = hardness or HardnessConfig()
    rng = np.random.default_rng(20011 + 211 * hc.de_cliche_seed)

    n_layers = 6
    d_min_nm, d_max_nm = 25.0, 1400.0
    ir_lo_um = round(float(rng.uniform(8.0, 8.4)), 2)
    ir_hi_um = round(float(rng.uniform(12.6, 13.1)), 2)
    ambient_temp_k = round(float(rng.uniform(295.0, 312.0)), 1)
    angles_deg = [0.0, 30.0, 50.0, 60.0]

    lam_sol = np.linspace(0.35, 2.50, 44)
    c2 = 14388.0
    w_sol = (lam_sol**-5) / np.expm1(c2 / (lam_sol * 5778.0))
    w_sol *= np.maximum(
        1.0
        - 0.35 * np.exp(-((lam_sol - 0.94) / 0.04) ** 2)
        - 0.55 * np.exp(-((lam_sol - 1.13) / 0.05) ** 2)
        - 0.85 * np.exp(-((lam_sol - 1.38) / 0.07) ** 2)
        - 0.85 * np.exp(-((lam_sol - 1.87) / 0.09) ** 2),
        0.0,
    )
    w_sol /= np.sum(w_sol)

    lam_ir = np.linspace(ir_lo_um, ir_hi_um, 36)
    w_ir = (lam_ir**-5) / np.expm1(c2 / (lam_ir * ambient_temp_k))
    w_ir /= np.sum(w_ir)

    ang_w = np.array([max(0.15, math.sin(math.radians(a)) * math.cos(math.radians(a))) for a in angles_deg])
    ang_w /= np.sum(ang_w)

    # Precompute dispersive complex indices for fast optimization
    n_sol_map = {m: _photonic_n(m, lam_sol) for m in (*_PHOTONIC_MATERIALS, "al_real")}
    n_ir_map = {m: _photonic_n(m, lam_ir) for m in (*_PHOTONIC_MATERIALS, "al_real")}
    ones_sol = np.ones_like(lam_sol, dtype=np.complex128)
    ones_ir = np.ones_like(lam_ir, dtype=np.complex128)

    eps = max(hc.perturbation_frac, 0.05)
    total_search_cap = 2650.0 if hc.n_coupled_objectives >= 3 else 3100.0
    corners = (
        np.ones(n_layers),
        np.full(n_layers, 1.0 - eps),
        np.full(n_layers, 1.0 + eps),
        np.array([1.0 + eps if i % 2 == 0 else 1.0 - eps for i in range(n_layers)]),
        np.array([1.0 - eps if i % 2 == 0 else 1.0 + eps for i in range(n_layers)]),
    )

    motifs = [
        ["sio2", "si3n4", "tio2", "mgf2", "tio2", "sio2"],
        ["sio2", "al2o3", "si3n4", "tio2", "mgf2", "tio2"],
        ["sio2", "si3n4", "hfo2", "sio2", "tio2", "mgf2"],
    ]

    def eval_motif(mats: list[str], ds_nm: np.ndarray) -> dict[str, float]:
        ns = np.vstack([ones_sol] + [n_sol_map[m] for m in mats] + [n_sol_map["al_real"]])
        ni = np.vstack([ones_ir] + [n_ir_map[m] for m in mats] + [n_ir_map["al_real"]])
        r_sols, eps_irs, r_obls, eps_obls, foms, tots = [], [], [], [], [], []
        for sc in corners:
            d_c = ds_nm * sc
            d_um = d_c * 1e-3
            ra, ea = [], []
            for a_deg in angles_deg:
                th = math.radians(a_deg)
                rs = 0.5 * (_photonic_parratt_r(ns, d_um, lam_sol, th, "s") + _photonic_parratt_r(ns, d_um, lam_sol, th, "p"))
                ri = 0.5 * (_photonic_parratt_r(ni, d_um, lam_ir, th, "s") + _photonic_parratt_r(ni, d_um, lam_ir, th, "p"))
                ra.append(float(np.sum(w_sol * rs)))
                ea.append(float(np.sum(w_ir * (1.0 - ri))))
            r_h = float(np.sum(ang_w * np.asarray(ra)))
            e_h = float(np.sum(ang_w * np.asarray(ea)))
            r_sols.append(r_h)
            eps_irs.append(e_h)
            r_obls.append(ra[-1])
            eps_obls.append(ea[-1])
            foms.append(e_h - 2.5 * (1.0 - r_h))
            tots.append(float(np.sum(d_c)))
        return {
            "nominal_fom": foms[0],
            "wc_fom": min(foms),
            "wc_r_solar": min(r_sols),
            "wc_eps_ir": min(eps_irs),
            "wc_r_solar_oblique": min(r_obls),
            "wc_eps_ir_oblique": min(eps_obls),
            "wc_total_nm": max(tots),
        }

    # Fast vectorized evaluator across all 5 corners simultaneously for DE search
    corners_mat = np.stack(corners, axis=0)  # (5, 6)

    def _parratt_r_batch(n_stack: np.ndarray, d_um_batch: np.ndarray, lam_um: np.ndarray, theta0_rad: float, pol: str) -> np.ndarray:
        # n_stack: (M+2, L), d_um_batch: (C, M) -> returns (C, L)
        sin0 = n_stack[0] * math.sin(theta0_rad)
        q = np.sqrt(n_stack * n_stack - sin0 * sin0 + 0j)
        flip = (np.imag(q) < 0) | ((np.imag(q) == 0) & (np.real(q) < 0))
        q = np.where(flip, -q, q)
        if pol == "s":
            r_int = (q[:-1] - q[1:]) / (q[:-1] + q[1:])
        else:
            n2 = n_stack * n_stack
            r_int = (n2[1:] * q[:-1] - n2[:-1] * q[1:]) / (n2[1:] * q[:-1] + n2[:-1] * q[1:])
        R_eff = np.broadcast_to(r_int[-1][None, :], (d_um_batch.shape[0], lam_um.shape[0])).copy()
        k0 = 2.0 * np.pi / lam_um
        for j in range(d_um_batch.shape[1], 0, -1):
            phi = np.exp(2j * (d_um_batch[:, j - 1 : j] * (k0 * q[j])[None, :]))
            rj = r_int[j - 1][None, :]
            R_eff = (rj + R_eff * phi) / (1.0 + rj * R_eff * phi)
        return np.real(R_eff * np.conj(R_eff))

    def eval_motif_fast(ns: np.ndarray, ni: np.ndarray, ds_nm: np.ndarray) -> tuple[float, float, float, float]:
        d_c = corners_mat * ds_nm[None, :]  # (5, 6)
        d_um = d_c * 1e-3
        r_ang = np.empty((len(angles_deg), corners_mat.shape[0]), dtype=np.float64)
        e_ang = np.empty((len(angles_deg), corners_mat.shape[0]), dtype=np.float64)
        for a_i, a_deg in enumerate(angles_deg):
            th = math.radians(a_deg)
            rs = 0.5 * (_parratt_r_batch(ns, d_um, lam_sol, th, "s") + _parratt_r_batch(ns, d_um, lam_sol, th, "p"))
            ri = 0.5 * (_parratt_r_batch(ni, d_um, lam_ir, th, "s") + _parratt_r_batch(ni, d_um, lam_ir, th, "p"))
            r_ang[a_i] = rs @ w_sol
            e_ang[a_i] = (1.0 - ri) @ w_ir
        r_h = ang_w @ r_ang
        e_h = ang_w @ e_ang
        wc_fom = float(np.min(e_h - 2.5 * (1.0 - r_h)))
        return wc_fom, float(np.min(e_ang[-1])), float(np.min(r_ang[-1])), float(np.max(np.sum(d_c, axis=1)))

    # Layer-role informed search bounds for witness discovery (top phonon emitters + Bragg reflectors)
    opt_bounds = [
        (350.0, 1250.0),
        (200.0, 1100.0),
        (40.0, 450.0),
        (40.0, 450.0),
        (40.0, 350.0),
        (40.0, 450.0),
    ]
    best_obj = -1e9
    best_cand: dict[str, Any] | None = None
    best_eval: dict[str, float] | None = None

    for idx, mats in enumerate(motifs):
        ns = np.vstack([ones_sol] + [n_sol_map[m] for m in mats] + [n_sol_map["al_real"]])
        ni = np.vstack([ones_ir] + [n_ir_map[m] for m in mats] + [n_ir_map["al_real"]])

        def obj(x: np.ndarray) -> float:
            wc_fom, wc_eobl, wc_robl, wc_tot = eval_motif_fast(ns, ni, x)
            pen = 0.0
            if wc_tot > total_search_cap:
                pen += 2.5 * ((wc_tot - total_search_cap) / total_search_cap) + 0.3
            score = wc_fom + 0.35 * wc_eobl + 0.35 * wc_robl - pen
            return -score

        res = differential_evolution(
            obj,
            bounds=opt_bounds,
            seed=int(seed + 31 * idx + 5 * hc.hardness_level),
            maxiter=14,
            popsize=5,
            tol=1e-3,
            polish=False,
        )
        x_opt = np.clip(res.x, d_min_nm, d_max_nm)
        ds_round = [round(float(v), 2) for v in x_opt]
        ev = eval_motif(mats, np.asarray(ds_round, dtype=np.float64))
        val = ev["wc_fom"] - (0.5 if ev["wc_total_nm"] > total_search_cap else 0.0)
        if val > best_obj:
            best_obj = val
            best_cand = {"materials": list(mats), "thicknesses_nm": ds_round}
            best_eval = ev

    assert best_cand is not None and best_eval is not None

    # Backward Pareto Frontier Carving
    t = float(np.clip(hc.target_tightness, 0.15, 0.95))
    r_drop = max(0.004, 0.032 * (1.0 - t) + 0.004)
    e_drop = max(0.010, 0.105 * (1.0 - t) + 0.012)
    min_r_solar = round(max(0.88, best_eval["wc_r_solar"] - r_drop), 4)
    min_eps_ir = round(max(0.50, best_eval["wc_eps_ir"] - e_drop), 4)
    min_r_obl = round(max(0.86, best_eval["wc_r_solar_oblique"] - r_drop * 1.2), 4)
    min_eps_obl = round(max(0.45, best_eval["wc_eps_ir_oblique"] - e_drop * 1.2), 4)
    max_total_nm = round(best_eval["wc_total_nm"] * (1.0 + 0.04 + 0.22 * (1.0 - t)), 1)

    config = {
        "n_layers": n_layers,
        "d_min_nm": d_min_nm,
        "d_max_nm": d_max_nm,
        "ir_lo_um": ir_lo_um,
        "ir_hi_um": ir_hi_um,
        "ambient_temp_k": ambient_temp_k,
        "angles_deg": angles_deg,
        "perturbation_frac": eps,
        "min_r_solar": min_r_solar,
        "min_eps_ir": min_eps_ir,
        "min_r_solar_oblique": min_r_obl,
        "min_eps_ir_oblique": min_eps_obl,
        "max_total_nm": max_total_nm,
    }
    verifier_source = _PHOTONIC_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema = {
        "type": "object",
        "required": ["materials", "thicknesses_nm"],
        "properties": {
            "materials": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "string", "enum": list(_PHOTONIC_MATERIALS)},
                "description": "Top-to-bottom optical dielectric layers deposited on an opaque aluminum reflector.",
            },
            "thicknesses_nm": {
                "type": "array",
                "minItems": n_layers,
                "maxItems": n_layers,
                "items": {"type": "number", "minimum": d_min_nm, "maximum": d_max_nm},
                "unit": "nm",
                "description": "Nominal deposition thickness (nm) of each layer.",
            },
        },
    }

    pert_pct = eps * 100.0
    problem_statement = (
        f"## Oblique-Stable Dispersive Radiative-Cooling Photonic Stack ({ir_lo_um:.2f}-{ir_hi_um:.2f} um)\n\n"
        f"Design a {n_layers}-layer dispersive dielectric multilayer stack deposited atop a realistic "
        f"lossy aluminum back-reflector (Drude free-carrier response plus the 0.82 um interband absorption "
        f"feature). Using exact unpolarized Fresnel transfer-matrix optics (TE & TM polarizations across "
        f"incidence angles `0, 30, 50, 60 deg`) with dispersive complex refractive indices from the "
        f"laboratory optical catalog (`{', '.join(_PHOTONIC_MATERIALS)}`), maximize daytime radiative "
        f"cooling selectivity under a strict total stack thickness budget.\n\n"
        f"### Hard Physical & Fabrication Requirements (Worst-Case Over +/-{pert_pct:.1f}% Deposition Drift)\n"
        f"All requirements must hold simultaneously for the nominal stack and all 4 deposition-drift "
        f"corners (uniform -{pert_pct:.1f}%, uniform +{pert_pct:.1f}%, and both alternating +/-{pert_pct:.1f}% "
        f"thickness drift patterns):\n"
        f"1. **Hemispherical AM1.5 Solar Reflectance** (`0.35-2.50 um`): worst-case `R_solar >= {min_r_solar:.4f}`.\n"
        f"2. **Hemispherical Atmospheric-Window Emissivity** (`{ir_lo_um:.2f}-{ir_hi_um:.2f} um`, "
        f"`T = {ambient_temp_k:.1f} K`): worst-case `eps_IR >= {min_eps_ir:.4f}`.\n"
        f"3. **Oblique-Angle Stability (`60 deg`)**: worst-case `R_solar(60 deg) >= {min_r_obl:.4f}` "
        f"and `eps_IR(60 deg) >= {min_eps_obl:.4f}`.\n"
        f"4. **Deposition Thickness Budget**: worst-case total thickness `sum(d_i) <= {max_total_nm:.1f} nm`, "
        f"with each layer in `[{d_min_nm:.0f}, {d_max_nm:.0f}] nm`.\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    tags, anchors = _concept_metadata(
        concepts,
        ("fresnel_parratt_tmm", "radiative_cooling", "phonon_polariton_emissivity", "oblique_angle_robustness"),
        ("Raman et al., Nature 515, 540-544 (2014); Fan & Li, Nature Photonics 16, 182-190 (2022)"),
    )
    return SynthesizedDraft(
        family_id="thermal_photonic_selective_stack",
        subdomain=FAMILY_SUBDOMAINS["thermal_photonic_selective_stack"],
        title=f"Oblique-Stable {n_layers}-Layer Dispersive Thermal-Photonic Stack ({ir_lo_um:.1f}-{ir_hi_um:.1f} um)",
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=best_cand,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# FAMILY 3: Auxetic Re-Entrant + Diagonal-Rib Cellular Lattice (Timoshenko FEM)
# ===========================================================================

_AUXETIC_CATALOG: dict[str, tuple[float, float, float, float]] = {
    # material_id: (E_GPa, nu, rho_kg_m3, sigma_y_MPa)
    "ti64_slm": (114.0, 0.34, 4430.0, 920.0),
    "al_si10mg": (70.0, 0.33, 2670.0, 260.0),
    "maraging_steel": (185.0, 0.30, 8000.0, 1450.0),
    "nylon_pa12": (1.85, 0.39, 1010.0, 48.0),
    "peek_cf": (9.5, 0.36, 1400.0, 145.0),
    "photopolymer_tough": (2.6, 0.38, 1180.0, 62.0),
}

_AUXETIC_VERIFY_TEMPLATE = '''"""Standalone verifier: 2D Rib-Reinforced Auxetic Re-Entrant Lattice (Timoshenko FEM)."""
from __future__ import annotations

import math
import numpy as np

CONFIG = __CONFIG_JSON__

CATALOG = {
    "ti64_slm": (114.0, 0.34, 4430.0, 920.0),
    "al_si10mg": (70.0, 0.33, 2670.0, 260.0),
    "maraging_steel": (185.0, 0.30, 8000.0, 1450.0),
    "nylon_pa12": (1.85, 0.39, 1010.0, 48.0),
    "peek_cf": (9.5, 0.36, 1400.0, 145.0),
    "photopolymer_tough": (2.6, 0.38, 1180.0, 62.0),
}


def _timoshenko_ke_local(E, nu, L, t, b, half_sym=False):
    t_eff = t * (0.5 if half_sym else 1.0)
    A = t_eff * b
    I = b * (t_eff ** 3) / 12.0
    G = E / (2.0 * (1.0 + nu))
    kappa = 5.0 / 6.0
    Phi = (12.0 * E * I) / max(kappa * G * A * L * L, 1e-30)
    k_ax = E * A / L
    k_v = 12.0 * E * I / (L ** 3 * (1.0 + Phi))
    k_m = 6.0 * E * I / (L ** 2 * (1.0 + Phi))
    k_t1 = (4.0 + Phi) * E * I / (L * (1.0 + Phi))
    k_t2 = (2.0 - Phi) * E * I / (L * (1.0 + Phi))
    ke = np.array(
        [
            [k_ax, 0.0, 0.0, -k_ax, 0.0, 0.0],
            [0.0, k_v, k_m, 0.0, -k_v, k_m],
            [0.0, k_m, k_t1, 0.0, -k_m, k_t2],
            [-k_ax, 0.0, 0.0, k_ax, 0.0, 0.0],
            [0.0, -k_v, -k_m, 0.0, k_v, -k_m],
            [0.0, k_m, k_t2, 0.0, -k_m, k_t1],
        ],
        dtype=np.float64,
    )
    return ke, A, I, G


def _homogenize_cell(h, l, alpha_deg, tv, ti, tr, E_mpa, nu, rho_s, sigma_y_mpa, sigma_comp_mpa):
    al = math.radians(alpha_deg)
    sin_a = math.sin(al)
    cos_a = math.cos(al)
    W = l * cos_a
    H = h - l * sin_a
    clearance = h - 2.0 * l * sin_a
    if W <= 1e-4 or H <= 1e-4 or clearance <= 0.1:
        return None

    b = 1.0  # unit out-of-plane depth (mm)
    # 4-node periodic symmetric quarter-cell:
    # 0:(0,0) vert A mid, 1:(0,h/2) vert A top, 2:(W, h/2 - l*sin_a) vert B bot, 3:(W, H) vert B mid
    coords = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.5 * h],
            [W, 0.5 * h - l * sin_a],
            [W, H],
        ],
        dtype=np.float64,
    )
    elems = [
        (0, 1, tv, True),   # half vertical A on x=0 symmetry plane
        (1, 2, ti, False),  # re-entrant inclined strut (sloping down)
        (2, 3, tv, True),   # half vertical B on x=W symmetry plane
    ]
    if tr > 1e-6:
        elems.append((1, 3, tr, False))  # diagonal reinforcing rib (sloping up)

    K = np.zeros((12, 12), dtype=np.float64)
    elem_cache = []
    solid_area = 0.0
    for n1, n2, t, half_s in elems:
        dx, dy = coords[n2] - coords[n1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.zeros((6, 6), dtype=np.float64)
        T[:3, :3] = R
        T[3:, 3:] = R
        ke_loc, A, I, G = _timoshenko_ke_local(E_mpa, nu, L, t, b, half_sym=half_s)
        ke_glob = T.T @ ke_loc @ T
        idx = [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
        K[np.ix_(idx, idx)] += ke_glob
        elem_cache.append((idx, T, ke_loc, L, t, half_s, A, I, G))
        solid_area += L * t * (0.5 if half_s else 1.0)

    # Overlap correction at joints (nodes 1 and 2)
    joint_overlap = 0.35 * (tv * ti + (tv * tr if tr > 1e-6 else 0.0))
    rho_rel = float(min(0.95, max(1e-4, (solid_area - joint_overlap) / (W * H))))
    rho_eff = rho_rel * rho_s

    # Free DOFs under symmetric orthotropic strain: uy(1)=4, uy(2)=7
    # Prescribed DOFs: ux(0)=uy(0)=th(0)=0, ux(1)=th(1)=0, ux(2)=dx, th(2)=0, ux(3)=dx, uy(3)=dy, th(3)=0
    free = [4, 7]
    pres = [i for i in range(12) if i not in free]
    K_ff = K[np.ix_(free, free)]
    K_fp = K[np.ix_(free, pres)]

    def solve_strain(ex, ey):
        u = np.zeros(12, dtype=np.float64)
        dx = ex * W
        dy = ey * H
        u[6] = dx
        u[9] = dx
        u[10] = dy
        u[free] = np.linalg.solve(K_ff, -K_fp @ u[pres])
        f = K @ u
        sx = (f[6] + f[9]) / (H * b)
        sy = f[10] / (W * b)
        return sx, sy, u

    sxx, syx, u_x = solve_strain(1.0, 0.0)
    sxy, syy, u_y = solve_strain(0.0, 1.0)
    C = np.array([[sxx, sxy], [syx, syy]], dtype=np.float64)
    det_C = float(np.linalg.det(C))
    if det_C <= 1e-18:
        return None
    S = np.linalg.inv(C)
    Ex = float(1.0 / S[0, 0])
    Ey = float(1.0 / S[1, 1])
    nuxy = float(-S[1, 0] / S[0, 0])
    nuyx = float(-S[0, 1] / S[1, 1])

    # Uniaxial compressive loading along x: sigma_x = -sigma_comp_mpa, sigma_y = 0
    eps_comp = S @ np.array([-sigma_comp_mpa, 0.0])
    u_comp = eps_comp[0] * u_x + eps_comp[1] * u_y

    sf_buck_min = 1e6
    sf_yield_min = 1e6
    kappa = 5.0 / 6.0
    for idx, T, ke_loc, L, t, half_s, A, I, G in elem_cache:
        f_loc = ke_loc @ (T @ u_comp[idx])
        # Compression is positive when f_loc[0] > 0 (force at start node pointing along +x_local)
        N_comp = float(f_loc[0])
        M_max = float(max(abs(f_loc[2]), abs(f_loc[5])))
        t_full = t
        # Full-strut inertia for buckling (even for half-symmetry struts)
        A_full = t_full * b
        I_full = b * (t_full ** 3) / 12.0
        N_full = N_comp * (2.0 if half_s else 1.0)
        M_full = M_max * (2.0 if half_s else 1.0)

        # Clamped-clamped Euler-Engesser shear-corrected buckling load (K_eff = 2.0 -> 4*pi^2*EI/L^2)
        P_e = 4.0 * (math.pi ** 2) * E_mpa * I_full / (L * L)
        P_cr = P_e / (1.0 + P_e / max(kappa * G * A_full, 1e-30))
        if N_full > 1e-9:
            sf_buck_min = min(sf_buck_min, P_cr / N_full)
        sigma_fiber = abs(N_full) / A_full + M_full * (0.5 * t_full) / I_full
        if sigma_fiber > 1e-9:
            sf_yield_min = min(sf_yield_min, sigma_y_mpa / sigma_fiber)

    # Specific stiffness in MN*m/kg (= MPa / (kg/m^3), clean O(0.5-15) scale)
    spec_Ex = float(Ex / max(rho_eff, 1e-6))
    norm_Ex = float((Ex / E_mpa) / max(rho_rel, 1e-6))
    return {
        "Ex_mpa": Ex,
        "Ey_mpa": Ey,
        "nuxy": nuxy,
        "nuyx": nuyx,
        "C": C,
        "det_C": det_C,
        "rho_rel": rho_rel,
        "rho_eff": rho_eff,
        "spec_Ex": spec_Ex,
        "norm_Ex": norm_Ex,
        "sf_buckling": float(min(sf_buck_min, 100.0)),
        "sf_yield": float(min(sf_yield_min, 100.0)),
        "clearance_mm": float(clearance),
    }


def self_test():
    # 1. Slender-beam re-entrant cell (tr=0) matches Gibson-Ashby analytical E_x and nu_xy
    h, l, al, t = 20.0, 10.0, 25.0, 0.10
    res_sl = _homogenize_cell(h, l, al, t, t, 0.0, 1000.0, 0.3, 1000.0, 100.0, 0.01)
    alr = math.radians(al)
    ga_nu = -(math.cos(alr) ** 2) / ((h / l - math.sin(alr)) * math.sin(alr))
    ga_Ex = 1000.0 * ((t / l) ** 3) * math.cos(alr) / ((h / l - math.sin(alr)) * (math.sin(alr) ** 2))
    nu_rel_err = abs(res_sl["nuxy"] - ga_nu) / abs(ga_nu)
    ex_rel_err = abs(res_sl["Ex_mpa"] - ga_Ex) / abs(ga_Ex)

    # 2. Thick rib-reinforced cell satisfies exact Betti reciprocity & positive definiteness
    res_th = _homogenize_cell(14.0, 8.0, 22.0, 1.1, 0.9, 0.45, 114000.0, 0.34, 4430.0, 920.0, 5.0)
    C = res_th["C"]
    sym_err = abs(C[0, 1] - C[1, 0]) / max(abs(C[0, 0]), 1.0)
    betti_err = abs(res_th["nuxy"] / res_th["Ex_mpa"] - res_th["nuyx"] / res_th["Ey_mpa"]) * res_th["Ex_mpa"]
    pd_ok = (res_th["det_C"] > 0.0) and (C[0, 0] > 0.0) and (C[1, 1] > 0.0)

    passed = (nu_rel_err < 0.005) and (ex_rel_err < 0.005) and (sym_err < 1e-10) and (betti_err < 1e-9) and pd_ok
    return {
        "passed": bool(passed),
        "ga_nu_rel_err": float(nu_rel_err),
        "ga_ex_rel_err": float(ex_rel_err),
        "betti_err": float(betti_err),
        "c_sym_err": float(sym_err),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["candidate must be a dict"]}

    mat = candidate.get("material")
    if mat not in CATALOG:
        return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"material": -1.0}, "metrics": {}, "reasons": [f"unknown material: {mat}"]}

    fields = ("h_mm", "l_mm", "alpha_deg", "t_vert_mm", "t_incl_mm", "t_rib_mm")
    vals = {}
    for f in fields:
        v = candidate.get(f)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {f: -1.0}, "metrics": {}, "reasons": [f"invalid {f}"]}
        lo, hi = CONFIG["bounds"][f]
        vf = float(v)
        if vf < lo or vf > hi:
            return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {f: -1.0}, "metrics": {}, "reasons": [f"{f} out of bounds"]}
        vals[f] = vf

    E_mpa = CATALOG[mat][0] * 1000.0
    nu_s = CATALOG[mat][1]
    rho_s = CATALOG[mat][2]
    sy_mpa = CATALOG[mat][3]
    sigma_comp = float(CONFIG["sigma_comp_mpa"])
    eps = float(CONFIG["perturbation_frac"])
    ang_drift = float(CONFIG["angle_drift_deg"])

    # Nominal + 4 worst-case additive-manufacturing erosion/swell/angle corners
    corners = [
        (1.0, 0.0),
        (1.0 - eps, 0.0),
        (1.0 + eps, 0.0),
        (1.0 - eps, +ang_drift),
        (1.0 + eps, -ang_drift),
    ]
    evals = []
    for t_sc, da in corners:
        ev = _homogenize_cell(
            vals["h_mm"],
            vals["l_mm"],
            vals["alpha_deg"] + da,
            vals["t_vert_mm"] * t_sc,
            vals["t_incl_mm"] * t_sc,
            vals["t_rib_mm"] * t_sc,
            E_mpa,
            nu_s,
            rho_s,
            sy_mpa,
            sigma_comp,
        )
        if ev is None:
            return {"passed": False, "primary_score": -1.0, "min_margin": -1.0, "margins": {"geometry": -1.0}, "metrics": {}, "reasons": ["self-intersecting or singular cell geometry"]}
        evals.append(ev)

    nom = evals[0]
    wc_nu = max(e["nuxy"] for e in evals)  # less negative is worse
    wc_spec_Ex = min(e["spec_Ex"] for e in evals)
    wc_rho_rel = max(e["rho_rel"] for e in evals)
    wc_sf_buck = min(e["sf_buckling"] for e in evals)
    wc_sf_yield = min(e["sf_yield"] for e in evals)
    wc_clear = min(e["clearance_mm"] for e in evals)

    min_clear_req = float(CONFIG["min_clearance_mm"]) + vals["t_incl_mm"] * (1.0 + eps)
    nu_max = float(CONFIG["max_nu_xy"])
    spec_min = float(CONFIG["min_spec_Ex"])
    rho_max = float(CONFIG["max_rho_rel"])
    sf_buck_min = float(CONFIG["min_sf_buckling"])
    sf_yield_min = float(CONFIG["min_sf_yield"])

    margins = {
        "wc_nu_xy": (nu_max - wc_nu) / max(abs(nu_max), 0.2),
        "wc_spec_Ex": (wc_spec_Ex - spec_min) / max(spec_min, 0.2),
        "wc_rho_rel": (rho_max - wc_rho_rel) / max(rho_max, 0.1),
        "wc_sf_buckling": (wc_sf_buck - sf_buck_min) / max(sf_buck_min, 1.0),
        "wc_sf_yield": (wc_sf_yield - sf_yield_min) / max(sf_yield_min, 1.0),
        "geometric_clearance": (wc_clear - min_clear_req) / max(min_clear_req, 1.0),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    nom_score = float(nom["spec_Ex"] * max(0.0, -nom["nuxy"]))
    wc_score = float(wc_spec_Ex * max(0.0, -wc_nu))
    return {
        "passed": passed,
        "primary_score": wc_score,
        "nominal_score": nom_score,
        "worst_case_score": wc_score,
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "wc_nu_xy": float(wc_nu),
            "nominal_nu_xy": float(nom["nuxy"]),
            "wc_spec_Ex_MNm_kg": float(wc_spec_Ex),
            "wc_rho_rel": float(wc_rho_rel),
            "wc_sf_buckling": float(wc_sf_buck),
            "wc_sf_yield": float(wc_sf_yield),
            "wc_clearance_mm": float(wc_clear),
        },
        "reasons": reasons,
    }
'''


def _auxetic_homogenize_fast(
    h: float,
    l: float,
    alpha_deg: float,
    tv: float,
    ti: float,
    tr: float,
    E_mpa: float,
    nu: float,
    rho_s: float,
    sy_mpa: float,
    sigma_comp: float,
) -> dict[str, float] | None:
    al = math.radians(alpha_deg)
    sin_a, cos_a = math.sin(al), math.cos(al)
    W = l * cos_a
    H = h - l * sin_a
    clearance = h - 2.0 * l * sin_a
    if W <= 1e-4 or H <= 1e-4 or clearance <= 0.1:
        return None
    coords = np.array([[0.0, 0.0], [0.0, 0.5 * h], [W, 0.5 * h - l * sin_a], [W, H]], dtype=np.float64)
    elems = [(0, 1, tv, True), (1, 2, ti, False), (2, 3, tv, True)]
    if tr > 1e-6:
        elems.append((1, 3, tr, False))
    K = np.zeros((12, 12), dtype=np.float64)
    cache = []
    solid_area = 0.0
    G = E_mpa / (2.0 * (1.0 + nu))
    kappa = 5.0 / 6.0
    for n1, n2, t, half_s in elems:
        dx, dy = coords[n2] - coords[n1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        t_eff = t * (0.5 if half_s else 1.0)
        A = t_eff
        I = (t_eff**3) / 12.0
        Phi = (12.0 * E_mpa * I) / max(kappa * G * A * L * L, 1e-30)
        k_ax = E_mpa * A / L
        k_v = 12.0 * E_mpa * I / (L**3 * (1.0 + Phi))
        k_m = 6.0 * E_mpa * I / (L**2 * (1.0 + Phi))
        k_t1 = (4.0 + Phi) * E_mpa * I / (L * (1.0 + Phi))
        k_t2 = (2.0 - Phi) * E_mpa * I / (L * (1.0 + Phi))
        ke_loc = np.array(
            [
                [k_ax, 0.0, 0.0, -k_ax, 0.0, 0.0],
                [0.0, k_v, k_m, 0.0, -k_v, k_m],
                [0.0, k_m, k_t1, 0.0, -k_m, k_t2],
                [-k_ax, 0.0, 0.0, k_ax, 0.0, 0.0],
                [0.0, -k_v, -k_m, 0.0, k_v, -k_m],
                [0.0, k_m, k_t2, 0.0, -k_m, k_t1],
            ],
            dtype=np.float64,
        )
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.zeros((6, 6), dtype=np.float64)
        T[:3, :3] = R
        T[3:, 3:] = R
        idx = [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
        K[np.ix_(idx, idx)] += T.T @ ke_loc @ T
        cache.append((idx, T, ke_loc, L, t, half_s))
        solid_area += L * t * (0.5 if half_s else 1.0)

    joint_overlap = 0.35 * (tv * ti + (tv * tr if tr > 1e-6 else 0.0))
    rho_rel = float(min(0.95, max(1e-4, (solid_area - joint_overlap) / (W * H))))
    rho_eff = rho_rel * rho_s

    free = [4, 7]
    pres = [0, 1, 2, 3, 5, 6, 8, 9, 10, 11]
    K_ff = K[np.ix_(free, free)]
    K_fp = K[np.ix_(free, pres)]

    def solve_s(ex: float, ey: float) -> tuple[float, float, np.ndarray]:
        u = np.zeros(12, dtype=np.float64)
        u[6] = ex * W
        u[9] = ex * W
        u[10] = ey * H
        u[free] = np.linalg.solve(K_ff, -K_fp @ u[pres])
        f = K @ u
        return float((f[6] + f[9]) / H), float(f[10] / W), u

    sxx, syx, u_x = solve_s(1.0, 0.0)
    sxy, syy, u_y = solve_s(0.0, 1.0)
    C = np.array([[sxx, sxy], [syx, syy]], dtype=np.float64)
    if float(np.linalg.det(C)) <= 1e-18:
        return None
    S = np.linalg.inv(C)
    Ex = float(1.0 / S[0, 0])
    nuxy = float(-S[1, 0] / S[0, 0])

    eps_c = S @ np.array([-sigma_comp, 0.0])
    u_c = eps_c[0] * u_x + eps_c[1] * u_y
    sf_buck = 1e6
    sf_yield = 1e6
    for idx, T, ke_loc, L, t, half_s in cache:
        f_loc = ke_loc @ (T @ u_c[idx])
        N_full = float(f_loc[0]) * (2.0 if half_s else 1.0)
        M_full = float(max(abs(f_loc[2]), abs(f_loc[5]))) * (2.0 if half_s else 1.0)
        I_full = (t**3) / 12.0
        P_e = 4.0 * (math.pi**2) * E_mpa * I_full / (L * L)
        P_cr = P_e / (1.0 + P_e / max(kappa * G * t, 1e-30))
        if N_full > 1e-9:
            sf_buck = min(sf_buck, P_cr / N_full)
        sfib = abs(N_full) / t + M_full * (0.5 * t) / I_full
        if sfib > 1e-9:
            sf_yield = min(sf_yield, sy_mpa / sfib)
    return {
        "nuxy": nuxy,
        "spec_Ex": float(Ex / max(rho_eff, 1e-6)),
        "rho_rel": rho_rel,
        "sf_buckling": float(min(sf_buck, 100.0)),
        "sf_yield": float(min(sf_yield, 100.0)),
        "clearance_mm": float(clearance),
    }


def synthesize_auxetic_reentrant_lattice(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for 2D rib-reinforced auxetic re-entrant lattice."""
    hc = hardness or HardnessConfig()
    rng = np.random.default_rng(30013 + 307 * hc.de_cliche_seed)

    bounds_dict = {
        "h_mm": [8.0, 22.0],
        "l_mm": [4.5, 13.0],
        "alpha_deg": [12.0, 40.0],
        "t_vert_mm": [0.45, 2.20],
        "t_incl_mm": [0.45, 2.20],
        "t_rib_mm": [0.0, 1.40],
    }
    sigma_comp_mpa = round(float(rng.uniform(3.2, 6.2)), 2)
    eps = max(hc.perturbation_frac, 0.06)
    angle_drift_deg = round(1.2 + 0.3 * hc.hardness_level, 2)
    min_clearance_mm = 1.6

    # Physical design constraints during witness discovery
    rho_search_cap = 0.27 if hc.n_coupled_objectives >= 3 else 0.31
    nu_search_cap = -0.82 if hc.n_coupled_objectives >= 3 else -0.68
    sf_buck_floor = 2.4
    sf_yield_floor = 1.35

    corners = (
        (1.0, 0.0),
        (1.0 - eps, 0.0),
        (1.0 + eps, 0.0),
        (1.0 - eps, +angle_drift_deg),
        (1.0 + eps, -angle_drift_deg),
    )

    def eval_cand(mat: str, x: np.ndarray) -> dict[str, float] | None:
        E_mpa, nu_s, rho_s, sy_mpa = (
            _AUXETIC_CATALOG[mat][0] * 1000.0,
            _AUXETIC_CATALOG[mat][1],
            _AUXETIC_CATALOG[mat][2],
            _AUXETIC_CATALOG[mat][3],
        )
        h, l, al, tv, ti, tr = [float(v) for v in x]
        evals = []
        for t_sc, da in corners:
            ev = _auxetic_homogenize_fast(h, l, al + da, tv * t_sc, ti * t_sc, tr * t_sc, E_mpa, nu_s, rho_s, sy_mpa, sigma_comp_mpa)
            if ev is None:
                return None
            evals.append(ev)
        nom = evals[0]
        wc_nu = max(e["nuxy"] for e in evals)
        wc_spec = min(e["spec_Ex"] for e in evals)
        return {
            "wc_nu": wc_nu,
            "wc_spec_Ex": wc_spec,
            "wc_rho_rel": max(e["rho_rel"] for e in evals),
            "wc_sf_buckling": min(e["sf_buckling"] for e in evals),
            "wc_sf_yield": min(e["sf_yield"] for e in evals),
            "wc_clearance": min(e["clearance_mm"] for e in evals),
            "nominal_score": float(nom["spec_Ex"] * max(0.0, -nom["nuxy"])),
            "wc_score": float(wc_spec * max(0.0, -wc_nu)),
            "min_clear_req": min_clearance_mm + ti * (1.0 + eps),
        }

    opt_bounds = [tuple(bounds_dict[k]) for k in ("h_mm", "l_mm", "alpha_deg", "t_vert_mm", "t_incl_mm", "t_rib_mm")]
    candidate_mats = ["ti64_slm", "al_si10mg", "maraging_steel"]
    best_obj = -1e9
    best_cand: dict[str, Any] | None = None
    best_eval: dict[str, float] | None = None

    for m_idx, mat in enumerate(candidate_mats):
        def objective(x: np.ndarray) -> float:
            ev = eval_cand(mat, x)
            if ev is None:
                return 1e5
            pen = 0.0
            if ev["wc_clearance"] < ev["min_clear_req"]:
                pen += 400.0 * (ev["min_clear_req"] - ev["wc_clearance"]) + 50.0
            if ev["wc_rho_rel"] > rho_search_cap:
                pen += 500.0 * (ev["wc_rho_rel"] - rho_search_cap) + 30.0
            if ev["wc_nu"] > nu_search_cap:
                pen += 400.0 * (ev["wc_nu"] - nu_search_cap) + 30.0
            if ev["wc_sf_buckling"] < sf_buck_floor:
                pen += 120.0 * (sf_buck_floor - ev["wc_sf_buckling"]) + 20.0
            if ev["wc_sf_yield"] < sf_yield_floor:
                pen += 150.0 * (sf_yield_floor - ev["wc_sf_yield"]) + 20.0
            return -(ev["wc_score"] - pen)

        res = differential_evolution(
            objective,
            bounds=opt_bounds,
            seed=int(seed + 43 * m_idx + 7 * hc.hardness_level),
            maxiter=24,
            popsize=8,
            tol=1e-3,
            polish=False,
        )
        pol = minimize(objective, res.x, method="Nelder-Mead", options={"maxiter": 60})
        x_opt = np.clip(
            pol.x if pol.fun < res.fun else res.x,
            [b[0] for b in opt_bounds],
            [b[1] for b in opt_bounds],
        )
        cand_vals = {
            "material": mat,
            "h_mm": round(float(x_opt[0]), 4),
            "l_mm": round(float(x_opt[1]), 4),
            "alpha_deg": round(float(x_opt[2]), 3),
            "t_vert_mm": round(float(x_opt[3]), 4),
            "t_incl_mm": round(float(x_opt[4]), 4),
            "t_rib_mm": round(float(x_opt[5]), 4),
        }
        ev = eval_cand(mat, np.array([cand_vals[k] for k in ("h_mm", "l_mm", "alpha_deg", "t_vert_mm", "t_incl_mm", "t_rib_mm")]))
        if ev is None:
            continue
        feas = (
            ev["wc_clearance"] >= ev["min_clear_req"]
            and ev["wc_rho_rel"] <= rho_search_cap
            and ev["wc_nu"] <= nu_search_cap
            and ev["wc_sf_buckling"] >= sf_buck_floor
            and ev["wc_sf_yield"] >= sf_yield_floor
        )
        val = (1e4 if feas else 0.0) + ev["wc_score"]
        if val > best_obj:
            best_obj = val
            best_cand = cand_vals
            best_eval = ev

    assert best_cand is not None and best_eval is not None

    # Backward Pareto Frontier Carving (guaranteed strictly feasible for witness y*)
    t = float(np.clip(hc.target_tightness, 0.15, 0.95))
    nu_slack = max(0.025, 0.22 * (1.0 - t) + 0.025)
    max_nu_xy = round(best_eval["wc_nu"] + nu_slack, 4)
    min_spec_Ex = round(best_eval["wc_spec_Ex"] * (1.0 - (0.04 + 0.28 * (1.0 - t))), 4)
    max_rho_rel = round(best_eval["wc_rho_rel"] * (1.0 + 0.03 + 0.22 * (1.0 - t)), 4)
    min_sf_buckling = round(best_eval["wc_sf_buckling"] * (1.0 - (0.05 + 0.25 * (1.0 - t))), 3)
    min_sf_yield = round(min(best_eval["wc_sf_yield"] * 0.92, 1.35 + 0.15 * t), 3)
    # Ensure witness strictly clears geometric clearance as well
    eff_min_clearance = round(
        min(min_clearance_mm, best_eval["wc_clearance"] - best_cand["t_incl_mm"] * (1.0 + eps) - 0.15),
        3,
    )
    eff_min_clearance = max(0.3, eff_min_clearance)

    config = {
        "bounds": bounds_dict,
        "sigma_comp_mpa": sigma_comp_mpa,
        "perturbation_frac": eps,
        "angle_drift_deg": angle_drift_deg,
        "min_clearance_mm": eff_min_clearance,
        "max_nu_xy": max_nu_xy,
        "min_spec_Ex": min_spec_Ex,
        "max_rho_rel": max_rho_rel,
        "min_sf_buckling": min_sf_buckling,
        "min_sf_yield": min_sf_yield,
    }
    verifier_source = _AUXETIC_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema = {
        "type": "object",
        "required": ["material", "h_mm", "l_mm", "alpha_deg", "t_vert_mm", "t_incl_mm", "t_rib_mm"],
        "properties": {
            "material": {
                "type": "string",
                "enum": sorted(_AUXETIC_CATALOG.keys()),
                "description": "Base additive-manufacturing alloy or polymer from catalog.",
            },
            "h_mm": {"type": "number", "minimum": bounds_dict["h_mm"][0], "maximum": bounds_dict["h_mm"][1], "unit": "mm"},
            "l_mm": {"type": "number", "minimum": bounds_dict["l_mm"][0], "maximum": bounds_dict["l_mm"][1], "unit": "mm"},
            "alpha_deg": {"type": "number", "minimum": bounds_dict["alpha_deg"][0], "maximum": bounds_dict["alpha_deg"][1], "unit": "deg"},
            "t_vert_mm": {"type": "number", "minimum": bounds_dict["t_vert_mm"][0], "maximum": bounds_dict["t_vert_mm"][1], "unit": "mm"},
            "t_incl_mm": {"type": "number", "minimum": bounds_dict["t_incl_mm"][0], "maximum": bounds_dict["t_incl_mm"][1], "unit": "mm"},
            "t_rib_mm": {"type": "number", "minimum": bounds_dict["t_rib_mm"][0], "maximum": bounds_dict["t_rib_mm"][1], "unit": "mm"},
        },
    }

    mat_rows = "\n".join(
        f"  - `{k}`: E = {v[0]:.2f} GPa, nu = {v[1]:.2f}, rho = {v[2]:.0f} kg/m^3, sigma_y = {v[3]:.0f} MPa"
        for k, v in sorted(_AUXETIC_CATALOG.items())
    )
    pert_pct = eps * 100.0
    problem_statement = (
        f"## High-Specific-Stiffness Buckling-Resistant Auxetic Re-Entrant Lattice (sigma_comp = {sigma_comp_mpa:.2f} MPa)\n\n"
        f"Design a periodic 2D rib-reinforced re-entrant auxetic cellular lattice modeled via exact "
        f"Timoshenko beam-frame homogenization (capturing coupled axial, flexural, and shear compliance) "
        f"under uniaxial compressive load `sigma_comp = {sigma_comp_mpa:.2f} MPa`. The unit cell combines "
        f"a vertical strut (`h_mm`, thickness `t_vert_mm`), a downward-sloping re-entrant strut (`l_mm`, "
        f"inward angle `alpha_deg`, thickness `t_incl_mm`), and an optional upward-sloping internal "
        f"reinforcing rib (`t_rib_mm`) that stiffens the lattice and raises buckling stability while "
        f"opposing the negative Poisson's ratio.\n\n"
        f"### Hard Physical & Additive-Manufacturing Requirements (Worst-Case Over +/-{pert_pct:.1f}% Strut Erosion/Swell & +/-{angle_drift_deg:.2f} deg Angle Drift)\n"
        f"All requirements must hold simultaneously for the nominal lattice and all 4 worst-case fabrication corners:\n"
        f"1. **Negative Poisson's Ratio**: worst-case `nu_xy <= {max_nu_xy:.4f}`.\n"
        f"2. **Specific Effective Stiffness**: worst-case `E_x / rho_eff >= {min_spec_Ex:.4f} MN*m/kg`.\n"
        f"3. **Relative Density Cap**: worst-case `rho_rel <= {max_rho_rel:.4f}`.\n"
        f"4. **Shear-Corrected Euler-Engesser Buckling & Yield Reserve**: worst-case `SF_buckling >= {min_sf_buckling:.2f}` "
        f"and `SF_yield >= {min_sf_yield:.2f}`.\n"
        f"5. **Geometric Non-Interference Clearance**: worst-case `h_mm - 2*l_mm*sin(alpha) >= {eff_min_clearance:.2f} + t_incl_max` mm.\n\n"
        f"### Printable Material Catalog\n{mat_rows}\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    tags, anchors = _concept_metadata(
        concepts,
        ("auxetic_negative_poisson", "timoshenko_homogenization", "euler_engesser_buckling", "strut_erosion_robustness"),
        ("Gibson & Ashby, Cellular Solids (1997); Lakes, Annu. Rev. Mater. Res. 47, 63-81 (2017)"),
    )
    return SynthesizedDraft(
        family_id="auxetic_reentrant_lattice",
        subdomain=FAMILY_SUBDOMAINS["auxetic_reentrant_lattice"],
        title=f"Buckling-Resistant Rib-Reinforced Auxetic Lattice (sigma_comp = {sigma_comp_mpa:.1f} MPa)",
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=best_cand,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


# ===========================================================================
# FAMILY 4: Ventilated Ultra-Subwavelength Acoustic Metasurface (Maa/Stinson)
# ===========================================================================

_ACOUSTIC_VERIFY_TEMPLATE = '''"""Standalone verifier: Ventilated Subwavelength Coiled-Space Acoustic Metasurface."""
from __future__ import annotations

import math
import numpy as np
from scipy.special import jv

CONFIG = __CONFIG_JSON__

RHO0 = 1.21
C0 = 343.0
Z0 = RHO0 * C0
MU = 1.81e-5
PR = 0.71
GAMMA = 1.4
P0 = 101325.0


def _psi_v(k):
    z = k * np.sqrt(-1j)
    return 2.0 * jv(1, z) / (z * jv(0, z))


def _mpp_coiled_admittance(freqs, area_frac, hole_d_m, plate_t_m, mpp_por, cav_r_m, L_c_m, mu=MU):
    w = 2.0 * np.pi * freqs
    r_h = 0.5 * hole_d_m
    if mu <= 1e-14:
        rho_n = np.full_like(w, RHO0, dtype=np.complex128)
        R_end = np.zeros_like(w)
        rho_c = np.full_like(w, RHO0, dtype=np.complex128)
        K_c = np.full_like(w, GAMMA * P0, dtype=np.complex128)
    else:
        kv = r_h * np.sqrt(RHO0 * w / mu)
        rho_n = RHO0 / (1.0 - _psi_v(kv))
        R_end = 2.0 * np.sqrt(2.0 * mu * RHO0 * w)
        kvc = cav_r_m * np.sqrt(RHO0 * w / mu)
        ktc = kvc * math.sqrt(PR)
        rho_c = RHO0 / (1.0 - _psi_v(kvc))
        K_c = GAMMA * P0 / (GAMMA - (GAMMA - 1.0) * (1.0 - _psi_v(ktc)))

    delta_m = 0.85 * hole_d_m * max(0.15, 1.0 - 1.25 * math.sqrt(mpp_por))
    Z_mpp = (1j * w * rho_n * plate_t_m + R_end + 1j * w * RHO0 * delta_m) / mpp_por
    kc = w * np.sqrt(rho_c / K_c)
    Zc = np.sqrt(rho_c * K_c)
    tan_kL = np.tan(kc * L_c_m)
    tan_kL = np.where(np.abs(tan_kL) < 1e-9, 1e-9 + 0j, tan_kL)
    Z_cav = -1j * Zc / tan_kL
    return area_frac / (Z_mpp + Z_cav)


def _two_port_scattering(freqs, phi_open, depth_m, Y_front, Y_back):
    w = 2.0 * np.pi * freqs
    k = w / C0
    Zch = Z0 / phi_open
    ck = np.cos(k * depth_m)
    sk = np.sin(k * depth_m)
    A = ck + 1j * Zch * sk * Y_back
    B = 1j * Zch * sk
    C = Y_front * A + (1j / Zch) * sk + ck * Y_back
    D = Y_front * B + ck
    det = A * D - B * C
    denom = A + B / Z0 + C * Z0 + D
    r = (A + B / Z0 - C * Z0 - D) / denom
    t = 2.0 / denom
    R = np.real(r * np.conj(r))
    T = np.real(t * np.conj(t))
    alpha = 1.0 - R - T
    tl_db = -10.0 * np.log10(np.maximum(T, 1e-12))
    return R, T, alpha, tl_db, det


def _eval_corner(phi_open, depth_mm, hole_ds, pors, lens_mm, plate_t_mm, freqs, cell_side_mm, wall_frac, cav_r_mm):
    area_res_each = max(1e-4, (1.0 - phi_open - wall_frac) / 4.0)
    cav_r_m = cav_r_mm * 1e-3
    plate_t_m = plate_t_mm * 1e-3
    Y = [
        _mpp_coiled_admittance(freqs, area_res_each, hole_ds[i] * 1e-3, plate_t_m, pors[i], cav_r_m, lens_mm[i] * 1e-3)
        for i in range(4)
    ]
    Y_front = Y[0] + Y[1]
    Y_back = Y[2] + Y[3]
    R, T, alpha, tl_db, _ = _two_port_scattering(freqs, phi_open, depth_mm * 1e-3, Y_front, Y_back)

    # Physical coiled-channel volume packing constraint inside depth_mm
    cell_area = cell_side_mm * cell_side_mm
    avail_vol_each = area_res_each * cell_area * max(1.0, depth_mm - plate_t_mm - 2.0)
    ch_cross_with_walls = (2.0 * cav_r_mm + 1.4) ** 2
    max_pack_ratio = max((ch_cross_with_walls * L_mm) / max(avail_vol_each, 1.0) for L_mm in lens_mm)

    return {
        "mean_alpha": float(np.mean(alpha)),
        "min_alpha": float(np.min(alpha)),
        "mean_tl_db": float(np.mean(tl_db)),
        "max_pack_ratio": float(max_pack_ratio),
    }


def self_test():
    freqs = np.linspace(380.0, 1250.0, 120)
    # 1. Exact lossless two-port energy conservation R + T == 1 and det(M) == 1
    Y_f0 = _mpp_coiled_admittance(freqs, 0.16, 0.0006, 0.0012, 0.05, 0.006, 0.120, mu=0.0)
    Y_b0 = _mpp_coiled_admittance(freqs, 0.16, 0.0007, 0.0012, 0.06, 0.006, 0.085, mu=0.0)
    R0, T0, a0, _, det0 = _two_port_scattering(freqs, 0.30, 0.044, Y_f0, Y_b0)
    lossless_err = float(np.max(np.abs(R0 + T0 - 1.0)))
    det_err = float(np.max(np.abs(det0 - 1.0)))

    # 2. Lossy passive passivity check: 0 <= R, T, alpha <= 1
    Y_fl = _mpp_coiled_admittance(freqs, 0.16, 0.0006, 0.0012, 0.05, 0.006, 0.120, mu=MU)
    Y_bl = _mpp_coiled_admittance(freqs, 0.16, 0.0007, 0.0012, 0.06, 0.006, 0.085, mu=MU)
    Rl, Tl, al, _, _ = _two_port_scattering(freqs, 0.30, 0.044, Y_fl, Y_bl)
    passive_ok = bool(
        np.all(Rl >= -1e-12) and np.all(Tl >= -1e-12) and np.all(al >= -1e-12) and np.all(Rl + Tl <= 1.0 + 1e-12)
    )

    # 3. Lossless quarter-wave Fabry-Perot resonance check: f_qw = c0 / (4 * L_c)
    L_test = 0.100
    f_exact = C0 / (4.0 * L_test)
    f_grid = np.linspace(f_exact * 0.85, f_exact * 1.15, 401)
    # Wide-open cavity (porosity=0.99, ultra-thin face)
    Y_qw = _mpp_coiled_admittance(f_grid, 1.0, 0.004, 1e-5, 0.99, 0.02, L_test, mu=0.0)
    f_peak = float(f_grid[int(np.argmax(np.abs(Y_qw)))])
    qw_rel_err = abs(f_peak - f_exact) / f_exact

    passed = (lossless_err < 1e-11) and (det_err < 1e-11) and passive_ok and (qw_rel_err < 0.01)
    return {
        "passed": bool(passed),
        "lossless_rt_err": lossless_err,
        "det_err": det_err,
        "passive_ok": passive_ok,
        "qw_rel_err": float(qw_rel_err),
    }


def verify(candidate):
    if not isinstance(candidate, dict):
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["candidate must be a dict"]}

    b = CONFIG["bounds"]
    try:
        phi_open = float(candidate["phi_open"])
        depth_mm = float(candidate["depth_mm"])
        plate_t_mm = float(candidate["plate_thick_mm"])
        hole_ds = [float(x) for x in candidate["hole_diam_mm"]]
        pors = [float(x) for x in candidate["porosity"]]
        lens_mm = [float(x) for x in candidate["coiled_len_mm"]]
    except Exception:
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["missing or malformed fields"]}

    if len(hole_ds) != 4 or len(pors) != 4 or len(lens_mm) != 4:
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"schema": -1.0}, "metrics": {}, "reasons": ["expected 4 resonators"]}

    all_nums = [phi_open, depth_mm, plate_t_mm] + hole_ds + pors + lens_mm
    if not all(math.isfinite(x) for x in all_nums):
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"finite": -1.0}, "metrics": {}, "reasons": ["non-finite numbers"]}

    def _in_b(v, key):
        lo, hi = b[key]
        return lo <= v <= hi

    if not (
        _in_b(phi_open, "phi_open")
        and _in_b(depth_mm, "depth_mm")
        and _in_b(plate_t_mm, "plate_thick_mm")
        and all(_in_b(v, "hole_diam_mm") for v in hole_ds)
        and all(_in_b(v, "porosity") for v in pors)
        and all(_in_b(v, "coiled_len_mm") for v in lens_mm)
    ):
        return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"bounds": -1.0}, "metrics": {}, "reasons": ["parameter out of bounds"]}

    freqs = np.linspace(float(CONFIG["f_lo_hz"]), float(CONFIG["f_hi_hz"]), int(CONFIG["n_freq"]))
    eps = float(CONFIG["perturbation_frac"])
    cell_side = float(CONFIG["cell_side_mm"])
    wall_frac = float(CONFIG["wall_frac"])
    cav_r = float(CONFIG["cav_r_mm"])

    corners = [
        (1.0, 1.0),
        (1.0 - eps, 1.0 - eps),
        (1.0 + eps, 1.0 + eps),
        (1.0 - eps, 1.0 + eps),
        (1.0 + eps, 1.0 - eps),
    ]
    evals = [
        _eval_corner(
            phi_open,
            depth_mm,
            [h * hs for h in hole_ds],
            pors,
            [L * ls for L in lens_mm],
            plate_t_mm,
            freqs,
            cell_side,
            wall_frac,
            cav_r,
        )
        for hs, ls in corners
    ]
    nom = evals[0]
    wc_alpha = min(e["mean_alpha"] for e in evals)
    wc_tl = min(e["mean_tl_db"] for e in evals)
    wc_pack = max(e["max_pack_ratio"] for e in evals)

    depth_max_mm = float(CONFIG["max_depth_mm"])
    phi_min = float(CONFIG["min_phi_open"])
    alpha_min = float(CONFIG["min_mean_alpha"])
    tl_min = float(CONFIG["min_mean_tl_db"])

    margins = {
        "wc_mean_alpha": (wc_alpha - alpha_min) / max(alpha_min, 0.1),
        "wc_mean_tl_db": (wc_tl - tl_min) / max(tl_min, 1.0),
        "phi_open": (phi_open - phi_min) / max(phi_min, 0.1),
        "subwavelength_depth": (depth_max_mm - depth_mm) / max(depth_max_mm, 10.0),
        "coiled_volume_packing": (1.0 - wc_pack),
    }
    min_margin = float(min(margins.values()))
    passed = bool(min_margin >= 0.0)
    reasons = [f"{k} failed (margin={v:.4f})" for k, v in margins.items() if v < 0.0]

    return {
        "passed": passed,
        "primary_score": float(wc_alpha),
        "nominal_score": float(nom["mean_alpha"]),
        "worst_case_score": float(wc_alpha),
        "min_margin": min_margin,
        "margins": {k: float(v) for k, v in margins.items()},
        "metrics": {
            "wc_mean_alpha": float(wc_alpha),
            "nominal_mean_alpha": float(nom["mean_alpha"]),
            "wc_mean_tl_db": float(wc_tl),
            "phi_open": float(phi_open),
            "depth_mm": float(depth_mm),
            "lambda_max_over_depth": float((C0 / float(CONFIG["f_lo_hz"]) * 1e3) / depth_mm),
            "wc_pack_ratio": float(wc_pack),
        },
        "reasons": reasons,
    }
'''


def _acoustic_psi_v(k: np.ndarray) -> np.ndarray:
    z = k * np.sqrt(-1j)
    return 2.0 * jv(1, z) / (z * jv(0, z))


def _acoustic_eval_fast(
    phi_open: float,
    depth_mm: float,
    hole_ds: list[float],
    pors: list[float],
    lens_mm: list[float],
    plate_t_mm: float,
    freqs: np.ndarray,
    eps: float,
    cell_side_mm: float,
    wall_frac: float,
    cav_r_mm: float,
) -> dict[str, float]:
    rho0, c0, mu, pr, gamma, p0 = 1.21, 343.0, 1.81e-5, 0.71, 1.4, 101325.0
    z0 = rho0 * c0
    w = 2.0 * np.pi * freqs
    k_air = w / c0
    zch = z0 / phi_open
    depth_m = depth_mm * 1e-3
    ck = np.cos(k_air * depth_m)
    sk = np.sin(k_air * depth_m)
    area_each = max(1e-4, (1.0 - phi_open - wall_frac) / 4.0)
    plate_t_m = plate_t_mm * 1e-3
    cav_r_m = cav_r_mm * 1e-3

    # Precompute cavity propagation constants (depends only on freqs & cav_r)
    kvc = cav_r_m * np.sqrt(rho0 * w / mu)
    ktc = kvc * math.sqrt(pr)
    rho_c = rho0 / (1.0 - _acoustic_psi_v(kvc))
    K_c = gamma * p0 / (gamma - (gamma - 1.0) * (1.0 - _acoustic_psi_v(ktc)))
    kc = w * np.sqrt(rho_c / K_c)
    Zc = np.sqrt(rho_c * K_c)
    R_end = 2.0 * np.sqrt(2.0 * mu * rho0 * w)

    cell_area = cell_side_mm * cell_side_mm
    avail_vol = area_each * cell_area * max(1.0, depth_mm - plate_t_mm - 2.0)
    ch_cross = (2.0 * cav_r_mm + 1.4) ** 2

    corners_hs = np.array([1.0, 1.0 - eps, 1.0 + eps, 1.0 - eps, 1.0 + eps], dtype=np.float64)
    corners_ls = np.array([1.0, 1.0 - eps, 1.0 + eps, 1.0 + eps, 1.0 - eps], dtype=np.float64)

    # Vectorize across all 5 corners and 4 resonators simultaneously: shape (5, 4, F)
    hd_mat = np.asarray(hole_ds, dtype=np.float64)[None, :] * corners_hs[:, None] * 1e-3  # (5, 4)
    L_mat_mm = np.asarray(lens_mm, dtype=np.float64)[None, :] * corners_ls[:, None]  # (5, 4)
    pors_arr = np.asarray(pors, dtype=np.float64)[None, :, None]  # (1, 4, 1)

    packs = np.max((ch_cross * L_mat_mm) / max(avail_vol, 1.0), axis=1)  # (5,)
    kv = (0.5 * hd_mat[:, :, None]) * np.sqrt(rho0 * w[None, None, :] / mu)  # (5, 4, F)
    rho_n = rho0 / (1.0 - _acoustic_psi_v(kv))
    delta_m = 0.85 * hd_mat[:, :, None] * np.maximum(0.15, 1.0 - 1.25 * np.sqrt(pors_arr))
    Z_mpp = (1j * w[None, None, :] * rho_n * plate_t_m + R_end[None, None, :] + 1j * w[None, None, :] * rho0 * delta_m) / pors_arr
    tkl = np.tan(kc[None, None, :] * (L_mat_mm[:, :, None] * 1e-3))
    tkl = np.where(np.abs(tkl) < 1e-9, 1e-9 + 0j, tkl)
    Z_cav = -1j * Zc[None, None, :] / tkl
    Ys = area_each / (Z_mpp + Z_cav)  # (5, 4, F)
    Yf = Ys[:, 0, :] + Ys[:, 1, :]
    Yb = Ys[:, 2, :] + Ys[:, 3, :]
    A = ck[None, :] + 1j * zch * sk[None, :] * Yb
    B = 1j * zch * sk[None, :]
    C = Yf * A + (1j / zch) * sk[None, :] + ck[None, :] * Yb
    D = Yf * B + ck[None, :]
    denom = A + B / z0 + C * z0 + D
    R = np.abs((A + B / z0 - C * z0 - D) / denom) ** 2
    T = np.abs(2.0 / denom) ** 2
    alphas = np.mean(1.0 - R - T, axis=1)
    tls = np.mean(-10.0 * np.log10(np.maximum(T, 1e-12)), axis=1)

    return {
        "nominal_alpha": float(alphas[0]),
        "wc_alpha": float(np.min(alphas)),
        "wc_tl_db": float(np.min(tls)),
        "wc_pack": float(np.max(packs)),
    }


def synthesize_ventilated_acoustic_metasurface(
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Backward witness-first synthesis for ventilated ultra-subwavelength acoustic metasurface."""
    hc = hardness or HardnessConfig()
    rng = np.random.default_rng(40009 + 419 * hc.de_cliche_seed)

    # De-clichéd low-frequency broadband target window (360-1200 Hz regime)
    f_lo_hz = round(float(rng.uniform(370.0, 465.0)), 1)
    f_hi_hz = round(f_lo_hz + float(rng.uniform(520.0, 680.0)), 1)
    n_freq = 72
    freqs = np.linspace(f_lo_hz, f_hi_hz, n_freq)

    # Ultra-subwavelength depth cap: strictly <= lambda_max / 15.5
    lambda_max_mm = (343.0 / f_lo_hz) * 1e3
    max_depth_mm = round(lambda_max_mm / 15.5, 2)
    cell_side_mm = 90.0
    wall_frac = 0.08
    cav_r_mm = 4.2
    eps = max(hc.perturbation_frac, 0.05)

    bounds_dict = {
        "phi_open": [0.22, 0.48],
        "depth_mm": [28.0, round(max_depth_mm + 4.0, 2)],
        "plate_thick_mm": [0.8, 2.2],
        "hole_diam_mm": [0.35, 1.30],
        "porosity": [0.02, 0.14],
        "coiled_len_mm": [55.0, 195.0],
    }

    phi_search_floor = 0.27 if hc.n_coupled_objectives >= 3 else 0.24
    # Decision vector (15 dims): phi_open, depth_mm, plate_t, 4x hole_d, 4x porosity, 4x coiled_len
    opt_bounds = [
        (phi_search_floor, 0.36),
        (max(30.0, max_depth_mm - 5.0), max_depth_mm - 0.5),
        (0.9, 1.8),
        (0.42, 0.95), (0.42, 0.95), (0.42, 0.95), (0.42, 0.95),
        (0.03, 0.11), (0.03, 0.11), (0.03, 0.11), (0.03, 0.11),
        (110.0, 185.0), (75.0, 145.0), (95.0, 165.0), (58.0, 115.0),
    ]

    def objective(x: np.ndarray) -> float:
        ev = _acoustic_eval_fast(
            float(x[0]),
            float(x[1]),
            x[3:7].tolist(),
            x[7:11].tolist(),
            x[11:15].tolist(),
            float(x[2]),
            freqs,
            eps,
            cell_side_mm,
            wall_frac,
            cav_r_mm,
        )
        pen = 0.0
        if ev["wc_pack"] > 0.97:
            pen += 3.0 * (ev["wc_pack"] - 0.97) + 0.5
        if x[1] > max_depth_mm:
            pen += 2.0 * (x[1] - max_depth_mm) + 0.5
        return -(ev["wc_alpha"] + 0.035 * ev["wc_tl_db"] - pen)

    res = differential_evolution(
        objective,
        bounds=opt_bounds,
        seed=int(seed + 53 + 11 * hc.hardness_level),
        maxiter=18,
        popsize=5,
        tol=1e-3,
        polish=False,
    )
    x_opt = res.x
    best_cand = {
        "phi_open": round(float(x_opt[0]), 4),
        "depth_mm": round(float(x_opt[1]), 3),
        "plate_thick_mm": round(float(x_opt[2]), 3),
        "hole_diam_mm": [round(float(v), 4) for v in x_opt[3:7]],
        "porosity": [round(float(v), 4) for v in x_opt[7:11]],
        "coiled_len_mm": [round(float(v), 3) for v in x_opt[11:15]],
    }
    best_eval = _acoustic_eval_fast(
        best_cand["phi_open"],
        best_cand["depth_mm"],
        best_cand["hole_diam_mm"],
        best_cand["porosity"],
        best_cand["coiled_len_mm"],
        best_cand["plate_thick_mm"],
        freqs,
        eps,
        cell_side_mm,
        wall_frac,
        cav_r_mm,
    )

    # Backward Pareto Frontier Carving
    t = float(np.clip(hc.target_tightness, 0.15, 0.95))
    alpha_margin = max(0.015, best_eval["wc_alpha"] * (0.28 * (1.0 - t) + 0.03))
    tl_margin = max(0.35, best_eval["wc_tl_db"] * (0.28 * (1.0 - t) + 0.04))
    min_mean_alpha = round(max(0.22, best_eval["wc_alpha"] - alpha_margin), 4)
    min_mean_tl_db = round(max(4.0, best_eval["wc_tl_db"] - tl_margin), 3)
    min_phi_open = round(max(0.22, best_cand["phi_open"] - (0.01 + 0.04 * (1.0 - t))), 4)

    config = {
        "bounds": bounds_dict,
        "f_lo_hz": f_lo_hz,
        "f_hi_hz": f_hi_hz,
        "n_freq": n_freq,
        "cell_side_mm": cell_side_mm,
        "wall_frac": wall_frac,
        "cav_r_mm": cav_r_mm,
        "perturbation_frac": eps,
        "max_depth_mm": max_depth_mm,
        "min_phi_open": min_phi_open,
        "min_mean_alpha": min_mean_alpha,
        "min_mean_tl_db": min_mean_tl_db,
    }
    verifier_source = _ACOUSTIC_VERIFY_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(config, indent=2, sort_keys=True))

    candidate_schema = {
        "type": "object",
        "required": ["phi_open", "depth_mm", "plate_thick_mm", "hole_diam_mm", "porosity", "coiled_len_mm"],
        "properties": {
            "phi_open": {"type": "number", "minimum": bounds_dict["phi_open"][0], "maximum": bounds_dict["phi_open"][1], "description": "Open airflow ventilation area ratio."},
            "depth_mm": {"type": "number", "minimum": bounds_dict["depth_mm"][0], "maximum": bounds_dict["depth_mm"][1], "unit": "mm", "description": "Total axial barrier thickness."},
            "plate_thick_mm": {"type": "number", "minimum": bounds_dict["plate_thick_mm"][0], "maximum": bounds_dict["plate_thick_mm"][1], "unit": "mm"},
            "hole_diam_mm": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number", "minimum": bounds_dict["hole_diam_mm"][0], "maximum": bounds_dict["hole_diam_mm"][1]},
                "unit": "mm",
                "description": "Micro-perforation hole diameters for resonators 1-2 (front) and 3-4 (back).",
            },
            "porosity": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number", "minimum": bounds_dict["porosity"][0], "maximum": bounds_dict["porosity"][1]},
                "description": "Micro-perforated faceplate perforation ratios for the 4 resonators.",
            },
            "coiled_len_mm": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number", "minimum": bounds_dict["coiled_len_mm"][0], "maximum": bounds_dict["coiled_len_mm"][1]},
                "unit": "mm",
                "description": "Folded backing cavity acoustic path lengths for the 4 resonators.",
            },
        },
    }

    pert_pct = eps * 100.0
    problem_statement = (
        f"## Ultra-Subwavelength Ventilated Coiled-Space Acoustic Metasurface ({f_lo_hz:.0f}-{f_hi_hz:.0f} Hz)\n\n"
        f"Design an ultra-subwavelength ventilated acoustic metasurface unit cell (`{cell_side_mm:.0f} mm x {cell_side_mm:.0f} mm`) "
        f"consisting of an open central ventilation duct (area ratio `phi_open`) flanked by 4 parallel "
        f"micro-perforated coiled-space Fabry-Perot resonators (resonators 1-2 coupled to the upstream face "
        f"and resonators 3-4 coupled to the downstream face to break symmetric two-port absorption limits). "
        f"Sound propagation uses exact Maa/Stinson Bessel thermoviscous losses in both micro-perforations "
        f"and folded channels (`cav_r = {cav_r_mm:.1f} mm`, frame wall fraction `{wall_frac:.2f}`).\n\n"
        f"### Hard Physical & Manufacturing Requirements (Worst-Case Over +/-{pert_pct:.1f}% Hole & Cavity Tolerance)\n"
        f"All requirements must hold simultaneously for the nominal unit cell and all 4 cross-corner "
        f"manufacturing perturbations (`+/-{pert_pct:.1f}%` pore diameter and `+/-{pert_pct:.1f}%` folded length):\n"
        f"1. **Broadband Two-Port Sound Absorption** (`{f_lo_hz:.0f}-{f_hi_hz:.0f} Hz`): worst-case mean `alpha >= {min_mean_alpha:.4f}`.\n"
        f"2. **Broadband Transmission Loss**: worst-case mean `TL >= {min_mean_tl_db:.2f} dB`.\n"
        f"3. **Open Ventilation Ratio**: `phi_open >= {min_phi_open:.4f}`.\n"
        f"4. **Ultra-Subwavelength Depth & Coiled Volume Packing**: `depth_mm <= {max_depth_mm:.2f} mm` "
        f"(`<= lambda_max / 15.5`) and all 4 folded cavities plus 1.4 mm internal baffle walls must fit inside "
        f"the allocated unit-cell volume (`packing_ratio <= 1.0`).\n\n"
        f"Return a single JSON object matching `candidate_schema`."
    )

    tags, anchors = _concept_metadata(
        concepts,
        ("ventilated_acoustic_metasurface", "maa_stinson_thermoviscous", "coiled_space_fabry_perot", "subwavelength_packing"),
        ("Ghaffarivardavagh et al., Phys. Rev. B 99, 024302 (2019); Maa, J. Acoust. Soc. Am. 104, 2861 (1998)"),
    )
    return SynthesizedDraft(
        family_id="ventilated_acoustic_metasurface",
        subdomain=FAMILY_SUBDOMAINS["ventilated_acoustic_metasurface"],
        title=f"Ultra-Subwavelength Ventilated Acoustic Metasurface ({f_lo_hz:.0f}-{f_hi_hz:.0f} Hz)",
        concept_tags=tags,
        literature_anchors=anchors,
        problem_statement=problem_statement,
        candidate_schema=candidate_schema,
        verifier_source=verifier_source,
        witness_solution=best_cand,
        witness_metrics=best_eval,
        hardness=hc,
        metadata={"config": config},
    )


FAMILY_SYNTHESIZERS: dict[str, Callable[..., SynthesizedDraft]] = {
    "phononic_bandgap_1d": synthesize_phononic_bandgap_1d,
    "thermal_photonic_selective_stack": synthesize_thermal_photonic_selective_stack,
    "auxetic_reentrant_lattice": synthesize_auxetic_reentrant_lattice,
    "ventilated_acoustic_metasurface": synthesize_ventilated_acoustic_metasurface,
}


def synthesize_physics_family(
    family_id: str,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    *,
    seed: int = 42,
) -> SynthesizedDraft:
    """Dispatch backward witness-first synthesis for a registered metamaterial family."""
    if family_id not in FAMILY_SYNTHESIZERS:
        raise ValueError(
            f"Unknown physics family `{family_id}`. Available: {list(FAMILY_SYNTHESIZERS.keys())}"
        )
    return FAMILY_SYNTHESIZERS[family_id](concepts=concepts, hardness=hardness, seed=seed)
