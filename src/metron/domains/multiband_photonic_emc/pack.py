"""MultibandPhotonicEMCPack: Zone C DomainPack #6 for Ultra-Broadband Multiphysics Inverse Design.

Implements the exact 5-component Metron DomainPack SPI with ZERO edits to Core/MCP/Outer:
1. Canonicalizer & EXACT Hard Feasibility Checker (real dispersive materials only,
   physical layer thickness bounds, causal Bruggeman porosity & Brendel-Bormann limits).
2. Salted Zone-C Tier 0 Physics Axiom Suite:
   - Random lossy multilayer energy conservation |R + T + A - 1| < 1e-10
   - Exact single-interface Fresnel analytical reflection (TE & TM, oblique incidence)
   - Exact Brewster angle zero-reflection limit R_TM(theta_B) == 0
   - Exact quarter-wave anti-reflection analytical limit R_QW == 0
   - Exact Schelkunoff thin-metal RF EMI shielding analytical limit (0.08-6 GHz)
3. Frozen Zone C Reference Oracle (`reference` and 4x finer `high_fidelity` tiers) across:
   - Visible structural color (380-780 nm, CIE 1931 xy & CIE 1976 u'v' gamut vs sRGB,
     0/15/30/45 deg unpolarized CIEDE2000 DeltaE_00 and CIELAB DeltaE*_ab)
   - Solar reflection (0.28-2.50 um ASTM G173-03 AM1.5G: full R_solar & NIR R_NIR)
   - Thermal IR radiative cooling (2.5-25 um at 333.15 K: normal & hemispherical 0-85 deg)
   - RF/microwave electromagnetic shielding (0.08-6.0 GHz exact Maxwell S-matrix)
   - Structural parsimony minimization (total thickness, layer count, distinct materials)
4. Deterministic Fabrication Tolerance Perturbation Operator (+/-2% thickness jitter,
   alternating DBR thickness scatter, +/-1.5 nm resonator tolerance, metal thinning).
5. Calibration Sampler & Strict Envelope Checker.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from metron.core.digest import content_digest
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.domains.multiband_photonic_emc.materials import (
    MATERIAL_SPECS,
    REAL_MATERIALS,
)
from metron.domains.multiband_photonic_emc.tmm_reference import (
    evaluate_color_family,
)

# Domain-specific Zone C fault codes
MB_F01_GAMUT_BELOW_SPEC = "MB_F01_GAMUT_BELOW_SPEC"
MB_F02_ANGULAR_DELTA_E_FAIL = "MB_F02_ANGULAR_DELTA_E_FAIL"
MB_F03_SOLAR_REFLECTANCE_FAIL = "MB_F03_SOLAR_REFLECTANCE_FAIL"
MB_F04_TIR_EMISSIVITY_FAIL = "MB_F04_TIR_EMISSIVITY_FAIL"
MB_F05_RF_SHIELDING_FAIL = "MB_F05_RF_SHIELDING_FAIL"
MB_F06_PHYSICS_SOLVER_ERROR = "MB_F06_PHYSICS_SOLVER_ERROR"

_Z0_FREE_SPACE = 376.730313668  # Ohms (exact CODATA 2018)
_VALID_LAYER_KINDS = frozenset({"bulk", "porous", "bb_resonator"})


def _canonicalize_layer(raw: dict[str, Any]) -> dict[str, Any]:
    mat = str(raw["material"])
    kind = str(raw.get("kind", "bulk"))
    out: dict[str, Any] = {
        "material": mat,
        "thickness_um": round(float(raw["thickness_um"]), 9),
        "kind": kind,
    }
    if kind == "porous":
        out["f_air"] = round(float(raw.get("f_air", 0.0)), 6)
    elif kind == "bb_resonator":
        out["gamma_ev"] = round(float(raw.get("gamma_ev", 0.0005)), 6)
        out["sigma_ev"] = round(float(raw.get("sigma_ev", 0.011)), 6)
        raw_bands = raw.get("bands", [])
        out["bands"] = [
            [round(float(b[0]), 6), round(float(b[1]), 6), round(float(b[2]), 6)]
            for b in raw_bands
        ]
    return out


def build_default_multiband_spec(
    *,
    spec_id: str = "multiband_photonic_emc_grand_challenge_v1",
    require_strict_delta_e_ab: bool = True,
    require_hemi_tir: bool = True,
    max_oracle_calls: int = 2000,
) -> Spec:
    """Build the sealed Zone C Spec for the ultra-broadband multiphysics grand challenge."""
    constraints: dict[str, dict[str, Any]] = {
        "min_gamut_ratio_srgb_xy": {
            "op": ">=",
            "value": 1.00,
            "units": "ratio_vs_sRGB_0.11210",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "CIE 1931 xy convex-hull gamut >= 100% sRGB (0.11210)",
        },
        "max_delta_e_00": {
            "op": "<=",
            "value": 3.0,
            "units": "CIEDE2000",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "Angular color stability 0-45 deg unpolarized CIEDE2000 <= 3.0",
        },
        "min_r_solar": {
            "op": ">=",
            "value": 0.80,
            "units": "dimensionless",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "ASTM G173-03 AM1.5G solar reflectance (0.28-2.5 um) >= 80%",
        },
        "min_r_nir": {
            "op": ">=",
            "value": 0.90,
            "units": "dimensionless",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "ASTM G173-03 AM1.5G NIR+SWIR reflectance (0.78-2.5 um) >= 90%",
        },
        "min_eps_tir_normal": {
            "op": ">=",
            "value": 0.90,
            "units": "dimensionless",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "Planck 333.15 K (60 C) normal thermal emissivity (2.5-25 um) >= 0.90",
        },
        "min_se_db": {
            "op": ">=",
            "value": 40.0,
            "units": "dB",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "Minimum RF/microwave EMI shielding effectiveness (0.08-6 GHz) >= 40 dB",
        },
    }
    if require_strict_delta_e_ab:
        constraints["max_delta_e_ab"] = {
            "op": "<=",
            "value": 3.0,
            "units": "CIELAB_dEab",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "Stricter CIE76 CIELAB DeltaE*_ab across 0-45 deg <= 3.0",
        }
    if require_hemi_tir:
        constraints["min_eps_tir_hemi"] = {
            "op": ">=",
            "value": 0.90,
            "units": "dimensionless",
            "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            "citation": "Hemispherical angle-averaged (0-85 deg) 333.15 K thermal emissivity >= 0.90",
        }

    return Spec(
        spec_id=spec_id,
        domain_pack_id="multiband_photonic_emc",
        title=(
            "Ultra-Broadband Static Multiband Selective Structure "
            "(Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony)"
        ),
        objectives={
            "primary": {
                "name": "multiband_parsimony_score",
                "direction": "higher",
                "description": (
                    "Parsimony-weighted multiphysics score maximizing compactness "
                    "(minimizing total thickness, layer count, and distinct materials) "
                    "subject to full 4-band constraint satisfaction."
                ),
            },
            "secondary": {
                "gamut_ratio_srgb_xy": "higher",
                "total_thickness_um": "lower",
                "n_layers": "lower",
                "n_materials": "lower",
            },
        },
        constraints=constraints,
        robustness_spec={
            "min_retention_ratio": 0.90,
            "thickness_tolerance_rel": 0.02,
            "band_edge_tolerance_um": 0.0015,
        },
        budget_limits={"max_oracle_calls": int(max_oracle_calls)},
    )


class MultibandPhotonicEMCPack(DomainPack):
    PACK_ID = "multiband_photonic_emc"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [
            here / "spectra.py",
            here / "materials.py",
            here / "tmm_reference.py",
            here / "pack.py",
        ]

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("total_thickness_um", "n_layers", "n_materials", "n_colors")

    # ---- 1. Canonicalizer & EXACT Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        top = [_canonicalize_layer(l) for l in raw_candidate.get("shared_top_layers", [])]
        base = [_canonicalize_layer(l) for l in raw_candidate.get("shared_base_layers", [])]
        raw_vars = raw_candidate.get("color_variants", [])
        variants = []
        for idx, var in enumerate(raw_vars):
            variants.append(
                {
                    "name": str(var.get("name", f"color_{idx}")),
                    "layers": [_canonicalize_layer(l) for l in var.get("layers", [])],
                }
            )

        payload: dict[str, Any] = {
            "family_name": str(raw_candidate.get("family_name", "multiband_family")),
            "model_tier": str(raw_candidate.get("model_tier", "causal_bb_emt_tmm")),
            "shared_top_layers": top,
            "shared_base_layers": base,
            "color_variants": variants,
        }

        all_mats: set[str] = set()
        max_thk = 0.0
        max_layers = 0
        min_metal_thk = float("inf")
        max_porosity = 0.0
        max_f_dens = 0.0

        for var in variants:
            full = [*top, *var["layers"], *base]
            thk = sum(float(l["thickness_um"]) for l in full)
            max_thk = max(max_thk, thk)
            max_layers = max(max_layers, len(full))
            metal_thk = 0.0
            for l in full:
                m = str(l["material"])
                all_mats.add(m)
                if m in MATERIAL_SPECS and MATERIAL_SPECS[m].category == "metal":
                    metal_thk += float(l["thickness_um"])
                if l["kind"] == "porous":
                    max_porosity = max(max_porosity, float(l.get("f_air", 0.0)))
                elif l["kind"] == "bb_resonator":
                    for b in l.get("bands", []):
                        max_f_dens = max(max_f_dens, float(b[0]))
            min_metal_thk = min(min_metal_thk, metal_thk)

        if not variants:
            min_metal_thk = 0.0

        descriptors = {
            "total_thickness_um": float(round(max_thk, 6)),
            "n_layers": float(max_layers),
            "n_materials": float(len(all_mats)),
            "n_colors": float(len(variants)),
            "min_metal_thickness_um": float(round(min_metal_thk, 6)),
            "max_porosity": float(round(max_porosity, 6)),
            "max_bb_f_density": float(round(max_f_dens, 6)),
        }

        cand_digest = content_digest(payload, prefix="cand")
        cand = CanonicalCandidate(
            candidate_digest=cand_digest,
            domain_pack_id=self.PACK_ID,
            canonical_payload=payload,
            descriptors=descriptors,
        )
        faults = tuple(self.check_hard_feasibility(cand, spec))
        return CanonicalCandidate(
            candidate_digest=cand.candidate_digest,
            domain_pack_id=cand.domain_pack_id,
            canonical_payload=cand.canonical_payload,
            descriptors=cand.descriptors,
            feasibility_faults=faults,
        )

    def check_hard_feasibility(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> list[Fault]:
        p = candidate.canonical_payload
        faults: list[Fault] = []

        variants = p.get("color_variants", [])
        if len(variants) < 3:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Color family requires >= 3 color variants to span a 2D gamut, got {len(variants)}.",
                )
            )

        def _check_layer(lay: dict[str, Any], ctx: str) -> None:
            mat = str(lay.get("material", ""))
            if mat not in REAL_MATERIALS:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Unphysical/unknown material '{mat}' at {ctx}.",
                    )
                )
            d_um = float(lay.get("thickness_um", 0.0))
            if not math.isfinite(d_um) or d_um < 0.002 or d_um > 500.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Layer thickness {d_um} um at {ctx} out of physical bounds [0.002, 500.0] um.",
                    )
                )
            kind = str(lay.get("kind", "bulk"))
            if kind not in _VALID_LAYER_KINDS:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Unknown layer kind '{kind}' at {ctx}.",
                    )
                )
            elif kind == "porous":
                f_air = float(lay.get("f_air", -1.0))
                if not math.isfinite(f_air) or not (0.0 <= f_air <= 0.85):
                    faults.append(
                        Fault(
                            code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                            stage="preflight",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SUBJECT,
                            message=f"Porosity f_air={f_air} at {ctx} out of fabricable bounds [0.0, 0.85].",
                        )
                    )
            elif kind == "bb_resonator":
                gamma_ev = float(lay.get("gamma_ev", 0.0))
                sigma_ev = float(lay.get("sigma_ev", 0.0))
                if not (1e-4 <= gamma_ev <= 0.5) or not (0.004 <= sigma_ev <= 0.25):
                    faults.append(
                        Fault(
                            code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                            stage="preflight",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SUBJECT,
                            message=(
                                f"Brendel-Bormann damping (gamma={gamma_ev}, sigma={sigma_ev} eV) "
                                f"at {ctx} out of causal physical bounds."
                            ),
                        )
                    )
                for bi, b in enumerate(lay.get("bands", [])):
                    if len(b) != 3:
                        faults.append(
                            Fault(
                                code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                                stage="preflight",
                                exactness=Exactness.EXACT,
                                consequence=Consequence.WRONG_SUBJECT,
                                message=f"Invalid BB band spec at {ctx}[{bi}].",
                            )
                        )
                        continue
                    fd, lo, hi = float(b[0]), float(b[1]), float(b[2])
                    if (
                        not (0.0 <= fd <= 0.08)
                        or not (0.38 <= lo < hi <= 0.78)
                    ):
                        faults.append(
                            Fault(
                                code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                                stage="preflight",
                                exactness=Exactness.EXACT,
                                consequence=Consequence.WRONG_SUBJECT,
                                message=(
                                    f"BB band ({fd}, {lo}, {hi}) at {ctx}[{bi}] out of physical bounds "
                                    "(0<=F<=0.08, 0.38<=lo<hi<=0.78 um)."
                                ),
                            )
                        )

        for i, l in enumerate(p.get("shared_top_layers", [])):
            _check_layer(l, f"shared_top[{i}]")
        for i, l in enumerate(p.get("shared_base_layers", [])):
            _check_layer(l, f"shared_base[{i}]")
        for vi, var in enumerate(variants):
            full_len = (
                len(p.get("shared_top_layers", []))
                + len(var.get("layers", []))
                + len(p.get("shared_base_layers", []))
            )
            if full_len < 1:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Variant {vi} has zero layers.",
                    )
                )
            for li, l in enumerate(var.get("layers", [])):
                _check_layer(l, f"variant[{vi}].layer[{li}]")

        if "max_total_thickness_um" in spec.constraints:
            lim = float(spec.constraints["max_total_thickness_um"]["value"])
            if candidate.descriptors["total_thickness_um"] > lim + 1e-6:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Total thickness {candidate.descriptors['total_thickness_um']:.3f} um "
                            f"> hard limit {lim:.3f} um."
                        ),
                    )
                )

        if "max_layers" in spec.constraints:
            lim_l = float(spec.constraints["max_layers"]["value"])
            if candidate.descriptors["n_layers"] > lim_l + 1e-6:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Layer count {int(candidate.descriptors['n_layers'])} "
                            f"> hard limit {int(round(lim_l))}."
                        ),
                    )
                )

        if "max_materials" in spec.constraints:
            lim_m = float(spec.constraints["max_materials"]["value"])
            if candidate.descriptors["n_materials"] > lim_m + 1e-6:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Distinct material count {int(candidate.descriptors['n_materials'])} "
                            f"> hard limit {int(round(lim_m))}."
                        ),
                    )
                )

        if "max_porosity" in spec.constraints:
            lim_p = float(spec.constraints["max_porosity"]["value"])
            if candidate.descriptors["max_porosity"] > lim_p + 1e-6:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Max porosity f_air={candidate.descriptors['max_porosity']:.4f} "
                            f"> hard limit {lim_p:.4f}."
                        ),
                    )
                )

        if "allowed_materials" in spec.constraints:
            allowed_mats = {str(m) for m in spec.constraints["allowed_materials"]["value"]}
            used_mats: set[str] = set()
            for lay in p.get("shared_top_layers", []):
                used_mats.add(str(lay.get("material", "")))
            for lay in p.get("shared_base_layers", []):
                used_mats.add(str(lay.get("material", "")))
            for var in variants:
                for lay in var.get("layers", []):
                    used_mats.add(str(lay.get("material", "")))
            disallowed = sorted(used_mats - allowed_mats)
            if disallowed:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Disallowed materials {disallowed} not in allowed_materials "
                            f"{sorted(allowed_mats)}."
                        ),
                    )
                )

        if "min_sigma_ev" in spec.constraints:
            lim_sig = float(spec.constraints["min_sigma_ev"]["value"])
            all_layer_ctx: list[tuple[str, dict[str, Any]]] = []
            for i, lay in enumerate(p.get("shared_top_layers", [])):
                all_layer_ctx.append((f"shared_top[{i}]", lay))
            for i, lay in enumerate(p.get("shared_base_layers", [])):
                all_layer_ctx.append((f"shared_base[{i}]", lay))
            for vi, var in enumerate(variants):
                for li, lay in enumerate(var.get("layers", [])):
                    all_layer_ctx.append((f"variant[{vi}].layer[{li}]", lay))
            for ctx, lay in all_layer_ctx:
                if str(lay.get("kind", "bulk")) == "bb_resonator":
                    sig_val = float(lay.get("sigma_ev", 0.0))
                    if sig_val < lim_sig - 1e-9:
                        faults.append(
                            Fault(
                                code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                                stage="preflight",
                                exactness=Exactness.EXACT,
                                consequence=Consequence.WRONG_SUBJECT,
                                message=(
                                    f"BB resonator sigma_ev={sig_val:.6f} eV at {ctx} "
                                    f"< hard limit {lim_sig:.6f} eV."
                                ),
                            )
                        )

        return faults

    # ---- 2. Salted Zone-C Tier 0 Physics Axiom & Analytical Limit Suite ----
    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []
        rng = np.random.default_rng(seed if seed is not None else 20261128)

        def _fail(check_name: str, msg: str, evidence: dict[str, Any]) -> None:
            checks[check_name] = {"passed": False, **evidence}
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=msg,
                    evidence=evidence,
                )
            )

        # (1) Energy conservation |R + T + A - 1| < 1e-10 on salted random lossy stack
        d_sio2 = float(rng.uniform(0.4, 1.8))
        d_si = float(rng.uniform(0.02, 0.08))
        d_pdms = float(rng.uniform(4.0, 14.0))
        d_ag = float(rng.uniform(0.02, 0.08))
        lossy_cand = {
            "family_name": "tier0_energy_conservation",
            "model_tier": "1d_planar_tmm",
            "shared_top_layers": [{"material": "SiO2", "thickness_um": d_sio2, "kind": "bulk"}],
            "shared_base_layers": [
                {"material": "Si", "thickness_um": d_si, "kind": "bulk"},
                {"material": "Ag", "thickness_um": d_ag, "kind": "bulk"},
            ],
            "color_variants": [
                {"name": "c0", "layers": [{"material": "PDMS", "thickness_um": d_pdms, "kind": "bulk"}]},
                {"name": "c1", "layers": [{"material": "PDMS", "thickness_um": d_pdms * 1.1, "kind": "bulk"}]},
                {"name": "c2", "layers": [{"material": "PDMS", "thickness_um": d_pdms * 0.9, "kind": "bulk"}]},
            ],
        }
        try:
            out_e = tool_callable(lossy_cand, {})
            e_err = float(out_e.get("max_energy_conservation_err", 1.0))
            r_sol = float(out_e.get("min_r_solar", -1.0))
            eps_n = float(out_e.get("min_eps_tir_normal", -1.0))
            ok_e = (
                math.isfinite(e_err)
                and e_err <= 1e-10
                and (0.0 <= r_sol <= 1.0)
                and (0.0 <= eps_n <= 1.0)
            )
            if ok_e:
                checks["energy_conservation"] = {
                    "passed": True,
                    "max_energy_err": e_err,
                    "tol": 1e-10,
                }
            else:
                _fail(
                    "energy_conservation",
                    f"Failed energy conservation |R+T+A-1| <= 1e-10: got {e_err:.3e}.",
                    {"max_energy_err": e_err, "r_sol": r_sol, "eps_n": eps_n},
                )
        except Exception as exc:
            _fail("energy_conservation", f"Energy conservation probe raised {exc}", {"error": str(exc)})

        # (2) Lossless single-interface Fresnel analytical formula (salted n2, theta)
        n2_f = float(rng.uniform(1.35, 2.85))
        theta_f = float(rng.uniform(15.0, 62.0))
        rad_f = math.radians(theta_f)
        cos_i = math.cos(rad_f)
        sin_t = math.sin(rad_f) / n2_f
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
        r_te_exact = ((cos_i - n2_f * cos_t) / (cos_i + n2_f * cos_t)) ** 2
        r_tm_exact = ((n2_f * cos_i - cos_t) / (n2_f * cos_i + cos_t)) ** 2
        try:
            out_f = tool_callable(
                {
                    "tier0_probe": {
                        "kind": "fresnel_interface",
                        "n1": 1.0,
                        "n2": n2_f,
                        "theta_deg": theta_f,
                        "wavelength_um": 0.55,
                    }
                },
                {},
            )
            err_te = abs(float(out_f["R_te"]) - r_te_exact)
            err_tm = abs(float(out_f["R_tm"]) - r_tm_exact)
            ok_f = math.isfinite(err_te) and math.isfinite(err_tm) and max(err_te, err_tm) <= 1e-10
            if ok_f:
                checks["fresnel_single_interface"] = {
                    "passed": True,
                    "n2": n2_f,
                    "theta_deg": theta_f,
                    "max_err": max(err_te, err_tm),
                }
            else:
                _fail(
                    "fresnel_single_interface",
                    f"Fresnel single-interface mismatch: err_te={err_te:.3e}, err_tm={err_tm:.3e}.",
                    {"err_te": err_te, "err_tm": err_tm, "r_te_exact": r_te_exact, "r_tm_exact": r_tm_exact},
                )
        except Exception as exc:
            _fail("fresnel_single_interface", f"Fresnel probe raised {exc}", {"error": str(exc)})

        # (3) Brewster angle analytical limit: R_TM(arctan(n2)) == 0
        n2_b = float(rng.uniform(1.30, 3.20))
        theta_b = math.degrees(math.atan(n2_b))
        try:
            out_b = tool_callable(
                {
                    "tier0_probe": {
                        "kind": "fresnel_interface",
                        "n1": 1.0,
                        "n2": n2_b,
                        "theta_deg": theta_b,
                        "wavelength_um": 0.60,
                    }
                },
                {},
            )
            r_tm_b = float(out_b["R_tm"])
            ok_b = math.isfinite(r_tm_b) and abs(r_tm_b) <= 1e-10
            if ok_b:
                checks["brewster_angle_zero"] = {
                    "passed": True,
                    "n2": n2_b,
                    "theta_B_deg": theta_b,
                    "R_tm": r_tm_b,
                }
            else:
                _fail(
                    "brewster_angle_zero",
                    f"Brewster angle R_TM({theta_b:.3f} deg) = {r_tm_b:.3e} > 1e-10.",
                    {"n2": n2_b, "theta_B_deg": theta_b, "R_tm": r_tm_b},
                )
        except Exception as exc:
            _fail("brewster_angle_zero", f"Brewster probe raised {exc}", {"error": str(exc)})

        # (4) Quarter-wave AR analytical limit: n_ar = sqrt(n_sub), d = lambda/(4*n_ar) -> R == 0
        n_sub_qw = float(rng.uniform(1.80, 4.00))
        n_ar_qw = math.sqrt(n_sub_qw)
        wl_qw = float(rng.uniform(0.42, 1.60))
        d_qw = wl_qw / (4.0 * n_ar_qw)
        try:
            out_qw = tool_callable(
                {
                    "tier0_probe": {
                        "kind": "quarter_wave_ar",
                        "n_inc": 1.0,
                        "n_layer": n_ar_qw,
                        "n_sub": n_sub_qw,
                        "thickness_um": d_qw,
                        "wavelength_um": wl_qw,
                    }
                },
                {},
            )
            r_qw = float(out_qw["R"])
            ok_qw = math.isfinite(r_qw) and abs(r_qw) <= 1e-10
            if ok_qw:
                checks["quarter_wave_ar_zero"] = {
                    "passed": True,
                    "n_sub": n_sub_qw,
                    "wl_um": wl_qw,
                    "R": r_qw,
                }
            else:
                _fail(
                    "quarter_wave_ar_zero",
                    f"Quarter-wave AR reflectance R={r_qw:.3e} > 1e-10.",
                    {"n_sub": n_sub_qw, "R": r_qw},
                )
        except Exception as exc:
            _fail("quarter_wave_ar_zero", f"Quarter-wave AR probe raised {exc}", {"error": str(exc)})

        # (5) Schelkunoff thin-metal RF EMI analytical limit (salted metal & thickness << skin depth)
        metal_rf = str(rng.choice(["Ag", "Al", "Cu"]))
        d_rf_um = float(rng.uniform(0.015, 0.080))
        sigma_rf = MATERIAL_SPECS[metal_rf].rf_conductivity_s_m
        r_sheet = 1.0 / (sigma_rf * (d_rf_um * 1e-6))
        se_schelkunoff = 20.0 * math.log10(1.0 + _Z0_FREE_SPACE / (2.0 * r_sheet))
        rf_cand = {
            "family_name": "tier0_schelkunoff_rf",
            "model_tier": "1d_planar_tmm",
            "shared_top_layers": [],
            "shared_base_layers": [{"material": metal_rf, "thickness_um": d_rf_um, "kind": "bulk"}],
            "color_variants": [
                {"name": "m0", "layers": [{"material": "SiO2", "thickness_um": 0.1, "kind": "bulk"}]},
                {"name": "m1", "layers": [{"material": "SiO2", "thickness_um": 0.2, "kind": "bulk"}]},
                {"name": "m2", "layers": [{"material": "SiO2", "thickness_um": 0.3, "kind": "bulk"}]},
            ],
        }
        try:
            out_rf = tool_callable(rf_cand, {})
            se_tool = float(out_rf["min_se_db"])
            se_err = abs(se_tool - se_schelkunoff)
            # At 0.08-6 GHz with d <= 80 nm << skin depth (~800 nm), exact Maxwell S-matrix matches
            # Schelkunoff thin-film limit within < 0.15 dB!
            ok_rf = math.isfinite(se_tool) and se_err <= 0.15
            if ok_rf:
                checks["schelkunoff_rf_emi_limit"] = {
                    "passed": True,
                    "metal": metal_rf,
                    "thickness_nm": round(d_rf_um * 1e3, 2),
                    "SE_tool_dB": round(se_tool, 4),
                    "SE_schelkunoff_dB": round(se_schelkunoff, 4),
                    "abs_err_dB": round(se_err, 5),
                }
            else:
                _fail(
                    "schelkunoff_rf_emi_limit",
                    f"RF EMI mismatch on {metal_rf}({d_rf_um*1e3:.1f}nm): tool={se_tool:.3f} vs Schelkunoff={se_schelkunoff:.3f} dB.",
                    {"metal": metal_rf, "SE_tool_dB": se_tool, "SE_schelkunoff_dB": se_schelkunoff},
                )
        except Exception as exc:
            _fail("schelkunoff_rf_emi_limit", f"RF EMI probe raised {exc}", {"error": str(exc)})

        elapsed = time.perf_counter() - t0
        return Tier0Result(
            passed=len(faults) == 0,
            checks=checks,
            faults=tuple(faults),
            compute_sec=elapsed,
        )

    # ---- 3. Frozen Zone C Reference Oracle + Calibration Sampling + Envelope Check ----
    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        t0 = time.perf_counter()
        post_faults: list[Fault] = []
        try:
            res = evaluate_color_family(
                candidate.canonical_payload,
                fidelity_tier=fidelity_tier,
                include_spectra=False,
            )
            metrics = res["metrics"]
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=MB_F06_PHYSICS_SOLVER_ERROR,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference TMM/RF oracle failed: {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={"multiband_parsimony_score": 0.0},
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        # EXACT physical integrity checks
        if any(not math.isfinite(v) for v in metrics.values()) or (
            metrics["max_energy_conservation_err"] > 1e-8
        ):
            post_faults.append(
                Fault(
                    code=MB_F06_PHYSICS_SOLVER_ERROR,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        "Reference oracle detected non-finite metric or energy conservation drift "
                        f"{metrics['max_energy_conservation_err']:.3e}."
                    ),
                )
            )

        # THRESHOLD engineering spec checks (gates ADMITTED vs BLOCKED cleanly!)
        c = spec.constraints
        req_gamut = float(c.get("min_gamut_ratio_srgb_xy", {}).get("value", 1.0))
        if metrics["gamut_ratio_srgb_xy"] < req_gamut - 1e-6:
            post_faults.append(
                Fault(
                    code=MB_F01_GAMUT_BELOW_SPEC,
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"CIE 1931 xy gamut ratio {100*metrics['gamut_ratio_srgb_xy']:.2f}% sRGB "
                        f"< required {100*req_gamut:.1f}%."
                    ),
                    evidence={"gamut_ratio_srgb_xy": metrics["gamut_ratio_srgb_xy"], "required": req_gamut},
                )
            )

        req_de00 = float(c.get("max_delta_e_00", {}).get("value", 3.0))
        if metrics["max_delta_e_00"] > req_de00 + 1e-6:
            post_faults.append(
                Fault(
                    code=MB_F02_ANGULAR_DELTA_E_FAIL,
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Worst-case 0-45 deg CIEDE2000 DeltaE_00={metrics['max_delta_e_00']:.3f} "
                        f"> limit {req_de00:.2f}."
                    ),
                    evidence={"max_delta_e_00": metrics["max_delta_e_00"], "limit": req_de00},
                )
            )

        if "max_delta_e_ab" in c:
            req_deab = float(c["max_delta_e_ab"]["value"])
            if metrics["max_delta_e_ab"] > req_deab + 1e-6:
                post_faults.append(
                    Fault(
                        code=MB_F02_ANGULAR_DELTA_E_FAIL,
                        stage="postflight",
                        exactness=Exactness.THRESHOLD,
                        consequence=Consequence.WRONG_SIZE,
                        message=(
                            f"Worst-case 0-45 deg CIELAB DeltaE*_ab={metrics['max_delta_e_ab']:.3f} "
                            f"> limit {req_deab:.2f}."
                        ),
                        evidence={"max_delta_e_ab": metrics["max_delta_e_ab"], "limit": req_deab},
                    )
                )

        req_rsol = float(c.get("min_r_solar", {}).get("value", 0.80))
        req_rnir = float(c.get("min_r_nir", {}).get("value", 0.90))
        if metrics["min_r_solar"] < req_rsol - 1e-6 or metrics["min_r_nir"] < req_rnir - 1e-6:
            post_faults.append(
                Fault(
                    code=MB_F03_SOLAR_REFLECTANCE_FAIL,
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Solar reflectance below spec: min_R_solar={metrics['min_r_solar']:.4f} "
                        f"(req>={req_rsol:.2f}), min_R_NIR={metrics['min_r_nir']:.4f} (req>={req_rnir:.2f})."
                    ),
                    evidence={
                        "min_r_solar": metrics["min_r_solar"],
                        "min_r_nir": metrics["min_r_nir"],
                    },
                )
            )

        req_eps0 = float(c.get("min_eps_tir_normal", {}).get("value", 0.90))
        if metrics["min_eps_tir_normal"] < req_eps0 - 1e-6:
            post_faults.append(
                Fault(
                    code=MB_F04_TIR_EMISSIVITY_FAIL,
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Normal TIR emissivity {metrics['min_eps_tir_normal']:.4f} < {req_eps0:.2f}."
                    ),
                    evidence={"min_eps_tir_normal": metrics["min_eps_tir_normal"]},
                )
            )

        if "min_eps_tir_hemi" in c:
            req_epsh = float(c["min_eps_tir_hemi"]["value"])
            if metrics["min_eps_tir_hemi"] < req_epsh - 1e-6:
                post_faults.append(
                    Fault(
                        code=MB_F04_TIR_EMISSIVITY_FAIL,
                        stage="postflight",
                        exactness=Exactness.THRESHOLD,
                        consequence=Consequence.WRONG_SIZE,
                        message=(
                            f"Hemispherical TIR emissivity {metrics['min_eps_tir_hemi']:.4f} < {req_epsh:.2f}."
                        ),
                        evidence={"min_eps_tir_hemi": metrics["min_eps_tir_hemi"]},
                    )
                )

        req_se = float(c.get("min_se_db", {}).get("value", 40.0))
        if metrics["min_se_db"] < req_se - 1e-6:
            post_faults.append(
                Fault(
                    code=MB_F05_RF_SHIELDING_FAIL,
                    stage="postflight",
                    exactness=Exactness.THRESHOLD,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"RF shielding SE_min={metrics['min_se_db']:.2f} dB < {req_se:.1f} dB.",
                    evidence={"min_se_db": metrics["min_se_db"]},
                )
            )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics=metrics,
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
        )

    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        rng = np.random.default_rng(seed)

        def _rng_bounds(key: str, default: tuple[float, float]) -> tuple[float, float]:
            raw = validity_envelope.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) == 2:
                return float(raw[0]), float(raw[1])
            return default

        t_lo, t_hi = _rng_bounds("total_thickness_um", (5.0, 40.0))
        l_lo, l_hi = _rng_bounds("n_layers", (4.0, 40.0))
        m_lo, m_hi = _rng_bounds("n_materials", (3.0, 6.0))
        c_lo, c_hi = _rng_bounds("n_colors", (3.0, 12.0))

        # Clamp to physically constructible minimums
        has_mfg_constraints = any(
            k in spec.constraints
            for k in ("max_layers", "max_materials", "max_porosity", "allowed_materials", "min_sigma_ev")
        )
        l_lo_i = max(3, int(math.ceil(l_lo)))
        l_hi_i = max(l_lo_i, int(math.floor(l_hi)))
        m_lo_i = max(3, int(math.ceil(m_lo)))
        m_hi_i = max(m_lo_i, min(6, int(math.floor(m_hi))))
        c_lo_i = max(3, int(math.ceil(c_lo)))
        c_hi_i = max(c_lo_i, int(math.floor(c_hi)))

        f_air_cap = 0.85
        allowed_set: set[str] | None = None
        cal_sigma_ev = 0.011
        if has_mfg_constraints:
            if "max_layers" in spec.constraints:
                l_hi_i = min(l_hi_i, max(2, int(math.floor(float(spec.constraints["max_layers"]["value"])))))
                l_lo_i = min(l_lo_i, l_hi_i)
            if "max_materials" in spec.constraints:
                m_hi_i = min(m_hi_i, max(2, int(math.floor(float(spec.constraints["max_materials"]["value"])))))
                m_lo_i = min(m_lo_i, m_hi_i)
            if "max_porosity" in spec.constraints:
                f_air_cap = max(0.0, min(0.85, float(spec.constraints["max_porosity"]["value"])))
            if "allowed_materials" in spec.constraints:
                allowed_set = {str(m) for m in spec.constraints["allowed_materials"]["value"]}
            if "min_sigma_ev" in spec.constraints:
                cal_sigma_ev = max(0.011, float(spec.constraints["min_sigma_ev"]["value"]))

        out: list[CanonicalCandidate] = []
        seen: set[str] = set()
        attempts = 0
        while len(out) < n_points and attempts < max(n_points * 12, 60):
            attempts += 1
            n_colors = int(rng.integers(c_lo_i, c_hi_i + 1))
            n_target_layers = int(rng.integers(l_lo_i, l_hi_i + 1))
            n_target_mats = int(rng.integers(m_lo_i, m_hi_i + 1))
            t_target = float(rng.uniform(max(t_lo, 2.5), max(t_hi, max(t_lo, 2.5) + 0.5)))

            # Build shared top (1 or 2 porous SiO2/PDMS layers) + 1 color PDMS layer + base
            n_top = 2 if n_target_layers >= 6 and rng.random() > 0.35 else 1
            n_dbr = max(0, n_target_layers - n_top - 2)  # -1 PDMS, -1 Ag
            # Select material pool of exact size n_target_mats (>= 3: SiO2, PDMS, Ag)
            # Optional extra materials: TiO2, HfO2, MgF2
            extra_pool = ["TiO2", "HfO2", "MgF2"]
            if allowed_set is not None:
                extra_pool = [m for m in extra_pool if m in allowed_set]
            # Make sure DBR has enough slots for extra materials
            n_extra = min(max(0, n_target_mats - 3), len(extra_pool), n_dbr)
            chosen_extras = extra_pool[:n_extra]

            top_mat = "SiO2"
            if allowed_set is not None and "SiO2" not in allowed_set:
                top_mat = "PDMS"

            if f_air_cap <= 1e-6:
                top_layers = [
                    {"material": top_mat, "thickness_um": round(float(rng.uniform(0.8, 2.0)), 4), "kind": "bulk"}
                ]
            elif n_top == 2:
                hi_p = min(0.80, f_air_cap)
                lo_p = min(0.65, max(0.05, hi_p - 0.15))
                hi_p2 = min(0.58, f_air_cap)
                lo_p2 = min(0.40, max(0.05, hi_p2 - 0.15))
                top_layers = [
                    {"material": top_mat, "thickness_um": round(float(rng.uniform(0.6, 1.4)), 4), "kind": "porous", "f_air": round(float(rng.uniform(lo_p, hi_p)), 3)},
                    {"material": top_mat, "thickness_um": round(float(rng.uniform(0.6, 1.4)), 4), "kind": "porous", "f_air": round(float(rng.uniform(lo_p2, hi_p2)), 3)},
                ]
            else:
                hi_p = min(0.72, f_air_cap)
                lo_p = min(0.55, max(0.05, hi_p - 0.15))
                top_layers = [
                    {"material": top_mat, "thickness_um": round(float(rng.uniform(0.8, 2.0)), 4), "kind": "porous", "f_air": round(float(rng.uniform(lo_p, hi_p)), 3)},
                ]

            base_layers: list[dict[str, Any]] = []
            for j in range(n_dbr):
                if j < len(chosen_extras):
                    mat_j = chosen_extras[j]
                else:
                    # Alternate high-index & low-index from available materials
                    hi_choices = [m for m in ("TiO2", "HfO2") if m in chosen_extras] or [top_mat]
                    lo_choices = [m for m in ("MgF2", "SiO2") if m in chosen_extras or m == top_mat] or [top_mat]
                    mat_j = hi_choices[j % len(hi_choices)] if (j % 2 == 0) else lo_choices[j % len(lo_choices)]
                d_j = round(float(rng.uniform(0.035, 0.105)), 4)
                base_layers.append({"material": mat_j, "thickness_um": d_j, "kind": "bulk"})
            d_ag = round(float(rng.uniform(0.045, 0.090)), 4)
            base_layers.append({"material": "Ag", "thickness_um": d_ag, "kind": "bulk"})

            used_thk = sum(l["thickness_um"] for l in top_layers) + sum(l["thickness_um"] for l in base_layers)
            d_pdms = max(0.5, t_target - used_thk)
            if used_thk + d_pdms > t_hi:
                # Rescale top & PDMS to stay strictly within [t_lo, t_hi]
                avail = max(0.6, t_hi - sum(l["thickness_um"] for l in base_layers) - 0.1)
                top_scale = min(1.0, 0.25 * avail / max(sum(l["thickness_um"] for l in top_layers), 1e-6))
                for l in top_layers:
                    l["thickness_um"] = round(max(0.05, l["thickness_um"] * top_scale), 4)
                d_pdms = max(0.2, min(t_target, t_hi) - sum(l["thickness_um"] for l in top_layers) - sum(l["thickness_um"] for l in base_layers))
            d_pdms = round(max(0.2, d_pdms), 4)

            variants = []
            for ci in range(n_colors):
                c1 = float(rng.uniform(0.43, 0.62))
                hw1 = float(rng.uniform(0.025, 0.055))
                fd1 = round(float(rng.uniform(0.008, 0.026)), 5)
                bands = [[fd1, round(max(0.398, c1 - hw1), 4), round(min(0.665, c1 + hw1), 4)]]
                if ci % 2 == 1:
                    c2 = float(rng.uniform(0.43, 0.62))
                    hw2 = float(rng.uniform(0.015, 0.035))
                    fd2 = round(float(rng.uniform(0.006, 0.020)), 5)
                    bands.append([fd2, round(max(0.398, c2 - hw2), 4), round(min(0.665, c2 + hw2), 4)])
                variants.append(
                    {
                        "name": f"cal_c{ci}",
                        "layers": [
                            {
                                "material": "PDMS",
                                "thickness_um": d_pdms,
                                "kind": "bb_resonator",
                                "gamma_ev": 0.0005,
                                "sigma_ev": cal_sigma_ev,
                                "bands": bands,
                            }
                        ],
                    }
                )

            raw = {
                "family_name": f"cal_{seed}_{attempts}",
                "model_tier": "causal_bb_emt_tmm",
                "shared_top_layers": top_layers,
                "shared_base_layers": base_layers,
                "color_variants": variants,
            }
            cand = self.canonicalize(raw, spec)
            if cand.feasibility_faults:
                continue
            if not self.check_envelope(cand.descriptors, validity_envelope).in_envelope:
                continue
            if cand.candidate_digest in seen:
                continue
            seen.add(cand.candidate_digest)
            out.append(cand)
        return out

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        violations: list[str] = []
        for key, bounds in validity_envelope.items():
            if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
                continue
            lo, hi = float(bounds[0]), float(bounds[1])
            val = descriptors.get(key)
            if val is None or not math.isfinite(float(val)):
                violations.append(f"Missing or non-finite descriptor '{key}'.")
                continue
            if float(val) < lo - 1e-9 or float(val) > hi + 1e-9:
                violations.append(f"Descriptor '{key}'={float(val):.4g} outside [{lo}, {hi}].")
        return EnvelopeCheckResult(in_envelope=len(violations) == 0, violations=tuple(violations))

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        pkey = spec.objectives["primary"]["name"]
        ref_v = float(reference_output[pkey])
        tool_v = float(tool_output[pkey])
        denom = max(abs(ref_v), 1e-9)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Fabrication Tolerance Perturbation Operator ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        tol_rel = float(spec.robustness_spec.get("thickness_tolerance_rel", 0.02))
        band_tol = float(spec.robustness_spec.get("band_edge_tolerance_um", 0.0015))
        base_payload = candidate.canonical_payload
        variants: list[CanonicalCandidate] = []

        def _scale_layers(
            layers: list[dict[str, Any]],
            mode: str,
            band_shift_um: float = 0.0,
            metal_scale: float = 1.0,
        ) -> list[dict[str, Any]]:
            out = []
            for idx, lay in enumerate(layers):
                c = copy.deepcopy(lay)
                d = float(c["thickness_um"])
                is_metal = MATERIAL_SPECS[str(c["material"])].category == "metal"
                if mode == "plus":
                    factor = 1.0 + tol_rel
                elif mode == "minus":
                    factor = 1.0 - tol_rel
                elif mode == "alt_pos":
                    factor = (1.0 + tol_rel) if (idx % 2 == 0) else (1.0 - tol_rel)
                else:
                    factor = (1.0 - tol_rel) if (idx % 2 == 0) else (1.0 + tol_rel)
                if is_metal:
                    factor *= metal_scale
                c["thickness_um"] = round(max(0.002, d * factor), 9)
                if c.get("kind") == "bb_resonator" and abs(band_shift_um) > 0.0:
                    new_bands = []
                    for b in c.get("bands", []):
                        lo = max(0.385, min(0.76, float(b[1]) + band_shift_um))
                        hi = max(lo + 0.005, min(0.775, float(b[2]) + band_shift_um))
                        new_bands.append([float(b[0]), round(lo, 6), round(hi, 6)])
                    c["bands"] = new_bands
                out.append(c)
            return out

        specs_p = [
            ("plus", 0.0, 1.0),
            ("minus", 0.0, 0.97),
            ("alt_pos", +band_tol, 1.0),
            ("alt_neg", -band_tol, 0.97),
        ]
        for mode, bshift, mscale in specs_p:
            p = copy.deepcopy(base_payload)
            p["shared_top_layers"] = _scale_layers(p["shared_top_layers"], mode, bshift, mscale)
            p["shared_base_layers"] = _scale_layers(p["shared_base_layers"], mode, bshift, mscale)
            for v in p["color_variants"]:
                v["layers"] = _scale_layers(v["layers"], mode, bshift, mscale)
            variants.append(self.canonicalize(p, spec))
        return variants
