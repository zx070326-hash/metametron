"""Transparent, Literature-Cited Public Material Catalog (`public_materials.py`).

Eliminates private hidden material-coefficient asymmetry in Track A (`whitebox_multifidelity`)
while guaranteeing 100% standalone `G1`-compliant verifiers (zero `metron` imports):
  - `PUBLIC_MATERIAL_CATALOG`: curated literature-cited optical, thermal-IR, phase-change,
    electrochromic, RF/microwave, and structural-mechanical metamaterial constituents.
  - `export_public_materials_json(material_ids)`: emits the exact JSON payload written to
    `/app/public_materials.json` for Track A solvers.
  - `render_public_materials_python_literal(material_ids)`: renders an AST-safe, pure-Python
    literal dictionary containing the EXACT same numbers so standalone `verify.py` and
    `low_fidelity_baseline.py` share identical documented constants without importing `metron`.
  - `eval_optical_permittivity(...)`: reference causal Drude-Lorentz / Sellmeier / Mott /
    electrochromic dispersion evaluator using `exp(-i*omega*t)` convention (`Im(eps) >= 0`, `k >= 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

CATALOG_VERSION = "3.0.0"

DISPERSION_CONVENTIONS: dict[str, Any] = {
    "time_harmonic_convention": "exp(-i * omega * t), passive media satisfy Im(eps) >= 0 and n_complex = n + i*k with n >= 0, k >= 0",
    "photon_energy_ev": "E_eV = 1.239841984 / lambda_um",
    "drude_lorentz_metal": (
        "eps(E) = eps_inf - wp^2 / (E^2 + i * gamma_eff * E) "
        "+ sum_j f_j * w0_j^2 / (w0_j^2 - E^2 - i * g_j * E) "
        "+ sum_k s_k * w0_ir_k^2 / (w0_ir_k^2 - w^2 - i * gam_ir_k * w) [if ir_oscillators present], "
        "where gamma_eff = gamma * fs_factor(d_nm) if Fuchs-Sondheimer thin-film scattering is active, "
        "w = 1/lam_um, w0_ir_k = 1/lam0_k, gam_ir_k = gamma_um_k / lam0_k^2"
    ),
    "fuchs_sondheimer_factor": (
        "fs_factor(d_nm) = 1.0 + 0.375 * (1 - p_spec) * (mfp_nm / d_eff) "
        "+ 0.18 * (mfp_nm / d_eff)^1.25, d_eff = max(d_nm, 1.5)"
    ),
    "sellmeier_phonon_dielectric": (
        "n_real_sq = eps_inf + uv_s / max(lam^2 - uv_lam_um^2, 0.025); "
        "eps(lam) = n_real_sq + i * k_bg "
        "[+ i * 2 * sqrt(max(n_real_sq, 1.0)) * interband_k_vis / (1 + exp(-clip((interband_edge_um - lam) / (0.25 * interband_edge_um), -20, 20))) if interband_edge_um present] "
        "+ sum_j s_j * w0_j^2 / (w0_j^2 - w^2 - i * gam_j * w), "
        "with w = 1/lam_um, w0_j = 1/lam0_j, gam_j = gamma_um_j / lam0_j^2"
    ),
    "thermochromic_mott_mixing": (
        "Metallic volume fraction f_m(T) = 1 / (1 + exp(-clip((T - T_c) / max(width_c, 0.25), -40, 40))); "
        "effective eps(lam, T) via symmetric 3D Bruggeman effective-medium equation "
        "(1 - f_m)*(eps_c - eps_eff)/(eps_c + 2*eps_eff) + f_m*(eps_h - eps_eff)/(eps_h + 2*eps_eff) = 0, "
        "i.e. eps_eff = 0.25 * (b +/- sqrt(b^2 + 8*eps_c*eps_h)) with b = (2 - 3*f_m)*eps_c + (3*f_m - 1)*eps_h, "
        "selecting the passive physical root Im(eps_eff) >= 0 (or root nearest (1 - f_m)*eps_c + f_m*eps_h when lossless)."
    ),
    "electrochromic_state_switching": (
        "State-indexed Drude-Lorentz parameters (`bleached`, `colored`, and for PANI 3-color `woodland`/`snow`/`desert`)."
    ),
    "rf_sheet_and_dielectric": (
        "Conductive sheets specified by DC conductivity sigma_dc_S_m or sheet resistance Rs_ohm_sq; "
        "RF substrates specified by complex eps_r(f) = eps_r_real * (1 + i * tan_delta)."
    ),
}


@dataclass(frozen=True)
class MaterialRecord:
    """One literature-cited public metamaterial constituent record."""

    material_id: str
    category: str  # "metal" | "dielectric" | "phase_change" | "electrochromic" | "rf" | "mechanical"
    name: str
    formula: str
    citation: str
    properties: dict[str, Any]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "category": self.category,
            "name": self.name,
            "formula": self.formula,
            "citation": self.citation,
            "properties": self.properties,
            "notes": self.notes,
        }


_RAW_MATERIALS: tuple[MaterialRecord, ...] = (
    # =========================================================================
    # 1. Optical / IR Metals & Transparent Conducting Oxides (Drude-Lorentz)
    # =========================================================================
    MaterialRecord(
        material_id="Ag",
        category="metal",
        name="Silver",
        formula="Ag",
        citation="Johnson & Christy, Phys. Rev. B 6, 4370 (1972); Rakic et al., Appl. Opt. 37, 5271 (1998)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 3.70,
            "wp_ev": 9.01,
            "gamma_ev": 0.025,
            "sigma_dc_S_m": 6.10e7,
            "mfp_nm": 52.0,
            "p_spec": 0.25,
            "lorentz_oscillators": [{"f": 0.85, "w0_ev": 4.18, "g_ev": 0.45}],
            "density_kg_m3": 10490.0,
        },
        notes="Low-loss plasmonic reflector across visible, NIR, MIR, and RF.",
    ),
    MaterialRecord(
        material_id="Al",
        category="metal",
        name="Aluminum",
        formula="Al",
        citation="Rakic, Appl. Opt. 34, 4755 (1995); Palik, Handbook of Optical Constants of Solids (1998)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 1.00,
            "wp_ev": 14.80,
            "gamma_ev": 0.140,
            "sigma_dc_S_m": 3.55e7,
            "mfp_nm": 16.0,
            "p_spec": 0.20,
            "lorentz_oscillators": [{"f": 2.20, "w0_ev": 1.54, "g_ev": 0.34}],
            "density_kg_m3": 2700.0,
        },
        notes="Broadband UV-FIR reflector with interband absorption dip near 0.80 um (1.54 eV).",
    ),
    MaterialRecord(
        material_id="Au",
        category="metal",
        name="Gold",
        formula="Au",
        citation="Johnson & Christy, Phys. Rev. B 6, 4370 (1972); Olmon et al., Phys. Rev. B 86, 235147 (2012)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 5.90,
            "wp_ev": 8.95,
            "gamma_ev": 0.070,
            "sigma_dc_S_m": 4.10e7,
            "mfp_nm": 38.0,
            "p_spec": 0.25,
            "lorentz_oscillators": [
                {"f": 1.65, "w0_ev": 2.75, "g_ev": 0.72},
                {"f": 2.40, "w0_ev": 3.90, "g_ev": 1.10},
            ],
            "density_kg_m3": 19300.0,
        },
        notes="Chemically inert IR reflector with visible interband edge near 500 nm.",
    ),
    MaterialRecord(
        material_id="Cr",
        category="metal",
        name="Chromium",
        formula="Cr",
        citation="Rakic et al., Appl. Opt. 37, 5271 (1998); Palik (1998)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 2.40,
            "wp_ev": 6.25,
            "gamma_ev": 0.420,
            "sigma_dc_S_m": 7.75e6,
            "mfp_nm": 11.0,
            "p_spec": 0.15,
            "lorentz_oscillators": [
                {"f": 3.40, "w0_ev": 1.15, "g_ev": 1.30},
                {"f": 4.10, "w0_ev": 2.45, "g_ev": 1.65},
            ],
            "density_kg_m3": 7190.0,
        },
        notes="Lossy broadband solar/NIR/laser absorber and adhesion interlayer.",
    ),
    MaterialRecord(
        material_id="TiN",
        category="metal",
        name="Titanium Nitride",
        formula="TiN",
        citation="Naik et al., Opt. Mater. Express 2, 478 (2012); Pfluger & Fink, Palik Vol. II (1991)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 4.65,
            "wp_ev": 6.85,
            "gamma_ev": 0.550,
            "sigma_dc_S_m": 4.20e6,
            "mfp_nm": 12.0,
            "p_spec": 0.15,
            "lorentz_oscillators": [{"f": 2.80, "w0_ev": 3.65, "g_ev": 1.45}],
            "density_kg_m3": 5220.0,
        },
        notes="Refractory plasmonic ceramic stable above 1000 C.",
    ),
    MaterialRecord(
        material_id="W",
        category="metal",
        name="Tungsten",
        formula="W",
        citation="Rakic et al., Appl. Opt. 37, 5271 (1998); Ordal et al., Appl. Opt. 27, 1203 (1988)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 3.10,
            "wp_ev": 6.40,
            "gamma_ev": 0.060,
            "sigma_dc_S_m": 1.82e7,
            "mfp_nm": 15.0,
            "p_spec": 0.20,
            "lorentz_oscillators": [
                {"f": 2.60, "w0_ev": 1.25, "g_ev": 1.10},
                {"f": 3.80, "w0_ev": 2.35, "g_ev": 1.40},
            ],
            "density_kg_m3": 19250.0,
        },
        notes="High-melting-point refractory metal with selective NIR absorption.",
    ),
    MaterialRecord(
        material_id="ITO",
        category="metal",
        name="Indium Tin Oxide",
        formula="In2O3:Sn",
        citation="Konig et al., ACS Nano 8, 6182 (2014); refractiveindex.info (Moerland 2016)",
        properties={
            "model": "drude_lorentz_metal",
            "eps_inf": 3.85,
            "wp_ev": 1.95,
            "gamma_ev": 0.120,
            "sigma_dc_S_m": 9.50e5,
            "mfp_nm": 8.0,
            "p_spec": 0.20,
            "lorentz_oscillators": [{"f": 0.20, "w0_ev": 4.20, "g_ev": 0.60}],
            "density_kg_m3": 7140.0,
        },
        notes="Visible-transparent, MIR-reflective / ENZ near 1.3-1.6 um, RF-conductive TCO.",
    ),
    # =========================================================================
    # 2. Optical / IR Dielectrics & Polymers (Sellmeier + Reststrahlen Phonons)
    # =========================================================================
    MaterialRecord(
        material_id="SiO2",
        category="dielectric",
        name="Fused Silica",
        formula="SiO2",
        citation="Malitson, J. Opt. Soc. Am. 55, 1205 (1965); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 2.10,
            "uv_s": 0.012,
            "uv_lam_um": 0.11,
            "k_bg": 1.5e-4,
            "ir_oscillators": [
                {"s": 0.82, "lam_um": 9.25, "gamma_um": 0.72},
                {"s": 0.35, "lam_um": 12.45, "gamma_um": 0.95},
            ],
            "density_kg_m3": 2200.0,
        },
        notes="Strong Si-O Reststrahlen phonon absorption inside 8-13 um atmospheric window.",
    ),
    MaterialRecord(
        material_id="TiO2",
        category="dielectric",
        name="Titanium Dioxide",
        formula="TiO2",
        citation="Siefke et al., Adv. Opt. Mater. 4, 1780 (2016); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 5.55,
            "uv_s": 0.240,
            "uv_lam_um": 0.28,
            "k_bg": 1.5e-4,
            "ir_oscillators": [{"s": 0.45, "lam_um": 14.80, "gamma_um": 1.40}],
            "density_kg_m3": 4230.0,
        },
        notes="High-index visible/NIR dielectric (n ~ 2.4) for Bragg mirrors and anti-reflection.",
    ),
    MaterialRecord(
        material_id="Si3N4",
        category="dielectric",
        name="Silicon Nitride",
        formula="Si3N4",
        citation="Luke et al., Opt. Lett. 40, 4823 (2015); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 3.92,
            "uv_s": 0.110,
            "uv_lam_um": 0.18,
            "k_bg": 1.5e-4,
            "ir_oscillators": [
                {"s": 1.15, "lam_um": 11.35, "gamma_um": 1.25},
                {"s": 0.48, "lam_um": 9.80, "gamma_um": 1.15},
            ],
            "density_kg_m3": 3170.0,
        },
        notes="Broad 8-13 um phonon emitter with moderate visible refractive index (n ~ 2.0).",
    ),
    MaterialRecord(
        material_id="ZnS",
        category="dielectric",
        name="Zinc Sulfide",
        formula="ZnS",
        citation="Debenham, Appl. Opt. 23, 2238 (1984); Palik, Handbook of Optical Constants (1998)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 5.13,
            "uv_s": 0.165,
            "uv_lam_um": 0.24,
            "k_bg": 8.0e-5,
            "ir_oscillators": [{"s": 0.25, "lam_um": 28.5, "gamma_um": 2.40}],
            "density_kg_m3": 4090.0,
        },
        notes="Ultra-broadband visible-to-LWIR transparent high-index spacer (0.4-14 um).",
    ),
    MaterialRecord(
        material_id="Ge",
        category="dielectric",
        name="Germanium",
        formula="Ge",
        citation="Li, J. Phys. Chem. Ref. Data 9, 561 (1980); Amotchkina et al., Appl. Opt. 59, A40 (2020)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 16.00,
            "uv_s": 0.950,
            "uv_lam_um": 0.65,
            "k_bg": 1.2e-4,
            "interband_edge_um": 1.85,
            "interband_k_vis": 2.10,
            "ir_oscillators": [{"s": 0.12, "lam_um": 29.0, "gamma_um": 2.80}],
            "density_kg_m3": 5323.0,
        },
        notes="High-index IR dielectric (n ~ 4.0 across 2-20 um); strongly absorbing below 1.8 um.",
    ),
    MaterialRecord(
        material_id="Si",
        category="dielectric",
        name="Crystalline Silicon",
        formula="Si",
        citation="Li, J. Phys. Chem. Ref. Data 9, 561 (1980); Green, Sol. Energy Mater. Sol. Cells 92, 1305 (2008)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 11.68,
            "uv_s": 0.720,
            "uv_lam_um": 0.34,
            "k_bg": 1.0e-4,
            "interband_edge_um": 1.08,
            "interband_k_vis": 0.35,
            "ir_oscillators": [{"s": 0.08, "lam_um": 16.4, "gamma_um": 1.50}],
            "density_kg_m3": 2329.0,
        },
        notes="High-index NIR/MIR/LWIR dielectric (n ~ 3.42) with indirect bandgap at 1.1 um.",
    ),
    MaterialRecord(
        material_id="BaF2",
        category="dielectric",
        name="Barium Fluoride",
        formula="BaF2",
        citation="Li, J. Phys. Chem. Ref. Data 9, 161 (1980); Palik (1998)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 2.13,
            "uv_s": 0.008,
            "uv_lam_um": 0.09,
            "k_bg": 5.0e-5,
            "ir_oscillators": [{"s": 0.30, "lam_um": 46.0, "gamma_um": 4.00}],
            "density_kg_m3": 4890.0,
        },
        notes="Ultra-low-loss IR transparent spacer (n ~ 1.46 from 0.2 to 14 um).",
    ),
    MaterialRecord(
        material_id="MgF2",
        category="dielectric",
        name="Magnesium Fluoride",
        formula="MgF2",
        citation="Dodge, Appl. Opt. 23, 1980 (1984); Palik (1998)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 1.90,
            "uv_s": 0.006,
            "uv_lam_um": 0.08,
            "k_bg": 6.0e-5,
            "ir_oscillators": [{"s": 0.75, "lam_um": 24.5, "gamma_um": 3.20}],
            "density_kg_m3": 3150.0,
        },
        notes="Low-index anti-reflection coating (n ~ 1.38 in visible/NIR; phonon onset > 10 um).",
    ),
    MaterialRecord(
        material_id="Al2O3",
        category="dielectric",
        name="Alumina / Sapphire",
        formula="Al2O3",
        citation="Malitson & Dodge, J. Opt. Soc. Am. 62, 1405 (1972); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 3.08,
            "uv_s": 0.055,
            "uv_lam_um": 0.13,
            "k_bg": 1.5e-4,
            "ir_oscillators": [
                {"s": 0.92, "lam_um": 12.10, "gamma_um": 1.10},
                {"s": 0.55, "lam_um": 15.80, "gamma_um": 1.20},
            ],
            "density_kg_m3": 3970.0,
        },
        notes="Visible-transparent oxide with strong LWIR phonon absorption > 10 um.",
    ),
    MaterialRecord(
        material_id="HfO2",
        category="dielectric",
        name="Hafnium Dioxide",
        formula="HfO2",
        citation="Al-Kuhaili, Opt. Mater. 27, 383 (2004); Bright et al., J. Appl. Phys. 114, 083515 (2013)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 3.85,
            "uv_s": 0.095,
            "uv_lam_um": 0.17,
            "k_bg": 1.5e-4,
            "ir_oscillators": [{"s": 0.30, "lam_um": 16.50, "gamma_um": 1.60}],
            "density_kg_m3": 9680.0,
        },
        notes="Refractory high-index dielectric (n ~ 1.98) transparent through 12 um.",
    ),
    MaterialRecord(
        material_id="SiC",
        category="dielectric",
        name="Silicon Carbide",
        formula="SiC",
        citation="Spitzer et al., Phys. Rev. 113, 127 (1959); Palik (1998)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 6.52,
            "uv_s": 0.210,
            "uv_lam_um": 0.24,
            "k_bg": 1.5e-4,
            "ir_oscillators": [
                {"s": 2.85, "lam_um": 10.60, "gamma_um": 0.42},
                {"s": 0.55, "lam_um": 12.50, "gamma_um": 0.65},
            ],
            "density_kg_m3": 3210.0,
        },
        notes="Sharp Reststrahlen phonon-polariton band centered near 10.6-12.5 um.",
    ),
    MaterialRecord(
        material_id="PDMS",
        category="dielectric",
        name="Polydimethylsiloxane",
        formula="(C2H6OSi)n",
        citation="Zhang et al., Appl. Opt. 59, 2337 (2020); Srinivasan et al., Opt. Mater. Express 10 (2020)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 1.99,
            "uv_s": 0.010,
            "uv_lam_um": 0.10,
            "k_bg": 1.2e-4,
            "ir_oscillators": [
                {"s": 0.24, "lam_um": 7.95, "gamma_um": 0.55},
                {"s": 0.68, "lam_um": 9.45, "gamma_um": 0.90},
                {"s": 0.52, "lam_um": 12.40, "gamma_um": 1.15},
            ],
            "density_kg_m3": 965.0,
        },
        notes="Solar-transparent elastomer with dense Si-O-Si / Si-CH3 MIR/LWIR emission bands.",
    ),
    MaterialRecord(
        material_id="PVDF",
        category="dielectric",
        name="Polyvinylidene Fluoride (and porous P(VdF-HFP))",
        formula="(C2H2F2)n",
        citation="Mandal et al., Science 362, 315 (2018); Li et al., Appl. Opt. 59 (2020)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 2.02,
            "uv_s": 0.011,
            "uv_lam_um": 0.10,
            "k_bg": 1.0e-4,
            "ir_oscillators": [
                {"s": 0.42, "lam_um": 8.40, "gamma_um": 0.85},
                {"s": 0.55, "lam_um": 11.40, "gamma_um": 1.10},
                {"s": 0.32, "lam_um": 16.50, "gamma_um": 1.80},
            ],
            "density_kg_m3": 1780.0,
        },
        notes="Fluoropolymer radiative cooling matrix with strong C-F stretching bands across 7-16 um.",
    ),
    MaterialRecord(
        material_id="PMMA",
        category="dielectric",
        name="Poly(methyl methacrylate)",
        formula="(C5O2H8)n",
        citation="Sultanova et al., Acta Phys. Pol. A 116, 585 (2009); Zhang et al., Appl. Opt. 59 (2020)",
        properties={
            "model": "sellmeier_phonon_dielectric",
            "eps_inf": 2.21,
            "uv_s": 0.014,
            "uv_lam_um": 0.11,
            "k_bg": 1.5e-4,
            "ir_oscillators": [
                {"s": 0.22, "lam_um": 5.80, "gamma_um": 0.35},
                {"s": 0.38, "lam_um": 8.65, "gamma_um": 0.90},
                {"s": 0.26, "lam_um": 13.30, "gamma_um": 1.25},
            ],
            "density_kg_m3": 1180.0,
        },
        notes="Visible-transparent polymer (n ~ 1.49) with C=O (5.8 um) and C-O (8.6 um) MIR bands.",
    ),
    # =========================================================================
    # 3. Thermochromic & Phase-Change Materials (VO2, W-doped VO2, GST-225)
    # =========================================================================
    MaterialRecord(
        material_id="VO2",
        category="phase_change",
        name="Vanadium Dioxide (undoped)",
        formula="VO2",
        citation="Verleur et al., Phys. Rev. 172, 788 (1968); Wan et al., Ann. Phys. 531, 1900188 (2019)",
        properties={
            "model": "thermochromic_mott",
            "transition_temp_c": 68.0,
            "transition_width_c": 4.5,
            "cold_state": {
                "name": "insulating_monoclinic",
                "eps_inf": 4.26,
                "wp_ev": 0.0,
                "gamma_ev": 0.15,
                "lorentz_oscillators": [
                    {"f": 0.65, "w0_ev": 1.32, "g_ev": 0.48},
                    {"f": 1.25, "w0_ev": 2.05, "g_ev": 0.65},
                    {"f": 1.85, "w0_ev": 3.10, "g_ev": 1.15},
                ],
                "ir_oscillators": [
                    {"s": 1.30, "lam_um": 16.5, "gamma_um": 1.80},
                ],
            },
            "hot_state": {
                "name": "metallic_rutile",
                "eps_inf": 3.95,
                "wp_ev": 3.33,
                "gamma_ev": 0.66,
                "lorentz_oscillators": [
                    {"f": 1.80, "w0_ev": 2.80, "g_ev": 1.30},
                ],
                "ir_oscillators": [],
            },
            "density_kg_m3": 4570.0,
        },
        notes="Undoped VO2 Mott insulator-to-metal transition at T_c = 68 C.",
    ),
    MaterialRecord(
        material_id="W_VO2",
        category="phase_change",
        name="Tungsten-Doped Vanadium Dioxide (~1.9 at.% W, T_c = 25 C)",
        formula="W_0.019 V_0.981 O2",
        citation="Tang et al., Science 374, 1504 (2021); Wang et al., Science 374, 1501 (2021)",
        properties={
            "model": "thermochromic_mott",
            "transition_temp_c": 25.0,
            "transition_width_c": 3.5,
            "cold_state": {
                "name": "insulating_monoclinic_doped",
                "eps_inf": 4.35,
                "wp_ev": 0.0,
                "gamma_ev": 0.18,
                "lorentz_oscillators": [
                    {"f": 0.58, "w0_ev": 1.38, "g_ev": 0.45},
                    {"f": 1.15, "w0_ev": 2.15, "g_ev": 0.65},
                    {"f": 1.75, "w0_ev": 3.15, "g_ev": 1.20},
                ],
                "ir_oscillators": [
                    {"s": 1.15, "lam_um": 16.8, "gamma_um": 1.80},
                ],
            },
            "hot_state": {
                "name": "metallic_rutile_doped",
                "eps_inf": 4.05,
                "wp_ev": 3.15,
                "gamma_ev": 0.72,
                "lorentz_oscillators": [
                    {"f": 1.65, "w0_ev": 2.90, "g_ev": 1.35},
                ],
                "ir_oscillators": [],
            },
            "density_kg_m3": 4720.0,
        },
        notes="Room-temperature (25 C) thermochromic switch for smart windows and adaptive radiative cooling.",
    ),
    MaterialRecord(
        material_id="GST225",
        category="phase_change",
        name="Germanium-Antimony-Telluride (GST-225)",
        formula="Ge2Sb2Te5",
        citation="Shportko et al., Nat. Mater. 7, 653 (2008); Tian et al., Adv. Opt. Mater. 7 (2019)",
        properties={
            "model": "phase_change_dual",
            "transition_temp_c": 160.0,
            "amorphous_state": {
                "eps_inf": 16.5,
                "wp_ev": 0.0,
                "gamma_ev": 0.25,
                "lorentz_oscillators": [
                    {"f": 2.20, "w0_ev": 1.55, "g_ev": 0.95},
                ],
            },
            "crystalline_state": {
                "eps_inf": 34.0,
                "wp_ev": 1.65,
                "gamma_ev": 0.45,
                "lorentz_oscillators": [
                    {"f": 4.80, "w0_ev": 1.15, "g_ev": 0.85},
                ],
            },
            "density_kg_m3": 6150.0,
        },
        notes="Non-volatile IR phase-change chalcogenide with large Delta_n ~ 2.0 across 2-15 um.",
    ),
    # =========================================================================
    # 4. Electrochromic Materials (WO3, PANI)
    # =========================================================================
    MaterialRecord(
        material_id="WO3",
        category="electrochromic",
        name="Tungsten Trioxide (Electrochromic)",
        formula="Li_x WO3",
        citation="Granqvist, Handbook of Inorganic Electrochromic Materials (1995); Niklasson & Granqvist, J. Mater. Chem. 17, 127 (2007)",
        properties={
            "model": "electrochromic_states",
            "states": {
                "bleached": {
                    "eps_inf": 4.20,
                    "wp_ev": 0.0,
                    "gamma_ev": 0.20,
                    "lorentz_oscillators": [
                        {"f": 0.35, "w0_ev": 3.75, "g_ev": 0.55},
                    ],
                    "ir_oscillators": [
                        {"s": 1.10, "lam_um": 12.2, "gamma_um": 1.80},
                    ],
                },
                "colored": {
                    "eps_inf": 4.35,
                    "wp_ev": 1.45,
                    "gamma_ev": 0.55,
                    "lorentz_oscillators": [
                        {"f": 1.85, "w0_ev": 1.25, "g_ev": 0.85},
                        {"f": 0.65, "w0_ev": 2.15, "g_ev": 0.95},
                    ],
                    "ir_oscillators": [
                        {"s": 0.80, "lam_um": 12.2, "gamma_um": 1.90},
                    ],
                },
            },
            "density_kg_m3": 7160.0,
        },
        notes="Cathodic electrochromic oxide switching between transparent bleached and deep-blue NIR-absorbing colored states.",
    ),
    MaterialRecord(
        material_id="PANI",
        category="electrochromic",
        name="Polyaniline (Multi-State Electrochromic Polymer)",
        formula="(C6H4NH)n",
        citation="Beaujuge & Reynolds, Chem. Rev. 110, 268 (2010); Xu et al., Adv. Mater. 32, 1906745 (2020)",
        properties={
            "model": "electrochromic_states",
            "states": {
                "bleached": {  # Leucoemeraldine (pale yellow / desert-compatible)
                    "eps_inf": 2.55,
                    "wp_ev": 0.0,
                    "gamma_ev": 0.20,
                    "lorentz_oscillators": [
                        {"f": 0.45, "w0_ev": 3.30, "g_ev": 0.50},
                    ],
                    "ir_oscillators": [
                        {"s": 0.35, "lam_um": 6.40, "gamma_um": 0.70},
                        {"s": 0.45, "lam_um": 8.90, "gamma_um": 1.10},
                    ],
                },
                "woodland": {  # Emeraldine salt (green visible, moderate NIR polaron)
                    "eps_inf": 2.65,
                    "wp_ev": 0.75,
                    "gamma_ev": 0.55,
                    "lorentz_oscillators": [
                        {"f": 0.85, "w0_ev": 1.55, "g_ev": 0.60},
                        {"f": 0.75, "w0_ev": 2.95, "g_ev": 0.55},
                    ],
                    "ir_oscillators": [
                        {"s": 0.40, "lam_um": 6.40, "gamma_um": 0.75},
                        {"s": 0.55, "lam_um": 8.90, "gamma_um": 1.15},
                    ],
                },
                "snow": {  # Fully reduced transparent/bright leucoemeraldine state (high broadband visible reflectance over white/metallic reflector)
                    "eps_inf": 2.48,
                    "wp_ev": 0.0,
                    "gamma_ev": 0.18,
                    "lorentz_oscillators": [
                        {"f": 0.30, "w0_ev": 3.85, "g_ev": 0.42},
                    ],
                    "ir_oscillators": [
                        {"s": 0.32, "lam_um": 6.40, "gamma_um": 0.68},
                        {"s": 0.42, "lam_um": 8.90, "gamma_um": 1.05},
                    ],
                },
                "desert": {  # Partially oxidized ochre/tan emeraldine-base state (blue-absorbing, red/yellow reflecting)
                    "eps_inf": 2.60,
                    "wp_ev": 0.35,
                    "gamma_ev": 0.50,
                    "lorentz_oscillators": [
                        {"f": 1.05, "w0_ev": 2.75, "g_ev": 0.58},
                        {"f": 0.40, "w0_ev": 1.35, "g_ev": 0.70},
                    ],
                    "ir_oscillators": [
                        {"s": 0.38, "lam_um": 6.40, "gamma_um": 0.72},
                        {"s": 0.50, "lam_um": 8.90, "gamma_um": 1.12},
                    ],
                },
                "colored": {  # Pernigraniline (deep blue-violet / dark)
                    "eps_inf": 2.75,
                    "wp_ev": 1.05,
                    "gamma_ev": 0.65,
                    "lorentz_oscillators": [
                        {"f": 1.40, "w0_ev": 2.05, "g_ev": 0.75},
                        {"f": 0.90, "w0_ev": 1.25, "g_ev": 0.65},
                    ],
                    "ir_oscillators": [
                        {"s": 0.45, "lam_um": 6.40, "gamma_um": 0.80},
                    ],
                },
            },
            "density_kg_m3": 1320.0,
        },
        notes="Redox-switchable conducting polymer enabling multi-color visible camouflage + IR modulation.",
    ),
    # =========================================================================
    # 5. RF Resistive Sheets & Microwave Absorber Spacers (2-18 GHz)
    # =========================================================================
    MaterialRecord(
        material_id="ITO_sheet",
        category="rf",
        name="Patterned/Continuous ITO Resistive Sheet",
        formula="In2O3:Sn",
        citation="Knott, Shaeffer & Tuley, Radar Cross Section (2004); Rozanov, IEEE Trans. AP 48, 1230 (2000)",
        properties={
            "model": "rf_resistive_sheet",
            "rs_min_ohm_sq": 15.0,
            "rs_max_ohm_sq": 1200.0,
            "nominal_rs_ohm_sq": 377.0,
            "freq_band_ghz": [2.0, 18.0],
        },
        notes="Optically transparent resistive sheet for Salisbury/Jaumann/circuit-analog radar absorbers.",
    ),
    MaterialRecord(
        material_id="NiCr_sheet",
        category="rf",
        name="Nichrome Thin-Film Resistive Sheet",
        formula="Ni80Cr20",
        citation="Knott, Shaeffer & Tuley, Radar Cross Section (2004)",
        properties={
            "model": "rf_resistive_sheet",
            "rs_min_ohm_sq": 20.0,
            "rs_max_ohm_sq": 1500.0,
            "nominal_rs_ohm_sq": 377.0,
            "freq_band_ghz": [2.0, 18.0],
        },
        notes="Temperature-stable RF resistive film for multi-layer Jaumann / FSS radar absorption.",
    ),
    MaterialRecord(
        material_id="Rohacell_foam",
        category="rf",
        name="Polymethacrylimide Low-Loss RF Spacer Foam (Rohacell 51IG)",
        formula="PMI foam",
        citation="Evonik Rohacell Microwave Dielectric Datasheet; Knott et al. (2004)",
        properties={
            "model": "rf_dielectric_spacer",
            "eps_r_real": 1.07,
            "tan_delta": 0.0016,
            "mu_r_real": 1.0,
            "density_kg_m3": 52.0,
            "freq_band_ghz": [2.0, 18.0],
        },
        notes="Ultra-low-permittivity structural microwave spacer maximizing Rozanov bandwidth.",
    ),
    MaterialRecord(
        material_id="FR4_epoxy",
        category="rf",
        name="FR-4 Glass-Epoxy Microwave Substrate",
        formula="SiO2-Epoxy",
        citation="Pozar, Microwave Engineering (4th ed., 2011)",
        properties={
            "model": "rf_dielectric_spacer",
            "eps_r_real": 4.35,
            "tan_delta": 0.020,
            "mu_r_real": 1.0,
            "density_kg_m3": 1850.0,
            "freq_band_ghz": [2.0, 18.0],
        },
        notes="Standard PCB RF dielectric spacer for compact metasurface / FSS absorbers.",
    ),
    MaterialRecord(
        material_id="Silicone_RF_spacer",
        category="rf",
        name="Silicone-Carbonyl-Iron / Dielectric RF Spacer",
        formula="PDMS-composite",
        citation="Vinoy & Jha, Radar Absorbing Materials (1996); Pozar (2011)",
        properties={
            "model": "rf_dielectric_spacer",
            "eps_r_real": 3.10,
            "tan_delta": 0.045,
            "mu_r_real": 1.0,
            "density_kg_m3": 1150.0,
            "freq_band_ghz": [2.0, 18.0],
        },
        notes="Flexible elastomeric microwave spacer with moderate dielectric loss.",
    ),
    # =========================================================================
    # 6. Structural Alloys & Polymers (Mechanical / Acoustic / Elastodynamic)
    # =========================================================================
    MaterialRecord(
        material_id="Ti6Al4V",
        category="mechanical",
        name="Titanium Alloy Ti-6Al-4V (LPBF)",
        formula="Ti-6Al-4V",
        citation="ASM Handbook Vol. 2; Bastek et al., PNAS 119, e2111505119 (2022)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 4430.0,
            "E_gpa": 114.0,
            "nu": 0.34,
            "yield_mpa": 880.0,
            "loss_factor": 0.002,
            "c_long_m_s": 6100.0,
            "c_shear_m_s": 3120.0,
        },
        notes="High specific-strength additive-manufacturing alloy for 3D architected lattices.",
    ),
    MaterialRecord(
        material_id="Al6061",
        category="mechanical",
        name="Aluminum 6061-T6",
        formula="Al-Mg-Si",
        citation="ASM Handbook Vol. 2; Gibson & Ashby, Cellular Solids (1997)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 2700.0,
            "E_gpa": 69.0,
            "nu": 0.33,
            "yield_mpa": 276.0,
            "loss_factor": 0.0015,
            "c_long_m_s": 6320.0,
            "c_shear_m_s": 3100.0,
        },
        notes="Lightweight structural alloy for acoustic/elastodynamic laminates and trusses.",
    ),
    MaterialRecord(
        material_id="Steel_304",
        category="mechanical",
        name="Stainless Steel 304",
        formula="Fe-18Cr-8Ni",
        citation="ASM Handbook Vol. 1; Brekhovskikh & Godin (1990)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 7900.0,
            "E_gpa": 193.0,
            "nu": 0.29,
            "yield_mpa": 215.0,
            "loss_factor": 0.001,
            "c_long_m_s": 5790.0,
            "c_shear_m_s": 3100.0,
        },
        notes="High acoustic-impedance elastic laminate alloy.",
    ),
    MaterialRecord(
        material_id="Nylon_PA12",
        category="mechanical",
        name="Polyamide 12 (SLS Nylon PA12)",
        formula="(C12H23NO)n",
        citation="EOS PA2200 Datasheet; Shan et al., Adv. Mater. 27, 4296 (2015)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 1010.0,
            "E_gpa": 1.70,
            "nu": 0.39,
            "yield_mpa": 45.0,
            "loss_factor": 0.035,
            "c_long_m_s": 2150.0,
            "c_shear_m_s": 780.0,
        },
        notes="Reusable SLS polymer for bistable snap-through and auxetic mechanical metamaterials.",
    ),
    MaterialRecord(
        material_id="TPU_95A",
        category="mechanical",
        name="Thermoplastic Polyurethane (Shore 95A)",
        formula="TPU",
        citation="Bordiga et al., Nat. Mater. 23, 1486 (2024)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 1210.0,
            "E_gpa": 0.045,
            "nu": 0.46,
            "yield_mpa": 12.0,
            "loss_factor": 0.14,
            "c_long_m_s": 1350.0,
            "c_shear_m_s": 115.0,
        },
        notes="Compliant viscoelastic elastomer for large-strain snap-through & vibration isolation.",
    ),
    MaterialRecord(
        material_id="Epoxy_structural",
        category="mechanical",
        name="Structural Epoxy Resin",
        formula="DGEBA-epoxy",
        citation="Rokhlin & Wang, J. Acoust. Soc. Am. 112, 822 (2002)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 1220.0,
            "E_gpa": 3.60,
            "nu": 0.36,
            "yield_mpa": 65.0,
            "loss_factor": 0.030,
            "c_long_m_s": 2650.0,
            "c_shear_m_s": 1180.0,
        },
        notes="Low-impedance polymer matrix and structural adhesive bondline.",
    ),
    MaterialRecord(
        material_id="Silicone_elastomer",
        category="mechanical",
        name="Silicone Elastomer",
        formula="PDMS",
        citation="Hussein et al., Appl. Mech. Rev. 66, 040802 (2014)",
        properties={
            "model": "isotropic_elastic_solid",
            "density_kg_m3": 1080.0,
            "E_gpa": 0.008,
            "nu": 0.48,
            "yield_mpa": 4.5,
            "loss_factor": 0.12,
            "c_long_m_s": 1050.0,
            "c_shear_m_s": 50.0,
        },
        notes="Ultra-soft low-shear-speed elastomer for phononic bandgap & viscoelastic damping.",
    ),
)

PUBLIC_MATERIAL_CATALOG: dict[str, MaterialRecord] = {
    rec.material_id: rec for rec in _RAW_MATERIALS
}


def list_public_materials(category: str | None = None) -> list[str]:
    """Return sorted material IDs in the public catalog, optionally filtered by `category`."""
    if category is None:
        return sorted(PUBLIC_MATERIAL_CATALOG.keys())
    return sorted(
        mid for mid, rec in PUBLIC_MATERIAL_CATALOG.items() if rec.category == category
    )


def get_public_material(material_id: str) -> MaterialRecord:
    """Lookup a public material record by canonical ID."""
    if material_id not in PUBLIC_MATERIAL_CATALOG:
        raise KeyError(
            f"Unknown public material {material_id!r}. Available: {sorted(PUBLIC_MATERIAL_CATALOG.keys())}"
        )
    return PUBLIC_MATERIAL_CATALOG[material_id]


def export_public_materials_json(
    material_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export a solver-facing `public_materials.json` payload with exact literature constants.

    Exposed directly to solvers in Track A (`whitebox_multifidelity`) so zero hidden
    material-coefficient asymmetry exists between the solver workspace and `verify.py`.
    """
    selected = (
        list(PUBLIC_MATERIAL_CATALOG.keys())
        if material_ids is None
        else list(dict.fromkeys(str(m) for m in material_ids))
    )
    materials_map: dict[str, Any] = {}
    citations: list[str] = []
    for mid in selected:
        rec = get_public_material(mid)
        materials_map[mid] = rec.to_dict()
        if rec.citation and rec.citation not in citations:
            citations.append(rec.citation)

    return {
        "catalog_version": CATALOG_VERSION,
        "dispersion_conventions": dict(DISPERSION_CONVENTIONS),
        "material_ids": selected,
        "citations": citations,
        "materials": materials_map,
    }


def render_public_materials_python_literal(
    material_ids: Sequence[str] | None = None,
    *,
    var_name: str = "PUBLIC_MATERIALS",
) -> str:
    """Render an AST-safe pure-Python literal containing the exact same material constants.

    Designed for direct embedding inside standalone `verify.py` and `low_fidelity_baseline.py`
    files (`G1`-compliant, zero `metron` imports) while remaining bit-for-bit numerically
    identical to `export_public_materials_json(material_ids)["materials"]`.
    """
    if not var_name.isidentifier():
        raise ValueError(f"Invalid Python identifier for var_name: {var_name!r}")
    payload = export_public_materials_json(material_ids)["materials"]
    rendered = _format_py_literal(payload, indent=0)
    return f"# Public literature material constants (catalog v{CATALOG_VERSION})\n{var_name} = {rendered}\n"


def _format_py_literal(obj: Any, indent: int = 0) -> str:
    pad = " " * indent
    next_pad = " " * (indent + 2)
    if obj is None:
        return "None"
    if isinstance(obj, bool):
        return "True" if obj else "False"
    if isinstance(obj, (int, float)):
        return repr(obj)
    if isinstance(obj, str):
        return repr(obj)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(isinstance(x, (int, float, str, bool, type(None))) for x in obj) and len(obj) <= 6:
            return "[" + ", ".join(_format_py_literal(x, 0) for x in obj) + "]"
        items = ",\n".join(f"{next_pad}{_format_py_literal(x, indent + 2)}" for x in obj)
        return f"[\n{items},\n{pad}]"
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines = []
        for k in sorted(obj.keys()):
            lines.append(f"{next_pad}{repr(k)}: {_format_py_literal(obj[k], indent + 2)}")
        return "{\n" + ",\n".join(lines) + f",\n{pad}}}"
    return repr(obj)


def _eval_drude_lorentz_block(
    block: dict[str, Any],
    lam_arr: np.ndarray,
    *,
    fs_factor: float = 1.0,
) -> np.ndarray:
    e_ev = 1.239841984 / np.maximum(lam_arr, 1e-6)
    e_inf = float(block.get("eps_inf", 1.0))
    wp = float(block.get("wp_ev", 0.0))
    gam = float(block.get("gamma_ev", 0.1)) * float(fs_factor)
    eps = np.full_like(lam_arr, complex(e_inf, 0.0), dtype=np.complex128)
    if wp > 0.0:
        eps = eps - (wp * wp) / (e_ev * e_ev + 1j * gam * e_ev)
    for osc in block.get("lorentz_oscillators", ()):
        f_j = float(osc["f"])
        w0 = float(osc["w0_ev"])
        g_j = float(osc["g_ev"])
        eps = eps + (f_j * w0 * w0) / (w0 * w0 - e_ev * e_ev - 1j * g_j * e_ev)
    for ir in block.get("ir_oscillators", ()):
        s_ir = float(ir["s"])
        l0 = float(ir["lam_um"])
        g0 = float(ir["gamma_um"])
        w = 1.0 / np.maximum(lam_arr, 1e-6)
        w0 = 1.0 / l0
        gam_ir = g0 / (l0 * l0)
        eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
    return eps


def fuchs_sondheimer_factor(material_id: str, thickness_nm: float | None, *, enabled: bool = True) -> float:
    """Compute Fuchs-Sondheimer ultrathin-film scattering factor for metals/TCOs."""
    if not enabled or thickness_nm is None:
        return 1.0
    rec = get_public_material(material_id)
    props = rec.properties
    if props.get("model") != "drude_lorentz_metal":
        return 1.0
    mfp = float(props.get("mfp_nm", 0.0))
    p_spec = float(props.get("p_spec", 0.2))
    if mfp <= 0.0:
        return 1.0
    d_eff = max(float(thickness_nm), 1.5)
    return 1.0 + 0.375 * (1.0 - p_spec) * (mfp / d_eff) + 0.18 * (mfp / d_eff) ** 1.25


def eval_optical_permittivity(
    material_id: str,
    lam_um: np.ndarray | Sequence[float] | float,
    *,
    temp_c: float = 25.0,
    ec_state: str = "bleached",
    phase_state: str = "amorphous",
    thickness_nm: float | None = None,
    use_fuchs_sondheimer: bool = True,
    lossless_dielectric: bool = False,
) -> np.ndarray:
    """Evaluate causal complex relative permittivity `eps(lam_um)` (`Im(eps) >= 0`)."""
    lam_arr = np.atleast_1d(np.asarray(lam_um, dtype=np.float64))
    rec = get_public_material(material_id)
    props = rec.properties
    model = props.get("model", "")

    if model == "drude_lorentz_metal":
        fs = fuchs_sondheimer_factor(material_id, thickness_nm, enabled=use_fuchs_sondheimer)
        return _eval_drude_lorentz_block(props, lam_arr, fs_factor=fs)

    if model == "sellmeier_phonon_dielectric":
        e_inf = float(props["eps_inf"])
        uv_s = float(props["uv_s"])
        uv_l = float(props["uv_lam_um"])
        lam2 = lam_arr * lam_arr
        n_real_sq = e_inf + uv_s / np.maximum(lam2 - uv_l * uv_l, 0.025)
        if lossless_dielectric:
            return n_real_sq.astype(np.complex128)
        k_bg = float(props.get("k_bg", 1.0e-4))
        eps = (n_real_sq + 1j * k_bg).astype(np.complex128)
        # Optional semiconductor interband absorption below bandgap (Si, Ge)
        if "interband_edge_um" in props:
            edge = float(props["interband_edge_um"])
            k_vis = float(props.get("interband_k_vis", 0.5))
            # Smooth causal absorption edge for lambda < edge
            x = np.clip((edge - lam_arr) / (0.25 * edge), -20.0, 20.0)
            k_ib = k_vis / (1.0 + np.exp(-x))
            n_r = np.sqrt(np.maximum(n_real_sq, 1.0))
            eps = eps + 1j * (2.0 * n_r * k_ib)
        for ir in props.get("ir_oscillators", ()):
            s_ir = float(ir["s"])
            l0 = float(ir["lam_um"])
            g0 = float(ir["gamma_um"])
            w = 1.0 / np.maximum(lam_arr, 1e-6)
            w0 = 1.0 / l0
            gam_ir = g0 / (l0 * l0)
            eps = eps + (s_ir * w0 * w0) / (w0 * w0 - w * w - 1j * gam_ir * w)
        return eps

    if model == "thermochromic_mott":
        tc = float(props["transition_temp_c"])
        wc = max(float(props["transition_width_c"]), 0.25)
        arg = max(-40.0, min(40.0, -(float(temp_c) - tc) / wc))
        f_m = 1.0 / (1.0 + math.exp(arg))
        eps_cold = _eval_drude_lorentz_block(props["cold_state"], lam_arr)
        eps_hot = _eval_drude_lorentz_block(props["hot_state"], lam_arr)
        if f_m <= 1e-6:
            return eps_cold
        if f_m >= 1.0 - 1e-6:
            return eps_hot
        # Symmetric 3D Bruggeman effective-medium mixing across the Mott transition
        # Solve: (1-f)*(e_c - e_eff)/(e_c + 2*e_eff) + f*(e_h - e_eff)/(e_h + 2*e_eff) = 0
        b = (2.0 - 3.0 * f_m) * eps_cold + (3.0 * f_m - 1.0) * eps_hot
        disc = np.sqrt(b * b + 8.0 * eps_cold * eps_hot)
        # Choose passive physical branch (Im(eps_eff) >= 0; tie-break lossless real limit via linear mean)
        cand1 = 0.25 * (b + disc)
        cand2 = 0.25 * (b - disc)
        both_real = (np.abs(np.imag(cand1)) < 1e-12) & (np.abs(np.imag(cand2)) < 1e-12)
        lin_mix = (1.0 - f_m) * eps_cold + f_m * eps_hot
        real_pick = np.where(np.abs(cand1 - lin_mix) <= np.abs(cand2 - lin_mix), cand1, cand2)
        lossy_pick = np.where(np.imag(cand1) >= np.imag(cand2), cand1, cand2)
        return np.where(both_real, real_pick, lossy_pick)

    if model == "phase_change_dual":
        key = "crystalline_state" if str(phase_state).lower().startswith("cryst") else "amorphous_state"
        return _eval_drude_lorentz_block(props[key], lam_arr)

    if model == "electrochromic_states":
        states = props["states"]
        if ec_state not in states:
            raise KeyError(
                f"Unknown electrochromic state {ec_state!r} for {material_id}. "
                f"Available: {sorted(states.keys())}"
            )
        return _eval_drude_lorentz_block(states[ec_state], lam_arr)

    if model == "rf_dielectric_spacer":
        er = float(props["eps_r_real"])
        td = float(props["tan_delta"])
        return np.full_like(lam_arr, complex(er, er * td), dtype=np.complex128)

    raise ValueError(f"Material {material_id!r} (model={model!r}) is not an optical/RF dielectric model")


__all__ = [
    "CATALOG_VERSION",
    "DISPERSION_CONVENTIONS",
    "PUBLIC_MATERIAL_CATALOG",
    "MaterialRecord",
    "eval_optical_permittivity",
    "export_public_materials_json",
    "fuchs_sondheimer_factor",
    "get_public_material",
    "list_public_materials",
    "render_public_materials_python_literal",
]
