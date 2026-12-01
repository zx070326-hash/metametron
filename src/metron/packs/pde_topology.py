"""Physical PDE & Continuum Topology Optimization Pack (`metron.packs.pde_topology`).

Provides:
  1. Literature-cited engineering alloy, ceramic, and coolant-fluid property tables
     (`AlSi10Mg`, `Cu_OFHC`, `Ti6Al4V`, `SiC_Ceramic`, `Water_300K`, `Air_300K`,
     `Dielectric_Coolant`) with exact SI handbook units & citations.
  2. Three domain-authentic `GoldenSeed`s targeting live 2D `scikit-fem` (`skfem`)
     PDEs across thermal-fluid conjugate heat sinks, compliant mechanical topology,
     and broadband acoustic Helmholtz cavities.
  3. `PDE_TOPOLOGY_PACK: DomainContext` ready for Generator v3 Track A/B synthesis.
"""

from __future__ import annotations

import pprint
from typing import Any, Sequence

from metron.generator.golden_seeds import GoldenSeed
from metron.packs.base import DomainContext

PDE_CATALOG_VERSION = "1.0.0"

PDE_CONVENTIONS: dict[str, Any] = {
    "units": "SI base units (m, kg, s, K, Pa, W) unless explicitly suffixed (`_mm`, `_MPa`, `_GPa`, `_kPa`).",
    "darcy_forchheimer_flow": (
        "Hele-Shaw parallel-plate fluid permeability K_f = H_z^2 / 12; RAMP solid-fluid "
        "interpolation K_eff(gamma) = K_s + (K_f - K_s)*(1 - gamma)/(1 + q_K*gamma) with "
        "K_s = 1e-5 * K_f. Temperature-dependent dynamic viscosity mu(T) = mu_ref * exp(-b_visc * (T - 300) / (T - 300 + dT_ref)), "
        "with Forchheimer inertial drag kappa_eff = K_eff / (mu(T) + rho_f * c_F * sqrt(K_eff) * |u|)."
    ),
    "conjugate_thermal_pde": (
        "Coupled 2D solid-plate and fluid-channel energy conservation solved with `skfem` P1 FEM + "
        "SUPG streamline stabilization; exact global First Law energy balance Q_in == Q_out_advected "
        "and exact Darcy mass conservation Vdot_in == Vdot_out."
    ),
    "plane_stress_elasticity": (
        "2D isotropic plane-stress linear elasticity: lambda = E*nu/(1 - nu^2), mu = E/(2*(1 + nu)); "
        "SIMP stiffness interpolation E_eff(rho) = E_min + (E - E_min)*rho^p; von Mises stress "
        "sigma_vm = sqrt(s_xx^2 - s_xx*s_yy + s_yy^2 + 3*s_xy^2)."
    ),
    "acoustic_helmholtz": (
        "Time-harmonic 2D Helmholtz PDE: -div(grad(p)/rho_eff) - (omega^2 / K_eff)*p = 0 with "
        "exact sound speed c = sqrt(K/rho) and Robin/radiation port impedance conditions."
    ),
}

PDE_PUBLIC_CONSTANTS_CATALOG: dict[str, dict[str, Any]] = {
    "AlSi10Mg": {
        "material_id": "AlSi10Mg",
        "category": "solid_alloy",
        "name": "LPBF Aluminum-Silicon-Magnesium Alloy (AlSi10Mg, stress-relieved)",
        "citation": "EOS AlSi10Mg Material Data Sheet (2022); Kempen et al., Physics Procedia 39, 439 (2012)",
        "properties": {
            "model": "engineering_isotropic_solid",
            "k_W_mK": 140.0,
            "rho_kg_m3": 2670.0,
            "cp_J_kgK": 910.0,
            "E_GPa": 70.0,
            "nu": 0.33,
            "sigma_y_MPa": 240.0,
            "cte_1e6_K": 20.5,
            "min_feature_mm": 0.40,
        },
        "notes": "Lightweight LPBF additive-manufacturing alloy balancing high thermal conductivity and low mass.",
    },
    "Cu_OFHC": {
        "material_id": "Cu_OFHC",
        "category": "solid_metal",
        "name": "Oxygen-Free High-Conductivity Copper (C10100, AM annealed)",
        "citation": "ASM Handbook Vol. 2 (Properties & Selection: Nonferrous Alloys); Incropera & DeWitt Table A.1 (300 K)",
        "properties": {
            "model": "engineering_isotropic_solid",
            "k_W_mK": 391.0,
            "rho_kg_m3": 8940.0,
            "cp_J_kgK": 385.0,
            "E_GPa": 117.0,
            "nu": 0.34,
            "sigma_y_MPa": 195.0,
            "cte_1e6_K": 16.5,
            "min_feature_mm": 0.50,
        },
        "notes": "Highest thermal conductivity solid metal; penalized by 3.35x higher mass density than AlSi10Mg.",
    },
    "Ti6Al4V": {
        "material_id": "Ti6Al4V",
        "category": "solid_alloy",
        "name": "Grade 5 Titanium Alloy (Ti-6Al-4V, LPBF annealed)",
        "citation": "ASM Handbook Vol. 2; Incropera & DeWitt Table A.1 (300 K); MMPDS-14",
        "properties": {
            "model": "engineering_isotropic_solid",
            "k_W_mK": 6.7,
            "rho_kg_m3": 4430.0,
            "cp_J_kgK": 526.0,
            "E_GPa": 114.0,
            "nu": 0.34,
            "sigma_y_MPa": 880.0,
            "cte_1e6_K": 8.6,
            "min_feature_mm": 0.35,
        },
        "notes": "High-yield structural aerospace alloy with fine LPBF printability but poor thermal conductivity.",
    },
    "SiC_Ceramic": {
        "material_id": "SiC_Ceramic",
        "category": "solid_ceramic",
        "name": "Sintered Alpha-Silicon Carbide Ceramic",
        "citation": "Munro, J. Phys. Chem. Ref. Data 26, 1195-1203 (1997) (300 K reference values)",
        "properties": {
            "model": "engineering_isotropic_solid",
            "k_W_mK": 120.0,
            "rho_kg_m3": 3100.0,
            "cp_J_kgK": 715.0,
            "E_GPa": 410.0,
            "nu": 0.14,
            "sigma_y_MPa": 380.0,
            "cte_1e6_K": 4.0,
            "min_feature_mm": 0.60,
        },
        "notes": "Ultra-stiff, low-CTE, thermally conductive ceramic with coarser minimum manufacturable wall thickness.",
    },
    "Water_300K": {
        "material_id": "Water_300K",
        "category": "coolant_fluid",
        "name": "Liquid Water (300 K, 1 atm)",
        "citation": "NIST Chemistry WebBook (IAPWS-95); Incropera & DeWitt Table A.6 (300 K)",
        "properties": {
            "model": "newtonian_coolant_fluid",
            "k_W_mK": 0.613,
            "rho_kg_m3": 997.0,
            "cp_J_kgK": 4179.0,
            "mu_Pa_s": 8.55e-4,
            "Pr": 5.83,
            "c_sound_m_s": 1497.0,
            "visc_b": 2.45,
            "visc_dT_ref_K": 135.0,
            "forchheimer_cF": 0.35,
            "t_max_safe_K": 363.15,
        },
        "notes": "High heat-capacity liquid coolant with temperature-thinning viscosity (mu drops ~36% from 300 K to 330 K).",
    },
    "Air_300K": {
        "material_id": "Air_300K",
        "category": "coolant_fluid",
        "name": "Dry Air (300 K, 1 atm)",
        "citation": "Incropera & DeWitt Table A.4 (300 K); Pierce, Acoustics (2019)",
        "properties": {
            "model": "newtonian_coolant_fluid",
            "k_W_mK": 0.0263,
            "rho_kg_m3": 1.161,
            "cp_J_kgK": 1007.0,
            "mu_Pa_s": 1.846e-5,
            "Pr": 0.707,
            "c_sound_m_s": 347.2,
            "visc_b": -0.22,
            "visc_dT_ref_K": 110.4,
            "forchheimer_cF": 0.40,
            "t_max_safe_K": 420.0,
        },
        "notes": "Standard gaseous acoustic & convective medium (viscosity increases mildly with temperature).",
    },
    "Dielectric_Coolant": {
        "material_id": "Dielectric_Coolant",
        "category": "coolant_fluid",
        "name": "Engineered Fluorocarbon Electronic Dielectric Coolant (FC-770 class, 300 K)",
        "citation": "3M Fluorinert Electronic Liquid FC-770 Technical Datasheet (25-30 C properties)",
        "properties": {
            "model": "newtonian_coolant_fluid",
            "k_W_mK": 0.063,
            "rho_kg_m3": 1793.0,
            "cp_J_kgK": 1038.0,
            "mu_Pa_s": 1.36e-3,
            "Pr": 22.4,
            "c_sound_m_s": 595.0,
            "visc_b": 1.85,
            "visc_dT_ref_K": 145.0,
            "forchheimer_cF": 0.38,
            "t_max_safe_K": 358.15,
        },
        "notes": "Direct-contact electrically insulating liquid coolant for power electronics (higher Pr, lower k than water).",
    },
}


def export_pde_public_constants_json(
    material_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export solver-facing PDE material/fluid property table JSON."""
    if material_ids is None:
        selected = sorted(PDE_PUBLIC_CONSTANTS_CATALOG.keys())
    else:
        selected = []
        for mid in material_ids:
            if mid not in PDE_PUBLIC_CONSTANTS_CATALOG:
                raise KeyError(
                    f"Unknown PDE material {mid!r}. Available: {sorted(PDE_PUBLIC_CONSTANTS_CATALOG.keys())}"
                )
            if mid not in selected:
                selected.append(mid)
    return {
        "catalog_version": PDE_CATALOG_VERSION,
        "domain_id": "pde_topology",
        "conventions": dict(PDE_CONVENTIONS),
        "materials": {mid: PDE_PUBLIC_CONSTANTS_CATALOG[mid] for mid in selected},
    }


def render_pde_constants_python_literal(
    material_ids: Sequence[str] | None = None,
    *,
    var_name: str = "PUBLIC_MATERIALS",
) -> str:
    """Render pure-Python literal dict identical to `export_pde_public_constants_json(...)[`materials`]`."""
    payload = export_pde_public_constants_json(material_ids)["materials"]
    formatted = pprint.pformat(payload, width=100, sort_dicts=True)
    return f"{var_name} = {formatted}\n"


PDE_TOPOLOGY_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = (
    GoldenSeed(
        seed_id="pde_thermal_fluid_heatsink",
        origin="top_journal_paper",
        title="2D Conjugate Darcy-Forchheimer Thermal-Fluid Microchannel Heat Sink Topology",
        subdomain="pde_thermal_fluid_heatsink",
        target_engine="pde_01_thermal_fluid_heatsink",
        literature_refs=(
            "Borrvall & Petersson, Int. J. Numer. Methods Fluids 41, 77-107 (2003) (Topology Optimization of Fluids)",
            "Alexandersen & Andreasen, Fluids 5(1), 29 (2020) (Conjugate Heat Transfer Topology Optimization Review)",
            "Wang, Lazarov & Sigmund, Struct. Multidisc. Optim. 43, 767-784 (2011) (Robust Erosion-Dilation Projection)",
        ),
        raw_paper_problem=(
            "1D uniform parallel-channel microchannel heat sink sizing under uniform heat flux and "
            "constant-viscosity Poiseuille flow."
        ),
        elevation_operators=(
            "fidelity_elevation:2d_skfem_two_way_coupled_darcy_forchheimer_and_conjugate_solid_fluid_fem",
            "fidelity_elevation:coarea_interface_perimeter_fin_efficiency_and_temperature_dependent_viscosity",
            "frontier_carving:lpbf_erosion_dilation_tolerance_corners_plus_asymmetric_dual_hotspot_pareto",
        ),
        t1_fidelity_gap=(
            "Textbook 1D parallel-channel fin/Poiseuille models miss 2D Darcy-Forchheimer flow maldistribution "
            "around wavy/bifurcated fins, asymmetric thermal wake coupling between offset IC hotspots, "
            "temperature-dependent coolant viscosity, and LPBF dilation channel pinch-off corners."
        ),
        t2_taste_axes=(
            "discrete_alloy_and_coolant_catalog",
            "lpbf_minimum_mean_hydraulic_feature_width_mm",
            "solid_cold_plate_mass_budget_g",
            "erosion_dilation_pressure_drift_worst_case_corners",
        ),
        t3_tradeoff_axes=(
            "worst_case_hotspot_thermal_resistance_vs_hydraulic_pumping_power",
            "active_die_temperature_uniformity_vs_solid_cold_plate_mass",
            "fin_interface_perimeter_enhancement_vs_channel_clogging_robustness",
        ),
        concept_tags=(
            "skfem_2d_fem",
            "darcy_forchheimer_flow",
            "conjugate_heat_transfer",
            "microchannel_heatsink_topology",
            "robust_erosion_dilation",
        ),
        default_tightness=0.94,
        default_perturbation=0.05,
        recommended_public_materials=(
            "AlSi10Mg",
            "Cu_OFHC",
            "Ti6Al4V",
            "SiC_Ceramic",
            "Water_300K",
            "Dielectric_Coolant",
            "Air_300K",
        ),
    ),
    GoldenSeed(
        seed_id="pde_compliant_buckling_topology",
        origin="top_journal_paper",
        title="2D Stress-Constrained Multi-Angle Compliant Force-Inverter Topology (skfem Plane-Stress FEM)",
        subdomain="pde_mechanical_compliant_topology",
        target_engine="codex_open_world_pde_compliant_buckling",
        literature_refs=(
            "Sigmund, Mech. Struct. Mach. 25, 493-524 (1997) (Design of Compliant Mechanisms via Topology Optimization)",
            "Wang, Lazarov & Sigmund, Struct. Multidisc. Optim. 43, 767 (2011) (Robust Compliant Mechanisms)",
            "Ferrari & Sigmund, Struct. Multidisc. Optim. 59, 1401 (2019) (Buckling-Aware Topology Optimization)",
        ),
        raw_paper_problem=(
            "Lumped rigid-body/beam flexure compliant inverter maximizing single-load output displacement "
            "without von Mises stress concentration or multi-angle load robustness."
        ),
        elevation_operators=(
            "fidelity_elevation:2d_skfem_plane_stress_elasticity_with_pnorm_von_mises_stress_and_spring_ports",
            "fidelity_elevation:multi_angle_off_axis_actuation_and_erosion_hinge_thinning_corners",
            "frontier_carving:output_stroke_vs_input_stiffness_vs_peak_stress_and_mass_pareto",
        ),
        t1_fidelity_gap=(
            "Lumped Euler-Bernoulli flexure beam models miss 2D notch/hinge von Mises stress concentration, "
            "parasitic shear-locking & off-axis actuation buckling knockdown, and erosion thinning of "
            "one-node flexure hinges in continuum 2D `skfem` plane-stress FEM."
        ),
        t2_taste_axes=(
            "discrete_structural_alloy_catalog",
            "volume_fraction_and_mass_budget",
            "erosion_dilation_flexure_hinge_manufacturability",
            "off_axis_load_angle_worst_case_corners",
        ),
        t3_tradeoff_axes=(
            "inverted_output_displacement_stroke_vs_input_port_stiffness",
            "mechanical_advantage_vs_peak_pnorm_von_mises_yield_safety_factor",
            "lightweight_volume_fraction_vs_eroded_hinge_buckling_stability",
        ),
        concept_tags=(
            "skfem_2d_fem",
            "plane_stress_elasticity",
            "compliant_mechanism_topology",
            "von_mises_stress_constraint",
            "robust_erosion_dilation",
        ),
        default_tightness=0.93,
        default_perturbation=0.05,
        recommended_public_materials=(
            "AlSi10Mg",
            "Ti6Al4V",
            "Cu_OFHC",
            "SiC_Ceramic",
        ),
    ),
    GoldenSeed(
        seed_id="pde_acoustic_helmholtz_cavity",
        origin="top_journal_paper",
        title="2D Broadband Evanescent-Coupled Acoustic Helmholtz Muffler Cavity Topology (skfem FEM)",
        subdomain="pde_acoustic_helmholtz_cavity",
        target_engine="codex_open_world_pde_acoustic_helmholtz",
        literature_refs=(
            "Duhring, Jensen & Sigmund, J. Sound Vib. 317, 557-575 (2008) (Acoustic Topology Optimization)",
            "Christiansen et al., J. Acoust. Soc. Am. 137, 2523 (2015) (Broadband Acoustic Waveguide Mufflers)",
            "Pierce, Acoustics: An Introduction to Its Physical Principles and Applications (3rd ed., 2019)",
        ),
        raw_paper_problem=(
            "1D plane-wave expansion-chamber muffler transmission loss at a single target frequency."
        ),
        elevation_operators=(
            "fidelity_elevation:2d_skfem_complex_helmholtz_fem_with_robin_inlet_outlet_ports_and_evanescent_modes",
            "fidelity_elevation:thermoviscous_wall_damping_and_multi_frequency_broadband_passivity",
            "frontier_carving:broadband_transmission_loss_vs_open_flow_passage_and_tolerance_corners",
        ),
        t1_fidelity_gap=(
            "1D plane-wave transfer-matrix muffler formulas completely ignore 2D transverse higher-order "
            "evanescent mode coupling around asymmetric baffles, oblique scattering near cutoff, and "
            "cavity boundary-layer thermal/viscous detuning captured by 2D `skfem` complex Helmholtz FEM."
        ),
        t2_taste_axes=(
            "discrete_fluid_and_wall_material_catalog",
            "minimum_open_airflow_corridor_width",
            "compact_muffler_chamber_footprint",
            "baffle_machining_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "broadband_multi_frequency_transmission_loss_dB_vs_open_passage_area",
            "peak_notch_attenuation_vs_flat_band_worst_case_floor",
            "acoustic_attenuation_vs_manufacturing_detuning_robustness",
        ),
        concept_tags=(
            "skfem_2d_fem",
            "helmholtz_pde",
            "acoustic_muffler_topology",
            "evanescent_mode_coupling",
            "broadband_transmission_loss",
        ),
        default_tightness=0.93,
        default_perturbation=0.05,
        recommended_public_materials=(
            "Air_300K",
            "Water_300K",
            "AlSi10Mg",
            "SiC_Ceramic",
        ),
    ),
)

PDE_TOPOLOGY_PACK = DomainContext(
    domain_id="pde_topology",
    display_name="Physical PDE & Continuum Topology Optimization (Thermal-Fluid, Mechanics, Acoustics)",
    auditor_role="senior computational continuum-mechanics and multiphysics PDE engineer",
    synthesizer_role="computational PDE physics and topology-optimization benchmark author",
    governing_physics_hint=(
        "2D/3D continuum finite-element PDE assembly via `scikit-fem` (`skfem`) and `scipy.sparse`: "
        "two-way coupled Darcy-Forchheimer fluid flow & conjugate solid-fluid heat transfer with exact "
        "mass and First-Law energy conservation, 2D plane-stress elasticity with von Mises stress & "
        "compliant-mechanism ports, and 2D complex Helmholtz wave propagation with Robin radiation "
        "boundaries and LPBF/machining erosion-dilation tolerance corners."
    ),
    public_constants=export_pde_public_constants_json(),
    allowed_solvers=("numpy", "scipy", "skfem"),
    seeds=PDE_TOPOLOGY_GOLDEN_SEEDS,
    engine_ids=("pde_01_thermal_fluid_heatsink",),
)

__all__ = [
    "PDE_CATALOG_VERSION",
    "PDE_CONVENTIONS",
    "PDE_PUBLIC_CONSTANTS_CATALOG",
    "PDE_TOPOLOGY_GOLDEN_SEEDS",
    "PDE_TOPOLOGY_PACK",
    "export_pde_public_constants_json",
    "render_pde_constants_python_literal",
]
