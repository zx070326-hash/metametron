"""Pre-Injected Human Scientist & Top-Journal Paper Golden Seeds (`golden_seeds.py`).

Grounds the open-world metamaterial generator in real published papers and human
scientist challenges while systematically elevating raw paper problems (which frontier
LLMs can otherwise solve via textbook approximations) into genuinely hard, RSI-aligned
metamaterial discovery challenges via:
  1. Fidelity Elevation (upgrading 1D/linear/lossless/isothermal models to coupled full physics)
  2. Cross-Mechanism Fusion (combining competing regimes across papers)
  3. Frontier Witness Carving (tight smooth Pareto targeting around strong multi-basin witnesses)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metron.generator.schema import ConceptPrimitive


@dataclass(frozen=True)
class GoldenSeed:
    """Real human-scientist or top-journal paper seed elevated for frontier benchmark synthesis."""

    seed_id: str
    origin: str  # "human_scientist" | "human_scientist_direct" | "top_journal_paper" | "cross_paper_fusion"
    title: str
    subdomain: str
    target_engine: str
    literature_refs: tuple[str, ...]
    raw_paper_problem: str
    elevation_operators: tuple[str, ...]
    t1_fidelity_gap: str
    t2_taste_axes: tuple[str, ...]
    t3_tradeoff_axes: tuple[str, ...]
    concept_tags: tuple[str, ...] = ()
    default_tightness: float = 0.94
    default_perturbation: float = 0.05
    human_ideal_spec: dict[str, Any] = field(default_factory=dict)
    recommended_public_materials: tuple[str, ...] = ()
    civilian_framing: dict[str, Any] = field(default_factory=dict)

    def with_civilian_framing(self) -> GoldenSeed:
        """Return a civilian-scientific framed copy preserving all exact physical specs."""
        if not self.civilian_framing:
            return self
        cf = self.civilian_framing
        return GoldenSeed(
            seed_id=self.seed_id,
            origin=self.origin,
            title=str(cf.get("title", self.title)),
            subdomain=str(cf.get("subdomain", self.subdomain)),
            target_engine=self.target_engine,
            literature_refs=tuple(str(x) for x in cf.get("literature_refs", self.literature_refs)),
            raw_paper_problem=str(cf.get("raw_paper_problem", self.raw_paper_problem)),
            elevation_operators=tuple(str(x) for x in cf.get("elevation_operators", self.elevation_operators)),
            t1_fidelity_gap=str(cf.get("t1_fidelity_gap", self.t1_fidelity_gap)),
            t2_taste_axes=tuple(str(x) for x in cf.get("t2_taste_axes", self.t2_taste_axes)),
            t3_tradeoff_axes=tuple(str(x) for x in cf.get("t3_tradeoff_axes", self.t3_tradeoff_axes)),
            concept_tags=tuple(str(x) for x in cf.get("concept_tags", self.concept_tags)),
            default_tightness=self.default_tightness,
            default_perturbation=self.default_perturbation,
            human_ideal_spec=dict(cf.get("human_ideal_spec", self.human_ideal_spec)),
            recommended_public_materials=self.recommended_public_materials,
            civilian_framing={},
        )

    def to_concept_primitive(self) -> ConceptPrimitive:
        return ConceptPrimitive(
            concept_id=self.seed_id,
            subdomain=self.subdomain,
            name=self.title,
            physics_principles=(self.t1_fidelity_gap,),
            competing_objectives=self.t3_tradeoff_axes,
            fabrication_realities=self.t2_taste_axes,
            literature_ref="; ".join(self.literature_refs),
            tags=self.concept_tags,
            notes=f"origin={self.origin}; elevation={', '.join(self.elevation_operators)}",
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seed_id": self.seed_id,
            "origin": self.origin,
            "title": self.title,
            "subdomain": self.subdomain,
            "target_engine": self.target_engine,
            "literature_refs": list(self.literature_refs),
            "raw_paper_problem": self.raw_paper_problem,
            "elevation_operators": list(self.elevation_operators),
            "t1_fidelity_gap": self.t1_fidelity_gap,
            "t2_taste_axes": list(self.t2_taste_axes),
            "t3_tradeoff_axes": list(self.t3_tradeoff_axes),
            "concept_tags": list(self.concept_tags),
            "default_tightness": self.default_tightness,
            "default_perturbation": self.default_perturbation,
        }
        if self.human_ideal_spec:
            payload["human_ideal_spec"] = self.human_ideal_spec
        if self.recommended_public_materials:
            payload["recommended_public_materials"] = list(self.recommended_public_materials)
        if self.civilian_framing:
            payload["civilian_framing"] = self.civilian_framing
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenSeed:
        return cls(
            seed_id=str(data["seed_id"]),
            origin=str(data.get("origin", "top_journal_paper")),
            title=str(data["title"]),
            subdomain=str(data["subdomain"]),
            target_engine=str(data["target_engine"]),
            literature_refs=tuple(str(x) for x in data.get("literature_refs", ())),
            raw_paper_problem=str(data.get("raw_paper_problem", "")),
            elevation_operators=tuple(str(x) for x in data.get("elevation_operators", ())),
            t1_fidelity_gap=str(data.get("t1_fidelity_gap", "")),
            t2_taste_axes=tuple(str(x) for x in data.get("t2_taste_axes", ())),
            t3_tradeoff_axes=tuple(str(x) for x in data.get("t3_tradeoff_axes", ())),
            concept_tags=tuple(str(x) for x in data.get("concept_tags", ())),
            default_tightness=float(data.get("default_tightness", 0.94)),
            default_perturbation=float(data.get("default_perturbation", 0.05)),
            human_ideal_spec=dict(data.get("human_ideal_spec", {})),
            recommended_public_materials=tuple(
                str(x) for x in data.get("recommended_public_materials", ())
            ),
            civilian_framing=dict(data.get("civilian_framing", {})),
        )


DEFAULT_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = (
    GoldenSeed(
        seed_id="gs_human_multiband_photonic_emc",
        origin="human_scientist",
        title="Ultra-Broadband 4-Regime Photonic-Thermal-RF Electromagnetic Metasurface",
        subdomain="multiphysics_photonic_emc",
        target_engine="multiband_photonic_thermal_rf_metasurface",
        literature_refs=(
            "Human Scientist Grand Challenge: 4-Band Visible+Solar+LWIR+RF Selective Metasurface",
            "Raman et al., Nature 515, 540-544 (2014); Fan & Li, Nature Photonics 16, 182-190 (2022)",
            "Fuchs (1938) & Sondheimer (1952) Thin-Metal Electron Surface-Scattering Conductivity",
        ),
        raw_paper_problem=(
            "Single-regime radiative cooling or standalone visible structural color stack "
            "using bulk ideal metal constants."
        ),
        elevation_operators=(
            "fidelity_elevation:fuchs_sondheimer_ultrathin_metal_scattering",
            "cross_mechanism_fusion:visible_color_plus_solar_plus_lwir_plus_rf_shielding",
            "frontier_carving:worst_case_deposition_and_oblique_angle_corners",
        ),
        t1_fidelity_gap=(
            "Bulk Drude metal optical/RF constants severely mispredict ultrathin (<30 nm) "
            "Ag/Al/TiN films where Fuchs-Sondheimer electron boundary scattering increases "
            "damping gamma_eff and sheet resistance while coupling visible transmittance to RF SE."
        ),
        t2_taste_axes=(
            "discrete_lab_stock_material_catalog",
            "total_stack_thickness_budget",
            "minimum_sputterable_film_thickness_nm",
            "deposition_drift_worst_case_corners",
        ),
        t3_tradeoff_axes=(
            "visible_angular_color_fidelity_vs_solar_reflectance",
            "lwir_hemispherical_emissivity_vs_rf_emi_shielding_dB",
            "optical_performance_vs_stack_parsimony",
        ),
        concept_tags=(
            "fuchs_sondheimer_thin_metal",
            "multiband_photonic_rf",
            "radiative_cooling",
            "structural_color_ciede",
        ),
        default_tightness=0.95,
        default_perturbation=0.05,
    ),
    GoldenSeed(
        seed_id="gs_paper_photothermal_rcwa_metagrating",
        origin="cross_paper_fusion",
        title="Self-Consistent Photothermal-Detuned Full-Wave Diffractive Metagrating",
        subdomain="photonic_diffractive",
        target_engine="photothermal_diffractive_metagrating",
        literature_refs=(
            "Li, J. Opt. Soc. Am. A 13, 1870-1876 (1996) (Fourier Modal TM Inverse Rule)",
            "Fan et al., J. Opt. Soc. Am. A 20, 569 (2003) (Guided-Mode Resonances)",
            "Refractory Photothermal Solar-Thermophotovoltaic Metasurfaces (Nat. Photonics / Adv. Mater. 2024-2025)",
        ),
        raw_paper_problem=(
            "Isothermal 1D lossless grating diffraction optimization at normal incidence."
        ),
        elevation_operators=(
            "fidelity_elevation:self_consistent_photothermal_dn_dT_and_CTE_fixed_point",
            "fidelity_elevation:debye_waller_interface_roughness_scattering",
            "cross_mechanism_fusion:discrete_refractory_plasmonic_plus_dual_ridge_rcwa",
        ),
        t1_fidelity_gap=(
            "Isothermal textbook RCWA misses high-flux photothermal fixed-point detuning "
            "(absorbed power heats stack -> shifts refractive index dn/dT and layer thickness via CTE) "
            "and interfacial Debye-Waller roughness scattering across oblique TE/TM modes."
        ),
        t2_taste_axes=(
            "lithographic_min_cd_um",
            "max_ridge_aspect_ratio",
            "refractory_material_pair_catalog",
            "cd_and_etch_depth_corners",
        ),
        t3_tradeoff_axes=(
            "hot_state_bandA_absorption_vs_bandB_specular_reflection",
            "polarization_invariance_vs_diffraction_suppression",
            "thermal_drift_stability_vs_peak_selectivity",
        ),
        concept_tags=(
            "rcwa_fourier_modal",
            "photothermal_fixed_point",
            "debye_waller_roughness",
            "guided_mode_resonance",
        ),
        default_tightness=0.96,
        default_perturbation=0.05,
    ),
    GoldenSeed(
        seed_id="gs_paper_viscoelastic_oblique_psv",
        origin="top_journal_paper",
        title="Viscoelastic Bondline-Damped Oblique Coupled P-SV Elastodynamic Metamaterial",
        subdomain="elastodynamic_phononic",
        target_engine="viscoelastic_psv_metamaterial",
        literature_refs=(
            "Brekhovskikh & Godin, Acoustics of Layered Media I (1990)",
            "Rokhlin & Wang, J. Acoust. Soc. Am. 112, 822-834 (2002)",
            "Viscoelastic Load-Bearing Elastic Wave Metamaterials (Nat. Mater. / Adv. Mater. 2024-2025)",
        ),
        raw_paper_problem=(
            "Lossless normal-incidence 1D Bragg acoustic phononic crystal stopband."
        ),
        elevation_operators=(
            "fidelity_elevation:causal_zener_viscoelastic_dispersion_and_compliant_bondlines",
            "fidelity_elevation:supercritical_oblique_psv_mode_conversion_4x4_smatrix",
            "frontier_carving:global_discrete_continuous_minlp_pareto_frontier",
        ),
        t1_fidelity_gap=(
            "Lossless rigid-interface elastic P-SV models neglect frequency-dependent Zener "
            "viscoelastic shear damping and compliant finite-thickness adhesive bondline shear-lag, "
            "which strongly shift super-critical oblique P->SV conversion peaks and attenuate passbands."
        ),
        t2_taste_axes=(
            "discrete_lab_solid_catalog_min_distinct",
            "bondline_thickness_manufacturability",
            "density_and_static_shear_axial_modulus_floors",
            "ply_thickness_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "omnidirectional_psv_stopband_vs_mode_preserving_passband",
            "oblique_sv_leakage_suppression_vs_lightweight_density",
            "viscoelastic_damping_vs_passband_transparency",
        ),
        concept_tags=(
            "coupled_psv_elastodynamics",
            "viscoelastic_bondline_shear_lag",
            "supercritical_oblique_incidence",
            "discrete_catalog_minlp",
        ),
        default_tightness=0.96,
        default_perturbation=0.05,
    ),
    GoldenSeed(
        seed_id="gs_paper_3d_architected_truss_buckling",
        origin="cross_paper_fusion",
        title="3D Periodic Multi-Scale Architected Lattice Near Hashin-Shtrikman Bound Under Multi-Axial Buckling",
        subdomain="mechanical_architected_3d",
        target_engine="architected_3d_truss_buckling_metamaterial",
        literature_refs=(
            "Bastek et al., PNAS 119(1), e2111505119 (2022) (3D Truss Homogenization)",
            "Fernandes et al., Nature Materials 20, 237-241 (2021) (Sponge Lattice Buckling)",
            "Scale-Rich Network Metamaterials (Nature 2026)",
        ),
        raw_paper_problem=(
            "Idealized pin-jointed 3D truss homogenization maximizing elastic stiffness alone."
        ),
        elevation_operators=(
            "fidelity_elevation:3d_periodic_6dof_timoshenko_frame_and_geometric_stiffness_buckling",
            "fidelity_elevation:finite_nodal_junction_overlap_volume_and_fillet_stress_concentration",
            "cross_mechanism_fusion:hs_bulk_stiffness_plus_multiaxial_buckling_plus_am_printability",
        ),
        t1_fidelity_gap=(
            "Pin-jointed truss models ignore 3D Timoshenko beam bending/shear coupling, "
            "finite-radius nodal overlap volume correction, and multi-axial geometric-stiffness "
            "buckling eigenvalues with fillet stress concentration knockdown."
        ),
        t2_taste_axes=(
            "am_min_strut_radius_and_aspect_ratio",
            "max_overhang_angle_printability",
            "relative_density_lightweight_cap",
            "lpbf_strut_erosion_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "hashin_shtrikman_bulk_efficiency_vs_multiaxial_buckling_strength",
            "zener_elastic_isotropy_vs_relative_density",
            "stiffness_vs_notch_yield_safety",
        ),
        concept_tags=(
            "3d_periodic_homogenization",
            "timoshenko_3d_frame",
            "multiaxial_buckling_eigenvalue",
            "nodal_overlap_knockdown",
        ),
        default_tightness=0.95,
        default_perturbation=0.06,
    ),
    GoldenSeed(
        seed_id="gs_paper_bistable_multimode_snapthrough",
        origin="cross_paper_fusion",
        title="Dual-Mode Bifurcation-Hardened Viscoelastic Bistable Snap-Through Metamaterial",
        subdomain="mechanical_nonlinear",
        target_engine="bistable_multimode_snapthrough_metamaterial",
        literature_refs=(
            "Shan et al., Adv. Mater. 27, 4296-4301 (2015) (Multistable Architected Materials)",
            "Bordiga et al., Nature Materials 23, 1486-1494 (2024) (DifFlex Nonlinear Metamaterials)",
            "Qiu, Lang & Slocum, J. Microelectromech. Syst. 13, 137-146 (2004)",
        ),
        raw_paper_problem=(
            "Single-mode cosine curved beam bistability without asymmetric bifurcation or cyclic fatigue limits."
        ),
        elevation_operators=(
            "fidelity_elevation:corotational_nonlinear_fem_with_dual_mode_imperfection_audit",
            "fidelity_elevation:nonlinear_stress_relaxation_hysteresis_and_reset_force",
            "frontier_carving:tight_bistable_manifold_pinch",
        ),
        t1_fidelity_gap=(
            "Linear Euler-Bernoulli beam analysis predicts zero snap-through bistability; "
            "single-mode analytical curved-beam approximations miss Mode-2 anti-symmetric pitchfork "
            "collapse, Mode-3 localized snap-buckling, and finite-strain fillet peak strain."
        ),
        t2_taste_axes=(
            "am_minimum_ligament_thickness",
            "reusable_elastic_yield_margin",
            "compact_mass_budget",
            "am_dimensional_drift_corners",
        ),
        t3_tradeoff_axes=(
            "specific_peak_snap_force_vs_energy_trapping_ratio",
            "deep_bistability_vs_dual_mode_asymmetric_defect_survival",
            "energy_absorption_vs_elastic_reusability",
        ),
        concept_tags=(
            "corotational_nonlinear_fem",
            "dual_mode_bifurcation_audit",
            "bistable_snap_through",
            "viscoelastic_hysteresis",
        ),
        default_tightness=0.96,
        default_perturbation=0.05,
    ),
    GoldenSeed(
        seed_id="gs_paper_grazing_flow_multimode_acoustic",
        origin="top_journal_paper",
        title="Grazing-Flow Multi-Mode Coupled Subwavelength Ventilated Acoustic Metasurface",
        subdomain="acoustic_aero_metasurface",
        target_engine="grazing_flow_multimode_acoustic_metasurface",
        literature_refs=(
            "Ghaffarivardavagh et al., Phys. Rev. B 99, 024302 (2019)",
            "Howe (1979) & Cummings (1986) Grazing-Flow Orifice Acoustic Impedance",
            "Broadband Ventilated Aero-Acoustic Liners (Nat. Commun. / Sci. Adv. 2024-2025)",
        ),
        raw_paper_problem=(
            "Quiescent 1D parallel-admittance ventilated acoustic absorber with single-mode approximation."
        ),
        elevation_operators=(
            "fidelity_elevation:multimode_transverse_evanescent_waveguide_coupling",
            "fidelity_elevation:howe_cummings_grazing_flow_nonlinear_impedance_shift",
            "frontier_carving:dual_mach_regime_plus_openness_and_pressure_drop_pareto",
        ),
        t1_fidelity_gap=(
            "Quiescent 1D parallel-admittance acoustic formulas ignore higher-order evanescent "
            "inter-resonator mutual radiation impedance and grazing-flow (M=0.12) shear-layer "
            "orifice resistance/reactance shifts that detune narrowband subwavelength resonances."
        ),
        t2_taste_axes=(
            "minimum_cnc_or_sla_pore_and_wall_gauge",
            "ultra_subwavelength_liner_depth_cap",
            "minimum_airflow_open_area_and_pressure_drop_cap",
            "machining_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "dual_mach_broadband_absorption_vs_transmission_loss",
            "acoustic_attenuation_vs_open_ventilation_area",
            "subwavelength_depth_vs_coiled_volume_packing",
        ),
        concept_tags=(
            "grazing_flow_aeroacoustics",
            "multimode_evanescent_coupling",
            "maa_stinson_thermoviscous",
            "ventilated_subwavelength_metasurface",
        ),
        default_tightness=0.95,
        default_perturbation=0.05,
    ),
)

# =============================================================================
# Six Direct Human-Scientist Frontier Grand Challenges (`origin="human_scientist_direct"`)
# Preserves every wavelength, temperature (25 C), angle, laser (1.06/10.6 um),
# radar (2-18 GHz), electrochromic, and structural parsimony target faithfully.
# =============================================================================

HUMAN_SCIENTIST_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = (
    GoldenSeed(
        seed_id="human_mil_01",
        origin="human_scientist_direct",
        title=(
            "Multispectral Adaptive Military Camouflage Metasurface: "
            "3-Color Electrochromic Visible + 1.06/10.6 um Laser + Thermochromic IR + 2-18 GHz Radar"
        ),
        subdomain="multispectral_camouflage",
        target_engine="codex_open_world_human_mil_01",
        literature_refs=(
            "Human Scientist Grand Challenge #1 (Military Camo #1: Visible Electrochromic + Laser + Thermochromic IR + Radar)",
            "Xu et al., Adv. Mater. 32, 1906745 (2020) (Electrochromic Adaptive Camouflage)",
            "Tang et al., Science 374, 1504 (2021) (W-doped VO2 Thermochromic Emissivity)",
            "Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000) (Ultimate Thickness-Bandwidth Radar Bound)",
        ),
        raw_paper_problem=(
            "Visible (0.38-0.76 um) electrochromic 3-color switching (woodland / snow / desert) + "
            "1.06 um and 10.6 um laser absorption > 0.9 + "
            "3-5 um and 8-14 um thermochromic emissivity (RT > 0.8, HT < 0.4) + "
            "5-8 um non-atmospheric dissipation emissivity always > 0.8 (RT and HT) + "
            "2-18 GHz radar high absorption / low observability + structural parsimony."
        ),
        elevation_operators=(
            "public_materials_grounding:PANI_WO3_electrochromic_plus_VO2_WVO2_thermochromic_plus_Jaumann_FSS_radar",
            "fidelity_elevation:coupled_optical_TMM_Fuchs_Sondheimer_Bruggeman_Mott_and_microwave_transmission_line",
            "witness_first_calibration:record_explicit_human_ideal_target_gap_where_physical_bounds_bind",
        ),
        t1_fidelity_gap=(
            "Uncoupled single-band bulk optical and ideal Salisbury radar proxies miss Fuchs-Sondheimer "
            "ultrathin metal sheet-resistance coupling, electrochromic polaron NIR/IR crosstalk, "
            "VO2 Bruggeman Mott transition dispersion, and Rozanov 2-18 GHz radar thickness-bandwidth limits."
        ),
        t2_taste_axes=(
            "structural_parsimony_layer_count_and_total_thickness",
            "public_literature_material_catalog_only",
            "minimum_manufacturable_film_and_spacer_thickness",
            "fabrication_tolerance_worst_case_corners",
        ),
        t3_tradeoff_axes=(
            "visible_3color_electrochromic_gamut_vs_1.06um_and_10.6um_laser_absorption",
            "rt_vs_ht_thermochromic_ir_contrast_3_5um_8_14um_vs_5_8um_heat_dissipation",
            "2_18GHz_radar_absorption_bandwidth_vs_parsimonious_total_thickness",
        ),
        concept_tags=(
            "human_scientist_direct",
            "military_camo_1",
            "electrochromic_3color_woodland_snow_desert",
            "laser_1.06um_10.6um_absorption",
            "thermochromic_ir_camouflage",
            "non_atmospheric_5_8um_cooling",
            "radar_2_18ghz_absorption",
            "structural_parsimony",
        ),
        default_tightness=0.92,
        default_perturbation=0.05,
        human_ideal_spec={
            "visible_band_um": [0.38, 0.76],
            "visible_mode": "electrochromic_3color_switching",
            "visible_colors": ["woodland", "snow", "desert"],
            "laser_wavelengths_um": [1.06, 10.6],
            "laser_absorption_min": 0.90,
            "ir_atmospheric_bands_um": [[3.0, 5.0], [8.0, 14.0]],
            "ir_rt_emissivity_min": 0.80,
            "ir_ht_emissivity_max": 0.40,
            "ir_non_atmospheric_band_um": [5.0, 8.0],
            "ir_5_8um_always_emissivity_min": 0.80,
            "radar_band_ghz": [2.0, 18.0],
            "radar_target": "high_absorption_low_observability",
            "parsimony": "minimal_layers_and_thickness",
        },
        recommended_public_materials=(
            "PANI",
            "WO3",
            "VO2",
            "W_VO2",
            "SiO2",
            "Si3N4",
            "ZnS",
            "Ge",
            "TiO2",
            "Cr",
            "Ag",
            "ITO",
            "ITO_sheet",
            "NiCr_sheet",
            "Rohacell_foam",
            "FR4_epoxy",
        ),
        civilian_framing={
            "title": (
                "Multispectral Adaptive Chromatic, Thermal-IR & 2-18 GHz Microwave EMI Metasurface: "
                "3-State Electrochromic Visible + 1.06/10.6 um Laser Safety + Thermochromic IR + Microwave Absorber"
            ),
            "subdomain": "multispectral_photonic_thermal_emc",
            "literature_refs": [
                "Human Scientist Grand Challenge #1 (Multispectral Electrochromic + Laser-Safety + Thermochromic IR + 2-18 GHz EMI Absorber)",
                "Xu et al., Adv. Mater. 32, 1906745 (2020) (Electrochromic Adaptive Optical Surfaces)",
                "Tang et al., Science 374, 1504 (2021) (W-doped VO2 Thermochromic Emissivity)",
                "Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000) (Ultimate Thickness-Bandwidth Microwave Absorber Bound)",
            ],
            "raw_paper_problem": (
                "Visible (0.38-0.76 um) electrochromic 3-color chromatic switching (forest-green / bright-white / warm-ochre) + "
                "1.06 um (Nd:YAG) and 10.6 um (CO2) industrial laser-safety absorption > 0.9 + "
                "3-5 um and 8-14 um thermochromic emissivity (RT > 0.8, HT < 0.4) for thermal management + "
                "5-8 um non-atmospheric dissipation emissivity always > 0.8 (RT and HT) + "
                "2-18 GHz microwave EMI/EMC broadband absorption + structural parsimony."
            ),
            "elevation_operators": [
                "public_materials_grounding:PANI_WO3_electrochromic_plus_VO2_WVO2_thermochromic_plus_Jaumann_FSS_microwave_emc",
                "fidelity_elevation:coupled_optical_TMM_Fuchs_Sondheimer_Bruggeman_Mott_and_microwave_transmission_line",
                "witness_first_calibration:record_explicit_human_ideal_target_gap_where_physical_bounds_bind",
            ],
            "t1_fidelity_gap": (
                "Uncoupled single-band bulk optical and ideal Salisbury microwave proxies miss Fuchs-Sondheimer "
                "ultrathin metal sheet-resistance coupling, electrochromic polaron NIR/IR crosstalk, "
                "VO2 Bruggeman Mott transition dispersion, and Rozanov 2-18 GHz microwave absorber thickness-bandwidth limits."
            ),
            "t3_tradeoff_axes": [
                "visible_3color_electrochromic_gamut_vs_1.06um_and_10.6um_laser_safety_absorption",
                "rt_vs_ht_thermochromic_ir_contrast_3_5um_8_14um_vs_5_8um_heat_dissipation",
                "2_18GHz_microwave_emc_absorption_bandwidth_vs_parsimonious_total_thickness",
            ],
            "concept_tags": [
                "human_scientist_direct",
                "multispectral_adaptive_surface_1",
                "electrochromic_3color_chromatic_switching",
                "laser_1.06um_10.6um_safety_absorption",
                "thermochromic_ir_thermal_regulation",
                "non_atmospheric_5_8um_cooling",
                "microwave_2_18ghz_emi_absorption",
                "structural_parsimony",
            ],
            "human_ideal_spec": {
                "visible_band_um": [0.38, 0.76],
                "visible_mode": "electrochromic_3color_switching",
                "visible_colors": ["woodland", "snow", "desert"],
                "laser_wavelengths_um": [1.06, 10.6],
                "laser_absorption_min": 0.90,
                "ir_atmospheric_bands_um": [[3.0, 5.0], [8.0, 14.0]],
                "ir_rt_emissivity_min": 0.80,
                "ir_ht_emissivity_max": 0.40,
                "ir_non_atmospheric_band_um": [5.0, 8.0],
                "ir_5_8um_always_emissivity_min": 0.80,
                "microwave_emc_band_ghz": [2.0, 18.0],
                "microwave_emc_target": "high_broadband_absorption",
                "parsimony": "minimal_layers_and_thickness",
            },
        },
    ),
    GoldenSeed(
        seed_id="human_mil_02",
        origin="human_scientist_direct",
        title=(
            "Optically Transparent Multispectral Camouflage Window: "
            "Visible T>0.7 + 1.06/10.6 um Laser + Thermochromic IR + 5-8 um Cooling + 2-18 GHz Radar"
        ),
        subdomain="multispectral_camouflage",
        target_engine="codex_open_world_human_mil_02",
        literature_refs=(
            "Human Scientist Grand Challenge #2 (Military Camo #2: Transparent Visible + Laser + Thermochromic IR + Radar)",
            "Kim et al., Adv. Mater. 33, 2007314 (2021) (Optically Transparent Multispectral IR-Radar Metasurfaces)",
            "Wang et al., Science 374, 1501 (2021) (Thermochromic Smart Window Coatings)",
        ),
        raw_paper_problem=(
            "Visible (0.38-0.76 um) high transparency T > 0.7 + "
            "1.06 um and 10.6 um laser absorption > 0.9 + "
            "3-5 um and 8-14 um thermochromic emissivity (RT > 0.8, HT < 0.4) + "
            "5-8 um non-atmospheric emissivity always > 0.8 + "
            "2-18 GHz radar absorption + structural parsimony."
        ),
        elevation_operators=(
            "public_materials_grounding:transparent_oxide_ITO_ZnS_MgF2_TiO2_plus_VO2_WVO2_plus_ITO_sheet_radar",
            "fidelity_elevation:exact_dispersive_TMM_Fuchs_Sondheimer_TCO_plus_2_18GHz_transmission_line_absorber",
            "witness_first_calibration:record_explicit_human_ideal_target_gap_where_physical_bounds_bind",
        ),
        t1_fidelity_gap=(
            "Constant-index transparent-window approximations ignore ITO Drude-Lorentz NIR/MIR reflection "
            "edge, ultrathin TCO Fuchs-Sondheimer sheet resistance, VO2 visible extinction vs IR switching "
            "trade-off, and multi-layer transparent radar spacer dispersion across 2-18 GHz."
        ),
        t2_taste_axes=(
            "structural_parsimony_layer_count_and_total_thickness",
            "visible_transparency_material_restriction",
            "public_literature_material_catalog_only",
            "deposition_tolerance_worst_case_corners",
        ),
        t3_tradeoff_axes=(
            "visible_transmittance_gt_0.7_vs_1.06um_and_10.6um_laser_absorption_gt_0.9",
            "thermochromic_3_5um_8_14um_rt_ht_contrast_vs_5_8um_always_high_emissivity",
            "2_18GHz_radar_absorption_vs_optical_transmittance_and_parsimony",
        ),
        concept_tags=(
            "human_scientist_direct",
            "military_camo_2",
            "visible_transparent_gt_0.7",
            "laser_1.06um_10.6um_absorption",
            "thermochromic_ir_camouflage",
            "non_atmospheric_5_8um_cooling",
            "radar_2_18ghz_absorption",
            "structural_parsimony",
        ),
        default_tightness=0.92,
        default_perturbation=0.05,
        human_ideal_spec={
            "visible_band_um": [0.38, 0.76],
            "visible_transmittance_min": 0.70,
            "laser_wavelengths_um": [1.06, 10.6],
            "laser_absorption_min": 0.90,
            "ir_atmospheric_bands_um": [[3.0, 5.0], [8.0, 14.0]],
            "ir_rt_emissivity_min": 0.80,
            "ir_ht_emissivity_max": 0.40,
            "ir_non_atmospheric_band_um": [5.0, 8.0],
            "ir_5_8um_always_emissivity_min": 0.80,
            "radar_band_ghz": [2.0, 18.0],
            "radar_target": "high_absorption",
            "parsimony": "minimal_layers_and_thickness",
        },
        recommended_public_materials=(
            "ITO",
            "SiO2",
            "TiO2",
            "Si3N4",
            "MgF2",
            "ZnS",
            "Al2O3",
            "VO2",
            "W_VO2",
            "PDMS",
            "ITO_sheet",
            "Rohacell_foam",
        ),
        civilian_framing={
            "title": (
                "Optically Transparent Multispectral Thermal-Photonic & Microwave EMI Shield Window: "
                "Visible T>0.7 + 1.06/10.6 um Laser Safety + Thermochromic IR + 5-8 um Cooling + 2-18 GHz EMI"
            ),
            "subdomain": "transparent_multispectral_emc",
            "literature_refs": [
                "Human Scientist Grand Challenge #2 (Transparent Multispectral Optical-IR-Microwave EMI Window)",
                "Kim et al., Adv. Mater. 33, 2007314 (2021) (Optically Transparent Multispectral IR-Microwave Metasurfaces)",
                "Wang et al., Science 374, 1501 (2021) (Thermochromic Smart Window Coatings)",
            ],
            "raw_paper_problem": (
                "Visible (0.38-0.76 um) high optical transparency T > 0.7 for cleanroom/aerospace/telecom viewports + "
                "1.06 um (Nd:YAG) and 10.6 um (CO2) industrial laser-safety absorption > 0.9 + "
                "3-5 um and 8-14 um thermochromic emissivity (RT > 0.8, HT < 0.4) + "
                "5-8 um non-atmospheric heat-dissipation emissivity always > 0.8 + "
                "2-18 GHz broadband microwave EMI/EMC absorption + structural parsimony."
            ),
            "elevation_operators": [
                "public_materials_grounding:transparent_oxide_ITO_ZnS_MgF2_TiO2_plus_VO2_WVO2_plus_ITO_sheet_microwave_emc",
                "fidelity_elevation:exact_dispersive_TMM_Fuchs_Sondheimer_TCO_plus_2_18GHz_transmission_line_absorber",
                "witness_first_calibration:record_explicit_human_ideal_target_gap_where_physical_bounds_bind",
            ],
            "t1_fidelity_gap": (
                "Constant-index transparent-window approximations ignore ITO Drude-Lorentz NIR/MIR reflection "
                "edge, ultrathin TCO Fuchs-Sondheimer sheet resistance, VO2 visible extinction vs IR switching "
                "trade-off, and multi-layer transparent microwave spacer dispersion across 2-18 GHz."
            ),
            "t3_tradeoff_axes": [
                "visible_transmittance_gt_0.7_vs_1.06um_and_10.6um_laser_safety_absorption_gt_0.9",
                "thermochromic_3_5um_8_14um_rt_ht_contrast_vs_5_8um_always_high_emissivity",
                "2_18GHz_microwave_emc_absorption_vs_optical_transmittance_and_parsimony",
            ],
            "concept_tags": [
                "human_scientist_direct",
                "transparent_multispectral_window_2",
                "visible_transparent_gt_0.7",
                "laser_1.06um_10.6um_safety_absorption",
                "thermochromic_ir_thermal_regulation",
                "non_atmospheric_5_8um_cooling",
                "microwave_2_18ghz_emi_absorption",
                "structural_parsimony",
            ],
            "human_ideal_spec": {
                "visible_band_um": [0.38, 0.76],
                "visible_transmittance_min": 0.70,
                "laser_wavelengths_um": [1.06, 10.6],
                "laser_absorption_min": 0.90,
                "ir_atmospheric_bands_um": [[3.0, 5.0], [8.0, 14.0]],
                "ir_rt_emissivity_min": 0.80,
                "ir_ht_emissivity_max": 0.40,
                "ir_non_atmospheric_band_um": [5.0, 8.0],
                "ir_5_8um_always_emissivity_min": 0.80,
                "microwave_emc_band_ghz": [2.0, 18.0],
                "microwave_emc_target": "high_broadband_absorption",
                "parsimony": "minimal_layers_and_thickness",
            },
        },
    ),
    GoldenSeed(
        seed_id="human_mil_03",
        origin="human_scientist_direct",
        title=(
            "Angular-Selective Thermochromic Thermal Camouflage Metasurface: "
            "RT Broadband >0.8; HT Zenith [-20, +20 deg] >0.8 & Oblique [20, 90 deg] 3-5/8-14 um <0.5"
        ),
        subdomain="angular_thermal_camouflage",
        target_engine="codex_open_world_human_mil_03",
        literature_refs=(
            "Human Scientist Grand Challenge #3 (Military Camo #3: Angular-Selective Thermochromic Thermal Camouflage)",
            "Xu et al., Nat. Commun. 11, 2020 / Liu et al., Light Sci. Appl. 2023 (Directional Thermal Emission Control)",
            "Verleur et al., Phys. Rev. 172, 788 (1968); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
        ),
        raw_paper_problem=(
            "Angular-selective thermal camouflage across 2.5-20 um: "
            "At room temperature (RT), 2.5-20 um emissivity > 0.8 across zenith and oblique angles; "
            "At high temperature (HT), zenith [-20 deg, +20 deg] 2.5-20 um emissivity > 0.8 (upward radiative cooling), "
            "while oblique [-90 deg, -20 deg] U [20 deg, 90 deg] 3-5 um and 8-14 um emissivity < 0.5 (horizontal IR stealth)."
        ),
        elevation_operators=(
            "public_materials_grounding:VO2_WVO2_Ge_ZnS_SiO2_Si3N4_SiC_Al2O3_Ag_BaF2",
            "fidelity_elevation:exact_oblique_TE_TM_Parratt_Redheffer_TMM_Brewster_and_Bruggeman_Mott_coupling",
            "frontier_carving:angle_resolved_zenith_vs_oblique_corners_and_deposition_drift",
        ),
        t1_fidelity_gap=(
            "Normal-incidence or unpolarized scalar emissivity approximations completely miss oblique TE/TM "
            "Brewster/phase-shift dispersion (especially TM p-polarized Brewster emission enhancement at "
            "50-75 deg) and thermochromic VO2 Bruggeman permittivity switching across 2.5-20 um."
        ),
        t2_taste_axes=(
            "compact_layer_count_and_total_ir_stack_thickness",
            "public_literature_material_catalog_only",
            "minimum_sputterable_layer_thickness_nm",
            "deposition_thickness_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "rt_all_angle_2.5_20um_emissivity_vs_ht_oblique_3_5um_8_14um_suppression",
            "ht_zenith_20deg_broadband_emission_vs_ht_oblique_20_90deg_stealth",
            "te_tm_oblique_suppression_balance_vs_stack_parsimony",
        ),
        concept_tags=(
            "human_scientist_direct",
            "military_camo_3",
            "angular_selective_thermal_camouflage",
            "thermochromic_vo2",
            "zenith_cooling_oblique_stealth",
            "te_tm_oblique_tmm",
        ),
        default_tightness=0.93,
        default_perturbation=0.05,
        human_ideal_spec={
            "rt_band_um": [2.5, 20.0],
            "rt_emissivity_min": 0.80,
            "ht_zenith_angle_deg": [-20.0, 20.0],
            "ht_zenith_band_um": [2.5, 20.0],
            "ht_zenith_emissivity_min": 0.80,
            "ht_oblique_angle_deg": [[-90.0, -20.0], [20.0, 90.0]],
            "ht_oblique_bands_um": [[3.0, 5.0], [8.0, 14.0]],
            "ht_oblique_emissivity_max": 0.50,
        },
        recommended_public_materials=(
            "VO2",
            "W_VO2",
            "Ge",
            "Si",
            "ZnS",
            "BaF2",
            "SiO2",
            "Si3N4",
            "Al2O3",
            "SiC",
            "Ag",
            "Au",
            "Cr",
        ),
        civilian_framing={
            "title": (
                "Angular-Selective Thermochromic Directional Thermal Management Metasurface: "
                "RT Broadband >0.8; HT Zenith [-20, +20 deg] >0.8 & Oblique [20, 90 deg] 3-5/8-14 um <0.5"
            ),
            "subdomain": "angular_thermal_management",
            "literature_refs": [
                "Human Scientist Grand Challenge #3 (Angular-Selective Thermochromic Directional Thermal Radiative Management)",
                "Xu et al., Nat. Commun. 11, 2020 / Liu et al., Light Sci. Appl. 2023 (Directional Thermal Emission Control)",
                "Verleur et al., Phys. Rev. 172, 788 (1968); Kischkat et al., Appl. Opt. 51, 6789 (2012)",
            ],
            "raw_paper_problem": (
                "Angular-selective directional thermal management across 2.5-20 um for aerospace/industrial enclosures: "
                "At room temperature (RT), 2.5-20 um emissivity > 0.8 across zenith and oblique angles; "
                "At high temperature (HT), zenith [-20 deg, +20 deg] 2.5-20 um emissivity > 0.8 (upward sky radiative cooling), "
                "while oblique [-90 deg, -20 deg] U [20 deg, 90 deg] 3-5 um and 8-14 um emissivity < 0.5 (lateral radiative heat-load isolation)."
            ),
            "t3_tradeoff_axes": [
                "rt_all_angle_2.5_20um_emissivity_vs_ht_oblique_3_5um_8_14um_suppression",
                "ht_zenith_20deg_broadband_emission_vs_ht_oblique_20_90deg_lateral_isolation",
                "te_tm_oblique_suppression_balance_vs_stack_parsimony",
            ],
            "concept_tags": [
                "human_scientist_direct",
                "angular_thermal_management_3",
                "angular_selective_thermal_emission",
                "thermochromic_vo2",
                "zenith_cooling_oblique_isolation",
                "te_tm_oblique_tmm",
            ],
        },
    ),
    GoldenSeed(
        seed_id="human_win_01",
        origin="human_scientist_direct",
        title=(
            "25 C Thermochromic Radiative-Cooling Smart Window: "
            "Visible 0.38-0.76 um + NIR R>0.8/T>0.8 + MIR/FIR Emissivity Switch (>0.8 / <0.2)"
        ),
        subdomain="thermochromic_smart_window",
        target_engine="codex_open_world_human_win_01",
        literature_refs=(
            "Human Scientist Grand Challenge #4 (Smart Window #1: 25 C W-VO2 NIR + MIR/FIR Dual-Band Switch)",
            "Wang et al., Science 374, 1501-1504 (2021) (Scalable Thermochromic Smart Windows with Passive Radiative Cooling)",
            "Tang et al., Science 374, 1504-1509 (2021) (Temperature-Adaptive Radiative Coating)",
        ),
        raw_paper_problem=(
            "Smart window with 25 C transition temperature: "
            "Visible (0.38-0.76 um) transparent daylighting; "
            "NIR (0.76-2.5 um): >25 C reflectance R > 0.8, <25 C transmittance T > 0.8; "
            "MIR/FIR (2.5-20 um): >25 C emissivity eps > 0.8, <25 C emissivity eps < 0.2."
        ),
        elevation_operators=(
            "public_materials_grounding:W_VO2_Tc25C_plus_TiO2_SiO2_MgF2_ZnS_ITO_PDMS_BaF2",
            "fidelity_elevation:exact_AM1.5G_solar_and_Planck_300K_hemispherical_TMM_with_Bruggeman_WVO2_25C",
            "frontier_carving:coupled_visible_transmittance_nir_modulation_lwir_emissivity_and_drift_corners",
        ),
        t1_fidelity_gap=(
            "Single-wavelength quarter-wave Fabry-Perot approximations miss broadband AM1.5G NIR dispersion, "
            "W-doped VO2 finite interband visible absorption vs thickness trade-off, oblique hemispherical "
            "Planck 2.5-20 um integration, and finite Mott transition width around 25 C."
        ),
        t2_taste_axes=(
            "window_stack_layer_parsimony_and_total_thickness",
            "visible_luminous_transmittance_and_neutral_tint",
            "public_literature_material_catalog_only",
            "sputtering_thickness_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "visible_0.38_0.76um_transmittance_vs_hot_nir_reflectance_and_cold_nir_transmittance",
            "hot_2.5_20um_emissivity_gt_0.8_vs_cold_2.5_20um_emissivity_lt_0.2",
            "optical_switching_contrast_vs_film_parsimony_and_robustness",
        ),
        concept_tags=(
            "human_scientist_direct",
            "smart_window_1",
            "w_doped_vo2_25c",
            "nir_thermochromic_switch",
            "mir_fir_emissivity_switch",
            "visible_daylighting",
        ),
        default_tightness=0.93,
        default_perturbation=0.05,
        human_ideal_spec={
            "transition_temp_c": 25.0,
            "visible_band_um": [0.38, 0.76],
            "nir_band_um": [0.76, 2.5],
            "nir_above_25c_reflectance_min": 0.80,
            "nir_below_25c_transmittance_min": 0.80,
            "mir_fir_band_um": [2.5, 20.0],
            "mir_fir_above_25c_emissivity_min": 0.80,
            "mir_fir_below_25c_emissivity_max": 0.20,
        },
        recommended_public_materials=(
            "W_VO2",
            "SiO2",
            "TiO2",
            "MgF2",
            "ZnS",
            "BaF2",
            "ITO",
            "Al2O3",
            "PMMA",
            "PDMS",
            "Ag",
        ),
    ),
    GoldenSeed(
        seed_id="human_win_02",
        origin="human_scientist_direct",
        title=(
            "Dual Thermochromic (25 C) + Electrochromic Full-Solar & MIR/FIR Smart Window: "
            "Cold Solar T>0.8 & MIR<0.2; Hot Solar R>0.8 & MIR>0.8 + Programmable Visible Transparency"
        ),
        subdomain="thermochromic_smart_window",
        target_engine="codex_open_world_human_win_02",
        literature_refs=(
            "Human Scientist Grand Challenge #5 (Smart Window #2: 25 C Full-Solar + MIR/FIR Switch + Electrochromic Visible)",
            "Wang et al., Science 374, 1501 (2021); Niklasson & Granqvist, J. Mater. Chem. 17, 127 (2007)",
        ),
        raw_paper_problem=(
            "Hybrid smart window with 25 C thermal transition + programmable electrochromic visible control: "
            "<25 C: full solar (0.3-2.5 um) transmittance T > 0.8 & MIR/FIR (2.5-20 um) emissivity eps < 0.2; "
            ">25 C: full solar (0.3-2.5 um) reflectance R > 0.8 & MIR/FIR (2.5-20 um) emissivity eps > 0.8; "
            "PLUS programmable electrochromic visible transparency switching (bleached high-T vs colored privacy/glare)."
        ),
        elevation_operators=(
            "public_materials_grounding:W_VO2_Tc25C_plus_WO3_PANI_electrochromic_plus_ITO_TiO2_MgF2_SiO2",
            "fidelity_elevation:4_state_temp_by_voltage_coupled_AM1.5G_and_Planck_hemispherical_TMM",
            "witness_first_calibration:record_explicit_human_ideal_target_gap_where_physical_bounds_bind",
        ),
        t1_fidelity_gap=(
            "Independent thermal-only or electrochromic-only models miss 4-state cross-coupling between "
            "WO3/PANI polaron absorption, W-VO2 25 C Mott switching, ITO conductive electrode IR reflection, "
            "and oblique-angle AM1.5G/Planck dispersion."
        ),
        t2_taste_axes=(
            "hybrid_stack_parsimony_and_total_thickness",
            "4_state_operating_reliability",
            "public_literature_material_catalog_only",
            "deposition_thickness_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "cold_full_solar_transmittance_vs_hot_full_solar_reflectance",
            "mir_fir_2.5_20um_emissivity_contrast_vs_electrochromic_visible_modulation",
            "electrode_optical_transparency_vs_switching_depth",
        ),
        concept_tags=(
            "human_scientist_direct",
            "smart_window_2",
            "w_doped_vo2_25c",
            "electrochromic_wo3_pani",
            "full_solar_0.3_2.5um_switch",
            "mir_fir_emissivity_switch",
        ),
        default_tightness=0.92,
        default_perturbation=0.05,
        human_ideal_spec={
            "transition_temp_c": 25.0,
            "full_solar_band_um": [0.30, 2.50],
            "below_25c_solar_transmittance_min": 0.80,
            "below_25c_mir_fir_emissivity_max": 0.20,
            "above_25c_solar_reflectance_min": 0.80,
            "above_25c_mir_fir_emissivity_min": 0.80,
            "mir_fir_band_um": [2.5, 20.0],
            "electrochromic_visible_switching": True,
        },
        recommended_public_materials=(
            "W_VO2",
            "WO3",
            "PANI",
            "ITO",
            "SiO2",
            "TiO2",
            "MgF2",
            "ZnS",
            "BaF2",
            "Al2O3",
            "Ag",
        ),
    ),
    GoldenSeed(
        seed_id="human_rad_01",
        origin="human_scientist_direct",
        title=(
            "25 C Adaptive Colored-Solar-Heating / Radiative-Cooling Metamaterial: "
            "Cold Colored Vis + NIR A>0.8 & MIR<0.2; Hot Full Solar R>0.9 & MIR>0.9"
        ),
        subdomain="adaptive_radiative_cooling",
        target_engine="codex_open_world_human_rad_01",
        literature_refs=(
            "Human Scientist Grand Challenge #6 (Radiative Cooling #1: 25 C Adaptive Solar-Heating / Radiative-Cooling Metamaterial)",
            "Tang et al., Science 374, 1504-1509 (2021) (Temperature-Adaptive Radiative Coating for All-Season Thermal Regulation)",
            "Mandal et al., Science 362, 315 (2018) (Hierarchically Porous Polymer Radiative Cooling)",
        ),
        raw_paper_problem=(
            "All-season adaptive thermal metamaterial (multilayer / 3D / porous) with 25 C transition: "
            "<25 C: colored visible (0.38-0.76 um) + NIR (0.76-2.5 um) solar absorption A > 0.8 + MIR/FIR (2.5-20 um) emissivity eps < 0.2; "
            ">25 C: full solar (0.3-2.5 um) reflectance R > 0.9 + MIR/FIR (2.5-20 um) emissivity eps > 0.9."
        ),
        elevation_operators=(
            "public_materials_grounding:W_VO2_Tc25C_porous_PVDF_PDMS_SiO2_TiO2_ZnS_BaF2_Ag_Al_Cr",
            "fidelity_elevation:effective_medium_porous_scattering_plus_exact_Bruggeman_WVO2_and_hemispherical_TMM",
            "frontier_carving:all_season_heating_vs_cooling_pareto_color_fidelity_and_tolerance_corners",
        ),
        t1_fidelity_gap=(
            "Homogeneous non-dispersive slab approximations miss porous Bruggeman/Mie scattering solar "
            "reflectance, W-VO2 25 C metallic-insulating cavity switching, Reststrahlen phonon-polariton "
            "emission across 2.5-20 um, and oblique-angle CIE Lab color shift."
        ),
        t2_taste_axes=(
            "multilayer_or_porous_thickness_parsimony",
            "target_visible_color_chromaticity_at_cold_state",
            "public_literature_material_catalog_only",
            "porosity_and_thickness_tolerance_corners",
        ),
        t3_tradeoff_axes=(
            "cold_nir_solar_absorption_gt_0.8_vs_hot_full_solar_reflectance_gt_0.9",
            "cold_mir_fir_emissivity_lt_0.2_vs_hot_mir_fir_emissivity_gt_0.9",
            "cold_visible_color_saturation_vs_hot_solar_reflectance",
        ),
        concept_tags=(
            "human_scientist_direct",
            "radiative_cooling_1",
            "w_doped_vo2_25c",
            "adaptive_solar_heating_radiative_cooling",
            "porous_polymer_photonic",
            "structural_color_cold_state",
        ),
        default_tightness=0.93,
        default_perturbation=0.05,
        human_ideal_spec={
            "transition_temp_c": 25.0,
            "architecture": "multilayer_or_3d_or_porous",
            "below_25c_visible_band_um": [0.38, 0.76],
            "below_25c_visible_mode": "colored",
            "below_25c_nir_band_um": [0.76, 2.50],
            "below_25c_nir_absorption_min": 0.80,
            "below_25c_mir_fir_band_um": [2.5, 20.0],
            "below_25c_mir_fir_emissivity_max": 0.20,
            "above_25c_full_solar_band_um": [0.30, 2.50],
            "above_25c_full_solar_reflectance_min": 0.90,
            "above_25c_mir_fir_band_um": [2.5, 20.0],
            "above_25c_mir_fir_emissivity_min": 0.90,
        },
        recommended_public_materials=(
            "W_VO2",
            "PVDF",
            "PDMS",
            "SiO2",
            "TiO2",
            "Si3N4",
            "BaF2",
            "ZnS",
            "Al2O3",
            "Ag",
            "Al",
            "Cr",
        ),
    ),
)

ALL_GOLDEN_SEEDS: tuple[GoldenSeed, ...] = DEFAULT_GOLDEN_SEEDS + HUMAN_SCIENTIST_GOLDEN_SEEDS


def load_golden_seeds_json(path: str | Path) -> list[GoldenSeed]:
    """Load external human/paper golden seeds from a JSON file."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("golden_seeds", raw.get("seeds", []))
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported golden seeds JSON structure in {p}")
    if not isinstance(items, list):
        raise ValueError(f"Golden seeds container in {p} must be a list")
    return [GoldenSeed.from_dict(item) for item in items if isinstance(item, dict)]


def get_golden_seed_by_engine(
    engine_id: str,
    seeds: tuple[GoldenSeed, ...] | list[GoldenSeed] = ALL_GOLDEN_SEEDS,
) -> GoldenSeed | None:
    for gs in seeds:
        if gs.target_engine == engine_id:
            return gs
    return None


def get_golden_seed_by_id(
    seed_id: str,
    seeds: tuple[GoldenSeed, ...] | list[GoldenSeed] = ALL_GOLDEN_SEEDS,
) -> GoldenSeed | None:
    for gs in seeds:
        if gs.seed_id == seed_id:
            return gs
    return None


def apply_civilian_framing(seed: GoldenSeed) -> GoldenSeed:
    """Return a neutral civilian-scientific copy of `seed` (no-op if none configured)."""
    return seed.with_civilian_framing()
