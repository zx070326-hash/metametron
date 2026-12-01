"""Unified Registry of Built-In Frontier v2 & 2D White-Box RCWA Metamaterial Engines.

Retains:
  - 6 Frontier v2 engines (`FRONTIER_PHYSICS_FAMILIES`): compact (11-12 params),
    conservation-tested (`self_test()`), 5-gate audited, T1 multi-fidelity reality-gap equipped,
    and T2 descriptor-rich with monotonic `incumbent_witness` tightening.
  - 2 Track A White-Box 2D Full-Wave `torcwa` RCWA engines (`WHITEBOX_2D_PHYSICS_FAMILIES`):
    `wb2d_01_human_mil_03_angular_thermal` and `wb2d_02_human_rad_01_adaptive_cooler`.
"""

from __future__ import annotations

from typing import Any, Callable

from metron.generator.engines.architected_3d_truss import (
    synthesize_architected_3d_truss_buckling_metamaterial,
)
from metron.generator.engines.base import (
    ExternalTaskSynthesizer,
    HardnessConfig,
    SynthesizedDraft,
    synthesize_from_llm_hook,
)
from metron.generator.engines.bistable_multimode import (
    synthesize_bistable_multimode_snapthrough_metamaterial,
)
from metron.generator.engines.grazing_flow_acoustic import (
    synthesize_grazing_flow_multimode_acoustic_metasurface,
)
from metron.generator.engines.multiband_emc import (
    synthesize_multiband_photonic_thermal_rf_metasurface,
    upgrade_multiband_emc_to_track_a,
)
from metron.generator.engines.pde_skfem_whitebox import (
    PDE_SKFEM_FAMILY_SUBDOMAINS,
    PDE_SKFEM_FAMILY_SYNTHESIZERS,
    PDE_SKFEM_PHYSICS_FAMILIES,
    synthesize_pde_01_thermal_fluid_heatsink,
    synthesize_pde_skfem_family,
)
from metron.generator.engines.photothermal_rcwa import (
    synthesize_photothermal_diffractive_metagrating,
)
from metron.generator.engines.rcwa_2d_whitebox import (
    WHITEBOX_2D_FAMILY_SUBDOMAINS,
    WHITEBOX_2D_FAMILY_SYNTHESIZERS,
    WHITEBOX_2D_PHYSICS_FAMILIES,
    synthesize_wb2d_01_angular_thermal,
    synthesize_wb2d_02_adaptive_cooler,
    synthesize_whitebox_2d_family,
)
from metron.generator.engines.viscoelastic_psv import (
    synthesize_viscoelastic_psv_metamaterial,
)
from metron.generator.schema import ConceptPrimitive

FRONTIER_PHYSICS_FAMILIES: tuple[str, ...] = (
    "multiband_photonic_thermal_rf_metasurface",
    "photothermal_diffractive_metagrating",
    "viscoelastic_psv_metamaterial",
    "architected_3d_truss_buckling_metamaterial",
    "bistable_multimode_snapthrough_metamaterial",
    "grazing_flow_multimode_acoustic_metasurface",
)

FRONTIER_FAMILY_SUBDOMAINS: dict[str, str] = {
    "multiband_photonic_thermal_rf_metasurface": "multiphysics_photonic_emc",
    "photothermal_diffractive_metagrating": "photonic_diffractive",
    "viscoelastic_psv_metamaterial": "elastodynamic_phononic",
    "architected_3d_truss_buckling_metamaterial": "mechanical_architected_3d",
    "bistable_multimode_snapthrough_metamaterial": "mechanical_nonlinear",
    "grazing_flow_multimode_acoustic_metasurface": "acoustic_aero_metasurface",
}

FRONTIER_FAMILY_SYNTHESIZERS: dict[str, Callable[..., SynthesizedDraft]] = {
    "multiband_photonic_thermal_rf_metasurface": synthesize_multiband_photonic_thermal_rf_metasurface,
    "photothermal_diffractive_metagrating": synthesize_photothermal_diffractive_metagrating,
    "viscoelastic_psv_metamaterial": synthesize_viscoelastic_psv_metamaterial,
    "architected_3d_truss_buckling_metamaterial": synthesize_architected_3d_truss_buckling_metamaterial,
    "bistable_multimode_snapthrough_metamaterial": synthesize_bistable_multimode_snapthrough_metamaterial,
    "grazing_flow_multimode_acoustic_metasurface": synthesize_grazing_flow_multimode_acoustic_metasurface,
}

ALL_BUILTIN_FAMILIES: tuple[str, ...] = (
    FRONTIER_PHYSICS_FAMILIES + WHITEBOX_2D_PHYSICS_FAMILIES + PDE_SKFEM_PHYSICS_FAMILIES
)
ALL_BUILTIN_SUBDOMAINS: dict[str, str] = {
    **FRONTIER_FAMILY_SUBDOMAINS,
    **WHITEBOX_2D_FAMILY_SUBDOMAINS,
    **PDE_SKFEM_FAMILY_SUBDOMAINS,
}
ALL_BUILTIN_SYNTHESIZERS: dict[str, Callable[..., SynthesizedDraft]] = {
    **FRONTIER_FAMILY_SYNTHESIZERS,
    **WHITEBOX_2D_FAMILY_SYNTHESIZERS,
    **PDE_SKFEM_FAMILY_SYNTHESIZERS,
}


def synthesize_frontier_family(
    family_id: str,
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize one of the 6 compact, high-fidelity Frontier v2 metamaterial engines."""
    if family_id not in FRONTIER_FAMILY_SYNTHESIZERS:
        raise KeyError(
            f"Unknown frontier family {family_id!r}. Available: {list(FRONTIER_PHYSICS_FAMILIES)}"
        )
    return FRONTIER_FAMILY_SYNTHESIZERS[family_id](
        concepts=concepts,
        hardness=hardness,
        seed=seed,
        incumbent_witness=incumbent_witness,
    )


def synthesize_builtin_family(
    family_id: str,
    *,
    concepts: tuple[ConceptPrimitive, ...] = (),
    hardness: HardnessConfig | None = None,
    seed: int = 42,
    incumbent_witness: dict[str, Any] | None = None,
) -> SynthesizedDraft:
    """Synthesize any built-in Frontier v2 or Track A White-Box 2D engine family."""
    if family_id in FRONTIER_FAMILY_SYNTHESIZERS:
        return synthesize_frontier_family(
            family_id,
            concepts=concepts,
            hardness=hardness,
            seed=seed,
            incumbent_witness=incumbent_witness,
        )
    if family_id in WHITEBOX_2D_FAMILY_SYNTHESIZERS:
        return synthesize_whitebox_2d_family(
            family_id,
            concepts=concepts,
            hardness=hardness,
            seed=seed,
            incumbent_witness=incumbent_witness,
        )
    if family_id in PDE_SKFEM_FAMILY_SYNTHESIZERS:
        return synthesize_pde_skfem_family(
            family_id,
            concepts=concepts,
            hardness=hardness,
            seed=seed,
            incumbent_witness=incumbent_witness,
        )
    raise KeyError(
        f"Unknown built-in family {family_id!r}. Available: {list(ALL_BUILTIN_FAMILIES)}"
    )


__all__ = [
    "ALL_BUILTIN_FAMILIES",
    "ALL_BUILTIN_SUBDOMAINS",
    "ALL_BUILTIN_SYNTHESIZERS",
    "ExternalTaskSynthesizer",
    "FRONTIER_FAMILY_SUBDOMAINS",
    "FRONTIER_FAMILY_SYNTHESIZERS",
    "FRONTIER_PHYSICS_FAMILIES",
    "HardnessConfig",
    "PDE_SKFEM_FAMILY_SUBDOMAINS",
    "PDE_SKFEM_FAMILY_SYNTHESIZERS",
    "PDE_SKFEM_PHYSICS_FAMILIES",
    "SynthesizedDraft",
    "WHITEBOX_2D_FAMILY_SUBDOMAINS",
    "WHITEBOX_2D_FAMILY_SYNTHESIZERS",
    "WHITEBOX_2D_PHYSICS_FAMILIES",
    "synthesize_architected_3d_truss_buckling_metamaterial",
    "synthesize_bistable_multimode_snapthrough_metamaterial",
    "synthesize_builtin_family",
    "synthesize_from_llm_hook",
    "synthesize_frontier_family",
    "synthesize_grazing_flow_multimode_acoustic_metasurface",
    "synthesize_multiband_photonic_thermal_rf_metasurface",
    "synthesize_pde_01_thermal_fluid_heatsink",
    "synthesize_pde_skfem_family",
    "synthesize_photothermal_diffractive_metagrating",
    "synthesize_viscoelastic_psv_metamaterial",
    "synthesize_wb2d_01_angular_thermal",
    "synthesize_wb2d_02_adaptive_cooler",
    "synthesize_whitebox_2d_family",
    "upgrade_multiband_emc_to_track_a",
]
