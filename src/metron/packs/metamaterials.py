"""Metamaterials Flagship Domain Pack (`metron.packs.metamaterials`).

Thin wrapper around existing Generator v3 metamaterials assets (`public_materials.py`,
`golden_seeds.py`, 6 Frontier v2 engines + 2 Track A White-Box 2D `torcwa` RCWA engines)
preserving 100% backward compatibility with all `metron.generator.*` imports and tests.
"""

from __future__ import annotations

from metron.generator.engines import (
    FRONTIER_PHYSICS_FAMILIES,
    WHITEBOX_2D_PHYSICS_FAMILIES,
)
from metron.generator.golden_seeds import ALL_GOLDEN_SEEDS
from metron.generator.public_materials import export_public_materials_json
from metron.packs.base import DomainContext

METAMATERIALS_PACK = DomainContext(
    domain_id="metamaterials",
    display_name="Computational Metamaterials & Multiphysics Metasurfaces",
    auditor_role="senior computational metamaterials physicist",
    synthesizer_role="computational metamaterials physicist and inverse-design benchmark author",
    governing_physics_hint=(
        "Causal passive dispersion (Drude-Lorentz metals with Fuchs-Sondheimer thin-film scattering, "
        "Sellmeier + Reststrahlen phonon dielectrics, Bruggeman thermochromic Mott transitions, "
        "electrochromic redox states), oblique TE/TM Parratt/Redheffer TMM and 2D full-wave `torcwa` "
        "RCWA, 3D Timoshenko/corotational mechanical lattices, viscoelastic P-SV elastodynamics, "
        "and grazing-flow multi-mode aeroacoustics with fabrication tolerance corners."
    ),
    public_constants=export_public_materials_json(),
    allowed_solvers=("numpy", "scipy", "torch", "torcwa", "skfem"),
    seeds=ALL_GOLDEN_SEEDS,
    engine_ids=FRONTIER_PHYSICS_FAMILIES + WHITEBOX_2D_PHYSICS_FAMILIES,
)

__all__ = ["METAMATERIALS_PACK"]
