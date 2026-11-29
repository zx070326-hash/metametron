"""Pilot DomainPack #4: Scale-Rich Network-Based Metamaterials (Both, Portela, Barabasi et al., Nature 2026)."""

from metron.domains.scale_rich_nature2026.geometry import (
    PUBLISHED_NATURE2026_DATA,
    build_uniform_square_grid,
    compute_relative_density,
    generate_scale_rich_network,
)
from metron.domains.scale_rich_nature2026.network_reference import (
    NetworkSolution,
    assemble_timoshenko_frame,
    compute_affine_directional_stiffness,
    solve_scale_rich_network,
)
from metron.domains.scale_rich_nature2026.pack import (
    SR_F01_DISCONNECTED_OR_MECHANISM,
    SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS,
    SR_F03_EQUILIBRIUM_OR_SPD_FAIL,
    ScaleRichNature2026Pack,
)

__all__ = [
    "PUBLISHED_NATURE2026_DATA",
    "SR_F01_DISCONNECTED_OR_MECHANISM",
    "SR_F02_OVERLAPPING_OR_CROSSING_LIGAMENTS",
    "SR_F03_EQUILIBRIUM_OR_SPD_FAIL",
    "NetworkSolution",
    "ScaleRichNature2026Pack",
    "assemble_timoshenko_frame",
    "build_uniform_square_grid",
    "compute_affine_directional_stiffness",
    "compute_relative_density",
    "generate_scale_rich_network",
    "solve_scale_rich_network",
]
