"""DifFlexNM2024 DomainPack (Bordiga et al., Nature Materials 2024)."""

from metron.domains.difflex_nm2024.dynamics_reference import (
    DynamicsResult,
    compute_strain_energy_and_forces,
    solve_difflex_dynamics,
)
from metron.domains.difflex_nm2024.geometry import (
    PAPER_PLA_SHIM_PARAMS,
    QuadGeometryData,
    build_quad_candidate,
    build_quad_geometry,
    compute_all_angles,
    compute_edge_lengths,
    compute_inertia,
    compute_paper_damping,
    has_self_intersecting_quads,
    rotated_square_shifts,
)
from metron.domains.difflex_nm2024.pack import (
    DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION,
    DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE,
    DIFFLEX_F03_DYNAMICS_DIVERGED,
    DIFFLEX_F04_TIMESTEP_NOT_CONVERGED,
    DifFlexNM2024Pack,
)

__all__ = [
    "DIFFLEX_F01_GEOMETRY_SELF_INTERSECTION",
    "DIFFLEX_F02_FABRICATION_ANGLE_OR_EDGE",
    "DIFFLEX_F03_DYNAMICS_DIVERGED",
    "DIFFLEX_F04_TIMESTEP_NOT_CONVERGED",
    "DifFlexNM2024Pack",
    "DynamicsResult",
    "PAPER_PLA_SHIM_PARAMS",
    "QuadGeometryData",
    "build_quad_candidate",
    "build_quad_geometry",
    "compute_all_angles",
    "compute_edge_lengths",
    "compute_inertia",
    "compute_paper_damping",
    "compute_strain_energy_and_forces",
    "has_self_intersecting_quads",
    "rotated_square_shifts",
    "solve_difflex_dynamics",
]
