"""Pure NumPy 64-bit exact port of DifFlexMM geometry & fabrication checks.

Grounded in:
  Bordiga, Medina, Jafarzadeh, Bösch, Adams, Tournat & Bertoldi,
  "Automated discovery of reprogrammable nonlinear dynamic metamaterials",
  Nature Materials 23, 1486-1494 (2024), DOI: 10.1038/s41563-024-02008-6.
  Official repository: external_refs/DifFlexMM/difflexmm/geometry.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Exact 3D-printed PLA + flexible shim parameters from
# external_refs/DifFlexMM/notebooks/quads_focusing_3dp_pla_shims.ipynb (Cell 8)
# Units: mm, N, s, Mg (1 N = 1 Mg * mm / s^2; 1 N*mm = 1 mJ)
PAPER_PLA_SHIM_PARAMS: dict[str, Any] = {
    "spacing": 15.0,  # mm
    "bond_length": 0.15 * 15.0,  # 2.25 mm
    "initial_angle_deg": 25.0,
    "k_stretch": 120.0,  # N/mm
    "k_shear": 1.19,  # N/mm
    "k_rot": 1.50,  # N*mm
    "density": 6.18e-9,  # Mg/mm^2
    "damping_ratio": 0.0186,
    # Reference zero-angle square area & polar moment constants from Cell 8
    "ref_unit_area_coeff": 0.36125,
    "ref_unit_ip_coeff": 0.02175026,
    "amplitude_ratio": 0.5,  # amplitude = 0.5 * spacing = 7.5 mm
    "loading_rate": 30.0,  # Hz
    "input_delay_periods": 0.1,  # 0.1 / frequency
    "min_block_angle_deg": 30.0,
    "min_void_angle_deg": 0.0,
    "min_edge_length": 3.0,  # mm (= 0.2 * spacing)
}


@dataclass(frozen=True)
class QuadGeometryData:
    n1_blocks: int
    n2_blocks: int
    n_blocks: int
    spacing: float
    bond_length: float
    block_centroids: np.ndarray  # (n_blocks, 2)
    centroid_node_vectors: np.ndarray  # (n_blocks, 4, 2)
    world_vertices: np.ndarray  # (n_blocks, 4, 2)
    bond_connectivity: np.ndarray  # (n_bonds, 2) global node ids
    reference_bond_vectors: np.ndarray  # (n_bonds, 2)
    areas: np.ndarray  # (n_blocks,)
    polar_moments: np.ndarray  # (n_blocks,)


def rotation_matrix_2d(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def polygons_geometric_properties(
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized signed area, abs area, centroid, and polar moment of area.

    Matches `difflexmm/geometry.py` lines 71-141 exactly.

    Args:
        vertices: shape (n_blocks, n_verts, 2), vertices ordered CCW.

    Returns:
        (centroids, areas, polar_moments, signed_areas)
    """
    v1 = np.roll(vertices, shift=1, axis=1)
    v2 = vertices
    cross = v1[:, :, 0] * v2[:, :, 1] - v1[:, :, 1] * v2[:, :, 0]  # (n_blocks, n_verts)
    signed_areas = 0.5 * np.sum(cross, axis=1)
    areas = np.abs(signed_areas)
    safe_area = np.where(areas > 1e-18, areas, 1.0)
    x_plus_y = v1 + v2
    cx = np.sum(x_plus_y[:, :, 0] * cross, axis=1) / (6.0 * signed_areas + np.where(np.abs(signed_areas) > 1e-18, 0.0, 1.0))
    cy = np.sum(x_plus_y[:, :, 1] * cross, axis=1) / (6.0 * signed_areas + np.where(np.abs(signed_areas) > 1e-18, 0.0, 1.0))
    centroids = np.column_stack((cx, cy))

    r1 = v1 - centroids[:, None, :]
    r2 = v2 - centroids[:, None, :]
    rcross = r1[:, :, 0] * r2[:, :, 1] - r1[:, :, 1] * r2[:, :, 0]
    quad_term = (
        r1[:, :, 0] ** 2
        + r1[:, :, 0] * r2[:, :, 0]
        + r2[:, :, 0] ** 2
        + r1[:, :, 1] ** 2
        + r1[:, :, 1] * r2[:, :, 1]
        + r2[:, :, 1] ** 2
    )
    polar_moments = np.abs(np.sum(rcross * quad_term, axis=1) / 12.0)
    _ = safe_area
    return centroids, areas, polar_moments, signed_areas


def compute_inertia(centroid_node_vectors: np.ndarray, density: float | np.ndarray) -> np.ndarray:
    """Compute (n_blocks, 3) translational & rotational inertia [m, m, J]."""
    _, areas, polar_moments, _ = polygons_geometric_properties(centroid_node_vectors)
    dens = np.asarray(density, dtype=np.float64)
    m = dens * areas
    j = dens * polar_moments
    return np.column_stack((m, m, j))


def compute_paper_damping(
    n_blocks: int,
    spacing: float = PAPER_PLA_SHIM_PARAMS["spacing"],
    density: float = PAPER_PLA_SHIM_PARAMS["density"],
    k_shear: float = PAPER_PLA_SHIM_PARAMS["k_shear"],
    k_rot: float = PAPER_PLA_SHIM_PARAMS["k_rot"],
    damping_ratio: float = PAPER_PLA_SHIM_PARAMS["damping_ratio"],
) -> np.ndarray:
    """Exact viscous damping formula from `quads_focusing_3dp_pla_shims.ipynb` Cell 8."""
    c_trans = damping_ratio * 2.0 * math.sqrt(0.36125 * density * (spacing ** 2) * k_shear)
    c_rot = damping_ratio * 2.0 * math.sqrt(0.02175026 * density * (spacing ** 4) * k_rot)
    return np.tile(np.array([c_trans, c_trans, c_rot], dtype=np.float64), (n_blocks, 1))


def quad_bond_connectivity(n1_blocks: int, n2_blocks: int) -> np.ndarray:
    """Exact bond connectivity matching `QuadGeometry.bond_connectivity`."""
    h_bonds = [
        [n1_blocks * n2 * 4 + n1 * 4, n1_blocks * n2 * 4 + (n1 + 1) * 4 + 2]
        for n2 in range(n2_blocks)
        for n1 in range(n1_blocks - 1)
    ]
    v_bonds = [
        [n1_blocks * n2 * 4 + n1 * 4 + 1, n1_blocks * (n2 + 1) * 4 + n1 * 4 + 3]
        for n2 in range(n2_blocks - 1)
        for n1 in range(n1_blocks)
    ]
    if h_bonds and v_bonds:
        return np.array(h_bonds + v_bonds, dtype=np.int64)
    if h_bonds:
        return np.array(h_bonds, dtype=np.int64)
    if v_bonds:
        return np.array(v_bonds, dtype=np.int64)
    return np.zeros((0, 2), dtype=np.int64)


def quad_reference_bond_vectors(
    n1_blocks: int, n2_blocks: int, bond_length: float
) -> np.ndarray:
    """Exact reference bond vectors matching `QuadGeometry.reference_bond_vectors`."""
    n_h = (n1_blocks - 1) * n2_blocks
    n_v = (n2_blocks - 1) * n1_blocks
    parts = []
    if n_h > 0:
        parts.append(np.tile(np.array([bond_length, 0.0], dtype=np.float64), (n_h, 1)))
    if n_v > 0:
        parts.append(np.tile(np.array([0.0, bond_length], dtype=np.float64), (n_v, 1)))
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(parts)


def rotated_square_shifts(
    n1_blocks: int,
    n2_blocks: int,
    spacing: float,
    bond_length: float,
    angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact `QuadGeometry.get_design_from_rotated_square(angle)`."""
    half = 0.5 * (spacing - bond_length)
    h_shifts = np.zeros((n1_blocks + 1, n2_blocks, 2), dtype=np.float64)
    v_shifts = np.zeros((n1_blocks, n2_blocks + 1, 2), dtype=np.float64)
    r90 = rotation_matrix_2d(0.5 * math.pi)
    for n1 in range(n1_blocks + 1):
        for n2 in range(n2_blocks):
            ang = ((-1) ** (n1 + n2)) * angle_rad
            vec = (half / math.cos(ang)) * np.array([math.cos(ang), math.sin(ang)]) - np.array([half, 0.0])
            h_shifts[n1, n2] = vec
    for n1 in range(n1_blocks):
        for n2 in range(n2_blocks + 1):
            ang = ((-1) ** (n1 + n2)) * angle_rad
            vec = (half / math.cos(ang)) * np.array([math.cos(ang), math.sin(ang)]) - np.array([half, 0.0])
            v_shifts[n1, n2] = r90 @ vec
    return h_shifts, v_shifts


def build_quad_geometry(
    n1_blocks: int,
    n2_blocks: int,
    spacing: float,
    bond_length: float,
    horizontal_shifts: np.ndarray,
    vertical_shifts: np.ndarray,
) -> QuadGeometryData:
    """Compute full QuadGeometry data from (horizontal_shifts, vertical_shifts)."""
    h_s = np.asarray(horizontal_shifts, dtype=np.float64)
    v_s = np.asarray(vertical_shifts, dtype=np.float64)
    if h_s.shape != (n1_blocks + 1, n2_blocks, 2):
        raise ValueError(
            f"horizontal_shifts shape {h_s.shape} != {(n1_blocks + 1, n2_blocks, 2)}"
        )
    if v_s.shape != (n1_blocks, n2_blocks + 1, 2):
        raise ValueError(
            f"vertical_shifts shape {v_s.shape} != {(n1_blocks, n2_blocks + 1, 2)}"
        )

    n_blocks = n1_blocks * n2_blocks
    half = 0.5 * (spacing - bond_length)
    v0s = np.array(
        [[half, 0.0], [0.0, half], [-half, 0.0], [0.0, -half]],
        dtype=np.float64,
    )

    # Grid indices: row-major over n2 (y), then n1 (x), matching jnp.meshgrid(arange(n1), arange(n2))
    n1_grid, n2_grid = np.meshgrid(np.arange(n1_blocks), np.arange(n2_blocks))
    n1_flat = n1_grid.reshape(-1)
    n2_flat = n2_grid.reshape(-1)

    ref_node_vecs = np.empty((n_blocks, 4, 2), dtype=np.float64)
    ref_node_vecs[:, 0, :] = v0s[0] + h_s[n1_flat + 1, n2_flat]
    ref_node_vecs[:, 1, :] = v0s[1] + v_s[n1_flat, n2_flat + 1]
    ref_node_vecs[:, 2, :] = v0s[2] + h_s[n1_flat, n2_flat]
    ref_node_vecs[:, 3, :] = v0s[3] + v_s[n1_flat, n2_flat]

    centroid_shifts, areas, polar_moments, _ = polygons_geometric_properties(ref_node_vecs)
    centroid_node_vecs = ref_node_vecs - centroid_shifts[:, None, :]

    grid_pts = np.column_stack((n1_flat * spacing, n2_flat * spacing)).astype(np.float64)
    block_centroids = grid_pts + centroid_shifts
    world_vertices = block_centroids[:, None, :] + centroid_node_vecs

    bonds = quad_bond_connectivity(n1_blocks, n2_blocks)
    ref_bonds = quad_reference_bond_vectors(n1_blocks, n2_blocks, bond_length)

    return QuadGeometryData(
        n1_blocks=n1_blocks,
        n2_blocks=n2_blocks,
        n_blocks=n_blocks,
        spacing=float(spacing),
        bond_length=float(bond_length),
        block_centroids=block_centroids,
        centroid_node_vectors=centroid_node_vecs,
        world_vertices=world_vertices,
        bond_connectivity=bonds,
        reference_bond_vectors=ref_bonds,
        areas=areas,
        polar_moments=polar_moments,
    )


def compute_edge_lengths(centroid_node_vectors: np.ndarray) -> np.ndarray:
    """Compute edge lengths of all polygons, shape (n_blocks, n_verts)."""
    prev_v = np.roll(centroid_node_vectors, shift=1, axis=1)
    return np.linalg.norm(prev_v - centroid_node_vectors, axis=2)


def _angle_between_unit_vectors_vec(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    cross = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
    dot = u1[:, 0] * u2[:, 0] + u1[:, 1] * u2[:, 1]
    return np.arctan2(cross, dot)


def compute_all_angles(
    world_vertices: np.ndarray,
    bond_connectivity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute all void angles (2*n_bonds,) and all block interior angles (n_blocks*4,).

    Uses a wrap-safe convention in [-pi/2, 3*pi/2) for void angles so obtuse voids (>180 deg)
    stay positive while overlapping/inverted voids (<0) stay strictly negative.
    Block interior angles are mapped to (-pi/2, 3*pi/2) similarly so inverted vertices stay < 0.
    """
    n_blocks, n_sides, _ = world_vertices.shape
    v_next = np.roll(world_vertices, shift=-1, axis=1)
    v_prev = np.roll(world_vertices, shift=1, axis=1)
    e_next = v_next - world_vertices
    e_prev = v_prev - world_vertices
    len_next = np.maximum(np.linalg.norm(e_next, axis=2, keepdims=True), 1e-15)
    len_prev = np.maximum(np.linalg.norm(e_prev, axis=2, keepdims=True), 1e-15)
    u1_all = e_next / len_next  # (n_blocks, n_sides, 2)
    u2_all = e_prev / len_prev  # (n_blocks, n_sides, 2)

    # All block interior angles
    u1_flat = u1_all.reshape(-1, 2)
    u2_flat = u2_all.reshape(-1, 2)
    raw_block = _angle_between_unit_vectors_vec(u1_flat, u2_flat)
    block_angles = np.where(raw_block < -0.5 * math.pi, raw_block + 2.0 * math.pi, raw_block)

    if len(bond_connectivity) == 0:
        return np.zeros((0,), dtype=np.float64), block_angles

    n1_id = bond_connectivity[:, 0]
    n2_id = bond_connectivity[:, 1]
    b1_u1 = u1_flat[n1_id]
    b1_u2 = u2_flat[n1_id]
    b2_u1 = u1_flat[n2_id]
    b2_u2 = u2_flat[n2_id]

    raw_v1 = _angle_between_unit_vectors_vec(b2_u2, b1_u1)
    raw_v2 = _angle_between_unit_vectors_vec(b1_u2, b2_u1)
    v1 = np.where(raw_v1 < -0.5 * math.pi, raw_v1 + 2.0 * math.pi, raw_v1)
    v2 = np.where(raw_v2 < -0.5 * math.pi, raw_v2 + 2.0 * math.pi, raw_v2)
    void_angles = np.concatenate((v1, v2))
    return void_angles, block_angles


def _segments_properly_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, eps: float = 1e-12
) -> bool:
    """Return True if closed segments AB and CD intersect (including collinear overlap)."""
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
        o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
    ):
        return True
    if abs(o1) <= eps and on_seg(a, c, b):
        return True
    if abs(o2) <= eps and on_seg(a, d, b):
        return True
    if abs(o3) <= eps and on_seg(c, a, d):
        return True
    if abs(o4) <= eps and on_seg(c, b, d):
        return True
    return False


def has_self_intersecting_quads(world_vertices: np.ndarray) -> list[int]:
    """Return indices of any quad blocks that are self-intersecting or have non-positive area."""
    bad: list[int] = []
    _, _, _, signed_areas = polygons_geometric_properties(world_vertices)
    for b in range(world_vertices.shape[0]):
        if signed_areas[b] <= 1e-12:
            bad.append(b)
            continue
        pts = world_vertices[b]
        # Opposite edges of a quad: (0,1) vs (2,3) and (1,2) vs (3,0)
        if _segments_properly_intersect(pts[0], pts[1], pts[2], pts[3]) or _segments_properly_intersect(
            pts[1], pts[2], pts[3], pts[0]
        ):
            bad.append(b)
    return bad


def build_quad_candidate(
    *,
    n1_blocks: int = 6,
    n2_blocks: int = 4,
    initial_angle_deg: float = 25.0,
    spacing: float = PAPER_PLA_SHIM_PARAMS["spacing"],
    bond_length: float | None = None,
    k_stretch: float = PAPER_PLA_SHIM_PARAMS["k_stretch"],
    k_shear: float = PAPER_PLA_SHIM_PARAMS["k_shear"],
    k_rot: float = PAPER_PLA_SHIM_PARAMS["k_rot"],
    density: float = PAPER_PLA_SHIM_PARAMS["density"],
    damping_ratio: float = PAPER_PLA_SHIM_PARAMS["damping_ratio"],
    amplitude: float | None = None,
    loading_rate: float = PAPER_PLA_SHIM_PARAMS["loading_rate"],
    input_delay: float | None = None,
    n_excited_blocks: int = 2,
    loaded_side: str = "left",
    input_shift: int = 0,
    n_blocks_clamped_corner: int | None = None,
    target_size: tuple[int, int] = (2, 2),
    target_shift: tuple[int, int] = (1, 1),
    simulation_time: float = 0.025,
    dt: float = 2.5e-5,
    use_contact: bool = False,
    k_contact: float | None = None,
    horizontal_shifts: np.ndarray | list[Any] | None = None,
    vertical_shifts: np.ndarray | list[Any] | None = None,
    design_name: str = "rotated_square_25deg",
) -> dict[str, Any]:
    """Construct a complete raw candidate dict for DifFlexNM2024Pack."""
    bl = float(bond_length) if bond_length is not None else 0.15 * float(spacing)
    amp = float(amplitude) if amplitude is not None else 0.5 * float(spacing)
    delay = float(input_delay) if input_delay is not None else 0.1 / float(loading_rate)
    clamped = (
        int(n_blocks_clamped_corner)
        if n_blocks_clamped_corner is not None
        else (2 if min(n1_blocks, n2_blocks) >= 8 else 1)
    )

    if horizontal_shifts is None or vertical_shifts is None:
        h_s, v_s = rotated_square_shifts(
            n1_blocks=n1_blocks,
            n2_blocks=n2_blocks,
            spacing=spacing,
            bond_length=bl,
            angle_rad=math.radians(initial_angle_deg),
        )
    else:
        h_s = np.asarray(horizontal_shifts, dtype=np.float64)
        v_s = np.asarray(vertical_shifts, dtype=np.float64)

    return {
        "design_name": design_name,
        "n1_blocks": int(n1_blocks),
        "n2_blocks": int(n2_blocks),
        "spacing": float(spacing),
        "bond_length": bl,
        "horizontal_shifts": h_s.tolist(),
        "vertical_shifts": v_s.tolist(),
        "k_stretch": float(k_stretch),
        "k_shear": float(k_shear),
        "k_rot": float(k_rot),
        "density": float(density),
        "damping_ratio": float(damping_ratio),
        "amplitude": amp,
        "loading_rate": float(loading_rate),
        "input_delay": delay,
        "n_excited_blocks": int(n_excited_blocks),
        "loaded_side": str(loaded_side),
        "input_shift": int(input_shift),
        "n_blocks_clamped_corner": clamped,
        "target_size": [int(target_size[0]), int(target_size[1])],
        "target_shift": [int(target_shift[0]), int(target_shift[1])],
        "simulation_time": float(simulation_time),
        "dt": float(dt),
        "use_contact": bool(use_contact),
        "k_contact": float(k_contact) if k_contact is not None else float(k_rot),
    }
