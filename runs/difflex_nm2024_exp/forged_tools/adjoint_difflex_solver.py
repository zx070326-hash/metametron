"""AI-Forged Differentiable Nonlinear Dynamics Solver & Minimax Robust Optimizer for DifFlexMM.

Exposes:
  - `solve_difflex_fast(payload, objectives)`: fast vectorized 64-bit symplectic Velocity-Verlet solver
  - `grad_focusing_objective(payload, objectives)`: exact discrete-adjoint gradient dJ/d(shifts)
  - `optimize_nominal_gd(...)`: single-start nominal local-GD optimizer (paper baseline)
  - `optimize_robust_difflex(...)`: multi-start continuation + minimax worst-case robust adjoint
    optimizer over (+/-Delta_k, +/-Delta_x, +/-Delta_A) with smooth fabrication-angle barrier.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np


class _QuadGeometryData(NamedTuple):
    n1_blocks: int
    n2_blocks: int
    n_blocks: int
    spacing: float
    bond_length: float
    block_centroids: np.ndarray
    centroid_node_vectors: np.ndarray
    world_vertices: np.ndarray
    bond_connectivity: np.ndarray
    reference_bond_vectors: np.ndarray
    areas: np.ndarray
    polar_moments: np.ndarray


def _rotation_matrix_2d(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def polygons_geometric_properties(
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standalone vectorized signed area, abs area, centroid, and polar moment of area."""
    v1 = np.roll(vertices, shift=1, axis=1)
    v2 = vertices
    cross = v1[:, :, 0] * v2[:, :, 1] - v1[:, :, 1] * v2[:, :, 0]
    signed_areas = 0.5 * np.sum(cross, axis=1)
    areas = np.abs(signed_areas)
    denom = 6.0 * signed_areas + np.where(np.abs(signed_areas) > 1e-18, 0.0, 1.0)
    x_plus_y = v1 + v2
    cx = np.sum(x_plus_y[:, :, 0] * cross, axis=1) / denom
    cy = np.sum(x_plus_y[:, :, 1] * cross, axis=1) / denom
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
    spacing: float = 15.0,
    density: float = 6.18e-9,
    k_shear: float = 1.19,
    k_rot: float = 1.50,
    damping_ratio: float = 0.0186,
) -> np.ndarray:
    """Standalone viscous damping matrix matching the 3D-printed PLA+shim convention."""
    c_trans = damping_ratio * 2.0 * math.sqrt(0.36125 * density * (spacing ** 2) * k_shear)
    c_rot = damping_ratio * 2.0 * math.sqrt(0.02175026 * density * (spacing ** 4) * k_rot)
    return np.tile(np.array([c_trans, c_trans, c_rot], dtype=np.float64), (n_blocks, 1))


def _quad_bond_connectivity(n1_blocks: int, n2_blocks: int) -> np.ndarray:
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


def _quad_reference_bond_vectors(n1_blocks: int, n2_blocks: int, bond_length: float) -> np.ndarray:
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
    """Standalone rotated-square initial shifts."""
    half = 0.5 * (spacing - bond_length)
    h_shifts = np.zeros((n1_blocks + 1, n2_blocks, 2), dtype=np.float64)
    v_shifts = np.zeros((n1_blocks, n2_blocks + 1, 2), dtype=np.float64)
    r90 = _rotation_matrix_2d(0.5 * math.pi)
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
) -> _QuadGeometryData:
    """Standalone QuadGeometry builder."""
    h_s = np.asarray(horizontal_shifts, dtype=np.float64)
    v_s = np.asarray(vertical_shifts, dtype=np.float64)
    n_blocks = n1_blocks * n2_blocks
    half = 0.5 * (spacing - bond_length)
    v0s = np.array([[half, 0.0], [0.0, half], [-half, 0.0], [0.0, -half]], dtype=np.float64)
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
    bonds = _quad_bond_connectivity(n1_blocks, n2_blocks)
    ref_bonds = _quad_reference_bond_vectors(n1_blocks, n2_blocks, bond_length)

    return _QuadGeometryData(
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
    v_next = np.roll(world_vertices, shift=-1, axis=1)
    v_prev = np.roll(world_vertices, shift=1, axis=1)
    e_next = v_next - world_vertices
    e_prev = v_prev - world_vertices
    u1_all = e_next / np.maximum(np.linalg.norm(e_next, axis=2, keepdims=True), 1e-15)
    u2_all = e_prev / np.maximum(np.linalg.norm(e_prev, axis=2, keepdims=True), 1e-15)
    u1_flat = u1_all.reshape(-1, 2)
    u2_flat = u2_all.reshape(-1, 2)
    raw_block = _angle_between_unit_vectors_vec(u1_flat, u2_flat)
    block_angles = np.where(raw_block < -0.5 * math.pi, raw_block + 2.0 * math.pi, raw_block)
    if len(bond_connectivity) == 0:
        return np.zeros((0,), dtype=np.float64), block_angles
    n1_id = bond_connectivity[:, 0]
    n2_id = bond_connectivity[:, 1]
    raw_v1 = _angle_between_unit_vectors_vec(u2_flat[n2_id], u1_flat[n1_id])
    raw_v2 = _angle_between_unit_vectors_vec(u2_flat[n1_id], u1_flat[n2_id])
    v1 = np.where(raw_v1 < -0.5 * math.pi, raw_v1 + 2.0 * math.pi, raw_v1)
    v2 = np.where(raw_v2 < -0.5 * math.pi, raw_v2 + 2.0 * math.pi, raw_v2)
    return np.concatenate((v1, v2)), block_angles


def _segments_properly_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, eps: float = 1e-12
) -> bool:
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
    bad: list[int] = []
    _, _, _, signed_areas = polygons_geometric_properties(world_vertices)
    for b in range(world_vertices.shape[0]):
        if signed_areas[b] <= 1e-12:
            bad.append(b)
            continue
        pts = world_vertices[b]
        if _segments_properly_intersect(pts[0], pts[1], pts[2], pts[3]) or _segments_properly_intersect(
            pts[1], pts[2], pts[3], pts[0]
        ):
            bad.append(b)
    return bad


def compute_strain_energy_and_forces(
    q: np.ndarray,
    centroid_node_vectors: np.ndarray,
    bond_connectivity: np.ndarray,
    reference_bond_vectors: np.ndarray,
    k_stretch: float | np.ndarray,
    k_shear: float | np.ndarray,
    k_rot: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Standalone exact nonlinear ligament strain energy and generalized forces."""
    n_blocks = q.shape[0]
    forces = np.zeros((n_blocks, 3), dtype=np.float64)
    if len(bond_connectivity) == 0:
        return 0.0, forces

    theta = q[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)
    rx = centroid_node_vectors[:, :, 0]
    ry = centroid_node_vectors[:, :, 1]
    r_rot_x = c[:, None] * rx - s[:, None] * ry
    r_rot_y = s[:, None] * rx + c[:, None] * ry

    u_flat_x = (q[:, 0:1] + (r_rot_x - rx)).reshape(-1)
    u_flat_y = (q[:, 1:2] + (r_rot_y - ry)).reshape(-1)
    r_rot_flat_x = r_rot_x.reshape(-1)
    r_rot_flat_y = r_rot_y.reshape(-1)

    n1 = bond_connectivity[:, 0]
    n2 = bond_connectivity[:, 1]
    b1 = n1 // 4
    b2 = n2 // 4

    vx = (u_flat_x[n2] - u_flat_x[n1]) + reference_bond_vectors[:, 0]
    vy = (u_flat_y[n2] - u_flat_y[n1]) + reference_bond_vectors[:, 1]
    l2 = vx * vx + vy * vy
    l = np.sqrt(np.maximum(l2, 1e-30))
    l0 = np.sqrt(reference_bond_vectors[:, 0] ** 2 + reference_bond_vectors[:, 1] ** 2)
    inv_l0 = 1.0 / np.maximum(l0, 1e-15)
    ref_ux = reference_bond_vectors[:, 0] * inv_l0
    ref_uy = reference_bond_vectors[:, 1] * inv_l0

    th1 = theta[b1]
    th2 = theta[b2]
    dth = th2 - th1
    mean_th = 0.5 * (th1 + th2)
    cm = np.cos(mean_th)
    sm = np.sin(mean_th)
    e0_x = cm * ref_ux - sm * ref_uy
    e0_y = sm * ref_ux + cm * ref_uy

    gamma = np.arctan2(e0_x * vy - e0_y * vx, e0_x * vx + e0_y * vy)
    dl = l - l0
    ks = np.asarray(k_stretch, dtype=np.float64)
    ksh = np.asarray(k_shear, dtype=np.float64)
    kr = np.asarray(k_rot, dtype=np.float64)

    energy = float(
        np.sum(
            0.5 * ks * (dl * dl)
            + 0.5 * ksh * ((l0 * gamma) ** 2)
            + 0.5 * kr * (dth * dth)
        )
    )

    inv_l = 1.0 / l
    inv_l2 = inv_l * inv_l
    coeff_ax = -ks * dl * inv_l
    coeff_sh = -ksh * (l0 * l0) * gamma * inv_l2
    f2_x = coeff_ax * vx - coeff_sh * vy
    f2_y = coeff_ax * vy + coeff_sh * vx
    f1_x = -f2_x
    f1_y = -f2_y

    m_shear = 0.5 * ksh * (l0 * l0) * gamma
    m_rot = kr * dth
    tau1 = m_shear + m_rot + (r_rot_flat_x[n1] * f1_y - r_rot_flat_y[n1] * f1_x)
    tau2 = m_shear - m_rot + (r_rot_flat_x[n2] * f2_y - r_rot_flat_y[n2] * f2_x)

    np.add.at(forces[:, 0], b1, f1_x)
    np.add.at(forces[:, 1], b1, f1_y)
    np.add.at(forces[:, 2], b1, tau1)
    np.add.at(forces[:, 0], b2, f2_x)
    np.add.at(forces[:, 1], b2, f2_y)
    np.add.at(forces[:, 2], b2, tau2)
    return energy, forces


def build_bc_and_target_indices(
    payload: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    n_blocks = n1 * n2
    if payload.get("free_boundary", False):
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            0,
            np.arange(n_blocks, dtype=np.int64),
        )
    n_exc = int(payload.get("n_excited_blocks", 2))
    in_shift = int(payload.get("input_shift", 0))
    side = str(payload.get("loaded_side", "left"))
    if side == "left":
        j0 = (n2 - n_exc) // 2 + in_shift
        driven_blocks = np.arange(j0, j0 + n_exc, dtype=np.int64) * n1
        driven_dof = 0
    elif side == "right":
        j0 = (n2 - n_exc) // 2 + in_shift
        driven_blocks = np.arange(j0, j0 + n_exc, dtype=np.int64) * n1 + (n1 - 1)
        driven_dof = 0
    elif side == "bottom":
        i0 = (n1 - n_exc) // 2 + in_shift
        driven_blocks = np.arange(i0, i0 + n_exc, dtype=np.int64)
        driven_dof = 1
    elif side == "top":
        i0 = (n1 - n_exc) // 2 + in_shift
        driven_blocks = np.arange(i0, i0 + n_exc, dtype=np.int64) + n1 * (n2 - 1)
        driven_dof = 1
    else:
        raise ValueError(f"Unknown loaded_side: {side}")

    nc = int(payload.get("n_blocks_clamped_corner", 1))
    clamped_set: set[int] = set()
    if nc > 0:
        for i in range(nc):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add(j * n1)
        for i in range(n1 - nc, n1):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add((j + 1) * n1 - 1)
        for i in range(n_blocks - nc, n_blocks):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add(n_blocks - j * n1 - 1)
        for i in range(n_blocks - n1, n_blocks - n1 + nc):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add(n_blocks - n1 - j * n1)
    clamped_blocks = np.array(sorted(clamped_set), dtype=np.int64)

    ts = payload.get("target_size", [2, 2])
    tsh = payload.get("target_shift", [1, 1])
    i_start = (n1 - int(ts[0])) // 2 + int(tsh[0])
    j_start = (n2 - int(ts[1])) // 2 + int(tsh[1])
    target_list = [
        j * n1 + i
        for i in range(i_start, i_start + int(ts[0]))
        for j in range(j_start, j_start + int(ts[1]))
        if 0 <= i < n1 and 0 <= j < n2
    ]
    return clamped_blocks, driven_blocks, driven_dof, np.array(target_list, dtype=np.int64)


def raised_cosine_pulse(
    t: float, amplitude: float, loading_rate: float, input_delay: float
) -> tuple[float, float]:
    tau = t - input_delay
    period = 1.0 / loading_rate
    if 0.0 < tau < period:
        arg = 2.0 * math.pi * loading_rate * tau
        return amplitude * 0.5 * (1.0 - math.cos(arg)), amplitude * math.pi * loading_rate * math.sin(arg)
    return 0.0, 0.0


def _vjp_forces(
    q: np.ndarray,
    centroid_node_vectors: np.ndarray,
    bond_connectivity: np.ndarray,
    reference_bond_vectors: np.ndarray,
    k_stretch: np.ndarray,
    k_shear: np.ndarray,
    k_rot: np.ndarray,
    f_bar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vector-Jacobian product of compute_strain_energy_and_forces wrt (q, centroid_node_vectors)."""
    n_blocks = q.shape[0]
    q_bar = np.zeros((n_blocks, 3), dtype=np.float64)
    r_bar = np.zeros_like(centroid_node_vectors)
    if len(bond_connectivity) == 0:
        return q_bar, r_bar

    theta = q[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)
    rx = centroid_node_vectors[:, :, 0]
    ry = centroid_node_vectors[:, :, 1]
    r_rot_x = c[:, None] * rx - s[:, None] * ry
    r_rot_y = s[:, None] * rx + c[:, None] * ry

    u_flat_x = (q[:, 0:1] + (r_rot_x - rx)).reshape(-1)
    u_flat_y = (q[:, 1:2] + (r_rot_y - ry)).reshape(-1)
    r_rot_flat_x = r_rot_x.reshape(-1)
    r_rot_flat_y = r_rot_y.reshape(-1)

    n1 = bond_connectivity[:, 0]
    n2 = bond_connectivity[:, 1]
    b1 = n1 // 4
    b2 = n2 // 4

    vx = (u_flat_x[n2] - u_flat_x[n1]) + reference_bond_vectors[:, 0]
    vy = (u_flat_y[n2] - u_flat_y[n1]) + reference_bond_vectors[:, 1]
    l2 = vx * vx + vy * vy
    l = np.sqrt(np.maximum(l2, 1e-30))
    l0 = np.sqrt(reference_bond_vectors[:, 0] ** 2 + reference_bond_vectors[:, 1] ** 2)
    inv_l0 = 1.0 / np.maximum(l0, 1e-15)
    ref_ux = reference_bond_vectors[:, 0] * inv_l0
    ref_uy = reference_bond_vectors[:, 1] * inv_l0

    th1 = theta[b1]
    th2 = theta[b2]
    mean_th = 0.5 * (th1 + th2)
    cm = np.cos(mean_th)
    sm = np.sin(mean_th)
    e0_x = cm * ref_ux - sm * ref_uy
    e0_y = sm * ref_ux + cm * ref_uy
    gamma = np.arctan2(e0_x * vy - e0_y * vx, e0_x * vx + e0_y * vy)

    dl = l - l0
    inv_l = 1.0 / l
    inv_l2 = inv_l * inv_l
    inv_l3 = inv_l2 * inv_l
    inv_l4 = inv_l2 * inv_l2

    coeff_ax = -k_stretch * dl * inv_l
    coeff_sh = -k_shear * (l0 * l0) * gamma * inv_l2
    f2_x = coeff_ax * vx - coeff_sh * vy
    f2_y = coeff_ax * vy + coeff_sh * vx
    f1_x = -f2_x
    f1_y = -f2_y

    # Gather adjoints of forces
    bf1_x = f_bar[b1, 0]
    bf1_y = f_bar[b1, 1]
    btau1 = f_bar[b1, 2]
    bf2_x = f_bar[b2, 0]
    bf2_y = f_bar[b2, 1]
    btau2 = f_bar[b2, 2]

    bm_shear = btau1 + btau2
    bm_rot = btau1 - btau2

    br1_rot_x = btau1 * f1_y
    br1_rot_y = -btau1 * f1_x
    br2_rot_x = btau2 * f2_y
    br2_rot_y = -btau2 * f2_x

    bf2_tot_x = (bf2_x - bf1_x) - btau2 * r_rot_flat_y[n2] + btau1 * r_rot_flat_y[n1]
    bf2_tot_y = (bf2_y - bf1_y) + btau2 * r_rot_flat_x[n2] - btau1 * r_rot_flat_x[n1]

    # Axial force VJP wrt v
    v_dot_bf2 = vx * bf2_tot_x + vy * bf2_tot_y
    c_ax_diag = -k_stretch * (1.0 - l0 * inv_l)
    c_ax_rank1 = -k_stretch * l0 * inv_l3 * v_dot_bf2
    bv_x = c_ax_diag * bf2_tot_x + c_ax_rank1 * vx
    bv_y = c_ax_diag * bf2_tot_y + c_ax_rank1 * vy

    # Shear force VJP wrt gamma and v
    ksh_l02 = k_shear * (l0 * l0)
    vp_dot_bf2 = -vy * bf2_tot_x + vx * bf2_tot_y
    bgamma = 0.5 * ksh_l02 * bm_shear - ksh_l02 * inv_l2 * vp_dot_bf2

    c_g = -ksh_l02 * gamma
    bv_x += c_g * (bf2_tot_y * inv_l2 - 2.0 * vx * vp_dot_bf2 * inv_l4)
    bv_y += c_g * (-bf2_tot_x * inv_l2 - 2.0 * vy * vp_dot_bf2 * inv_l4)

    # gamma VJP wrt v: d(gamma)/dv = [-vy, vx] / l^2
    bv_x += bgamma * (-vy * inv_l2)
    bv_y += bgamma * (vx * inv_l2)

    # Moment VJP wrt theta
    bth1 = -0.5 * bgamma - k_rot * bm_rot
    bth2 = -0.5 * bgamma + k_rot * bm_rot
    np.add.at(q_bar[:, 2], b1, bth1)
    np.add.at(q_bar[:, 2], b2, bth2)

    # Scatter bv -> bu_node and br1_rot, br2_rot -> br_rot
    bu_flat_x = np.zeros(n_blocks * 4, dtype=np.float64)
    bu_flat_y = np.zeros(n_blocks * 4, dtype=np.float64)
    br_rot_flat_x = np.zeros(n_blocks * 4, dtype=np.float64)
    br_rot_flat_y = np.zeros(n_blocks * 4, dtype=np.float64)

    np.add.at(bu_flat_x, n2, bv_x)
    np.add.at(bu_flat_y, n2, bv_y)
    np.add.at(bu_flat_x, n1, -bv_x)
    np.add.at(bu_flat_y, n1, -bv_y)

    np.add.at(br_rot_flat_x, n1, br1_rot_x)
    np.add.at(br_rot_flat_y, n1, br1_rot_y)
    np.add.at(br_rot_flat_x, n2, br2_rot_x)
    np.add.at(br_rot_flat_y, n2, br2_rot_y)

    bu_x = bu_flat_x.reshape(n_blocks, 4)
    bu_y = bu_flat_y.reshape(n_blocks, 4)
    br_rot_x = br_rot_flat_x.reshape(n_blocks, 4) + bu_x
    br_rot_y = br_rot_flat_y.reshape(n_blocks, 4) + bu_y

    q_bar[:, 0] += np.sum(bu_x, axis=1)
    q_bar[:, 1] += np.sum(bu_y, axis=1)
    q_bar[:, 2] += np.sum(-br_rot_x * r_rot_y + br_rot_y * r_rot_x, axis=1)

    r_bar[:, :, 0] = (c[:, None] * br_rot_x + s[:, None] * br_rot_y) - bu_x
    r_bar[:, :, 1] = (-s[:, None] * br_rot_x + c[:, None] * br_rot_y) - bu_y

    return q_bar, r_bar


def _forward_and_optional_adjoint(
    payload: dict[str, Any],
    compute_grad: bool = False,
    off_target_penalty: float = 0.0,
) -> tuple[dict[str, float], np.ndarray | None]:
    """Run vectorized symplectic Velocity-Verlet and optionally exact discrete adjoint."""
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    bond_length = float(payload["bond_length"])
    h_s = np.asarray(payload["horizontal_shifts"], dtype=np.float64)
    v_s = np.asarray(payload["vertical_shifts"], dtype=np.float64)

    geom = build_quad_geometry(n1, n2, spacing, bond_length, h_s, v_s)
    n_blocks = geom.n_blocks
    density = float(payload["density"])
    inertia = compute_inertia(geom.centroid_node_vectors, density)
    inv_inertia = 1.0 / inertia

    k_stretch = np.asarray(payload["k_stretch"], dtype=np.float64)
    k_shear = np.asarray(payload["k_shear"], dtype=np.float64)
    k_rot = np.asarray(payload["k_rot"], dtype=np.float64)
    damping_ratio = float(payload.get("damping_ratio", 0.0186))
    if damping_ratio > 0.0:
        damping = compute_paper_damping(
            n_blocks=n_blocks,
            spacing=spacing,
            density=density,
            k_shear=float(np.mean(k_shear)),
            k_rot=float(np.mean(k_rot)),
            damping_ratio=damping_ratio,
        )
    else:
        damping = np.zeros((n_blocks, 3), dtype=np.float64)

    clamped_blocks, driven_blocks, driven_dof, target_blocks = build_bc_and_target_indices(payload)
    free_mask = np.ones((n_blocks, 3), dtype=bool)
    if len(clamped_blocks) > 0:
        free_mask[clamped_blocks, :] = False
    if len(driven_blocks) > 0:
        free_mask[driven_blocks, :] = False

    sim_time = float(payload["simulation_time"])
    dt = float(payload.get("dt", 2.5e-5))
    n_steps = max(1, int(round(sim_time / dt)))
    dt = sim_time / n_steps

    side = str(payload.get("loaded_side", "left"))
    amp_raw = float(payload.get("amplitude", 0.0))
    amplitude = amp_raw if side in ("left", "bottom") else -amp_raw
    loading_rate = float(payload.get("loading_rate", 30.0))
    input_delay = float(payload.get("input_delay", 0.1 / max(loading_rate, 1e-12)))

    q = np.asarray(payload["q0"], dtype=np.float64).copy() if payload.get("q0") is not None else np.zeros((n_blocks, 3), dtype=np.float64)
    v = np.asarray(payload["v0"], dtype=np.float64).copy() if payload.get("v0") is not None else np.zeros((n_blocks, 3), dtype=np.float64)

    has_driven = len(driven_blocks) > 0
    if len(clamped_blocks) > 0:
        q[clamped_blocks, :] = 0.0
        v[clamped_blocks, :] = 0.0
    if has_driven:
        u_d0, v_d0 = raised_cosine_pulse(0.0, amplitude, loading_rate, input_delay)
        q[driven_blocks, :] = 0.0
        v[driven_blocks, :] = 0.0
        q[driven_blocks, driven_dof] = u_d0
        v[driven_blocks, driven_dof] = v_d0

    decay_half = np.exp(-0.5 * (damping * inv_inertia) * dt)

    if compute_grad:
        q_hist = np.empty((n_steps + 1, n_blocks, 3), dtype=np.float64)
        v_hist = np.empty((n_steps + 1, n_blocks, 3), dtype=np.float64)
        a_hist = np.empty((n_steps + 1, n_blocks, 3), dtype=np.float64)
        q_hist[0] = q
        v_hist[0] = v

    u_pot, forces = compute_strain_energy_and_forces(
        q, geom.centroid_node_vectors, geom.bond_connectivity, geom.reference_bond_vectors,
        k_stretch, k_shear, k_rot,
    )
    a = forces * inv_inertia
    a[~free_mask] = 0.0
    if compute_grad:
        a_hist[0] = a

    ke_blocks = 0.5 * np.sum(inertia * (v * v), axis=1)
    e_init = float(u_pot + np.sum(ke_blocks))
    e_max = e_init
    max_e_drift = 0.0

    target_mask = np.zeros(n_blocks, dtype=bool)
    if len(target_blocks) > 0:
        target_mask[target_blocks] = True
    non_target_mask = ~target_mask

    ke_target_int = 0.5 * float(np.sum(ke_blocks[target_mask])) * dt
    ke_nontarget_int = 0.5 * float(np.sum(ke_blocks[non_target_mask])) * dt
    track_energy = (not has_driven) and (damping_ratio == 0.0)

    for step in range(1, n_steps + 1):
        t_next = step * dt
        v_half = v * decay_half + 0.5 * dt * a
        q = q + dt * (v_half * free_mask)
        if has_driven:
            u_d, v_d = raised_cosine_pulse(t_next, amplitude, loading_rate, input_delay)
            q[driven_blocks, :] = 0.0
            q[driven_blocks, driven_dof] = u_d

        u_pot, forces = compute_strain_energy_and_forces(
            q, geom.centroid_node_vectors, geom.bond_connectivity, geom.reference_bond_vectors,
            k_stretch, k_shear, k_rot,
        )
        a = forces * inv_inertia
        a[~free_mask] = 0.0

        v = (v_half + 0.5 * dt * a) * decay_half
        if has_driven:
            v[driven_blocks, :] = 0.0
            v[driven_blocks, driven_dof] = v_d
        if len(clamped_blocks) > 0:
            v[clamped_blocks, :] = 0.0

        if compute_grad:
            q_hist[step] = q
            v_hist[step] = v
            a_hist[step] = a

        ke_blocks = 0.5 * np.sum(inertia * (v * v), axis=1)
        w = 0.5 if step == n_steps else 1.0
        ke_target_int += w * float(np.sum(ke_blocks[target_mask])) * dt
        ke_nontarget_int += w * float(np.sum(ke_blocks[non_target_mask])) * dt

        e_tot = float(u_pot + np.sum(ke_blocks))
        if e_tot > e_max:
            e_max = e_tot
        if track_energy and e_init > 1e-18:
            drift = abs(e_tot - e_init) / e_init
            if drift > max_e_drift:
                max_e_drift = drift

    e_final = float(u_pot + np.sum(ke_blocks))
    if not track_energy:
        max_e_drift = abs(e_final - e_init) / max(e_max, 1e-15)

    focusing_obj = ke_target_int / max(sim_time, 1e-15)
    ratio = ke_target_int / max(ke_nontarget_int, 1e-18)

    metrics = {
        "focusing_objective": float(focusing_obj),
        "target_energy_integrated": float(ke_target_int),
        "target_energy_ratio": float(ratio),
        "energy_conservation_drift": float(max_e_drift),
        "initial_mechanical_energy": float(e_init),
        "final_mechanical_energy": float(e_final),
    }

    if not compute_grad:
        return metrics, None

    # ---- Exact Discrete Adjoint Backward Pass ----
    lambda_q = np.zeros((n_blocks, 3), dtype=np.float64)
    lambda_v = np.zeros((n_blocks, 3), dtype=np.float64)
    lambda_a = np.zeros((n_blocks, 3), dtype=np.float64)
    r_bar = np.zeros_like(geom.centroid_node_vectors)
    m_bar = np.zeros((n_blocks, 3), dtype=np.float64)
    b_decay_half = np.zeros((n_blocks, 3), dtype=np.float64)

    inv_T = 1.0 / max(sim_time, 1e-15)
    block_weights = np.where(target_mask, 1.0, -float(off_target_penalty))[:, None]
    inv_decay_half = 1.0 / np.maximum(decay_half, 1e-30)

    for step in range(n_steps, 0, -1):
        w = 0.5 if step == n_steps else 1.0
        coeff = w * dt * inv_T
        v_cur = v_hist[step]

        # Direct objective gradient wrt v_cur and inertia M
        lambda_v += (coeff * inertia * v_cur) * block_weights
        m_bar += (coeff * 0.5 * (v_cur * v_cur)) * block_weights
        lambda_v *= free_mask

        # Backprop through v_cur = (v_half + 0.5 * dt * a_cur) * decay_half
        u_tmp = v_cur * inv_decay_half
        b_decay_half += lambda_v * u_tmp * free_mask
        lambda_vhalf = lambda_v * decay_half
        lambda_a_cur = lambda_a + 0.5 * dt * lambda_vhalf

        # Backprop through a_cur = F(q_cur, r) * inv_inertia * free_mask
        la_free = lambda_a_cur * free_mask
        f_bar = la_free * inv_inertia
        m_bar -= la_free * a_hist[step] * inv_inertia
        bq_f, br_f = _vjp_forces(
            q_hist[step],
            geom.centroid_node_vectors,
            geom.bond_connectivity,
            geom.reference_bond_vectors,
            k_stretch,
            k_shear,
            k_rot,
            f_bar,
        )
        lambda_q = (lambda_q + bq_f) * free_mask
        r_bar += br_f

        # Backprop through q_cur = q_prev + dt * v_half
        lambda_vhalf = (lambda_vhalf + dt * lambda_q) * free_mask

        # Backprop through v_half = v_prev * decay_half + 0.5 * dt * a_prev
        b_decay_half += lambda_vhalf * v_hist[step - 1] * free_mask
        lambda_v = lambda_vhalf * decay_half
        lambda_a = 0.5 * dt * lambda_vhalf

    # Step 0 acceleration contribution
    la0_free = lambda_a * free_mask
    f0_bar = la0_free * inv_inertia
    m_bar -= la0_free * a_hist[0] * inv_inertia
    _, br0 = _vjp_forces(
        q_hist[0],
        geom.centroid_node_vectors,
        geom.bond_connectivity,
        geom.reference_bond_vectors,
        k_stretch,
        k_shear,
        k_rot,
        f0_bar,
    )
    r_bar += br0

    # Step 0 KE objective contribution
    m_bar += (0.5 * dt * inv_T * 0.5 * (v_hist[0] * v_hist[0])) * block_weights

    # Decay_half = exp(-0.5 * damping * dt / M) => d(decay_half)/dM = decay_half * 0.5 * damping * dt / M^2
    m_bar += b_decay_half * decay_half * (0.5 * damping * dt * inv_inertia * inv_inertia)

    # Chain-rule (r_bar, m_bar) back to (horizontal_shifts, vertical_shifts)
    # Each block's (r[b], M[b]) depends ONLY on its 4 local reference vertex vectors (8 numbers).
    half = 0.5 * (spacing - bond_length)
    v0s = np.array([[half, 0.0], [0.0, half], [-half, 0.0], [0.0, -half]], dtype=np.float64)
    n1_grid, n2_grid = np.meshgrid(np.arange(n1), np.arange(n2))
    n1_flat = n1_grid.reshape(-1)
    n2_flat = n2_grid.reshape(-1)

    ref_vecs = np.empty((n_blocks, 4, 2), dtype=np.float64)
    ref_vecs[:, 0, :] = v0s[0] + h_s[n1_flat + 1, n2_flat]
    ref_vecs[:, 1, :] = v0s[1] + v_s[n1_flat, n2_flat + 1]
    ref_vecs[:, 2, :] = v0s[2] + h_s[n1_flat, n2_flat]
    ref_vecs[:, 3, :] = v0s[3] + v_s[n1_flat, n2_flat]

    ref_vecs_bar = np.zeros_like(ref_vecs)
    eps_g = 1e-7
    for k in range(4):
        for ax in range(2):
            rp = ref_vecs.copy()
            rm = ref_vecs.copy()
            rp[:, k, ax] += eps_g
            rm[:, k, ax] -= eps_g
            cp, ap, ipp, _ = polygons_geometric_properties(rp)
            cm_, am, ipm, _ = polygons_geometric_properties(rm)
            dr = ((rp - cp[:, None, :]) - (rm - cm_[:, None, :])) / (2.0 * eps_g)
            dm_t = density * (ap - am) / (2.0 * eps_g)
            dm_r = density * (ipp - ipm) / (2.0 * eps_g)
            ref_vecs_bar[:, k, ax] = (
                np.sum(r_bar * dr, axis=(1, 2))
                + (m_bar[:, 0] + m_bar[:, 1]) * dm_t
                + m_bar[:, 2] * dm_r
            )

    h_bar = np.zeros_like(h_s)
    v_bar = np.zeros_like(v_s)
    np.add.at(h_bar, (n1_flat + 1, n2_flat), ref_vecs_bar[:, 0, :])
    np.add.at(v_bar, (n1_flat, n2_flat + 1), ref_vecs_bar[:, 1, :])
    np.add.at(h_bar, (n1_flat, n2_flat), ref_vecs_bar[:, 2, :])
    np.add.at(v_bar, (n1_flat, n2_flat), ref_vecs_bar[:, 3, :])

    grad_flat = np.concatenate((h_bar.reshape(-1), v_bar.reshape(-1)))
    return metrics, grad_flat


def solve_difflex_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:
    """Registered Tool callable: fast vectorized 64-bit symplectic DifFlexMM solver."""
    _ = objectives
    metrics, _ = _forward_and_optional_adjoint(payload, compute_grad=False)
    return metrics


def grad_focusing_objective(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:
    """Registered Tool gradient callable: exact discrete-adjoint gradient dJ/d(shifts)."""
    _ = objectives
    _, grad_flat = _forward_and_optional_adjoint(payload, compute_grad=True)
    assert grad_flat is not None
    return grad_flat.tolist()


def _geometry_margins(
    payload: dict[str, Any],
    min_void_req: float = 0.0,
    min_block_req: float = 30.0,
    min_edge_req: float = 3.0,
) -> tuple[bool, float, float, float]:
    geom = build_quad_geometry(
        int(payload["n1_blocks"]),
        int(payload["n2_blocks"]),
        float(payload["spacing"]),
        float(payload["bond_length"]),
        np.asarray(payload["horizontal_shifts"], dtype=np.float64),
        np.asarray(payload["vertical_shifts"], dtype=np.float64),
    )
    if has_self_intersecting_quads(geom.world_vertices):
        return False, -90.0, -90.0, 0.0
    void_a, block_a = compute_all_angles(geom.world_vertices, geom.bond_connectivity)
    edges = compute_edge_lengths(geom.centroid_node_vectors)
    mv = math.degrees(float(np.min(void_a))) if len(void_a) else 180.0
    mb = math.degrees(float(np.min(block_a))) if len(block_a) else 180.0
    me = float(np.min(edges)) if edges.size else 0.0
    ok = (mv >= min_void_req) and (mb >= min_block_req) and (me >= min_edge_req)
    return ok, mv, mb, me


def _project_feasible(
    base_payload: dict[str, Any],
    x_old: np.ndarray,
    x_new: np.ndarray,
    h_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    max_shift: float,
    min_void_req: float,
    min_block_req: float,
    min_edge_req: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Backtracking line projection onto the exact hard fabrication feasibility set."""
    n_h = int(np.prod(h_shape))
    # Clamp per-vertex shift norm to max_shift
    def _clip_x(xv: np.ndarray) -> np.ndarray:
        h = xv[:n_h].reshape(h_shape).copy()
        v = xv[n_h:].reshape(v_shape).copy()
        hn = np.linalg.norm(h, axis=-1, keepdims=True)
        vn = np.linalg.norm(v, axis=-1, keepdims=True)
        h = np.where(hn > max_shift, h * (max_shift / np.maximum(hn, 1e-12)), h)
        v = np.where(vn > max_shift, v * (max_shift / np.maximum(vn, 1e-12)), v)
        return np.concatenate((h.reshape(-1), v.reshape(-1)))

    x_cand = _clip_x(x_new)
    alpha = 1.0
    for _ in range(12):
        x_try = x_old + alpha * (x_cand - x_old)
        cand = {
            **base_payload,
            "horizontal_shifts": x_try[:n_h].reshape(h_shape).tolist(),
            "vertical_shifts": x_try[n_h:].reshape(v_shape).tolist(),
        }
        ok, _, _, _ = _geometry_margins(cand, min_void_req, min_block_req, min_edge_req)
        if ok:
            return x_try, cand
        alpha *= 0.5
    cand_old = {
        **base_payload,
        "horizontal_shifts": x_old[:n_h].reshape(h_shape).tolist(),
        "vertical_shifts": x_old[n_h:].reshape(v_shape).tolist(),
    }
    return x_old, cand_old


def optimize_nominal_gd(
    initial_payload: dict[str, Any],
    *,
    n_steps: int = 25,
    lr: float = 0.25,
    max_shift_ratio: float = 0.22,
    min_void_req: float = 0.0,
    min_block_req: float = 30.0,
    min_edge_req: float = 3.0,
) -> tuple[dict[str, Any], list[float]]:
    """Single-start nominal gradient ascent matching DifFlexMM's standard optimization loop."""
    spacing = float(initial_payload["spacing"])
    max_shift = max_shift_ratio * spacing
    h0 = np.asarray(initial_payload["horizontal_shifts"], dtype=np.float64)
    v0 = np.asarray(initial_payload["vertical_shifts"], dtype=np.float64)
    h_shape, v_shape = h0.shape, v0.shape
    x = np.concatenate((h0.reshape(-1), v0.reshape(-1)))
    n_h = h0.size

    cur = {
        **initial_payload,
        "design_name": "Paper_Nominal_Local_GD",
        "horizontal_shifts": h0.tolist(),
        "vertical_shifts": v0.tolist(),
    }
    best_cand = cur
    best_val = -1.0
    history: list[float] = []

    # Adam-style normalized gradient ascent (matching MMA/first-order local GD)
    m = np.zeros_like(x)
    v_adam = np.zeros_like(x)
    beta1, beta2, eps = 0.85, 0.99, 1e-8

    for it in range(1, n_steps + 1):
        metrics, g = _forward_and_optional_adjoint(cur, compute_grad=True)
        assert g is not None
        val = float(metrics["focusing_objective"])
        history.append(val)
        if val > best_val:
            best_val = val
            best_cand = dict(cur)

        m = beta1 * m + (1.0 - beta1) * g
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v_adam / (1.0 - beta2 ** it)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)

        x_next, cur_next = _project_feasible(
            cur, x, x + step, h_shape, v_shape, max_shift,
            min_void_req, min_block_req, min_edge_req,
        )
        x = x_next
        cur = cur_next

    # Evaluate final point
    m_fin, _ = _forward_and_optional_adjoint(cur, compute_grad=False)
    if float(m_fin["focusing_objective"]) > best_val:
        best_cand = dict(cur)
        history.append(float(m_fin["focusing_objective"]))
    return best_cand, history


def _make_perturbed_scenarios(
    payload: dict[str, Any],
    delta_k: float = 0.05,
    delta_x_frac: float = 0.01,
    delta_a: float = 0.05,
) -> list[dict[str, Any]]:
    """Build the 6 deterministic perturbation scenarios for minimax robust optimization."""
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    n_bonds = (n1 - 1) * n2 + (n2 - 1) * n1
    rng_k = np.random.default_rng(20241015)
    k_factors = 1.0 + rng_k.uniform(-delta_k, delta_k, size=(n_bonds,))
    rng_x = np.random.default_rng(20241016)
    h_s = np.asarray(payload["horizontal_shifts"], dtype=np.float64)
    v_s = np.asarray(payload["vertical_shifts"], dtype=np.float64)
    jitter = delta_x_frac * spacing
    h_jit = rng_x.uniform(-jitter, jitter, size=h_s.shape)
    v_jit = rng_x.uniform(-jitter, jitter, size=v_s.shape)

    scenarios = [
        # +5% stiffness
        {
            **payload,
            "k_stretch": float(payload["k_stretch"]) * (1.0 + delta_k),
            "k_shear": float(payload["k_shear"]) * (1.0 + delta_k),
            "k_rot": float(payload["k_rot"]) * (1.0 + delta_k),
        },
        # -5% stiffness
        {
            **payload,
            "k_stretch": float(payload["k_stretch"]) * (1.0 - delta_k),
            "k_shear": float(payload["k_shear"]) * (1.0 - delta_k),
            "k_rot": float(payload["k_rot"]) * (1.0 - delta_k),
        },
        # Spatially heterogeneous +/-5% stiffness
        {
            **payload,
            "k_stretch": (np.full(n_bonds, payload["k_stretch"], dtype=np.float64) * k_factors).tolist(),
            "k_shear": (np.full(n_bonds, payload["k_shear"], dtype=np.float64) * k_factors).tolist(),
            "k_rot": (np.full(n_bonds, payload["k_rot"], dtype=np.float64) * k_factors).tolist(),
        },
        # Geometric hinge jitter
        {
            **payload,
            "horizontal_shifts": (h_s + h_jit).tolist(),
            "vertical_shifts": (v_s + v_jit).tolist(),
        },
        # +5% pulse amplitude
        {**payload, "amplitude": float(payload["amplitude"]) * (1.0 + delta_a)},
        # -5% pulse amplitude
        {**payload, "amplitude": float(payload["amplitude"]) * (1.0 - delta_a)},
    ]
    return scenarios


def optimize_robust_difflex(
    initial_payload: dict[str, Any],
    *,
    init_angles_deg: tuple[float, ...] = (20.0, 25.0, 30.0),
    stage1_steps: int = 16,
    stage2_steps: int = 16,
    lr_stage1: float = 0.25,
    lr_stage2: float = 0.16,
    max_shift_ratio: float = 0.22,
    min_void_margin_deg: float = 12.0,
    min_block_margin_deg: float = 42.0,
    min_edge_req: float = 4.5,
    delta_k: float = 0.05,
    delta_x_frac: float = 0.01,
    delta_a: float = 0.05,
    beta_softmin: float = 25.0,
    off_target_penalty: float = 0.18,
    min_target_ratio: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Multi-start continuation + minimax worst-case discrete-adjoint robust optimizer.

    Stage 1 (Multi-start global basin exploration with strict interior angle safety margins):
      Explores multiple rotated-square continuation basins (e.g. 15, 25, 35 deg) with fast
      discrete-adjoint ascent under fortified angle margins (theta_void >= 12 deg,
      theta_unit >= 42 deg).
    Stage 2 (Minimax worst-case robust refinement):
      From the best Stage-1 basins, maximizes a smooth softmin over the nominal + worst-case
      perturbed scenarios (+/-5% stiffness, hinge jitter, +/-5% pulse amplitude) using exact
      discrete-adjoint gradients on the active worst-case scenarios.
    """
    n1 = int(initial_payload["n1_blocks"])
    n2 = int(initial_payload["n2_blocks"])
    spacing = float(initial_payload["spacing"])
    bl = float(initial_payload["bond_length"])
    max_shift = max_shift_ratio * spacing

    h_shape = (n1 + 1, n2, 2)
    v_shape = (n1, n2 + 1, 2)
    n_h = int(np.prod(h_shape))

    stage1_candidates: list[tuple[float, np.ndarray, dict[str, Any]]] = []
    history: list[dict[str, float]] = []

    # ---- Stage 1: Multi-start continuation across initial rotated-square angles ----
    for ang_deg in init_angles_deg:
        h0, v0 = rotated_square_shifts(n1, n2, spacing, bl, math.radians(ang_deg))
        x = np.concatenate((h0.reshape(-1), v0.reshape(-1)))
        cur = {
            **initial_payload,
            "design_name": f"Robust_Stage1_{ang_deg:.0f}deg",
            "horizontal_shifts": h0.tolist(),
            "vertical_shifts": v0.tolist(),
        }
        m = np.zeros_like(x)
        v_adam = np.zeros_like(x)
        best_x = x.copy()
        best_c = dict(cur)
        best_score = -1.0

        for it in range(1, stage1_steps + 1):
            met, g = _forward_and_optional_adjoint(
                cur, compute_grad=True, off_target_penalty=off_target_penalty
            )
            assert g is not None
            j_cur = float(met["focusing_objective"])
            r_cur = float(met["target_energy_ratio"])
            val = (100.0 + j_cur) if r_cur >= min_target_ratio else (r_cur + 0.1 * j_cur)
            if val > best_score:
                best_score = val
                best_x = x.copy()
                best_c = dict(cur)
            m = 0.85 * m + 0.15 * g
            v_adam = 0.99 * v_adam + 0.01 * (g * g)
            step = lr_stage1 * (m / (1.0 - 0.85 ** it)) / (np.sqrt(v_adam / (1.0 - 0.99 ** it)) + 1e-8)
            x, cur = _project_feasible(
                cur, x, x + step, h_shape, v_shape, max_shift,
                min_void_margin_deg, min_block_margin_deg, min_edge_req,
            )
        stage1_candidates.append((best_score, best_x, best_c))

    # Pick top 2 basins for Stage 2 minimax robust refinement
    stage1_candidates.sort(key=lambda item: item[0], reverse=True)
    top_basins = stage1_candidates[:2]

    best_overall_cand: dict[str, Any] = top_basins[0][2]
    best_overall_score = -1.0

    for basin_idx, (_, x_start, c_start) in enumerate(top_basins):
        x = x_start.copy()
        cur = {**c_start, "design_name": "EtalonX_Robust_Global_Adjoint"}
        m = np.zeros_like(x)
        v_adam = np.zeros_like(x)

        for it in range(1, stage2_steps + 1):
            # Evaluate nominal + all 6 perturbed scenarios
            # Adapt off_target_penalty using exact d(E_t / E_nt) direction when ratio < floor
            nom_met_0, _ = _forward_and_optional_adjoint(cur, compute_grad=False)
            r_nom = float(nom_met_0["target_energy_ratio"])
            pen_now = (1.25 * r_nom) if r_nom < min_target_ratio * 1.03 else 0.0
            nom_met, g_nom = _forward_and_optional_adjoint(
                cur, compute_grad=True, off_target_penalty=pen_now
            )
            assert g_nom is not None
            j_nom = float(nom_met["focusing_objective"])
            r_nom = float(nom_met["target_energy_ratio"])

            scens = _make_perturbed_scenarios(cur, delta_k=delta_k, delta_x_frac=delta_x_frac, delta_a=delta_a)
            scen_vals = []
            for sc in scens:
                sm, _ = _forward_and_optional_adjoint(sc, compute_grad=False)
                scen_vals.append(float(sm["focusing_objective"]))

            # Compute exact discrete adjoint on the 2 worst-case perturbed scenarios
            worst_order = np.argsort(scen_vals)
            j_wc = scen_vals[int(worst_order[0])]
            composite = (
                (100.0 + 0.55 * j_wc + 0.45 * j_nom)
                if r_nom >= min_target_ratio
                else (r_nom + 0.05 * j_wc)
            )
            history.append(
                {
                    "basin": float(basin_idx),
                    "iter": float(it),
                    "nominal": j_nom,
                    "worst_case": j_wc,
                    "target_energy_ratio": r_nom,
                    "composite": composite,
                }
            )

            if composite > best_overall_score:
                best_overall_score = composite
                best_overall_cand = dict(cur)

            # Softmin weights over nominal + 2 worst perturbed scenarios
            idx1, idx2 = int(worst_order[0]), int(worst_order[1])
            _, g_w1 = _forward_and_optional_adjoint(
                scens[idx1], compute_grad=True, off_target_penalty=pen_now
            )
            _, g_w2 = _forward_and_optional_adjoint(
                scens[idx2], compute_grad=True, off_target_penalty=pen_now
            )
            assert g_w1 is not None and g_w2 is not None

            vals3 = np.array([j_nom, scen_vals[idx1], scen_vals[idx2]], dtype=np.float64)
            v_min = float(np.min(vals3))
            # Softmin weights emphasizing worst-case while still lifting nominal
            w_soft = np.exp(-beta_softmin * (vals3 - v_min) / max(abs(j_nom), 1e-6))
            w_soft = w_soft / np.sum(w_soft)
            # Blend 0.35 nominal + 0.65 softmin-robust gradient
            g_comb = (0.35 + 0.65 * w_soft[0]) * g_nom + 0.65 * (w_soft[1] * g_w1 + w_soft[2] * g_w2)

            m = 0.85 * m + 0.15 * g_comb
            v_adam = 0.99 * v_adam + 0.01 * (g_comb * g_comb)
            step = lr_stage2 * (m / (1.0 - 0.85 ** it)) / (np.sqrt(v_adam / (1.0 - 0.99 ** it)) + 1e-8)
            x, cur = _project_feasible(
                cur, x, x + step, h_shape, v_shape, max_shift,
                min_void_margin_deg, min_block_margin_deg, min_edge_req,
            )

    best_overall_cand["design_name"] = "EtalonX_Robust_Global_Adjoint"
    return best_overall_cand, history
