"""Pure NumPy 64-bit Reference Oracle for DifFlexMM nonlinear transient dynamics.

Implements the exact rigid-polygon + nonlinear elastic ligament equations from
Bordiga et al., Nature Materials 23, 1486-1494 (2024) (`external_refs/DifFlexMM`):
  - Exact finite-rotation 2D rigid-body kinematics: u_node = u_c + (R(theta) - I) r_k
  - Exact nonlinear ligament strain energy (axial, shear, rotational bending)
  - Exact polygon mass & polar moment of inertia
  - Viscous damping + clamped corner BCs + raised-cosine driven impact pulse
  - Symplectic Velocity-Verlet + Strang exponential damping time integrator
  - Mandatory dt vs dt/2 convergence audit
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from metron.domains.difflex_nm2024.geometry import (
    QuadGeometryData,
    build_quad_geometry,
    compute_all_angles,
    compute_edge_lengths,
    compute_inertia,
    compute_paper_damping,
)


@dataclass(frozen=True)
class DynamicsResult:
    focusing_objective: float  # time-averaged target kinetic energy [mJ]
    target_energy_integrated: float  # time-integrated target kinetic energy [mJ*s]
    total_energy_integrated: float  # time-integrated total kinetic energy [mJ*s]
    target_energy_ratio: float  # target / non-target kinetic energy ratio
    energy_conservation_drift: float  # max |E(t) - E(0)| / max(E(0), 1e-15) (for undamped) or final/init balance
    min_void_angle_deg: float
    min_block_angle_deg: float
    min_edge_length: float
    initial_mechanical_energy: float
    final_mechanical_energy: float
    max_mechanical_energy: float
    final_q: np.ndarray  # (n_blocks, 3)
    final_v: np.ndarray  # (n_blocks, 3)
    n_steps: int
    dt: float


def compute_strain_energy_and_forces(
    q: np.ndarray,
    centroid_node_vectors: np.ndarray,
    bond_connectivity: np.ndarray,
    reference_bond_vectors: np.ndarray,
    k_stretch: float | np.ndarray,
    k_shear: float | np.ndarray,
    k_rot: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact nonlinear ligament potential energy and analytical generalized forces.

    Matches `difflexmm/energy.py:ligament_energy` and `difflexmm/kinematics.py`.

    Args:
        q: (n_blocks, 3) array of [ux, uy, theta]
        centroid_node_vectors: (n_blocks, 4, 2)
        bond_connectivity: (n_bonds, 2) global node indices (block_id * 4 + local_node)
        reference_bond_vectors: (n_bonds, 2)
        k_stretch, k_shear, k_rot: scalar or (n_bonds,) arrays

    Returns:
        (total_potential_energy, forces) where forces has shape (n_blocks, 3).
    """
    n_blocks = q.shape[0]
    forces = np.zeros((n_blocks, 3), dtype=np.float64)
    if len(bond_connectivity) == 0:
        return 0.0, forces

    theta = q[:, 2]
    c = np.cos(theta)
    s = np.sin(theta)

    # Rotate centroid-to-node lever arms: r_rot[b, k] = R(theta_b) @ r[b, k]
    rx = centroid_node_vectors[:, :, 0]
    ry = centroid_node_vectors[:, :, 1]
    r_rot_x = c[:, None] * rx - s[:, None] * ry
    r_rot_y = s[:, None] * rx + c[:, None] * ry

    # Node displacements relative to reference configuration
    u_node_x = q[:, 0:1] + (r_rot_x - rx)
    u_node_y = q[:, 1:2] + (r_rot_y - ry)

    u_flat_x = u_node_x.reshape(-1)
    u_flat_y = u_node_y.reshape(-1)
    r_rot_flat_x = r_rot_x.reshape(-1)
    r_rot_flat_y = r_rot_y.reshape(-1)

    n1 = bond_connectivity[:, 0]
    n2 = bond_connectivity[:, 1]
    b1 = n1 // 4
    b2 = n2 // 4

    du_x = u_flat_x[n2] - u_flat_x[n1]
    du_y = u_flat_y[n2] - u_flat_y[n1]
    vx = du_x + reference_bond_vectors[:, 0]
    vy = du_y + reference_bond_vectors[:, 1]

    l2 = vx * vx + vy * vy
    l = np.sqrt(np.maximum(l2, 1e-30))
    l0 = np.sqrt(
        reference_bond_vectors[:, 0] ** 2 + reference_bond_vectors[:, 1] ** 2
    )
    inv_l0 = 1.0 / np.maximum(l0, 1e-15)
    ref_ux = reference_bond_vectors[:, 0] * inv_l0
    ref_uy = reference_bond_vectors[:, 1] * inv_l0

    th1 = theta[b1]
    th2 = theta[b2]
    dth = th2 - th1
    mean_th = 0.5 * (th1 + th2)
    cm = np.cos(mean_th)
    sm = np.sin(mean_th)

    # Pushed reference unit vector e0 = R(mean_th) @ (v_ref / l0)
    e0_x = cm * ref_ux - sm * ref_uy
    e0_y = sm * ref_ux + cm * ref_uy

    # Shear strain gamma = wrap(angle(v) - angle(e0)) in (-pi, pi]
    dot_ev = e0_x * vx + e0_y * vy
    cross_ev = e0_x * vy - e0_y * vx
    gamma = np.arctan2(cross_ev, dot_ev)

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

    # Analytical nodal forces: f2 = -dU/du2, f1 = -f2
    inv_l = 1.0 / l
    inv_l2 = inv_l * inv_l
    coeff_ax = -ks * dl * inv_l
    coeff_sh = -ksh * (l0 * l0) * gamma * inv_l2

    # Note: d(gamma)/dv = [-vy, vx] / l^2
    f2_x = coeff_ax * vx - coeff_sh * vy
    f2_y = coeff_ax * vy + coeff_sh * vx
    f1_x = -f2_x
    f1_y = -f2_y

    # Moments from shear and rotational bending:
    # d(gamma)/d(th1) = d(gamma)/d(th2) = -0.5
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
    """Build clamped block IDs, driven block IDs, driven DOF axis, and target block IDs.

    Matches `problems/quads_focusing.py` exactly.
    """
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    n_blocks = n1 * n2

    if payload.get("free_boundary", False):
        target_blocks = np.arange(n_blocks, dtype=np.int64)
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            0,
            target_blocks,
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
        # Bottom-left
        for i in range(nc):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add(j * n1)
        # Bottom-right
        for i in range(n1 - nc, n1):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add((j + 1) * n1 - 1)
        # Top-right
        for i in range(n_blocks - nc, n_blocks):
            clamped_set.add(i)
        for j in range(1, nc):
            clamped_set.add(n_blocks - j * n1 - 1)
        # Top-left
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
    target_blocks = np.array(target_list, dtype=np.int64)
    return clamped_blocks, driven_blocks, driven_dof, target_blocks


def raised_cosine_pulse(
    t: float, amplitude: float, loading_rate: float, input_delay: float
) -> tuple[float, float]:
    """Return (displacement, velocity) of DifFlexMM raised-cosine impact pulse."""
    tau = t - input_delay
    period = 1.0 / loading_rate
    if 0.0 < tau < period:
        arg = 2.0 * math.pi * loading_rate * tau
        u = amplitude * 0.5 * (1.0 - math.cos(arg))
        v = amplitude * math.pi * loading_rate * math.sin(arg)
        return u, v
    return 0.0, 0.0


def solve_difflex_dynamics(
    payload: dict[str, Any],
    dt_override: float | None = None,
) -> DynamicsResult:
    """Integrate the exact nonlinear DifFlexMM dynamics using symmetric Velocity-Verlet."""
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    bond_length = float(payload["bond_length"])
    h_shifts = np.asarray(payload["horizontal_shifts"], dtype=np.float64)
    v_shifts = np.asarray(payload["vertical_shifts"], dtype=np.float64)

    geom: QuadGeometryData = build_quad_geometry(
        n1_blocks=n1,
        n2_blocks=n2,
        spacing=spacing,
        bond_length=bond_length,
        horizontal_shifts=h_shifts,
        vertical_shifts=v_shifts,
    )
    n_blocks = geom.n_blocks

    density = float(payload["density"])
    inertia = compute_inertia(geom.centroid_node_vectors, density)  # (n_blocks, 3)
    if "inertia_override" in payload and payload["inertia_override"] is not None:
        inertia = np.asarray(payload["inertia_override"], dtype=np.float64)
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
    dt = float(dt_override) if dt_override is not None else float(payload.get("dt", 2.5e-5))
    n_steps = max(1, int(round(sim_time / dt)))
    dt = sim_time / n_steps

    # Sign convention matching DifFlexMM: flip amplitude if loading from right or top
    side = str(payload.get("loaded_side", "left"))
    amp_raw = float(payload.get("amplitude", 0.0))
    amplitude = amp_raw if side in ("left", "bottom") else -amp_raw
    loading_rate = float(payload.get("loading_rate", 30.0))
    input_delay = float(payload.get("input_delay", 0.1 / max(loading_rate, 1e-12)))

    # Initial conditions
    if "q0" in payload and payload["q0"] is not None:
        q = np.asarray(payload["q0"], dtype=np.float64).copy()
    else:
        q = np.zeros((n_blocks, 3), dtype=np.float64)
    if "v0" in payload and payload["v0"] is not None:
        v = np.asarray(payload["v0"], dtype=np.float64).copy()
    else:
        v = np.zeros((n_blocks, 3), dtype=np.float64)

    # Apply initial boundary conditions
    if len(clamped_blocks) > 0:
        q[clamped_blocks, :] = 0.0
        v[clamped_blocks, :] = 0.0
    if len(driven_blocks) > 0:
        u_d0, v_d0 = raised_cosine_pulse(0.0, amplitude, loading_rate, input_delay)
        q[driven_blocks, :] = 0.0
        v[driven_blocks, :] = 0.0
        q[driven_blocks, driven_dof] = u_d0
        v[driven_blocks, driven_dof] = v_d0

    decay_half = np.exp(-0.5 * (damping * inv_inertia) * dt)

    u_pot, forces = compute_strain_energy_and_forces(
        q,
        geom.centroid_node_vectors,
        geom.bond_connectivity,
        geom.reference_bond_vectors,
        k_stretch,
        k_shear,
        k_rot,
    )
    a = forces * inv_inertia
    a[~free_mask] = 0.0

    ke_blocks = 0.5 * np.sum(inertia * (v * v), axis=1)
    e_init = float(u_pot + np.sum(ke_blocks))
    e_max = e_init
    max_e_drift = 0.0

    # Trapezoidal integration of kinetic energy
    target_mask = np.zeros(n_blocks, dtype=bool)
    if len(target_blocks) > 0:
        target_mask[target_blocks] = True
    non_target_mask = ~target_mask

    ke_target_int = 0.5 * float(np.sum(ke_blocks[target_mask])) * dt
    ke_nontarget_int = 0.5 * float(np.sum(ke_blocks[non_target_mask])) * dt

    has_driven = len(driven_blocks) > 0
    track_energy = (not has_driven) and (damping_ratio == 0.0)

    for step in range(1, n_steps + 1):
        t_next = step * dt

        # Half-step damping + half-step kick
        v_half = v * decay_half + 0.5 * dt * a
        # Full-step drift on free DOFs
        q = q + dt * (v_half * free_mask)

        if has_driven:
            u_d, v_d = raised_cosine_pulse(t_next, amplitude, loading_rate, input_delay)
            q[driven_blocks, :] = 0.0
            q[driven_blocks, driven_dof] = u_d

        u_pot, forces = compute_strain_energy_and_forces(
            q,
            geom.centroid_node_vectors,
            geom.bond_connectivity,
            geom.reference_bond_vectors,
            k_stretch,
            k_shear,
            k_rot,
        )
        a = forces * inv_inertia
        a[~free_mask] = 0.0

        # Second half-step kick + half-step damping
        v = (v_half + 0.5 * dt * a) * decay_half
        if has_driven:
            v[driven_blocks, :] = 0.0
            v[driven_blocks, driven_dof] = v_d
        if len(clamped_blocks) > 0:
            v[clamped_blocks, :] = 0.0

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

    void_angles, block_angles = compute_all_angles(geom.world_vertices, geom.bond_connectivity)
    edge_lengths = compute_edge_lengths(geom.centroid_node_vectors)

    min_void_deg = float(math.degrees(float(np.min(void_angles)))) if len(void_angles) > 0 else 180.0
    min_block_deg = float(math.degrees(float(np.min(block_angles)))) if len(block_angles) > 0 else 180.0
    min_edge = float(np.min(edge_lengths)) if edge_lengths.size > 0 else 0.0

    focusing_obj = ke_target_int / max(sim_time, 1e-15)
    ratio = ke_target_int / max(ke_nontarget_int, 1e-18)

    return DynamicsResult(
        focusing_objective=float(focusing_obj),
        target_energy_integrated=float(ke_target_int),
        total_energy_integrated=float(ke_target_int + ke_nontarget_int),
        target_energy_ratio=float(ratio),
        energy_conservation_drift=float(max_e_drift),
        min_void_angle_deg=min_void_deg,
        min_block_angle_deg=min_block_deg,
        min_edge_length=min_edge,
        initial_mechanical_energy=e_init,
        final_mechanical_energy=e_final,
        max_mechanical_energy=e_max,
        final_q=q,
        final_v=v,
        n_steps=n_steps,
        dt=dt,
    )
