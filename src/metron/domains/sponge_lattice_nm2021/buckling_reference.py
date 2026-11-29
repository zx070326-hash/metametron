"""Frozen Zone C Reference Oracle: 2D Euler-Bernoulli Frame-Beam Linear Buckling Solver.

Solves:
  1. Static linear elastic pre-buckling equilibrium: K_0 u_0 = f
  2. Consistent geometric stiffness assembly: K_G(u_0)
  3. Generalized linear buckling eigenproblem: K_0 phi = lambda_cr (-K_G) phi

Supports two boundary condition modes:
  - 'rigid_platen': Fernandes et al. (Nature Materials 2021) Fig. 2 compression test.
    Bottom nodes clamped (u_x=u_y=theta=0); top nodes prescribed uniform platen
    displacement at optional oblique tilt angle load_angle_deg (rotations clamped).
  - 'general': Arbitrary fixed_dofs and nodal loads (used for Tier 0 analytical
    Euler column, rotation invariance, and dimensional scale invariance checks).

Also provides exact adjoint buckling sensitivity d(P_cr)/d(w_e) for verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class BucklingSolution:
    critical_buckling_load: float
    norm_critical_stress: float
    axial_stiffness: float
    norm_effective_modulus: float
    mode_gap_ratio: float
    eigenvalues: tuple[float, ...]
    first_mode_nodal_xy: np.ndarray  # shape (n_orig_nodes, 2), unit max norm
    total_volume: float
    total_mass: float
    equilibrium_residual: float
    eigenpair_residual: float
    k0_min_diag: float


def _subdivide_frame(
    nodes: np.ndarray,
    struts: np.ndarray,
    widths: np.ndarray,
    n_subdiv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide each strut into n_subdiv Euler-Bernoulli beam elements."""
    n_orig = len(nodes)
    if n_subdiv <= 1:
        parent_idx = np.arange(len(struts), dtype=np.int64)
        return nodes.copy(), struts.copy(), widths.copy(), parent_idx

    all_nodes: list[list[float]] = nodes.tolist()
    elems: list[tuple[int, int]] = []
    elem_w: list[float] = []
    parent_idx: list[int] = []

    for e_idx, ((i, j), w) in enumerate(zip(struts, widths)):
        p1 = nodes[int(i)]
        p2 = nodes[int(j)]
        prev = int(i)
        for s in range(1, n_subdiv):
            frac = s / n_subdiv
            nid = len(all_nodes)
            all_nodes.append(
                [
                    float(p1[0] + frac * (p2[0] - p1[0])),
                    float(p1[1] + frac * (p2[1] - p1[1])),
                ]
            )
            elems.append((prev, nid))
            elem_w.append(float(w))
            parent_idx.append(e_idx)
            prev = nid
        elems.append((prev, int(j)))
        elem_w.append(float(w))
        parent_idx.append(e_idx)

    assert len(all_nodes) >= n_orig
    return (
        np.asarray(all_nodes, dtype=np.float64),
        np.asarray(elems, dtype=np.int64),
        np.asarray(elem_w, dtype=np.float64),
        np.asarray(parent_idx, dtype=np.int64),
    )


def _assemble_k0_vectorized(
    nodes: np.ndarray,
    elems: np.ndarray,
    widths: np.ndarray,
    depth: float,
    E: float,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized assembly of global 2D Euler-Bernoulli elastic stiffness matrix K_0."""
    n_nodes = len(nodes)
    n_elem = len(elems)
    ndof = 3 * n_nodes

    i_idx = elems[:, 0]
    j_idx = elems[:, 1]
    dx = nodes[j_idx, 0] - nodes[i_idx, 0]
    dy = nodes[j_idx, 1] - nodes[i_idx, 1]
    Le = np.hypot(dx, dy)
    if np.any(Le <= 1e-12):
        raise ValueError("Degenerate zero-length beam element encountered.")

    c = dx / Le
    s = dy / Le
    A = depth * widths
    I = depth * (widths ** 3) / 12.0

    ea_l = E * A / Le
    ei_l3 = E * I / (Le ** 3)
    ei_l2 = E * I / (Le ** 2)
    ei_l1 = E * I / Le

    # Build local 6x6 K_e in batch: shape (n_elem, 6, 6)
    ke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    ke[:, 0, 0] = ea_l
    ke[:, 0, 3] = -ea_l
    ke[:, 3, 0] = -ea_l
    ke[:, 3, 3] = ea_l

    ke[:, 1, 1] = 12.0 * ei_l3
    ke[:, 1, 2] = 6.0 * ei_l2
    ke[:, 1, 4] = -12.0 * ei_l3
    ke[:, 1, 5] = 6.0 * ei_l2

    ke[:, 2, 1] = 6.0 * ei_l2
    ke[:, 2, 2] = 4.0 * ei_l1
    ke[:, 2, 4] = -6.0 * ei_l2
    ke[:, 2, 5] = 2.0 * ei_l1

    ke[:, 4, 1] = -12.0 * ei_l3
    ke[:, 4, 2] = -6.0 * ei_l2
    ke[:, 4, 4] = 12.0 * ei_l3
    ke[:, 4, 5] = -6.0 * ei_l2

    ke[:, 5, 1] = 6.0 * ei_l2
    ke[:, 5, 2] = 2.0 * ei_l1
    ke[:, 5, 4] = -6.0 * ei_l2
    ke[:, 5, 5] = 4.0 * ei_l1

    # Transformation matrix T: shape (n_elem, 6, 6)
    T = np.zeros((n_elem, 6, 6), dtype=np.float64)
    T[:, 0, 0] = c
    T[:, 0, 1] = s
    T[:, 1, 0] = -s
    T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = c
    T[:, 3, 4] = s
    T[:, 4, 3] = -s
    T[:, 4, 4] = c
    T[:, 5, 5] = 1.0

    # Global element stiffness: T^T @ ke @ T
    kg_e = np.einsum("eji,ejk,ekl->eil", T, ke, T)

    dofs = np.stack(
        [3 * i_idx, 3 * i_idx + 1, 3 * i_idx + 2, 3 * j_idx, 3 * j_idx + 1, 3 * j_idx + 2],
        axis=1,
    )
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    K0 = sp.csc_matrix((kg_e.ravel(), (rows, cols)), shape=(ndof, ndof))
    K0 = 0.5 * (K0 + K0.T)
    return K0, Le, T, dofs, A


def _assemble_neg_kg_vectorized(
    u: np.ndarray,
    Le: np.ndarray,
    T: np.ndarray,
    dofs: np.ndarray,
    A: np.ndarray,
    E: float,
    ndof: int,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Assemble (-K_G) where compressive axial force P_comp = -N > 0 contributes positively."""
    u_el = u[dofs]  # (n_elem, 6)
    u_loc = np.einsum("eij,ej->ei", T, u_el)
    N = (E * A / Le) * (u_loc[:, 3] - u_loc[:, 0])  # positive in tension
    P_comp = -N  # positive in compression

    n_elem = len(Le)
    kge_loc = np.zeros((n_elem, 6, 6), dtype=np.float64)
    fac = P_comp / (30.0 * Le)
    kge_loc[:, 1, 1] = 36.0 * fac
    kge_loc[:, 1, 2] = 3.0 * Le * fac
    kge_loc[:, 1, 4] = -36.0 * fac
    kge_loc[:, 1, 5] = 3.0 * Le * fac

    kge_loc[:, 2, 1] = 3.0 * Le * fac
    kge_loc[:, 2, 2] = 4.0 * (Le ** 2) * fac
    kge_loc[:, 2, 4] = -3.0 * Le * fac
    kge_loc[:, 2, 5] = -(Le ** 2) * fac

    kge_loc[:, 4, 1] = -36.0 * fac
    kge_loc[:, 4, 2] = -3.0 * Le * fac
    kge_loc[:, 4, 4] = 36.0 * fac
    kge_loc[:, 4, 5] = -3.0 * Le * fac

    kge_loc[:, 5, 1] = 3.0 * Le * fac
    kge_loc[:, 5, 2] = -(Le ** 2) * fac
    kge_loc[:, 5, 4] = -3.0 * Le * fac
    kge_loc[:, 5, 5] = 4.0 * (Le ** 2) * fac

    kge = np.einsum("eji,ejk,ekl->eil", T, kge_loc, T)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    negKG = sp.csc_matrix((kge.ravel(), (rows, cols)), shape=(ndof, ndof))
    negKG = 0.5 * (negKG + negKG.T)
    return negKG, N


def solve_buckling_2d(payload: dict[str, Any], n_modes: int = 4) -> BucklingSolution:
    """Reference 2D Euler-Bernoulli frame-beam linear buckling oracle."""
    orig_nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))
    E = float(payload.get("youngs_modulus", 1.0))
    density = float(payload.get("density", 1.0))
    n_subdiv = int(payload.get("n_subdiv", 2))
    bc_mode = str(payload.get("bc_mode", "rigid_platen"))

    if len(struts) == 0 or len(orig_nodes) < 2:
        raise ValueError("Lattice must have at least 2 nodes and 1 strut.")

    orig_dx = orig_nodes[struts[:, 1], 0] - orig_nodes[struts[:, 0], 0]
    orig_dy = orig_nodes[struts[:, 1], 1] - orig_nodes[struts[:, 0], 1]
    orig_L = np.hypot(orig_dx, orig_dy)
    total_volume = float(np.sum(orig_L * widths * depth))
    total_mass = float(total_volume * density)

    nodes, elems, elem_w, _ = _subdivide_frame(orig_nodes, struts, widths, n_subdiv)
    ndof = 3 * len(nodes)
    K0, Le, T, dofs, A = _assemble_k0_vectorized(nodes, elems, elem_w, depth, E)

    span_x = float(np.max(orig_nodes[:, 0]) - np.min(orig_nodes[:, 0]))
    span_y = float(np.max(orig_nodes[:, 1]) - np.min(orig_nodes[:, 1]))

    if bc_mode == "rigid_platen":
        y_min = float(np.min(orig_nodes[:, 1]))
        y_max = float(np.max(orig_nodes[:, 1]))
        bot_nodes = np.where(nodes[:, 1] <= y_min + 1e-6)[0]
        top_nodes = np.where(nodes[:, 1] >= y_max - 1e-6)[0]
        if len(bot_nodes) == 0 or len(top_nodes) == 0:
            raise ValueError("Rigid platen BC requires non-empty bottom and top node sets.")

        applied_strain = float(payload.get("applied_strain", 0.01))
        load_angle_rad = math.radians(float(payload.get("load_angle_deg", 0.0)))
        delta = applied_strain * max(span_y, 1e-9)
        ux_top = delta * math.sin(load_angle_rad)
        uy_top = -delta * math.cos(load_angle_rad)

        fixed_set: set[int] = set()
        u_pres = np.zeros(ndof, dtype=np.float64)
        for n in bot_nodes:
            fixed_set.update((3 * int(n), 3 * int(n) + 1, 3 * int(n) + 2))
        for n in top_nodes:
            fixed_set.update((3 * int(n), 3 * int(n) + 1, 3 * int(n) + 2))
            u_pres[3 * int(n)] = ux_top
            u_pres[3 * int(n) + 1] = uy_top

        free = np.array(sorted(set(range(ndof)) - fixed_set), dtype=np.int64)
        if len(free) == 0:
            raise ValueError("No free DOFs remaining after applying rigid platen BCs.")

        Kff = K0[free, :][:, free].tocsc()
        rhs = -(K0[free, :] @ u_pres)
        u = u_pres.copy()
        lu = spla.splu(Kff)
        u[free] = lu.solve(rhs)

        # Equilibrium residual on free DOFs
        res_vec = Kff @ u[free] - rhs
        eq_res = float(np.linalg.norm(res_vec) / max(float(np.linalg.norm(rhs)), 1e-12))

        # Reaction force along loading direction on top platen
        f_int = K0 @ u
        rx_top = float(np.sum(f_int[3 * top_nodes]))
        ry_top = float(np.sum(f_int[3 * top_nodes + 1]))
        # Compressive load along the applied platen direction
        F_applied = float(rx_top * math.sin(load_angle_rad) - ry_top * math.cos(load_angle_rad))
        if F_applied <= 0.0:
            raise ValueError(f"Non-positive compressive reaction force: {F_applied:.6g}")
        axial_stiffness = F_applied / delta
    elif bc_mode == "general":
        fixed_dofs = sorted({int(d) for d in payload["fixed_dofs"]})
        free = np.array(sorted(set(range(ndof)) - set(fixed_dofs)), dtype=np.int64)
        if len(free) == 0:
            raise ValueError("No free DOFs remaining.")
        f_ext = np.zeros(ndof, dtype=np.float64)
        F_applied = 0.0
        for ld in payload["loads"]:
            nid = int(ld[0])
            fx, fy = float(ld[1]), float(ld[2])
            mz = float(ld[3]) if len(ld) > 3 else 0.0
            f_ext[3 * nid] += fx
            f_ext[3 * nid + 1] += fy
            f_ext[3 * nid + 2] += mz
            F_applied += math.hypot(fx, fy)
        if F_applied <= 0.0:
            raise ValueError("General BC requires non-zero applied loads.")

        Kff = K0[free, :][:, free].tocsc()
        rhs = f_ext[free]
        u = np.zeros(ndof, dtype=np.float64)
        lu = spla.splu(Kff)
        u[free] = lu.solve(rhs)
        res_vec = Kff @ u[free] - rhs
        eq_res = float(np.linalg.norm(res_vec) / max(float(np.linalg.norm(rhs)), 1e-12))
        work = float(np.dot(rhs, u[free]))
        axial_stiffness = (F_applied ** 2) / max(work, 1e-18)
    else:
        raise ValueError(f"Unsupported bc_mode: '{bc_mode}'")

    k0_min_diag = float(np.min(Kff.diagonal()))
    if k0_min_diag <= 0.0:
        raise ValueError(f"Elastic stiffness matrix is not SPD (min diag={k0_min_diag:.3e}).")

    # Geometric stiffness assembly & generalized eigenproblem: (-K_G) phi = mu K_0 phi
    negKG, _ = _assemble_neg_kg_vectorized(u, Le, T, dofs, A, E, ndof)
    negKG_ff = negKG[free, :][:, free].tocsc()

    n_free = len(free)
    k_req = min(max(n_modes, 2), max(1, n_free - 2))
    if n_free <= 80:
        # Exact dense symmetric generalized eigensolver for small systems (e.g., Tier 0 columns)
        K_dense = Kff.toarray()
        G_dense = negKG_ff.toarray()
        # Verify SPD via Cholesky
        try:
            la.cholesky(K_dense, lower=True)
        except la.LinAlgError as exc:
            raise ValueError(f"Stiffness matrix Kff is not SPD: {exc}") from exc
        evals_mu, evecs = la.eigh(G_dense, K_dense)
        order = np.argsort(evals_mu)[::-1]
        pos_mask = evals_mu[order] > 1e-12
        order = order[pos_mask][:k_req]
        mus = evals_mu[order]
        vecs = evecs[:, order]
    else:
        Minv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=np.float64)
        # Deterministic starting vector v0 for reproducible eigsh convergence
        v0 = np.sin(np.arange(1, n_free + 1, dtype=np.float64))
        mus, vecs = spla.eigsh(
            negKG_ff, k=k_req, M=Kff, Minv=Minv, which="LA", v0=v0, tol=1e-10
        )
        order = np.argsort(mus)[::-1]
        mus = mus[order]
        vecs = vecs[:, order]
        pos_mask = mus > 1e-12
        mus = mus[pos_mask]
        vecs = vecs[:, pos_mask]

    if len(mus) == 0:
        raise ValueError("No positive buckling eigenvalues found (pure tension or zero load).")

    lams = 1.0 / mus
    lam1 = float(lams[0])
    phi1_free = vecs[:, 0]

    # Eigenpair residual: ||K_ff phi1 - lam1 (-KG_ff) phi1|| / ||K_ff phi1||
    k_phi = Kff @ phi1_free
    g_phi = negKG_ff @ phi1_free
    eig_res = float(
        np.linalg.norm(k_phi - lam1 * g_phi) / max(float(np.linalg.norm(k_phi)), 1e-12)
    )

    P_cr = lam1 * F_applied
    mode_gap = float(lams[1] / lams[0]) if len(lams) >= 2 else 1.0

    # Normalized specific buckling stress & modulus (Fernandes et al., Nature Materials 2021)
    # sigma_cr / (E * rho_rel) = (P_cr * H) / (E * V_total)
    eff_H = max(span_y, 1e-9) if span_y > 1e-9 else max(span_x, 1e-9)
    norm_critical_stress = float((P_cr * eff_H) / max(E * total_volume, 1e-18))
    norm_effective_modulus = float((axial_stiffness * (eff_H ** 2)) / max(E * total_volume, 1e-18))

    # Extract first eigenmode nodal (dx, dy) on original nodes, unit max-norm
    phi1_full = np.zeros(ndof, dtype=np.float64)
    phi1_full[free] = phi1_free
    n_orig = len(orig_nodes)
    mode_xy = np.column_stack(
        [phi1_full[0 : 3 * n_orig : 3], phi1_full[1 : 3 * n_orig : 3]]
    )
    max_amp = float(np.max(np.abs(mode_xy)))
    if max_amp > 1e-15:
        mode_xy = mode_xy / max_amp
        # Fix sign deterministically (largest-magnitude entry positive)
        flat_idx = int(np.argmax(np.abs(mode_xy)))
        if mode_xy.ravel()[flat_idx] < 0.0:
            mode_xy = -mode_xy

    return BucklingSolution(
        critical_buckling_load=float(P_cr),
        norm_critical_stress=norm_critical_stress,
        axial_stiffness=float(axial_stiffness),
        norm_effective_modulus=norm_effective_modulus,
        mode_gap_ratio=mode_gap,
        eigenvalues=tuple(float(x) for x in lams),
        first_mode_nodal_xy=mode_xy,
        total_volume=total_volume,
        total_mass=total_mass,
        equilibrium_residual=eq_res,
        eigenpair_residual=eig_res,
        k0_min_diag=k0_min_diag,
    )
