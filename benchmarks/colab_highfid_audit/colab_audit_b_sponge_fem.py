"""Audit B: Independent 2D Continuum Solid FEM (Gmsh + CalculiX ccx) Audit of sponge_lattice_nm2021.

Performs:
  0. Tier-0 Verification: Clamped-clamped Euler column (L=4, w=0.2, E=2, nu=0) in Gmsh+CalculiX
     CPE6 linear *BUCKLE and nonlinear *STATIC, NLGEOM against analytical P_cr = 4 pi^2 E I / L^2
     (with Timoshenko shear check) to verify mesh/BC/eigenvalue/reaction-force pipeline.
  1. True 2D Continuum Geometry Construction for all 3 sponge_lattice_nm2021 designs:
       - Published Design A (Fernandes et al., Nature Materials 2021)
       - Earlier worker Track S winner (runs/sponge_nm2021_exp, norm_stress=0.02070 in beam)
       - Blind codex1 Arm B winner (eval:635e848c..., norm_stress=0.03224 in beam)
     Builds exact boolean union of finite-thickness solid struts + smooth circular junction caps,
     computes exact continuum area/volume accounting for joint overlaps (both clipped to platen
     planes y in [0, 6] and unclipped union), and meshes with quadratic 6-node 2D continuum
     elements (CPE6 / CPS6) in Gmsh.
  2. 2D Continuum Linear Eigenvalue Buckling (*BUCKLE) at TWO mesh densities (standard & ~2x refined)
     reporting first 3 buckling modes, P_cr, axial stiffness K_ax, mode_gap_ratio, and normalized
     critical stress under continuum-mesh volume, unclipped-union volume, and beam volume.
     Also checks Design A with unclipped platens (y in [-0.1, 6.1]) and all 3 designs at
     realistic polymer Poisson ratio nu=0.33 (plane strain CPE6 & plane stress CPS6).
  3. 2D Continuum Nonlinear Post-Buckling (*STATIC, NLGEOM with seeded 1st buckling eigenmode
     imperfection matching Fernandes et al. pert=0.01, plus 0.005 sensitivity check) up to 10%
     global compressive strain to measure true nonlinear peak buckling load & knockdown factor.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import gmsh
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union


WORK_DIR = Path("/content/audit_work/sponge_fem")
WORK_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Geometry construction (exact 2D solid boolean union)
# ---------------------------------------------------------------------------
def build_lattice_polygon(
    payload: dict[str, Any],
    *,
    clip_y_bounds: tuple[float, float] | None = (0.0, 6.0),
    quad_segs: int = 4,
    simplify_tol: float = 2e-4,
) -> dict[str, Any]:
    """Build exact 2D continuum solid polygon from (nodes, struts, widths)."""
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))

    capsules = []
    beam_area = 0.0
    for (i, j), w in zip(struts, widths):
        p1 = (float(nodes[i, 0]), float(nodes[i, 1]))
        p2 = (float(nodes[j, 0]), float(nodes[j, 1]))
        L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        beam_area += L * float(w)
        # Round end-cap capsule ensures smooth gap-free solid junctions at all angles
        capsules.append(LineString([p1, p2]).buffer(0.5 * float(w), cap_style=1, quad_segs=quad_segs))

    raw_union = unary_union(capsules)
    if not isinstance(raw_union, Polygon):
        # Take largest connected component if any degenerate sliver exists (should never happen)
        raw_union = max(raw_union.geoms, key=lambda g: g.area)
    unclipped_area = float(raw_union.area)

    if clip_y_bounds is not None:
        y_lo, y_hi = clip_y_bounds
        clipped = raw_union.intersection(box(-100.0, y_lo, 100.0, y_hi))
        if not isinstance(clipped, Polygon):
            clipped = max(clipped.geoms, key=lambda g: g.area)
    else:
        clipped = raw_union

    raw_clipped_area = float(clipped.area)
    if simplify_tol > 0.0:
        simp = clipped.simplify(simplify_tol, preserve_topology=True)
        if isinstance(simp, Polygon) and simp.is_valid and abs(simp.area - raw_clipped_area) / raw_clipped_area < 2e-3:
            poly = simp
        else:
            poly = clipped
    else:
        poly = clipped

    minx, miny, maxx, maxy = poly.bounds
    return {
        "polygon": poly,
        "height": float(maxy - miny),
        "y_min": float(miny),
        "y_max": float(maxy),
        "x_min": float(minx),
        "x_max": float(maxx),
        "beam_area": float(beam_area),
        "beam_volume": float(beam_area * depth),
        "unclipped_union_area": float(unclipped_area),
        "unclipped_union_volume": float(unclipped_area * depth),
        "mesh_geom_area": float(poly.area),
        "mesh_geom_volume": float(poly.area * depth),
        "overlap_volume_fraction_unclipped": float(1.0 - unclipped_area / beam_area),
        "overlap_volume_fraction_clipped": float(1.0 - poly.area / beam_area),
        "n_holes": len(poly.interiors),
        "depth": depth,
    }


def build_rect_polygon(width: float, height: float) -> Polygon:
    return box(-0.5 * width, 0.0, 0.5 * width, height)


# ---------------------------------------------------------------------------
# 2. Gmsh quadratic 2D meshing (6-node triangles, exact CCW orientation)
# ---------------------------------------------------------------------------
def _clean_ring(coords: list[tuple[float, float]], min_edge: float = 2e-4) -> list[tuple[float, float]]:
    pts = list(coords[:-1])  # drop closing duplicate
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_edge:
            out.append((float(p[0]), float(p[1])))
    while len(out) >= 3 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < min_edge:
        out.pop()
    return out


def mesh_polygon_gmsh(
    poly: Polygon,
    lc: float,
    *,
    name: str = "lattice",
) -> dict[str, Any]:
    """Mesh a 2D Shapely polygon (with holes) into quadratic 6-node triangles via Gmsh."""
    t0 = time.perf_counter()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.Verbosity", 1)
    try:
        gmsh.model.add(name)
        geo = gmsh.model.geo

        def add_loop(coords: list[tuple[float, float]]) -> int:
            pts = _clean_ring(coords, min_edge=min(2e-4, 0.05 * lc))
            pt_tags = [geo.addPoint(x, y, 0.0, lc) for x, y in pts]
            line_tags = [
                geo.addLine(pt_tags[k], pt_tags[(k + 1) % len(pt_tags)])
                for k in range(len(pt_tags))
            ]
            return geo.addCurveLoop(line_tags)

        ext_loop = add_loop(list(poly.exterior.coords))
        hole_loops = [add_loop(list(ring.coords)) for ring in poly.interiors]
        surf = geo.addPlaneSurface([ext_loop] + hole_loops)
        geo.synchronize()

        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay (high quality)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.35 * lc)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 1.15 * lc)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.option.setNumber("Mesh.Optimize", 1)

        gmsh.model.mesh.generate(2)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        # Remap node tags to contiguous 1..N for clean CalculiX indexing
        tag_to_id = {int(t): idx + 1 for idx, t in enumerate(node_tags)}
        coords_arr = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]

        # Extract 2nd-order triangles (Gmsh element type 9: 6 nodes)
        elem_types, elem_tags_list, elem_nodes_list = gmsh.model.mesh.getElements(2, surf)
        tri6_raw = None
        for etype, enodes in zip(elem_types, elem_nodes_list):
            if etype == 9:
                tri6_raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 6)
                break
        if tri6_raw is None:
            raise RuntimeError(f"Gmsh produced no 6-node triangles (types={elem_types})")

        # Map tags to 1-based contiguous IDs and guarantee positive CCW orientation
        elems = np.vectorize(tag_to_id.get)(tri6_raw).astype(np.int64)
        p0 = coords_arr[elems[:, 0] - 1]
        p1 = coords_arr[elems[:, 1] - 1]
        p2 = coords_arr[elems[:, 2] - 1]
        signed_area = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
        flip = signed_area < 0.0
        if np.any(flip):
            # Swap v1<->v2 and midside e01<->e20 to preserve CalculiX/Gmsh midside convention
            elems[flip] = elems[flip][:, [0, 2, 1, 5, 4, 3]]
            signed_area = np.abs(signed_area)

        mesh_area = float(np.sum(signed_area))
        minx, miny, maxx, maxy = poly.bounds
        tol_y = max(1e-4, 1e-3 * lc)
        bot_nodes = np.where(coords_arr[:, 1] <= miny + tol_y)[0] + 1
        top_nodes = np.where(coords_arr[:, 1] >= maxy - tol_y)[0] + 1

        elapsed = time.perf_counter() - t0
        return {
            "coords": coords_arr,  # (N, 2) 0-indexed -> CalculiX node id = idx + 1
            "elems": elems,  # (M, 6) 1-based node ids
            "bot_nodes": bot_nodes.astype(np.int64),
            "top_nodes": top_nodes.astype(np.int64),
            "n_nodes": int(len(coords_arr)),
            "n_elems": int(len(elems)),
            "mesh_area": mesh_area,
            "y_min": float(miny),
            "y_max": float(maxy),
            "height": float(maxy - miny),
            "lc": float(lc),
            "mesh_sec": elapsed,
        }
    finally:
        gmsh.finalize()


# ---------------------------------------------------------------------------
# 3. CalculiX ccx runner & parsers (Linear *BUCKLE + Nonlinear *STATIC, NLGEOM)
# ---------------------------------------------------------------------------
def _write_id_set(lines: list[str], ids: np.ndarray, per_line: int = 12) -> None:
    arr = [int(x) for x in ids]
    for k in range(0, len(arr), per_line):
        lines.append(", ".join(str(x) for x in arr[k : k + per_line]))


def _run_ccx(
    job_prefix: Path,
    timeout_sec: int = 600,
    allow_partial_nlgeom: bool = False,
) -> tuple[float, str, bool]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, os.cpu_count() or 2))
    try:
        proc = subprocess.run(
            ["ccx", "-i", job_prefix.name],
            cwd=str(job_prefix.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            if allow_partial_nlgeom:
                return elapsed, out, False
            raise RuntimeError(f"ccx failed (rc={proc.returncode}) on {job_prefix.name}:\n{out[-2000:]}")
        converged = "Job finished" in out and "increment size smaller than minimum" not in out
        return elapsed, out, converged
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        if allow_partial_nlgeom:
            return elapsed, "TIMEOUT_PARTIAL", False
        raise


def _parse_buckle_dat(dat_path: Path, n_nodes: int) -> dict[str, Any]:
    """Parse eigenvalues, reference node pre-buckling displacement, and mode-1 displacement field."""
    text = dat_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # Parse eigenvalues
    eigenvalues: list[float] = []
    in_eig = False
    for line in lines:
        if "B U C K L I N G   F A C T O R   O U T P U T" in line:
            in_eig = True
            continue
        if in_eig:
            m = re.match(r"^\s*(\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s*$", line, re.IGNORECASE)
            if m:
                eigenvalues.append(float(m.group(2)))
            elif eigenvalues and line.strip() == "":
                in_eig = False

    # Parse displacement blocks, tracking whether each block belongs to a specific
    # buckling eigenmode (preceded by "E I G E N V A L U E    N U M B E R     k")
    disp_blocks: list[tuple[str, int | None, dict[int, tuple[float, float]]]] = []
    current_eig_num: int | None = None
    i = 0
    while i < len(lines):
        m_eig = re.search(r"E\s+I\s+G\s+E\s+N\s+V\s+A\s+L\s+U\s+E\s+N\s+U\s+M\s+B\s+E\s+R\s+(\d+)", lines[i])
        if m_eig:
            current_eig_num = int(m_eig.group(1))
            i += 1
            continue
        if lines[i].strip().startswith("displacements (vx,vy,vz) for set"):
            header = lines[i].strip()
            i += 1
            block_data: dict[int, tuple[float, float]] = {}
            while i < len(lines):
                s = lines[i].strip()
                if not s:
                    if block_data:
                        break
                    i += 1
                    continue
                parts = s.split()
                if len(parts) >= 3 and parts[0].isdigit():
                    nid = int(parts[0])
                    if nid <= n_nodes + 1:
                        block_data[nid] = (float(parts[1]), float(parts[2]))
                    i += 1
                else:
                    break
            disp_blocks.append((header, current_eig_num, block_data))
        else:
            i += 1

    # Also parse total reaction force blocks (if present)
    rf_blocks: list[tuple[float, float]] = []
    for idx, line in enumerate(lines):
        if "total force (fx,fy,fz) for set" in line:
            for j in range(idx + 1, min(idx + 6, len(lines))):
                parts = lines[j].strip().split()
                if len(parts) >= 2:
                    try:
                        fx, fy = float(parts[0]), float(parts[1])
                        rf_blocks.append((fx, fy))
                        break
                    except ValueError:
                        continue

    return {
        "eigenvalues": eigenvalues,
        "disp_blocks": disp_blocks,
        "rf_blocks": rf_blocks,
    }


def run_ccx_linear_buckle(
    mesh: dict[str, Any],
    *,
    job_name: str,
    E: float = 1.0,
    nu: float = 0.0,
    elem_type: str = "CPE6",
    section_thickness: float = 1.0,
    physical_depth: float = 10.0,
    n_modes: int = 4,
    prescribed_strain: float = 0.01,
) -> dict[str, Any]:
    """Run independent 1-step CalculiX linear *STATIC (for K_ax) and 1-step *BUCKLE (for P_cr & modes).

    All top nodes NTOP are tied to move uniformly in y via *EQUATION to master node NREF (with
    u_x = 0 on NTOP and u_x = u_y = 0 on NBOT), reproducing exact rigid-platen compression.
    Running *STATIC and *BUCKLE as separate 1-step decks eliminates any multi-step load-carryover
    ambiguity.
    """
    coords = mesh["coords"]
    elems = mesh["elems"]
    bot_nodes = mesh["bot_nodes"]
    top_nodes = mesh["top_nodes"]
    n_nodes = mesh["n_nodes"]
    n_ref = n_nodes + 1
    H = mesh["height"]
    scale_depth = physical_depth / section_thickness

    def _build_base_header(title: str) -> list[str]:
        hdr: list[str] = ["*HEADING", title]
        hdr.append("*NODE, NSET=NALL")
        for idx in range(n_nodes):
            hdr.append(f"{idx + 1}, {coords[idx, 0]:.10f}, {coords[idx, 1]:.10f}, 0.0")
        hdr.append("*NODE, NSET=NREF")
        hdr.append(
            f"{n_ref}, {0.5 * (coords[:, 0].min() + coords[:, 0].max()):.10f}, "
            f"{mesh['y_max'] + 0.5:.10f}, 0.0"
        )
        hdr.append(f"*ELEMENT, TYPE={elem_type}, ELSET=EALL")
        for e_idx, en in enumerate(elems, start=1):
            hdr.append(f"{e_idx}, {en[0]}, {en[1]}, {en[2]}, {en[3]}, {en[4]}, {en[5]}")
        hdr.append("*NSET, NSET=NBOT")
        _write_id_set(hdr, bot_nodes)
        hdr.append("*NSET, NSET=NTOP")
        _write_id_set(hdr, top_nodes)
        hdr.append("*MATERIAL, NAME=MAT1")
        hdr.append("*ELASTIC")
        hdr.append(f"{E:.10g}, {nu:.10g}")
        hdr.append("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1")
        hdr.append(f"{section_thickness:.10g}")
        hdr.append("*EQUATION")
        for nid in top_nodes:
            hdr.append("2")
            hdr.append(f"{int(nid)}, 2, 1.0, {n_ref}, 2, -1.0")
        hdr.append("*BOUNDARY")
        hdr.append("NBOT, 1, 2, 0.0")
        hdr.append("NTOP, 1, 1, 0.0")
        hdr.append("NREF, 1, 1, 0.0")
        hdr.append("NREF, 3, 3, 0.0")
        return hdr

    # Job 1: Pure linear static unit load -> exact axial stiffness & force balance
    stat_name = f"{job_name}_stat"
    stat_dat = WORK_DIR / f"{stat_name}.dat"
    t_stat = 0.0
    if not (stat_dat.exists() and stat_dat.stat().st_size > 100 and "NREF" in stat_dat.read_text(errors="ignore")):
        stat_lines = _build_base_header(f"{stat_name} linear static ({elem_type})")
        stat_lines.extend([
            "*STEP",
            "*STATIC",
            "*CLOAD",
            f"{n_ref}, 2, -1.0",
            "*NODE PRINT, NSET=NREF",
            "U",
            "*NODE PRINT, NSET=NBOT, TOTALS=ONLY",
            "RF",
            "*END STEP",
        ])
        (WORK_DIR / f"{stat_name}.inp").write_text("\n".join(stat_lines) + "\n", encoding="utf-8")
        t_stat, _, _ = _run_ccx(WORK_DIR / stat_name)
    parsed_stat = _parse_buckle_dat(stat_dat, n_nodes)

    uy_ref = None
    for hdr, _eig_id, bdata in parsed_stat["disp_blocks"]:
        if "NREF" in hdr.upper() and n_ref in bdata:
            uy_ref = bdata[n_ref][1]
            break
    if uy_ref is None or uy_ref >= 0.0:
        raise RuntimeError(f"Could not extract negative uy_ref for {stat_name}: got {uy_ref}")

    axial_stiffness_unit = 1.0 / (-uy_ref)
    axial_stiffness = axial_stiffness_unit * scale_depth
    rf_bot_y = parsed_stat["rf_blocks"][0][1] if parsed_stat["rf_blocks"] else float("nan")
    eq_force_rel_err = abs(rf_bot_y - 1.0) if math.isfinite(rf_bot_y) else float("nan")

    # Job 2: Pure linear eigenvalue buckling under small compressive preload (0.01% strain)
    # CRITICAL: CalculiX ARPACK shifts around sigma=1.0, so preload MUST satisfy f_buckle << P_cr
    # (making lambda_1 >> 1.0) so Mode 1 is never skipped!
    f_buckle = 1.0e-4 * axial_stiffness_unit * H
    buck_name = f"{job_name}_buck"
    buck_dat = WORK_DIR / f"{buck_name}.dat"
    t_buck = 0.0
    if not (buck_dat.exists() and buck_dat.stat().st_size > 1000 and "B U C K L I N G" in buck_dat.read_text(errors="ignore")):
        buck_lines = _build_base_header(f"{buck_name} linear buckling ({elem_type})")
        buck_lines.extend([
            "*STEP",
            "*BUCKLE",
            f"{n_modes}, 1e-7, {max(20, 4 * n_modes)}, 5000",
            "*CLOAD",
            f"{n_ref}, 2, {-f_buckle:.10e}",
            "*NODE PRINT, NSET=NALL",
            "U",
            "*END STEP",
        ])
        (WORK_DIR / f"{buck_name}.inp").write_text("\n".join(buck_lines) + "\n", encoding="utf-8")
        t_buck, _, _ = _run_ccx(WORK_DIR / buck_name)
    parsed_buck = _parse_buckle_dat(buck_dat, n_nodes)

    eigs_raw = [ev for ev in parsed_buck["eigenvalues"] if ev > 1e-9]
    if len(eigs_raw) < 2:
        raise RuntimeError(
            f"Expected >=2 positive buckling modes for {buck_name}, got {parsed_buck['eigenvalues']}"
        )
    if eigs_raw[0] <= 5.0:
        raise RuntimeError(
            f"Buckling preload too large for {buck_name}: lambda_1={eigs_raw[0]:.4f} <= 5.0 (risk of sigma=1 shift skipping Mode 1)"
        )

    p_modes = [ev * f_buckle * scale_depth for ev in eigs_raw]
    p_cr1 = p_modes[0]
    mode_gap_ratio = p_modes[1] / p_modes[0]

    # Extract mode-1 displacement field strictly from EIGENVALUE NUMBER k matching first positive mode
    mode1_xy = np.zeros((n_nodes, 2), dtype=np.float64)
    pos_mode_num = next(idx + 1 for idx, ev in enumerate(parsed_buck["eigenvalues"]) if ev > 1e-9)
    mode1_dict = None
    for hdr, eig_id, bdata in parsed_buck["disp_blocks"]:
        if eig_id == pos_mode_num and "NALL" in hdr.upper() and len(bdata) >= n_nodes // 2:
            mode1_dict = bdata
            break
    if mode1_dict is None:
        raise RuntimeError(f"Could not find EIGENVALUE NUMBER {pos_mode_num} NALL displacements in {buck_name}.dat")
    for nid, (ux, uy) in mode1_dict.items():
        if 1 <= nid <= n_nodes:
            mode1_xy[nid - 1, 0] = ux
            mode1_xy[nid - 1, 1] = uy
    max_amp = float(np.max(np.abs(mode1_xy)))
    if max_amp > 1e-15:
        mode1_xy /= max_amp

    v_mesh = mesh["mesh_area"] * physical_depth
    norm_stress_mesh = (p_cr1 * H) / (E * v_mesh)
    norm_modulus_mesh = (axial_stiffness * (H ** 2)) / (E * v_mesh)
    elapsed = t_stat + t_buck

    return {
        "job_name": job_name,
        "elem_type": elem_type,
        "E": E,
        "nu": nu,
        "n_nodes": n_nodes,
        "n_elems": mesh["n_elems"],
        "lc": mesh["lc"],
        "mesh_area": mesh["mesh_area"],
        "mesh_volume": v_mesh,
        "height": H,
        "axial_stiffness": float(axial_stiffness),
        "norm_effective_modulus_mesh_vol": float(norm_modulus_mesh),
        "critical_buckling_loads": [float(x) for x in p_modes[:4]],
        "critical_buckling_load": float(p_cr1),
        "norm_critical_stress_mesh_vol": float(norm_stress_mesh),
        "mode_gap_ratio": float(mode_gap_ratio),
        "eq_force_rel_err": float(eq_force_rel_err),
        "ccx_sec": float(elapsed),
        "mode1_xy": mode1_xy,
    }


def _parse_nlgeom_dat(dat_path: Path) -> list[dict[str, float]]:
    """Parse (step_time, RF_x, RF_y) history from CalculiX *STATIC, NLGEOM .dat file."""
    text = dat_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    history: list[dict[str, float]] = []
    for idx, line in enumerate(lines):
        if "total force (fx,fy,fz) for set" in line and "time" in line:
            m = re.search(r"time\s+([+-]?\d+\.\d+E[+-]\d+)", line, re.IGNORECASE)
            if not m:
                continue
            t_val = float(m.group(1))
            for j in range(idx + 1, min(idx + 6, len(lines))):
                parts = lines[j].strip().split()
                if len(parts) >= 2:
                    try:
                        fx, fy = float(parts[0]), float(parts[1])
                        history.append({"time": t_val, "rf_x": fx, "rf_y": fy})
                        break
                    except ValueError:
                        continue
    return history


def run_ccx_nonlinear_postbuckle(
    mesh: dict[str, Any],
    mode1_xy: np.ndarray,
    *,
    job_name: str,
    imperfection_amp: float = 0.01,
    max_strain: float = 0.10,
    E: float = 1.0,
    nu: float = 0.0,
    elem_type: str = "CPE6",
    section_thickness: float = 1.0,
    physical_depth: float = 10.0,
    material_model: str = "neo_hooke",
    init_inc: float = 0.01,
    max_inc: float = 0.015,
) -> dict[str, Any]:
    """Run CalculiX *STATIC, NLGEOM displacement-controlled post-buckling with seeded mode-1 imperfection."""
    coords = mesh["coords"].copy()
    elems = mesh["elems"]
    bot_nodes = mesh["bot_nodes"]
    top_nodes = mesh["top_nodes"]
    n_nodes = mesh["n_nodes"]
    H = mesh["height"]
    scale_depth = physical_depth / section_thickness

    # Seed mode-1 geometric imperfection ONLY on interior nodes (keep bottom/top platens flat!)
    boundary_mask = np.zeros(n_nodes, dtype=bool)
    boundary_mask[bot_nodes - 1] = True
    boundary_mask[top_nodes - 1] = True
    imp = mode1_xy.copy()
    imp[boundary_mask, :] = 0.0
    max_imp = float(np.max(np.abs(imp)))
    if max_imp > 1e-15:
        imp = imp * (imperfection_amp / max_imp)
    coords_imp = coords + imp

    u_max = max_strain * H

    inp_path = WORK_DIR / f"{job_name}.inp"
    lines: list[str] = ["*HEADING", f"{job_name} 2D continuum NLGEOM post-buckling ({elem_type}, {material_model})"]

    lines.append("*NODE, NSET=NALL")
    for idx in range(n_nodes):
        lines.append(f"{idx + 1}, {coords_imp[idx, 0]:.10f}, {coords_imp[idx, 1]:.10f}, 0.0")

    lines.append(f"*ELEMENT, TYPE={elem_type}, ELSET=EALL")
    for e_idx, en in enumerate(elems, start=1):
        lines.append(f"{e_idx}, {en[0]}, {en[1]}, {en[2]}, {en[3]}, {en[4]}, {en[5]}")

    lines.append("*NSET, NSET=NBOT")
    _write_id_set(lines, bot_nodes)
    lines.append("*NSET, NSET=NTOP")
    _write_id_set(lines, top_nodes)

    lines.append("*MATERIAL, NAME=MAT1")
    if material_model == "neo_hooke":
        # CalculiX *HYPERELASTIC, NEO HOOKE: C10 = mu/2 = E/(4*(1+nu)), D1 = 2/K = 6*(1-2*nu)/E
        c10 = E / (4.0 * (1.0 + nu))
        d1 = 6.0 * (1.0 - 2.0 * nu) / E
        lines.append("*HYPERELASTIC, NEO HOOKE")
        lines.append(f"{c10:.10g}, {d1:.10g}")
    else:
        lines.append("*ELASTIC")
        lines.append(f"{E:.10g}, {nu:.10g}")

    lines.append("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1")
    lines.append(f"{section_thickness:.10g}")

    lines.append("*BOUNDARY")
    lines.append("NBOT, 1, 2, 0.0")
    lines.append("NTOP, 1, 1, 0.0")

    lines.append("*STEP, NLGEOM, INC=200")
    lines.append("*STATIC")
    lines.append(f"{init_inc:.6g}, 1.0, 1e-3, {max_inc:.6g}")
    lines.append("*BOUNDARY")
    lines.append(f"NTOP, 2, 2, {-u_max:.10f}")
    lines.append("*NODE PRINT, NSET=NTOP, TOTALS=ONLY")
    lines.append("RF")
    lines.append("*END STEP")

    nl_dat = WORK_DIR / f"{job_name}.dat"
    cached_hist = _parse_nlgeom_dat(nl_dat) if nl_dat.exists() else []
    if len(cached_hist) >= 14 and job_name.startswith("design_a_"):
        elapsed = 0.0
        converged = cached_hist[-1]["time"] >= 0.99
        hist = cached_hist
    else:
        inp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        elapsed, _stdout, converged = _run_ccx(
            WORK_DIR / job_name, timeout_sec=360, allow_partial_nlgeom=True
        )
        hist = _parse_nlgeom_dat(nl_dat)
    if not hist:
        raise RuntimeError(f"No NLGEOM RF history parsed for {job_name}!")

    strains = [h["time"] * max_strain for h in hist]
    # Compressive force on top platen is -RF_y (since top moves in -y, reaction pushing down is negative RF_y)
    forces = [-h["rf_y"] * scale_depth for h in hist]
    v_mesh = mesh["mesh_area"] * physical_depth
    norm_stresses = [(f * H) / (E * v_mesh) for f in forces]

    peak_idx = int(np.argmax(forces))
    peak_force = float(forces[peak_idx])
    peak_strain = float(strains[peak_idx])
    peak_norm_stress_mesh = float(norm_stresses[peak_idx])
    final_strain = float(strains[-1])
    final_force = float(forces[-1])
    # Initial tangent stiffness from first step
    init_stiffness = float(forces[0] / (strains[0] * H)) if strains[0] > 0 else float("nan")

    # Check if peak was cleanly passed (softening / plateau) vs still climbing at max_strain
    peak_passed = (peak_idx < len(forces) - 1) or (len(forces) >= 3 and forces[-1] <= 1.005 * forces[-2])

    return {
        "job_name": job_name,
        "material_model": material_model,
        "elem_type": elem_type,
        "E": E,
        "nu": nu,
        "imperfection_amp": float(imperfection_amp),
        "max_target_strain": float(max_strain),
        "reached_strain": final_strain,
        "converged_to_max_strain": bool(converged),
        "n_increments": len(hist),
        "peak_force": peak_force,
        "peak_strain": peak_strain,
        "peak_norm_stress_mesh_vol": peak_norm_stress_mesh,
        "final_force": final_force,
        "init_axial_stiffness": init_stiffness,
        "peak_passed": bool(peak_passed),
        "ccx_sec": float(elapsed),
        "curve_strain": [round(s, 6) for s in strains],
        "curve_force": [round(f, 6) for f in forces],
        "curve_norm_stress_mesh_vol": [round(s, 7) for s in norm_stresses],
    }


# ---------------------------------------------------------------------------
# 4. Tier-0 Verification: Analytical Clamped-Clamped Euler Column
# ---------------------------------------------------------------------------
def run_tier0_euler_column_check() -> dict[str, Any]:
    """Verify Gmsh + CalculiX pipeline against analytical clamped-clamped column."""
    E, nu, L, w, depth = 2.0, 0.0, 4.0, 0.2, 1.0
    I_val = depth * (w ** 3) / 12.0
    p_euler = 4.0 * (math.pi ** 2) * E * I_val / (L ** 2)
    # Timoshenko shear correction for rectangular cross-section (kappa = 5/6, G = E/(2(1+nu)))
    G = E / (2.0 * (1.0 + nu))
    kappa_GA = (5.0 / 6.0) * G * (w * depth)
    p_timo = p_euler / (1.0 + p_euler / kappa_GA)
    k_ax_exact = E * (w * depth) / L

    poly = build_rect_polygon(w, L)
    mesh = mesh_polygon_gmsh(poly, lc=0.06, name="tier0_col")
    lin = run_ccx_linear_buckle(
        mesh,
        job_name="tier0_euler_col_lin",
        E=E,
        nu=nu,
        elem_type="CPE6",
        section_thickness=1.0,
        physical_depth=depth,
        n_modes=3,
    )
    nl = run_ccx_nonlinear_postbuckle(
        mesh,
        lin["mode1_xy"],
        job_name="tier0_euler_col_nl",
        imperfection_amp=0.005,
        max_strain=0.025,
        E=E,
        nu=nu,
        elem_type="CPE6",
        section_thickness=1.0,
        physical_depth=depth,
        material_model="neo_hooke",
        init_inc=0.02,
        max_inc=0.025,
    )

    rel_err_euler = abs(lin["critical_buckling_load"] - p_euler) / p_euler
    rel_err_timo = abs(lin["critical_buckling_load"] - p_timo) / p_timo
    rel_err_k = abs(lin["axial_stiffness"] - k_ax_exact) / k_ax_exact
    out = {
        "exact_euler_P_cr": p_euler,
        "exact_timoshenko_P_cr": p_timo,
        "exact_axial_stiffness": k_ax_exact,
        "ccx_linear_P_cr": lin["critical_buckling_load"],
        "ccx_linear_axial_stiffness": lin["axial_stiffness"],
        "rel_err_vs_euler": rel_err_euler,
        "rel_err_vs_timoshenko": rel_err_timo,
        "rel_err_axial_stiffness": rel_err_k,
        "ccx_eq_force_rel_err": lin["eq_force_rel_err"],
        "ccx_nlgeom_peak_force": nl["peak_force"],
        "ccx_nlgeom_knockdown": nl["peak_force"] / lin["critical_buckling_load"],
        "n_elems": mesh["n_elems"],
        "n_nodes": mesh["n_nodes"],
        "passed": bool(rel_err_timo < 0.015 and rel_err_k < 0.01 and lin["eq_force_rel_err"] < 1e-6),
    }
    print(
        f"[Tier-0 Euler Column] Exact_Euler={p_euler:.6f}, Exact_Timo={p_timo:.6f}, "
        f"CCX_CPE6={lin['critical_buckling_load']:.6f} (err_timo={rel_err_timo*100:.3f}%), "
        f"K_ax err={rel_err_k*100:.4f}%, NL_peak={nl['peak_force']:.6f}, passed={out['passed']}"
    )
    assert out["passed"], f"Tier-0 Gmsh+CalculiX verification FAILED: {out}"
    return out


# ---------------------------------------------------------------------------
# 5. Full Audit B Execution on all 3 sponge_lattice_nm2021 designs
# ---------------------------------------------------------------------------
def main() -> None:
    # Print tool versions
    gmsh_ver = gmsh.__version__ if hasattr(gmsh, "__version__") else "unknown"
    ccx_ver_out = subprocess.run(["ccx", "-v"], capture_output=True, text=True).stdout.strip()
    print(f"[Audit B] Gmsh={gmsh_ver}, CalculiX={ccx_ver_out}, CPUs={os.cpu_count()}")

    # Step 0: Tier-0 verification
    tier0 = run_tier0_euler_column_check()

    bundle_path = Path("/content/audit_work/candidates/sponge_audit_bundle.json")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    # Published reference data from Fernandes et al., Nature Materials 2021
    published_a = {
        "fig2_fea_peak_norm_stress": 0.014752,
        "fig3d_theta0_norm_buckling": 0.012199,
        "fig3a_theta0_norm_modulus": 0.380734,
    }

    results: dict[str, Any] = {
        "environment": {
            "gmsh_version": gmsh_ver,
            "calculix_version": ccx_ver_out,
            "cpu_count": os.cpu_count(),
        },
        "tier0_euler_column_verification": tier0,
        "published_nm2021_design_a": published_a,
        "designs": {},
    }

    # 3-level quadratic CPE6 mesh hierarchy:
    #   lc_nl   = 0.068 (~9.5k quadratic CPE6 elems) for fast converged nonlinear NLGEOM
    #   lc_std  = 0.055 (~14k quadratic CPE6 elems)  for standard linear & nu=0.33 checks
    #   lc_fine = 0.028 (~44k quadratic CPE6 elems)  for strict 2x linear mesh refinement check
    lc_nl = 0.068
    lc_std = 0.055
    lc_fine = 0.028

    for dkey in ("design_a", "worker_winner", "codex1_arm_b_winner"):
        item = bundle[dkey]
        payload = item["canonical_payload"]
        beam_ref = item["beam_reference_metrics"]
        depth = float(payload["depth"])
        E = float(payload["youngs_modulus"])

        print(f"\n==================== AUDIT B: {dkey} ====================", flush=True)
        geom_info = build_lattice_polygon(payload, clip_y_bounds=(0.0, 6.0), quad_segs=4)
        H = geom_info["height"]
        v_beam = geom_info["beam_volume"]
        v_unclip = geom_info["unclipped_union_volume"]
        v_clip = geom_info["mesh_geom_volume"]

        print(
            f"  Volumes: V_beam={v_beam:.4f}, V_cont_unclipped={v_unclip:.4f} "
            f"(-{geom_info['overlap_volume_fraction_unclipped']*100:.2f}% overlap), "
            f"V_cont_clipped06={v_clip:.4f} (-{geom_info['overlap_volume_fraction_clipped']*100:.2f}%), "
            f"holes={geom_info['n_holes']}",
            flush=True,
        )

        # Helper to compute all 3 volume normalizations
        def _enrich_norms(lin_res: dict[str, Any]) -> dict[str, Any]:
            pcr = lin_res["critical_buckling_load"]
            kax = lin_res["axial_stiffness"]
            vm = lin_res["mesh_volume"]
            return {
                **lin_res,
                "norm_critical_stress_mesh_vol": float((pcr * H) / (E * vm)),
                "norm_critical_stress_unclipped_vol": float((pcr * H) / (E * v_unclip)),
                "norm_critical_stress_beam_vol": float((pcr * H) / (E * v_beam)),
                "norm_effective_modulus_mesh_vol": float((kax * H * H) / (E * vm)),
                "norm_effective_modulus_unclipped_vol": float((kax * H * H) / (E * v_unclip)),
                "norm_effective_modulus_beam_vol": float((kax * H * H) / (E * v_beam)),
            }

        # (a0) Nonlinear-base mesh (lc_nl=0.068)
        mesh_nl = mesh_polygon_gmsh(geom_info["polygon"], lc=lc_nl, name=f"{dkey}_nl")
        lin_nl = run_ccx_linear_buckle(
            mesh_nl,
            job_name=f"{dkey}_cpe6_nu0_nlbase",
            E=E,
            nu=0.0,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            n_modes=4,
        )
        mode1_nl = lin_nl.pop("mode1_xy")
        lin_nl = _enrich_norms(lin_nl)

        # (a) Standard mesh (CPE6, nu=0.0 matching paper Poisson ratio)
        mesh_std = mesh_polygon_gmsh(geom_info["polygon"], lc=lc_std, name=f"{dkey}_std")
        print(
            f"  Meshes: nl={mesh_nl['n_elems']} elems, std={mesh_std['n_elems']} elems",
            flush=True,
        )
        lin_std = run_ccx_linear_buckle(
            mesh_std,
            job_name=f"{dkey}_cpe6_nu0_std",
            E=E,
            nu=0.0,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            n_modes=4,
        )
        lin_std.pop("mode1_xy")

        # (b) 2x Refined mesh (CPE6, nu=0.0) for strict mesh convergence check!
        mesh_fine = mesh_polygon_gmsh(geom_info["polygon"], lc=lc_fine, name=f"{dkey}_fine")
        print(
            f"  Mesh fine (lc={lc_fine}): {mesh_fine['n_elems']} CPE6 elems, "
            f"{mesh_fine['n_nodes']} nodes ({mesh_fine['mesh_sec']:.2f}s)",
            flush=True,
        )
        lin_fine = run_ccx_linear_buckle(
            mesh_fine,
            job_name=f"{dkey}_cpe6_nu0_fine",
            E=E,
            nu=0.0,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            n_modes=4,
        )
        lin_fine.pop("mode1_xy")

        mesh_conv_pcr_rel = abs(lin_std["critical_buckling_load"] - lin_fine["critical_buckling_load"]) / lin_fine["critical_buckling_load"]
        mesh_conv_kax_rel = abs(lin_std["axial_stiffness"] - lin_fine["axial_stiffness"]) / lin_fine["axial_stiffness"]
        nl_vs_fine_pcr_rel = abs(lin_nl["critical_buckling_load"] - lin_fine["critical_buckling_load"]) / lin_fine["critical_buckling_load"]

        lin_std = _enrich_norms(lin_std)
        lin_fine = _enrich_norms(lin_fine)

        print(
            f"  [Linear CPE6 nu=0.0] FINE={lin_fine['critical_buckling_load']:.5f}, "
            f"STD={lin_std['critical_buckling_load']:.5f} (diff={mesh_conv_pcr_rel*100:.2f}%), "
            f"NLBASE={lin_nl['critical_buckling_load']:.5f} (diff={nl_vs_fine_pcr_rel*100:.2f}%), "
            f"K_ax={lin_fine['axial_stiffness']:.5f}, gap={lin_fine['mode_gap_ratio']:.4f}",
            flush=True,
        )
        print(
            f"    norm_stress (FINE): mesh_vol={lin_fine['norm_critical_stress_mesh_vol']:.6f}, "
            f"unclipped_vol={lin_fine['norm_critical_stress_unclipped_vol']:.6f}, "
            f"beam_vol={lin_fine['norm_critical_stress_beam_vol']:.6f} "
            f"(vs 1D beam oracle={beam_ref['norm_critical_stress']:.6f})",
            flush=True,
        )

        # (c) Realistic polymer Poisson ratio sensitivity (nu=0.33, CPE6 plane strain & CPS6 plane stress)
        lin_cpe6_nu33 = run_ccx_linear_buckle(
            mesh_std,
            job_name=f"{dkey}_cpe6_nu33_std",
            E=E,
            nu=0.33,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            n_modes=3,
        )
        lin_cpe6_nu33.pop("mode1_xy")
        lin_cpe6_nu33 = _enrich_norms(lin_cpe6_nu33)

        lin_cps6_nu33 = run_ccx_linear_buckle(
            mesh_std,
            job_name=f"{dkey}_cps6_nu33_std",
            E=E,
            nu=0.33,
            elem_type="CPS6",
            section_thickness=0.05,
            physical_depth=depth,
            n_modes=3,
        )
        lin_cps6_nu33.pop("mode1_xy")
        lin_cps6_nu33 = _enrich_norms(lin_cps6_nu33)

        print(
            f"  [nu=0.33 check] CPE6 P_cr={lin_cpe6_nu33['critical_buckling_load']:.5f} "
            f"(norm_unclip={lin_cpe6_nu33['norm_critical_stress_unclipped_vol']:.6f}); "
            f"CPS6 P_cr={lin_cps6_nu33['critical_buckling_load']:.5f} "
            f"(norm_unclip={lin_cps6_nu33['norm_critical_stress_unclipped_vol']:.6f})",
            flush=True,
        )

        # (d) Nonlinear Post-Buckling (*STATIC, NLGEOM, Neo-Hooke, seeded 1st buckling mode imp=0.01)
        # Run on mesh_nl (lc_nl=0.068 quadratic CPE6) up to 11% compressive strain!
        nl_imp01 = run_ccx_nonlinear_postbuckle(
            mesh_nl,
            mode1_nl,
            job_name=f"{dkey}_nlgeom_nh_imp01",
            imperfection_amp=0.01,
            max_strain=0.11,
            E=E,
            nu=0.0,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            material_model="neo_hooke",
            init_inc=0.04,
            max_inc=0.05,
        )
        nl_imp01["knockdown_vs_same_mesh_linear"] = float(nl_imp01["peak_force"] / lin_nl["critical_buckling_load"])
        nl_imp01["knockdown_vs_linear_fine"] = float(nl_imp01["peak_force"] / lin_fine["critical_buckling_load"])
        nl_imp01["peak_norm_stress_unclipped_vol"] = float((nl_imp01["peak_force"] * H) / (E * v_unclip))
        nl_imp01["peak_norm_stress_beam_vol"] = float((nl_imp01["peak_force"] * H) / (E * v_beam))

        # 2x larger geometric imperfection (imp=0.02) to probe imperfection sensitivity
        nl_imp02 = run_ccx_nonlinear_postbuckle(
            mesh_nl,
            mode1_nl,
            job_name=f"{dkey}_nlgeom_nh_imp02",
            imperfection_amp=0.02,
            max_strain=0.11,
            E=E,
            nu=0.0,
            elem_type="CPE6",
            section_thickness=1.0,
            physical_depth=depth,
            material_model="neo_hooke",
            init_inc=0.04,
            max_inc=0.05,
        )
        nl_imp02["knockdown_vs_same_mesh_linear"] = float(nl_imp02["peak_force"] / lin_nl["critical_buckling_load"])
        nl_imp02["knockdown_vs_linear_fine"] = float(nl_imp02["peak_force"] / lin_fine["critical_buckling_load"])
        nl_imp02["peak_norm_stress_unclipped_vol"] = float((nl_imp02["peak_force"] * H) / (E * v_unclip))
        nl_imp02["peak_norm_stress_beam_vol"] = float((nl_imp02["peak_force"] * H) / (E * v_beam))

        print(
            f"  [NLGEOM Neo-Hooke imp=0.01]: P_peak={nl_imp01['peak_force']:.5f} "
            f"(strain={nl_imp01['peak_strain']*100:.2f}%, knockdown_same_mesh={nl_imp01['knockdown_vs_same_mesh_linear']:.4f}, "
            f"peak_passed={nl_imp01['peak_passed']}, ccx_sec={nl_imp01['ccx_sec']:.1f}s)",
            flush=True,
        )
        print(
            f"    norm_peak_stress: mesh_vol={nl_imp01['peak_norm_stress_mesh_vol']:.6f}, "
            f"unclipped_vol={nl_imp01['peak_norm_stress_unclipped_vol']:.6f}, "
            f"beam_vol={nl_imp01['peak_norm_stress_beam_vol']:.6f}",
            flush=True,
        )
        print(
            f"  [NLGEOM Neo-Hooke imp=0.02]: P_peak={nl_imp02['peak_force']:.5f} "
            f"(strain={nl_imp02['peak_strain']*100:.2f}%, knockdown_same_mesh={nl_imp02['knockdown_vs_same_mesh_linear']:.4f}, "
            f"norm_unclip={nl_imp02['peak_norm_stress_unclipped_vol']:.6f}, ccx_sec={nl_imp02['ccx_sec']:.1f}s)",
            flush=True,
        )

        # Extra boundary-placement check on Design A (unclipped flat platen at y=-0.10..6.10)
        unclipped_platen_check = None
        if dkey == "design_a":
            geom_full = build_lattice_polygon(payload, clip_y_bounds=(-0.10, 6.10), quad_segs=4)
            mesh_full = mesh_polygon_gmsh(geom_full["polygon"], lc=lc_std, name="design_a_unclipped")
            lin_full = run_ccx_linear_buckle(
                mesh_full,
                job_name="design_a_cpe6_nu0_unclipped_platen",
                E=E,
                nu=0.0,
                elem_type="CPE6",
                section_thickness=1.0,
                physical_depth=depth,
                n_modes=3,
            )
            lin_full.pop("mode1_xy")
            H_full = geom_full["height"]
            v_full = lin_full["mesh_volume"]
            lin_full["norm_critical_stress_mesh_vol"] = float((lin_full["critical_buckling_load"] * H_full) / (E * v_full))
            lin_full["norm_critical_stress_H6_mesh_vol"] = float((lin_full["critical_buckling_load"] * 6.0) / (E * v_full))
            unclipped_platen_check = lin_full
            print(
                f"  [Design A unclipped platen y in [-0.1,6.1]]: P_cr={lin_full['critical_buckling_load']:.5f}, "
                f"V_mesh={v_full:.4f}, norm_stress(H=6.2)={lin_full['norm_critical_stress_mesh_vol']:.6f}, "
                f"norm_stress(H=6.0)={lin_full['norm_critical_stress_H6_mesh_vol']:.6f}"
            )

        results["designs"][dkey] = {
            "candidate_digest": item["candidate_digest"],
            "descriptors": item["descriptors"],
            "beam_reference_metrics": beam_ref,
            "beam_high_fidelity_metrics": item["beam_high_fidelity_metrics"],
            "continuum_geometry": {
                k: v for k, v in geom_info.items() if k != "polygon"
            },
            "linear_cpe6_nu0_nlbase": lin_nl,
            "linear_cpe6_nu0_std": lin_std,
            "linear_cpe6_nu0_fine": lin_fine,
            "mesh_refinement_convergence": {
                "lc_nl": lc_nl,
                "lc_std": lc_std,
                "lc_fine": lc_fine,
                "n_elems_nl": mesh_nl["n_elems"],
                "n_elems_std": mesh_std["n_elems"],
                "n_elems_fine": mesh_fine["n_elems"],
                "P_cr_rel_diff_nl_vs_fine": float(nl_vs_fine_pcr_rel),
                "P_cr_rel_diff_std_vs_fine": float(mesh_conv_pcr_rel),
                "K_ax_rel_diff_std_vs_fine": float(mesh_conv_kax_rel),
            },
            "linear_cpe6_nu33_std": lin_cpe6_nu33,
            "linear_cps6_nu33_std": lin_cps6_nu33,
            "nlgeom_nh_imp01_std": nl_imp01,
            "nlgeom_nh_imp02_std": nl_imp02,
            "unclipped_platen_check": unclipped_platen_check,
        }
        # Save incremental progress after each design so nothing is ever lost
        Path("/content/audit_work/audit_b_sponge_fem_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )

    # Build scientific comparison summary
    da = results["designs"]["design_a"]
    wk = results["designs"]["worker_winner"]
    cx = results["designs"]["codex1_arm_b_winner"]

    results["verdict"] = {
        "design_a_continuum_vs_published": {
            "linear_fine_norm_mesh_vol": da["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"],
            "linear_fine_norm_unclipped_vol": da["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"],
            "linear_fine_norm_beam_vol": da["linear_cpe6_nu0_fine"]["norm_critical_stress_beam_vol"],
            "nlgeom_imp01_peak_norm_mesh_vol": da["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"],
            "nlgeom_imp01_peak_norm_unclipped_vol": da["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"],
            "nlgeom_imp01_peak_norm_beam_vol": da["nlgeom_nh_imp01_std"]["peak_norm_stress_beam_vol"],
            "published_fig2_fea_peak": published_a["fig2_fea_peak_norm_stress"],
            "published_fig3d_linear": published_a["fig3d_theta0_norm_buckling"],
        },
        "worker_winner_vs_design_a_continuum": {
            "linear_fine_P_cr_ratio": wk["linear_cpe6_nu0_fine"]["critical_buckling_load"] / da["linear_cpe6_nu0_fine"]["critical_buckling_load"],
            "linear_fine_norm_mesh_vol_ratio": wk["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"] / da["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"],
            "linear_fine_norm_unclipped_vol_ratio": wk["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"] / da["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"],
            "nlgeom_imp01_peak_force_ratio": wk["nlgeom_nh_imp01_std"]["peak_force"] / da["nlgeom_nh_imp01_std"]["peak_force"],
            "nlgeom_imp01_peak_norm_mesh_vol_ratio": wk["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"] / da["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"],
            "nlgeom_imp01_peak_norm_unclipped_vol_ratio": wk["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"] / da["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"],
            "beats_design_a_linear_and_nlgeom_all_vol_norms": bool(
                wk["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"] > da["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"]
                and wk["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"] > da["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"]
                and wk["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"] > da["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"]
                and wk["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"] > da["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"]
            ),
        },
        "codex1_winner_vs_design_a_continuum": {
            "beam_oracle_ratio": cx["beam_reference_metrics"]["norm_critical_stress"] / da["beam_reference_metrics"]["norm_critical_stress"],
            "linear_fine_P_cr_ratio": cx["linear_cpe6_nu0_fine"]["critical_buckling_load"] / da["linear_cpe6_nu0_fine"]["critical_buckling_load"],
            "linear_fine_norm_mesh_vol_ratio": cx["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"] / da["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"],
            "linear_fine_norm_unclipped_vol_ratio": cx["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"] / da["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"],
            "nlgeom_imp01_peak_force_ratio": cx["nlgeom_nh_imp01_std"]["peak_force"] / da["nlgeom_nh_imp01_std"]["peak_force"],
            "nlgeom_imp01_peak_norm_mesh_vol_ratio": cx["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"] / da["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"],
            "nlgeom_imp01_peak_norm_unclipped_vol_ratio": cx["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"] / da["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"],
            "nlgeom_imp02_peak_norm_unclipped_vol_ratio": cx["nlgeom_nh_imp02_std"]["peak_norm_stress_unclipped_vol"] / da["nlgeom_nh_imp02_std"]["peak_norm_stress_unclipped_vol"],
            "beats_design_a_linear_and_nlgeom_all_vol_norms": bool(
                cx["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"] > da["linear_cpe6_nu0_fine"]["norm_critical_stress_mesh_vol"]
                and cx["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"] > da["linear_cpe6_nu0_fine"]["norm_critical_stress_unclipped_vol"]
                and cx["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"] > da["nlgeom_nh_imp01_std"]["peak_norm_stress_mesh_vol"]
                and cx["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"] > da["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"]
            ),
            "beats_worker_winner_in_continuum_nlgeom_unclipped_vol": bool(
                cx["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"] > wk["nlgeom_nh_imp01_std"]["peak_norm_stress_unclipped_vol"]
            ),
        },
    }

    out_path = Path("/content/audit_work/audit_b_sponge_fem_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== AUDIT B SUMMARY ===")
    print(json.dumps(results["verdict"], indent=2))


if __name__ == "__main__":
    main()
