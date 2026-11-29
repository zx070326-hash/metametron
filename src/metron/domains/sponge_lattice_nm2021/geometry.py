"""Exact 2D lattice geometry builders grounded in Fernandes et al., Nature Materials 2021.

DOI: 10.1038/s41563-020-0798-1
Reference code: external_refs/sponge-lattice/Code/Fig2/Analysis.py

Builds planar frame-beam graphs for Designs A, B, C, D by intersecting all crossing
wire segments, merging coincident nodes, and assigning strut roles ('perimeter',
'grid_v', 'grid_h', 'diagonal') and exact paper cross-section widths.
"""

from __future__ import annotations

import math
from typing import Any


# Published Fig. 2 FEA peak normalized effective stresses (Data/Fig2/Fig2Design*_FEA.csv)
# and Fig. 3a/3d linear modulus & buckling references (Data/Fig3/).
PUBLISHED_NM2021_DATA: dict[str, dict[str, float]] = {
    "A": {
        "fig2_fea_peak_norm_stress": 0.014752,
        "fig2_fea_init_slope": 0.005008,
        "fig3a_theta0_norm_modulus": 0.380734,
        "fig3d_theta0_norm_buckling": 0.012199,
    },
    "B": {
        "fig2_fea_peak_norm_stress": 0.011572,
        "fig2_fea_init_slope": 0.005114,
        "fig3a_theta0_norm_modulus": 0.380176,
        "fig3d_theta0_norm_buckling": 0.008674,
    },
    "C": {
        "fig2_fea_peak_norm_stress": 0.010677,
        "fig2_fea_init_slope": 0.004883,
        "fig3a_theta0_norm_modulus": 0.379189,
        "fig3d_theta0_norm_buckling": 0.007611,
    },
    "D": {
        "fig2_fea_peak_norm_stress": 0.008384,
        "fig2_fea_init_slope": 0.006156,
        "fig3a_theta0_norm_modulus": 0.512132,
        "fig3d_theta0_norm_buckling": 0.008025,
    },
}


def build_paper_design(
    design: str,
    *,
    n_cells: int = 3,
    spacing: float = 1.0,
    depth: float = 10.0,
    youngs_modulus: float = 1.0,
    density: float = 1.0,
    n_subdiv: int = 2,
    x2_override: float | None = None,
    width_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build exact Fig. 2 finite-size 2D lattice (n_cells x n_cells 2x2 unit cells).

    Designs:
      - 'A': Glass-sponge checkerboard double-diagonal (Euplectella aspergillum inspired)
      - 'B': Single-diagonal braced square grid
      - 'C': Cross-braced (every cell double-diagonal) square grid
      - 'D': Unbraced square grid (thickened struts for equal-mass comparison)
    """
    d_key = design.upper()
    if d_key not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown paper design '{design}'. Expected one of A, B, C, D.")

    dd = 0.1 * spacing
    perim_ratio = 2.0

    if d_key == "A":
        w_grid = dd
        w_diag = dd / 2.0
        w_perim = dd * perim_ratio
    elif d_key == "B":
        w_grid = dd
        w_diag = dd / math.sqrt(2.0)
        w_perim = dd * perim_ratio
    elif d_key == "C":
        w_grid = dd
        w_diag = dd / 2.0
        w_perim = dd * perim_ratio
    else:  # D
        w_grid = dd * (1.0 + math.sqrt(2.0) / 2.0)
        w_diag = 0.0
        w_perim = dd * perim_ratio

    role_width: dict[str, float] = {
        "perimeter_v": w_perim,
        "perimeter_h": w_perim,
        "grid_v": w_grid,
        "grid_h": w_grid,
        "diagonal": w_diag,
    }
    if width_overrides:
        role_width.update({k: float(v) for k, v in width_overrides.items()})

    L = 2.0 * spacing * n_cells
    segs: list[tuple[float, float, float, float, str]] = []

    # Orthogonal grid lines
    for k in range(2 * n_cells + 1):
        coord = k * spacing
        is_perim = k == 0 or k == 2 * n_cells
        segs.append((0.0, coord, L, coord, "perimeter_h" if is_perim else "grid_h"))
        segs.append((coord, 0.0, coord, L, "perimeter_v" if is_perim else "grid_v"))

    # Diagonal lines in each 2*spacing x 2*spacing unit cell (exact match to Code/Fig2/Analysis.py)
    x2 = (
        float(x2_override)
        if x2_override is not None
        else spacing / (math.sqrt(2.0) + 2.0)
    )
    for ix in range(n_cells):
        for iy in range(n_cells):
            ox = ix * 2.0 * spacing
            oy = iy * 2.0 * spacing
            if d_key == "B":
                dlines = [
                    (2.0 * spacing, 0.0, 0.0, 2.0 * spacing),
                    (spacing, 0.0, 2.0 * spacing, spacing),
                    (0.0, spacing, spacing, 2.0 * spacing),
                ]
            elif d_key == "C":
                dlines = [
                    (2.0 * spacing, 0.0, 0.0, 2.0 * spacing),
                    (spacing, 0.0, 2.0 * spacing, spacing),
                    (0.0, spacing, spacing, 2.0 * spacing),
                    (0.0, 0.0, 2.0 * spacing, 2.0 * spacing),
                    (0.0, spacing, spacing, 0.0),
                    (spacing, 2.0 * spacing, 2.0 * spacing, spacing),
                ]
            elif d_key == "A":
                dlines = [
                    (spacing - x2, 0.0, 2.0 * spacing, spacing + x2),
                    (spacing + x2, 0.0, 2.0 * spacing, spacing - x2),
                    (2.0 * spacing - x2, 0.0, 0.0, 2.0 * spacing - x2),
                    (2.0 * spacing, x2, x2, 2.0 * spacing),
                    (0.0, spacing - x2, spacing + x2, 2.0 * spacing),
                    (0.0, spacing + x2, spacing - x2, 2.0 * spacing),
                    (0.0, x2, x2, 0.0),
                    (2.0 * spacing - x2, 2.0 * spacing, 2.0 * spacing, 2.0 * spacing - x2),
                ]
            else:
                dlines = []
            for a, b, c, d in dlines:
                segs.append((ox + a, oy + b, ox + c, oy + d, "diagonal"))

    # Exact segment-segment intersection splitting
    split_params: list[set[float]] = [{0.0, 1.0} for _ in range(len(segs))]
    for i in range(len(segs)):
        x1, y1, x2s, y2s, _ = segs[i]
        dx1, dy1 = x2s - x1, y2s - y1
        for j in range(i + 1, len(segs)):
            x3, y3, x4, y4, _ = segs[j]
            dx2, dy2 = x4 - x3, y4 - y3
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) < 1e-12:
                continue
            t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
            u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
            if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
                split_params[i].add(round(min(max(t, 0.0), 1.0), 10))
                split_params[j].add(round(min(max(u, 0.0), 1.0), 10))

    node_map: dict[tuple[float, float], int] = {}
    nodes: list[list[float]] = []

    def get_node(x: float, y: float) -> int:
        key = (round(x, 7), round(y, 7))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append([key[0], key[1]])
        return node_map[key]

    struts: list[list[int]] = []
    widths: list[float] = []
    roles: list[str] = []
    seen_edges: set[tuple[int, int]] = set()

    for i, (x1, y1, x2s, y2s, role) in enumerate(segs):
        ts = sorted(split_params[i])
        for a, b in zip(ts[:-1], ts[1:]):
            if b - a < 1e-7:
                continue
            p1 = (x1 + a * (x2s - x1), y1 + a * (y2s - y1))
            p2 = (x1 + b * (x2s - x1), y1 + b * (y2s - y1))
            n1 = get_node(*p1)
            n2 = get_node(*p2)
            if n1 == n2:
                continue
            edge = (min(n1, n2), max(n1, n2))
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            struts.append([edge[0], edge[1]])
            widths.append(role_width[role])
            roles.append(role)

    bottom_nodes = [idx for idx, (_, y) in enumerate(nodes) if y <= 1e-6]
    top_nodes = [idx for idx, (_, y) in enumerate(nodes) if y >= L - 1e-6]

    return {
        "design_name": f"Design_{d_key}",
        "nodes": nodes,
        "struts": struts,
        "widths": widths,
        "roles": roles,
        "depth": float(depth),
        "youngs_modulus": float(youngs_modulus),
        "density": float(density),
        "bc_mode": "rigid_platen",
        "bottom_nodes": sorted(bottom_nodes),
        "top_nodes": sorted(top_nodes),
        "applied_strain": 0.01,
        "load_angle_deg": 0.0,
        "n_subdiv": int(n_subdiv),
    }


def compute_total_volume(
    nodes: list[list[float]],
    struts: list[list[int]],
    widths: list[float],
    depth: float,
) -> float:
    """Exact total strut material volume sum_e (L_e * w_e * depth)."""
    total = 0.0
    for (i, j), w in zip(struts, widths):
        L_e = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
        total += L_e * float(w) * float(depth)
    return total
