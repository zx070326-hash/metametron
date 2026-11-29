"""Scale-Rich network geometry generator grounded in Both, Portela, Barabasi et al., Nature 2026.

Paper: "Scale-rich network-based metamaterials"
       Csaba Both, Andrew Yen-Jong Chen, Ting-Ting Gao, Niek Mooij, Mohammad Charara,
       Jayna Wadhwa, Carlos M. Portela, Albert-Laszlo Barabasi,
       Nature 659, 345-356 (2026), DOI: 10.1038/s41586-026-11191-2
Repo:  https://github.com/Barabasi-Lab/Scale-Rich-Metamaterials

Implements the exact 2D Scale-Rich growth rules from `generate_line_segments_dynamic_thickness.py`:
  1. Start from a square domain [0, box_size]^2.
  2. At each growth step n = 1, ..., n_cuts:
     - Select an existing void polygon with probability proportional to its area
       (Cowan's area-weighted iterated cell division).
     - Sample a nucleation point inside the chosen polygon and an orientation angle theta.
     - Grow a straight ligament bidirectionally until it intersects two boundary edges of
       that polygon, splitting the cell into two convex daughter polygons and creating
       conformal T-junction nodes.
     - Assign thickness according to the paper's power-law decay:
           t(n) = lambda_0 * n^(-alpha)
  3. Also provides uniform periodic square grids at matched relative density for Tier 0
     analytical limits and Iron Law 1 comparisons, plus the published Abaqus directional
     stiffness reference data from `Sample_files/Elastic_Stiffness_Examples/`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Exact published Abaqus 2D plane-strain (CPE6/CPE8R, nu=0.35) directional stiffness
# summary from `external_refs/Scale-Rich-Metamaterials/Sample_files/Elastic_Stiffness_Examples/`.
# All moduli are normalized by the constituent solid Young's modulus E_s.
PUBLISHED_NATURE2026_DATA: dict[str, dict[str, float]] = {
    "square_d40": {
        "relative_density": 0.40,
        "Ed_0": 0.2749356930620412,
        "Ed_45": 0.0388318,
        "Ed_90": 0.2749356930620412,
        "Ed_mean": 0.1036,
        "Ed_min": 0.0388,
        "Ed_max": 0.2749,
        "anisotropy_ratio": 7.082,
    },
    "hex_d40": {
        "relative_density": 0.40,
        "Ed_0": 0.12418226363532858,
        "Ed_45": 0.1192,
        "Ed_90": 0.1170,
        "Ed_mean": 0.1199,
        "Ed_min": 0.1170,
        "Ed_max": 0.1242,
        "anisotropy_ratio": 1.061,
    },
    "voronoi_d41": {
        "relative_density": 0.41,
        "Ed_0": 0.1034719667763454,
        "Ed_45": 0.1087,
        "Ed_90": 0.1037,
        "Ed_mean": 0.1060,
        "Ed_min": 0.1027,
        "Ed_max": 0.1094,
        "anisotropy_ratio": 1.066,
    },
    "sr_l0p01_a0_d43": {
        "lambda_0": 0.01,
        "alpha": 0.0,
        "relative_density": 0.43,
        "Ed_0": 0.0922440083563275,
        "Ed_45": 0.0803,
        "Ed_90": 0.1073,
        "Ed_mean": 0.1025,
        "Ed_min": 0.0789,
        "Ed_max": 0.1313,
        "anisotropy_ratio": 1.663,
    },
    "sr_l0p03_a3_d40": {
        "lambda_0": 0.03,
        "alpha": 0.3,
        "relative_density": 0.40,
        "Ed_0": 0.132446474257065,
        "Ed_45": 0.0817,
        "Ed_90": 0.0720,
        "Ed_mean": 0.1099,
        "Ed_min": 0.0710,
        "Ed_max": 0.1896,
        "anisotropy_ratio": 2.671,
    },
    "sr_l0p15_a9_d40": {
        "lambda_0": 0.15,
        "alpha": 0.9,
        "relative_density": 0.40,
        "Ed_0": 0.231369185929253,
        "Ed_45": 0.1058,
        "Ed_90": 0.0915,
        "Ed_mean": 0.1478,
        "Ed_min": 0.0883,
        "Ed_max": 0.2531,
        "anisotropy_ratio": 2.865,
    },
}


def compute_relative_density(
    nodes: list[list[float]] | np.ndarray,
    ligaments: list[list[int]] | np.ndarray,
    thicknesses: list[float] | np.ndarray,
    box_size: float = 1.0,
) -> float:
    """Compute exact 2D frame-network relative density sum(L_e * t_e) / box_size^2."""
    pts = np.asarray(nodes, dtype=np.float64)
    edges = np.asarray(ligaments, dtype=np.int64)
    t = np.asarray(thicknesses, dtype=np.float64)
    if len(edges) == 0:
        return 0.0
    dx = pts[edges[:, 1], 0] - pts[edges[:, 0], 0]
    dy = pts[edges[:, 1], 1] - pts[edges[:, 0], 1]
    L = np.hypot(dx, dy)
    return float(np.sum(L * t) / (box_size * box_size))


def _poly_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _sample_point_in_convex_poly(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniformly sample a point inside a convex polygon via fan triangulation."""
    n = len(pts)
    p0 = pts[0]
    areas = np.zeros(n - 2, dtype=np.float64)
    for i in range(n - 2):
        v1 = pts[i + 1] - p0
        v2 = pts[i + 2] - p0
        areas[i] = 0.5 * abs(v1[0] * v2[1] - v1[1] * v2[0])
    total = float(np.sum(areas))
    if total <= 1e-15:
        return np.mean(pts, axis=0)
    tri_idx = int(rng.choice(n - 2, p=areas / total))
    r1 = math.sqrt(float(rng.uniform(0.0, 1.0)))
    r2 = float(rng.uniform(0.0, 1.0))
    a = p0
    b = pts[tri_idx + 1]
    c = pts[tri_idx + 2]
    return (1.0 - r1) * a + r1 * (1.0 - r2) * b + r1 * r2 * c


def _clip_line_to_convex_polygon(
    pts: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    vertex_tol: float = 0.04,
) -> tuple[int, float, np.ndarray, int, float, np.ndarray] | None:
    """Intersect an infinite line (origin + s*direction) with a convex polygon's edges.

    Returns (edge_idx_1, u1, pt1, edge_idx_2, u2, pt2) with edge_idx_1 < edge_idx_2,
    where u in (vertex_tol, 1 - vertex_tol) is the edge parameter along edge e -> (e+1)%m.
    """
    m = len(pts)
    hits: list[tuple[int, float, np.ndarray]] = []
    dx, dy = float(direction[0]), float(direction[1])

    for e in range(m):
        p1 = pts[e]
        p2 = pts[(e + 1) % m]
        ex = float(p2[0] - p1[0])
        ey = float(p2[1] - p1[1])
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-12:
            continue
        rx = float(p1[0] - origin[0])
        ry = float(p1[1] - origin[1])
        # origin + s * d = p1 + u * e  =>  s * d - u * e = p1 - origin
        # u = (dx * ry - dy * rx) / denom
        u = (dx * ry - dy * rx) / denom
        if vertex_tol < u < 1.0 - vertex_tol:
            pt = p1 + u * (p2 - p1)
            hits.append((e, u, pt))

    if len(hits) != 2:
        return None
    hits.sort(key=lambda h: h[0])
    e1, u1, pt1 = hits[0]
    e2, u2, pt2 = hits[1]
    if e1 == e2:
        return None
    return e1, u1, pt1, e2, u2, pt2


def _project_thicknesses_to_density(
    lengths: np.ndarray,
    thicknesses: np.ndarray,
    target_density: float,
    min_thickness: float,
    max_thickness: float,
    box_size: float,
) -> np.ndarray:
    """Scale thicknesses monotonically (preserving power-law hierarchy) to hit target_density."""
    target_area = target_density * (box_size ** 2)
    t0 = np.clip(thicknesses.copy(), min_thickness, max_thickness)

    def _area(scale: float) -> float:
        return float(np.dot(lengths, np.clip(t0 * scale, min_thickness, max_thickness)))

    min_possible = float(np.dot(lengths, np.full_like(t0, min_thickness)))
    max_possible = float(np.dot(lengths, np.full_like(t0, max_thickness)))
    if target_area <= min_possible:
        return np.full_like(t0, min_thickness)
    if target_area >= max_possible:
        return np.full_like(t0, max_thickness)

    lo, hi = 1e-4, 1e4
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _area(mid) < target_area:
            lo = mid
        else:
            hi = mid
    return np.clip(t0 * 0.5 * (lo + hi), min_thickness, max_thickness)


def generate_scale_rich_network(
    *,
    n_cuts: int = 32,
    lambda_0: float = 0.045,
    alpha: float = 0.5,
    target_relative_density: float | None = 0.25,
    min_thickness: float = 0.006,
    max_thickness: float = 0.080,
    box_size: float = 1.0,
    seed: int = 2026,
    youngs_modulus: float = 1.0,
    poisson_ratio: float = 0.35,
    density: float = 1.0,
    design_name: str | None = None,
) -> dict[str, Any]:
    """Generate a conformal 2D Scale-Rich planar frame network following Nature 2026 rules.

    Every T-junction where a newly grown ligament meets an existing ligament splits the
    parent edge cleanly so the resulting graph has zero overlapping/crossing segments and
    exact nodal connectivity.
    """
    rng = np.random.default_rng(seed)

    # Nodes stored as list of [x, y]
    nodes: list[list[float]] = [
        [0.0, 0.0],
        [box_size, 0.0],
        [box_size, box_size],
        [0.0, box_size],
    ]

    # Each polygon is a CCW list of vertex indices.
    # Each undirected graph edge (min(u,v), max(u,v)) maps to its birth generation n >= 0.
    # Generation 0 = outer boundary frame; generations 1..n_cuts = grown Scale-Rich ligaments.
    polygons: list[list[int]] = [[0, 1, 2, 3]]
    edge_birth: dict[tuple[int, int], int] = {
        (0, 1): 1,
        (1, 2): 1,
        (2, 3): 1,
        (0, 3): 1,
    }

    def _edge_key(u: int, v: int) -> tuple[int, int]:
        return (u, v) if u < v else (v, u)

    def _split_edge_in_all_polygons(u: int, v: int, new_nid: int) -> None:
        """Insert new_nid between u and v in every polygon sharing directed edge (u,v) or (v,u)."""
        ek = _edge_key(u, v)
        gen = edge_birth.pop(ek, 1)
        edge_birth[_edge_key(u, new_nid)] = gen
        edge_birth[_edge_key(new_nid, v)] = gen
        for poly in polygons:
            m = len(poly)
            for idx in range(m):
                a = poly[idx]
                b = poly[(idx + 1) % m]
                if (a == u and b == v) or (a == v and b == u):
                    poly.insert(idx + 1, new_nid)
                    break

    min_seg_len = 0.035 * box_size
    min_poly_area = 0.0025 * (box_size ** 2)

    accepted_cuts = 0
    max_total_attempts = n_cuts * 80
    attempts = 0

    while accepted_cuts < n_cuts and attempts < max_total_attempts:
        attempts += 1
        areas = np.array(
            [_poly_area(np.asarray([nodes[idx] for idx in p], dtype=np.float64)) for p in polygons],
            dtype=np.float64,
        )
        valid_mask = areas > 2.5 * min_poly_area
        if not np.any(valid_mask):
            break
        weights = np.where(valid_mask, areas, 0.0)
        probs = weights / float(np.sum(weights))
        poly_idx = int(rng.choice(len(polygons), p=probs))
        poly = polygons[poly_idx]
        pts = np.asarray([nodes[idx] for idx in poly], dtype=np.float64)

        origin = _sample_point_in_convex_poly(pts, rng)
        theta = float(rng.uniform(0.0, math.pi))
        direction = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)

        hit = _clip_line_to_convex_polygon(pts, origin, direction, vertex_tol=0.12)
        if hit is None:
            continue
        e1, _u1, pt1, e2, _u2, pt2 = hit

        # Enforce minimum ligament length and minimum split sub-edge lengths
        if float(np.linalg.norm(pt2 - pt1)) < min_seg_len:
            continue
        m = len(poly)
        u1_a, u1_b = poly[e1], poly[(e1 + 1) % m]
        u2_a, u2_b = poly[e2], poly[(e2 + 1) % m]
        if (
            float(np.linalg.norm(pt1 - np.asarray(nodes[u1_a]))) < min_seg_len * 0.5
            or float(np.linalg.norm(pt1 - np.asarray(nodes[u1_b]))) < min_seg_len * 0.5
            or float(np.linalg.norm(pt2 - np.asarray(nodes[u2_a]))) < min_seg_len * 0.5
            or float(np.linalg.norm(pt2 - np.asarray(nodes[u2_b]))) < min_seg_len * 0.5
        ):
            continue

        # Build candidate daughter polygons to check area before committing
        sub1_pts = np.vstack([pt1, pts[e1 + 1 : e2 + 1], pt2])
        sub2_pts = np.vstack([pt2, pts[e2 + 1 :], pts[: e1 + 1], pt1])
        if _poly_area(sub1_pts) < min_poly_area or _poly_area(sub2_pts) < min_poly_area:
            continue

        # Commit new nodes and split both parent edges across neighboring polygons
        nid1 = len(nodes)
        nodes.append([round(float(pt1[0]), 9), round(float(pt1[1]), 9)])
        nid2 = len(nodes)
        nodes.append([round(float(pt2[0]), 9), round(float(pt2[1]), 9)])

        # Remove target polygon first, split shared edges in remaining polygons, then add daughters
        polygons.pop(poly_idx)
        _split_edge_in_all_polygons(u1_a, u1_b, nid1)
        _split_edge_in_all_polygons(u2_a, u2_b, nid2)

        poly1 = [nid1] + poly[e1 + 1 : e2 + 1] + [nid2]
        poly2 = [nid2] + poly[e2 + 1 :] + poly[: e1 + 1] + [nid1]
        polygons.append(poly1)
        polygons.append(poly2)

        accepted_cuts += 1
        edge_birth[_edge_key(nid1, nid2)] = accepted_cuts

    # Extract sorted ligaments and power-law thicknesses t(n) = lambda_0 * n^(-alpha)
    sorted_edges = sorted(edge_birth.keys())
    ligaments = [[u, v] for u, v in sorted_edges]
    births = [edge_birth[ek] for ek in sorted_edges]
    raw_t = np.array([lambda_0 * (float(b) ** (-alpha)) for b in births], dtype=np.float64)
    raw_t = np.clip(raw_t, min_thickness, max_thickness)

    pts_arr = np.asarray(nodes, dtype=np.float64)
    edge_arr = np.asarray(ligaments, dtype=np.int64)
    lengths = np.hypot(
        pts_arr[edge_arr[:, 1], 0] - pts_arr[edge_arr[:, 0], 0],
        pts_arr[edge_arr[:, 1], 1] - pts_arr[edge_arr[:, 0], 1],
    )

    if target_relative_density is not None:
        final_t = _project_thicknesses_to_density(
            lengths=lengths,
            thicknesses=raw_t,
            target_density=target_relative_density,
            min_thickness=min_thickness,
            max_thickness=max_thickness,
            box_size=box_size,
        )
    else:
        final_t = raw_t

    bottom_nodes = [i for i, p in enumerate(nodes) if p[1] <= 1e-6]
    top_nodes = [i for i, p in enumerate(nodes) if p[1] >= box_size - 1e-6]

    return {
        "design_name": design_name or f"ScaleRich_n{accepted_cuts}_a{alpha:.2f}_s{seed}",
        "nodes": nodes,
        "ligaments": ligaments,
        "thicknesses": [round(float(x), 12) for x in final_t],
        "birth_orders": births,
        "box_size": float(box_size),
        "depth": 1.0,
        "youngs_modulus": float(youngs_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "bc_mode": "uniaxial_compression",
        "bottom_nodes": bottom_nodes,
        "top_nodes": top_nodes,
        "applied_strain": 0.01,
        "load_angle_deg": 0.0,
    }


def build_uniform_square_grid(
    *,
    nx: int = 4,
    ny: int = 4,
    target_relative_density: float = 0.25,
    thickness: float | None = None,
    box_size: float = 1.0,
    youngs_modulus: float = 1.0,
    poisson_ratio: float = 0.35,
    density: float = 1.0,
    design_name: str = "Uniform_Square_Grid",
) -> dict[str, Any]:
    """Build a uniform nx x ny periodic square grid on [0, box_size]^2.

    Used both for Tier 0 exact analytical axial stiffness verification and for
    Iron Law 1 comparison against Scale-Rich networks at equal relative density.
    """
    xs = np.linspace(0.0, box_size, nx + 1)
    ys = np.linspace(0.0, box_size, ny + 1)
    nodes: list[list[float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append([round(float(xs[i]), 9), round(float(ys[j]), 9)])

    def _nid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    ligaments: list[list[int]] = []
    # Horizontal bars
    for j in range(ny + 1):
        for i in range(nx):
            ligaments.append([_nid(i, j), _nid(i + 1, j)])
    # Vertical bars
    for i in range(nx + 1):
        for j in range(ny):
            ligaments.append([_nid(i, j), _nid(i, j + 1)])

    # Total length = (ny+1)*box_size + (nx+1)*box_size
    total_len = (nx + ny + 2) * box_size
    t_val = (
        float(thickness)
        if thickness is not None
        else float(target_relative_density * (box_size ** 2) / total_len)
    )
    thicknesses = [round(t_val, 12)] * len(ligaments)
    bottom_nodes = [_nid(i, 0) for i in range(nx + 1)]
    top_nodes = [_nid(i, ny) for i in range(nx + 1)]

    return {
        "design_name": design_name,
        "nodes": nodes,
        "ligaments": ligaments,
        "thicknesses": thicknesses,
        "birth_orders": [1] * len(ligaments),
        "box_size": float(box_size),
        "depth": 1.0,
        "youngs_modulus": float(youngs_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "bc_mode": "uniaxial_compression",
        "bottom_nodes": bottom_nodes,
        "top_nodes": top_nodes,
        "applied_strain": 0.01,
        "load_angle_deg": 0.0,
    }
