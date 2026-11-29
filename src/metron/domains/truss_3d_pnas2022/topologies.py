"""3D periodic truss unit-cell topologies and published benchmarks from Bastek et al., PNAS 2022.

Grounded directly in `external_refs/InvertibleTrussDesign/src/lattice_utils.py` and
`external_refs/InvertibleTrussDesign/data/prediction.csv`.

Every periodic unit cell is represented cleanly by:
- `cell_vectors`: 3x3 matrix whose rows are lattice vectors [a1, a2, a3]
- `nodes`: N x 3 Cartesian coordinates of unique periodic master nodes inside the unit cell
- `struts`: list of [i, j, sx, sy, sz] connecting master node i to periodic image (j + sx*a1 + sy*a2 + sz*a3)
- `radii`: list of M positive strut radii (circular cross-section)
- `E_s`: base material Young's modulus (default 114.0 GPa, Ti-6Al-4V as in main_predict.py)
- `nu_s`: base material Poisson's ratio (default 0.3 as in PNAS 2022)
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Voigt notation order matching Bastek et al. `src/voigt_rotation.py`:
# [(0,0), (1,1), (2,2), (1,2), (0,2), (0,1)] -> [11, 22, 33, 23, 13, 12]
VOIGT_21_NAMES = (
    "C11", "C12", "C13", "C14", "C15", "C16",
    "C22", "C23", "C24", "C25", "C26",
    "C33", "C34", "C35", "C36",
    "C44", "C45", "C46",
    "C55", "C56",
    "C66",
)

# Published cancellous bone stiffness tensors (GPa) from `data/prediction.csv`
# (Colabella et al. 2017, used in Bastek et al. PNAS 2022 Fig. 4 & main_predict.py with E_s = 114 GPa).
PNAS2022_BONE_TARGETS_21: dict[str, list[float]] = {
    "bone_sample_1": [
        0.268, 0.087, 0.152, -0.015, -0.011, -0.003,
        0.486, 0.195, 0.001, -0.066, 0.023,
        0.677, 0.010, 0.044, 0.011,
        0.175, -0.042, -0.005,
        0.198, 0.001,
        0.112,
    ],
    "bone_sample_2": [
        0.306, 0.152, 0.199, 0.060, -0.010, -0.010,
        1.202, 0.421, -0.025, 0.039, 0.052,
        1.885, -0.040, 0.067, 0.007,
        0.461, -0.089, -0.149,
        0.268, 0.064,
        0.256,
    ],
    "bone_sample_3": [
        0.573, 0.234, 0.219, -0.006, -0.015, 0.004,
        0.640, 0.253, -0.005, -0.016, 0.006,
        1.260, -0.017, 0.023, -0.003,
        0.317, -0.017, -0.002,
        0.246, 0.052,
        0.224,
    ],
    "bone_sample_4": [
        0.163, 0.075, 0.068, -0.008, -0.016, 0.010,
        0.350, 0.126, -0.018, -0.005, 0.018,
        0.606, 0.029, -0.004, -0.032,
        0.148, -0.023, 0.043,
        0.093, -0.014,
        0.110,
    ],
}


def voigt21_to_matrix6(c21: list[float] | np.ndarray) -> np.ndarray:
    """Convert 21 upper-triangular Voigt entries to a symmetric 6x6 stiffness matrix."""
    arr = np.asarray(c21, dtype=np.float64).reshape(21)
    C = np.zeros((6, 6), dtype=np.float64)
    idx = 0
    for i in range(6):
        for j in range(i, 6):
            C[i, j] = arr[idx]
            C[j, i] = arr[idx]
            idx += 1
    return C


def matrix6_to_voigt21(C: np.ndarray) -> list[float]:
    """Convert symmetric 6x6 stiffness matrix to 21 upper-triangular Voigt entries."""
    mat = np.asarray(C, dtype=np.float64).reshape(6, 6)
    out: list[float] = []
    for i in range(6):
        for j in range(i, 6):
            out.append(float(0.5 * (mat[i, j] + mat[j, i])))
    return out


def make_simple_cubic(
    radius: float = 0.05,
    L: float = 1.0,
    E_s: float = 114.0,
    nu_s: float = 0.3,
) -> dict[str, Any]:
    """Simple Cubic (SC, Bastek lattice_type=0): 1 master node, 3 orthogonal periodic struts."""
    return {
        "topology_class": "simple_cubic",
        "cell_vectors": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "nodes": [[0.0, 0.0, 0.0]],
        "struts": [
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ],
        "radii": [float(radius)] * 3,
        "E_s": float(E_s),
        "nu_s": float(nu_s),
    }


def make_bcc(
    radius: float = 0.04,
    L: float = 1.0,
    E_s: float = 114.0,
    nu_s: float = 0.3,
) -> dict[str, Any]:
    """Body-Centered Cubic (BCC, Bastek lattice_type=2): 2 master nodes, 8 body-diagonal struts."""
    struts = [
        [0, 1, 0, 0, 0],
        [0, 1, -1, 0, 0],
        [0, 1, 0, -1, 0],
        [0, 1, 0, 0, -1],
        [0, 1, -1, -1, 0],
        [0, 1, -1, 0, -1],
        [0, 1, 0, -1, -1],
        [0, 1, -1, -1, -1],
    ]
    return {
        "topology_class": "bcc",
        "cell_vectors": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "nodes": [[0.0, 0.0, 0.0], [0.5 * L, 0.5 * L, 0.5 * L]],
        "struts": struts,
        "radii": [float(radius)] * len(struts),
        "E_s": float(E_s),
        "nu_s": float(nu_s),
    }


def make_octet(
    radius: float = 0.03,
    L: float = 1.0,
    E_s: float = 114.0,
    nu_s: float = 0.3,
) -> dict[str, Any]:
    """Octet / FCC nearest-neighbor truss (Bastek lattice_type=1): 4 master nodes, 24 struts."""
    # 4 FCC master nodes: corner (0) and 3 face centers (1:xy, 2:xz, 3:yz)
    nodes = [
        [0.0, 0.0, 0.0],
        [0.5 * L, 0.5 * L, 0.0],
        [0.5 * L, 0.0, 0.5 * L],
        [0.0, 0.5 * L, 0.5 * L],
    ]
    # All 24 unique nearest-neighbor struts of length L / sqrt(2)
    struts: list[list[int]] = []
    # Corner (0) to xy-face (1): 4 struts
    for sx in (0, -1):
        for sy in (0, -1):
            struts.append([0, 1, sx, sy, 0])
    # Corner (0) to xz-face (2): 4 struts
    for sx in (0, -1):
        for sz in (0, -1):
            struts.append([0, 2, sx, 0, sz])
    # Corner (0) to yz-face (3): 4 struts
    for sy in (0, -1):
        for sz in (0, -1):
            struts.append([0, 3, 0, sy, sz])
    # Interior octahedron: face-to-face connections (1-2, 1-3, 2-3), 4 each = 12 struts
    for sy in (0, 1):
        for sz in (0, -1):
            struts.append([1, 2, 0, sy, sz])
    for sx in (0, 1):
        for sz in (0, -1):
            struts.append([1, 3, sx, 0, sz])
    for sx in (0, 1):
        for sy in (0, -1):
            struts.append([2, 3, sx, sy, 0])

    return {
        "topology_class": "octet",
        "cell_vectors": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "nodes": nodes,
        "struts": struts,
        "radii": [float(radius)] * len(struts),
        "E_s": float(E_s),
        "nu_s": float(nu_s),
    }


def make_sc_bcc_octet_compound(
    radii: list[float] | float = 0.025,
    L: float = 1.0,
    E_s: float = 114.0,
    nu_s: float = 0.3,
    affine_F: np.ndarray | list[list[float]] | None = None,
) -> dict[str, Any]:
    """Compound SC + BCC + Octet 3D periodic truss (5 master nodes, 35 struts).

    Superposes Bastek et al.'s three primary cubic families (lattice_type 0, 1, 2)
    without overlapping struts:
      - 3 SC axial struts (length L)
      - 8 BCC body-diagonal struts (length sqrt(3)/2 * L)
      - 24 Octet/FCC face-diagonal & octahedron struts (length L/sqrt(2))
    Optionally applies an affine deformation gradient F (det(F) > 0) as in PNAS 2022.
    """
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],            # 0: corner
            [0.5 * L, 0.5 * L, 0.0],    # 1: xy face
            [0.5 * L, 0.0, 0.5 * L],    # 2: xz face
            [0.0, 0.5 * L, 0.5 * L],    # 3: yz face
            [0.5 * L, 0.5 * L, 0.5 * L],# 4: body center
        ],
        dtype=np.float64,
    )
    cell = np.eye(3, dtype=np.float64) * L

    # 3 SC struts
    struts: list[list[int]] = [
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ]
    # 8 BCC struts (corner 0 -> body center 4)
    for sx in (0, -1):
        for sy in (0, -1):
            for sz in (0, -1):
                struts.append([0, 4, sx, sy, sz])
    # 24 Octet struts
    for sx in (0, -1):
        for sy in (0, -1):
            struts.append([0, 1, sx, sy, 0])
    for sx in (0, -1):
        for sz in (0, -1):
            struts.append([0, 2, sx, 0, sz])
    for sy in (0, -1):
        for sz in (0, -1):
            struts.append([0, 3, 0, sy, sz])
    for sy in (0, 1):
        for sz in (0, -1):
            struts.append([1, 2, 0, sy, sz])
    for sx in (0, 1):
        for sz in (0, -1):
            struts.append([1, 3, sx, 0, sz])
    for sx in (0, 1):
        for sy in (0, -1):
            struts.append([2, 3, sx, sy, 0])

    if affine_F is not None:
        F = np.asarray(affine_F, dtype=np.float64).reshape(3, 3)
        cell = cell @ F.T
        nodes = nodes @ F.T

    if isinstance(radii, (int, float)):
        radii_list = [float(radii)] * len(struts)
    else:
        radii_list = [float(r) for r in radii]
        if len(radii_list) != len(struts):
            raise ValueError(f"Expected {len(struts)} radii, got {len(radii_list)}.")

    return {
        "topology_class": "sc_bcc_octet_compound",
        "cell_vectors": cell.tolist(),
        "nodes": nodes.tolist(),
        "struts": struts,
        "radii": radii_list,
        "E_s": float(E_s),
        "nu_s": float(nu_s),
    }


def apply_affine_deformation(
    candidate: dict[str, Any], affine_F: np.ndarray | list[list[float]]
) -> dict[str, Any]:
    """Apply an affine deformation gradient F to cell_vectors and nodes."""
    F = np.asarray(affine_F, dtype=np.float64).reshape(3, 3)
    cell = np.asarray(candidate["cell_vectors"], dtype=np.float64) @ F.T
    nodes = np.asarray(candidate["nodes"], dtype=np.float64) @ F.T
    return {
        **candidate,
        "cell_vectors": cell.tolist(),
        "nodes": nodes.tolist(),
    }
