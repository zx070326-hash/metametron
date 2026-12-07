"""Executable invariants (acoustic commons). Each returns (ok: bool, detail: str)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _vals(x: Any, lam: np.ndarray) -> np.ndarray:
    return np.asarray(x(lam) if callable(x) else np.full(lam.shape, x), dtype=complex)


def materials_passive(stack: Sequence[dict], lam: np.ndarray, tol: float = 1e-12) -> tuple[bool, str]:
    """exp(-iωt): Im(rho) >= 0, Im(kappa) >= 0, Re(sheet impedance) >= 0."""
    lam = np.atleast_1d(np.asarray(lam, float))
    for i, layer in enumerate(stack):
        if layer.get("kind", "layer") == "sheet":
            if np.any(np.real(_vals(layer["z"], lam)) < -tol):
                return False, f"sheet {i} has negative resistance (active)"
            continue
        for key in ("rho", "kappa"):
            if np.any(np.imag(_vals(layer[key], lam)) < -tol):
                return False, f"layer {i} {key} has Im<0 (gain) somewhere"
        if float(layer["d"]) < 0:
            return False, f"layer {i} negative thickness"
    return True, "passive"


def power_balance(R: np.ndarray, T: np.ndarray, tol: float = 1e-9) -> tuple[bool, str]:
    A = 1.0 - np.asarray(R) - np.asarray(T)
    if np.any(np.asarray(R) < -tol) or np.any(np.asarray(T) < -tol) or np.any(A < -tol) or np.any(A > 1 + tol):
        return False, f"power out of [0,1]: min A={A.min():.3g}"
    return True, "R,T,A in [0,1]"
