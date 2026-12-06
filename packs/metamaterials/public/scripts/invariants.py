"""Executable invariants (commons). Each returns (ok: bool, detail: str).

Used by both sides: the solver to self-check before submitting, the generator's
verifier contracts as non-negotiable gates. A candidate that passes a task's goal
but fails an invariant is either a physics bug or an exploit — never a success.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _vals(x: Any, lam: np.ndarray) -> np.ndarray:
    return np.asarray(x(lam) if callable(x) else np.full(lam.shape, x), dtype=complex)


def materials_passive(stack: Sequence[dict], lam: np.ndarray, tol: float = 1e-12) -> tuple[bool, str]:
    """exp(-iωt) convention: Im(eps) >= 0, Im(mu) >= 0, Re(sheet conductance) >= 0."""
    lam = np.atleast_1d(np.asarray(lam, float))
    for i, layer in enumerate(stack):
        if layer.get("kind", "layer") == "sheet":
            if np.any(np.real(_vals(layer["g"], lam)) < -tol):
                return False, f"sheet {i} has negative conductance (active)"
            continue
        for key in ("eps", "mu"):
            if np.any(np.imag(_vals(layer.get(key, 1.0), lam)) < -tol):
                return False, f"layer {i} {key} has Im<0 (gain) somewhere in band"
        if float(layer["d"]) < 0:
            return False, f"layer {i} negative thickness"
    return True, "passive"


def power_balance(R: np.ndarray, T: np.ndarray, tol: float = 1e-9) -> tuple[bool, str]:
    A = 1.0 - np.asarray(R) - np.asarray(T)
    if np.any(np.asarray(R) < -tol) or np.any(np.asarray(T) < -tol) or np.any(A < -tol) or np.any(A > 1 + tol):
        return False, f"power out of [0,1]: min A={A.min():.3g}, max R={np.max(R):.3g}"
    return True, "R,T,A in [0,1]"


def declares_assumption_violation(stack: Sequence[dict], assumption: str) -> tuple[bool, str]:
    """Check that a stack really violates a named assumption (used by bound-breaking contracts)."""
    from importlib import util
    import pathlib
    spec = util.spec_from_file_location("_tmm", pathlib.Path(__file__).with_name("tmm_whitebox.py"))
    tmm = util.module_from_spec(spec); spec.loader.exec_module(tmm)  # type: ignore[union-attr]
    if assumption == "nonmagnetic":
        mus = [tmm.static_value(l.get("mu", 1.0)) for l in stack if l.get("kind", "layer") != "sheet"]
        return (any(m > 1.0 + 1e-9 for m in mus), f"static mu values {mus}")
    if assumption == "time_invariant":
        return (any(bool(l.get("time_modulated")) for l in stack), "time_modulated flag")
    if assumption == "passive":
        return (not materials_passive(stack, np.linspace(1, 100, 50))[0], "contains gain")
    return False, f"no executable check for assumption {assumption!r}"
