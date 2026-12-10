"""Phase 4/6 Bidirectional Solver `claims/*.py -> Sandboxed LawCourt` Bridge (`<= 120` lines)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Mapping, Sequence

from metron.dualpack.gen.sandbox import SandboxedModule


def discover_workspace_claims(work_dir: str | Path | None) -> list[Path]:
    """Scan solver workspace `claims/*.py` and `scratch/claims/*.py` for executable `CLAIM` modules."""
    if not work_dir:
        return []
    wp = Path(work_dir)
    if not wp.is_dir():
        return []
    found: list[Path] = []
    for rel in ("claims", "scratch/claims"):
        cdir = wp / rel
        if not cdir.is_dir():
            continue
        for py in sorted(cdir.glob("*.py")):
            if py.name.startswith("_") or not py.is_file():
                continue
            try:
                if "CLAIM" in py.read_text(encoding="utf-8", errors="ignore"):
                    found.append(py.resolve())
            except OSError:
                continue
    return found


def hear_and_commit_claims(
    commons_dir: str | Path,
    pending_claims: Sequence[Mapping[str, Any]],
    *,
    n_samples: int = 120,
    n_starts: int = 2,
    max_iter: int = 45,
    sandboxed: bool = True,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Hear deferred solver/generator `claims/*.py` in `LawCourt` at Phase 6 boundary (preserving intra-gen phase lock)."""
    cdir = Path(commons_dir).resolve()
    lc_path = cdir / "scripts" / "lawcourt.py"
    if not pending_claims or not lc_path.is_file():
        return []
    spec = importlib.util.spec_from_file_location("_claim_court_lc", lc_path)
    if spec is None or spec.loader is None:
        return []
    lc_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc_mod)

    loader = (lambda p: SandboxedModule(p, cdir, timeout_s=45.0)) if sandboxed else lc_mod.load_module
    court = lc_mod.Court(cdir, loader=loader, seed=int(seed), n_samples=int(n_samples), n_starts=int(n_starts), max_iter=int(max_iter))
    verdicts: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    try:
        for item in pending_claims:
            raw_p = item.get("claim_path") or item.get("path")
            if not raw_p:
                continue
            cp = Path(str(raw_p)).resolve()
            if not cp.is_file() or str(cp) in seen_paths:
                continue
            seen_paths.add(str(cp))
            prov = {"side": "solver", "author": str(item.get("author") or item.get("branch_id") or "solver_agent"), **dict(item.get("provenance") or {})}
            verdicts.append(dict(court.hear(cp, prov, write=True)))
    finally:
        court.close()
    return verdicts
