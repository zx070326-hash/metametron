"""Active `CORE_F06` Multi-Fidelity Acquisition Policy & Structured Residual Dataset.

Selects highest-information, diverse candidates for scarce `high_fidelity` audits
(avoiding twin points and already-audited candidates) and turns Zone C cross-fidelity
discrepancies into structured residual datasets driving `SURROGATE` residual corrector
and `OPTIMIZER` evolution.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


def _validate_safe_path(path: Path | str) -> Path:
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Unsafe path (empty or contains NUL byte): {path!r}")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError(f"Unsafe path traversal ('..') rejected: {path!r}")
    return p.resolve()


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {value!r}")
    return fv


def _coerce_numeric_descriptors(raw: Mapping[str, Any] | None, *, strict: bool) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"descriptors must be a Mapping, got {type(raw).__name__}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            if strict:
                raise ValueError(
                    f"Descriptor {k!r} must be a finite real number, got {v!r}"
                )
            continue
        fv = float(v)
        if not math.isfinite(fv):
            if strict:
                raise ValueError(f"Descriptor {k!r} must be finite, got {v!r}")
            continue
        out[str(k)] = fv
    return out


@dataclass(frozen=True)
class CandidateProbe:
    """Low-fidelity candidate probe eligible for scarce `high_fidelity` audit selection."""

    candidate_digest: str
    low_fid_score: float
    higher_is_better: bool = True
    descriptors: dict[str, float] = field(default_factory=dict)
    uncertainty: float = 0.0
    boundary_risk: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_digest, str) or not self.candidate_digest.strip():
            raise ValueError("candidate_digest must be a non-empty string.")
        score = _require_finite_float("low_fid_score", self.low_fid_score)
        unc = _require_finite_float("uncertainty", self.uncertainty)
        if unc < 0.0:
            raise ValueError(f"uncertainty must be >= 0.0, got {unc!r}")
        risk = _require_finite_float("boundary_risk", self.boundary_risk)
        if risk < 0.0:
            raise ValueError(f"boundary_risk must be >= 0.0, got {risk!r}")
        descs = _coerce_numeric_descriptors(self.descriptors, strict=True)

        object.__setattr__(self, "candidate_digest", self.candidate_digest.strip())
        object.__setattr__(self, "low_fid_score", score)
        object.__setattr__(self, "higher_is_better", bool(self.higher_is_better))
        object.__setattr__(self, "descriptors", descs)
        object.__setattr__(self, "uncertainty", unc)
        object.__setattr__(self, "boundary_risk", risk)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    def oriented_score(self) -> float:
        """Signed score where higher is ALWAYS better."""
        return self.low_fid_score if self.higher_is_better else -self.low_fid_score


def _minmax_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / span for v in values]


def _descriptor_scales(probes: Sequence[CandidateProbe]) -> dict[str, float]:
    bounds: dict[str, list[float]] = {}
    for p in probes:
        for k, v in p.descriptors.items():
            if k not in bounds:
                bounds[k] = [v, v]
            else:
                if v < bounds[k][0]:
                    bounds[k][0] = v
                if v > bounds[k][1]:
                    bounds[k][1] = v
    return {k: max(hi - lo, 1.0) for k, (lo, hi) in bounds.items()}


def _descriptor_distance(
    a: CandidateProbe,
    b: CandidateProbe,
    scales: Mapping[str, float],
) -> float:
    if not a.descriptors or not b.descriptors:
        return float("inf")
    keys = set(a.descriptors.keys()) | set(b.descriptors.keys())
    if not keys:
        return float("inf")
    sq_sum = 0.0
    for k in keys:
        va = a.descriptors.get(k, 0.0)
        vb = b.descriptors.get(k, 0.0)
        denom = scales.get(k, 1.0)
        diff = (va - vb) / denom
        sq_sum += diff * diff
    return math.sqrt(sq_sum)


class ActiveAcquisitionPolicy:
    """Diverse active acquisition policy for scarce `high_fidelity` audits."""

    def __init__(
        self,
        gain_weight: float = 0.45,
        risk_weight: float = 0.35,
        uncertainty_weight: float = 0.20,
        min_descriptor_distance: float = 0.05,
    ) -> None:
        gw = _require_finite_float("gain_weight", gain_weight)
        rw = _require_finite_float("risk_weight", risk_weight)
        uw = _require_finite_float("uncertainty_weight", uncertainty_weight)
        md = _require_finite_float("min_descriptor_distance", min_descriptor_distance)
        if gw < 0.0 or rw < 0.0 or uw < 0.0:
            raise ValueError("Acquisition weights must be non-negative.")
        if gw + rw + uw <= 0.0:
            raise ValueError("At least one acquisition weight must be strictly positive.")
        if md < 0.0:
            raise ValueError(f"min_descriptor_distance must be >= 0.0, got {md!r}")
        self.gain_weight = gw
        self.risk_weight = rw
        self.uncertainty_weight = uw
        self.min_descriptor_distance = md

    def score_candidates(
        self,
        candidates: Sequence[CandidateProbe],
        *,
        already_audited: set[str] | frozenset[str] = frozenset(),
    ) -> list[tuple[CandidateProbe, float]]:
        """Score eligible candidates after excluding already-audited digests."""
        audited = {str(d).strip() for d in already_audited}
        eligible: list[CandidateProbe] = []
        seen: set[str] = set()
        for c in candidates:
            if not isinstance(c, CandidateProbe):
                raise TypeError(f"Expected CandidateProbe, got {type(c).__name__}")
            if c.candidate_digest in audited or c.candidate_digest in seen:
                continue
            seen.add(c.candidate_digest)
            eligible.append(c)

        if not eligible:
            return []

        norm_gain = _minmax_normalize([c.oriented_score() for c in eligible])
        norm_risk = _minmax_normalize([c.boundary_risk for c in eligible])
        norm_unc = _minmax_normalize([c.uncertainty for c in eligible])

        scored: list[tuple[CandidateProbe, float]] = []
        for idx, cand in enumerate(eligible):
            acq = (
                self.gain_weight * norm_gain[idx]
                + self.risk_weight * norm_risk[idx]
                + self.uncertainty_weight * norm_unc[idx]
            )
            scored.append((cand, acq))
        return scored

    def select_for_high_fidelity(
        self,
        candidates: Sequence[CandidateProbe],
        *,
        budget_k: int,
        already_audited: set[str] | frozenset[str] = frozenset(),
    ) -> list[CandidateProbe]:
        """Greedily select up to `budget_k` diverse, highest-acquisition candidates.

        - Excludes all digests in `already_audited`.
        - Normalizes oriented `low_fid_score`, `boundary_risk`, and `uncertainty` to `[0, 1]`.
        - Skips near-duplicate descriptor vectors within `min_descriptor_distance` so scarce
          `high_fidelity` evaluation budget is never wasted on twin points.
        """
        if isinstance(budget_k, bool) or int(budget_k) < 0:
            raise ValueError(f"budget_k must be a non-negative integer, got {budget_k!r}")
        k = int(budget_k)
        if k == 0:
            return []

        scored = self.score_candidates(candidates, already_audited=already_audited)
        if not scored:
            return []

        scales = _descriptor_scales([c for c, _ in scored])
        remaining = list(scored)
        selected: list[CandidateProbe] = []

        while remaining and len(selected) < k:
            if not selected:
                best_idx = max(
                    range(len(remaining)),
                    key=lambda i: (remaining[i][1], remaining[i][0].oriented_score(), -i),
                )
                chosen, _ = remaining.pop(best_idx)
                selected.append(chosen)
                continue

            diverse_candidates: list[tuple[int, float, float]] = []
            for i, (cand, acq) in enumerate(remaining):
                min_dist = min(_descriptor_distance(cand, s, scales) for s in selected)
                if self.min_descriptor_distance > 0.0 and min_dist < self.min_descriptor_distance:
                    continue
                diverse_candidates.append((i, acq, min_dist))

            if not diverse_candidates:
                break

            best_i, _, _ = max(
                diverse_candidates,
                key=lambda item: (
                    item[1],  # acquisition score
                    item[2],  # distance from already-selected points (tie-breaker)
                    remaining[item[0]][0].oriented_score(),
                    -item[0],
                ),
            )
            chosen, _ = remaining.pop(best_i)
            selected.append(chosen)

        return selected


@dataclass(frozen=True)
class ResidualPoint:
    """One paired low-fidelity vs high-fidelity residual observation from Zone C."""

    candidate_digest: str
    low_tier: str
    high_tier: str
    primary_metric: str
    low_primary: float
    high_primary: float
    primary_residual: float
    primary_rel_diff: float
    descriptors: dict[str, float] = field(default_factory=dict)
    has_core_f06: bool = False
    high_exact_faults: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_digest, str) or not self.candidate_digest.strip():
            raise ValueError("candidate_digest must be a non-empty string.")
        low_v = _require_finite_float("low_primary", self.low_primary)
        high_v = _require_finite_float("high_primary", self.high_primary)
        resid = _require_finite_float("primary_residual", self.primary_residual)
        rel_diff = _require_finite_float("primary_rel_diff", self.primary_rel_diff)
        if rel_diff < 0.0:
            raise ValueError(f"primary_rel_diff must be >= 0.0, got {rel_diff!r}")
        descs = _coerce_numeric_descriptors(self.descriptors, strict=False)

        object.__setattr__(self, "candidate_digest", self.candidate_digest.strip())
        object.__setattr__(self, "low_tier", str(self.low_tier))
        object.__setattr__(self, "high_tier", str(self.high_tier))
        object.__setattr__(self, "primary_metric", str(self.primary_metric))
        object.__setattr__(self, "low_primary", low_v)
        object.__setattr__(self, "high_primary", high_v)
        object.__setattr__(self, "primary_residual", resid)
        object.__setattr__(self, "primary_rel_diff", rel_diff)
        object.__setattr__(self, "descriptors", descs)
        object.__setattr__(self, "has_core_f06", bool(self.has_core_f06))
        object.__setattr__(
            self,
            "high_exact_faults",
            tuple(str(f) for f in (self.high_exact_faults or ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_digest": self.candidate_digest,
            "low_tier": self.low_tier,
            "high_tier": self.high_tier,
            "primary_metric": self.primary_metric,
            "low_primary": self.low_primary,
            "high_primary": self.high_primary,
            "primary_residual": self.primary_residual,
            "primary_rel_diff": self.primary_rel_diff,
            "descriptors": dict(self.descriptors),
            "has_core_f06": self.has_core_f06,
            "high_exact_faults": list(self.high_exact_faults),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> ResidualPoint:
        if not isinstance(row, Mapping):
            raise ValueError(f"Expected JSON object for ResidualPoint, got {type(row).__name__}")
        for req_key in ("candidate_digest", "low_primary", "high_primary"):
            if req_key not in row:
                raise ValueError(f"Missing required ResidualPoint field: {req_key!r}")
        raw_digest = row["candidate_digest"]
        if not isinstance(raw_digest, str) or not raw_digest.strip():
            raise ValueError(f"candidate_digest must be a non-empty string, got {raw_digest!r}")
        low_v = _require_finite_float("low_primary", row["low_primary"])
        high_v = _require_finite_float("high_primary", row["high_primary"])
        raw_resid = row.get("primary_residual")
        resid = (
            _require_finite_float("primary_residual", raw_resid)
            if raw_resid is not None
            else (high_v - low_v)
        )
        raw_rel = row.get("primary_rel_diff")
        rel_diff = (
            _require_finite_float("primary_rel_diff", raw_rel)
            if raw_rel is not None
            else abs(high_v - low_v) / max(abs(high_v), 1e-12)
        )
        return cls(
            candidate_digest=raw_digest.strip(),
            low_tier=str(row.get("low_tier", "reference")),
            high_tier=str(row.get("high_tier", "high_fidelity")),
            primary_metric=str(row.get("primary_metric", "primary")),
            low_primary=low_v,
            high_primary=high_v,
            primary_residual=resid,
            primary_rel_diff=rel_diff,
            descriptors=_coerce_numeric_descriptors(row.get("descriptors"), strict=False),
            has_core_f06=bool(row.get("has_core_f06", False)),
            high_exact_faults=tuple(str(f) for f in row.get("high_exact_faults", ())),
        )


class MultiFidelityResidualDataset:
    """Structured dataset of cross-fidelity `(low_tier, high_tier, residual)` pairs."""

    def __init__(
        self,
        points: Sequence[ResidualPoint] = (),
        *,
        rel_diff_threshold: float = 0.05,
    ) -> None:
        thresh = _require_finite_float("rel_diff_threshold", rel_diff_threshold)
        if thresh < 0.0:
            raise ValueError(f"rel_diff_threshold must be >= 0.0, got {thresh!r}")
        self.rel_diff_threshold = thresh
        self._points: list[ResidualPoint] = []
        for pt in points:
            self.add(pt)

    @property
    def points(self) -> tuple[ResidualPoint, ...]:
        return tuple(self._points)

    def __len__(self) -> int:
        return len(self._points)

    def __iter__(self) -> Iterator[ResidualPoint]:
        return iter(self._points)

    def add(self, point: ResidualPoint) -> None:
        if not isinstance(point, ResidualPoint):
            raise TypeError(f"Expected ResidualPoint, got {type(point).__name__}")
        self._points.append(point)

    @classmethod
    def from_dicts(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        rel_diff_threshold: float = 0.05,
    ) -> MultiFidelityResidualDataset:
        """Ingest dicts directly from `MetronHarness.export_multifidelity_residuals(...)`."""
        pts = [ResidualPoint.from_dict(r) for r in rows]
        return cls(pts, rel_diff_threshold=rel_diff_threshold)

    def summary(self, *, rel_diff_threshold: float | None = None) -> dict[str, Any]:
        """Compute residual gap summary driving Outer-Harness bottleneck routing."""
        thresh = (
            _require_finite_float("rel_diff_threshold", rel_diff_threshold)
            if rel_diff_threshold is not None
            else self.rel_diff_threshold
        )
        if thresh < 0.0:
            raise ValueError(f"rel_diff_threshold must be >= 0.0, got {thresh!r}")

        n_pairs = len(self._points)
        if n_pairs == 0:
            return {
                "n_pairs": 0,
                "n_core_f06": 0,
                "mean_abs_rel_diff": 0.0,
                "max_abs_rel_diff": 0.0,
                "signed_bias": 0.0,
                "worst_candidate_digest": None,
                "needs_residual_corrector": False,
            }

        n_core_f06 = sum(1 for p in self._points if p.has_core_f06)
        abs_rel_diffs = [abs(p.primary_rel_diff) for p in self._points]
        mean_abs_rel_diff = sum(abs_rel_diffs) / float(n_pairs)
        max_abs_rel_diff = max(abs_rel_diffs)
        signed_bias = sum(p.primary_residual for p in self._points) / float(n_pairs)
        worst = max(
            self._points,
            key=lambda p: (abs(p.primary_rel_diff), abs(p.primary_residual), p.candidate_digest),
        )
        needs_corrector = (n_core_f06 > 0) or (max_abs_rel_diff > thresh)
        return {
            "n_pairs": n_pairs,
            "n_core_f06": n_core_f06,
            "mean_abs_rel_diff": mean_abs_rel_diff,
            "max_abs_rel_diff": max_abs_rel_diff,
            "signed_bias": signed_bias,
            "worst_candidate_digest": worst.candidate_digest,
            "needs_residual_corrector": bool(needs_corrector),
        }

    def to_jsonl(self, path: Path | str) -> Path:
        """Atomically persist all residual pairs as JSON Lines."""
        target = _validate_safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(
                p.to_dict(),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            for p in self._points
        ]
        body = ("\n".join(lines) + "\n") if lines else ""
        fd, tmp_name = tempfile.mkstemp(
            prefix=".mf_residuals_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target

    @classmethod
    def from_jsonl(
        cls,
        path: Path | str,
        *,
        rel_diff_threshold: float = 0.05,
    ) -> MultiFidelityResidualDataset:
        """Load a `MultiFidelityResidualDataset` from JSON Lines."""
        src = _validate_safe_path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Residual dataset JSONL file not found: {src}")
        rows: list[Mapping[str, Any]] = []
        for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not isinstance(obj, Mapping):
                raise ValueError(
                    f"Invalid JSONL line {lineno} in {src}: expected JSON object, "
                    f"got {type(obj).__name__}"
                )
            rows.append(obj)
        return cls.from_dicts(rows, rel_diff_threshold=rel_diff_threshold)
