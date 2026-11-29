"""Pareto Frontier Archive for Multi-Objective Inner-Harness Evolution.

Replaces pure linear hill-climbing so non-dominated `(avg_pass_rate, avg_primary_score,
-mean_cost_units, reality_retention)` Inner-Harness bundles coexist on a bounded
crowding-distance-maintained frontier without killing valuable tradeoff branches.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

from metron.core.types import utc_now_iso

ParentSelectStrategy = Literal["ucb", "best_quality", "lowest_cost", "best_reality"]
_VALID_STRATEGIES: frozenset[str] = frozenset(
    {"ucb", "best_quality", "lowest_cost", "best_reality"}
)
_DOMINANCE_EPS = 1e-12


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {value!r}")
    return fv


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_int(name: str, value: Any, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    return int(value)


def _validate_safe_path(path: Path | str) -> Path:
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Unsafe archive path (empty or contains NUL byte): {path!r}")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError(f"Unsafe archive path traversal ('..') rejected: {path!r}")
    return p.resolve()


def _normalize_domain_tags(tags: Sequence[str] | Any) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        tags = (tags,)
    elif not isinstance(tags, Sequence) or isinstance(tags, (bytes, bytearray)):
        raise ValueError(f"domain_tags must be a sequence of strings, got {type(tags).__name__}")
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        if not isinstance(raw, str):
            raise ValueError(f"domain_tags elements must be strings, got {raw!r}")
        clean = raw.strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


@dataclass(frozen=True)
class ArchiveEntry:
    """One verified Inner-Harness bundle point on the 4-objective Pareto frontier."""

    bundle_digest: str
    gen_id: str
    bundle_dir: str
    avg_pass_rate: float
    avg_primary_score: float
    mean_cost_units: float
    reality_retention: float
    domain_tags: tuple[str, ...] = ()
    selections: int = 0
    mutation_axis: str = "init"
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_digest, str) or not self.bundle_digest.strip():
            raise ValueError("bundle_digest must be a non-empty string.")
        if not isinstance(self.gen_id, str) or not self.gen_id.strip():
            raise ValueError("gen_id must be a non-empty string.")
        if not isinstance(self.bundle_dir, str) or not self.bundle_dir.strip():
            raise ValueError("bundle_dir must be a non-empty string.")

        pr = _require_finite_float("avg_pass_rate", self.avg_pass_rate)
        if not (0.0 <= pr <= 1.0):
            raise ValueError(f"avg_pass_rate must be within [0.0, 1.0], got {pr!r}")

        ps = _require_finite_float("avg_primary_score", self.avg_primary_score)

        mc = _require_finite_float("mean_cost_units", self.mean_cost_units)
        if mc < 0.0:
            raise ValueError(f"mean_cost_units must be >= 0.0, got {mc!r}")

        rr = _require_finite_float("reality_retention", self.reality_retention)
        if not (0.0 <= rr <= 1.0):
            raise ValueError(f"reality_retention must be within [0.0, 1.0], got {rr!r}")

        if isinstance(self.selections, bool) or not isinstance(self.selections, int) or self.selections < 0:
            raise ValueError(f"selections must be a non-negative integer, got {self.selections!r}")

        object.__setattr__(self, "bundle_digest", self.bundle_digest.strip())
        object.__setattr__(self, "gen_id", self.gen_id.strip())
        object.__setattr__(self, "bundle_dir", self.bundle_dir.strip())
        object.__setattr__(self, "avg_pass_rate", pr)
        object.__setattr__(self, "avg_primary_score", ps)
        object.__setattr__(self, "mean_cost_units", mc)
        object.__setattr__(self, "reality_retention", rr)
        object.__setattr__(self, "domain_tags", _normalize_domain_tags(self.domain_tags))
        object.__setattr__(self, "selections", int(self.selections))
        object.__setattr__(self, "mutation_axis", str(self.mutation_axis or "init"))
        object.__setattr__(self, "created_at", str(self.created_at or utc_now_iso()))

    def objective_vector(self) -> tuple[float, float, float, float]:
        """4D objective vector to maximize: (pass_rate, primary_score, -cost, reality_retention)."""
        return (
            self.avg_pass_rate,
            self.avg_primary_score,
            -self.mean_cost_units,
            self.reality_retention,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_digest": self.bundle_digest,
            "gen_id": self.gen_id,
            "bundle_dir": self.bundle_dir,
            "avg_pass_rate": self.avg_pass_rate,
            "avg_primary_score": self.avg_primary_score,
            "mean_cost_units": self.mean_cost_units,
            "reality_retention": self.reality_retention,
            "domain_tags": list(self.domain_tags),
            "selections": self.selections,
            "mutation_axis": self.mutation_axis,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchiveEntry:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected JSON object for ArchiveEntry, got {type(data).__name__}")
        for req_key in (
            "bundle_digest",
            "gen_id",
            "bundle_dir",
            "avg_pass_rate",
            "avg_primary_score",
            "mean_cost_units",
            "reality_retention",
        ):
            if req_key not in data:
                raise ValueError(f"Missing required ArchiveEntry field: {req_key!r}")

        bundle_digest = _require_non_empty_str("bundle_digest", data["bundle_digest"])
        gen_id = _require_non_empty_str("gen_id", data["gen_id"])
        bundle_dir = _require_non_empty_str("bundle_dir", data["bundle_dir"])
        selections = _require_int("selections", data.get("selections", 0), min_value=0)
        raw_tags = data.get("domain_tags", ())
        domain_tags = _normalize_domain_tags(raw_tags)

        raw_axis = data.get("mutation_axis", "init")
        if raw_axis is None:
            mutation_axis = "init"
        elif isinstance(raw_axis, str):
            mutation_axis = raw_axis
        else:
            raise ValueError(f"mutation_axis must be a string, got {raw_axis!r}")

        raw_created = data.get("created_at")
        if raw_created is None:
            created_at = utc_now_iso()
        elif isinstance(raw_created, str):
            created_at = raw_created
        else:
            raise ValueError(f"created_at must be a string, got {raw_created!r}")

        return cls(
            bundle_digest=bundle_digest,
            gen_id=gen_id,
            bundle_dir=bundle_dir,
            avg_pass_rate=data["avg_pass_rate"],
            avg_primary_score=data["avg_primary_score"],
            mean_cost_units=data["mean_cost_units"],
            reality_retention=data["reality_retention"],
            domain_tags=domain_tags,
            selections=selections,
            mutation_axis=mutation_axis,
            created_at=created_at,
        )


def dominates(a: ArchiveEntry, b: ArchiveEntry) -> bool:
    """Return True iff `a` is >= `b` on all 4 objectives and strictly > `b` on at least one."""
    va = a.objective_vector()
    vb = b.objective_vector()
    return all(x >= y - _DOMINANCE_EPS for x, y in zip(va, vb)) and any(
        x > y + _DOMINANCE_EPS for x, y in zip(va, vb)
    )


def _select_crowding_prune_index(entries: Sequence[ArchiveEntry]) -> int:
    """Select the lowest-crowding-distance interior entry, protecting all 4 boundary extremes."""
    n = len(entries)
    if n <= 1:
        return 0

    vecs = [e.objective_vector() for e in entries]
    n_obj = 4
    spans: list[float] = []
    mins: list[float] = []
    for m in range(n_obj):
        col = [v[m] for v in vecs]
        lo = min(col)
        hi = max(col)
        mins.append(lo)
        spans.append(hi - lo)

    # Normalized objective values for deterministic tie-breaking on boundary extremes
    norm_vecs: list[tuple[float, ...]] = []
    for i in range(n):
        norm_vecs.append(
            tuple(
                ((vecs[i][m] - mins[m]) / spans[m]) if spans[m] > _DOMINANCE_EPS else 0.0
                for m in range(n_obj)
            )
        )

    # Protect the best boundary extreme on each non-degenerate objective:
    #   m=0: highest avg_pass_rate
    #   m=1: highest avg_primary_score
    #   m=2: lowest mean_cost_units (highest -mean_cost_units)
    #   m=3: highest reality_retention
    protected: set[int] = set()
    for m in range(n_obj):
        if spans[m] <= _DOMINANCE_EPS:
            continue
        best_idx = max(
            range(n),
            key=lambda i: (
                vecs[i][m],
                sum(norm_vecs[i]),
                entries[i].bundle_digest,
            ),
        )
        protected.add(best_idx)

    # Standard NSGA-II crowding distance across all non-degenerate objectives
    crowding = [0.0] * n
    for m in range(n_obj):
        if spans[m] <= _DOMINANCE_EPS:
            continue
        order = sorted(range(n), key=lambda i: (vecs[i][m], entries[i].bundle_digest))
        span = spans[m]
        for k in range(1, n - 1):
            crowding[order[k]] += (vecs[order[k + 1]][m] - vecs[order[k - 1]][m]) / span
        # Smooth one-sided boundary spacing for endpoints on objective m
        crowding[order[0]] += 2.0 * (vecs[order[1]][m] - vecs[order[0]][m]) / span
        crowding[order[-1]] += 2.0 * (vecs[order[-1]][m] - vecs[order[-2]][m]) / span

    candidates = [i for i in range(n) if i not in protected]
    if not candidates:
        # Only possible when max_size < number of distinct boundary extremes
        candidates = list(range(n))

    return min(
        candidates,
        key=lambda i: (
            crowding[i],
            sum(norm_vecs[i]),
            entries[i].bundle_digest,
        ),
    )


class ParetoArchive:
    """Bounded Pareto Frontier Archive with crowding-distance pruning & UCB parent selection."""

    def __init__(self, max_size: int = 5, path: Path | str | None = None) -> None:
        self.max_size = _require_int("max_size", max_size, min_value=1)
        self.path: Path | None = _validate_safe_path(path) if path is not None else None
        self._entries: list[ArchiveEntry] = []
        if self.path is not None and self.path.is_file():
            loaded = ParetoArchive.load(self.path, max_size=self.max_size)
            self._entries = list(loaded._entries)

    @staticmethod
    def dominates(a: ArchiveEntry, b: ArchiveEntry) -> bool:
        """Return True iff `a` dominates `b` on the 4-objective maximization vector."""
        return dominates(a, b)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[ArchiveEntry]:
        return iter(self.frontier())

    def get(self, bundle_digest: str) -> ArchiveEntry | None:
        for entry in self._entries:
            if entry.bundle_digest == bundle_digest:
                return entry
        return None

    def frontier(self) -> list[ArchiveEntry]:
        """Return deterministic sorted copy of current non-dominated frontier entries."""
        return sorted(
            self._entries,
            key=lambda e: (
                -e.avg_pass_rate,
                -e.avg_primary_score,
                e.mean_cost_units,
                -e.reality_retention,
                e.bundle_digest,
            ),
        )

    def try_insert(self, entry: ArchiveEntry) -> tuple[bool, list[str]]:
        """Insert a non-dominated entry into the frontier, pruning dominated or crowded entries.

        Returns `(inserted, evicted_digests)`.
        - Rejects loudly on non-finite objective values.
        - If `entry.bundle_digest` is already present, merges metadata (`domain_tags`, `selections`)
          cleanly, persists, and returns `(False, [])`.
        - If any existing entry strictly dominates `entry`, returns `(False, [])`.
        - Removes all existing entries dominated by `entry`.
        - If `len(entries) > max_size`, prunes the lowest crowding-distance interior entry while
          never pruning boundary extremes on pass_rate, score, lowest cost, or highest reality_retention.
        """
        if not isinstance(entry, ArchiveEntry):
            raise TypeError(f"Expected ArchiveEntry, got {type(entry).__name__}")
        if not all(math.isfinite(v) for v in entry.objective_vector()):
            raise ValueError(f"ArchiveEntry contains non-finite objectives: {entry!r}")

        # Duplicate bundle_digest: merge metadata cleanly without duplicating slot
        for idx, existing in enumerate(self._entries):
            if existing.bundle_digest == entry.bundle_digest:
                merged_tags = _normalize_domain_tags([*existing.domain_tags, *entry.domain_tags])
                updated = replace(
                    existing,
                    domain_tags=merged_tags,
                    selections=max(existing.selections, entry.selections),
                    bundle_dir=entry.bundle_dir or existing.bundle_dir,
                )
                self._entries[idx] = updated
                if self.path is not None:
                    self.save()
                return False, []

        # Reject if dominated by any existing frontier member
        if any(self.dominates(existing, entry) for existing in self._entries):
            return False, []

        evicted: list[str] = []
        survivors: list[ArchiveEntry] = []
        for existing in self._entries:
            if self.dominates(entry, existing):
                evicted.append(existing.bundle_digest)
            else:
                survivors.append(existing)
        survivors.append(entry)

        inserted = True
        while len(survivors) > self.max_size:
            prune_idx = _select_crowding_prune_index(survivors)
            pruned = survivors.pop(prune_idx)
            if pruned.bundle_digest == entry.bundle_digest:
                inserted = False
            else:
                evicted.append(pruned.bundle_digest)

        self._entries = survivors
        if self.path is not None:
            self.save()
        return inserted, evicted

    def select_parent(
        self,
        *,
        domain: str | None = None,
        strategy: ParentSelectStrategy = "ucb",
        exploration_c: float = 0.25,
    ) -> ArchiveEntry:
        """Select a parent bundle from the frontier and increment its selection counter."""
        if not self._entries:
            raise ValueError("ParetoArchive is empty; cannot select a parent.")
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Unknown selection strategy {strategy!r}; expected one of {sorted(_VALID_STRATEGIES)}."
            )
        exp_c = _require_finite_float("exploration_c", exploration_c)
        if exp_c < 0.0:
            raise ValueError(f"exploration_c must be >= 0.0, got {exp_c!r}")

        norm_dom = domain.strip().lower() if isinstance(domain, str) and domain.strip() else None
        if norm_dom is not None:
            matching = [e for e in self._entries if norm_dom in e.domain_tags]
            pool = matching if matching else list(self._entries)
        else:
            pool = list(self._entries)

        if strategy == "best_quality":
            chosen = max(
                pool,
                key=lambda e: (
                    e.avg_pass_rate,
                    e.avg_primary_score,
                    e.reality_retention,
                    -e.mean_cost_units,
                    e.bundle_digest,
                ),
            )
        elif strategy == "lowest_cost":
            chosen = max(
                pool,
                key=lambda e: (
                    -e.mean_cost_units,
                    e.avg_pass_rate,
                    e.avg_primary_score,
                    e.reality_retention,
                    e.bundle_digest,
                ),
            )
        elif strategy == "best_reality":
            chosen = max(
                pool,
                key=lambda e: (
                    e.reality_retention,
                    e.avg_pass_rate,
                    e.avg_primary_score,
                    -e.mean_cost_units,
                    e.bundle_digest,
                ),
            )
        else:
            # UCB balancing normalized quality + reality with exploration bonus
            scores = [e.avg_primary_score for e in pool]
            s_min = min(scores)
            s_max = max(scores)
            # Scale-safe denominator: preserves natural [0, 1] gaps while normalizing large/negative ranges
            s_denom = max(abs(s_max), abs(s_min), s_max - s_min, 1.0)
            total_selections = sum(e.selections for e in pool)

            def _ucb_key(e: ArchiveEntry) -> tuple[float, float, float, float, str]:
                norm_score = (e.avg_primary_score - s_min) / s_denom
                exploitation = (e.avg_pass_rate + norm_score + e.reality_retention) / 3.0
                bonus = exp_c * math.sqrt(
                    math.log(float(total_selections) + 2.0) / float(e.selections + 1)
                )
                return (
                    exploitation + bonus,
                    e.avg_pass_rate,
                    e.avg_primary_score,
                    -e.mean_cost_units,
                    e.bundle_digest,
                )

            chosen = max(pool, key=_ucb_key)

        updated = replace(chosen, selections=chosen.selections + 1)
        for idx, existing in enumerate(self._entries):
            if existing.bundle_digest == chosen.bundle_digest:
                self._entries[idx] = updated
                break

        if self.path is not None:
            self.save()
        return updated

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "entries": [e.to_dict() for e in self.frontier()],
        }

    def save(self, path: Path | str | None = None) -> Path:
        """Atomically persist the Pareto archive to JSON."""
        target = _validate_safe_path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No path configured for ParetoArchive.save().")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            json.dumps(
                self.to_dict(),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".pareto_archive_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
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
    def load(cls, path: Path | str, *, max_size: int | None = None) -> ParetoArchive:
        """Load a persisted ParetoArchive from disk with full numeric invariant checks."""
        src = _validate_safe_path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Pareto archive file not found: {src}")
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid Pareto archive payload in {src}: expected JSON object.")
        if max_size is not None:
            eff_max_size = _require_int("max_size", max_size, min_value=1)
        else:
            eff_max_size = _require_int("max_size", raw.get("max_size", 5), min_value=1)
        archive = cls.__new__(cls)
        archive.max_size = eff_max_size
        archive.path = src
        archive._entries = []
        raw_entries = raw.get("entries", [])
        if not isinstance(raw_entries, list):
            raise ValueError(f"Invalid Pareto archive 'entries' in {src}: expected JSON list.")
        for item in raw_entries:
            entry = ArchiveEntry.from_dict(item)
            archive._entries.append(entry)
        # Re-enforce size cap deterministically if loaded with smaller max_size
        while len(archive._entries) > archive.max_size:
            prune_idx = _select_crowding_prune_index(archive._entries)
            archive._entries.pop(prune_idx)
        return archive
