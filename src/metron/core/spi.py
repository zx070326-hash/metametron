"""DomainPack SPI: the exact 5-component plugin contract separating Core from any domain."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

from metron.core.digest import core_zone_c_files, files_digest
from metron.core.types import (
    CanonicalCandidate,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)


@dataclass(frozen=True)
class EnvelopeCheckResult:
    in_envelope: bool
    violations: tuple[str, ...] = ()


class DomainPack(ABC):
    """Domain-agnostic Service Provider Interface.

    Swapping a DomainPack must require ZERO changes to core modules or MCP verbs.
    """

    is_stochastic: bool = False

    @property
    @abstractmethod
    def pack_id(self) -> str:
        """Unique identifier for this domain pack (e.g., 'my_domain_pack')."""

    @abstractmethod
    def zone_c_files(self) -> list[Path]:
        """Return all Zone C source files belonging to this DomainPack."""

    def compute_zone_c_digest(self) -> str:
        """Fold core Zone C files + DomainPack Zone C files into one tamper-evident digest."""
        return files_digest([*core_zone_c_files(), *self.zone_c_files()], prefix="zonec")

    # 1. Canonicalizer & Hard Feasibility Checker
    @abstractmethod
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        """Normalize raw candidate into canonical bytes, digest, descriptors, and EXACT feasibility faults."""

    @abstractmethod
    def check_hard_feasibility(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> list[Fault]:
        """Return EXACT hard feasibility faults for a canonical candidate under spec."""

    # 2. Tier 0 Axiom, Analytical Limit, Invariant, and Gradient Self-Consistency Suite
    @abstractmethod
    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        """Run domain-specific independent Tier 0 qualification checks on an AI-forged tool."""

    # 3. Reference Oracle(s) + Calibration Sampling + Envelope Check
    @abstractmethod
    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        """Evaluate canonical candidate on the frozen Zone C Reference Oracle."""

    @abstractmethod
    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        """Sample independent interior & boundary candidates within validity_envelope for Tier 1 calibration."""

    def sample_delta_envelope_candidates(
        self,
        old_envelope: dict[str, Any],
        new_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        """Sample candidates strictly inside the newly expanded delta strip (new_envelope \\ old_envelope).

        Domain-agnostic default implementation that works across all DomainPacks without
        domain-specific overrides: constructs boundary-focused sub-envelopes covering each
        newly expanded interval strip (exact strips + inward-margin-compensated probes) and
        oversamples `new_envelope`, strictly filtering for candidates in `new_envelope` and
        outside `old_envelope` deduplicated by `candidate_digest`.
        """
        if n_points <= 0:
            return []

        def _bounds(env: dict[str, Any], key: str) -> tuple[float, float] | None:
            raw = env.get(key)
            if (
                not isinstance(raw, (list, tuple))
                or len(raw) != 2
                or isinstance(raw[0], bool)
                or isinstance(raw[1], bool)
                or not isinstance(raw[0], (int, float))
                or not isinstance(raw[1], (int, float))
            ):
                return None
            lo, hi = float(raw[0]), float(raw[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                return None
            return lo, hi

        lower_keys: list[tuple[str, float, float]] = []
        upper_keys: list[tuple[str, float, float]] = []
        shared_numeric_keys: list[tuple[str, float, float, float, float]] = []

        for key in sorted(old_envelope.keys()):
            ob = _bounds(old_envelope, key)
            if ob is None:
                continue
            nb = _bounds(new_envelope, key)
            if nb is None:
                raise ValueError(
                    f"new_envelope is missing or has invalid bounds for key '{key}'."
                )
            old_lo, old_hi = ob
            new_lo, new_hi = nb
            if new_lo > old_lo + 1e-15 or new_hi < old_hi - 1e-15:
                raise ValueError(
                    f"new_envelope must be a superset of old_envelope on key '{key}': "
                    f"old=[{old_lo}, {old_hi}], new=[{new_lo}, {new_hi}]."
                )
            shared_numeric_keys.append((key, old_lo, old_hi, new_lo, new_hi))
            if new_lo < old_lo:
                lower_keys.append((key, new_lo, old_lo))
            if new_hi > old_hi:
                upper_keys.append((key, old_hi, new_hi))

        if not lower_keys and not upper_keys:
            raise ValueError(
                "new_envelope does not strictly expand any numeric bound of old_envelope."
            )

        # Build Strategy A (exact strip sub-envelopes) and Strategy B (margin-compensated probes).
        exact_probes: list[dict[str, Any]] = []
        if lower_keys:
            joint_lo = dict(new_envelope)
            for k, nlo, olo in lower_keys:
                joint_lo[k] = [nlo, olo]
            exact_probes.append(joint_lo)
            if len(lower_keys) > 1:
                for k, nlo, olo in lower_keys:
                    sub = dict(new_envelope)
                    sub[k] = [nlo, olo]
                    exact_probes.append(sub)
        if upper_keys:
            joint_hi = dict(new_envelope)
            for k, ohi, nhi in upper_keys:
                joint_hi[k] = [ohi, nhi]
            exact_probes.append(joint_hi)
            if len(upper_keys) > 1:
                for k, ohi, nhi in upper_keys:
                    sub = dict(new_envelope)
                    sub[k] = [ohi, nhi]
                    exact_probes.append(sub)

        margin_probes: list[dict[str, Any]] = []
        for scale_lo, scale_hi in ((1.06, 0.94), (1.14, 0.88)):
            if lower_keys:
                joint_lo_m = dict(new_envelope)
                joint_lo_open = dict(new_envelope)
                joint_lo_tight = dict(new_envelope)
                for k, nlo, olo in lower_keys:
                    width = olo - nlo
                    p_lo = (
                        nlo / scale_lo
                        if nlo > 0.0
                        else nlo - (scale_lo - 1.0) * max(width, abs(olo), 1.0)
                    )
                    p_hi = (
                        olo / scale_hi
                        if olo > 0.0
                        else olo + (1.0 - scale_hi) * max(width, abs(nlo), 1.0)
                    )
                    if p_lo >= p_hi:
                        p_hi = p_lo + max(width, 1e-6)
                    joint_lo_m[k] = [p_lo, p_hi]
                    new_hi_k = float(new_envelope[k][1])
                    joint_lo_open[k] = [p_lo, max(new_hi_k, p_hi)]
                    joint_lo_tight[k] = [p_lo, p_hi]
                # Focus coupled non-expanded numeric keys near the expanded lower boundary
                # so DomainPacks coupling min_*/max_* keys concentrate samples in the strip.
                ref_olo = max(olo for _, _, olo in lower_keys)
                ref_nlo = min(nlo for _, nlo, _ in lower_keys)
                tight_hi = ref_olo + max(ref_olo - ref_nlo, abs(ref_olo) * 0.15)
                for ok, _, _, ok_nlo, ok_nhi in shared_numeric_keys:
                    if any(ok == lk for lk, _, _ in lower_keys):
                        continue
                    if ok_nlo <= tight_hi <= ok_nhi:
                        joint_lo_tight[ok] = [ok_nlo, max(ok_nlo + 1e-9, tight_hi / scale_hi)]
                margin_probes.append(joint_lo_m)
                margin_probes.append(joint_lo_tight)
                margin_probes.append(joint_lo_open)
            if upper_keys:
                joint_hi_m = dict(new_envelope)
                joint_hi_open = dict(new_envelope)
                joint_hi_tight = dict(new_envelope)
                for k, ohi, nhi in upper_keys:
                    width = nhi - ohi
                    p_hi = (
                        nhi / scale_hi
                        if nhi > 0.0
                        else nhi + (1.0 - scale_hi) * max(width, abs(ohi), 1.0)
                    )
                    p_lo = (
                        ohi / scale_lo
                        if ohi > 0.0
                        else ohi - (scale_lo - 1.0) * max(width, abs(nhi), 1.0)
                    )
                    if p_lo >= p_hi:
                        p_lo = p_hi - max(width, 1e-6)
                    joint_hi_m[k] = [p_lo, p_hi]
                    new_lo_k = float(new_envelope[k][0])
                    joint_hi_open[k] = [min(new_lo_k, p_lo), p_hi]
                    joint_hi_tight[k] = [p_lo, p_hi]
                ref_ohi = min(ohi for _, ohi, _ in upper_keys)
                ref_nhi = max(nhi for _, _, nhi in upper_keys)
                tight_lo = ref_ohi - max(ref_nhi - ref_ohi, abs(ref_ohi) * 0.15)
                for ok, _, _, ok_nlo, ok_nhi in shared_numeric_keys:
                    if any(ok == uk for uk, _, _ in upper_keys):
                        continue
                    if ok_nlo <= tight_lo <= ok_nhi:
                        joint_hi_tight[ok] = [max(ok_nlo, tight_lo / scale_lo), ok_nhi]
                margin_probes.append(joint_hi_m)
                margin_probes.append(joint_hi_tight)
                margin_probes.append(joint_hi_open)

        seen_strip: set[str] = set()
        seen_fallback: set[str] = set()
        strip_feasible_buckets: list[list[CanonicalCandidate]] = []
        strip_any: list[CanonicalCandidate] = []
        boundary_fallback: list[tuple[float, CanonicalCandidate]] = []

        def _boundary_distance(cand: CanonicalCandidate) -> float:
            best = float("inf")
            for k, nlo, olo in lower_keys:
                v = cand.descriptors.get(k)
                if v is not None:
                    span = max(olo - nlo, abs(olo), 1e-12)
                    best = min(best, abs(float(v) - nlo) / span)
            for k, ohi, nhi in upper_keys:
                v = cand.descriptors.get(k)
                if v is not None:
                    span = max(nhi - ohi, abs(ohi), 1e-12)
                    best = min(best, abs(nhi - float(v)) / span)
            return best

        def _harvest(sub_env: dict[str, Any], n_req: int, probe_idx: int) -> list[CanonicalCandidate]:
            sub_seed = (int(seed) + 1000003 * (probe_idx + 1)) & 0x7FFFFFFF
            try:
                cands = self.sample_calibration_candidates(
                    sub_env, spec, n_points=n_req, seed=sub_seed
                )
            except Exception:
                return []
            bucket: list[CanonicalCandidate] = []
            for c in cands:
                if any(
                    (
                        isinstance(bounds, (list, tuple))
                        and len(bounds) == 2
                        and (
                            c.descriptors.get(k) is None
                            or isinstance(c.descriptors.get(k), bool)
                            or not isinstance(c.descriptors.get(k), (int, float))
                            or not math.isfinite(float(c.descriptors.get(k)))
                        )
                    )
                    for k, bounds in new_envelope.items()
                ):
                    continue
                in_new = self.check_envelope(c.descriptors, new_envelope).in_envelope
                if not in_new:
                    continue
                in_old = self.check_envelope(c.descriptors, old_envelope).in_envelope
                if not in_old:
                    if c.candidate_digest in seen_strip:
                        continue
                    seen_strip.add(c.candidate_digest)
                    if not c.feasibility_faults:
                        bucket.append(c)
                    else:
                        strip_any.append(c)
                else:
                    if c.candidate_digest not in seen_fallback:
                        seen_fallback.add(c.candidate_digest)
                        boundary_fallback.append((_boundary_distance(c), c))
            return bucket

        def _round_robin_collect(buckets: list[list[CanonicalCandidate]]) -> list[CanonicalCandidate]:
            ordered: list[CanonicalCandidate] = []
            max_len = max((len(b) for b in buckets), default=0)
            for i in range(max_len):
                for b in buckets:
                    if i < len(b):
                        ordered.append(b[i])
            return ordered

        probe_idx = 0
        req_per_probe = max(n_points * 3, 8)
        for sub_env in exact_probes:
            bucket = _harvest(sub_env, req_per_probe, probe_idx)
            probe_idx += 1
            if bucket:
                strip_feasible_buckets.append(bucket)

        strip_feasible = _round_robin_collect(strip_feasible_buckets)

        if len(strip_feasible) < n_points:
            for sub_env in margin_probes:
                bucket = _harvest(sub_env, req_per_probe, probe_idx)
                probe_idx += 1
                if bucket:
                    strip_feasible.extend(bucket)
                if len(strip_feasible) >= n_points:
                    break

        if len(strip_feasible) < n_points:
            oversample_n = max(n_points * 10, 32)
            for _ in range(3):
                bucket = _harvest(new_envelope, oversample_n, probe_idx)
                probe_idx += 1
                if bucket:
                    strip_feasible.extend(bucket)
                if len(strip_feasible) >= n_points:
                    break

        strip_all = [*strip_feasible, *strip_any]
        if not strip_all:
            raise ValueError(
                "Unable to sample any delta-envelope candidates inside "
                f"new_envelope \\ old_envelope (old={old_envelope!r}, new={new_envelope!r})."
            )

        if len(strip_all) >= n_points:
            return strip_all[:n_points]

        # Fewer than n_points strict strip points exist; fill remaining near the new boundary.
        boundary_fallback.sort(key=lambda item: item[0])
        out = list(strip_all)
        for _, cand in boundary_fallback:
            if len(out) >= n_points:
                break
            out.append(cand)
        return out

    @abstractmethod
    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        """Check whether candidate descriptors fall inside a tool's declared validity envelope."""

    def required_envelope_keys(self) -> tuple[str, ...]:
        """Return descriptor keys that MUST be declared as [lo, hi] bounds in validity_envelope."""
        return ()

    @abstractmethod
    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        """Return (abs_relative_error, signed_relative_error) on primary objective for Tier 1 calibration."""

    # 4. Perturbation / Robustness Operator
    @abstractmethod
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Generate deterministic perturbed variants to test worst-case robustness."""

    # 5. Optional Initial Zone A Skills directory
    def initial_skills_dir(self) -> Path | None:
        return None


class DomainRegistry:
    """Simple registry mapping pack_id -> DomainPack factory."""

    def __init__(self) -> None:
        self._packs: dict[str, Callable[[], DomainPack]] = {}

    def register(self, pack_id: str, factory: Callable[[], DomainPack]) -> None:
        self._packs[pack_id] = factory

    def get(self, pack_id: str) -> DomainPack:
        if pack_id not in self._packs:
            raise KeyError(
                f"Unknown DomainPack '{pack_id}'. Registered packs: {sorted(self._packs)}"
            )
        return self._packs[pack_id]()

    def list_packs(self) -> list[str]:
        return sorted(self._packs)
