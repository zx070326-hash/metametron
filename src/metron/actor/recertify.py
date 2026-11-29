"""Non-Stationary Verifier Capital Re-Certification (`V_t -> V_{t+1}`).

Unique mechanism separating Dual-Evolution from all static-verifier baselines:
whenever Verifier V_t absorbs new human feedback or physics residuals to become
V_{t+1}, every existing Actor asset (`exec_tools`, `exec_policy`, `thin_mem`)
is systematically audited against V_{t+1}:
  - Orthogonal physics tools whose T1 envelope remained valid survive intact.
  - Tools whose domain T1 envelope tightened or changed residual calibration
    are flagged `STALE` for re-certification.
  - Feasible-projection policies missing newly distilled T2 taste predicates
    are flagged `STALE` (and optionally auto-recompiled to stay synced with V_{t+1}).
  - `thin_mem` priors whose supporting historical candidates are now REJECTED
    under V_{t+1} are marked `STALE` so obsolete pre-shift advice cannot poison
    future episodes!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

from metron.actor.harness import (
    ActorHarnessSnapshot,
    ExecPolicyAsset,
    ExecToolAsset,
    ThinMemEntry,
    compile_feasible_projection_policy,
)
from metron.verifier.evolver import diff_verifiers
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, VerifierSnapshot


@dataclass(frozen=True)
class RecertificationEvent:
    substrate: str
    asset_id: str
    action: str  # preserved | marked_stale | auto_recompiled
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecertificationReport:
    old_verifier_version: str
    new_verifier_version: str
    old_harness_id: str
    new_harness_id: str
    preserved_count: int
    marked_stale_count: int
    auto_recompiled_count: int
    events: tuple[RecertificationEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_verifier_version": self.old_verifier_version,
            "new_verifier_version": self.new_verifier_version,
            "old_harness_id": self.old_harness_id,
            "new_harness_id": self.new_harness_id,
            "preserved_count": self.preserved_count,
            "marked_stale_count": self.marked_stale_count,
            "auto_recompiled_count": self.auto_recompiled_count,
            "events": [e.to_dict() for e in self.events],
        }


def recertify_harness_on_verifier_shift(
    harness: ActorHarnessSnapshot,
    *,
    old_verifier: VerifierSnapshot,
    new_verifier: VerifierSnapshot,
    reference_candidates: Mapping[str, CandidateRecord] = {},
    auto_recompile_feasible_policy: bool = True,
) -> tuple[ActorHarnessSnapshot, RecertificationReport]:
    """Re-audit and migrate ActorHarness capital when Verifier upgrades V_t -> V_{t+1}."""
    v_diff = diff_verifiers(old_verifier, new_verifier)
    new_hyb = HybridVerifier(new_verifier)
    events: list[RecertificationEvent] = []

    # Domains whose T1 physics envelopes changed (added or tightened)
    t1_changed_rule_ids = set(v_diff.added_t1_rules) | set(v_diff.updated_t1_rules)
    t1_changed_domains = {
        r.domain_id for r in new_verifier.t1_envelopes if r.rule_id in t1_changed_rule_ids
    }

    # 1. Audit Exec-Tools (orthogonal physics tools survive T2/T3 taste shifts intact!)
    new_tools: dict[str, ExecToolAsset] = {}
    for tid, tool in sorted(harness.exec_tools.items()):
        if tool.status != "ACTIVE":
            new_tools[tid] = tool
            continue
        affected_by_t1 = ("*" in t1_changed_domains) or (tool.domain_id in t1_changed_domains)
        if affected_by_t1 and tool.tool_kind in ("surrogate", "residual_corrector"):
            reason = (
                f"T1 physics envelope updated in {new_verifier.version_id} "
                f"(rules={sorted(t1_changed_rule_ids)}); surrogate requires re-calibration."
            )
            new_tools[tid] = replace(tool, status="STALE", stale_reason=reason)
            events.append(RecertificationEvent("exec_tools", tid, "marked_stale", reason))
        else:
            # Pure forward/differentiable physics solver or unaffected domain survives shift cleanly
            new_tools[tid] = replace(tool, certified_verifier_digest=new_verifier.digest)
            events.append(
                RecertificationEvent(
                    "exec_tools",
                    tid,
                    "preserved",
                    f"Physics tool orthogonal to shift {old_verifier.version_id}->{new_verifier.version_id}.",
                )
            )

    # 2. Audit Exec-Policy (sync feasible_projection with newly compiled T2 taste predicates)
    new_policies: dict[str, ExecPolicyAsset] = {}
    t2_hard_by_domain: dict[str, set[str]] = {}
    for pred in new_verifier.t2_predicates:
        if pred.severity == "hard_reject":
            t2_hard_by_domain.setdefault(pred.domain_id, set()).add(pred.predicate_id)

    def _required_t2_ids(dom: str) -> set[str]:
        return set(t2_hard_by_domain.get("*", set())) | set(t2_hard_by_domain.get(dom, set()))

    for pid, pol in sorted(harness.exec_policy.items()):
        if pol.status != "ACTIVE":
            new_policies[pid] = pol
            continue
        req_ids = _required_t2_ids(pol.domain_id)
        missing_ids = sorted(req_ids - set(pol.compiled_predicate_ids))
        changed_existing = sorted(
            set(pol.compiled_predicate_ids).intersection(v_diff.tightened_t2_predicates)
        )
        if pol.policy_kind == "feasible_projection" and (missing_ids or changed_existing):
            reason = (
                f"Verifier {new_verifier.version_id} added/tightened T2 predicates "
                f"(missing={missing_ids}, tightened={changed_existing})."
            )
            if auto_recompile_feasible_policy:
                recompiled = compile_feasible_projection_policy(
                    policy_id=pid,
                    domain_id=pol.domain_id,
                    predicates=new_verifier.t2_predicates,
                    verifier_digest=new_verifier.digest,
                    version=pol.version + 1,
                )
                new_policies[pid] = recompiled
                events.append(RecertificationEvent("exec_policy", pid, "auto_recompiled", reason))
            else:
                new_policies[pid] = replace(pol, status="STALE", stale_reason=reason)
                events.append(RecertificationEvent("exec_policy", pid, "marked_stale", reason))
        else:
            new_policies[pid] = replace(pol, aligned_verifier_digest=new_verifier.digest)
            events.append(
                RecertificationEvent(
                    "exec_policy",
                    pid,
                    "preserved",
                    f"Policy remains valid under {new_verifier.version_id}.",
                )
            )

    # 3. Audit Thin-Mem (retire obsolete priors whose exemplar candidates are now REJECTED by V_{t+1}!)
    new_mem: list[ThinMemEntry] = []
    for entry in harness.thin_mem:
        if entry.status != "ACTIVE":
            new_mem.append(entry)
            continue
        rejected_exemplars = [
            cid
            for cid in entry.supporting_candidate_ids
            if cid in reference_candidates and not new_hyb.evaluate(reference_candidates[cid]).passed
        ]
        if rejected_exemplars:
            reason = (
                f"Supporting exemplar(s) {rejected_exemplars} retroactively rejected by "
                f"{new_verifier.version_id}; retired to prevent stale-advice poisoning."
            )
            new_mem.append(replace(entry, status="STALE", stale_reason=reason))
            events.append(RecertificationEvent("thin_mem", entry.entry_id, "marked_stale", reason))
        else:
            new_mem.append(replace(entry, aligned_verifier_digest=new_verifier.digest))
            events.append(
                RecertificationEvent(
                    "thin_mem",
                    entry.entry_id,
                    "preserved",
                    f"No exemplar invalidated under {new_verifier.version_id}.",
                )
            )

    updated = ActorHarnessSnapshot(
        harness_id=f"{harness.harness_id}_rc_{new_verifier.version_id}",
        generation=harness.generation,
        parent_harness_id=harness.harness_id,
        aligned_verifier_version=new_verifier.version_id,
        aligned_verifier_digest=new_verifier.digest,
        exec_tools=new_tools,
        exec_policy=new_policies,
        thin_mem=tuple(new_mem),
    )

    report = RecertificationReport(
        old_verifier_version=old_verifier.version_id,
        new_verifier_version=new_verifier.version_id,
        old_harness_id=harness.harness_id,
        new_harness_id=updated.harness_id,
        preserved_count=sum(1 for e in events if e.action == "preserved"),
        marked_stale_count=sum(1 for e in events if e.action == "marked_stale"),
        auto_recompiled_count=sum(1 for e in events if e.action == "auto_recompiled"),
        events=tuple(events),
    )
    return updated, report
