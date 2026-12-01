"""Non-Stationary Verifier Capital Re-Certification (`V_t -> V_{t+1}`).

Unique mechanism separating Dual-Evolution from all static-verifier baselines:
whenever Verifier V_t absorbs new human feedback or physics residuals to become
V_{t+1}, every existing Actor asset (`exec_tools`, `exec_policy`, `thin_mem`)
is systematically audited structurally AND behaviorally against V_{t+1}:
  - Orthogonal forward/differentiable physics solvers survive T2/T3 taste shifts
    with 100% lossless inheritance!
  - Surrogates / residual-correctors whose domain T1 envelope changed are flagged
    `STALE` (or auto-recompiled if requested) for re-calibration.
  - `feasible_projection` policies missing newly distilled or tightened T2 taste
    predicates are flagged `STALE` or auto-recompiled to stay synced with V_{t+1}.
  - `search_strategy` policies whose top-ranked reference candidates are now
    rejected by V_{t+1} OR whose T3 preference weights shifted are caught by
    behavioral audit (`STALE` or auto-recompiled), preventing stale-strategy poisoning!
  - `thin_mem` priors whose supporting exemplars are retroactively rejected under
    V_{t+1} are marked `STALE` so obsolete pre-shift advice cannot poison future runs!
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
    compile_t1_residual_tool,
    compile_t3_search_policy,
)
from metron.actor.runtime import SandboxedAssetExecutor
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
    orthogonal_physics_preserved: int = 0
    stale_policies_flagged: int = 0
    stale_memories_flagged: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_verifier_version": self.old_verifier_version,
            "new_verifier_version": self.new_verifier_version,
            "old_harness_id": self.old_harness_id,
            "new_harness_id": self.new_harness_id,
            "preserved_count": self.preserved_count,
            "marked_stale_count": self.marked_stale_count,
            "auto_recompiled_count": self.auto_recompiled_count,
            "orthogonal_physics_preserved": self.orthogonal_physics_preserved,
            "stale_policies_flagged": self.stale_policies_flagged,
            "stale_memories_flagged": self.stale_memories_flagged,
            "events": [e.to_dict() for e in self.events],
        }


def _audit_search_policy_behavior(
    pol: ExecPolicyAsset,
    new_hyb: HybridVerifier,
    reference_candidates: Mapping[str, CandidateRecord],
    *,
    active_feasible_policies: tuple[ExecPolicyAsset, ...] = (),
    active_tools: tuple[ExecToolAsset, ...] = (),
    max_top_violation_rate: float = 0.25,
) -> tuple[bool, str]:
    """Behaviorally test whether a `search_strategy` policy prefers now-rejected candidates.

    Respects the actual runtime pipeline: if active `feasible_projection` policies or
    `exec_tools` already guard this domain, evaluates `search_strategy` on candidates
    that survive those upstream hard filters (preventing false positives on upstream-pruned traps).
    """
    dom_cands = [
        c
        for c in reference_candidates.values()
        if pol.domain_id in ("*", c.domain_id)
    ]
    if len(dom_cands) < 2:
        return True, ""

    executor = SandboxedAssetExecutor()
    working = list(dom_cands)
    # Apply active upstream feasible_projection filters if present for this domain
    for fp in active_feasible_policies:
        if fp.status != "ACTIVE" or fp.policy_kind != "feasible_projection":
            continue
        if fp.domain_id not in ("*", pol.domain_id):
            continue
        try:
            fp_ns = executor.compile_namespace(fp.source_code, f"audit_fp:{fp.policy_id}")
            filt_fn = fp_ns.get("filter_feasible_candidates")
            if callable(filt_fn):
                filtered = list(
                    filt_fn(
                        working,
                        descriptors_fn=lambda c: {**c.metrics, **c.descriptors, "primary_score": float(c.primary_score)},
                    )
                )
                if filtered:
                    working = filtered
        except Exception:
            pass

    # Apply active upstream residual_corrector trust-envelope screening if present
    for tl in active_tools:
        if tl.status != "ACTIVE" or tl.domain_id not in ("*", pol.domain_id):
            continue
        try:
            tl_ns = executor.compile_namespace(tl.source_code, f"audit_tl:{tl.tool_id}")
            pred_fn = tl_ns.get("predict_discrepancy")
            if callable(pred_fn):
                in_env = [
                    c
                    for c in working
                    if bool(
                        pred_fn(
                            {**c.metrics, **c.descriptors},
                            observed_discrepancy=float(c.oracle_discrepancy_rel),
                        ).get("in_envelope", True)
                    )
                ]
                if in_env:
                    working = in_env
        except Exception:
            pass

    if len(working) < 2:
        return True, ""

    try:
        ns = executor.compile_namespace(pol.source_code, f"audit:{pol.policy_id}")
        score_fn = ns.get("score_candidate")
        if not callable(score_fn):
            return True, ""
        scored: list[tuple[float, CandidateRecord]] = []
        for c in working:
            env = dict(c.metrics)
            env.update(c.descriptors)
            scored.append((float(score_fn(env, float(c.primary_score))), c))
        scored.sort(key=lambda t: t[0], reverse=True)
    except Exception:
        return False, "search_strategy failed sandbox execution during recertification."

    admitted_exists = any(new_hyb.evaluate(c).passed for c in working)
    if not admitted_exists:
        return True, ""
    top_k = max(1, min(2, len(scored) // 2))
    top_cands = [c for _, c in scored[:top_k]]
    rejected_top = [c.candidate_id for c in top_cands if not new_hyb.evaluate(c).passed]
    viol_rate = len(rejected_top) / float(len(top_cands))
    if viol_rate > max_top_violation_rate:
        return (
            False,
            f"Behavioral audit: search_strategy top-{top_k} picks {rejected_top} "
            f"violate {new_hyb.snapshot.version_id} ({viol_rate:.0%} violation rate).",
        )
    return True, ""


def recertify_harness_on_verifier_shift(
    harness: ActorHarnessSnapshot,
    *,
    old_verifier: VerifierSnapshot,
    new_verifier: VerifierSnapshot,
    reference_candidates: Mapping[str, CandidateRecord] = {},
    auto_recompile_feasible_policy: bool = True,
    auto_recompile_t1_tools: bool = False,
) -> tuple[ActorHarnessSnapshot, RecertificationReport]:
    """Re-audit and migrate ActorHarness capital when Verifier upgrades V_t -> V_{t+1}."""
    v_diff = diff_verifiers(old_verifier, new_verifier)
    new_hyb = HybridVerifier(new_verifier)
    events: list[RecertificationEvent] = []

    t1_changed_rule_ids = set(v_diff.added_t1_rules) | set(v_diff.updated_t1_rules)
    t1_changed_domains = {
        r.domain_id for r in new_verifier.t1_envelopes if r.rule_id in t1_changed_rule_ids
    }
    t3_weights_shifted = bool(v_diff.t3_weight_deltas)

    # 1. Audit Exec-Tools (orthogonal physics tools survive T2/T3 taste shifts intact!)
    new_tools: dict[str, ExecToolAsset] = {}
    orthogonal_physics_preserved = 0
    for tid, tool in sorted(harness.exec_tools.items()):
        if tool.status != "ACTIVE":
            new_tools[tid] = tool
            continue
        affected_by_t1 = (
            ("*" in t1_changed_domains)
            or (tool.domain_id == "*" and bool(t1_changed_domains))
            or (tool.domain_id in t1_changed_domains)
        )
        if affected_by_t1 and tool.tool_kind in ("surrogate", "residual_corrector"):
            reason = (
                f"T1 physics envelope updated in {new_verifier.version_id} "
                f"(rules={sorted(t1_changed_rule_ids)}); surrogate requires re-calibration."
            )
            if auto_recompile_t1_tools and tool.tool_kind == "residual_corrector":
                recompiled_tool = compile_t1_residual_tool(
                    tool_id=tid,
                    domain_id=tool.domain_id,
                    envelopes=new_verifier.t1_envelopes,
                    verifier_digest=new_verifier.digest,
                    version=tool.version + 1,
                )
                new_tools[tid] = recompiled_tool
                events.append(RecertificationEvent("exec_tools", tid, "auto_recompiled", reason))
            else:
                new_tools[tid] = replace(tool, status="STALE", stale_reason=reason)
                events.append(RecertificationEvent("exec_tools", tid, "marked_stale", reason))
        else:
            # Pure forward/differentiable physics solver or unaffected domain survives shift cleanly
            new_tools[tid] = replace(tool, certified_verifier_digest=new_verifier.digest)
            orthogonal_physics_preserved += 1
            events.append(
                RecertificationEvent(
                    "exec_tools",
                    tid,
                    "preserved",
                    f"Physics tool orthogonal to shift {old_verifier.version_id}->{new_verifier.version_id}.",
                )
            )

    # 2. Audit Exec-Policy (structural T2 check + behavioral T3 search_strategy check)
    new_policies: dict[str, ExecPolicyAsset] = {}
    t2_hard_by_domain: dict[str, set[str]] = {}
    for pred in new_verifier.t2_predicates:
        if pred.severity == "hard_reject":
            t2_hard_by_domain.setdefault(pred.domain_id, set()).add(pred.predicate_id)

    def _required_t2_ids(dom: str) -> set[str]:
        return set(t2_hard_by_domain.get("*", set())) | set(t2_hard_by_domain.get(dom, set()))

    stale_policies_flagged = 0
    # Pass 2a: Recertify `feasible_projection` policies FIRST so upstream T2 guards are up-to-date
    # before behaviorally auditing downstream `search_strategy` policies.
    active_tools_tuple = tuple(t for t in new_tools.values() if t.status == "ACTIVE")
    for pid, pol in sorted(harness.exec_policy.items()):
        if pol.status != "ACTIVE":
            new_policies[pid] = pol
            continue
        if pol.policy_kind != "feasible_projection":
            continue
        req_ids = _required_t2_ids(pol.domain_id)
        missing_ids = sorted(req_ids - set(pol.compiled_predicate_ids))
        changed_existing = sorted(
            set(pol.compiled_predicate_ids).intersection(v_diff.tightened_t2_predicates)
        )
        if missing_ids or changed_existing:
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
                stale_policies_flagged += 1
                events.append(RecertificationEvent("exec_policy", pid, "marked_stale", reason))
        else:
            new_policies[pid] = replace(pol, aligned_verifier_digest=new_verifier.digest)
            events.append(
                RecertificationEvent(
                    "exec_policy",
                    pid,
                    "preserved",
                    f"Feasible projection remains aligned under {new_verifier.version_id}.",
                )
            )

    active_fp_tuple = tuple(
        p for p in new_policies.values() if p.status == "ACTIVE" and p.policy_kind == "feasible_projection"
    )

    # Pass 2b: Audit `search_strategy` and other policy modules against V_{t+1}
    for pid, pol in sorted(harness.exec_policy.items()):
        if pid in new_policies:
            continue
        if pol.policy_kind == "search_strategy":
            beh_ok, beh_reason = _audit_search_policy_behavior(
                pol,
                new_hyb,
                reference_candidates,
                active_feasible_policies=active_fp_tuple,
                active_tools=active_tools_tuple,
            )
            dom_t3_w, _, _ = new_verifier.t3_preference.weights_for_domain(pol.domain_id)
            if (not beh_ok) or t3_weights_shifted:
                reason = beh_reason or (
                    f"Verifier {new_verifier.version_id} updated T3 preference weights "
                    f"({sorted(v_diff.t3_weight_deltas.keys())})."
                )
                recompiled_ok = False
                if auto_recompile_feasible_policy and dom_t3_w:
                    recompiled_s = compile_t3_search_policy(
                        policy_id=pid,
                        domain_id=pol.domain_id,
                        preference=new_verifier.t3_preference,
                        verifier_digest=new_verifier.digest,
                        version=pol.version + 1,
                    )
                    re_ok, _ = _audit_search_policy_behavior(
                        recompiled_s,
                        new_hyb,
                        reference_candidates,
                        active_feasible_policies=active_fp_tuple,
                        active_tools=active_tools_tuple,
                    )
                    if re_ok:
                        recompiled_ok = True
                        new_policies[pid] = recompiled_s
                        events.append(
                            RecertificationEvent("exec_policy", pid, "auto_recompiled", reason)
                        )
                if not recompiled_ok:
                    new_policies[pid] = replace(pol, status="STALE", stale_reason=reason)
                    stale_policies_flagged += 1
                    events.append(RecertificationEvent("exec_policy", pid, "marked_stale", reason))
            else:
                new_policies[pid] = replace(pol, aligned_verifier_digest=new_verifier.digest)
                events.append(
                    RecertificationEvent(
                        "exec_policy",
                        pid,
                        "preserved",
                        f"Search strategy remains aligned under {new_verifier.version_id}.",
                    )
                )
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
    stale_memories_flagged = 0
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
            stale_memories_flagged += 1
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
        orthogonal_physics_preserved=orthogonal_physics_preserved,
        stale_policies_flagged=stale_policies_flagged,
        stale_memories_flagged=stale_memories_flagged,
    )
    return updated, report
