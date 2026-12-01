"""Signal-Routed Factorized Actor Evolver (`SignalRoutedActorProposer`).

Closes ALL 3 Signal-2 routing paths (T1 -> Exec-Tools, T2 -> Exec-Policy feasible
projection, T3 -> Exec-Policy search strategy) with:
  - Deterministic zero-LLM compilation directly from Verifier V_t's T1/T2/T3 state
  - Optional pluggable LLM proposer hook (`llm_proposer_fn`)
  - Mandatory deterministic AST + sandbox pre-gate (`pre_gate_verify_asset`) BEFORE
    any candidate harness consumes evaluation budget.
"""

from __future__ import annotations

from typing import Callable, Sequence

from metron.actor.harness import (
    ActorHarnessSnapshot,
    ActorMutation,
    ExecPolicyAsset,
    ExecToolAsset,
    compile_feasible_projection_policy,
    compile_t1_residual_tool,
    compile_t3_search_policy,
)
from metron.actor.router import SignalRouteDecision
from metron.actor.runtime import pre_gate_verify_asset
from metron.verifier.schema import VerifierCertificate, VerifierSnapshot

LLMProposerHook = Callable[
    [ActorHarnessSnapshot, VerifierSnapshot, SignalRouteDecision, Sequence[VerifierCertificate]],
    ActorMutation | None,
]


class SignalRoutedActorProposer:
    """Factorized Signal-2 proposer handling T1, T2, and T3 Actor evolution routes."""

    def __init__(
        self,
        *,
        llm_proposer_fn: LLMProposerHook | None = None,
        allow_thin_mem_fallback: bool = False,
    ) -> None:
        self._llm_proposer_fn = llm_proposer_fn
        self.allow_thin_mem_fallback = bool(allow_thin_mem_fallback)
        self.last_pre_gate_errors: tuple[str, ...] = ()

    def __call__(
        self,
        harness: ActorHarnessSnapshot,
        verifier: VerifierSnapshot,
        route: SignalRouteDecision,
        certificates: Sequence[VerifierCertificate],
    ) -> ActorMutation | None:
        return self.propose(harness, verifier, route, certificates)

    def propose(
        self,
        harness: ActorHarnessSnapshot,
        verifier: VerifierSnapshot,
        route: SignalRouteDecision,
        certificates: Sequence[VerifierCertificate],
    ) -> ActorMutation | None:
        """Propose ONE strictly single-substrate mutation validated by deterministic pre-gate."""
        self.last_pre_gate_errors = ()
        if route.target_substrate is None:
            return None

        # Optional LLM-backed proposer takes precedence if it produces a valid pre-gated mutation
        if self._llm_proposer_fn is not None:
            llm_mut = self._llm_proposer_fn(harness, verifier, route, certificates)
            if llm_mut is not None and llm_mut.substrate == route.target_substrate:
                if self._verify_mutation_pre_gate(llm_mut, verifier):
                    return llm_mut

        domains = self._ordered_domains(certificates, route)

        # Route 1: T1 Physics / Multi-Fidelity Mirage / Out-of-Envelope -> Exec-Tools
        if route.target_substrate == "exec_tools":
            for dom in domains:
                tid = f"residual_guard_{dom}"
                prev = harness.exec_tools.get(tid)
                tool = compile_t1_residual_tool(
                    tool_id=tid,
                    domain_id=dom,
                    envelopes=verifier.t1_envelopes,
                    verifier_digest=verifier.digest,
                    version=(prev.version + 1) if prev else 1,
                )
                ok, errs = pre_gate_verify_asset(tool)
                if not ok:
                    self.last_pre_gate_errors = tuple(errs)
                    continue
                if prev is not None and prev.status == "ACTIVE" and prev.code_digest == tool.code_digest:
                    continue
                return ActorMutation(
                    substrate="exec_tools",
                    target_id=tid,
                    summary=(
                        f"Compile/upgrade T1 conformal residual-guard Exec-Tool for {dom} "
                        f"(faults={list(route.physics_fault_codes)})."
                    ),
                    payload={
                        "domain_id": dom,
                        "tool_kind": tool.tool_kind,
                        "source_code": tool.source_code,
                        "metadata": dict(tool.metadata),
                    },
                    evidence_certificate_ids=route.evidence_candidate_ids,
                )
            return None

        # Route 2: T2 Taste Predicate Violations -> Exec-Policy (feasible_projection)
        if route.target_substrate == "exec_policy" and route.policy_subkind == "feasible_projection":
            for dom in domains:
                pid = f"feasible_proj_{dom}"
                prev_p = harness.exec_policy.get(pid)
                pol = compile_feasible_projection_policy(
                    policy_id=pid,
                    domain_id=dom,
                    predicates=verifier.t2_predicates,
                    verifier_digest=verifier.digest,
                    version=(prev_p.version + 1) if prev_p else 1,
                )
                ok, errs = pre_gate_verify_asset(pol)
                if not ok:
                    self.last_pre_gate_errors = tuple(errs)
                    continue
                if prev_p is not None and prev_p.status == "ACTIVE" and prev_p.code_digest == pol.code_digest:
                    continue
                return ActorMutation(
                    substrate="exec_policy",
                    target_id=pid,
                    summary=(
                        f"Compile {len(pol.compiled_predicate_ids)} Verifier T2 taste predicates "
                        f"into feasible projection for {dom}."
                    ),
                    payload={
                        "domain_id": dom,
                        "policy_kind": "feasible_projection",
                        "source_code": pol.source_code,
                        "compiled_predicate_ids": list(pol.compiled_predicate_ids),
                        "compiled_predicates": list(pol.compiled_predicates),
                    },
                    evidence_certificate_ids=route.evidence_candidate_ids,
                )
            return None

        # Route 3: T3 Preference / Search Headroom -> Exec-Policy (search_strategy)
        if route.target_substrate == "exec_policy" and route.policy_subkind == "search_strategy":
            for dom in domains:
                dom_w, _, _ = verifier.t3_preference.weights_for_domain(dom)
                if not dom_w:
                    continue
                pid = f"t3_search_{dom}"
                prev_s = harness.exec_policy.get(pid)
                pol_s = compile_t3_search_policy(
                    policy_id=pid,
                    domain_id=dom,
                    preference=verifier.t3_preference,
                    verifier_digest=verifier.digest,
                    version=(prev_s.version + 1) if prev_s else 1,
                )
                ok, errs = pre_gate_verify_asset(pol_s)
                if not ok:
                    self.last_pre_gate_errors = tuple(errs)
                    continue
                if prev_s is not None and prev_s.status == "ACTIVE" and prev_s.code_digest == pol_s.code_digest:
                    continue
                return ActorMutation(
                    substrate="exec_policy",
                    target_id=pid,
                    summary=(
                        f"Compile T3 calibrated preference search strategy for {dom} "
                        f"({len(dom_w)} weighted features)."
                    ),
                    payload={
                        "domain_id": dom,
                        "policy_kind": "search_strategy",
                        "source_code": pol_s.source_code,
                        "compiled_predicate_ids": list(pol_s.compiled_predicate_ids),
                        "compiled_predicates": [],
                    },
                    evidence_certificate_ids=route.evidence_candidate_ids,
                )
            return None

        # Optional ultra-thin fallback (only for non-codeable strategic hints under 1200-char cap)
        if route.target_substrate == "thin_mem" or self.allow_thin_mem_fallback:
            dom = domains[0]
            eid = f"prior_{dom}_g{harness.generation + 1}"
            text = f"[{dom}] Route={route.dominant_verdict}: {route.reason[:140]}"
            return ActorMutation(
                substrate="thin_mem",
                target_id=eid,
                summary=f"Add compact strategic thin_mem prior for {dom}.",
                payload={
                    "domain_id": dom,
                    "text": text,
                    "supporting_candidate_ids": list(route.evidence_candidate_ids[:3]),
                },
                evidence_certificate_ids=route.evidence_candidate_ids,
            )
        return None

    def _ordered_domains(
        self,
        certificates: Sequence[VerifierCertificate],
        route: SignalRouteDecision,
    ) -> list[str]:
        ev_set = set(route.evidence_candidate_ids)
        doms: list[str] = []
        for cert in certificates:
            if cert.candidate_id in ev_set and cert.domain_id and cert.domain_id not in doms:
                doms.append(cert.domain_id)
        for cert in certificates:
            if cert.domain_id and cert.domain_id not in doms:
                doms.append(cert.domain_id)
        return doms or ["*"]

    def _verify_mutation_pre_gate(
        self,
        mutation: ActorMutation,
        verifier: VerifierSnapshot,
    ) -> bool:
        if mutation.substrate == "exec_tools":
            asset = ExecToolAsset(
                tool_id=mutation.target_id,
                domain_id=str(mutation.payload.get("domain_id", "*")),
                tool_kind=str(mutation.payload.get("tool_kind", "surrogate")),
                source_code=str(mutation.payload.get("source_code", "")),
                certified_verifier_digest=verifier.digest,
            )
            ok, errs = pre_gate_verify_asset(asset)
            self.last_pre_gate_errors = tuple(errs)
            return ok
        if mutation.substrate == "exec_policy":
            asset_p = ExecPolicyAsset(
                policy_id=mutation.target_id,
                domain_id=str(mutation.payload.get("domain_id", "*")),
                policy_kind=str(mutation.payload.get("policy_kind", "search_strategy")),  # type: ignore[arg-type]
                source_code=str(mutation.payload.get("source_code", "")),
                compiled_predicate_ids=tuple(mutation.payload.get("compiled_predicate_ids") or ()),
                compiled_predicates=tuple(mutation.payload.get("compiled_predicates") or ()),
                aligned_verifier_digest=verifier.digest,
            )
            ok, errs = pre_gate_verify_asset(asset_p)
            self.last_pre_gate_errors = tuple(errs)
            return ok
        return True
