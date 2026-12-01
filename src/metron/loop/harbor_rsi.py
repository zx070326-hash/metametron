"""Harbor-Native Dual-Evolution RSI Runner (`metron.loop.harbor_rsi`).

Connects real Harbor v1.0 task directories (`task.toml`, `instruction.md`,
`environment/`, `tests/verify_candidate.py`) directly to Metron Core's liberated
3-Layer Dual-Evolution architecture across ANY scientific domain:
  1. Executes a pluggable Actor / Coding Agent via `Ours_MetronWorkspaceWrapper`
     under a strict `max_oracle_calls` budget with T1 `HarborFidelityRouter` +
     T2 (`TastePredicate` + OS-isolated `ExecutableTasteChecker`) + T3 `HybridVerifier`.
  2. Triggers Signal 1 (`VerifierEvolver`: Consistency Ratchet + T1/T2/T3 compilation).
  3. Runs OS-isolated Behavioral & Cross-Domain `recertify_workspace_harness`
     (quarantining foreign-domain or post-shift stale assets as `STALE` while safely
     transferring domain-agnostic `domain_id="*"` meta-policies).
  4. Triggers Signal 2 (workspace-native `tools/*.py`, `policies/*.py`, `thin_mem.md`
     evolution with OS-isolated certification and white-box `WorkspaceDiffReport`).
  5. Emits structured `FrontierBlindspotSignal`s back to Layer 1 Generator.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from metron.actor.router import SignalRouteDecision, route_from_certificates
from metron.actor.workspace_harness import (
    WorkspaceActorHarness,
    WorkspaceCertificationResult,
    WorkspaceDiffReport,
    WorkspaceRecertificationReport,
    build_active_budget_allocator_source,
    compile_workspace_feasible_policy_source,
    diff_workspace_harnesses,
    recertify_workspace_harness,
)
from metron.baselines.harbor_wrappers import (
    BudgetedHarborOracle,
    HarborAgentContext,
    HarborSolveTrajectory,
    HarborSolverFn,
    HarborTaskSpec,
    Ours_MetronWorkspaceWrapper,
    default_harbor_solver,
    harbor_report_to_candidate_record,
    load_harbor_task,
)
from metron.loop.rsi_loop import FrontierBlindspotSignal
from metron.verifier.evolver import VerifierEvolutionResult, VerifierEvolver
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    CandidateRecord,
    HumanFeedback,
    VerifierCertificate,
    VerifierSnapshot,
)


@dataclass(frozen=True)
class HarborRSIRoundReport:
    """Complete white-box telemetry for ONE Harbor-native Dual-Evolution RSI round."""

    round_index: int
    task_ids: tuple[str, ...]
    domain_ids: tuple[str, ...]
    verifier_result: VerifierEvolutionResult
    recertification: WorkspaceRecertificationReport | None
    signal_route: SignalRouteDecision
    workspace_diff: WorkspaceDiffReport
    trajectories: tuple[HarborSolveTrajectory, ...]
    installed_assets: tuple[str, ...]
    rejected_assets: tuple[tuple[str, tuple[str, ...]], ...]
    blindspot_signal: FrontierBlindspotSignal
    active_verifier_version: str
    active_verifier_digest: str
    active_harness_id: str
    active_harness_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "task_ids": list(self.task_ids),
            "domain_ids": list(self.domain_ids),
            "verifier_adopted": self.verifier_result.adopted,
            "verifier_reason": self.verifier_result.reason,
            "verifier_diff": self.verifier_result.diff_report.to_dict(),
            "recertification": self.recertification.to_dict() if self.recertification else None,
            "signal_route": self.signal_route.to_dict(),
            "workspace_diff": self.workspace_diff.to_dict(),
            "trajectories": [t.to_dict() for t in self.trajectories],
            "installed_assets": list(self.installed_assets),
            "rejected_assets": [{"asset_id": aid, "errors": list(errs)} for aid, errs in self.rejected_assets],
            "blindspot_signal": self.blindspot_signal.to_dict(),
            "active_verifier_version": self.active_verifier_version,
            "active_verifier_digest": self.active_verifier_digest,
            "active_harness_id": self.active_harness_id,
            "active_harness_digest": self.active_harness_digest,
        }


def _emit_harbor_blindspot_signal(
    round_index: int,
    trajectories: Sequence[HarborSolveTrajectory],
    post_certs: Mapping[str, VerifierCertificate],
) -> FrontierBlindspotSignal:
    solved: list[str] = []
    unsolved: list[str] = []
    max_disc = 0.0
    verdicts: list[str] = []

    for tr in trajectories:
        cert = post_certs.get(tr.task_id) or tr.best_certificate
        ok = bool(tr.passed and (cert is None or cert.passed))
        if ok:
            solved.append(tr.task_id)
        else:
            unsolved.append(tr.task_id)
            if cert is not None:
                verdicts.append(cert.verdict)
            else:
                verdicts.append("REJECTED_T1_PHYSICS")
        if cert is not None:
            max_disc = max(max_disc, float(cert.t1_conformal_upper_bound))
        if tr.residual_samples:
            max_disc = max(
                max_disc,
                max(float(r.get("rel_discrepancy", 0.0)) for r in tr.residual_samples),
            )

    if not unsolved:
        axes: tuple[str, ...] = ("envelope_extrapolation", "adversarial_counter_spec")
        dom_v = "ADMITTED"
    else:
        found: list[str] = []
        if any(v in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE") for v in verdicts) or max_disc >= 0.08:
            found.append("physics_fidelity_trap")
        if any(v == "REJECTED_T2_TASTE" for v in verdicts):
            found.append("human_taste_constraint")
        axes = tuple(found) if found else ("adversarial_counter_spec",)
        dom_v = verdicts[0] if verdicts else "REJECTED_T1_PHYSICS"

    return FrontierBlindspotSignal(
        round_index=round_index,
        solved_task_ids=tuple(sorted(solved)),
        unsolved_task_ids=tuple(sorted(unsolved)),
        dominant_verdict=dom_v,
        recommended_generator_axes=axes,
        max_observed_discrepancy_rel=round(max_disc, 4),
    )


class HarborDualEvolutionRunner:
    """Harbor-native closed-loop Dual-Evolution RSI runner operating over real task directories."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        initial_verifier: VerifierSnapshot | None = None,
        verifier_evolver: VerifierEvolver | None = None,
        solver_fn: HarborSolverFn | None = None,
        auto_install_meta_policies: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)

        ver_path = self.workspace_root / "verifier_active.json"
        if initial_verifier is not None:
            self.verifier = initial_verifier
        elif ver_path.is_file():
            self.verifier = VerifierSnapshot.load_json(ver_path)
        else:
            self.verifier = VerifierSnapshot("V0", 0, None)

        actor_root = self.workspace_root / "actor_workspace"
        if (actor_root / "manifest.json").is_file():
            self.harness = WorkspaceActorHarness.load(actor_root)
        else:
            self.harness = WorkspaceActorHarness.init(
                actor_root,
                verifier_version=self.verifier.version_id,
                verifier_digest=self.verifier.digest,
            )

        if auto_install_meta_policies and "active_budget_allocator" not in self.harness.policies:
            self.harness.install_policy(
                "active_budget_allocator",
                build_active_budget_allocator_source(),
                domain_id="*",
                kind="budget_allocator",
                entrypoint="allocate_budget",
                verifier_digest=self.verifier.digest,
                verifier_version=self.verifier.version_id,
                certify=True,
            )

        self.verifier_evolver = verifier_evolver or VerifierEvolver()
        self.solver_fn = solver_fn or default_harbor_solver
        self.prior_feedback: list[HumanFeedback] = []
        self.known_candidates: dict[str, CandidateRecord] = {}
        self.round_reports: list[HarborRSIRoundReport] = []

    def _safe_update_thin_mem(
        self,
        entry_id: str,
        text: str,
        *,
        domain_id: str,
        linked_asset_ids: Sequence[str] = (),
        supporting_candidate_ids: Sequence[str] = (),
    ) -> None:
        try:
            self.harness.add_thin_mem_entry(
                entry_id,
                text[:120],
                domain_id=domain_id,
                linked_asset_ids=linked_asset_ids,
                supporting_candidate_ids=supporting_candidate_ids,
                verifier_digest=self.verifier.digest,
            )
        except ValueError:
            # Never breach the strict 1200-char / 8-entry thin_mem cap!
            pass

    def run_round(
        self,
        *,
        round_index: int,
        harbor_tasks: Sequence[str | Path | HarborTaskSpec],
        max_oracle_calls: int = 10,
        new_human_feedback: Sequence[HumanFeedback] = (),
        extra_feedback_candidates: Mapping[str, CandidateRecord] = {},
        extra_physics_residuals: Sequence[Mapping[str, Any]] = (),
        actor_tool_proposals: Sequence[Mapping[str, Any]] = (),
        actor_policy_proposals: Sequence[Mapping[str, Any]] = (),
        seed: int = 0,
    ) -> HarborRSIRoundReport:
        """Execute ONE complete Harbor-native Dual-Evolution RSI round."""
        tasks: list[HarborTaskSpec] = [
            t if isinstance(t, HarborTaskSpec) else load_harbor_task(t) for t in harbor_tasks
        ]
        if not tasks:
            raise ValueError("HarborDualEvolutionRunner.run_round requires at least one Harbor task.")

        domain_ids = tuple(dict.fromkeys(t.domain_id for t in tasks))
        primary_domain = domain_ids[-1]

        # Snapshot pre-round workspace for exact white-box diff
        with tempfile.TemporaryDirectory(prefix="harbor_rsi_snap_") as snap_tmp:
            before_copy = self.harness.snapshot_copy(Path(snap_tmp) / "before")

            # 1. Solve Harbor tasks under current Verifier & WorkspaceActorHarness
            wrapper = Ours_MetronWorkspaceWrapper(
                self.harness,
                verifier_snapshot=self.verifier,
                install_default_meta_policy=False,
            )
            trajectories: list[HarborSolveTrajectory] = []
            round_residuals: list[dict[str, Any]] = [dict(r) for r in extra_physics_residuals]

            for idx, task in enumerate(tasks):
                traj = wrapper.solve_harbor_task(
                    task,
                    verifier=HybridVerifier(self.verifier),
                    solver_fn=self.solver_fn,
                    max_oracle_calls=max_oracle_calls,
                    seed=seed + idx,
                    reference_candidates=self.known_candidates,
                )
                trajectories.append(traj)
                for rec in traj.evaluated_records:
                    self.known_candidates[rec.candidate_id] = rec
                for res_item in traj.residual_samples:
                    round_residuals.append(dict(res_item))

            for cid, rec in extra_feedback_candidates.items():
                self.known_candidates[cid] = rec

            # 2. Signal 1: Human Feedback + Multi-Fidelity Residuals -> Verifier Evolution
            old_v = self.verifier
            v_res = self.verifier_evolver.evolve(
                old_v,
                new_feedback=new_human_feedback,
                prior_feedback=tuple(self.prior_feedback),
                candidates=self.known_candidates,
                physics_residuals=round_residuals,
            )
            if v_res.adopted:
                self.verifier = v_res.active_snapshot
                self.prior_feedback.extend(fb for fb in new_human_feedback if not fb.is_held_out_eval)

            # 3. Verifier-Shift / Domain-Shift Behavioral Recertification
            recert_rep = recertify_workspace_harness(
                self.harness,
                old_verifier=old_v,
                new_verifier=self.verifier,
                target_domain_id=primary_domain if len(domain_ids) == 1 else None,
                reference_candidates=self.known_candidates,
                auto_recompile_t2_policy=True,
            )

            # 4. Re-evaluate trajectory best records under active Verifier V_{t+1} & Route Signal 2
            active_hyb = HybridVerifier(self.verifier)
            post_certs: dict[str, VerifierCertificate] = {}
            all_certs: list[VerifierCertificate] = []
            for tr in trajectories:
                if tr.best_record is not None:
                    c_post = active_hyb.evaluate(tr.best_record)
                    post_certs[tr.task_id] = c_post
                    all_certs.append(c_post)
            route = route_from_certificates(all_certs)

            # 5. Signal 2: Workspace-Native `tools/` & `policies/` Evolution (OS-isolated certified!)
            installed: list[str] = []
            rejected: list[tuple[str, tuple[str, ...]]] = []

            for prop in actor_tool_proposals:
                tid = str(prop["tool_id"])
                ok_t, cert_t = self.harness.install_tool(
                    tid,
                    str(prop["source_code"]),
                    domain_id=str(prop.get("domain_id") or primary_domain),
                    kind=str(prop.get("kind") or "solver"),
                    entrypoint=str(prop.get("entrypoint") or ""),
                    verification_code=str(prop.get("verification_code") or ""),
                    verifier_digest=self.verifier.digest,
                    verifier_version=self.verifier.version_id,
                    certify=True,
                    metadata=dict(prop.get("metadata") or {}),
                )
                if ok_t:
                    installed.append(f"exec_tools:{tid}")
                else:
                    rejected.append((f"exec_tools:{tid}", cert_t.errors))

            for prop in actor_policy_proposals:
                pid = str(prop["policy_id"])
                ok_p, cert_p = self.harness.install_policy(
                    pid,
                    str(prop["source_code"]),
                    domain_id=str(prop.get("domain_id") or primary_domain),
                    kind=str(prop.get("kind") or "search_strategy"),
                    entrypoint=str(prop.get("entrypoint") or ""),
                    verification_code=str(prop.get("verification_code") or ""),
                    compiled_predicate_ids=tuple(prop.get("compiled_predicate_ids") or ()),
                    verifier_digest=self.verifier.digest,
                    verifier_version=self.verifier.version_id,
                    certify=True,
                    metadata=dict(prop.get("metadata") or {}),
                )
                if ok_p:
                    installed.append(f"exec_policy:{pid}")
                else:
                    rejected.append((f"exec_policy:{pid}", cert_p.errors))

            # Auto-compile domain feasible-projection workspace policy whenever T2 predicates exist
            for dom in domain_ids:
                dom_preds = [
                    p
                    for p in self.verifier.t2_predicates
                    if p.severity == "hard_reject" and p.op != "expr" and p.domain_id in ("*", dom)
                ]
                if not dom_preds:
                    continue
                fp_id = f"feasible_proj_{dom}"
                fp_src, fp_pids = compile_workspace_feasible_policy_source(self.verifier.t2_predicates, dom)
                prev_fp = self.harness.policies.get(fp_id)
                if prev_fp is None or prev_fp.status != "ACTIVE" or set(prev_fp.compiled_predicate_ids) != set(fp_pids):
                    ok_fp, cert_fp = self.harness.install_policy(
                        fp_id,
                        fp_src,
                        domain_id=dom,
                        kind="feasible_projection",
                        entrypoint="check_feasible",
                        compiled_predicate_ids=fp_pids,
                        verifier_digest=self.verifier.digest,
                        verifier_version=self.verifier.version_id,
                        certify=True,
                    )
                    if ok_fp:
                        installed.append(f"exec_policy:{fp_id}")
                    else:
                        rejected.append((f"exec_policy:{fp_id}", cert_fp.errors))

            if installed:
                self._safe_update_thin_mem(
                    f"r{round_index}_{primary_domain}",
                    f"R{round_index} ({self.verifier.version_id}) certified assets for {primary_domain}",
                    domain_id=primary_domain,
                    linked_asset_ids=[x.split(":", 1)[1] for x in installed[:3]],
                )

            ws_diff = diff_workspace_harnesses(before_copy, self.harness)

        # 6. Persist active verifier + round report + FrontierBlindspotSignal
        self.verifier.save_json(self.workspace_root / "verifier_active.json")
        self.harness.save()
        blindspot = _emit_harbor_blindspot_signal(round_index, trajectories, post_certs)
        (self.workspace_root / "blindspot_signal.json").write_text(
            json.dumps(blindspot.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        report = HarborRSIRoundReport(
            round_index=round_index,
            task_ids=tuple(t.task_id for t in tasks),
            domain_ids=domain_ids,
            verifier_result=v_res,
            recertification=recert_rep,
            signal_route=route,
            workspace_diff=ws_diff,
            trajectories=tuple(trajectories),
            installed_assets=tuple(installed),
            rejected_assets=tuple(rejected),
            blindspot_signal=blindspot,
            active_verifier_version=self.verifier.version_id,
            active_verifier_digest=self.verifier.digest,
            active_harness_id=self.harness.harness_id,
            active_harness_digest=self.harness.digest,
        )
        (self.workspace_root / f"round_{round_index}_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.round_reports.append(report)
        return report


__all__ = [
    "BudgetedHarborOracle",
    "HarborAgentContext",
    "HarborDualEvolutionRunner",
    "HarborRSIRoundReport",
    "HarborSolveTrajectory",
    "HarborSolverFn",
    "HarborTaskSpec",
    "WorkspaceCertificationResult",
    "default_harbor_solver",
    "harbor_report_to_candidate_record",
    "load_harbor_task",
]
