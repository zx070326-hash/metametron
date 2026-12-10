"""Layer 1 & Layer 3: Live `CodexVerifierCompiler`, `OuterHarnessOptimizer`, & `reproject_and_recertify`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import (
    InnerBranchDiffReport,
    derive_subclass_branch,
    diff_inner_branches,
)
from metron.core.codex_utils import (
    _default_codex_env,
    _resolve_codex_bin,
    eval_rank_key,
)
from metron.core.harbor import HarborTaskSpec
from metron.dualpack.casebook import PROBLEMS, Casebook
from metron.evolution.outer_templates import (
    PreVerifyResult,
    init_outer_harness_v0,
    load_router_policy_module,
    prescribe_skill_plumber_action,
    run_verse_pre_verify,
)
from metron.kernel.archive import LineageRecord, MetronArchive, TraceView
from metron.verifier.evolver import (
    VerifierEvolutionResult,
    VerifierEvolver,
    _extract_json_dict,
    _parse_deterministic_critique_rules,
)
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    CandidateRecord,
    HumanFeedback,
    VerifierCertificate,
    VerifierSnapshot,
)


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return
    for dirpath, _, filenames in os.walk(path, topdown=False):
        for fname in filenames:
            try:
                os.chmod(Path(dirpath) / fname, 0o600)
            except OSError:
                pass
        try:
            os.chmod(Path(dirpath), 0o700)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


def _copy_branch_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        _rmtree_force(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))


class CodexVerifierCompiler:
    """Signal 1 compiler wrapping `codex exec` (read-only, no shell) for `VerifierEvolver`."""

    def __init__(
        self, *, model: str = "gpt-6.2-sol", reasoning_effort: str = "medium",
        timeout_sec: float = 120.0, codex_bin: str | None = None,
        llm_fn: Callable[[str], str] | None = None, fallback_deterministic: bool = True,
    ) -> None:
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.timeout_sec = float(timeout_sec)
        self.codex_bin = _resolve_codex_bin(codex_bin)
        self.llm_fn = llm_fn
        self.fallback_deterministic = bool(fallback_deterministic)
        self.calls_made: int = 0
        self.last_raw_output: str = ""
        self.last_error: str | None = None

    def _run_codex_readonly(self, prompt: str) -> tuple[str, str | None]:
        if self.llm_fn is not None:
            try:
                return str(self.llm_fn(prompt)), None
            except Exception as exc:
                return "", f"llm_fn_error: {type(exc).__name__}: {exc}"
        env = _default_codex_env()
        with tempfile.TemporaryDirectory(prefix="metron_sig1_compile_") as tmp_s:
            out_file = Path(tmp_s) / "compiled_rules.txt"
            cmd = [
                self.codex_bin, "exec", "--skip-git-repo-check", "--ephemeral", "--trust",
                "--sandbox", "read-only", "--disable", "shell_tool", "--disable", "unified_exec",
                "-m", self.model, "-c", f'model_reasoning_effort="{self.reasoning_effort}"',
                "-o", str(out_file), prompt,
            ]
            try:
                proc = subprocess.run(
                    cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                    cwd=tmp_s, env=env, timeout=self.timeout_sec, check=False,
                )
            except subprocess.TimeoutExpired:
                return "", f"codex_verifier_compiler timed out after {self.timeout_sec:.1f}s"
            except Exception as exc:
                return "", f"codex_verifier_compiler error: {exc}"
            txt = out_file.read_text(encoding="utf-8") if (out_file.is_file() and out_file.stat().st_size > 0) else proc.stdout
            if proc.returncode != 0 and not txt.strip():
                return "", f"codex_verifier_compiler rc={proc.returncode}: {(proc.stderr or '')[:240]}"
            return txt, None

    def __call__(self, fb: HumanFeedback, candidates: Mapping[str, CandidateRecord]) -> list[dict[str, Any]]:
        if fb.extracted_rules:
            return [dict(r) for r in fb.extracted_rules]
        if fb.kind == "pairwise":
            return []
        cand_summaries = {
            cid: {
                "descriptors": candidates[cid].descriptors, "metrics": candidates[cid].metrics,
                "raw_candidate": (candidates[cid].metadata or {}).get("raw_candidate"),
                "primary_score": candidates[cid].primary_score,
            }
            for cid in fb.candidate_ids if cid in candidates
        }
        prompt = (
            "Compile sparse scientist taste feedback into a deterministic standalone Python Tier-2 checker.\n"
            f"FEEDBACK: {json.dumps(fb.to_dict(), ensure_ascii=False)}\n"
            f"REFERENCED_CANDIDATES: {json.dumps(cand_summaries, ensure_ascii=False)}\n\n"
            "Return ONLY ONE valid JSON object {\"rules\": [{...}]} containing a `t2_python` rule with keys: "
            "\"tier\": \"t2_python\", \"checker_id\", \"domain_id\", \"severity\": \"hard_reject\", "
            "\"description\", \"source_code\".\n"
            "`source_code` MUST define top-level `def check_taste(candidate: dict, report: dict) -> dict:` "
            "inspecting both `candidate` and `report.get('descriptors', {})` / `report.get('metrics', {})`, "
            "handling empty `check_taste({}, {})` safely (returning `{'passed': True, 'margin': None, "
            "'reason': 'missing_fields_skip', 'details': {}}` when fields are absent), being 100% deterministic, "
            "and returning `{'passed': bool, 'margin': float|None, 'reason': str, 'details': dict}` with stdlib/numpy only.\n"
        )
        self.calls_made += 1
        raw, err = self._run_codex_readonly(prompt)
        self.last_raw_output, self.last_error = raw, err
        if err is None and raw.strip():
            obj = _extract_json_dict(raw)
            if isinstance(obj, Mapping) and isinstance(obj.get("rules"), list):
                parsed = [dict(r) for r in obj["rules"] if isinstance(r, Mapping)]
                if parsed:
                    return parsed
        return _parse_deterministic_critique_rules(fb, candidates) if self.fallback_deterministic else []

    def evolve_and_archive(
        self, archive: MetronArchive, current_verifier: VerifierSnapshot, *,
        new_feedback: Sequence[HumanFeedback], prior_feedback: Sequence[HumanFeedback] = (),
        candidates: Mapping[str, CandidateRecord] = {}, physics_residuals: Sequence[Mapping[str, Any]] = (),
        domain_cluster: str = "*", parent_node_id: str | None = None,
    ) -> tuple[VerifierEvolutionResult, Path | None, LineageRecord | None]:
        res = VerifierEvolver(rule_compiler=self).evolve(
            current_verifier, new_feedback=new_feedback, prior_feedback=prior_feedback,
            candidates=candidates, physics_residuals=physics_residuals,
        )
        if not res.adopted:
            return res, None, None
        vdir, rec = archive.save_verifier_snapshot(
            res.active_snapshot, parent_node_id=parent_node_id, domain_cluster=domain_cluster,
            score=res.new_consistency_after, cost=float(self.calls_made), status="ACTIVE",
            summary=(
                f"Signal 1 {current_verifier.version_id}->{res.active_snapshot.version_id} "
                f"(+{len(res.diff_report.added_t2_checkers)} py checkers, +{len(res.diff_report.added_t2_predicates)} preds)"
            ),
        )
        return res, vdir, rec


def _norm_summary(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def classify_recurring_problem(
    certificate: Mapping[str, Any],
    *,
    skill_attribution: Mapping[str, Any] | None = None,
    compilable_clusters: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Classify an Inner-Harness failure/attribution into a valid SIM `Casebook` `recurring_problem`."""
    if compilable_clusters:
        return "repeated_scratch_uncompiled"
    attr = dict(skill_attribution or {})
    state = str(attr.get("state") or "")
    had_skills = bool(attr.get("skill_id") or attr.get("had_skills") or int(attr.get("available_skills", 0) or 0) > 0)
    if state == "not_triggered" and had_skills:
        return "skill_not_triggered"
    if state == "ignored" or bool(attr.get("late_falsified", False)):
        return "skill_ignored_or_late_falsified"
    verdict = str(certificate.get("verdict") or "")
    if verdict == "REJECTED_T2_TASTE":
        return "taste_constraint_violation"
    if verdict == "REJECTED_T3_PREF":
        return "multiobjective_preference_gap"
    if verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE") or not bool(certificate.get("passed", False)):
        return "physics_residual_gap"
    return "multiobjective_preference_gap"


def summarize_prior_falsified_attempts(
    casebook_path: Path,
    recurring_problem: str,
    *,
    domain_id: str = "*",
    max_items: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """Query `Casebook` by `recurring_problem` and render compact anti-repeat context (never raw JSONL)."""
    cb = Casebook(casebook_path)
    if not cb.path.is_file():
        return "", []
    failed_entries: list[dict[str, Any]] = []
    for entry in cb.by_problem(recurring_problem):
        ctx = dict(entry.get("context") or {})
        e_dom = str(ctx.get("domain_id") or "*")
        if domain_id not in ("", "*") and e_dom not in ("", "*") and e_dom != domain_id:
            continue
        failed_outs = [o for o in (entry.get("outcomes") or ()) if o.get("verdict") in ("falsified", "not_met", "infra_failed")]
        if not failed_outs:
            continue
        last_out = failed_outs[-1]
        failed_entries.append({
            "id": str(entry.get("id") or ""),
            "change": str(entry.get("change") or ""),
            "diff_fingerprint": str(ctx.get("diff_fingerprint") or ""),
            "semantic_digest": str(ctx.get("semantic_digest") or ""),
            "surgery_action": str(ctx.get("surgery_action") or ""),
            "verdict": str(last_out.get("verdict") or "falsified"),
            "note": str(last_out.get("note") or "")[:160],
        })
    if not failed_entries:
        return "", []
    recent = failed_entries[-max(1, int(max_items)):]
    desc = PROBLEMS.get(recurring_problem, recurring_problem)
    lines = [
        "## Prior Falsified Attempts (Do Not Repeat)",
        f"Recurring problem: `{recurring_problem}` — {desc}",
        *(
            f"- [{it['id']}] FAILED (`{it['verdict']}`): `{it['change']}`"
            + (f" — {it['note']}" if it["note"] else "")
            for it in recent
        ),
    ]
    return "\n".join(lines)[:900], failed_entries


def _snapshot_tree_bytes(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    if not root.is_dir():
        return snap
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or any(p in ("__pycache__", ".pytest_cache") for p in fp.relative_to(root).parts) or fp.suffix == ".pyc":
            continue
        snap[fp.relative_to(root).as_posix()] = fp.read_bytes()
    return snap


def _compute_edit_delta_fingerprint(baseline: Mapping[str, bytes], current: Mapping[str, bytes]) -> tuple[str, list[str]]:
    changed: list[str] = []
    h = hashlib.sha256()
    for rel in sorted(set(baseline) | set(current)):
        b_old, b_new = baseline.get(rel), current.get(rel)
        if b_old == b_new:
            continue
        changed.append(rel)
        h.update(rel.encode("utf-8"))
        h.update(b"\x00" + (b_new if b_new is not None else b"<DELETED>") + b"\x00")
    return ("noop" if not changed else h.hexdigest()[:24]), changed


@dataclass(frozen=True)
class OuterProposalResult:
    """Outcome of one Signal 2 Outer-Harness proposal + VERSE pre-verification cycle."""

    sub_branch_id: str
    parent_branch_id: str
    branch_dir: str | None
    pre_verified: bool
    repair_attempts: int
    pre_verify: PreVerifyResult
    route_action: dict[str, Any]
    diff_report: InnerBranchDiffReport | None = None
    outer_wall_sec: float = 0.0
    outer_last_message: str = ""
    error: str | None = None
    caught_errors: tuple[str, ...] = ()
    recurring_problem: str = "physics_residual_gap"
    change_summary: str = ""
    diff_fingerprint: str = ""
    domain_id: str = "*"
    prior_falsified_count: int = 0
    blocked_by_casebook: bool = False
    skill_prescription: dict[str, Any] = field(default_factory=dict)
    semantic_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_branch_id": self.sub_branch_id, "parent_branch_id": self.parent_branch_id,
            "branch_dir": self.branch_dir, "pre_verified": self.pre_verified,
            "repair_attempts": self.repair_attempts, "pre_verify": self.pre_verify.to_dict(),
            "route_action": self.route_action,
            "diff_report": self.diff_report.to_dict() if self.diff_report else None,
            "outer_wall_sec": round(self.outer_wall_sec, 2),
            "outer_last_message": self.outer_last_message[:1500], "error": self.error,
            "caught_errors": list(self.caught_errors),
            "recurring_problem": self.recurring_problem,
            "change_summary": self.change_summary,
            "diff_fingerprint": self.diff_fingerprint,
            "semantic_digest": self.semantic_digest,
            "domain_id": self.domain_id,
            "prior_falsified_count": self.prior_falsified_count,
            "blocked_by_casebook": self.blocked_by_casebook,
            "skill_prescription": dict(self.skill_prescription),
        }


ProposerFn = Callable[[Path, Path, Mapping[str, Any]], str | None]


class OuterHarnessOptimizer:
    """Layer 3 Outer-Harness (`outer_v*/`) driving code-level OO Inner-Harness evolution."""

    def __init__(
        self, archive: MetronArchive, *, outer_id: str = "outer_v0", model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high", timeout_sec: float = 420.0, max_repair_attempts: int = 1,
        codex_bin: str | None = None, proposer_fn: ProposerFn | None = None,
    ) -> None:
        self.archive = archive
        self.outer_id = str(outer_id)
        self.outer_dir = (
            init_outer_harness_v0(archive) if self.outer_id == "outer_v0"
            else (archive.outer_harnesses_dir / self.outer_id)
        )
        self.model, self.reasoning_effort = str(model), str(reasoning_effort)
        self.timeout_sec = float(timeout_sec)
        self.max_repair_attempts = max(0, int(max_repair_attempts))
        self.codex_bin = _resolve_codex_bin(codex_bin)
        self.proposer_fn = proposer_fn

    def _run_codex_outer_edit(self, stage_dir: Path, prompt: str) -> tuple[str, float, str | None]:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="metron_outer_out_") as out_s:
            out_msg = Path(out_s) / "outer_last_message.txt"
            cmd = [
                self.codex_bin, "exec", "--approve-for-me", "--skip-git-repo-check", "--ephemeral", "--trust",
                "-m", self.model, "-c", f'model_reasoning_effort="{self.reasoning_effort}"',
                "-C", str(stage_dir.resolve()), "--json", "-o", str(out_msg), prompt,
            ]
            env = _default_codex_env()
            for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
            ):
                env.setdefault(k, "2")
            repo_src = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["METRON_INNER_HARNESSES_DIR"] = str(self.archive.inner_harnesses_dir.resolve())
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []
            turn_done = threading.Event()
            try:
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, bufsize=1, env=env,
                )
            except Exception as exc:
                return "", round(time.monotonic() - t0, 2), f"codex_outer_launch_error: {exc}"

            def _drain(stream: Any, buf: list[str], watch: bool) -> None:
                for line in stream:
                    buf.append(line)
                    if watch and '"turn.completed"' in line:
                        try:
                            if json.loads(line.strip()).get("type") == "turn.completed":
                                turn_done.set()
                        except json.JSONDecodeError:
                            pass

            to = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines, True), daemon=True)
            te = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines, False), daemon=True)
            to.start()
            te.start()
            deadline = t0 + max(30.0, self.timeout_sec)
            timed_out = False
            while proc.poll() is None:
                if turn_done.is_set() or time.monotonic() >= deadline:
                    timed_out = not turn_done.is_set()
                    try:
                        proc.wait(timeout=8.0 if turn_done.is_set() else 0.1)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    break
                time.sleep(0.25)
            to.join(timeout=3.0)
            te.join(timeout=3.0)
            msg = out_msg.read_text(encoding="utf-8") if out_msg.is_file() else ""
            err = f"outer_codex_timeout({self.timeout_sec:.0f}s)" if timed_out else (
                f"outer_codex_rc={proc.returncode}: {''.join(stderr_lines)[-240:]}"
                if (proc.returncode not in (0, None) and not msg.strip()) else None
            )
            return msg, round(time.monotonic() - t0, 2), err

    def _build_outer_prompt(
        self, *, route_action: Mapping[str, Any], certificate: Mapping[str, Any],
        verifier_snapshot: VerifierSnapshot | None, task_spec: HarborTaskSpec,
        repair_errors: Sequence[str] = (), recurring_problem: str = "physics_residual_gap",
        prior_falsified_md: str = "", skill_attribution: Mapping[str, Any] | None = None,
        skill_prescription: Mapping[str, Any] | None = None,
        compilable_clusters: Sequence[Mapping[str, Any]] = (),
        single_task_episode: bool = True,
        batch_cluster_brief: str = "",
        phase_attribution: Mapping[str, Any] | None = None,
        crossover_md: str = "",
        heterogeneity_directive: str = "",
    ) -> str:
        parts = [
            (self.outer_dir / "diagnose_prompt.md").read_text(encoding="utf-8").strip(),
            (self.outer_dir / "propose_prompt.md").read_text(encoding="utf-8").strip(),
            (
                "## Workspace Directory Map\n"
                f"- **Python Interpreter (with numpy/scipy/metron)**: `{sys.executable}`\n"
                "- `candidate/` (WRITABLE): derived OO subclass (`harness.py`, `skills/`, `tools/*.py`, `policies/*.py`, `thin_mem.md`, `meta.json`).\n"
                "- `readonly_trace/` (READ-ONLY): raw trace (`certificate.json`, `mcp_ledger.jsonl`, `trajectory.jsonl`, `workspace_snapshot/`).\n"
                "- `parent_branch/` (READ-ONLY): parent Inner-Harness.\n"
                "- `task_public/` (READ-ONLY): public `instruction.md` and `candidate_schema.json`."
            ),
            (
                f"## Active Signal 2 Route & Certificate\n"
                f"- Domain: `{task_spec.domain_id}` (track: `{task_spec.track}`, recurring_problem: `{recurring_problem}`)\n"
                f"- Router action: `{json.dumps(dict(route_action), ensure_ascii=False)}`\n"
                f"- Certificate: `{json.dumps(dict(certificate), ensure_ascii=False)}`"
                + ("\n- Guardrail: Single-task episode — NEVER create or rewrite global `candidate/prompt.md`!" if single_task_episode else "")
            ),
        ]
        if batch_cluster_brief.strip():
            parts.append(batch_cluster_brief.strip())
        if crossover_md.strip():
            parts.append(crossover_md.strip())
        if heterogeneity_directive.strip():
            parts.append(heterogeneity_directive.strip())
        if phase_attribution:
            parts.append(
                "## Solve-Graph Phase Bottleneck Attribution\n"
                f"- Phase diagnostics: `{json.dumps(dict(phase_attribution), ensure_ascii=False)}`\n"
                "- You may refine `candidate/policies/solve_graph.json` or `candidate/policies/solve_graph.py` within TCB DAG & share limits."
            )
        if skill_attribution or compilable_clusters or skill_prescription:
            sp_lines = [f"- Prescription: `{json.dumps(dict(skill_prescription or {}), ensure_ascii=False)}`"]
            if skill_attribution:
                sp_lines.append(f"- SkillPlumber 4-state attribution: `{json.dumps(dict(skill_attribution), ensure_ascii=False)}`")
            if compilable_clusters:
                sanitized_clusters = [
                    {
                        "fingerprint": c.get("fingerprint"),
                        "suggested_tool_name": c.get("suggested_tool_name"),
                        "function_names": list(c.get("function_names") or ())[:4],
                        "occurrence_count": c.get("occurrence_count"),
                        "arity": c.get("arity"),
                        "representative_source": str(c.get("representative_source") or "")[:600],
                    }
                    for c in list(compilable_clusters)[:4]
                ]
                sp_lines.append(f"- Compilable AST scratch clusters: `{json.dumps(sanitized_clusters, ensure_ascii=False)}`")
            parts.append("## SkillPlumber Attribution & Tool Compilation Directive\n" + "\n".join(sp_lines))
        if prior_falsified_md:
            parts.append(prior_falsified_md)
        if verifier_snapshot is not None:
            t2_lines = [
                *(f"- [T2 pred `{p.predicate_id}`]: {p.description} ({p.field} {p.op} {p.value})" for p in verifier_snapshot.t2_predicates),
                *(f"- [T2 py `{c.checker_id}`]: {c.description}" for c in verifier_snapshot.t2_executable_checkers),
            ]
            if t2_lines:
                parts.append("## Active Verifier T2 Scientist Taste Criteria\n" + "\n".join(t2_lines))
        if repair_errors:
            parts.append("## VERSE PRE-VERIFY REPAIR REQUIRED\nFix ALL errors in `candidate/`:\n" + "\n".join(f"- {e}" for e in repair_errors))
        return "\n\n".join(parts) + "\n"

    def propose_and_preverify(
        self, *, parent_branch_id: str, sub_branch_id: str, trace_view: TraceView,
        certificate: VerifierCertificate | Mapping[str, Any], task_spec: HarborTaskSpec,
        aligned_verifier_digest: str, verifier_snapshot: VerifierSnapshot | None = None,
        skill_attribution: Mapping[str, Any] | None = None,
        compilable_clusters: Sequence[Mapping[str, Any]] = (),
        single_task_episode: bool = True,
        batch_cluster_brief: str = "",
        phase_attribution: Mapping[str, Any] | None = None,
        crossover_plan: Any | None = None,
        heterogeneity_directive: str = "",
    ) -> OuterProposalResult:
        """Diagnose raw trace, consult SIM `Casebook`, edit derived OO subclass, and gate with VERSE at 0 Oracle cost."""
        router_mod = load_router_policy_module(self.outer_dir)
        cert_dict = certificate.to_dict() if hasattr(certificate, "to_dict") else dict(certificate)
        archived_cert = trace_view.read_certificate()
        for pacing_k in ("calls_used", "max_calls", "wall_sec", "timed_out"):
            if pacing_k not in cert_dict and pacing_k in archived_cert:
                cert_dict[pacing_k] = archived_cert[pacing_k]
        from metron.evolution.casebook_router import CasebookBanditRouter, compute_semantic_patch_signature

        route_action = router_mod.route_certificate_action(cert_dict)
        plumber_fn = getattr(router_mod, "prescribe_skill_plumber_action", prescribe_skill_plumber_action)
        raw_prescription = dict(plumber_fn(skill_attribution, compilable_clusters))
        recurring_problem = classify_recurring_problem(
            cert_dict, skill_attribution=skill_attribution, compilable_clusters=compilable_clusters
        )
        skill_prescription = CasebookBanditRouter(self.archive.casebook_path).recommend_surgery(
            recurring_problem, raw_prescription, domain_id=task_spec.domain_id, certificate=cert_dict
        )
        prior_md, failed_entries = summarize_prior_falsified_attempts(
            self.archive.casebook_path, recurring_problem, domain_id=task_spec.domain_id
        )
        max_thin = int(getattr(router_mod, "MAX_THIN_MEM_CHARS", 1200))
        parent_dir = (self.archive.inner_harnesses_dir / parent_branch_id).resolve()
        schema_keys = sorted((task_spec.candidate_schema.get("properties") or {}).keys()) if isinstance(task_spec.candidate_schema, Mapping) else []
        cov_tags = list(dict.fromkeys([task_spec.domain_id, task_spec.track, *(task_spec.metadata.get("tags") or ())]))

        stage_root = Path(tempfile.mkdtemp(prefix=f"metron_outer_stage_{sub_branch_id}_"))
        total_wall, last_msg, outer_err, repairs = 0.0, "", None, 0
        pre_res = PreVerifyResult(False, ("not_executed",))
        diff_fp, sem_digest, change_summary, blocked_by_cb = "noop", "noop", "", False
        try:
            cand_dir = stage_root / "candidate"
            derive_subclass_branch(
                self.archive, parent_branch_id, sub_branch_id, domain_cluster=task_spec.domain_id,
                aligned_verifier_digest=aligned_verifier_digest, target_dir=cand_dir,
                coverage_tags=cov_tags, schema_keys=schema_keys, track=task_spec.track, record_in_lineage=False,
            )
            (cand_dir / "skills").mkdir(parents=True, exist_ok=True)
            baseline_snap = _snapshot_tree_bytes(cand_dir)
            ro_trace = trace_view.stage_readonly_copy(stage_root / "readonly_trace", chmod_readonly=True)
            _copy_branch_clean(parent_dir, stage_root / "parent_branch")
            crossover_md = ""
            crossover_ctx: dict[str, Any] = {}
            if crossover_plan is not None:
                from metron.evolution.crossover import build_crossover_prompt_context, stage_crossover_parents

                stage_crossover_parents(self.archive, crossover_plan, stage_root)
                crossover_ctx = build_crossover_prompt_context(self.archive, crossover_plan)
                crossover_md = str(crossover_ctx.get("prompt_markdown") or "")
            pub_dir = stage_root / "task_public"
            pub_dir.mkdir(parents=True, exist_ok=True)
            (pub_dir / "instruction.md").write_text(task_spec.instruction_md, encoding="utf-8")
            (pub_dir / "candidate_schema.json").write_text(
                json.dumps(task_spec.candidate_schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            caught_errs: list[str] = []
            for attempt in range(self.max_repair_attempts + 1):
                repair_errs = () if attempt == 0 else pre_res.errors
                if attempt > 0:
                    repairs += 1
                prompt = self._build_outer_prompt(
                    route_action=route_action, certificate=cert_dict,
                    verifier_snapshot=verifier_snapshot, task_spec=task_spec, repair_errors=repair_errs,
                    recurring_problem=recurring_problem, prior_falsified_md=prior_md,
                    skill_attribution=skill_attribution, skill_prescription=skill_prescription,
                    compilable_clusters=compilable_clusters, single_task_episode=single_task_episode,
                    batch_cluster_brief=batch_cluster_brief, phase_attribution=phase_attribution,
                    crossover_md=crossover_md, heterogeneity_directive=heterogeneity_directive,
                )
                if self.proposer_fn is not None:
                    t0 = time.monotonic()
                    last_msg = str(self.proposer_fn(cand_dir, ro_trace, {
                        "attempt": attempt, "repair_errors": list(repair_errs), "route_action": route_action,
                        "certificate": cert_dict, "task_spec": task_spec, "prompt": prompt,
                        "parent_dir": stage_root / "parent_branch", "verifier_snapshot": verifier_snapshot,
                        "recurring_problem": recurring_problem, "prior_falsified_attempts": list(failed_entries),
                        "prior_falsified_md": prior_md, "skill_attribution": dict(skill_attribution or {}),
                        "skill_prescription": skill_prescription, "compilable_clusters": [dict(c) for c in compilable_clusters],
                        "single_task_episode": single_task_episode,
                        "batch_cluster_brief": batch_cluster_brief,
                        "phase_attribution": dict(phase_attribution or {}),
                        "crossover_context": crossover_ctx,
                        "heterogeneity_directive": heterogeneity_directive,
                    }) or "")
                    total_wall += time.monotonic() - t0
                else:
                    msg, dt, err = self._run_codex_outer_edit(stage_root, prompt)
                    last_msg, total_wall, outer_err = msg, total_wall + dt, err

                cur_snap = _snapshot_tree_bytes(cand_dir)
                diff_fp, changed_files = _compute_edit_delta_fingerprint(baseline_snap, cur_snap)
                sem_sig = compute_semantic_patch_signature(baseline_snap, cur_snap)
                sem_digest = sem_sig.semantic_digest
                first_line = last_msg.strip().splitlines()[0][:240] if last_msg.strip() else ""
                change_summary = first_line or (f"edit:{','.join(changed_files[:6])}" if changed_files else "noop_edit")

                gate_errs: list[str] = []
                blocked_by_cb = False
                if single_task_episode and "prompt.md" in changed_files:
                    gate_errs.append(
                        "single_task_global_prompt_rewrite_forbidden: never rewrite global prompt.md on single-task noise; edit skills/, tools/, or policies/"
                    )
                norm_cur = _norm_summary(first_line)
                for fe in failed_entries:
                    same_fp = diff_fp != "noop" and bool(fe["diff_fingerprint"]) and diff_fp == fe["diff_fingerprint"]
                    same_sem = sem_digest != "noop" and bool(fe.get("semantic_digest")) and sem_digest == fe["semantic_digest"]
                    same_msg = bool(norm_cur) and bool(_norm_summary(fe["change"])) and norm_cur == _norm_summary(fe["change"])
                    if same_fp or same_sem or same_msg:
                        blocked_by_cb = True
                        gate_errs.append(
                            f"casebook_duplicate_failed_attempt: matches prior failed [{fe['id']}] under `{recurring_problem}` ({fe['change']})"
                        )
                        break

                verse_res = run_verse_pre_verify(
                    self.outer_dir, candidate_dir=cand_dir, parent_dir=parent_dir, trace_dir=ro_trace,
                    inner_root=self.archive.inner_harnesses_dir, max_thin_mem_chars=max_thin,
                )
                if gate_errs:
                    pre_res = PreVerifyResult(
                        False, (*gate_errs, *verse_res.errors), verse_res.checks, verse_res.replay_summary, verse_res.wall_sec
                    )
                else:
                    pre_res = verse_res
                if pre_res.passed:
                    break
                caught_errs.extend(pre_res.errors)

            if pre_res.passed:
                dest_dir = self.archive.inner_harnesses_dir / sub_branch_id
                _copy_branch_clean(cand_dir, dest_dir)
                mp = dest_dir / "meta.json"
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta.update({
                    "branch_id": sub_branch_id, "parent_id": parent_branch_id,
                    "domain_cluster": task_spec.domain_id, "aligned_verifier_digest": aligned_verifier_digest,
                    "status": "CANDIDATE",
                })
                mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                diff_rep = diff_inner_branches(parent_dir, dest_dir)
                self.archive.record_lineage(LineageRecord(
                    node_id=sub_branch_id, parent_id=parent_branch_id, kind="inner_harness",
                    domain_cluster=task_spec.domain_id, aligned_verifier_digest=aligned_verifier_digest,
                    score=None, cost=0.0, status="CANDIDATE",
                    summary=f"VERSE passed `{sub_branch_id}` (+{len(diff_rep.added_tools)} tools, +{len(diff_rep.added_policies)} policies, repairs={repairs})",
                    path=self.archive.rel_path(dest_dir),
                ))
                return OuterProposalResult(
                    sub_branch_id, parent_branch_id, str(dest_dir), True, repairs, pre_res,
                    dict(route_action), diff_rep, total_wall, last_msg, outer_err, tuple(caught_errs),
                    recurring_problem=recurring_problem, change_summary=change_summary,
                    diff_fingerprint=diff_fp, domain_id=task_spec.domain_id,
                    prior_falsified_count=len(failed_entries), blocked_by_casebook=False,
                    skill_prescription=skill_prescription, semantic_digest=sem_digest,
                )

            self.archive.record_lineage(LineageRecord(
                node_id=sub_branch_id, parent_id=parent_branch_id, kind="inner_harness",
                domain_cluster=task_spec.domain_id, aligned_verifier_digest=aligned_verifier_digest,
                score=None, cost=0.0, status="REJECTED",
                summary=f"VERSE rejected at 0 Oracle calls: {'; '.join(pre_res.errors[:2])}", path="",
            ))
            return OuterProposalResult(
                sub_branch_id, parent_branch_id, None, False, repairs, pre_res,
                dict(route_action), None, total_wall, last_msg, outer_err or "; ".join(pre_res.errors),
                tuple(caught_errs), recurring_problem=recurring_problem, change_summary=change_summary,
                diff_fingerprint=diff_fp, domain_id=task_spec.domain_id,
                prior_falsified_count=len(failed_entries), blocked_by_casebook=blocked_by_cb,
                skill_prescription=skill_prescription, semantic_digest=sem_digest,
            )
        finally:
            _rmtree_force(stage_root)

    def record_casebook_evaluation(
        self,
        proposal: OuterProposalResult,
        *,
        adopted_trunk: bool,
        admitted_incubating: bool = False,
        ratchet_reason: str = "",
        delta_margin: float | None = None,
        delta_score: float | None = None,
        run_id: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Append validated `change` + `outcome` records to `Casebook(archive.casebook_path)`."""
        cb = Casebook(self.archive.casebook_path)
        prob = proposal.recurring_problem if proposal.recurring_problem in PROBLEMS else "physics_residual_gap"
        files = list(proposal.diff_report.file_diffs.keys()) if proposal.diff_report else []
        ch = cb.append({
            "kind": "change",
            "recurring_problem": prob,
            "symptom": f"domain={proposal.domain_id}, prescription={proposal.skill_prescription.get('action', 'diagnose')}",
            "change": proposal.change_summary or f"branch:{proposal.sub_branch_id}",
            "motivation": str(proposal.skill_prescription.get("reason") or proposal.route_action.get("reason") or "Outer causal repair"),
            "sources": [{"ref": f"trace:{run_id or proposal.sub_branch_id}", "evidence": "A"}],
            "expected": {"predictions": ["paired_counterfactual_ratchet"], "gain": "strict_trunk_or_stepping_stone"},
            "context": {
                "sub_branch_id": proposal.sub_branch_id,
                "parent_branch_id": proposal.parent_branch_id,
                "domain_id": proposal.domain_id,
                "diff_fingerprint": proposal.diff_fingerprint,
                "semantic_digest": proposal.semantic_digest,
                "surgery_action": str(proposal.skill_prescription.get("action") or ""),
                "files": files,
            },
            "infra": False,
        })
        if proposal.blocked_by_casebook:
            verdict = "withdrawn"
        elif adopted_trunk:
            verdict = "pass"
        elif admitted_incubating:
            verdict = "indeterminate"
        else:
            verdict = "falsified"
        out = cb.append({
            "kind": "outcome",
            "change_id": ch["id"],
            "prediction": "paired_counterfactual_ratchet",
            "verdict": verdict,
            "value": {
                "adopted_trunk": bool(adopted_trunk),
                "admitted_incubating": bool(admitted_incubating),
                "delta_margin": delta_margin,
                "delta_score": delta_score,
            },
            "run": run_id or proposal.sub_branch_id,
            "note": (ratchet_reason or proposal.error or "")[:240],
        })
        return ch, out


@dataclass(frozen=True)
class ArchiveRecertificationReport:
    """Result of MetaDecomp historical trace reprojection & branch recertification on `V_t -> V_{t+1}`."""

    old_verifier_version: str
    new_verifier_version: str
    old_verifier_digest: str
    new_verifier_digest: str
    reprojected_traces: int
    verdict_flipped_traces: tuple[str, ...]
    staled_branches: tuple[str, ...]
    preserved_branches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _record_from_trace_best(tv: TraceView) -> CandidateRecord | None:
    evals = [r for r in tv.read_mcp_ledger() if r.get("event") == "eval"]
    if not evals:
        return None
    dom = str(tv.read_certificate().get("domain_id") or "*")
    best = max(evals, key=lambda e: eval_rank_key(e.get("result") or {}))
    cand, res = dict(best.get("candidate") or {}), dict(best.get("result") or {})
    mets = {str(k): float(v) for k, v in (res.get("metrics") or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return CandidateRecord(
        candidate_id=f"trace_{tv.run_id}_{tv.task_id}", task_id=tv.task_id, domain_id=dom,
        descriptors=dict(res.get("descriptors") or {}), metrics=mets, primary_score=float(res.get("primary_score") or 0.0),
        physics_faults=() if res.get("passed") else ({"code": "TRACE_PHYSICS_FAIL", "reasons": res.get("violations", [])},),
        oracle_fidelity_tier="reference", perturbed_feasible=bool(res.get("passed", False)),
        metadata={"raw_candidate": cand, "harbor_report": res},
    )


def reproject_and_recertify(
    archive: MetronArchive, old_verifier: VerifierSnapshot, new_verifier: VerifierSnapshot, *,
    historical_candidates: Mapping[str, CandidateRecord] = {},
) -> ArchiveRecertificationReport:
    """MetaDecomp historical trace reprojection + recertification marking stale branches `STALE`."""
    old_hyb, new_hyb = HybridVerifier(old_verifier), HybridVerifier(new_verifier)
    flipped: list[str] = []
    reproj = 0
    for tv in archive.list_traces():
        rec = _record_from_trace_best(tv)
        if rec is None:
            continue
        c_old, c_new = old_hyb.evaluate(rec), new_hyb.evaluate(rec)
        reproj += 1
        (tv.trace_dir / f"reprojected_certificate_{new_verifier.version_id}.json").write_text(
            json.dumps({
                "old_verdict": c_old.verdict, "new_verdict": c_new.verdict,
                "verdict_flipped": c_old.verdict != c_new.verdict, "certificate": c_new.to_dict(),
            }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        if c_old.verdict != c_new.verdict:
            flipped.append(f"{tv.run_id}/{tv.task_id}")
    for cid, rec in historical_candidates.items():
        reproj += 1
        if old_hyb.evaluate(rec).verdict != new_hyb.evaluate(rec).verdict:
            flipped.append(f"cand/{cid}")

    staled, preserved = [], []
    changed = old_verifier.digest != new_verifier.digest
    for bdir in sorted(p for p in archive.inner_harnesses_dir.iterdir() if p.is_dir()):
        bid = bdir.name
        if bid == "base_v0" or not (bdir / "meta.json").is_file():
            continue
        mp = bdir / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        b_dig = str(meta.get("aligned_verifier_digest") or "")
        if changed and b_dig != new_verifier.digest:
            meta["status"] = "STALE"
            meta["stale_reason"] = f"verifier_shift({old_verifier.version_id}->{new_verifier.version_id})"
            mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            archive.record_lineage(LineageRecord(
                node_id=bid, parent_id=meta.get("parent_id"), kind="inner_harness",
                domain_cluster=str(meta.get("domain_cluster") or "*"), aligned_verifier_digest=b_dig,
                score=None, cost=0.0, status="STALE",
                summary=f"Marked STALE by recertification on {old_verifier.version_id}->{new_verifier.version_id}",
                path=archive.rel_path(bdir),
            ))
            staled.append(bid)
        else:
            preserved.append(bid)
    return ArchiveRecertificationReport(
        old_verifier.version_id, new_verifier.version_id, old_verifier.digest, new_verifier.digest,
        reproj, tuple(sorted(flipped)), tuple(sorted(staled)), tuple(sorted(preserved)),
    )
