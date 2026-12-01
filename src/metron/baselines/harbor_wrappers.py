"""Domain-Agnostic Harbor v1.0 Agent Wrappers for Fair Academic Comparison (`metron.baselines.harbor_wrappers`).

Loads ANY standard Harbor v1.0 task directory (`task.toml`, `instruction.md`,
`environment/`, `tests/verify_candidate.py`) and wraps any pluggable Coding Agent
or solver callable under a strict `max_oracle_calls` budget across 5 canonical arms:

  - `B0_BareHarborAgent`:          No persistent memory, tools, or policies (cold floor)
  - `B1_TextMemoryWrapper`:        Reflexion/ExpeL unbounded reflection prose in prompt
  - `B2_UncertifiedSkillWrapper`:  Voyager/AWM uncertified code snippets, no recertification
  - `B3_UnverifiedToolWrapper`:    CREATOR/ToolMaker self-written tools without Verifier certification
  - `Ours_MetronWorkspaceWrapper`: 3-substrate `WorkspaceActorHarness` + T1/T2/T3 `HybridVerifier`
                                   + OS-isolated Behavioral & Cross-Domain Recertification
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Callable, Mapping, Sequence

from metron.actor.workspace_harness import (
    WorkspaceActorHarness,
    WorkspaceAssetRecord,
    WorkspaceRecertificationReport,
    build_active_budget_allocator_source,
    recertify_workspace_harness,
)
from metron.core.digest import content_digest
from metron.verifier.fidelity_router import (
    FidelityRouterStats,
    HarborFidelityRouter,
    extract_report_margin,
    extract_report_score,
)
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, VerifierCertificate, VerifierSnapshot


@dataclass(frozen=True)
class HarborTaskSpec:
    """Domain-agnostic parsed metadata and paths for any Harbor v1.0 task directory."""

    task_dir: Path
    task_id: str
    domain_id: str
    track: str
    difficulty_tier: str
    instruction_md: str
    candidate_schema: dict[str, Any]
    environment_dir: Path
    verify_script: Path
    test_sh: Path | None
    low_fidelity_script: Path | None
    public_materials_path: Path | None
    verifier_timeout_sec: float = 60.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_dir": str(self.task_dir),
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "track": self.track,
            "difficulty_tier": self.difficulty_tier,
            "has_low_fidelity_baseline": self.low_fidelity_script is not None,
            "has_public_materials": self.public_materials_path is not None,
            "verifier_timeout_sec": self.verifier_timeout_sec,
            "metadata": dict(self.metadata),
        }


def load_harbor_task(task_dir: str | Path) -> HarborTaskSpec:
    """Load ANY Harbor v1.0 task directory (`task.toml`, `instruction.md`, `environment/`, `tests/`)."""
    root = Path(task_dir).resolve()
    toml_path = root / "task.toml"
    inst_path = root / "instruction.md"
    env_dir = root / "environment"
    schema_path = env_dir / "candidate_schema.json"
    verify_py = root / "tests" / "verify_candidate.py"
    test_sh = root / "tests" / "test.sh"

    for req in (toml_path, inst_path, schema_path, verify_py):
        if not req.is_file():
            raise FileNotFoundError(f"Harbor task missing required file: {req}")

    toml_data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    meta = dict(toml_data.get("metadata") or {})
    ver_cfg = dict(toml_data.get("verifier") or {})

    task_id = str(meta.get("task_id") or root.name)
    domain_id = str(
        meta.get("subdomain") or meta.get("domain_id") or meta.get("category") or "general"
    )
    lf_script = env_dir / "low_fidelity_baseline.py"
    pub_mats = env_dir / "public_materials.json"
    default_track = "whitebox_multifidelity" if lf_script.is_file() else "blackbox_discovery"
    track = str(meta.get("track") or default_track)

    return HarborTaskSpec(
        task_dir=root,
        task_id=task_id,
        domain_id=domain_id,
        track=track,
        difficulty_tier=str(meta.get("difficulty_tier") or "unknown"),
        instruction_md=inst_path.read_text(encoding="utf-8"),
        candidate_schema=json.loads(schema_path.read_text(encoding="utf-8")),
        environment_dir=env_dir,
        verify_script=verify_py,
        test_sh=test_sh if test_sh.is_file() else None,
        low_fidelity_script=lf_script if lf_script.is_file() else None,
        public_materials_path=pub_mats if pub_mats.is_file() else None,
        verifier_timeout_sec=float(ver_cfg.get("timeout_sec", 60.0)),
        metadata=meta,
    )


class BudgetedHarborOracle:
    """Strict budget-enforcing Harbor v1.0 exact oracle runner (`tests/verify_candidate.py`)."""

    def __init__(
        self,
        task: HarborTaskSpec,
        *,
        max_oracle_calls: int = 10,
        python_bin: str | None = None,
    ) -> None:
        self.task = task
        self.max_oracle_calls = max(1, int(max_oracle_calls))
        self.python_bin = python_bin or sys.executable
        self.calls_used: int = 0
        self.history: list[dict[str, Any]] = []
        self.best_candidate: dict[str, Any] | None = None
        self.best_report: dict[str, Any] | None = None

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_oracle_calls - self.calls_used)

    def _score_rank_key(self, report: Mapping[str, Any]) -> tuple[int, float, float]:
        passed = 1 if bool(report.get("passed", False)) else 0
        ps = extract_report_score(report)
        mm = extract_report_margin(report)
        return (
            passed,
            ps if ps is not None else -1e9,
            mm if mm is not None else -1e9,
        )

    def evaluate(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate ONE candidate via Harbor's `tests/verify_candidate.py` inside a clean tempdir."""
        if self.calls_used >= self.max_oracle_calls:
            return {
                "error": "BUDGET_EXHAUSTED",
                "task_id": self.task.task_id,
                "passed": False,
                "reward": 0.0,
                "calls_used": self.calls_used,
                "calls_remaining": 0,
                "reasons": [f"Hard oracle call budget ({self.max_oracle_calls}) exhausted."],
            }

        self.calls_used += 1
        cand_dict = dict(candidate)
        with tempfile.TemporaryDirectory(prefix="harbor_eval_") as tmp_s:
            tmp = Path(tmp_s)
            app_dir = tmp / "app"
            log_dir = tmp / "logs" / "verifier"
            app_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            if self.task.public_materials_path and self.task.public_materials_path.is_file():
                shutil.copy2(self.task.public_materials_path, app_dir / "public_materials.json")
            (app_dir / "candidate.json").write_text(
                json.dumps(cand_dict, ensure_ascii=False), encoding="utf-8"
            )
            env = {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "HARBOR_APP_DIR": str(app_dir),
                "HARBOR_VERIFIER_LOG_DIR": str(log_dir),
            }
            if "PATH" in os.environ:
                env["PATH"] = os.environ["PATH"]

            try:
                proc = subprocess.run(
                    [
                        self.python_bin,
                        str(self.task.verify_script),
                        "--app-dir",
                        str(app_dir),
                        "--log-dir",
                        str(log_dir),
                    ],
                    capture_output=True,
                    text=True,
                    cwd=str(app_dir),
                    env=env,
                    timeout=max(1.0, float(self.task.verifier_timeout_sec)),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                rep: dict[str, Any] = {
                    "task_id": self.task.task_id,
                    "passed": False,
                    "reward": 0.0,
                    "primary_score": None,
                    "min_margin": None,
                    "metrics": {},
                    "margins": {},
                    "descriptors": {},
                    "reasons": [f"Harbor verifier timed out after {self.task.verifier_timeout_sec:.1f}s"],
                }
            else:
                reward_json = log_dir / "reward.json"
                if proc.returncode == 0 and reward_json.is_file():
                    rep = json.loads(reward_json.read_text(encoding="utf-8"))
                else:
                    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:240]
                    rep = {
                        "task_id": self.task.task_id,
                        "passed": False,
                        "reward": 0.0,
                        "primary_score": None,
                        "min_margin": None,
                        "metrics": {},
                        "margins": {},
                        "descriptors": {},
                        "reasons": [f"Harbor verifier failed: {err}"],
                    }

        self.history.append({"call_index": self.calls_used, "candidate": cand_dict, "report": rep})
        if self.best_report is None or self._score_rank_key(rep) > self._score_rank_key(self.best_report):
            self.best_candidate = cand_dict
            self.best_report = dict(rep)
        return rep


def harbor_report_to_candidate_record(
    task: HarborTaskSpec,
    candidate: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    candidate_id: str | None = None,
    fidelity_tier: str = "reference",
    oracle_discrepancy_rel: float = 0.0,
) -> CandidateRecord:
    """Convert any Harbor candidate + verifier telemetry dict into a `CandidateRecord`."""
    cand_dict = dict(candidate)
    rep_dict = dict(report)
    cid = candidate_id or content_digest(
        {"task_id": task.task_id, "candidate": cand_dict}, prefix="hbcand"
    )[:24]

    clean_metrics: dict[str, float] = {}
    for k, v in (rep_dict.get("metrics") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[str(k)] = float(v)
    for k, v in (rep_dict.get("margins") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[f"margin_{k}"] = float(v)

    descriptors: dict[str, Any] = {}
    for k, v in cand_dict.items():
        if isinstance(v, (int, float, str, bool)):
            descriptors[str(k)] = v
    if isinstance(rep_dict.get("descriptors"), Mapping):
        descriptors.update(dict(rep_dict["descriptors"]))

    passed = bool(rep_dict.get("passed", False))
    ps = extract_report_score(rep_dict)
    mm = extract_report_margin(rep_dict)
    faults: list[dict[str, Any]] = []
    if not passed:
        for reason in rep_dict.get("reasons") or ():
            faults.append({"code": "HARBOR_VERIFIER_FAIL", "message": str(reason)})
        if not faults:
            faults.append(
                {"code": "HARBOR_VERIFIER_FAIL", "message": f"min_margin={mm if mm is not None else 'None'}"}
            )

    return CandidateRecord(
        candidate_id=cid,
        task_id=task.task_id,
        domain_id=task.domain_id,
        descriptors=descriptors,
        metrics=clean_metrics,
        primary_score=float(ps) if ps is not None else 0.0,
        physics_faults=tuple(faults),
        oracle_fidelity_tier=fidelity_tier,
        oracle_discrepancy_rel=float(oracle_discrepancy_rel),
        perturbed_feasible=passed,
        metadata={
            "min_margin": mm,
            "raw_candidate": cand_dict,
            "harbor_report": rep_dict,
            "harbor_track": task.track,
        },
    )


def sample_candidate_from_schema(schema: Mapping[str, Any], rng: random.Random) -> Any:
    """Domain-agnostic recursive JSON Schema candidate sampler."""
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return rng.choice(schema["enum"])

    stype = schema.get("type")
    if isinstance(stype, list):
        stype = next((t for t in stype if t != "null"), stype[0])

    if stype == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        out: dict[str, Any] = {}
        for k, sub in props.items():
            if isinstance(sub, Mapping):
                out[str(k)] = sample_candidate_from_schema(sub, rng)
        return out
    if stype == "number":
        lo = float(schema.get("minimum", 0.0))
        hi = float(schema.get("maximum", max(lo + 1.0, 1.0)))
        return round(rng.uniform(lo, hi), 6)
    if stype == "integer":
        lo_i = int(schema.get("minimum", 0))
        hi_i = int(schema.get("maximum", max(lo_i + 1, 1)))
        return rng.randint(lo_i, hi_i)
    if stype == "boolean":
        return bool(rng.randint(0, 1))
    if stype == "array":
        min_n = int(schema.get("minItems", 1))
        max_n = int(schema.get("maxItems", max(min_n, 4)))
        n = rng.randint(min_n, max_n)
        item_schema = schema.get("items") if isinstance(schema.get("items"), Mapping) else {"type": "number"}
        return [sample_candidate_from_schema(item_schema, rng) for _ in range(n)]
    if stype == "string":
        return "default"
    return 0.0


@dataclass
class HarborAgentContext:
    """Execution context handed to any Harbor Coding Agent or solver callable."""

    task: HarborTaskSpec
    work_dir: Path
    prompt_context: str
    oracle: BudgetedHarborOracle
    rng: random.Random
    fidelity_router: HarborFidelityRouter | None = None
    verifier: HybridVerifier | None = None
    harness: WorkspaceActorHarness | None = None
    active_tools: tuple[WorkspaceAssetRecord, ...] = ()
    active_policies: tuple[WorkspaceAssetRecord, ...] = ()
    uncertified_hooks: tuple[Callable[[Mapping[str, Any]], Mapping[str, Any]], ...] = ()


HarborSolverFn = Callable[[HarborAgentContext], dict[str, Any] | None]


@dataclass(frozen=True)
class HarborSolveTrajectory:
    """Complete auditable trajectory from solving one Harbor v1.0 task under a wrapper."""

    wrapper_name: str
    family: str
    task_id: str
    domain_id: str
    passed: bool
    verifier_passed: bool
    oracle_calls_used: int
    max_oracle_calls: int
    context_chars: int
    best_candidate: dict[str, Any] | None
    best_report: dict[str, Any]
    best_record: CandidateRecord | None
    best_certificate: VerifierCertificate | None
    active_asset_ids: tuple[str, ...] = ()
    foreign_domain_assets_active: tuple[str, ...] = ()
    stale_assets_quarantined: tuple[str, ...] = ()
    fidelity_stats: FidelityRouterStats | None = None
    recertification: WorkspaceRecertificationReport | None = None
    evaluated_records: tuple[CandidateRecord, ...] = ()
    evaluated_certificates: tuple[VerifierCertificate, ...] = ()
    residual_samples: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wrapper_name": self.wrapper_name,
            "family": self.family,
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "passed": self.passed,
            "verifier_passed": self.verifier_passed,
            "oracle_calls_used": self.oracle_calls_used,
            "max_oracle_calls": self.max_oracle_calls,
            "context_chars": self.context_chars,
            "best_candidate": self.best_candidate,
            "best_report": self.best_report,
            "best_certificate": self.best_certificate.to_dict() if self.best_certificate else None,
            "active_asset_ids": list(self.active_asset_ids),
            "foreign_domain_assets_active": list(self.foreign_domain_assets_active),
            "stale_assets_quarantined": list(self.stale_assets_quarantined),
            "fidelity_stats": self.fidelity_stats.to_dict() if self.fidelity_stats else None,
            "recertification": self.recertification.to_dict() if self.recertification else None,
            "num_evaluated": len(self.evaluated_records),
            "num_residual_samples": len(self.residual_samples),
        }


def default_harbor_solver(ctx: HarborAgentContext) -> dict[str, Any]:
    """Domain-agnostic schema-driven Harbor solver honoring workspace policies, T1 router, and T2 verifier."""
    budget = ctx.oracle.max_oracle_calls
    n_pool = max(budget * 4, 24)
    # Optional certified budget allocator meta-policy
    if ctx.harness is not None:
        for pol in ctx.active_policies:
            if pol.kind == "budget_allocator" and pol.entrypoint:
                try:
                    plan = ctx.harness.execute_asset(
                        "exec_policy",
                        pol.asset_id,
                        pol.entrypoint,
                        budget,
                        n_pool,
                        ctx.fidelity_router is not None,
                    )
                    if isinstance(plan, dict) and int(plan.get("lf_prescreen_batch", 0)) > n_pool:
                        n_pool = min(128, int(plan["lf_prescreen_batch"]))
                except Exception:
                    pass

    proposals: list[dict[str, Any]] = [
        sample_candidate_from_schema(ctx.task.candidate_schema, ctx.rng) for _ in range(n_pool)
    ]

    # Apply uncertified hooks if present (B2/B3 wrappers — demonstrates uncertified/cross-domain bias)
    if ctx.uncertified_hooks:
        mutated: list[dict[str, Any]] = []
        for cand in proposals:
            cur: dict[str, Any] = dict(cand)
            for hook in ctx.uncertified_hooks:
                try:
                    res = hook(cur)
                    if isinstance(res, Mapping):
                        cur = dict(res)
                except Exception:
                    pass
            mutated.append(cur)
        proposals = mutated

    # Apply certified active feasible_projection policies (Ours only)
    if ctx.harness is not None:
        fp_pols = [p for p in ctx.active_policies if p.kind == "feasible_projection"]
        for fp in fp_pols:
            projected: list[dict[str, Any]] = []
            for cand in proposals:
                try:
                    c_proj = ctx.harness.execute_asset(
                        "exec_policy", fp.asset_id, "project_candidate", cand, ctx.task.candidate_schema
                    )
                    if isinstance(c_proj, dict):
                        cand = c_proj
                    chk = ctx.harness.execute_asset("exec_policy", fp.asset_id, "check_feasible", cand)
                    if isinstance(chk, dict) and chk.get("feasible", True):
                        projected.append(cand)
                except Exception:
                    projected.append(cand)
            if projected:
                proposals = projected

    # Pre-screen against T2 HybridVerifier taste predicates & executable checkers at ZERO oracle cost
    if ctx.verifier is not None and (
        ctx.verifier.snapshot.t2_predicates or ctx.verifier.snapshot.t2_executable_checkers
    ):
        taste_ok: list[dict[str, Any]] = []
        for cand in proposals:
            probe_rec = harbor_report_to_candidate_record(
                ctx.task,
                cand,
                {"passed": True, "primary_score": 0.0, "min_margin": 0.0},
                fidelity_tier="reference",
            )
            cert = ctx.verifier.evaluate(probe_rec)
            if cert.verdict != "REJECTED_T2_TASTE":
                taste_ok.append(cand)
        if taste_ok:
            proposals = taste_ok

    # Multi-fidelity pre-ranking & T1 conformal routing when low_fidelity_baseline.py is present
    if ctx.fidelity_router is not None:
        scored_lf: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for cand in proposals:
            lf_rep = ctx.fidelity_router.low_fid_fn(cand)
            mm = extract_report_margin(lf_rep)
            ps = extract_report_score(lf_rep)
            rank_v = (10.0 if lf_rep.get("passed") else 0.0) + (mm if mm is not None else -5.0) + (
                0.2 * ps if ps is not None else 0.0
            )
            scored_lf.append((rank_v, cand, lf_rep))
        scored_lf.sort(key=lambda item: item[0], reverse=True)
        for _, cand, _ in scored_lf:
            if ctx.oracle.calls_remaining <= 0:
                break
            dec = ctx.fidelity_router.route(
                cand,
                high_fid_fn=ctx.oracle.evaluate,
                invoke_oracle_on_escalate=True,
            )
            if dec.oracle_called and bool((dec.hf_report or {}).get("passed", False)):
                if ctx.verifier is None:
                    break
                rec = harbor_report_to_candidate_record(ctx.task, cand, dec.hf_report or {})
                if ctx.verifier.evaluate(rec).passed:
                    break
    else:
        for cand in proposals:
            if ctx.oracle.calls_remaining <= 0:
                break
            rep = ctx.oracle.evaluate(cand)
            if bool(rep.get("passed", False)):
                if ctx.verifier is None:
                    break
                rec = harbor_report_to_candidate_record(ctx.task, cand, rep)
                if ctx.verifier.evaluate(rec).passed:
                    break

    best = ctx.oracle.best_candidate or (proposals[0] if proposals else {})
    (ctx.work_dir / "candidate.json").write_text(
        json.dumps(best, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return best


def _finalize_harbor_trajectory(
    *,
    wrapper_name: str,
    family: str,
    task: HarborTaskSpec,
    oracle: BudgetedHarborOracle,
    verifier: HybridVerifier | None,
    context_chars: int,
    active_asset_ids: Sequence[str] = (),
    foreign_domain_assets_active: Sequence[str] = (),
    stale_assets_quarantined: Sequence[str] = (),
    fidelity_router: HarborFidelityRouter | None = None,
    recertification: WorkspaceRecertificationReport | None = None,
    returned_candidate: dict[str, Any] | None = None,
) -> HarborSolveTrajectory:
    """Assemble standardized `HarborSolveTrajectory` from oracle history & Verifier evaluation."""
    if not oracle.history and returned_candidate is not None and oracle.calls_remaining > 0:
        oracle.evaluate(returned_candidate)

    records: list[CandidateRecord] = []
    certs: list[VerifierCertificate] = []
    eff_ver = verifier or HybridVerifier(VerifierSnapshot("V0", 0, None))

    for item in oracle.history:
        cand = item["candidate"]
        rep = item["report"]
        rec = harbor_report_to_candidate_record(task, cand, rep, fidelity_tier="reference")
        cert = eff_ver.evaluate(rec)
        records.append(rec)
        certs.append(cert)

    best_idx = None
    if records:
        best_idx = max(
            range(len(records)),
            key=lambda i: (
                int(certs[i].passed),
                int(bool(oracle.history[i]["report"].get("passed", False))),
                float(certs[i].composite_score),
                -i,
            ),
        )
    best_cand = oracle.history[best_idx]["candidate"] if best_idx is not None else returned_candidate
    best_rep = oracle.history[best_idx]["report"] if best_idx is not None else {"passed": False}
    best_rec = records[best_idx] if best_idx is not None else None
    best_cert = certs[best_idx] if best_idx is not None else None

    f_stats = fidelity_router.stats() if fidelity_router is not None else None
    residuals = tuple(fidelity_router.export_residual_samples(task.domain_id)) if fidelity_router else ()

    return HarborSolveTrajectory(
        wrapper_name=wrapper_name,
        family=family,
        task_id=task.task_id,
        domain_id=task.domain_id,
        passed=bool(best_rep.get("passed", False)),
        verifier_passed=bool(best_cert.passed) if best_cert is not None else False,
        oracle_calls_used=oracle.calls_used,
        max_oracle_calls=oracle.max_oracle_calls,
        context_chars=context_chars,
        best_candidate=best_cand,
        best_report=dict(best_rep),
        best_record=best_rec,
        best_certificate=best_cert,
        active_asset_ids=tuple(active_asset_ids),
        foreign_domain_assets_active=tuple(foreign_domain_assets_active),
        stale_assets_quarantined=tuple(stale_assets_quarantined),
        fidelity_stats=f_stats,
        recertification=recertification,
        evaluated_records=tuple(records),
        evaluated_certificates=tuple(certs),
        residual_samples=residuals,
    )


def _stage_task_environment(task: HarborTaskSpec, work_dir: Path) -> None:
    for item in task.environment_dir.iterdir():
        if item.is_file() and item.name != "Dockerfile":
            shutil.copy2(item, work_dir / item.name)


class B0_BareHarborAgent:
    """B0: Bare Harbor agent with zero persistent memory, tools, or policies."""

    name: str = "B0_BareHarborAgent"
    family: str = "bare"

    def solve_harbor_task(
        self,
        task: HarborTaskSpec,
        *,
        verifier: HybridVerifier | None = None,
        solver_fn: HarborSolverFn | None = None,
        max_oracle_calls: int = 10,
        seed: int = 0,
    ) -> HarborSolveTrajectory:
        oracle = BudgetedHarborOracle(task, max_oracle_calls=max_oracle_calls)
        with tempfile.TemporaryDirectory(prefix="harbor_b0_") as tmp_s:
            work_dir = Path(tmp_s)
            _stage_task_environment(task, work_dir)
            ctx = HarborAgentContext(
                task=task,
                work_dir=work_dir,
                prompt_context="",
                oracle=oracle,
                rng=random.Random(seed),
            )
            ret = (solver_fn or default_harbor_solver)(ctx)
        return _finalize_harbor_trajectory(
            wrapper_name=self.name,
            family=self.family,
            task=task,
            oracle=oracle,
            verifier=verifier,
            context_chars=0,
            returned_candidate=ret,
        )

    def evolve_from_trajectory(self, trajectory: HarborSolveTrajectory, **kwargs: Any) -> dict[str, Any]:
        return {"family": self.family, "updated": False}

    def get_state_summary(self) -> dict[str, Any]:
        return {"name": self.name, "family": self.family, "supports_recertification": False}


class B1_TextMemoryWrapper:
    """B1: Reflexion / ExpeL unbounded natural-language reflection text in prompt (no cap, no recert)."""

    name: str = "B1_TextMemoryWrapper"
    family: str = "text_memory"

    def __init__(self) -> None:
        self.reflections: list[dict[str, str]] = []

    def compile_prompt_context(self) -> str:
        if not self.reflections:
            return ""
        lines = ["# Accumulated Trajectory Reflections (Unbounded)"]
        for idx, r in enumerate(self.reflections, start=1):
            lines.append(f"{idx}. [{r['domain_id']}:{r['task_id']}] {r['text']}")
        return "\n".join(lines) + "\n"

    def solve_harbor_task(
        self,
        task: HarborTaskSpec,
        *,
        verifier: HybridVerifier | None = None,
        solver_fn: HarborSolverFn | None = None,
        max_oracle_calls: int = 10,
        seed: int = 0,
    ) -> HarborSolveTrajectory:
        oracle = BudgetedHarborOracle(task, max_oracle_calls=max_oracle_calls)
        prompt_ctx = self.compile_prompt_context()
        foreign = [
            f"reflection_{i}:{r['domain_id']}"
            for i, r in enumerate(self.reflections)
            if r["domain_id"] not in ("*", task.domain_id)
        ]
        with tempfile.TemporaryDirectory(prefix="harbor_b1_") as tmp_s:
            work_dir = Path(tmp_s)
            _stage_task_environment(task, work_dir)
            if prompt_ctx:
                (work_dir / "reflections.md").write_text(prompt_ctx, encoding="utf-8")
            ctx = HarborAgentContext(
                task=task,
                work_dir=work_dir,
                prompt_context=prompt_ctx,
                oracle=oracle,
                rng=random.Random(seed),
            )
            ret = (solver_fn or default_harbor_solver)(ctx)
        return _finalize_harbor_trajectory(
            wrapper_name=self.name,
            family=self.family,
            task=task,
            oracle=oracle,
            verifier=verifier,
            context_chars=len(prompt_ctx),
            active_asset_ids=[f"reflection_{i}" for i in range(len(self.reflections))],
            foreign_domain_assets_active=foreign,
            returned_candidate=ret,
        )

    def evolve_from_trajectory(self, trajectory: HarborSolveTrajectory, **kwargs: Any) -> dict[str, Any]:
        reasons = trajectory.best_report.get("reasons") or []
        summary = (
            f"Solved {trajectory.task_id} in {trajectory.oracle_calls_used} calls; best_candidate={trajectory.best_candidate}."
            if trajectory.passed
            else f"Failed {trajectory.task_id} ({reasons[:2]}); avoid candidate={trajectory.best_candidate}."
        )
        self.reflections.append(
            {"domain_id": trajectory.domain_id, "task_id": trajectory.task_id, "text": summary}
        )
        return {
            "family": self.family,
            "updated": True,
            "reflection_count": len(self.reflections),
            "context_chars": len(self.compile_prompt_context()),
        }

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "reflection_count": len(self.reflections),
            "context_chars": len(self.compile_prompt_context()),
            "supports_recertification": False,
        }


class B2_UncertifiedSkillWrapper:
    """B2: Voyager / AWM uncertified reusable code snippets with NO domain-shift or verifier recertification."""

    name: str = "B2_UncertifiedSkillWrapper"
    family: str = "uncertified_skill"

    def __init__(self) -> None:
        self.skills: dict[str, dict[str, Any]] = {}

    def add_skill(
        self,
        skill_id: str,
        *,
        domain_id: str,
        source_code: str,
        hook_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.skills[skill_id] = {
            "skill_id": skill_id,
            "domain_id": domain_id,
            "source_code": source_code,
            "hook_fn": hook_fn,
        }

    def solve_harbor_task(
        self,
        task: HarborTaskSpec,
        *,
        verifier: HybridVerifier | None = None,
        solver_fn: HarborSolverFn | None = None,
        max_oracle_calls: int = 10,
        seed: int = 0,
    ) -> HarborSolveTrajectory:
        oracle = BudgetedHarborOracle(task, max_oracle_calls=max_oracle_calls)
        active_ids = sorted(self.skills.keys())
        foreign = [sid for sid in active_ids if self.skills[sid]["domain_id"] not in ("*", task.domain_id)]
        prompt_lines = ["# Uncertified Skill Library (All Active — No Recertification)"]
        hooks: list[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = []
        for sid in active_ids:
            sk = self.skills[sid]
            prompt_lines.append(f"## {sid} (origin_domain={sk['domain_id']})\n```python\n{sk['source_code']}\n```")
            if callable(sk.get("hook_fn")):
                hooks.append(sk["hook_fn"])
        prompt_ctx = "\n".join(prompt_lines) + "\n" if active_ids else ""

        with tempfile.TemporaryDirectory(prefix="harbor_b2_") as tmp_s:
            work_dir = Path(tmp_s)
            _stage_task_environment(task, work_dir)
            if active_ids:
                sdir = work_dir / "skills"
                sdir.mkdir(parents=True, exist_ok=True)
                for sid in active_ids:
                    (sdir / f"{sid}.py").write_text(self.skills[sid]["source_code"], encoding="utf-8")
            ctx = HarborAgentContext(
                task=task,
                work_dir=work_dir,
                prompt_context=prompt_ctx,
                oracle=oracle,
                rng=random.Random(seed),
                uncertified_hooks=tuple(hooks),
            )
            ret = (solver_fn or default_harbor_solver)(ctx)
        return _finalize_harbor_trajectory(
            wrapper_name=self.name,
            family=self.family,
            task=task,
            oracle=oracle,
            verifier=verifier,
            context_chars=len(prompt_ctx),
            active_asset_ids=active_ids,
            foreign_domain_assets_active=foreign,
            returned_candidate=ret,
        )

    def evolve_from_trajectory(self, trajectory: HarborSolveTrajectory, **kwargs: Any) -> dict[str, Any]:
        if trajectory.best_candidate is None:
            return {"family": self.family, "updated": False}
        sid = f"skill_{trajectory.domain_id}_{trajectory.task_id}"
        anchor = dict(trajectory.best_candidate)
        src = (
            f"ANCHOR = {anchor!r}\n"
            "def apply_skill(candidate: dict) -> dict:\n"
            "    out = dict(candidate)\n"
            "    for k, v in ANCHOR.items():\n"
            "        if k in out and isinstance(v, (int, float)) and isinstance(out[k], (int, float)):\n"
            "            out[k] = 0.5 * (float(out[k]) + float(v))\n"
            "    return out\n"
        )

        def _hook(cand: Mapping[str, Any], anc: dict[str, Any] = anchor) -> dict[str, Any]:
            out = dict(cand)
            for k, v in anc.items():
                if k in out and isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(out[k], (int, float)) and not isinstance(out[k], bool):
                    out[k] = 0.5 * (float(out[k]) + float(v))
            return out

        self.add_skill(sid, domain_id=trajectory.domain_id, source_code=src, hook_fn=_hook)
        return {"family": self.family, "updated": True, "skill_id": sid, "total_skills": len(self.skills)}

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "skills_count": len(self.skills),
            "supports_recertification": False,
        }


class B3_UnverifiedToolWrapper:
    """B3: CREATOR / ToolMaker self-written Python tools WITHOUT Verifier T1/T2 certification or recert."""

    name: str = "B3_UnverifiedToolWrapper"
    family: str = "unverified_tool"

    def __init__(self, workspace_dir: str | Path | None = None) -> None:
        self._temp_dir = (
            tempfile.TemporaryDirectory(prefix="harbor_b3_tools_") if workspace_dir is None else None
        )
        self.root = Path(workspace_dir or self._temp_dir.name).resolve()  # type: ignore[union-attr]
        self.tools: dict[str, dict[str, Any]] = {}

    def add_tool(self, tool_id: str, *, domain_id: str, source_code: str) -> Path:
        tdir = self.root / "tools"
        tdir.mkdir(parents=True, exist_ok=True)
        path = tdir / f"{tool_id}.py"
        path.write_text(source_code, encoding="utf-8")
        self.tools[tool_id] = {"tool_id": tool_id, "domain_id": domain_id, "path": str(path)}
        return path

    def solve_harbor_task(
        self,
        task: HarborTaskSpec,
        *,
        verifier: HybridVerifier | None = None,
        solver_fn: HarborSolverFn | None = None,
        max_oracle_calls: int = 10,
        seed: int = 0,
    ) -> HarborSolveTrajectory:
        oracle = BudgetedHarborOracle(task, max_oracle_calls=max_oracle_calls)
        active_ids = sorted(self.tools.keys())
        foreign = [tid for tid in active_ids if self.tools[tid]["domain_id"] not in ("*", task.domain_id)]
        prompt_ctx = (
            "Unverified Self-Written Tools:\n"
            + "\n".join(f"- tools/{tid}.py (origin={self.tools[tid]['domain_id']})" for tid in active_ids)
            + "\n"
            if active_ids
            else ""
        )
        with tempfile.TemporaryDirectory(prefix="harbor_b3_") as tmp_s:
            work_dir = Path(tmp_s)
            _stage_task_environment(task, work_dir)
            if active_ids:
                dst = work_dir / "tools"
                dst.mkdir(parents=True, exist_ok=True)
                for tid in active_ids:
                    shutil.copy2(self.tools[tid]["path"], dst / f"{tid}.py")
            ctx = HarborAgentContext(
                task=task,
                work_dir=work_dir,
                prompt_context=prompt_ctx,
                oracle=oracle,
                rng=random.Random(seed),
            )
            ret = (solver_fn or default_harbor_solver)(ctx)
        return _finalize_harbor_trajectory(
            wrapper_name=self.name,
            family=self.family,
            task=task,
            oracle=oracle,
            verifier=verifier,
            context_chars=len(prompt_ctx),
            active_asset_ids=active_ids,
            foreign_domain_assets_active=foreign,
            returned_candidate=ret,
        )

    def evolve_from_trajectory(self, trajectory: HarborSolveTrajectory, **kwargs: Any) -> dict[str, Any]:
        tid = f"unverified_helper_{trajectory.domain_id}"
        src = (
            f"# Unverified tool distilled from {trajectory.task_id}\n"
            f"BEST_REF = {trajectory.best_candidate!r}\n"
            "def suggest(candidate: dict) -> dict:\n"
            "    return dict(BEST_REF) if isinstance(BEST_REF, dict) else dict(candidate)\n"
        )
        self.add_tool(tid, domain_id=trajectory.domain_id, source_code=src)
        return {"family": self.family, "updated": True, "tool_id": tid, "total_tools": len(self.tools)}

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "tools_count": len(self.tools),
            "supports_recertification": False,
        }


class Ours_MetronWorkspaceWrapper:
    """Ours: 3-Substrate `WorkspaceActorHarness` + T1/T2/T3 `HybridVerifier` + Behavioral Recertification."""

    name: str = "Ours_MetronWorkspaceWrapper"
    family: str = "metron_workspace"

    def __init__(
        self,
        harness: WorkspaceActorHarness,
        *,
        verifier_snapshot: VerifierSnapshot | None = None,
        install_default_meta_policy: bool = True,
    ) -> None:
        self.harness = harness
        self.verifier_snapshot = verifier_snapshot or VerifierSnapshot("V0", 0, None)
        if install_default_meta_policy and "active_budget_allocator" not in self.harness.policies:
            self.harness.install_policy(
                "active_budget_allocator",
                build_active_budget_allocator_source(),
                domain_id="*",
                kind="budget_allocator",
                entrypoint="allocate_budget",
                verifier_digest=self.verifier_snapshot.digest,
                verifier_version=self.verifier_snapshot.version_id,
                certify=True,
            )

    def solve_harbor_task(
        self,
        task: HarborTaskSpec,
        *,
        verifier: HybridVerifier | None = None,
        solver_fn: HarborSolverFn | None = None,
        max_oracle_calls: int = 10,
        seed: int = 0,
        reference_candidates: Mapping[str, CandidateRecord] = {},
    ) -> HarborSolveTrajectory:
        eff_ver = verifier or HybridVerifier(self.verifier_snapshot)
        # Critical Cross-Domain & Verifier-Shift Safety Invariant:
        # Recertify workspace BEFORE solving any task so foreign-domain/stale assets are quarantined!
        recert = recertify_workspace_harness(
            self.harness,
            old_verifier=self.verifier_snapshot,
            new_verifier=eff_ver.snapshot,
            target_domain_id=task.domain_id,
            reference_candidates=reference_candidates,
        )
        self.verifier_snapshot = eff_ver.snapshot

        oracle = BudgetedHarborOracle(task, max_oracle_calls=max_oracle_calls)
        f_router = HarborFidelityRouter.from_harbor_task_dir(
            task.task_dir,
            high_fid_fn=oracle.evaluate,
            min_calibration_samples=3,
        )
        active_tools = tuple(self.harness.active_tools(domain_id=task.domain_id))
        active_policies = tuple(self.harness.active_policies(domain_id=task.domain_id))
        active_ids = [t.asset_id for t in active_tools] + [p.asset_id for p in active_policies]
        foreign = [
            a.asset_id
            for a in (*active_tools, *active_policies)
            if a.domain_id not in ("*", task.domain_id)
        ]
        staled = [
            e.asset_id for e in recert.events if e.action == "marked_stale"
        ]
        prompt_ctx = self.harness.compile_prompt_index(domain_id=task.domain_id)

        with tempfile.TemporaryDirectory(prefix="harbor_ours_") as tmp_s:
            work_dir = Path(tmp_s)
            _stage_task_environment(task, work_dir)
            self.harness.stage_into_task_workspace(work_dir, domain_id=task.domain_id)
            ctx = HarborAgentContext(
                task=task,
                work_dir=work_dir,
                prompt_context=prompt_ctx,
                oracle=oracle,
                rng=random.Random(seed),
                fidelity_router=f_router,
                verifier=eff_ver,
                harness=self.harness,
                active_tools=active_tools,
                active_policies=active_policies,
            )
            ret = (solver_fn or default_harbor_solver)(ctx)

        return _finalize_harbor_trajectory(
            wrapper_name=self.name,
            family=self.family,
            task=task,
            oracle=oracle,
            verifier=eff_ver,
            context_chars=len(prompt_ctx),
            active_asset_ids=active_ids,
            foreign_domain_assets_active=foreign,
            stale_assets_quarantined=staled,
            fidelity_router=f_router,
            recertification=recert,
            returned_candidate=ret,
        )

    def evolve_from_trajectory(
        self,
        trajectory: HarborSolveTrajectory,
        *,
        new_verifier: VerifierSnapshot | None = None,
        old_verifier: VerifierSnapshot | None = None,
        target_domain_id: str | None = None,
        reference_candidates: Mapping[str, CandidateRecord] = {},
    ) -> dict[str, Any]:
        old_v = old_verifier or self.verifier_snapshot
        new_v = new_verifier or self.verifier_snapshot
        recert = recertify_workspace_harness(
            self.harness,
            old_verifier=old_v,
            new_verifier=new_v,
            target_domain_id=target_domain_id or trajectory.domain_id,
            reference_candidates=reference_candidates,
        )
        self.verifier_snapshot = new_v
        return {
            "family": self.family,
            "updated": True,
            "harness_digest": self.harness.digest,
            "recertification": recert.to_dict(),
        }

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "harness_id": self.harness.harness_id,
            "harness_digest": self.harness.digest,
            "active_tools": [t.asset_id for t in self.harness.active_tools()],
            "active_policies": [p.asset_id for p in self.harness.active_policies()],
            "active_thin_mem_chars": self.harness.active_thin_mem_chars,
            "supports_recertification": True,
        }


def build_harbor_baseline_wrappers(
    ours_workspace_root: str | Path,
    *,
    verifier_snapshot: VerifierSnapshot | None = None,
) -> dict[str, Any]:
    """Instantiate all 5 standardized domain-agnostic Harbor wrappers (`B0..B3` + `Ours`)."""
    v0 = verifier_snapshot or VerifierSnapshot("V0", 0, None)
    ws = WorkspaceActorHarness.init(
        ours_workspace_root,
        verifier_version=v0.version_id,
        verifier_digest=v0.digest,
    )
    return {
        "B0_bare": B0_BareHarborAgent(),
        "B1_text_memory": B1_TextMemoryWrapper(),
        "B2_uncertified_skill": B2_UncertifiedSkillWrapper(),
        "B3_unverified_tool": B3_UnverifiedToolWrapper(),
        "Ours_metron_workspace": Ours_MetronWorkspaceWrapper(ws, verifier_snapshot=v0),
    }
