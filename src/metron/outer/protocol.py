"""Domain-agnostic task, cost, episode outcome, and environment contracts.

Supports both:
  1. Generic dependency-aware streams (e.g., continual skill benchmarks) via GenericStreamTaskEnv.
  2. Any Metron DomainPack + Spec via MetronDomainTaskEnv (with ZERO domain imports).
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.core.harness import MetronHarness
from metron.core.spi import DomainPack
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    QualificationStatus,
    Spec,
)
from metron.outer.bundle import CompiledContext, HarnessBundle


@dataclass(frozen=True)
class OuterTask:
    task_id: str
    domain: str
    prompt: str
    difficulty: int = 1
    dependencies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dependencies", tuple(str(d) for d in self.dependencies))


@dataclass(frozen=True)
class EpisodeCost:
    oracle_calls: int = 0
    compute_sec: float = 0.0
    wall_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    forge_and_qual_calls: int = 0
    meta_evolver_tokens: int = 0

    def __post_init__(self) -> None:
        for attr in ("oracle_calls", "input_tokens", "output_tokens", "forge_and_qual_calls", "meta_evolver_tokens"):
            object.__setattr__(self, attr, int(getattr(self, attr)))
        for attr in ("compute_sec", "wall_sec"):
            object.__setattr__(self, attr, float(getattr(self, attr)))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.meta_evolver_tokens

    @property
    def total_oracle_calls(self) -> int:
        return self.oracle_calls + self.forge_and_qual_calls

    def __add__(self, other: EpisodeCost) -> EpisodeCost:
        return EpisodeCost(
            oracle_calls=self.oracle_calls + other.oracle_calls,
            compute_sec=self.compute_sec + other.compute_sec,
            wall_sec=self.wall_sec + other.wall_sec,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            forge_and_qual_calls=self.forge_and_qual_calls + other.forge_and_qual_calls,
            meta_evolver_tokens=self.meta_evolver_tokens + other.meta_evolver_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total_tokens": self.total_tokens, "total_oracle_calls": self.total_oracle_calls}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeCost:
        return cls(
            oracle_calls=int(data.get("oracle_calls", 0)),
            compute_sec=float(data.get("compute_sec", 0.0)),
            wall_sec=float(data.get("wall_sec", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            forge_and_qual_calls=int(data.get("forge_and_qual_calls", 0)),
            meta_evolver_tokens=int(data.get("meta_evolver_tokens", 0)),
        )


@dataclass(frozen=True)
class EpisodeOutcome:
    task_id: str
    gen_id: str
    bundle_digest: str
    passed: bool
    primary_score: float
    higher_is_better: bool = True
    secondary_metrics: dict[str, float] = field(default_factory=dict)
    faults: tuple[str, ...] = ()
    cost: EpisodeCost = field(default_factory=EpisodeCost)
    artifacts_used: tuple[str, ...] = ()
    privileged_feedback: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "faults", tuple(str(f) for f in self.faults))
        object.__setattr__(self, "artifacts_used", tuple(str(a) for a in self.artifacts_used))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "gen_id": self.gen_id,
            "bundle_digest": self.bundle_digest,
            "passed": bool(self.passed),
            "primary_score": float(self.primary_score),
            "higher_is_better": bool(self.higher_is_better),
            "secondary_metrics": {k: float(v) for k, v in self.secondary_metrics.items()},
            "faults": list(self.faults),
            "cost": self.cost.to_dict(),
            "artifacts_used": list(self.artifacts_used),
            "privileged_feedback": dict(self.privileged_feedback),
            "extra": dict(self.extra),
        }


class TaskEnvironment(ABC):
    """Domain-agnostic execution environment mapping (OuterTask, HarnessBundle) -> EpisodeOutcome."""

    @abstractmethod
    def run_episode(self, task: OuterTask, bundle: HarnessBundle, workdir: Path) -> EpisodeOutcome:
        """Execute a single episode of `task` under immutable inner-harness `bundle`."""

    def get_compiled_context(self, task_id: str, bundle_digest: str) -> CompiledContext | None:
        """Optional hook returning the CompiledContext used for (task_id, bundle_digest)."""
        cache = getattr(self, "_compiled_cache", None)
        return cache.get((task_id, bundle_digest)) if isinstance(cache, dict) else None


def _dedup_strings(*groups: Sequence[Any]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(item) for grp in groups for item in grp))


def _coerce_artifacts(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,)
    return tuple(str(a) for a in raw) if isinstance(raw, (list, tuple)) else ()


def _coerce_cost(raw: Any, *, default_wall_sec: float) -> EpisodeCost:
    if isinstance(raw, EpisodeCost):
        cost = raw
    elif isinstance(raw, Mapping):
        cost = EpisodeCost.from_dict(raw)
    else:
        return EpisodeCost(compute_sec=default_wall_sec, wall_sec=default_wall_sec)
    if cost.wall_sec == 0.0 and default_wall_sec > 0.0:
        return replace(cost, compute_sec=cost.compute_sec or default_wall_sec, wall_sec=default_wall_sec)
    return cost


def _serialize_fault(fault: Any) -> dict[str, Any]:
    return {
        "code": fault.code,
        "stage": fault.stage,
        "exactness": fault.exactness.value,
        "consequence": fault.consequence.value,
        "message": fault.message,
        "evidence": dict(fault.evidence),
    }


def _collect_multifidelity_residuals(harness: MetronHarness, spec_digest: str | None) -> list[dict[str, Any]]:
    export_fn = getattr(harness, "export_multifidelity_residuals", None)
    if not callable(export_fn) or not spec_digest:
        return []
    try:
        raw = export_fn(spec_digest)
    except Exception:
        return []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    return []


class GenericStreamTaskEnv(TaskEnvironment):
    """Domain-agnostic continual stream runner (e.g., external continual skill benchmarks).

    Uses pluggable `solver_fn` and `verifier_fn`. When `solver_fn is None`, dynamically
    loads and invokes `solve(task, compiled_context, bundle, workdir)` from `bundle.code_dir / "solve.py"`.
    """

    def __init__(
        self,
        *,
        verifier_fn: Callable[[OuterTask, dict[str, Any]], Any],
        solver_fn: Callable[[OuterTask, CompiledContext, HarnessBundle, Path], dict[str, Any]] | None = None,
        max_triggers: int = 3,
        max_episodic: int = 5,
        active_faults_fn: Callable[[OuterTask], Sequence[str]] | None = None,
    ) -> None:
        self.verifier_fn = verifier_fn
        self.solver_fn = solver_fn
        self.max_triggers = int(max_triggers)
        self.max_episodic = int(max_episodic)
        self.active_faults_fn = active_faults_fn
        self._compiled_cache: dict[tuple[str, str], CompiledContext] = {}

    def run_episode(self, task: OuterTask, bundle: HarnessBundle, workdir: Path) -> EpisodeOutcome:
        ep_dir = Path(workdir).resolve()
        ep_dir.mkdir(parents=True, exist_ok=True)

        active_faults: list[str] = []
        if self.active_faults_fn is not None:
            active_faults.extend(str(f) for f in self.active_faults_fn(task))
        if isinstance(meta_faults := task.metadata.get("active_faults", ()), (list, tuple, set)):
            active_faults.extend(str(f) for f in meta_faults)

        compiled = bundle.compile_context(
            task, active_faults=active_faults, max_triggers=self.max_triggers, max_episodic=self.max_episodic
        )
        self._compiled_cache[(task.task_id, bundle.bundle_digest)] = compiled

        higher_is_better = bool(task.metadata.get("higher_is_better", True))
        base_extra = {"domain": task.domain, "compiled_context_chars": compiled.total_chars}
        t0 = time.perf_counter()
        try:
            runner = self.solver_fn if self.solver_fn is not None else bundle.load_solve_callable()
            solver_out = runner(task, compiled, bundle, ep_dir)
            if not isinstance(solver_out, dict):
                solver_out = {"answer": solver_out}
        except Exception as exc:
            wall_sec = time.perf_counter() - t0
            return EpisodeOutcome(
                task_id=task.task_id,
                gen_id=bundle.gen_id,
                bundle_digest=bundle.bundle_digest,
                passed=False,
                primary_score=0.0 if higher_is_better else float("1e9"),
                higher_is_better=higher_is_better,
                faults=("SOLVER_RUNTIME_ERROR",),
                cost=EpisodeCost(compute_sec=wall_sec, wall_sec=wall_sec),
                artifacts_used=compiled.loaded_artifact_ids,
                privileged_feedback={
                    "domain": task.domain,
                    "error": f"{type(exc).__name__}: {exc}",
                    "exception_type": type(exc).__name__,
                },
                extra=base_extra,
            )

        wall_sec = time.perf_counter() - t0
        cli_tel = (
            dict(solver_out["cli_telemetry"])
            if isinstance(solver_out.get("cli_telemetry"), Mapping)
            else None
        )
        timed_out = bool(
            solver_out.get("timed_out", False)
            or (cli_tel is not None and cli_tel.get("timed_out", False))
        )
        if cli_tel is not None:
            base_extra["cli_telemetry"] = cli_tel
        if timed_out:
            base_extra["timed_out"] = True

        ver = self.verifier_fn(task, solver_out)
        merged_artifacts = _dedup_strings(
            compiled.loaded_artifact_ids, _coerce_artifacts(solver_out.get("artifacts_used", ()))
        )

        if isinstance(ver, EpisodeOutcome):
            merged_faults = tuple(
                dict.fromkeys((*ver.faults, "SOLVER_TIMEOUT")) if timed_out else ver.faults
            )
            return replace(
                ver,
                task_id=ver.task_id or task.task_id,
                gen_id=ver.gen_id or bundle.gen_id,
                bundle_digest=ver.bundle_digest or bundle.bundle_digest,
                passed=(False if timed_out else ver.passed),
                faults=merged_faults,
                secondary_metrics=dict(ver.secondary_metrics),
                artifacts_used=_dedup_strings(merged_artifacts, ver.artifacts_used),
                privileged_feedback={
                    **dict(ver.privileged_feedback),
                    **({"timed_out": True} if timed_out else {}),
                },
                extra={**base_extra, **ver.extra},
            )
        if isinstance(ver, tuple) and len(ver) in (4, 5):
            priv = dict(ver[3] or {})
            priv.setdefault("domain", task.domain)
            if timed_out:
                priv["timed_out"] = True
            sec = dict(ver[4]) if len(ver) == 5 and isinstance(ver[4], Mapping) else {}
            if not sec and isinstance(solver_out.get("secondary_metrics"), Mapping):
                sec = {k: float(v) for k, v in solver_out["secondary_metrics"].items()}
            v_faults = [str(f) for f in (ver[2] or ())]
            if timed_out and "SOLVER_TIMEOUT" not in v_faults:
                v_faults.append("SOLVER_TIMEOUT")
            return EpisodeOutcome(
                task_id=task.task_id,
                gen_id=bundle.gen_id,
                bundle_digest=bundle.bundle_digest,
                passed=(False if timed_out else bool(ver[0])),
                primary_score=float(ver[1]),
                higher_is_better=higher_is_better,
                secondary_metrics=sec,
                faults=tuple(v_faults),
                cost=_coerce_cost(solver_out.get("cost"), default_wall_sec=wall_sec),
                artifacts_used=merged_artifacts,
                privileged_feedback=priv,
                extra=base_extra,
            )
        raise TypeError("verifier_fn must return EpisodeOutcome or tuple(passed, score, faults, privileged_feedback).")


def _extract_journal_diagnostics(
    harness: MetronHarness,
    eval_out: Mapping[str, Any] | None,
    *,
    spec_digest: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Collect structured Zone C Tier 0/1/2/CORE_F06 diagnostics directly from JournalStore."""
    faults: list[str] = []
    tier0_diags: list[dict[str, Any]] = []
    tier1_diags: list[dict[str, Any]] = []
    core_f06_diags: list[dict[str, Any]] = []
    ruling_faults: list[dict[str, Any]] = []

    # 1. Inspect registered tools & their Zone C qualification certificates (Tier 0 / Tier 1 / CORE_F06)
    for tool in harness.journal.list_tools(domain_pack_id=harness.pack.pack_id):
        cert = harness.journal.get_latest_certificate(tool.tool_digest, zone_c_digest=harness.zone_c_digest)
        if cert is None:
            continue
        for f in cert.faults:
            faults.append(f.code)
            if f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT:
                core_f06_diags.append({
                    "source": "tier1_qualification",
                    "tool_digest": tool.tool_digest,
                    "message": f.message,
                    "evidence": dict(f.evidence),
                })
        tier0_diags.append({
            "tool_digest": tool.tool_digest,
            "tool_name": tool.name,
            "status": cert.status.value,
            "tier0_checks": dict(cert.tier0_checks),
            "faults": [_serialize_fault(f) for f in cert.faults],
        })
        tier1_diags.append({
            "tool_digest": tool.tool_digest,
            "tool_name": tool.name,
            "status": cert.status.value,
            "n_calibration_points": cert.n_calibration_points,
            "max_error": cert.max_error,
            "q95_error": cert.q95_error,
            "signed_bias": cert.signed_bias,
            "speedup": cert.speedup,
            "validity_envelope": dict(cert.validity_envelope),
        })

    # 2. Inspect evaluation ruling & Tier 2 robustness + cross-fidelity CORE_F06 diagnostics
    tier2_diags: dict[str, Any] = {}
    if eval_out is not None:
        faults.extend(str(fc) for fc in eval_out.get("faults", ()))
        if (rec_id := eval_out.get("record_id")) and (ruling := harness.journal.get_ruling(str(rec_id))) is not None:
            for f in ruling.faults:
                ruling_faults.append(_serialize_fault(f))
                if f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT:
                    core_f06_diags.append({
                        "source": "cross_fidelity_ruling",
                        "record_id": str(rec_id),
                        "message": f.message,
                        "evidence": dict(f.evidence),
                    })
        tier2_diags = {
            "worst_case_metrics": dict(eval_out.get("worst_case_metrics", {})),
            "error_band": eval_out.get("error_band"),
            "fidelity_tier": eval_out.get("fidelity_tier"),
        }
        core_f06_diags.extend(
            {"source": "cross_fidelity_audit", "evidence": dict(xfid)}
            for xfid in eval_out.get("cross_fidelity_discrepancies", ())
        )

    ev = eval_out or {}
    eff_spec_digest = spec_digest or (str(ev["spec_digest"]) if ev.get("spec_digest") else None)
    traces = harness.journal.list_trace_events(limit=200)
    priv: dict[str, Any] = {
        "domain_pack_id": harness.pack.pack_id,
        "zone_c_digest": harness.zone_c_digest,
        "admission_status": (
            str(eval_out.get("admission_status")) if eval_out is not None else AdmissionStatus.BLOCKED.value
        ),
        "exact_rsi_admitted": bool(ev.get("exact_rsi_admitted", False)),
        "record_id": ev.get("record_id"),
        "ruling_id": ev.get("ruling_id"),
        "candidate_digest": ev.get("candidate_digest"),
        "ruling_faults": ruling_faults,
        "tier0_diagnostics": tier0_diags,
        "tier1_diagnostics": tier1_diags,
        "tier2_diagnostics": tier2_diags,
        "core_f06_diagnostics": core_f06_diags,
        "multifidelity_residuals": _collect_multifidelity_residuals(harness, eff_spec_digest),
        "trace_summary": {
            "total_events": len(traces),
            "error_events": sum(1 for t in traces if t.get("status") != "ok"),
        },
    }
    return priv, list(dict.fromkeys(faults))


class MetronDomainTaskEnv(TaskEnvironment):
    """Domain-agnostic adapter executing any Metron DomainPack + Spec through MetronHarness.

    Contains ZERO domain imports: the DomainPack and Spec are supplied at runtime via the
    constructor or `task.metadata["domain_pack"]` / `task.metadata["spec"]`.
    """

    def __init__(
        self,
        *,
        domain_pack: DomainPack | None = None,
        spec: Spec | None = None,
        agent_fn: Callable[[MetronHarness, Spec, OuterTask, CompiledContext, HarnessBundle, Path], dict[str, Any]] | None = None,
        run_robustness: bool = False,
        assessment_role: AssessmentRole = AssessmentRole.INDEPENDENT_VALIDATION,
        fidelity_tier: str = "reference",
        max_triggers: int = 3,
        max_episodic: int = 5,
        tool_library: str | Path | Any | None = None,
        auto_promote_tools: bool = True,
    ) -> None:
        self.domain_pack = domain_pack
        self.spec = spec
        self.agent_fn = agent_fn
        self.run_robustness = bool(run_robustness)
        self.assessment_role = assessment_role
        self.fidelity_tier = str(fidelity_tier)
        self.max_triggers = int(max_triggers)
        self.max_episodic = int(max_episodic)
        if isinstance(tool_library, str) and not tool_library.strip():
            raise ValueError("tool_library cannot be an empty string.")
        self.tool_library: Path | Any | None = (
            Path(tool_library).resolve() if isinstance(tool_library, (str, Path)) else tool_library
        )
        self.auto_promote_tools = bool(auto_promote_tools)
        self._compiled_cache: dict[tuple[str, str], CompiledContext] = {}

    def run_episode(self, task: OuterTask, bundle: HarnessBundle, workdir: Path) -> EpisodeOutcome:
        pack = task.metadata.get("domain_pack") or self.domain_pack
        if not isinstance(pack, DomainPack):
            raise ValueError("MetronDomainTaskEnv requires a DomainPack via constructor or task.metadata['domain_pack'].")
        spec = task.metadata.get("spec") or self.spec
        if not isinstance(spec, Spec):
            raise ValueError("MetronDomainTaskEnv requires a Spec via constructor or task.metadata['spec'].")

        agent_fn = task.metadata.get("agent_fn") or self.agent_fn
        run_robustness = bool(task.metadata.get("run_robustness", self.run_robustness))
        fidelity_tier = str(task.metadata.get("fidelity_tier", self.fidelity_tier))
        role_raw = task.metadata.get("assessment_role", self.assessment_role)
        assessment_role = role_raw if isinstance(role_raw, AssessmentRole) else AssessmentRole(str(role_raw))

        compiled = bundle.compile_context(
            task,
            active_faults=task.metadata.get("active_faults", ()),
            max_triggers=self.max_triggers,
            max_episodic=self.max_episodic,
        )
        self._compiled_cache[(task.task_id, bundle.bundle_digest)] = compiled

        ep_dir = Path(workdir).resolve() / f"metron_{task.task_id}_{bundle.gen_id}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        eff_tool_library = task.metadata.get("tool_library", self.tool_library)
        auto_promote = bool(task.metadata.get("auto_promote_tools", self.auto_promote_tools))

        t0 = time.perf_counter()
        harness = MetronHarness(
            workspace=ep_dir,
            domain_pack=pack,
            session_id=f"{bundle.gen_id}-{task.task_id}",
            tool_library=eff_tool_library,
        )
        try:
            synced_library_tools = list(harness.synced_library_tools)
            preexisting_library_set = set(synced_library_tools) | set(getattr(harness, "_synced_library_tool_set", ()))
            sealed_spec, _ = harness.spec_init(spec)
            primary_obj = sealed_spec.objectives.get("primary", {})
            primary_key = str(primary_obj.get("name", "primary"))
            higher_is_better = str(primary_obj.get("direction", "higher")) == "higher"

            agent_artifacts: tuple[str, ...] = ()
            extra_tokens_in = extra_tokens_out = 0
            eval_out: dict[str, Any] | None = None
            runtime_error: str | None = None
            cli_telemetry: dict[str, Any] | None = None
            solver_timed_out = False

            try:
                if agent_fn is not None:
                    res = agent_fn(harness, sealed_spec, task, compiled, bundle, ep_dir)
                elif "raw_candidate" in task.metadata:
                    res = {"raw_candidate": task.metadata["raw_candidate"]}
                else:
                    res = bundle.load_solve_callable()(task, compiled, bundle, ep_dir)
                if not isinstance(res, dict):
                    res = {}

                extra_tokens_in = int(res.get("input_tokens", 0))
                extra_tokens_out = int(res.get("output_tokens", 0))
                agent_artifacts = _coerce_artifacts(res.get("artifacts_used", ()))
                if isinstance(res.get("cli_telemetry"), Mapping):
                    cli_telemetry = dict(res["cli_telemetry"])
                solver_timed_out = bool(
                    res.get("timed_out", False)
                    or (cli_telemetry is not None and cli_telemetry.get("timed_out", False))
                )

                if isinstance(res.get("evaluation"), Mapping):
                    eval_out = dict(res["evaluation"])
                elif "record_id" in res and "metrics" in res and "admission_status" in res:
                    eval_out = dict(res)
                elif isinstance(res.get("raw_candidate"), Mapping):
                    cand, _ = harness.candidate_canonicalize(
                        raw_candidate=dict(res["raw_candidate"]), spec_digest=sealed_spec.spec_digest
                    )
                    eval_out, _ = harness.oracle_evaluate(
                        candidate=cand,
                        spec_digest=sealed_spec.spec_digest,
                        assessment_role=assessment_role,
                        fidelity_tier=str(res.get("fidelity_tier", fidelity_tier)),
                        tool_digest=res.get("tool_digest"),
                        run_robustness=bool(res.get("run_robustness", run_robustness)),
                        authority_grant_id=res.get("authority_grant_id"),
                        waiver_grant_id=res.get("waiver_grant_id"),
                    )
            except Exception as exc:
                runtime_error = f"{type(exc).__name__}: {exc}"

            wall_sec = time.perf_counter() - t0
            priv, faults = _extract_journal_diagnostics(harness, eval_out, spec_digest=sealed_spec.spec_digest)
            priv["domain"] = task.domain or pack.pack_id
            if runtime_error is not None:
                priv["runtime_error"] = runtime_error
                if "METRON_EPISODE_ERROR" not in faults:
                    faults.append("METRON_EPISODE_ERROR")
            if solver_timed_out:
                priv["timed_out"] = True
                if "SOLVER_TIMEOUT" not in faults:
                    faults.append("SOLVER_TIMEOUT")

            raw_metrics = eval_out.get("metrics") if eval_out is not None else None
            metrics = {
                str(mk): float(mv)
                for mk, mv in (raw_metrics.items() if isinstance(raw_metrics, Mapping) else ())
                if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv))
            }
            primary_score = metrics.get(primary_key, 0.0 if higher_is_better else float("1e9"))
            secondary_metrics = {k: v for k, v in metrics.items() if k != primary_key}

            admission_status = str(priv["admission_status"])
            exact_admitted = bool(priv["exact_rsi_admitted"])
            allow_bounded = bool(task.metadata.get("allow_bounded_pass", False))
            admitted_ok = (
                admission_status == AdmissionStatus.ADMITTED.value and exact_admitted
            ) or (
                allow_bounded and admission_status == AdmissionStatus.ADMITTED_BOUNDED.value
            )
            passed = admitted_ok and runtime_error is None and (not solver_timed_out)
            if "target_primary" in task.metadata:
                target_val = float(task.metadata["target_primary"])
                priv["target_primary"] = target_val
                priv["observed_primary"] = primary_score
                if passed:
                    met_target = (
                        primary_score >= target_val if higher_is_better else primary_score <= target_val
                    )
                    if not met_target:
                        passed = False
                        if "OPTIMIZATION_TARGET_SHORTFALL" not in faults:
                            faults.append("OPTIMIZATION_TARGET_SHORTFALL")
            if passed and callable(pass_cond := task.metadata.get("pass_condition")):
                passed = bool(pass_cond(eval_out, metrics))

            promoted_library_tools: list[str] = []
            # Promote TIER1_CALIBRATED tools whenever the episode produced a Zone-C ADMITTED
            # (non-blocked, non-timed-out) outcome — even if an outer target_primary stretch goal
            # has not yet been surpassed on Gen 1, preserving verified executable capital for Gen 2/Val.
            if (
                admitted_ok
                and runtime_error is None
                and (not solver_timed_out)
                and auto_promote
                and harness.tool_library is not None
            ):
                for tool_rec in harness.journal.list_tools(domain_pack_id=pack.pack_id):
                    td = tool_rec.tool_digest
                    if (
                        td in preexisting_library_set
                        or harness.journal.is_tool_rolled_back(td)
                        or harness._is_library_revoked(td)
                    ):
                        continue
                    cert = harness.journal.get_latest_certificate(td, zone_c_digest=harness.zone_c_digest)
                    if cert is not None and cert.status == QualificationStatus.TIER1_CALIBRATED:
                        harness.tool_promote_to_library(tool_digest=td, task_id=task.task_id)
                        promoted_library_tools.append(td)

            tot = harness.journal.total_cost()
            forge_qual_calls = int(tot.forge_and_qual_oracle_calls)
            # tot.oracle_calls already includes forge_and_qual_oracle_calls in MetronHarness;
            # split cleanly so EpisodeCost.total_oracle_calls never double-counts.
            cost = EpisodeCost(
                oracle_calls=max(0, int(tot.oracle_calls) - forge_qual_calls),
                compute_sec=float(tot.compute_sec),
                wall_sec=wall_sec,
                input_tokens=extra_tokens_in,
                output_tokens=extra_tokens_out,
                forge_and_qual_calls=forge_qual_calls,
            )

            return EpisodeOutcome(
                task_id=task.task_id,
                gen_id=bundle.gen_id,
                bundle_digest=bundle.bundle_digest,
                passed=passed,
                primary_score=primary_score,
                higher_is_better=higher_is_better,
                secondary_metrics=secondary_metrics,
                faults=tuple(faults),
                cost=cost,
                artifacts_used=_dedup_strings(compiled.loaded_artifact_ids, agent_artifacts),
                privileged_feedback=priv,
                extra={
                    "domain": task.domain or pack.pack_id,
                    "domain_pack_id": pack.pack_id,
                    "spec_digest": sealed_spec.spec_digest,
                    "admission_status": admission_status,
                    "exact_rsi_admitted": exact_admitted,
                    "compiled_context_chars": compiled.total_chars,
                    "primary_metric_name": primary_key,
                    "library_tools_synced": synced_library_tools,
                    "library_tools_promoted": promoted_library_tools,
                    "timed_out": solver_timed_out,
                    **({"cli_telemetry": cli_telemetry} if cli_telemetry is not None else {}),
                },
            )
        finally:
            harness.close()
