"""Composable Multi-Role `solve.py` Orchestration Primitives.

Enables evolved `code/solve.py` programs to compose pure-Python multi-stage,
multi-role topologies (e.g. `explorer -> forger -> optimizer -> critic_auditor`)
under a SINGLE shared hard `RoleBudgetLedger` with zero YAML DSL bloat.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.outer.bundle import CompiledContext, HarnessBundle
from metron.outer.protocol import EpisodeCost, OuterTask

_MIRROR_OUTPUT_KEYS: tuple[str, ...] = (
    "answer",
    "raw_candidate",
    "evaluation",
    "tool_digest",
)


def _validate_non_negative_int_opt(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int or None, got {value!r}")
    return int(value)


def _validate_non_negative_float_opt(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite float or None, got {value!r}")
    fv = float(value)
    if (not math.isfinite(fv)) or fv < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float or None, got {value!r}")
    return fv


def _subtract_episode_cost(after: EpisodeCost, before: EpisodeCost) -> EpisodeCost:
    return EpisodeCost(
        oracle_calls=max(0, after.oracle_calls - before.oracle_calls),
        compute_sec=max(0.0, after.compute_sec - before.compute_sec),
        wall_sec=max(0.0, after.wall_sec - before.wall_sec),
        input_tokens=max(0, after.input_tokens - before.input_tokens),
        output_tokens=max(0, after.output_tokens - before.output_tokens),
        forge_and_qual_calls=max(0, after.forge_and_qual_calls - before.forge_and_qual_calls),
        meta_evolver_tokens=max(0, after.meta_evolver_tokens - before.meta_evolver_tokens),
    )


def _extract_stage_cost(stage_out: Mapping[str, Any], *, elapsed_wall: float) -> EpisodeCost:
    raw_cost = stage_out.get("cost")
    if isinstance(raw_cost, EpisodeCost):
        if raw_cost.wall_sec == 0.0 and elapsed_wall > 0.0:
            return EpisodeCost(
                oracle_calls=raw_cost.oracle_calls,
                compute_sec=raw_cost.compute_sec or elapsed_wall,
                wall_sec=elapsed_wall,
                input_tokens=raw_cost.input_tokens,
                output_tokens=raw_cost.output_tokens,
                forge_and_qual_calls=raw_cost.forge_and_qual_calls,
                meta_evolver_tokens=raw_cost.meta_evolver_tokens,
            )
        return raw_cost
    if isinstance(raw_cost, Mapping):
        c = EpisodeCost.from_dict(raw_cost)
        if c.wall_sec == 0.0 and elapsed_wall > 0.0:
            return EpisodeCost(
                oracle_calls=c.oracle_calls,
                compute_sec=c.compute_sec or elapsed_wall,
                wall_sec=elapsed_wall,
                input_tokens=c.input_tokens,
                output_tokens=c.output_tokens,
                forge_and_qual_calls=c.forge_and_qual_calls,
                meta_evolver_tokens=c.meta_evolver_tokens,
            )
        return c

    # Support lightweight inline cost fields on stage output dicts
    has_inline = any(
        k in stage_out
        for k in (
            "oracle_calls",
            "forge_and_qual_calls",
            "input_tokens",
            "output_tokens",
            "meta_evolver_tokens",
            "compute_sec",
            "wall_sec",
        )
    )
    if has_inline:
        c = EpisodeCost.from_dict(stage_out)
        if c.wall_sec == 0.0 and elapsed_wall > 0.0:
            return EpisodeCost(
                oracle_calls=c.oracle_calls,
                compute_sec=c.compute_sec or elapsed_wall,
                wall_sec=elapsed_wall,
                input_tokens=c.input_tokens,
                output_tokens=c.output_tokens,
                forge_and_qual_calls=c.forge_and_qual_calls,
                meta_evolver_tokens=c.meta_evolver_tokens,
            )
        return c

    return EpisodeCost(compute_sec=elapsed_wall, wall_sec=elapsed_wall)


class RoleBudgetLedger:
    """Single shared hard budget ledger enforced across all sub-roles inside one episode."""

    def __init__(
        self,
        total_oracle_budget: int | None = None,
        total_token_budget: int | None = None,
        total_wall_sec: float | None = None,
    ) -> None:
        self.total_oracle_budget = _validate_non_negative_int_opt(
            "total_oracle_budget", total_oracle_budget
        )
        self.total_token_budget = _validate_non_negative_int_opt(
            "total_token_budget", total_token_budget
        )
        self.total_wall_sec = _validate_non_negative_float_opt(
            "total_wall_sec", total_wall_sec
        )
        self.spend_by_role: dict[str, EpisodeCost] = {}

    def total_cost(self) -> EpisodeCost:
        acc = EpisodeCost()
        for c in self.spend_by_role.values():
            acc = acc + c
        return acc

    def remaining_oracle(self) -> int | None:
        if self.total_oracle_budget is None:
            return None
        return max(0, self.total_oracle_budget - self.total_cost().total_oracle_calls)

    def remaining_tokens(self) -> int | None:
        if self.total_token_budget is None:
            return None
        return max(0, self.total_token_budget - self.total_cost().total_tokens)

    def remaining_wall(self) -> float | None:
        if self.total_wall_sec is None:
            return None
        return max(0.0, self.total_wall_sec - self.total_cost().wall_sec)

    def charge(self, role: str, cost: EpisodeCost) -> EpisodeCost:
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string.")
        if not isinstance(cost, EpisodeCost):
            raise TypeError(f"cost must be an EpisodeCost, got {type(cost).__name__}")
        if (
            cost.oracle_calls < 0
            or cost.forge_and_qual_calls < 0
            or cost.input_tokens < 0
            or cost.output_tokens < 0
            or cost.meta_evolver_tokens < 0
            or (not math.isfinite(cost.compute_sec))
            or cost.compute_sec < 0.0
            or (not math.isfinite(cost.wall_sec))
            or cost.wall_sec < 0.0
        ):
            raise ValueError(f"Negative or non-finite EpisodeCost rejected: {cost!r}")

        prev = self.spend_by_role.get(role, EpisodeCost())
        self.spend_by_role[role] = prev + cost
        return self.total_cost()

    def check_can_run(
        self,
        role: str,
        planned_oracle: int = 0,
        planned_tokens: int = 0,
        planned_wall_sec: float = 0.0,
    ) -> tuple[bool, str]:
        if isinstance(planned_oracle, bool) or int(planned_oracle) < 0:
            raise ValueError(f"planned_oracle must be >= 0, got {planned_oracle!r}")
        if isinstance(planned_tokens, bool) or int(planned_tokens) < 0:
            raise ValueError(f"planned_tokens must be >= 0, got {planned_tokens!r}")
        if (
            isinstance(planned_wall_sec, bool)
            or (not math.isfinite(float(planned_wall_sec)))
            or float(planned_wall_sec) < 0.0
        ):
            raise ValueError(f"planned_wall_sec must be finite >= 0.0, got {planned_wall_sec!r}")

        rem_oracle = self.remaining_oracle()
        if rem_oracle is not None:
            if rem_oracle <= 0 or (planned_oracle > 0 and planned_oracle > rem_oracle):
                return (
                    False,
                    f"oracle_budget_exhausted for role '{role}' "
                    f"(remaining={rem_oracle}, planned={planned_oracle})",
                )

        rem_tokens = self.remaining_tokens()
        if rem_tokens is not None:
            if rem_tokens <= 0 or (planned_tokens > 0 and planned_tokens > rem_tokens):
                return (
                    False,
                    f"token_budget_exhausted for role '{role}' "
                    f"(remaining={rem_tokens}, planned={planned_tokens})",
                )

        rem_wall = self.remaining_wall()
        if rem_wall is not None:
            if rem_wall <= 1e-12 or (planned_wall_sec > 0.0 and planned_wall_sec > rem_wall + 1e-12):
                return (
                    False,
                    f"wall_budget_exhausted for role '{role}' "
                    f"(remaining={rem_wall:.4f}s, planned={planned_wall_sec:.4f}s)",
                )

        return True, "ok"

    def summary(self) -> dict[str, Any]:
        tot = self.total_cost()
        can_continue, status_msg = self.check_can_run("_summary")
        return {
            "limits": {
                "total_oracle_budget": self.total_oracle_budget,
                "total_token_budget": self.total_token_budget,
                "total_wall_sec": self.total_wall_sec,
            },
            "total_cost": tot.to_dict(),
            "remaining": {
                "oracle_calls": self.remaining_oracle(),
                "tokens": self.remaining_tokens(),
                "wall_sec": self.remaining_wall(),
            },
            "spend_by_role": {r: c.to_dict() for r, c in self.spend_by_role.items()},
            "exhausted": not can_continue,
            "status": status_msg,
        }


@dataclass(frozen=True)
class StageSpec:
    """Pure Python declaration for one role stage in a staged solve.py pipeline."""

    role: str
    max_oracle_calls: int | None = None
    max_tokens: int | None = None
    max_wall_sec: float | None = None
    stop_on_pass: bool = True
    required: bool = False
    condition: Callable[[dict[str, Any]], bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("StageSpec.role must be a non-empty string.")
        object.__setattr__(self, "role", self.role.strip())
        object.__setattr__(
            self,
            "max_oracle_calls",
            _validate_non_negative_int_opt("max_oracle_calls", self.max_oracle_calls),
        )
        object.__setattr__(
            self,
            "max_tokens",
            _validate_non_negative_int_opt("max_tokens", self.max_tokens),
        )
        object.__setattr__(
            self,
            "max_wall_sec",
            _validate_non_negative_float_opt("max_wall_sec", self.max_wall_sec),
        )
        object.__setattr__(self, "stop_on_pass", bool(self.stop_on_pass))
        object.__setattr__(self, "required", bool(self.required))


@dataclass(frozen=True)
class StageTrace:
    """Execution record for a single stage inside a staged multi-role episode."""

    role: str
    status: str
    passed: bool | None = None
    cost: EpisodeCost = field(default_factory=EpisodeCost)
    wall_sec: float = 0.0
    reason: str = "ok"
    output_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "status": self.status,
            "passed": self.passed,
            "cost": self.cost.to_dict(),
            "wall_sec": float(self.wall_sec),
            "reason": self.reason,
            "output_keys": list(self.output_keys),
        }


@dataclass(frozen=True)
class OrchestraTrace:
    """Structured end-to-end trace produced by `run_staged_orchestra`."""

    final_output: dict[str, Any]
    passed: bool
    stage_traces: tuple[StageTrace, ...]
    total_cost: EpisodeCost
    budget_summary: dict[str, Any]
    stopped_early: bool
    stop_reason: str = "completed"
    budget_exhausted_at_stage: str | None = None
    artifacts_used: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "final_output": dict(self.final_output),
            "passed": bool(self.passed),
            "stage_traces": [st.to_dict() for st in self.stage_traces],
            "total_cost": self.total_cost.to_dict(),
            "cost": self.total_cost.to_dict(),
            "budget_summary": dict(self.budget_summary),
            "stopped_early": bool(self.stopped_early),
            "stop_reason": self.stop_reason,
            "budget_exhausted_at_stage": self.budget_exhausted_at_stage,
            "artifacts_used": list(self.artifacts_used),
        }
        for key in _MIRROR_OUTPUT_KEYS:
            if key in self.final_output and key not in out:
                out[key] = self.final_output[key]
        return out


def _effective_stage_budget(stage: StageSpec, ledger: RoleBudgetLedger) -> dict[str, Any]:
    def _min_opt(a: Any, b: Any) -> Any:
        if a is None:
            return b
        if b is None:
            return a
        return min(a, b)

    return {
        "max_oracle_calls": _min_opt(stage.max_oracle_calls, ledger.remaining_oracle()),
        "max_tokens": _min_opt(stage.max_tokens, ledger.remaining_tokens()),
        "max_wall_sec": _min_opt(stage.max_wall_sec, ledger.remaining_wall()),
    }


def _invoke_role_runner(
    runner: Callable[..., dict[str, Any]],
    *,
    task: OuterTask,
    compiled_context: CompiledContext,
    bundle: HarnessBundle,
    workdir: Path,
    state: dict[str, Any],
    ledger: RoleBudgetLedger,
    stage_budget: dict[str, Any],
) -> dict[str, Any]:
    """Invoke a role runner flexibly across common pure-Python calling conventions."""
    sig = inspect.signature(runner)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)

    all_kwargs: dict[str, Any] = {
        "task": task,
        "compiled_context": compiled_context,
        "bundle": bundle,
        "workdir": workdir,
        "state": state,
        "ledger": ledger,
        "stage_budget": stage_budget,
    }
    if has_var_kw:
        res = runner(**all_kwargs)
    else:
        kw_only = [p for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]
        pos_params = [
            p
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not pos_params and kw_only:
            filtered = {p.name: all_kwargs[p.name] for p in kw_only if p.name in all_kwargs}
            res = runner(**filtered)
        elif len(pos_params) == 1 and not has_var_pos and pos_params[0].name == "state":
            res = runner(state)
        else:
            # Prefer matching by parameter name when all required params match canonical names
            canonical_names = set(all_kwargs.keys())
            if pos_params and all(
                p.name in canonical_names or p.default is not inspect.Parameter.empty
                for p in params
            ):
                filtered = {p.name: all_kwargs[p.name] for p in params if p.name in all_kwargs}
                res = runner(**filtered)
            else:
                positional_pool = (task, compiled_context, bundle, workdir, state, ledger)
                n_args = len(positional_pool) if has_var_pos else min(len(pos_params), len(positional_pool))
                res = runner(*positional_pool[:n_args])

    if not isinstance(res, Mapping):
        return {"answer": res}
    return dict(res)


def run_staged_orchestra(
    *,
    task: OuterTask,
    compiled_context: CompiledContext,
    bundle: HarnessBundle,
    workdir: Path,
    stages: Sequence[StageSpec],
    role_runners: Mapping[str, Callable[..., dict[str, Any]]],
    ledger: RoleBudgetLedger,
) -> dict[str, Any]:
    """Execute composable multi-role stages under a single shared hard `RoleBudgetLedger`.

    Semantics:
      - Executes `stages` sequentially, passing accumulated `state` scratchpad forward.
      - Skips a stage when `stage.condition(state)` returns `False`.
      - Halts cleanly with `stop_reason="budget_exhausted_at_stage"` whenever the shared
        `RoleBudgetLedger` is exhausted, never overrunning hard budget limits.
      - Honors `stop_on_pass=True` when a stage sets `result["passed"] = True`, skipping
        subsequent optional stages while STILL running any later `required=True` stage
        (such as an independent `critic_auditor`).
    """
    ep_dir = Path(workdir).resolve()
    ep_dir.mkdir(parents=True, exist_ok=True)

    loaded_artifacts = list(getattr(compiled_context, "loaded_artifact_ids", ()))
    state: dict[str, Any] = {
        "task_id": getattr(task, "task_id", ""),
        "domain": getattr(task, "domain", ""),
        "outputs": {},
        "history": [],
        "artifacts_used": list(loaded_artifacts),
        "ledger": ledger,
    }

    stage_traces: list[StageTrace] = []
    final_output: dict[str, Any] = {}
    final_passed = False
    early_passed = False
    stopped_early = False
    stop_reason = "completed"
    budget_exhausted_at_stage: str | None = None

    for idx, stage in enumerate(stages):
        if early_passed and not stage.required:
            stopped_early = True
            stage_traces.append(
                StageTrace(
                    role=stage.role,
                    status="skipped_early_stop",
                    passed=None,
                    cost=EpisodeCost(),
                    wall_sec=0.0,
                    reason="prior_stage_passed_with_stop_on_pass",
                )
            )
            continue

        if stage.condition is not None and not bool(stage.condition(state)):
            stage_traces.append(
                StageTrace(
                    role=stage.role,
                    status="skipped_condition",
                    passed=None,
                    cost=EpisodeCost(),
                    wall_sec=0.0,
                    reason="condition_returned_false",
                )
            )
            continue

        can_run, budget_msg = ledger.check_can_run(stage.role, planned_oracle=0)
        if not can_run:
            stopped_early = True
            stop_reason = "budget_exhausted_at_stage"
            budget_exhausted_at_stage = stage.role
            blocks_required = any(s.required for s in stages[idx:])
            if blocks_required:
                final_passed = False
                final_output["passed"] = False
            stage_traces.append(
                StageTrace(
                    role=stage.role,
                    status="budget_exhausted",
                    passed=(False if stage.required else None),
                    cost=EpisodeCost(),
                    wall_sec=0.0,
                    reason=budget_msg,
                )
            )
            break

        if stage.role not in role_runners:
            raise KeyError(
                f"No role runner registered for stage role {stage.role!r}. "
                f"Available roles: {sorted(role_runners.keys())}"
            )

        stage_budget = _effective_stage_budget(stage, ledger)
        state["stage_budget"] = stage_budget

        before_role_cost = ledger.spend_by_role.get(stage.role, EpisodeCost())
        t0 = time.perf_counter()
        stage_out = _invoke_role_runner(
            role_runners[stage.role],
            task=task,
            compiled_context=compiled_context,
            bundle=bundle,
            workdir=ep_dir,
            state=state,
            ledger=ledger,
            stage_budget=stage_budget,
        )
        elapsed_wall = time.perf_counter() - t0
        after_role_cost = ledger.spend_by_role.get(stage.role, EpisodeCost())

        runner_charged = after_role_cost != before_role_cost
        if runner_charged and "cost" not in stage_out:
            stage_cost = _subtract_episode_cost(after_role_cost, before_role_cost)
            if stage_cost.wall_sec == 0.0 and elapsed_wall > 0.0:
                ledger.charge(
                    stage.role, EpisodeCost(compute_sec=elapsed_wall, wall_sec=elapsed_wall)
                )
                stage_cost = _subtract_episode_cost(
                    ledger.spend_by_role[stage.role], before_role_cost
                )
        else:
            stage_cost = _extract_stage_cost(stage_out, elapsed_wall=elapsed_wall)
            ledger.charge(stage.role, stage_cost)

        # Update shared scratchpad state for downstream roles
        state["outputs"][stage.role] = stage_out
        state["last_role"] = stage.role
        state["last_output"] = stage_out
        if isinstance(stage_out.get("state_updates"), Mapping):
            for k, v in stage_out["state_updates"].items():
                if k not in ("outputs", "history", "ledger"):
                    state[k] = v

        stage_artifacts = stage_out.get("artifacts_used", ())
        if isinstance(stage_artifacts, str):
            stage_artifacts = (stage_artifacts,)
        for art in stage_artifacts:
            s_art = str(art)
            if s_art and s_art not in state["artifacts_used"]:
                state["artifacts_used"].append(s_art)

        raw_passed = stage_out.get("passed")
        stage_passed: bool | None = bool(raw_passed) if raw_passed is not None else None
        if stage_passed is not None:
            final_passed = stage_passed

        final_output.update(stage_out)
        if stage_passed is not None:
            final_output["passed"] = stage_passed
        state["history"].append(
            {
                "role": stage.role,
                "passed": stage_passed,
                "cost": stage_cost.to_dict(),
            }
        )
        stage_traces.append(
            StageTrace(
                role=stage.role,
                status="executed",
                passed=stage_passed,
                cost=stage_cost,
                wall_sec=elapsed_wall,
                reason=str(stage_out.get("reason", "ok")),
                output_keys=tuple(sorted(str(k) for k in stage_out.keys())),
            )
        )

        if stage.stop_on_pass and stage_passed is True:
            early_passed = True

    if stop_reason == "completed" and stopped_early:
        stop_reason = "stopped_early_on_pass"

    trace = OrchestraTrace(
        final_output=final_output,
        passed=final_passed,
        stage_traces=tuple(stage_traces),
        total_cost=ledger.total_cost(),
        budget_summary=ledger.summary(),
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        budget_exhausted_at_stage=budget_exhausted_at_stage,
        artifacts_used=tuple(state["artifacts_used"]),
    )
    return trace.to_dict()
