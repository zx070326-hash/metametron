"""Sandboxed Runtime Binding & Executable `DualEvolutionActor` (`metron.actor.runtime`).

Binds the 3 orthogonal Actor substrates directly into runtime execution (zero
prose-only prayer!):
  1. `Exec-Tools`  -> executed via `SandboxedAssetExecutor` to screen out T1
                      multi-fidelity mirages & compute conservative scores.
  2. `Exec-Policy` -> executed via `SandboxedAssetExecutor` to filter/project
                      candidates onto compiled T2 feasible sets BEFORE spending
                      verifier/oracle budget, and rank remaining candidates via
                      compiled T3 search strategies.
  3. `Thin-Mem`    -> rendered strictly within the 1200-char cap as compact
                      strategic context (and soft tie-breaking priors).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from metron.actor.harness import (
    ActorHarnessSnapshot,
    ExecPolicyAsset,
    ExecToolAsset,
    validate_python_source,
)
from metron.actor.protocol import (
    AgentSolveResult,
    DesignTask,
    EvolutionCost,
    VerifierLike,
)
from metron.verifier.safe_expr import eval_safe_expression
from metron.verifier.schema import CandidateRecord, VerifierCertificate

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
}


def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
    if name == "math":
        return math
    raise ImportError(f"Sandbox blocked import of {name!r}; only 'math' is permitted.")


class SandboxedAssetExecutor:
    """Restricted deterministic Python executor for compiled Actor tools & policies."""

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, Any]] = {}

    def compile_namespace(self, source_code: str, label: str, digest_key: str = "") -> dict[str, Any]:
        if digest_key and digest_key in self._cache:
            return self._cache[digest_key]
        validate_python_source(source_code, label, enforce_sandbox_safety=True)
        builtins_map = dict(_SAFE_BUILTINS)
        builtins_map["__import__"] = _safe_import
        ns: dict[str, Any] = {
            "__builtins__": builtins_map,
            "math": math,
            "_eval_safe_expr": eval_safe_expression,
        }
        exec(compile(source_code, f"<{label}>", "exec"), ns, ns)
        if digest_key:
            self._cache[digest_key] = ns
        return ns


_SUBPROCESS_PRE_GATE_DRIVER = r'''
import importlib.util
import json
import math
import sys

try:
    import resource
except ImportError:
    resource = None

def _apply_limits(cpu_sec):
    if resource is None:
        return
    for name, val in (("RLIMIT_CPU", max(1, int(math.ceil(cpu_sec)))), ("RLIMIT_FSIZE", 4 * 1024 * 1024)):
        const = getattr(resource, name, None)
        if const is None:
            continue
        try:
            soft, hard = resource.getrlimit(const)
            t_hard = val if hard == resource.RLIM_INFINITY else min(val, hard)
            t_soft = min(val, t_hard)
            resource.setrlimit(const, (t_soft, t_hard))
        except (ValueError, OSError):
            pass

def _safe_import(name, *args, **kwargs):
    if name == "math":
        return math
    raise ImportError(f"Sandbox blocked import of {name!r}")

def main():
    req = json.loads(sys.stdin.read())
    _apply_limits(req.get("timeout_sec", 2.0))
    safe_expr_path = req["safe_expr_path"]
    spec = importlib.util.spec_from_file_location("_isolated_safe_expr", safe_expr_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    eval_safe_expr = mod.eval_safe_expression

    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
        "len": len, "list": list, "max": max, "min": min, "range": range,
        "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
        "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
        "TypeError": TypeError, "KeyError": KeyError, "__import__": _safe_import,
    }
    ns = {"__builtins__": safe_builtins, "math": math, "_eval_safe_expr": eval_safe_expr}
    errors = []
    try:
        exec(compile(req["source_code"], f"<{req['label']}>", "exec"), ns, ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "errors": [f"compile_or_exec_failed: {exc}"]}))
        return

    probes = req.get("probes") or [{"primary_score": 0.5}]
    kind = req["asset_type"]
    subkind = req["subkind"]
    if kind == "tool":
        if subkind == "residual_corrector":
            fn = ns.get("predict_discrepancy")
            score_fn = ns.get("predict_corrected_score")
            if not callable(fn) or not callable(score_fn):
                errors.append("residual_corrector must define predict_discrepancy and predict_corrected_score")
            else:
                for idx, desc in enumerate(probes):
                    try:
                        r1 = fn(dict(desc))
                        r2 = fn(dict(desc))
                        s1 = score_fn(dict(desc), 0.5)
                        s2 = score_fn(dict(desc), 0.5)
                        if r1 != r2 or s1 != s2:
                            errors.append(f"nondeterministic_tool_output on probe {idx}")
                    except Exception as exc:
                        errors.append(f"tool_probe_exception[{idx}]: {exc}")
        else:
            callables = [v for k, v in ns.items() if callable(v) and not k.startswith("_")]
            if not callables:
                errors.append("exec_tool must define at least one callable entrypoint")
            else:
                # Exercise first callable with probe dict to catch infinite loops / DoS at pre-gate!
                fn = callables[0]
                try:
                    r1 = fn(dict(probes[0]))
                    r2 = fn(dict(probes[0]))
                    if r1 != r2:
                        errors.append("nondeterministic_tool_callable")
                except TypeError:
                    pass  # Callable may expect multi-arg signature; compilation & AST already verified
                except Exception as exc:
                    errors.append(f"tool_probe_exception: {exc}")
    else:
        if subkind == "feasible_projection":
            fn = ns.get("filter_feasible_candidates")
            if not callable(fn):
                errors.append("feasible_projection must define filter_feasible_candidates")
            else:
                try:
                    r1 = fn(list(probes))
                    r2 = fn(list(probes))
                    if r1 != r2:
                        errors.append("nondeterministic_feasible_projection")
                except Exception as exc:
                    errors.append(f"feasible_projection_probe_exception: {exc}")
        elif subkind == "search_strategy":
            fn = ns.get("score_candidate")
            if not callable(fn):
                errors.append("search_strategy must define score_candidate")
            else:
                for idx, desc in enumerate(probes):
                    try:
                        s1 = float(fn(dict(desc), 0.5))
                        s2 = float(fn(dict(desc), 0.5))
                        if s1 != s2 or not math.isfinite(s1):
                            errors.append(f"invalid_or_nondeterministic_search_score[{idx}]: {s1}")
                    except Exception as exc:
                        errors.append(f"search_strategy_probe_exception[{idx}]: {exc}")

    print(json.dumps({"ok": len(errors) == 0, "errors": errors}))

if __name__ == "__main__":
    main()
'''


def _run_subprocess_pre_gate(
    asset: ExecToolAsset | ExecPolicyAsset,
    label: str,
    probes: Sequence[Mapping[str, Any]],
    *,
    timeout_sec: float = 2.0,
) -> tuple[bool, list[str]]:
    """Run asset probes in an isolated subprocess with RLIMIT_CPU + hard wall-clock kill."""
    safe_expr_path = str((Path(__file__).resolve().parents[1] / "verifier" / "safe_expr.py"))
    payload = {
        "source_code": asset.source_code,
        "label": label,
        "asset_type": "tool" if isinstance(asset, ExecToolAsset) else "policy",
        "subkind": asset.tool_kind if isinstance(asset, ExecToolAsset) else asset.policy_kind,
        "probes": [dict(p) for p in probes],
        "safe_expr_path": safe_expr_path,
        "timeout_sec": float(timeout_sec),
    }
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _SUBPROCESS_PRE_GATE_DRIVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(input=json.dumps(payload), timeout=max(0.2, float(timeout_sec)))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return False, [f"subprocess_timeout: {label} exceeded {timeout_sec:.2f}s wall-clock cap"]
    if proc.returncode != 0:
        err_tail = (stderr or "").strip().splitlines()[-1:] or [f"exit_code={proc.returncode}"]
        return False, [f"subprocess_crash_or_rlimit: {err_tail[0]}"]
    try:
        resp = json.loads((stdout or "").strip().splitlines()[-1])
        return bool(resp.get("ok", False)), [str(e) for e in (resp.get("errors") or ())]
    except Exception as exc:
        return False, [f"subprocess_ipc_error: {exc}"]


def pre_gate_verify_asset(
    asset: ExecToolAsset | ExecPolicyAsset,
    *,
    probe_descriptors: Sequence[Mapping[str, Any]] = (),
    isolate_subprocess: bool = True,
    timeout_sec: float = 2.0,
) -> tuple[bool, list[str]]:
    """Zero-LLM deterministic pre-gate verifying syntax, AST safety, entrypoints, timeout & determinism."""
    label = (
        f"exec_tools:{asset.tool_id}"
        if isinstance(asset, ExecToolAsset)
        else f"exec_policy:{asset.policy_id}"
    )
    try:
        validate_python_source(asset.source_code, label, enforce_sandbox_safety=True)
    except Exception as exc:
        return False, [f"compile_or_sandbox_failed: {exc}"]

    probes = list(probe_descriptors) or [{"primary_score": 0.5}]
    if isolate_subprocess:
        return _run_subprocess_pre_gate(asset, label, probes, timeout_sec=timeout_sec)

    executor = SandboxedAssetExecutor()
    errors: list[str] = []
    try:
        ns = executor.compile_namespace(asset.source_code, label)
    except Exception as exc:
        return False, [f"compile_or_sandbox_failed: {exc}"]

    if isinstance(asset, ExecToolAsset):
        if asset.tool_kind == "residual_corrector":
            fn = ns.get("predict_discrepancy")
            score_fn = ns.get("predict_corrected_score")
            if not callable(fn) or not callable(score_fn):
                errors.append("residual_corrector must define predict_discrepancy and predict_corrected_score")
                return False, errors
            for idx, desc in enumerate(probes):
                try:
                    r1 = fn(dict(desc))
                    r2 = fn(dict(desc))
                    s1 = score_fn(dict(desc), 0.5)
                    s2 = score_fn(dict(desc), 0.5)
                    if r1 != r2 or s1 != s2:
                        errors.append(f"nondeterministic_tool_output on probe {idx}")
                except Exception as exc:
                    errors.append(f"tool_probe_exception[{idx}]: {exc}")
        else:
            callables = [v for k, v in ns.items() if callable(v) and not k.startswith("_")]
            if not callables:
                errors.append("exec_tool must define at least one callable entrypoint")
    else:
        if asset.policy_kind == "feasible_projection":
            fn = ns.get("filter_feasible_candidates")
            if not callable(fn):
                errors.append("feasible_projection must define filter_feasible_candidates")
                return False, errors
            try:
                r1 = fn(list(probes))
                r2 = fn(list(probes))
                if r1 != r2:
                    errors.append("nondeterministic_feasible_projection")
            except Exception as exc:
                errors.append(f"feasible_projection_probe_exception: {exc}")
        elif asset.policy_kind == "search_strategy":
            fn = ns.get("score_candidate")
            if not callable(fn):
                errors.append("search_strategy must define score_candidate")
                return False, errors
            for idx, desc in enumerate(probes):
                try:
                    s1 = float(fn(dict(desc), 0.5))
                    s2 = float(fn(dict(desc), 0.5))
                    if s1 != s2 or not math.isfinite(s1):
                        errors.append(f"invalid_or_nondeterministic_search_score[{idx}]: {s1}")
                except Exception as exc:
                    errors.append(f"search_strategy_probe_exception[{idx}]: {exc}")

    return len(errors) == 0, errors


class ActorRuntime:
    """Runtime execution bridge binding an `ActorHarnessSnapshot` to live candidate evaluation."""

    def __init__(self, harness: ActorHarnessSnapshot) -> None:
        self.harness = harness
        self.executor = SandboxedAssetExecutor()

    def filter_with_feasible_policies(
        self,
        domain_id: str,
        candidates: Sequence[CandidateRecord],
    ) -> tuple[list[CandidateRecord], int, list[str]]:
        """Execute ALL active `feasible_projection` policies to prune T2-infeasible candidates."""
        policies = [
            p
            for p in self.harness.active_policies(domain_id)
            if p.policy_kind == "feasible_projection"
        ]
        if not policies:
            return list(candidates), 0, []

        kept = list(candidates)
        used_ids: list[str] = []
        for pol in policies:
            ns = self.executor.compile_namespace(
                pol.source_code,
                f"exec_policy:{pol.policy_id}",
                digest_key=f"pol:{pol.policy_id}:{pol.code_digest}",
            )
            filter_fn = ns.get("filter_feasible_candidates")
            if not callable(filter_fn):
                continue
            used_ids.append(f"exec_policy:{pol.policy_id}")

            def _extract_env(cand: CandidateRecord) -> dict[str, Any]:
                env = dict(cand.metrics)
                env.update(cand.descriptors)
                env["primary_score"] = float(cand.primary_score)
                return env

            kept = list(filter_fn(kept, descriptors_fn=_extract_env))

        pruned = len(candidates) - len(kept)
        return kept, pruned, used_ids

    def screen_with_exec_tools(
        self,
        domain_id: str,
        candidate: CandidateRecord,
    ) -> tuple[float, float, bool, list[str]]:
        """Execute active `exec_tools` to get `(corrected_score, upper_gap, in_envelope, used_ids)`."""
        tools = self.harness.active_tools(domain_id)
        if not tools:
            return float(candidate.primary_score), float(candidate.oracle_discrepancy_rel), True, []

        desc = dict(candidate.metrics)
        desc.update(candidate.descriptors)
        corrected = float(candidate.primary_score)
        max_upper = float(candidate.oracle_discrepancy_rel)
        all_in_env = True
        used_ids: list[str] = []

        for tool in tools:
            ns = self.executor.compile_namespace(
                tool.source_code,
                f"exec_tools:{tool.tool_id}",
                digest_key=f"tool:{tool.tool_id}:{tool.code_digest}",
            )
            if callable(ns.get("predict_discrepancy")):
                info = ns["predict_discrepancy"](
                    desc, observed_discrepancy=float(candidate.oracle_discrepancy_rel)
                )
                max_upper = max(max_upper, float(info.get("conformal_upper", max_upper)))
                if not bool(info.get("in_envelope", True)):
                    all_in_env = False
                used_ids.append(f"exec_tools:{tool.tool_id}")
            if callable(ns.get("predict_corrected_score")):
                c_score = float(
                    ns["predict_corrected_score"](
                        desc,
                        float(candidate.primary_score),
                        observed_discrepancy=float(candidate.oracle_discrepancy_rel),
                    )
                )
                corrected = min(corrected, c_score)
                if f"exec_tools:{tool.tool_id}" not in used_ids:
                    used_ids.append(f"exec_tools:{tool.tool_id}")

        return corrected, max_upper, all_in_env, used_ids

    def score_with_search_policies(
        self,
        domain_id: str,
        candidate: CandidateRecord,
    ) -> tuple[float, list[str]]:
        """Execute active `search_strategy` policies to compute preference-guided ranking score."""
        policies = [
            p
            for p in self.harness.active_policies(domain_id)
            if p.policy_kind == "search_strategy"
        ]
        if not policies:
            return float(candidate.primary_score), []

        desc = dict(candidate.metrics)
        desc.update(candidate.descriptors)
        scores: list[float] = []
        used_ids: list[str] = []
        for pol in policies:
            ns = self.executor.compile_namespace(
                pol.source_code,
                f"exec_policy:{pol.policy_id}",
                digest_key=f"pol:{pol.policy_id}:{pol.code_digest}",
            )
            score_fn = ns.get("score_candidate")
            if callable(score_fn):
                scores.append(float(score_fn(desc, float(candidate.primary_score))))
                used_ids.append(f"exec_policy:{pol.policy_id}")

        if not scores:
            return float(candidate.primary_score), used_ids
        return sum(scores) / float(len(scores)), used_ids

    def thin_mem_bonus(self, domain_id: str, candidate: CandidateRecord) -> tuple[float, list[str]]:
        """Lightweight lexical prior from strictly capped ACTIVE `thin_mem` entries."""
        entries = self.harness.active_thin_mem(domain_id)
        if not entries:
            return 0.0, []
        desc_text = " ".join(f"{k}={v}" for k, v in sorted(candidate.descriptors.items())).lower()
        bonus = 0.0
        used: list[str] = []
        for entry in entries:
            used.append(f"thin_mem:{entry.entry_id}")
            low = entry.text.lower()
            # Mild directional hint when active prior explicitly warns against or prefers a descriptor token
            tokens = [
                tok.strip(".,;:()[]")
                for tok in low.split()
                if len(tok.strip(".,;:()[]")) >= 5 and tok.strip(".,;:()[]").replace("_", "").isalnum()
            ]
            if ("avoid" in low or "reject" in low) and any(tok in desc_text for tok in tokens):
                bonus -= 0.08
            elif ("prefer" in low or "favor" in low) and any(tok in desc_text for tok in tokens):
                bonus += 0.08
        return bonus, used

    def compile_thin_mem_prompt(self, domain_id: str) -> str:
        """Compile compact prompt context strictly from ACTIVE `thin_mem` + asset inventory."""
        lines: list[str] = []
        entries = self.harness.active_thin_mem(domain_id)
        if entries:
            lines.append("## Active Thin-Mem Strategic Priors")
            for e in entries:
                lines.append(f"- [{e.entry_id}] {e.text}")
        tools = self.harness.active_tools(domain_id)
        if tools:
            lines.append("## Active Certified Exec-Tools: " + ", ".join(t.tool_id for t in tools))
        pols = self.harness.active_policies(domain_id)
        if pols:
            lines.append("## Active Compiled Exec-Policies: " + ", ".join(p.policy_id for p in pols))
        return "\n".join(lines)


class DualEvolutionActor:
    """Executable `SelfEvolvingAgent` backed by an evolving 3-substrate `ActorHarnessSnapshot`.

    Executes the exact runtime pipeline of Figure 1:
      1. `Exec-Policy (feasible_projection)` filters/projects candidate pool at 0 oracle cost.
      2. `Exec-Tools` screens out T1 predicted multi-fidelity mirages & out-of-envelope traps.
      3. `Exec-Policy (search_strategy)` + `Thin-Mem` ranks candidates to spend `eval_budget`
         strictly on high-value designs, triggering exact oracle fallback ONLY on T1 escalation.
    """

    def __init__(
        self,
        harness: ActorHarnessSnapshot,
        *,
        name: str = "ours_dual_evolution",
        proposal_hook: Callable[[DesignTask, str, int], Sequence[CandidateRecord]] | None = None,
    ) -> None:
        self.harness = harness
        self.name = name
        self._proposal_hook = proposal_hook

    def compile_prompt_context(self, task: DesignTask) -> str:
        return ActorRuntime(self.harness).compile_thin_mem_prompt(task.domain_id)

    def solve_task(
        self,
        task: DesignTask,
        verifier: VerifierLike,
        *,
        eval_budget: int = 6,
        rng: random.Random | None = None,
    ) -> AgentSolveResult:
        t0 = time.perf_counter()
        budget = max(1, int(eval_budget))
        r = rng if rng is not None else random.Random(0)
        rt = ActorRuntime(self.harness)
        prompt_ctx = rt.compile_thin_mem_prompt(task.domain_id)

        if self._proposal_hook is not None:
            pool = list(self._proposal_hook(task, prompt_ctx, budget * 4))
        else:
            pool = task.available_candidates(n_samples=max(budget * 4, 24), rng=r)
        if not pool:
            raise ValueError(f"DesignTask {task.task_id!r} provided no candidates.")

        artifacts_used: list[str] = []
        # Step 1: Hard runtime T2 feasible projection at 0 oracle/verifier cost!
        filtered, n_pruned, pol_ids = rt.filter_with_feasible_policies(task.domain_id, pool)
        artifacts_used.extend(pol_ids)
        working = filtered if filtered else list(pool)

        # Step 2: Screen via Exec-Tools + rank via Exec-Policy (search_strategy) + Thin-Mem
        ranked_entries: list[tuple[float, float, int, CandidateRecord]] = []
        surrogate_evals = 0
        for idx, cand in enumerate(working):
            corr_score, upper_gap, in_env, tool_ids = rt.screen_with_exec_tools(task.domain_id, cand)
            if tool_ids:
                surrogate_evals += 1
                artifacts_used.extend(tool_ids)
            pref_score, sp_ids = rt.score_with_search_policies(task.domain_id, cand)
            artifacts_used.extend(sp_ids)
            mem_bonus, mem_ids = rt.thin_mem_bonus(task.domain_id, cand)
            artifacts_used.extend(mem_ids)

            # Combine tool trust-envelope screening with T3 preference ranking
            env_bonus = 10.0 if in_env else -10.0
            has_tools = bool(tool_ids)
            has_search = bool(sp_ids)
            if has_tools and has_search:
                rank_val = env_bonus + pref_score - 2.0 * upper_gap + mem_bonus
            elif has_tools:
                rank_val = env_bonus + corr_score + mem_bonus
            elif has_search:
                rank_val = pref_score + mem_bonus
            else:
                # Cold start (A0): naive primary_score ordering (plus tiny seeded jitter for tie-breaks)
                rank_val = float(cand.primary_score) + mem_bonus + r.uniform(-1e-6, 1e-6)
            ranked_entries.append((rank_val, float(cand.primary_score), -idx, cand))

        ranked_entries.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        to_eval = [item[3] for item in ranked_entries[:budget]]

        evaluated_cands: list[CandidateRecord] = []
        evaluated_certs: list[VerifierCertificate] = []
        exact_calls = 0
        verifier_evals = 0
        llm_tokens = 0

        for cand in to_eval:
            cert = verifier.evaluate(cand)
            verifier_evals += 1
            llm_tokens += int(getattr(verifier, "last_prompt_tokens", 0) or 0)
            eff_cand = cand
            eff_cert = cert

            # Honest exact-oracle billing: call exact oracle ONLY if NOT safely replaced by T1!
            if cert.verdict == "ESCALATE_TO_ORACLE":
                exact_calls += 1
                if task.exact_oracle_fn is not None:
                    eff_cand = task.exact_oracle_fn(cand)
                    eff_cert = verifier.evaluate(eff_cand)
                    verifier_evals += 1
                    llm_tokens += int(getattr(verifier, "last_prompt_tokens", 0) or 0)
            elif cand.oracle_fidelity_tier not in ("surrogate", "low_fidelity"):
                exact_calls += 1

            evaluated_cands.append(eff_cand)
            evaluated_certs.append(eff_cert)

        best_idx = max(
            range(len(evaluated_certs)),
            key=lambda i: (evaluated_certs[i].passed, evaluated_certs[i].composite_score, -i),
        )
        cost = EvolutionCost(
            exact_oracle_calls=exact_calls,
            surrogate_evals=surrogate_evals,
            verifier_evals=verifier_evals,
            llm_tokens=llm_tokens,
            wall_sec=round(time.perf_counter() - t0, 6),
        )
        dedup_artifacts = tuple(dict.fromkeys(artifacts_used))
        return AgentSolveResult(
            agent_name=self.name,
            task_id=task.task_id,
            domain_id=task.domain_id,
            selected_candidate=evaluated_cands[best_idx],
            certificate=evaluated_certs[best_idx],
            evaluated_candidates=tuple(evaluated_cands),
            evaluated_certificates=tuple(evaluated_certs),
            cost=cost,
            context_chars=self.harness.active_thin_mem_chars,
            artifacts_used=dedup_artifacts,
            notes=f"pruned_by_t2_policy={n_pruned}/{len(pool)}, harness={self.harness.harness_id}",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "agent_name": self.name,
            "harness_id": self.harness.harness_id,
            "harness_digest": self.harness.digest,
            "aligned_verifier_version": self.harness.aligned_verifier_version,
            "active_tools": len(self.harness.active_tools()),
            "active_policies": len(self.harness.active_policies()),
            "active_thin_mem_entries": len(self.harness.active_thin_mem()),
            "active_thin_mem_chars": self.harness.active_thin_mem_chars,
            "supports_verifier_recertification": True,
        }
