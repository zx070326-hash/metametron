"""Bare-LLM adversarial probe protocol, CLI runner, heuristic prober, and physics calibrator.

Provides:
  - `BareLLMProbe`: protocol returning `(pass_rate, shots, details)`
  - `CLIBareLLMProbe`: invokes an external LLM CLI (e.g. `codex exec` or custom template) in
    strictly bare single-pass zero-tool mode inside an empty temp directory
  - `HeuristicBareProber`: deterministic zero-dependency textbook/heuristic prober for offline
    reproducible testing
  - `PhysicsDifficultyCalibrator`: zero-LLM objective probe measuring `random_pass_rate`,
    `simple_opt_gap` (tiny-budget 20-eval gradient-free search shortfall), and
    `perturbation_drop_rel`
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Protocol

from metron.generator.verifier_audit import (
    _collect_continuous_leaves,
    _sample_schema_node,
    _set_nested,
    generate_neighborhood_perturbations,
    run_verifier_on_candidates,
    sample_random_candidates,
)


class BareLLMProbe(Protocol):
    """Protocol for single-pass, zero-tool bare-LLM difficulty probing."""

    backend_name: str

    def probe(
        self,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        *,
        shots: int = 4,
        seed: int = 42,
    ) -> tuple[float, int, dict[str, Any]]:
        """Run `shots` bare attempts and return `(pass_rate, shots, details)`."""
        ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the final valid JSON object from an LLM text response."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()

    # 1. Direct JSON parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # 2. Fenced JSON blocks (prefer last valid block in case model showed scratch reasoning)
    fenced_matches = _FENCE_RE.findall(stripped)
    for block in reversed(fenced_matches):
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    # 3. Balanced top-level `{ ... }` scan (reverse order to pick final answer object)
    candidates: list[str] = []
    depth = 0
    start_idx = -1
    in_str = False
    escape = False
    for idx, ch in enumerate(stripped):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    candidates.append(stripped[start_idx : idx + 1])
                    start_idx = -1

    for snippet in reversed(candidates):
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def build_bare_llm_prompt(
    problem_statement: str,
    candidate_schema: dict[str, Any],
    *,
    shot_index: int = 0,
) -> str:
    """Build a strictly method-neutral, zero-tool single-pass prompt for bare LLM probing."""
    schema_json = json.dumps(candidate_schema, indent=2, sort_keys=True)
    return (
        "You are solving a metamaterial physics and engineering design problem in a single pass "
        "WITHOUT any external tools, calculators, code execution, or file access.\n"
        "Do NOT invoke shell commands, Python, or file tools. Reason solely from physics principles "
        "and output ONLY a single valid JSON object matching the required `candidate_schema` below "
        "(no markdown commentary outside the JSON object).\n\n"
        f"[Attempt #{shot_index + 1}]\n\n"
        f"{problem_statement}\n\n"
        f"### Required Output JSON Schema (`candidate_schema`)\n"
        f"```json\n{schema_json}\n```\n\n"
        "Respond with ONLY the JSON object."
    )


class CLIBareLLMProbe:
    """Invokes a real external LLM CLI (e.g. `codex exec` or custom template) in bare zero-tool mode."""

    def __init__(
        self,
        *,
        command_template: list[str] | None = None,
        backend_name: str = "cli_bare_llm",
        timeout_sec: float = 90.0,
        verify_timeout_sec: float = 15.0,
        env_overrides: dict[str, str] | None = None,
        pass_prompt_via_stdin: bool = False,
    ) -> None:
        if command_template is not None:
            self.command_template = list(command_template)
        else:
            from metron.generator.coding_agent_probe import _resolve_codex_bin

            self.command_template = [
                _resolve_codex_bin(),
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--trust",
                "--sandbox",
                "read-only",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "-c",
                'model_reasoning_effort="low"',
                "{prompt}",
            ]
        self.backend_name = backend_name
        self.timeout_sec = float(timeout_sec)
        self.verify_timeout_sec = float(verify_timeout_sec)
        self.env_overrides = dict(env_overrides or {})
        self.pass_prompt_via_stdin = bool(pass_prompt_via_stdin)

    def _run_single_cli_shot(self, prompt: str) -> tuple[str, str | None]:
        cmd = [arg.replace("{prompt}", prompt) for arg in self.command_template]
        use_stdin = self.pass_prompt_via_stdin and ("{prompt}" not in " ".join(self.command_template))
        env = dict(os.environ)
        env.update(self.env_overrides)

        with tempfile.TemporaryDirectory(prefix="bare_llm_probe_") as tmpdir:
            try:
                run_kwargs: dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "timeout": self.timeout_sec,
                    "cwd": tmpdir,
                    "env": env,
                    "check": False,
                }
                if use_stdin:
                    run_kwargs["input"] = prompt
                else:
                    run_kwargs["stdin"] = subprocess.DEVNULL
                proc = subprocess.run(cmd, **run_kwargs)
            except FileNotFoundError as exc:
                return "", f"CLI binary not found: {exc}"
            except subprocess.TimeoutExpired:
                return "", f"CLI timed out after {self.timeout_sec:.1f}s"
            except Exception as exc:
                return "", f"CLI execution error: {type(exc).__name__}: {exc}"

        if proc.returncode != 0 and not proc.stdout.strip():
            err_msg = (proc.stderr or "").strip()[:300]
            return "", f"CLI exited {proc.returncode}: {err_msg}"
        return proc.stdout, None

    def probe(
        self,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        *,
        shots: int = 4,
        seed: int = 42,
    ) -> tuple[float, int, dict[str, Any]]:
        n_shots = max(1, int(shots))
        parsed_candidates: list[dict[str, Any]] = []
        parsed_indices: list[int] = []
        shot_records: list[dict[str, Any]] = []

        for idx in range(n_shots):
            prompt = build_bare_llm_prompt(problem_statement, candidate_schema, shot_index=idx)
            raw_out, err = self._run_single_cli_shot(prompt)
            if err is not None:
                shot_records.append(
                    {"shot": idx, "parsed": False, "passed": False, "error": err}
                )
                continue
            cand = extract_json_object(raw_out)
            if cand is None:
                shot_records.append(
                    {
                        "shot": idx,
                        "parsed": False,
                        "passed": False,
                        "error": "failed to extract valid JSON candidate",
                        "raw_excerpt": raw_out.strip()[:200],
                    }
                )
                continue
            parsed_indices.append(len(shot_records))
            parsed_candidates.append(cand)
            shot_records.append({"shot": idx, "parsed": True, "passed": False})

        passed_count = 0
        if parsed_candidates:
            evals = run_verifier_on_candidates(
                verifier_source,
                parsed_candidates,
                timeout_sec=self.verify_timeout_sec,
            )
            for rec_idx, ev in zip(parsed_indices, evals):
                ok_pass = bool(ev["ok"] and ev["passed"])
                if ok_pass:
                    passed_count += 1
                shot_records[rec_idx]["passed"] = ok_pass
                shot_records[rec_idx]["primary_score"] = ev["primary_score"]
                shot_records[rec_idx]["min_margin"] = ev["min_margin"]
                if ev["error"]:
                    shot_records[rec_idx]["error"] = ev["error"]

        pass_rate = passed_count / float(n_shots)
        details = {
            "backend": self.backend_name,
            "passed_shots": passed_count,
            "parsed_shots": len(parsed_candidates),
            "shots": shot_records,
        }
        return pass_rate, n_shots, details


class HeuristicBareProber:
    """Deterministic zero-LLM textbook/heuristic bare prober for reproducible testing."""

    backend_name: str = "heuristic_bare_prober"

    def __init__(self, *, verify_timeout_sec: float = 12.0) -> None:
        self.verify_timeout_sec = float(verify_timeout_sec)

    def _make_heuristic_guess(
        self,
        schema_node: dict[str, Any],
        shot_idx: int,
        rng: random.Random,
        key_name: str = "",
    ) -> Any:
        if "enum" in schema_node and isinstance(schema_node["enum"], list) and schema_node["enum"]:
            choices = schema_node["enum"]
            return choices[(shot_idx + rng.randint(0, len(choices) - 1)) % len(choices)]

        ntype = schema_node.get("type", "object")
        if ntype == "object":
            props = schema_node.get("properties", {})
            return {
                k: self._make_heuristic_guess(sub, shot_idx, rng, key_name=k)
                for k, sub in props.items()
            }

        if ntype == "array":
            n = int(schema_node.get("minItems", schema_node.get("maxItems", 1)))
            item_schema = schema_node.get("items", {"type": "number", "minimum": 0.0, "maximum": 1.0})
            if isinstance(item_schema, dict) and "enum" in item_schema:
                choices = item_schema["enum"]
                # Classic textbook guess: alternating high/low enum entries
                i0 = shot_idx % len(choices)
                i1 = (len(choices) - 1 - shot_idx) % len(choices)
                return [choices[i0 if j % 2 == 0 else i1] for j in range(n)]
            return [
                self._make_heuristic_guess(item_schema, shot_idx + j, rng, key_name=key_name)
                for j in range(n)
            ]

        if ntype == "integer":
            lo = int(schema_node.get("minimum", 0))
            hi = int(schema_node.get("maximum", lo + 10))
            frac = [0.5, 0.35, 0.65, 0.25][shot_idx % 4]
            return int(round(lo + frac * (hi - lo)))

        if ntype == "number":
            lo = float(schema_node.get("minimum", 0.0))
            hi = float(schema_node.get("maximum", lo + 1.0))
            base_frac = [0.50, 0.32, 0.68, 0.42][shot_idx % 4]
            jitter = rng.uniform(-0.08, 0.08)
            frac = min(0.95, max(0.05, base_frac + jitter))
            return round(lo + frac * (hi - lo), 4)

        return _sample_schema_node(schema_node, "midpoint", rng)

    def probe(
        self,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        *,
        shots: int = 4,
        seed: int = 42,
    ) -> tuple[float, int, dict[str, Any]]:
        n_shots = max(1, int(shots))
        rng = random.Random(seed + 7919)
        guesses = [
            self._make_heuristic_guess(candidate_schema, idx, rng)
            for idx in range(n_shots)
        ]
        evals = run_verifier_on_candidates(
            verifier_source,
            guesses,
            timeout_sec=self.verify_timeout_sec,
        )
        passed_count = sum(1 for ev in evals if ev["ok"] and ev["passed"])
        error_count = sum(1 for ev in evals if not ev["ok"])
        pass_rate = passed_count / float(n_shots)
        details = {
            "backend": self.backend_name,
            "passed_shots": passed_count,
            "error_shots": error_count,
            "shots": [
                {
                    "shot": i,
                    "passed": bool(ev["ok"] and ev["passed"]),
                    "primary_score": ev["primary_score"],
                    "min_margin": ev["min_margin"],
                    **({"error": ev["error"]} if ev.get("error") else {}),
                }
                for i, ev in enumerate(evals)
            ],
        }
        return pass_rate, n_shots, details


# ---------------------------------------------------------------------------
# Zero-LLM Objective Physics Difficulty Calibrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsCalibrationResult:
    """Objective difficulty measurements independent of any LLM."""

    random_pass_rate: float
    simple_opt_gap: float
    perturbation_drop_rel: float
    simple_opt_passed: bool
    details: dict[str, Any] = field(default_factory=dict)


class PhysicsDifficultyCalibrator:
    """Measures objective non-LLM difficulty: random pass rate, tiny-budget local opt gap, & tolerance drop."""

    def __init__(
        self,
        *,
        random_samples: int = 64,
        local_opt_budget: int = 20,
        timeout_sec: float = 15.0,
    ) -> None:
        self.random_samples = int(random_samples)
        self.local_opt_budget = max(6, int(local_opt_budget))
        self.timeout_sec = float(timeout_sec)

    def _mutate_candidate(
        self,
        candidate_schema: dict[str, Any],
        base: dict[str, Any],
        rng: random.Random,
        step_frac: float = 0.10,
    ) -> dict[str, Any]:
        cand = copy.deepcopy(base)
        leaves = _collect_continuous_leaves(candidate_schema, cand)
        for path, val, lo, hi in leaves:
            span = hi - lo if math.isfinite(hi - lo) else 1.0
            delta = rng.uniform(-step_frac, step_frac) * span
            _set_nested(cand, path, min(hi, max(lo, val + delta)))
        return cand

    def calibrate(
        self,
        verifier_source: str,
        candidate_schema: dict[str, Any],
        witness_solution: dict[str, Any],
        *,
        witness_report: dict[str, Any] | None = None,
        precomputed_random_pass_rate: float | None = None,
        seed: int = 42,
    ) -> PhysicsCalibrationResult:
        rng = random.Random(seed + 4242)

        # 1. Uniform random feasibility density (reuse audit sample if provided)
        if precomputed_random_pass_rate is not None:
            random_pass_rate = float(precomputed_random_pass_rate)
        else:
            rand_cands = sample_random_candidates(candidate_schema, self.random_samples, seed=seed)
            rand_evals = run_verifier_on_candidates(
                verifier_source,
                rand_cands,
                timeout_sec=self.timeout_sec,
            )
            r_pass = sum(1 for r in rand_evals if r["ok"] and r["passed"])
            random_pass_rate = r_pass / float(max(1, len(rand_evals)))

        # 2. Tiny-budget gradient-free baseline (half initial exploration + half local refinement)
        n_init = max(4, self.local_opt_budget // 2)
        n_local = max(2, self.local_opt_budget - n_init)

        init_cands = [_sample_schema_node(candidate_schema, "midpoint", rng)]
        init_cands.extend(sample_random_candidates(candidate_schema, n_init - 1, seed=seed + 901))
        init_evals = run_verifier_on_candidates(
            verifier_source,
            init_cands,
            timeout_sec=self.timeout_sec,
        )

        best_idx = 0
        best_margin = -1e9
        best_passed = False
        best_score = -1e9
        for i, ev in enumerate(init_evals):
            if ev["ok"] and ev["min_margin"] is not None:
                m = float(ev["min_margin"])
                s = float(ev["primary_score"]) if ev["primary_score"] is not None else 0.0
                if ev["passed"] and not best_passed:
                    best_passed = True
                    best_margin = m
                    best_score = s
                    best_idx = i
                elif (ev["passed"] == best_passed) and (m > best_margin):
                    best_margin = m
                    best_score = s
                    best_idx = i

        if not best_passed:
            best_seed_cand = init_cands[best_idx]
            local_cands = [
                self._mutate_candidate(candidate_schema, best_seed_cand, rng, step_frac=0.08 + 0.02 * (j % 3))
                for j in range(n_local)
            ]
            local_evals = run_verifier_on_candidates(
                verifier_source,
                local_cands,
                timeout_sec=self.timeout_sec,
            )
            for ev in local_evals:
                if ev["ok"] and ev["min_margin"] is not None:
                    m = float(ev["min_margin"])
                    s = float(ev["primary_score"]) if ev["primary_score"] is not None else 0.0
                    if ev["passed"]:
                        best_passed = True
                        best_margin = max(best_margin, m)
                        best_score = max(best_score, s)
                    elif not best_passed and m > best_margin:
                        best_margin = m
                        best_score = s

        if best_passed:
            simple_opt_gap = 0.0
        else:
            simple_opt_gap = float(max(0.01, min(10.0, -best_margin if best_margin > -1e8 else 1.0)))

        # 3. Relative performance drop under manufacturing perturbations
        perturbation_drop_rel = 0.0
        if isinstance(witness_report, dict):
            nom = witness_report.get("nominal_score")
            wc = witness_report.get("worst_case_score")
            if (
                isinstance(nom, (int, float))
                and isinstance(wc, (int, float))
                and math.isfinite(float(nom))
                and math.isfinite(float(wc))
            ):
                perturbation_drop_rel = max(0.0, (float(nom) - float(wc)) / max(abs(float(nom)), 1e-6))
            else:
                perturbation_drop_rel = self._estimate_perturbation_drop(
                    verifier_source, candidate_schema, witness_solution, seed=seed
                )
        else:
            perturbation_drop_rel = self._estimate_perturbation_drop(
                verifier_source, candidate_schema, witness_solution, seed=seed
            )

        return PhysicsCalibrationResult(
            random_pass_rate=round(random_pass_rate, 6),
            simple_opt_gap=round(simple_opt_gap, 6),
            perturbation_drop_rel=round(float(perturbation_drop_rel), 6),
            simple_opt_passed=best_passed,
            details={
                "local_opt_budget": self.local_opt_budget,
                "simple_opt_best_margin": round(float(best_margin if best_margin > -1e8 else -1.0), 6),
                "simple_opt_best_score": round(float(best_score if best_score > -1e8 else 0.0), 6),
            },
        )

    def _estimate_perturbation_drop(
        self,
        verifier_source: str,
        candidate_schema: dict[str, Any],
        witness_solution: dict[str, Any],
        *,
        seed: int = 42,
    ) -> float:
        perts = generate_neighborhood_perturbations(
            candidate_schema,
            witness_solution,
            rel_eps=0.05,
            max_coord_dims=4,
            n_joint_samples=2,
            seed=seed,
        )
        batch = [witness_solution] + [c for _, c in perts]
        evals = run_verifier_on_candidates(verifier_source, batch, timeout_sec=self.timeout_sec)
        w0 = evals[0]
        if not w0["ok"] or w0["primary_score"] is None:
            return 0.0
        s0 = float(w0["primary_score"])
        scores = [
            float(ev["primary_score"])
            for ev in evals[1:]
            if ev["ok"] and ev["primary_score"] is not None
        ]
        if not scores:
            return 0.0
        return max(0.0, (s0 - min(scores)) / max(abs(s0), 1e-6))
