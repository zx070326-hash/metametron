"""B3: Tool-Evolving Agent Baseline (CREATOR / ToolMaker / LATM paradigm).

Faithful academic implementation under a static evaluator:
  - Forges real executable Python surrogate tools (`def predict_score(desc)`)
    by fitting a standardized Ridge predictor to observed `(descriptors, primary_score)`
    pairs across past trajectories.
  - Compiles & runs forged tools inside `SandboxedAssetExecutor` to greedily rank
    candidates for optimization.
  - Core Scientific Failure Mode (Surrogate Mirage): unlike Metron's `Exec-Tools`
    backed by T1 Conformal Trust Envelopes + `CORE_F04`/`CORE_F06` multi-fidelity
    escalation, uncalibrated self-forged tools fit nominal low-fidelity `primary_score`
    blindly — naturally gravitating toward high-surrogate-score / high-discrepancy
    mirages and human-unacceptable designs outside physical validity!
"""

from __future__ import annotations

import random
import time
from typing import Any, Mapping, Sequence

from metron.actor.harness import validate_python_source
from metron.actor.protocol import AgentSolveResult, DesignTask, VerifierLike
from metron.actor.runtime import SandboxedAssetExecutor
from metron.baselines.common import (
    BaselineEvolutionTrace,
    BaselineFamily,
    evaluate_selected_candidates,
    numeric_feature_map,
)
from metron.verifier.evolver import _solve_linear_system
from metron.verifier.schema import CandidateRecord, VerifierCertificate


def _fit_uncalibrated_surrogate_source(
    *,
    tool_id: str,
    samples: Sequence[tuple[dict[str, float], float]],
    ridge_l2: float = 1e-2,
) -> tuple[str, dict[str, float]]:
    """Fit an uncalibrated linear ridge surrogate predicting nominal `primary_score`."""
    if not samples:
        src = "def predict_score(desc, fallback=0.0):\n    return float(fallback)\n"
        return src, {}

    feat_keys = sorted(
        k for k in samples[0][0].keys() if all(k in feats for feats, _ in samples)
    )
    if not feat_keys:
        mean_y = sum(y for _, y in samples) / float(len(samples))
        src = f"def predict_score(desc, fallback=0.0):\n    return {mean_y!r}\n"
        return src, {}

    scales = {
        k: max(max(abs(feats[k]) for feats, _ in samples), 1e-6)
        for k in feat_keys
    }
    p = len(feat_keys) + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for feats, y in samples:
        row = [1.0, *(feats[k] / scales[k] for k in feat_keys)]
        for i in range(p):
            xty[i] += row[i] * y
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    for i in range(1, p):
        xtx[i][i] += ridge_l2

    beta = _solve_linear_system(xtx, xty)
    if beta is None:
        bias = sum(y for _, y in samples) / float(len(samples))
        weights = {k: 0.0 for k in feat_keys}
    else:
        bias = float(beta[0])
        weights = {k: round(float(beta[idx + 1]) / scales[k], 6) for idx, k in enumerate(feat_keys)}

    lines = [
        f"BIAS = {round(bias, 6)!r}",
        f"WEIGHTS = {weights!r}",
        "",
        "def predict_score(desc, fallback=0.0):",
        '    """Uncalibrated surrogate fitted to nominal scores (no T1 trust envelope)."""',
        "    if not WEIGHTS:",
        "        return float(fallback)",
        "    pred = float(BIAS)",
        "    used = 0",
        "    for k, w in WEIGHTS.items():",
        "        v = desc.get(k)",
        "        if isinstance(v, (int, float)) and not isinstance(v, bool):",
        "            pred += float(w) * float(v)",
        "            used += 1",
        "    return pred if used > 0 else float(fallback)",
    ]
    src = "\n".join(lines) + "\n"
    validate_python_source(src, f"uncal_tool:{tool_id}")
    return src, weights


class ToolEvolvingBaseline:
    """B3: CREATOR / ToolMaker uncalibrated tool-forging agent (no trust envelopes)."""

    family: BaselineFamily = "tool"
    name: str = "B3_tool_evolving"

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}
        self._training_data: dict[str, list[tuple[dict[str, float], float]]] = {}
        self._executor = SandboxedAssetExecutor()

    def _latest_domain_tool(self, domain_id: str) -> dict[str, Any] | None:
        matches = [t for t in self.tools.values() if t.get("domain_id") == domain_id]
        if not matches:
            return None
        matches.sort(key=lambda t: int(t.get("round", 0)), reverse=True)
        return matches[0]

    def compile_prompt_context(self, task: DesignTask) -> str:
        tool = self._latest_domain_tool(task.domain_id)
        if tool is None:
            return ""
        return (
            f"## Uncalibrated Forged Surrogate Tool ({tool['tool_id']})\n"
            f"- Weights: {tool.get('weights', {})}\n"
            "- Envelope check: DISABLED\n"
        )

    def solve_task(
        self,
        task: DesignTask,
        verifier: VerifierLike,
        *,
        eval_budget: int = 6,
        rng: random.Random | None = None,
    ) -> AgentSolveResult:
        t0 = time.perf_counter()
        r = rng if rng is not None else random.Random(0)
        pool = task.available_candidates(n_samples=max(eval_budget * 4, 24), rng=r)
        tool = self._latest_domain_tool(task.domain_id)
        ctx = self.compile_prompt_context(task)

        predict_fn = None
        artifacts: list[str] = []
        if tool is not None:
            ns = self._executor.compile_namespace(
                tool["source_code"],
                f"uncal_tool:{tool['tool_id']}",
                digest_key=f"ut:{tool['tool_id']}:{tool['round']}",
            )
            predict_fn = ns.get("predict_score")
            artifacts.append(f"uncalibrated_tool:{tool['tool_id']}")

        scored: list[tuple[float, float, CandidateRecord]] = []
        for cand in pool:
            if callable(predict_fn):
                env = dict(cand.metrics)
                env.update(cand.descriptors)
                # Greedily blend forged surrogate prediction with nominal score (ignores mirage gap!)
                s_val = 0.5 * float(predict_fn(env, float(cand.primary_score))) + 0.5 * float(
                    cand.primary_score
                )
            else:
                s_val = float(cand.primary_score)
            scored.append((s_val, r.uniform(-1e-6, 1e-6), cand))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        ordered = [t[2] for t in scored]
        return evaluate_selected_candidates(
            agent_name=self.name,
            task=task,
            verifier=verifier,
            selected_pool=ordered,
            eval_budget=eval_budget,
            t0=t0,
            context_chars=len(ctx),
            surrogate_evals=len(pool) if callable(predict_fn) else 0,
            artifacts_used=artifacts,
            notes=f"tool_active={tool['tool_id'] if tool else 'none'} (uncalibrated)",
        )

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        touched_domains: set[str] = set()
        for cert in certificates:
            cand = candidates.get(cert.candidate_id)
            if cand is None:
                continue
            feats = numeric_feature_map(cand)
            if feats:
                self._training_data.setdefault(cand.domain_id, []).append(
                    (feats, float(cand.primary_score))
                )
                touched_domains.add(cand.domain_id)
            if not cert.passed:
                touched_domains.add(cert.domain_id)

        for dom in sorted(touched_domains):
            tid = f"uncalibrated_tool_{dom}_r{round_index}"
            samples = self._training_data.get(dom, [])
            src, weights = _fit_uncalibrated_surrogate_source(tool_id=tid, samples=samples)
            self.tools[tid] = {
                "tool_id": tid,
                "domain_id": dom,
                "calibrated": False,
                "envelope_checked": False,
                "round": round_index,
                "n_samples": len(samples),
                "weights": weights,
                "source_code": src,
            }
            added += 1

        chars = sum(len(str(v.get("source_code", ""))) for v in self.tools.values())
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.tools),
            context_chars=chars,
            stale_assets_detected=0,
            summary=(
                f"Forged {added} uncalibrated executable surrogate tools "
                f"(total={len(self.tools)}; zero T1 envelope guards)."
            ),
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_tools": len(self.tools),
            "envelope_guarded": False,
            "supports_verifier_recertification": False,
        }
