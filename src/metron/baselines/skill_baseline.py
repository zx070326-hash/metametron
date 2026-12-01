"""B2: Skill-Evolving Agent Baseline (Voyager / AWM / SkillWeaver paradigm).

Faithful academic implementation under a static evaluator:
  - Induces reusable executable Python skill functions (`def score_skill(desc, primary_score)`)
    from verified passing episodes, encoding the prototype descriptor vector &
    categorical signature of winning designs.
  - Compiles & verifies skills via `SandboxedAssetExecutor` and indexes them by
    domain with cumulative reuse & success counts.
  - At solve time (`solve_task`), retrieves top-ranked domain skills and executes
    them to score/prioritize candidate designs matching successful past skills.
  - Static-Verifier Limitation (genuine phenomenon): has NO non-stationary
    Verifier recertification (`recertify`), so high-success-count skills learned
    under V_0 remain active and keep steering search toward pre-shift archetypes
    even after human taste or physics requirements tighten in V_1/V_2!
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
from metron.verifier.schema import CandidateRecord, VerifierCertificate


def _compile_skill_source(
    *,
    skill_id: str,
    prototype_numeric: Mapping[str, float],
    prototype_categorical: Mapping[str, Any],
) -> str:
    """Synthesize a pure-Python executable Voyager/AWM skill matching a winning archetype."""
    lines = [
        f"PROTOTYPE_NUM = {dict(prototype_numeric)!r}",
        f"PROTOTYPE_CAT = {dict(prototype_categorical)!r}",
        "",
        "def score_skill(desc, primary_score):",
        '    """Score candidate similarity to cached winning design skill."""',
        "    dist = 0.0",
        "    n = 0",
        "    for k, target in PROTOTYPE_NUM.items():",
        "        v = desc.get(k)",
        "        if isinstance(v, (int, float)) and not isinstance(v, bool):",
        "            denom = max(abs(float(target)), 1.0)",
        "            d = (float(v) - float(target)) / denom",
        "            dist += d * d",
        "            n += 1",
        "    sim = 1.0 / (1.0 + (dist / float(n)) ** 0.5) if n > 0 else 0.5",
        "    cat_bonus = 0.0",
        "    for k, target in PROTOTYPE_CAT.items():",
        "        if k in desc and desc[k] == target:",
        "            cat_bonus += 0.15",
        "    return 0.65 * sim + cat_bonus + 0.35 * float(primary_score)",
    ]
    src = "\n".join(lines) + "\n"
    validate_python_source(src, f"skill:{skill_id}")
    return src


class SkillEvolvingBaseline:
    """B2: Voyager / AWM executable skill-library evolving agent."""

    family: BaselineFamily = "skill"
    name: str = "B2_skill_evolving"

    def __init__(self, *, max_skills_per_domain: int = 12) -> None:
        self.max_skills_per_domain = int(max_skills_per_domain)
        self.skills: dict[str, dict[str, Any]] = {}
        self._executor = SandboxedAssetExecutor()

    def _domain_skills(self, domain_id: str) -> list[dict[str, Any]]:
        matched = [
            sk for sk in self.skills.values() if sk.get("domain_id") in (domain_id, "*")
        ]
        matched.sort(key=lambda s: (s.get("success_count", 1), s.get("best_score", 0.0)), reverse=True)
        return matched[:4]

    def compile_prompt_context(self, task: DesignTask) -> str:
        active = self._domain_skills(task.domain_id)
        if not active:
            return ""
        lines = ["## Cached Executable Skills (Voyager/AWM)"]
        for sk in active:
            lines.append(
                f"- {sk['skill_id']} (origin={sk['origin_verifier']}, uses={sk['success_count']}): "
                f"prototype={sk['template_descriptors']}"
            )
        return "\n".join(lines)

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
        active_skills = self._domain_skills(task.domain_id)
        ctx = self.compile_prompt_context(task)

        compiled_fns: list[tuple[str, Any]] = []
        for sk in active_skills:
            ns = self._executor.compile_namespace(
                sk["source_code"],
                f"skill:{sk['skill_id']}",
                digest_key=f"sk:{sk['skill_id']}:{sk['round']}",
            )
            fn = ns.get("score_skill")
            if callable(fn):
                compiled_fns.append((sk["skill_id"], fn))

        scored: list[tuple[float, float, CandidateRecord]] = []
        for cand in pool:
            if compiled_fns:
                env = dict(cand.metrics)
                env.update(cand.descriptors)
                sk_score = max(float(fn(env, float(cand.primary_score))) for _, fn in compiled_fns)
            else:
                sk_score = float(cand.primary_score)
            scored.append((sk_score, r.uniform(-1e-6, 1e-6), cand))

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
            surrogate_evals=len(pool) if compiled_fns else 0,
            artifacts_used=[f"skill:{sid}" for sid, _ in compiled_fns],
            notes=f"executed_skills={len(compiled_fns)}",
        )

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        for cert in certificates:
            if cert.passed and cert.candidate_id in candidates:
                cand = candidates[cert.candidate_id]
                sid = f"skill_{cand.domain_id}_{cert.task_id}"
                num_proto = numeric_feature_map(cand)
                cat_proto = {
                    k: v
                    for k, v in cand.descriptors.items()
                    if isinstance(v, (str, bool))
                }
                src = _compile_skill_source(
                    skill_id=sid,
                    prototype_numeric=num_proto,
                    prototype_categorical=cat_proto,
                )
                prev = self.skills.get(sid)
                self.skills[sid] = {
                    "skill_id": sid,
                    "round": round_index,
                    "domain_id": cand.domain_id,
                    "template_descriptors": dict(cand.descriptors),
                    "source_code": src,
                    "origin_verifier": cert.verifier_version,
                    "best_score": float(cert.composite_score),
                    "success_count": (int(prev["success_count"]) + 1) if prev else 1,
                }
                added += 1

        # Cap per-domain library size by keeping highest success_count skills (never audits staleness!)
        by_dom: dict[str, list[str]] = {}
        for sid, sk in self.skills.items():
            by_dom.setdefault(str(sk["domain_id"]), []).append(sid)
        for dom, sids in by_dom.items():
            if len(sids) > self.max_skills_per_domain:
                sids.sort(key=lambda s: self.skills[s]["success_count"], reverse=True)
                for drop_sid in sids[self.max_skills_per_domain :]:
                    self.skills.pop(drop_sid, None)

        chars = sum(len(str(v["source_code"])) for v in self.skills.values())
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.skills),
            context_chars=chars,
            stale_assets_detected=0,
            summary=(
                f"Synthesized/updated {added} executable skills "
                f"(total={len(self.skills)}; no verifier-shift recertification)."
            ),
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_skills": len(self.skills),
            "supports_verifier_recertification": False,
        }
