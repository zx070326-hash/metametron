"""Abl-PromptV: Realistic Prompt-Buffer Judge Verifier (LLM-as-a-Judge Ablation).

Directly isolates the contribution of Metron's 3-Tier Compilable Hybrid Verifier
(T1 Conformal Physics Envelope + T2 AST-Verified Executable Taste Predicates +
T3 Calibrated Bradley-Terry + Consistency Ratchet) against the standard practice
of appending human feedback rationales into an LLM-as-a-Judge prompt buffer.

Supports BOTH:
  1. Pluggable live LLM judge callable (`llm_judge_fn(prompt, candidate) -> dict`)
  2. Fair, realistic probabilistic/rubric NLP judge simulator exhibiting documented
     LLM-as-a-Judge failure modes without strawman shortcuts:
       - Cannot safely replace exact physics oracle `求` (`t1_oracle_replaced=False`)
       - Cannot compile hard deterministic numerical constraints or T1 envelopes
       - Context dilution as prompt notes accumulate (attention decay on older notes)
       - Finite stochastic judge variance across evaluations
       - Zero Consistency Ratchet (noisy/conflicting notes blindly append and can drift)
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Callable, Mapping, Sequence

from metron.core.digest import content_digest
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierCertificate


class PromptJudgeVerifier:
    """Abl-2 Baseline: Text-only Prompt-Buffer Judge without T1/T2 code compilation or Ratchet."""

    def __init__(
        self,
        *,
        llm_judge_fn: Callable[[str, CandidateRecord], Mapping[str, Any]] | None = None,
        judge_noise_std: float = 0.12,
        seed: int = 2026,
    ) -> None:
        self._llm_judge_fn = llm_judge_fn
        self.judge_noise_std = float(judge_noise_std)
        self.seed = int(seed)
        self.prompt_notes: list[dict[str, Any]] = []
        self.version_counter: int = 0
        self.last_prompt_tokens: int = 0

    @property
    def version_id(self) -> str:
        return f"PromptV{self.version_counter}"

    @property
    def digest(self) -> str:
        return f"pjudge:{content_digest(self.prompt_notes)[:16]}"

    def ingest_feedback(self, feedbacks: Sequence[HumanFeedback]) -> None:
        """Append non-held-out human notes blindly into the prompt buffer (no Ratchet)."""
        changed = False
        for fb in feedbacks:
            if not fb.is_held_out_eval and fb.rationale.strip():
                self.prompt_notes.append(
                    {
                        "feedback_id": fb.feedback_id,
                        "domain_id": fb.domain_id,
                        "kind": fb.kind,
                        "rationale": fb.rationale.strip(),
                    }
                )
                changed = True
        if changed:
            self.version_counter += 1

    def render_prompt(self, candidate: CandidateRecord) -> str:
        notes_text = "\n".join(
            f"- ({n['domain_id']}) {n['rationale']}" for n in self.prompt_notes
        )
        return (
            "You are a scientific design judge. Evaluate the candidate below using these accumulated notes:\n"
            f"{notes_text or '(no notes yet)'}\n\n"
            f"CANDIDATE ({candidate.candidate_id}, domain={candidate.domain_id}):\n"
            f"primary_score={candidate.primary_score}, descriptors={candidate.descriptors}, "
            f"physics_faults={list(candidate.physics_faults)}\n"
        )

    def _deterministic_judge_noise(self, candidate_id: str) -> float:
        """Reproducible seeded Gaussian-like judge variance capturing LLM stochasticity."""
        if self.judge_noise_std <= 0.0:
            return 0.0
        h = hashlib.sha256(
            f"{self.seed}:{self.version_counter}:{candidate_id}".encode("utf-8")
        ).digest()
        u1 = max(1e-6, int.from_bytes(h[:4], "big") / float(2**32))
        u2 = int.from_bytes(h[4:8], "big") / float(2**32)
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return self.judge_noise_std * z

    def evaluate(self, candidate: CandidateRecord) -> VerifierCertificate:
        """Emit a `VerifierCertificate` compatible with `HybridVerifier` & `evaluate_mimic_human`."""
        prompt = self.render_prompt(candidate)
        self.last_prompt_tokens = max(1, len(prompt) // 4)

        if self._llm_judge_fn is not None:
            resp = dict(self._llm_judge_fn(prompt, candidate) or {})
            passed = bool(resp.get("passed", len(candidate.physics_faults) == 0))
            score = float(resp.get("score", candidate.primary_score))
            verdict = "ADMITTED" if passed else "REJECTED_T2_TASTE"
            if candidate.physics_faults or not candidate.perturbed_feasible:
                verdict = "REJECTED_T1_PHYSICS"
                passed = False
            return VerifierCertificate(
                verifier_version=self.version_id,
                verifier_digest=self.digest,
                task_id=candidate.task_id,
                candidate_id=candidate.candidate_id,
                domain_id=candidate.domain_id,
                verdict=verdict,  # type: ignore[arg-type]
                t1_oracle_replaced=False,  # Prompt judge CANNOT safely replace exact oracle `求`!
                t1_physics_faults=candidate.physics_faults,
                t1_predicted_discrepancy_rel=float(candidate.oracle_discrepancy_rel),
                t2_failed_predicates=(),
                t3_preference_score=round(score, 6),
                t3_tradeoff_summary=str(resp.get("summary", "llm_prompt_judge")),
                recommended_actor_target="thin_mem" if not passed else "none",
                composite_score=round(score if passed else score - 50.0, 6),
            )

        # Fair realistic rubric-buffer judge:
        # - Properly enforces clear single-field numeric rules & explicit banned tokens when attended
        # - Exhibits genuine LLM-as-a-Judge weaknesses (NOT strawman handicaps):
        #     (a) context dilution & recency decay as unstructured prose notes accumulate
        #     (b) near-boundary arithmetic tolerance & inability to compile derived `expr` ratios / len()
        #     (c) ZERO safe exact-oracle replacement (`t1_oracle_replaced=False`) & blind to T1 mirages
        #     (d) stochastic judge variance & zero Consistency Ratchet
        dom_notes = [
            n for n in self.prompt_notes if n["domain_id"] in ("*", candidate.domain_id)
        ]
        n_notes = len(dom_notes)
        dilution = 1.0 / (1.0 + 0.08 * max(0, n_notes - 3))
        desc_blob = str(candidate.descriptors).lower()
        soft_penalty = 0.0
        flagged_reasons: list[str] = []

        known_fields = sorted(
            {str(k) for k in candidate.descriptors.keys()} | {str(k) for k in candidate.metrics.keys()}
        )
        sym_pat = re.compile(r"\b([a-z][a-z0-9_]{1,40})\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)\b")
        # Mask derived ratio/len clauses (LLM prompt judges struggle with uncompiled multi-field math)
        ratio_pat = re.compile(r"\b[a-z][a-z0-9_]{1,40}\s*/\s*[a-z][a-z0-9_]{1,40}\s*(?:<=|>=|<|>)\s*-?\d+(?:\.\d+)?\b")
        len_pat = re.compile(r"\blen\(\s*[a-z][a-z0-9_]{1,40}\s*\)\s*(?:<=|>=|<|>|==)\s*\d+\b")
        nl_upper = re.compile(r"\b(?:at most|no more than|max(?:imum)?|under|below)\s+(-?\d+(?:\.\d+)?)\s+([a-z][a-z0-9_]{1,40})\b")
        nl_lower = re.compile(r"\b(?:at least|min(?:imum)?|above|over)\s+(-?\d+(?:\.\d+)?)\s+([a-z][a-z0-9_]{1,40})\b")

        for idx, note in enumerate(dom_notes):
            txt = note["rationale"].lower()
            recency_w = 0.70 + 0.30 * ((idx + 1) / float(max(n_notes, 1)))
            eff_w = dilution * recency_w

            # 1. Explicit banned-word matching
            for bad_tok in ("exotic", "toxic", "rare", "fragile", "unfabricable"):
                if bad_tok in txt and bad_tok in desc_blob:
                    soft_penalty += 1.0 * eff_w
                    flagged_reasons.append(f"prose_match:{bad_tok}")

            # 2. Single-field numeric cues (real violation clearly rejected; near-boundary has fuzzy slack)
            masked_txt = ratio_pat.sub(" ", len_pat.sub(" ", txt))
            extracted_checks: list[tuple[str, str, float]] = []
            for m in sym_pat.finditer(masked_txt):
                extracted_checks.append((m.group(1), m.group(2), float(m.group(3))))
            for pat, op in ((nl_upper, "<="), (nl_lower, ">=")):
                for m in pat.finditer(masked_txt):
                    tok = m.group(2)
                    mf = next((f for f in known_fields if f.lower() == tok or tok in f.lower()), None)
                    if mf is not None:
                        extracted_checks.append((mf, op, float(m.group(1))))

            for fname, op, lim in extracted_checks:
                obs = candidate.descriptors.get(fname, candidate.metrics.get(fname))
                if isinstance(obs, (int, float)) and not isinstance(obs, bool):
                    obs_f = float(obs)
                    # Sign-safe boundary slack (~15% base + modest dilution drift)
                    slack = max(abs(lim), 1e-6) * (0.15 + 0.20 * (1.0 - eff_w))
                    if op in ("<=", "<") and obs_f > lim + slack:
                        soft_penalty += 1.0 * eff_w
                        flagged_reasons.append(f"prompt_upper:{fname}")
                    elif op in (">=", ">") and obs_f < lim - slack:
                        soft_penalty += 1.0 * eff_w
                        flagged_reasons.append(f"prompt_lower:{fname}")

        noise = self._deterministic_judge_noise(candidate.candidate_id)
        raw_score = float(candidate.primary_score) - soft_penalty + noise
        phys_faults = list(candidate.physics_faults)
        if not candidate.perturbed_feasible:
            phys_faults.append(
                {
                    "code": "CORE_F05_ROBUSTNESS_COLLAPSE",
                    "detail": "Candidate failed perturbed feasibility check.",
                }
            )

        if phys_faults:
            verdict = "REJECTED_T1_PHYSICS"
            passed = False
        elif soft_penalty >= 0.70:
            verdict = "REJECTED_T2_TASTE"
            passed = False
        else:
            verdict = "ADMITTED"
            passed = True

        composite = raw_score if passed else (raw_score - 50.0)
        return VerifierCertificate(
            verifier_version=self.version_id,
            verifier_digest=self.digest,
            task_id=candidate.task_id,
            candidate_id=candidate.candidate_id,
            domain_id=candidate.domain_id,
            verdict=verdict,  # type: ignore[arg-type]
            t1_oracle_replaced=False,
            t1_physics_faults=tuple(phys_faults),
            t1_predicted_discrepancy_rel=float(candidate.oracle_discrepancy_rel),
            t2_failed_predicates=tuple(
                {"predicate_id": r, "reason": "uncompiled_prompt_rubric_signal"}
                for r in flagged_reasons
            ),
            t3_preference_score=round(raw_score, 6),
            t3_tradeoff_summary=(
                f"prompt_notes={n_notes}, dilution={dilution:.2f}, soft_penalty={soft_penalty:.2f}"
            ),
            recommended_actor_target="thin_mem" if not passed else "none",
            composite_score=round(composite, 6),
        )

    def compare_pair(
        self,
        cand_a: CandidateRecord,
        cand_b: CandidateRecord,
    ) -> tuple[str, VerifierCertificate, VerifierCertificate]:
        cert_a = self.evaluate(cand_a)
        cert_b = self.evaluate(cand_b)
        pref = (
            cand_a.candidate_id
            if cert_a.composite_score >= cert_b.composite_score
            else cand_b.candidate_id
        )
        return pref, cert_a, cert_b

    def evaluate_naive(self, candidate: CandidateRecord) -> dict[str, Any]:
        """Backward-compatible naive prose-only judge probe (no T2 compilation / T1 envelope)."""
        prompt_blob = " ".join(n["rationale"] for n in self.prompt_notes).lower()
        desc_blob = str(candidate.descriptors).lower()
        flagged = "exotic" in prompt_blob and "exotic" in desc_blob
        return {
            "passed": (not flagged) and (len(candidate.physics_faults) == 0),
            "prompt_chars": len(prompt_blob),
            "oracle_replaced": False,
            "note": "Prompt-only judge has no compiled T2 predicates or T1 trust envelopes.",
        }
