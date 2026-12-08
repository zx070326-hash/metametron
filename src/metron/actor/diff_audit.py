"""White-Box Inner-Harness Diff Summary & Aligned Regression Gate (`FGT == 0`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from metron.actor.inner_harness import InnerBranchDiffReport, diff_inner_branches
from metron.verifier.schema import VerifierCertificate, VerifierDiffReport


@dataclass(frozen=True)
class HarnessDiffReport:
    """Compact structural summary comparing two OO Inner-Harness branches."""

    before_branch_id: str
    after_branch_id: str
    harness_py_changed: bool
    prompt_md_changed: bool
    added_tools: tuple[str, ...]
    modified_tools: tuple[str, ...]
    removed_tools: tuple[str, ...]
    added_policies: tuple[str, ...]
    modified_policies: tuple[str, ...]
    removed_policies: tuple[str, ...]
    thin_mem_char_delta: int
    added_design_lessons: tuple[str, ...] = ()
    added_skills: tuple[str, ...] = ()
    modified_skills: tuple[str, ...] = ()
    removed_skills: tuple[str, ...] = ()

    @classmethod
    def from_branch_diff(cls, diff: InnerBranchDiffReport) -> HarnessDiffReport:
        return cls(
            before_branch_id=diff.before_branch_id,
            after_branch_id=diff.after_branch_id,
            harness_py_changed=diff.harness_py_changed,
            prompt_md_changed=diff.prompt_md_changed,
            added_tools=diff.added_tools,
            modified_tools=diff.modified_tools,
            removed_tools=diff.removed_tools,
            added_policies=diff.added_policies,
            modified_policies=diff.modified_policies,
            removed_policies=diff.removed_policies,
            thin_mem_char_delta=diff.thin_mem_after_chars - diff.thin_mem_before_chars,
            added_design_lessons=diff.added_design_lessons,
            added_skills=diff.added_skills,
            modified_skills=diff.modified_skills,
            removed_skills=diff.removed_skills,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_branch_diff(before_dir: str | Path, after_dir: str | Path) -> HarnessDiffReport:
    """Compute a `HarnessDiffReport` from two archive OO Inner-Harness branch directories."""
    return HarnessDiffReport.from_branch_diff(diff_inner_branches(before_dir, after_dir))


@dataclass(frozen=True)
class AlignedGateDecision:
    """Aligned adoption decision under ONE fixed `EvolvingVerifier` digest (`FGT == 0`)."""

    adopted: bool
    reason: str
    frontier_pass_before: float
    frontier_pass_after: float
    frontier_score_before: float
    frontier_score_after: float
    anchor_pass_forgetting: float
    anchor_score_forgetting: float
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_aligned_regression_gate(
    *,
    base_frontier: Mapping[str, VerifierCertificate],
    cand_frontier: Mapping[str, VerifierCertificate],
    base_anchors: Mapping[str, VerifierCertificate] = {},
    cand_anchors: Mapping[str, VerifierCertificate] = {},
    max_pass_forgetting: float = 0.0,
    max_score_forgetting: float = 0.02,
) -> AlignedGateDecision:
    """Decide Inner-Harness adoption under the SAME `EvolvingVerifier` $V_t$ with hard zero-forgetting gate."""
    violations: list[str] = []
    digests = {
        c.verifier_digest
        for grp in (base_frontier, cand_frontier, base_anchors, cand_anchors)
        for c in grp.values()
    }
    if len(digests) > 1:
        violations.append(f"verifier_digest_mismatch_across_gate: {sorted(digests)}")

    f_keys = sorted(set(base_frontier.keys()) & set(cand_frontier.keys()))
    if not f_keys:
        return AlignedGateDecision(False, "no_overlapping_frontier_tasks", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tuple(violations))

    fp_b = sum(1.0 for k in f_keys if base_frontier[k].passed) / len(f_keys)
    fp_a = sum(1.0 for k in f_keys if cand_frontier[k].passed) / len(f_keys)
    fs_b = sum(base_frontier[k].composite_score for k in f_keys) / len(f_keys)
    fs_a = sum(cand_frontier[k].composite_score for k in f_keys) / len(f_keys)

    a_keys = sorted(set(base_anchors.keys()) & set(cand_anchors.keys()))
    pass_fgt, score_fgt = 0.0, 0.0
    if a_keys:
        pass_fgt = sum(1.0 for k in a_keys if base_anchors[k].passed and not cand_anchors[k].passed) / len(a_keys)
        if pass_fgt > max_pass_forgetting + 1e-9:
            violations.append(f"anchor_pass_forgetting={pass_fgt:.3f} > limit {max_pass_forgetting:.3f}")
        drops = [
            max(0.0, base_anchors[k].composite_score - cand_anchors[k].composite_score)
            for k in a_keys if base_anchors[k].passed and cand_anchors[k].passed
        ]
        if drops:
            score_fgt = max(drops)
            if score_fgt > max_score_forgetting + 1e-9:
                violations.append(f"anchor_score_forgetting={score_fgt:.4f} > limit {max_score_forgetting:.4f}")

    improved = (fp_a > fp_b + 1e-9) or (fp_a >= fp_b - 1e-9 and fs_a > fs_b + 1e-6)
    if violations:
        adopted, reason = False, "; ".join(violations)
    elif not improved:
        adopted, reason = False, f"no_frontier_improvement (pass {fp_b:.3f}->{fp_a:.3f}, score {fs_b:.3f}->{fs_a:.3f})"
    else:
        adopted, reason = True, f"adopted_under_aligned_verifier (pass {fp_b:.3f}->{fp_a:.3f}, score {fs_b:.3f}->{fs_a:.3f}, fgt={pass_fgt:.3f})"

    return AlignedGateDecision(
        adopted=adopted, reason=reason,
        frontier_pass_before=round(fp_b, 4), frontier_pass_after=round(fp_a, 4),
        frontier_score_before=round(fs_b, 4), frontier_score_after=round(fs_a, 4),
        anchor_pass_forgetting=round(pass_fgt, 4), anchor_score_forgetting=round(score_fgt, 4),
        violations=tuple(violations),
    )


def render_whitebox_diff_markdown(
    harness_diff: HarnessDiffReport,
    verifier_diff: VerifierDiffReport | None = None,
) -> str:
    """Render publication-ready white-box structural diff markdown for Inner-Harness & Verifier."""
    lines = [
        "### White-Box Structural Diff (Before vs After Evolution)",
        "",
        f"- **Inner-Harness**: `{harness_diff.before_branch_id}` -> `{harness_diff.after_branch_id}`",
        f"- **`harness.py` / `prompt.md` changed**: {harness_diff.harness_py_changed} / {harness_diff.prompt_md_changed}",
        f"- **`tools/` added / modified / removed**: {list(harness_diff.added_tools)} / {list(harness_diff.modified_tools)} / {list(harness_diff.removed_tools)}",
        f"- **`policies/` added / modified / removed**: {list(harness_diff.added_policies)} / {list(harness_diff.modified_policies)} / {list(harness_diff.removed_policies)}",
        f"- **`skills/` added / modified / removed**: {list(harness_diff.added_skills)} / {list(harness_diff.modified_skills)} / {list(harness_diff.removed_skills)}",
        f"- **`thin_mem.md` char delta**: {harness_diff.thin_mem_char_delta:+d}",
        f"- **Added `design_lessons`**: {list(harness_diff.added_design_lessons)}",
    ]
    if verifier_diff is not None:
        lines.extend([
            "",
            f"- **EvolvingVerifier**: `{verifier_diff.before_version}` (`{verifier_diff.before_digest}`) -> `{verifier_diff.after_version}` (`{verifier_diff.after_digest}`)",
            f"- **T1 Envelopes Added / Updated**: {list(verifier_diff.added_t1_rules)} / {list(verifier_diff.updated_t1_rules)}",
            f"- **T2 Predicates / Py Checkers Added**: {list(verifier_diff.added_t2_predicates)} / {list(verifier_diff.added_t2_checkers)}",
            f"- **T3 Preference Weight Deltas**: `{verifier_diff.t3_weight_deltas}`",
        ])
    return "\n".join(lines) + "\n"


__all__ = [
    "AlignedGateDecision",
    "HarnessDiffReport",
    "check_aligned_regression_gate",
    "render_whitebox_diff_markdown",
    "summarize_branch_diff",
]
