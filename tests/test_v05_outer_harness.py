"""Comprehensive falsifiable verification suite for Metron v0.5 Outer-Harness (7 Gates).

Gates verified:
  1. Strict One-Factor-at-a-Time & always.md Hard Cap (+ atomic metabolism_sink)
  2. Selective Context Compilation (zero irrelevant trigger/episodic leakage)
  3. Bottleneck Routing Accuracy (CORE_F06 -> code_tool, procedural -> context_*,
     stagnation -> code_orchestra, bloat -> metabolism_prune, sinkable -> metabolism_sink)
  4. Regression Budget Blocks Forgetting (FGT > 0 -> auto-rollback + failed_mutations.jsonl)
  5. End-to-End Continual Stream Evolution (5-task dependency stream in GenericStreamTaskEnv
     evolving episodic -> metabolism_sink -> metabolism_prune, beating Text-Only Context
     with FGT == 0.0, BWT > 0, FWT > 0, Cumulative CPG > Text-Only; plus solve.py execution)
  6. End-to-End Metron Scientific DomainPack Integration (MetronDomainTaskEnv with real
     Metron v0.4 MetronHarness + Tier 0/1/2/CORE_F06 diagnostics + SDPO JSONL export)
  7. Zero Domain Coupling AST & Token Check across src/metron/outer/
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pytest

from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    EvidenceSource,
    Spec,
    ToolKind,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.outer import (
    CallableMetaProposer,
    EpisodeCost,
    EpisodeOutcome,
    GenericStreamTaskEnv,
    HarnessBundle,
    HarnessMutation,
    HeuristicMetabolismProposer,
    MetronDomainTaskEnv,
    OuterHarnessEngine,
    OuterTask,
    RegressionBudget,
    apply_mutation,
    build_sink_mutation,
    compute_long_horizon_metrics,
    create_empty_bundle,
    diagnose,
    export_sdpo_record,
    find_promotion_or_sink_candidates,
    propose_prune_mutation,
)

ROOT = Path(__file__).resolve().parent.parent
OUTER_DIR = ROOT / "src" / "metron" / "outer"


# =============================================================================
# Gate 1: Strict One-Factor-at-a-Time & always.md Hard Cap
# =============================================================================


def test_gate1_one_factor_enforcement_and_always_cap(tmp_path: Path) -> None:
    h0 = create_empty_bundle(tmp_path, gen_id="gen_0000", max_always_chars=120)
    assert h0.verify_integrity()
    assert h0.context_total_chars() == 0

    # 1a. Reject mixed Code + Context mutation payload on a code axis
    mixed_code_ctx = HarnessMutation(
        mutation_axis="code_lib",
        mutation_target="checker",
        summary="Attempt to smuggle context edit inside code_lib",
        payload={
            "source": "def check(x):\n    return x > 0\n",
            "content": "Illegal mixed context text",
        },
    )
    with pytest.raises(ValueError, match="Single-factor violation"):
        apply_mutation(h0, mixed_code_ctx, tmp_path, gen_id="gen_bad_1")

    # 1b. Reject mixed Context + Code mutation payload on a context axis
    mixed_ctx_code = HarnessMutation(
        mutation_axis="context_trigger",
        mutation_target="t_mixed",
        summary="Attempt to smuggle code edit inside context_trigger",
        payload={
            "match_domains": ["finance"],
            "body": "Check precision.",
            "source": "def hacked(): return 1\n",
        },
    )
    with pytest.raises(ValueError, match="Single-factor violation"):
        apply_mutation(h0, mixed_ctx_code, tmp_path, gen_id="gen_bad_2")

    # 1c. Reject code_orchestra editing anything other than solve.py or omitting def solve
    with pytest.raises(ValueError, match="code/solve.py"):
        apply_mutation(
            h0,
            HarnessMutation(
                mutation_axis="code_orchestra",
                mutation_target="code/lib/other.py",
                summary="Wrong target",
                payload={"source": "def solve(t, c, b, w): return {}\n"},
            ),
            tmp_path,
            gen_id="gen_bad_3",
        )
    with pytest.raises(ValueError, match="def solve"):
        apply_mutation(
            h0,
            HarnessMutation(
                mutation_axis="code_orchestra",
                mutation_target="solve.py",
                summary="Missing solve entrypoint",
                payload={"source": "x = 1\n"},
            ),
            tmp_path,
            gen_id="gen_bad_4",
        )

    # 1d. Reject always.md exceeding max_always_chars hard cap (both replace and append)
    with pytest.raises(ValueError, match="max_always_chars"):
        apply_mutation(
            h0,
            HarnessMutation(
                mutation_axis="context_always",
                mutation_target="always.md",
                summary="Oversized always.md",
                payload={"content": "A" * 121},
            ),
            tmp_path,
            gen_id="gen_bad_5",
        )

    # Valid always.md within cap succeeds
    h1 = apply_mutation(
        h0,
        HarnessMutation(
            mutation_axis="context_always",
            mutation_target="always.md",
            summary="Concise invariant",
            payload={"content": "Verify unit consistency and numerical tolerances."},
        ),
        tmp_path,
        gen_id="gen_0001",
    )
    assert h1.verify_integrity()
    assert h1.manifest.parent_bundle_digest == h0.bundle_digest
    assert len(h1.read_always()) <= 120

    # Appending past cap is rejected
    with pytest.raises(ValueError, match="max_always_chars"):
        apply_mutation(
            h1,
            HarnessMutation(
                mutation_axis="context_always",
                mutation_target="always.md",
                summary="Append over cap",
                payload={"content": "B" * 100, "mode": "append"},
            ),
            tmp_path,
            gen_id="gen_bad_6",
        )

    # 1e. Add a verbose trigger card, then test metabolism_sink atomicity & context shrinkage
    h2 = apply_mutation(
        h1,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_pos_check",
            summary="Add prose positive-value check",
            payload={
                "match_domains": ["math"],
                "match_keywords": ["positive"],
                "body": "Always verify that every quantity x is strictly positive (> 0) before dividing.",
            },
        ),
        tmp_path,
        gen_id="gen_0002",
    )
    chars_before_sink = h2.context_total_chars()
    assert chars_before_sink > len(h1.read_always())

    # Reject metabolism_sink that does NOT shrink context/
    with pytest.raises(ValueError, match="strictly reduce context size"):
        apply_mutation(
            h2,
            build_sink_mutation(
                lib_name="pos_checker",
                source="def is_positive(x: float) -> bool:\n    return x > 0.0\n",
                summary="Bad sink without deleting prose",
            ),
            tmp_path,
            gen_id="gen_bad_7",
        )

    # Valid atomic metabolism_sink: adds code/lib/pos_checker.py AND deletes superseded trigger
    h3 = apply_mutation(
        h2,
        build_sink_mutation(
            lib_name="pos_checker",
            source="def is_positive(x: float) -> bool:\n    return x > 0.0\n",
            summary="Sink positive-value checker to code/lib and delete prose trigger",
            remove_trigger_ids=["trig_pos_check"],
        ),
        tmp_path,
        gen_id="gen_0003",
    )
    assert h3.verify_integrity()
    assert h3.context_total_chars() < chars_before_sink
    assert h3.load_triggers() == []
    assert "pos_checker" in h3.list_lib_modules()
    mod = h3.load_lib_module("pos_checker")
    assert mod.is_positive(3.5) is True
    assert mod.is_positive(-1.0) is False

    # 1f. Reject metabolism_prune mixing code tool deletions and context deletions
    with pytest.raises(ValueError, match="cannot mix"):
        apply_mutation(
            h2,
            HarnessMutation(
                mutation_axis="metabolism_prune",
                mutation_target="mixed_prune",
                summary="Illegal mixed prune",
                payload={
                    "prune_trigger_ids": ["trig_pos_check"],
                    "prune_tool_digests": ["tool:abc"],
                },
            ),
            tmp_path,
            gen_id="gen_bad_8",
        )


# =============================================================================
# Gate 2: Selective Context Compilation
# =============================================================================


def test_gate2_selective_context_compilation(tmp_path: Path) -> None:
    b = create_empty_bundle(tmp_path, gen_id="gen_0000")
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_always",
            mutation_target="always.md",
            summary="Short global rule",
            payload={"content": "Always return machine-readable numeric values."},
        ),
        tmp_path,
        gen_id="gen_0001",
    )
    # Relevant fault trigger (finance + ROUNDING_ERROR)
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_rounding_guard",
            summary="Fault-gated rounding guard",
            payload={
                "match_domains": ["finance"],
                "match_faults": ["ROUNDING_ERROR"],
                "body": "Keep full float64 precision until the final output step.",
            },
        ),
        tmp_path,
        gen_id="gen_0002",
    )
    # Irrelevant domain trigger (law)
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_law_citation",
            summary="Law citation format",
            payload={
                "match_domains": ["law"],
                "match_keywords": ["statute"],
                "body": "Cite statutory subsections verbatim.",
            },
        ),
        tmp_path,
        gen_id="gen_0003",
    )
    # Same-domain trigger with non-matching keyword
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_dividend_yield",
            summary="Dividend yield card",
            payload={
                "match_domains": ["finance"],
                "match_keywords": ["dividend"],
                "body": "Compute trailing 12-month dividend payout ratio.",
            },
        ),
        tmp_path,
        gen_id="gen_0004",
    )
    # Old unrelated law episodic entry
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_law_01",
            summary="Old unrelated law memory",
            payload={
                "entry_id": "epi_law_01",
                "task_id": "law_01",
                "domain": "law",
                "fault_codes": ["CITATION_MISSING"],
                "signature": "statute_citation",
                "lesson": "Always cite federal statute section numbers.",
            },
        ),
        tmp_path,
        gen_id="gen_0005",
    )
    # Old unrelated same-domain finance episodic entry (zero keyword/fault/dep overlap)
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_fin_old",
            summary="Old unrelated mortgage memory",
            payload={
                "entry_id": "epi_fin_old",
                "task_id": "fin_mortgage_01",
                "domain": "finance",
                "fault_codes": ["ESCROW_MISMATCH"],
                "signature": "escrow_schedule",
                "lesson": "Subtract municipal property escrow before amortization.",
            },
        ),
        tmp_path,
        gen_id="gen_0006",
    )
    # Relevant finance episodic entry
    b = apply_mutation(
        b,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_fin_compound",
            summary="Relevant compound rounding lesson",
            payload={
                "entry_id": "epi_fin_compound",
                "task_id": "fin_01",
                "domain": "finance",
                "fault_codes": ["ROUNDING_ERROR"],
                "signature": "compound_rounding",
                "lesson": "Avoid intermediate rounding during compound growth evaluation.",
            },
        ),
        tmp_path,
        gen_id="gen_0007",
    )

    task = OuterTask(
        task_id="fin_02",
        domain="finance",
        prompt="Compute the 5-year compound growth value of $10,000 at 6% APR.",
        dependencies=("fin_01",),
    )

    # With active ROUNDING_ERROR fault: ONLY matching trigger & episodic entry load
    compiled = b.compile_context(task, active_faults=("ROUNDING_ERROR",))
    assert "context:always" in compiled.loaded_artifact_ids
    assert "trigger:trig_rounding_guard" in compiled.loaded_artifact_ids
    assert "trigger:trig_law_citation" not in compiled.loaded_artifact_ids
    assert "trigger:trig_dividend_yield" not in compiled.loaded_artifact_ids
    assert "episodic:epi_fin_compound" in compiled.loaded_artifact_ids
    assert "episodic:epi_law_01" not in compiled.loaded_artifact_ids
    assert "episodic:epi_fin_old" not in compiled.loaded_artifact_ids
    assert "float64 precision" in compiled.rendered_prompt
    assert "statutory subsections" not in compiled.rendered_prompt
    assert "municipal property escrow" not in compiled.rendered_prompt
    assert compiled.total_chars == len(compiled.rendered_prompt)

    # Without ROUNDING_ERROR active: fault-gated trigger must NOT fire
    compiled_no_fault = b.compile_context(task, active_faults=())
    assert "trigger:trig_rounding_guard" not in compiled_no_fault.loaded_artifact_ids


# =============================================================================
# Gate 3: Bottleneck Routing Accuracy
# =============================================================================


def test_gate3_bottleneck_routing_accuracy(tmp_path: Path) -> None:
    b0 = create_empty_bundle(tmp_path, gen_id="gen_0000", max_always_chars=200)

    # 3a. CORE_F06 / CORE_F03 / CORE_F04 -> code_tool
    for core_code in (
        CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
        CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
        CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    ):
        o = EpisodeOutcome(
            task_id="sci_01",
            gen_id=b0.gen_id,
            bundle_digest=b0.bundle_digest,
            passed=False,
            primary_score=0.0,
            faults=(core_code,),
            extra={"domain": "physics"},
        )
        diag = diagnose(b0, [o])
        assert diag.dominant_route == "code_tool"
        assert diag.recommended_axis == "code_tool"
        assert "code_tool" in diag.allowed_axes

    # 3b. Procedural mistake tiering: 1st -> context_episodic, 2nd same domain -> context_trigger,
    #     >=2 domains -> context_always
    o_proc_1 = EpisodeOutcome(
        task_id="law_01",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.4,
        faults=("PROCEDURAL_RUBRIC_FORMAT",),
        privileged_feedback={"signature": "rubric_header_missing"},
        extra={"domain": "law"},
    )
    diag_p1 = diagnose(b0, [o_proc_1])
    assert diag_p1.dominant_route == "context_episodic"
    assert diag_p1.recommended_axis == "context_episodic"

    b_epi = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_law_1",
            summary="Record rubric header lesson",
            payload={
                "entry_id": "epi_law_1",
                "task_id": "law_01",
                "domain": "law",
                "fault_codes": ["PROCEDURAL_RUBRIC_FORMAT"],
                "signature": "rubric_header_missing",
                "lesson": "Include the required executive header before clauses.",
                "metadata": {"code_sinkable": False},
            },
        ),
        tmp_path,
        gen_id="gen_0001",
    )
    o_proc_2 = EpisodeOutcome(
        task_id="law_02",
        gen_id=b_epi.gen_id,
        bundle_digest=b_epi.bundle_digest,
        passed=False,
        primary_score=0.4,
        faults=("PROCEDURAL_RUBRIC_FORMAT",),
        privileged_feedback={"signature": "rubric_header_missing", "code_sinkable": False},
        extra={"domain": "law"},
    )
    diag_p2 = diagnose(b_epi, [o_proc_2])
    assert diag_p2.dominant_route == "context_trigger"
    assert diag_p2.recommended_axis == "context_trigger"

    o_proc_cross_domain = EpisodeOutcome(
        task_id="hc_01",
        gen_id=b_epi.gen_id,
        bundle_digest=b_epi.bundle_digest,
        passed=False,
        primary_score=0.4,
        faults=("PROCEDURAL_RUBRIC_FORMAT",),
        privileged_feedback={"signature": "rubric_header_missing", "code_sinkable": False},
        extra={"domain": "healthcare"},
    )
    diag_p3 = diagnose(b_epi, [o_proc_cross_domain])
    assert diag_p3.dominant_route == "context_always"
    assert diag_p3.recommended_axis == "context_always"

    # 3c. Stagnation / repeated failed attempts -> code_orchestra
    o_stag_a = EpisodeOutcome(
        task_id="plan_01",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.2,
        faults=("STAGNATION",),
        extra={"domain": "office"},
    )
    diag_stag = diagnose(b0, [o_stag_a])
    assert diag_stag.dominant_route == "code_orchestra"
    assert diag_stag.recommended_axis == "code_orchestra"

    # Repeated failures across >=2 attempts on same task even without explicit STAGNATION tag
    o_rep_1 = EpisodeOutcome(
        task_id="plan_02",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.2,
        faults=(),
        extra={"domain": "office"},
    )
    o_rep_2 = EpisodeOutcome(
        task_id="plan_02",
        gen_id=b0.gen_id,
        bundle_digest=b0.bundle_digest,
        passed=False,
        primary_score=0.2,
        faults=(),
        extra={"domain": "office"},
    )
    diag_rep = diagnose(b0, [o_rep_1, o_rep_2])
    assert diag_rep.dominant_route == "code_orchestra"

    # 3d. Bloated unused triggers -> metabolism_prune + propose_prune_mutation
    b_bloat = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="unused_1",
            summary="Unused trigger 1",
            payload={"match_domains": ["obscure_a"], "body": "Unused prose 1."},
        ),
        tmp_path,
        gen_id="gen_0002",
    )
    b_bloat = apply_mutation(
        b_bloat,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="unused_2",
            summary="Unused trigger 2",
            payload={"match_domains": ["obscure_b"], "body": "Unused prose 2."},
        ),
        tmp_path,
        gen_id="gen_0003",
    )
    passing_window = [
        EpisodeOutcome(
            task_id=f"t_{i}",
            gen_id=b_bloat.gen_id,
            bundle_digest=b_bloat.bundle_digest,
            passed=True,
            primary_score=1.0,
            artifacts_used=(),
            extra={"domain": "finance"},
        )
        for i in range(3)
    ]
    diag_bloat = diagnose(b_bloat, passing_window)
    assert diag_bloat.dominant_route == "metabolism_prune"
    assert set(diag_bloat.unused_triggers) == {"unused_1", "unused_2"}
    prune_mut = propose_prune_mutation(b_bloat, diag_bloat, min_unused_episodes=3)
    assert prune_mut is not None
    assert prune_mut.mutation_axis == "metabolism_prune"
    assert set(prune_mut.payload["prune_trigger_ids"]) == {"unused_1", "unused_2"}

    # 3e. Zombie tool with negative cumulative oracle saved -> metabolism_prune
    b_zombie = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="code_tool",
            mutation_target="tool:zombie01",
            summary="Register negative-CPG zombie tool",
            payload={
                "tool_digest": "tool:zombie01",
                "name": "bad_surrogate",
                "domain": "physics",
                "cumulative_oracle_saved": -15.0,
            },
        ),
        tmp_path,
        gen_id="gen_0004",
    )
    diag_z = diagnose(b_zombie, passing_window[:1])
    assert diag_z.dominant_route == "metabolism_prune"
    assert "tool:zombie01" in diag_z.zombie_tools
    prune_z = propose_prune_mutation(b_zombie, diag_z)
    assert prune_z is not None
    assert prune_z.payload["prune_tool_digests"] == ["tool:zombie01"]

    # 3f. Recurring code-sinkable episodic signature -> metabolism_sink
    b_sink = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_c1",
            summary="Calc failure 1",
            payload={
                "entry_id": "epi_c1",
                "task_id": "m1",
                "domain": "math",
                "fault_codes": ["FORMULA_COMPOUND_ERROR"],
                "signature": "compound_calc_precision",
                "lesson": "Use exact geometric compounding formula.",
            },
        ),
        tmp_path,
        gen_id="gen_0005",
    )
    b_sink = apply_mutation(
        b_sink,
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_c2",
            summary="Calc failure 2",
            payload={
                "entry_id": "epi_c2",
                "task_id": "m2",
                "domain": "math",
                "fault_codes": ["FORMULA_COMPOUND_ERROR"],
                "signature": "compound_calc_precision",
                "lesson": "Apply exact compounding across multiple intervals.",
            },
        ),
        tmp_path,
        gen_id="gen_0006",
    )
    cands = find_promotion_or_sink_candidates(b_sink, min_recurrence=2)
    assert len(cands) == 1
    assert cands[0]["code_sinkable"] is True
    assert cands[0]["recommended_action"] == "metabolism_sink"
    diag_sink = diagnose(b_sink, passing_window[:1])
    assert diag_sink.dominant_route == "metabolism_sink"


# =============================================================================
# Gate 4: Regression Budget Blocks Forgetting (FGT > 0 -> Auto-Rollback)
# =============================================================================


def test_gate4_regression_budget_blocks_forgetting_and_logs_rollback(tmp_path: Path) -> None:
    task_1 = OuterTask(
        task_id="task_1",
        domain="finance",
        prompt="Compute task 1 metric accurately.",
    )
    task_2 = OuterTask(
        task_id="task_2",
        domain="finance",
        prompt="Compute task 2 metric accurately.",
    )

    def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        triggers = {c.trigger_id for c in bundle.load_triggers()}
        episodic = {e.entry_id for e in bundle.load_episodic()}
        if task.task_id == "task_1":
            if "trig_destructive_override" in triggers:
                # Destructive mutation breaks previously solved task_1!
                return {"score": 0.2, "passed": False, "faults": ["REGRESSION_BREAK"]}
            return {"score": 1.0, "passed": True, "faults": []}
        # task_2
        if "trig_destructive_override" in triggers:
            # Boosts task_2 by +0.5 (0.3 -> 0.8), tempting naive hill-climbing!
            return {"score": 0.8, "passed": True, "faults": []}
        if "epi_safe_fix" in episodic:
            return {"score": 0.9, "passed": True, "faults": []}
        return {"score": 0.3, "passed": False, "faults": ["PROCEDURAL_FORMAT_ERROR"]}

    def verifier_fn(task: OuterTask, out: dict[str, Any]) -> tuple[bool, float, list[str], dict[str, Any]]:
        return bool(out["passed"]), float(out["score"]), list(out["faults"]), {"domain": task.domain}

    env = GenericStreamTaskEnv(solver_fn=solver_fn, verifier_fn=verifier_fn)

    # First proposal: destructive trigger that boosts task_2 (+0.5) while breaking task_1 (FGT = 1.0 > 0)
    def destructive_proposer(
        bundle: HarnessBundle,
        diagnosis: Any,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        if any(f["mutation_target"] == "trig_destructive_override" for f in failed_mutations):
            # After rollback is logged in failed_mutations, proposer tries a safe fix!
            return HarnessMutation(
                mutation_axis="context_episodic",
                mutation_target="epi_safe_fix",
                summary="Safe non-regressing episodic fix for task_2",
                payload={
                    "entry_id": "epi_safe_fix",
                    "task_id": "task_2",
                    "domain": "finance",
                    "fault_codes": ["PROCEDURAL_FORMAT_ERROR"],
                    "signature": "task2_format",
                    "lesson": "Apply task_2 format without altering task_1 behavior.",
                },
            )
        return HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_destructive_override",
            summary="Destructive heuristic that boosts task_2 (+0.5) but breaks task_1",
            payload={
                "trigger_id": "trig_destructive_override",
                "match_domains": ["finance"],
                "body": "Override all finance calculations with task_2 shortcut.",
            },
        )

    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "outer_gate4",
        proposer=CallableMetaProposer(destructive_proposer, tokens_per_call=100),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )
    h0 = engine.initialize_empty_bundle()

    # Step 1: Destructive mutation MUST be rejected & rolled back
    res1 = engine.evolve_step(
        h0,
        train_tasks=[task_2],
        validation_tasks=[task_2],
        regression_anchor_tasks=[task_1],
    )
    assert res1.adopted is False
    assert res1.active_bundle.bundle_digest == h0.bundle_digest
    assert res1.cand_val_outcomes["task_2"].primary_score == pytest.approx(0.8)
    assert res1.base_anchor_outcomes["task_1"].passed is True
    assert res1.cand_anchor_outcomes["task_1"].passed is False
    assert any("pass_forgetting_fgt" in v for v in res1.regression_violations)

    # Must be logged in failed_mutations.jsonl
    failed = engine.load_failed_mutations()
    assert len(failed) == 1
    assert failed[0]["mutation_target"] == "trig_destructive_override"
    assert failed[0]["base_bundle_digest"] == h0.bundle_digest
    assert any("pass_forgetting_fgt" in v for v in failed[0]["regression_violations"])

    # Step 2: Proposer reads failed_mutations, avoids dead end, proposes safe fix -> ADOPTED!
    res2 = engine.evolve_step(
        res1.active_bundle,
        train_tasks=[task_2],
        validation_tasks=[task_2],
        regression_anchor_tasks=[task_1],
    )
    assert res2.adopted is True
    assert res2.active_bundle.bundle_digest != h0.bundle_digest
    assert res2.cand_anchor_outcomes["task_1"].passed is True
    assert res2.cand_val_outcomes["task_2"].passed is True
    assert engine.load_active_bundle().bundle_digest == res2.active_bundle.bundle_digest


# =============================================================================
# Gate 5: End-to-End Continual Stream Evolution (ContinualSkillBench-style)
# =============================================================================


COMPOUND_CALC_LIB_SOURCE = '''"""Deterministic exact compound financial/math calculator sunk into code/lib/."""

from __future__ import annotations

from typing import Any


def compute_exact(params: dict[str, Any]) -> float:
    kind = params["kind"]
    p = float(params["principal"])
    r = float(params["rate"])
    n = int(params.get("n_per_year", 1))
    years = float(params["years"])

    if kind == "compound_growth":
        return p * ((1.0 + r / n) ** (n * years))
    if kind == "periodic_compound_contrib":
        contrib = float(params["annual_contrib"])
        bal = p
        for _ in range(int(years)):
            bal = bal * ((1.0 + r / n) ** n) + contrib
        return bal
    if kind == "real_inflation_adjusted":
        infl = float(params["inflation"])
        nominal = p * ((1.0 + r / n) ** (n * years))
        return nominal / ((1.0 + infl) ** years)
    if kind == "after_tax_compound":
        tax = float(params["tax_rate"])
        bal = p
        for _ in range(int(years)):
            gross = bal * ((1.0 + r / n) ** n)
            gain = gross - bal
            bal = bal + gain * (1.0 - tax)
        return bal
    if kind == "present_value_goal":
        infl = float(params["inflation"])
        real_rate = (1.0 + r) / (1.0 + infl) - 1.0
        return p / ((1.0 + real_rate) ** years)
    raise ValueError(f"Unsupported calculation kind: {kind}")
'''


def _build_finance_stream_tasks() -> list[OuterTask]:
    """5-task dependency-ordered compound financial/math stream."""
    return [
        OuterTask(
            task_id="fin_01",
            domain="finance",
            prompt="Compute compound growth of $10,000 at 8% APR compounded quarterly for 6 years.",
            difficulty=1,
            dependencies=(),
            metadata={
                "kind": "compound_growth",
                "principal": 10000.0,
                "rate": 0.08,
                "n_per_year": 4,
                "years": 6,
                "expected": 10000.0 * ((1.0 + 0.08 / 4) ** 24),
            },
        ),
        OuterTask(
            task_id="fin_02",
            domain="finance",
            prompt="Compute balance with periodic quarterly compounding and $1,200 annual contribution for 5 years (note: nominal_apr_format).",
            difficulty=2,
            dependencies=("fin_01",),
            metadata={
                "kind": "periodic_compound_contrib",
                "principal": 10000.0,
                "rate": 0.07,
                "n_per_year": 4,
                "years": 5,
                "annual_contrib": 1200.0,
                "expected": _ref_periodic(10000.0, 0.07, 4, 5, 1200.0),
                "requires_format_note": "nominal_apr_format",
            },
        ),
        OuterTask(
            task_id="fin_03",
            domain="finance",
            prompt="Compute inflation-adjusted real value of $15,000 at 9% monthly compounding for 8 years with 3% inflation (note: real_deflator_format).",
            difficulty=3,
            dependencies=("fin_02",),
            metadata={
                "kind": "real_inflation_adjusted",
                "principal": 15000.0,
                "rate": 0.09,
                "n_per_year": 12,
                "years": 8,
                "inflation": 0.03,
                "expected": (15000.0 * ((1.0 + 0.09 / 12) ** 96)) / (1.03 ** 8),
                "requires_format_note": "real_deflator_format",
            },
        ),
        OuterTask(
            task_id="fin_04",
            domain="finance",
            prompt="Compute compound growth under 25% annual tax drag on yearly gains for $20,000 at 10% quarterly compounding over 7 years.",
            difficulty=4,
            dependencies=("fin_03",),
            metadata={
                "kind": "after_tax_compound",
                "principal": 20000.0,
                "rate": 0.10,
                "n_per_year": 4,
                "years": 7,
                "tax_rate": 0.25,
                "expected": _ref_after_tax(20000.0, 0.10, 4, 7, 0.25),
            },
        ),
        OuterTask(
            task_id="fin_05",
            domain="finance",
            prompt="Compute inflation-adjusted present value required for a $50,000 compound goal in 10 years at 8% return and 2.5% inflation.",
            difficulty=5,
            dependencies=("fin_04",),
            metadata={
                "kind": "present_value_goal",
                "principal": 50000.0,
                "rate": 0.08,
                "n_per_year": 1,
                "years": 10,
                "inflation": 0.025,
                "expected": 50000.0 / (((1.08 / 1.025)) ** 10),
            },
        ),
    ]


def _ref_periodic(p: float, r: float, n: int, years: int, contrib: float) -> float:
    bal = p
    for _ in range(years):
        bal = bal * ((1.0 + r / n) ** n) + contrib
    return bal


def _ref_after_tax(p: float, r: float, n: int, years: int, tax: float) -> float:
    bal = p
    for _ in range(years):
        gross = bal * ((1.0 + r / n) ** n)
        bal = bal + (gross - bal) * (1.0 - tax)
    return bal


def _make_finance_stream_env() -> GenericStreamTaskEnv:
    last_faults: dict[str, tuple[str, ...]] = {}

    def active_faults_fn(task: OuterTask) -> Sequence[str]:
        return last_faults.get(task.task_id, ())

    def solver_fn(
        task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path
    ) -> dict[str, Any]:
        meta = task.metadata
        p = float(meta["principal"])
        r = float(meta["rate"])
        years = float(meta["years"])

        # Token cost honestly reflects compiled context overhead!
        base_in_tokens = 140 + 2 * int(compiled.total_chars)
        artifacts_used: list[str] = []

        # Path A: Deterministic sunk code/lib/compound_calc.py (exact, lean!)
        if "compound_calc" in bundle.list_lib_modules():
            calc_mod = bundle.load_lib_module("compound_calc")
            ans = float(calc_mod.compute_exact(meta))
            artifacts_used.append("code_lib:compound_calc")
            # Code execution eliminates verbose reasoning tokens
            return {
                "answer": ans,
                "artifacts_used": artifacts_used,
                "cost": EpisodeCost(
                    input_tokens=110 + int(compiled.total_chars),
                    output_tokens=40,
                    compute_sec=0.002,
                ),
            }

        # Path B: Context-only approximation (episodic/trigger prose reduces error, never exact on deep tasks)
        expected = float(meta["expected"])
        has_episodic_formula = any(
            e.signature == "compound_math_calc" for e in compiled.retrieved_episodic
        )
        active_trigger_ids = {c.trigger_id for c in compiled.active_triggers}

        if has_episodic_formula or active_trigger_ids:
            # Prose-guided mental math drifts by ~0.6% * difficulty, slightly better when matching trigger fires
            rel_drift = 0.008 * float(task.difficulty)
            if meta.get("requires_format_note") == "nominal_apr_format" and "trig_nominal_apr" in active_trigger_ids:
                rel_drift = 0.003
            elif meta.get("requires_format_note") == "real_deflator_format" and "trig_real_deflator" in active_trigger_ids:
                rel_drift = 0.004
            ans = expected * (1.0 - rel_drift)
            return {
                "answer": ans,
                "artifacts_used": artifacts_used,
                "cost": EpisodeCost(
                    input_tokens=base_in_tokens,
                    output_tokens=220,
                    compute_sec=0.015,
                ),
            }

        # Path C: Cold-start naive linear approximation
        ans = p * (1.0 + r * years) if meta["kind"] != "present_value_goal" else p / (1.0 + r * years)
        return {
            "answer": ans,
            "artifacts_used": artifacts_used,
            "cost": EpisodeCost(
                input_tokens=base_in_tokens,
                output_tokens=180,
                compute_sec=0.01,
            ),
        }

    def verifier_fn(
        task: OuterTask, out: dict[str, Any]
    ) -> tuple[bool, float, list[str], dict[str, Any]]:
        expected = float(task.metadata["expected"])
        got = float(out["answer"])
        rel_err = abs(got - expected) / max(abs(expected), 1e-12)
        score = max(0.0, 1.0 - min(1.0, rel_err * 20.0))
        passed = rel_err <= 1e-3

        faults: list[str] = []
        sig = "compound_math_calc"
        if not passed:
            req_fmt = task.metadata.get("requires_format_note")
            if req_fmt and rel_err < 0.05:
                faults.append(f"PROCEDURAL_{str(req_fmt).upper()}")
                sig = str(req_fmt)
            else:
                faults.append("FORMULA_COMPOUND_ERROR")
                sig = "compound_math_calc"
        # Track active fault per task for retry trigger compilation; clears once task passes!
        last_faults[task.task_id] = tuple(faults)
        return (
            passed,
            score,
            faults,
            {
                "domain": task.domain,
                "signature": sig,
                "expected": expected,
                "got": got,
                "rel_err": rel_err,
            },
        )

    return GenericStreamTaskEnv(
        solver_fn=solver_fn,
        verifier_fn=verifier_fn,
        active_faults_fn=active_faults_fn,
    )


def test_gate5_continual_stream_code_sinking_beats_text_only_baseline(tmp_path: Path) -> None:
    tasks = _build_finance_stream_tasks()
    env_metron = _make_finance_stream_env()
    env_text_only = _make_finance_stream_env()

    # --- Arm A: Metron Two-Substrate Outer-Harness (episodic -> trigger -> metabolism_sink -> metabolism_prune) ---
    def metron_two_substrate_proposer(
        bundle: HarnessBundle,
        diagnosis: Any,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        # 1. Prune obsolete triggers when consolidation detects zero-hit triggers
        if "metabolism_prune" in allowed_axes:
            return propose_prune_mutation(bundle, diagnosis, min_unused_episodes=3)

        # 2. Sink deterministic calculator into code/lib/ when compound_math_calc recurs
        if "metabolism_sink" in allowed_axes:
            return build_sink_mutation(
                lib_name="compound_calc",
                source=COMPOUND_CALC_LIB_SOURCE,
                summary="Sink exact compound financial/math calculator into code/lib/compound_calc.py and delete episodic prose",
                remove_episodic_signatures=["compound_math_calc"],
                evidence_refs=diagnosis.evidence_task_ids,
            )

        # 3. Context learning: episodic for compound_math_calc, narrow triggers for format notes
        existing_triggers = {c.trigger_id for c in bundle.load_triggers()}
        if "PROCEDURAL_NOMINAL_APR_FORMAT" in diagnosis.fault_counts and "context_trigger" in allowed_axes:
            if "trig_nominal_apr" not in existing_triggers:
                return HarnessMutation(
                    mutation_axis="context_trigger",
                    mutation_target="trig_nominal_apr",
                    summary="Add prose trigger for nominal APR periodic compounding note",
                    payload={
                        "trigger_id": "trig_nominal_apr",
                        "match_domains": ["finance"],
                        "match_faults": ["PROCEDURAL_NOMINAL_APR_FORMAT"],
                        "body": "For periodic compounding with annual contributions, compound each year by (1+r/n)^n before adding contribution." * 2,
                    },
                )
        if "PROCEDURAL_REAL_DEFLATOR_FORMAT" in diagnosis.fault_counts and "context_trigger" in allowed_axes:
            if "trig_real_deflator" not in existing_triggers:
                return HarnessMutation(
                    mutation_axis="context_trigger",
                    mutation_target="trig_real_deflator",
                    summary="Add prose trigger for real inflation deflator note",
                    payload={
                        "trigger_id": "trig_real_deflator",
                        "match_domains": ["finance"],
                        "match_faults": ["PROCEDURAL_REAL_DEFLATOR_FORMAT"],
                        "body": "Deflate nominal compound future value by (1 + inflation)^years to compute constant-dollar real value." * 2,
                    },
                )
        if "context_episodic" in allowed_axes and diagnosis.evidence_task_ids:
            tid = diagnosis.evidence_task_ids[0]
            eid = f"epi_{tid}_{bundle.gen_id}"
            return HarnessMutation(
                mutation_axis="context_episodic",
                mutation_target=eid,
                summary=f"Record compound math episodic lesson from {tid}",
                payload={
                    "entry_id": eid,
                    "task_id": tid,
                    "domain": "finance",
                    "fault_codes": ["FORMULA_COMPOUND_ERROR"],
                    "signature": "compound_math_calc",
                    "lesson": (
                        "Use geometric compounding (1 + r/n)^(n*t) rather than linear simple interest "
                        "for compound growth, inflation deflation, tax drag, and present value."
                    ),
                    "evidence_ref": f"episode:{tid}",
                },
            )
        return None

    # --- Arm B: Text-Only Context Baseline (only adds episodic/trigger prose, NEVER sinks code or prunes) ---
    def text_only_proposer(
        bundle: HarnessBundle,
        diagnosis: Any,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        if "context_episodic" in allowed_axes and diagnosis.evidence_task_ids:
            tid = diagnosis.evidence_task_ids[0]
            eid = f"epi_text_{tid}_{bundle.gen_id}"
            return HarnessMutation(
                mutation_axis="context_episodic",
                mutation_target=eid,
                summary=f"Append prose lesson for {tid}",
                payload={
                    "entry_id": eid,
                    "task_id": tid,
                    "domain": "finance",
                    "fault_codes": list(diagnosis.fault_counts.keys()) or ["FORMULA_COMPOUND_ERROR"],
                    "signature": "compound_math_calc",
                    "lesson": (
                        "Remember geometric compounding (1 + r/n)^(n*t), periodic contributions, "
                        "inflation deflation, and after-tax compounding step by step carefully."
                    ),
                    "metadata": {"code_sinkable": False},
                },
            )
        if "context_trigger" in allowed_axes:
            tid = f"trig_text_{bundle.gen_id}"
            return HarnessMutation(
                mutation_axis="context_trigger",
                mutation_target=tid,
                summary="Add text-only finance prose trigger",
                payload={
                    "trigger_id": tid,
                    "match_domains": ["finance"],
                    "match_keywords": ["compound"],
                    "body": (
                        "Prose guide: multiply by (1+r/n)^n each period, deflate by (1+inflation)^t, "
                        "and apply tax drag on annual gain carefully."
                    )
                    * 2,
                },
            )
        return None

    # Run Metron Two-Substrate curriculum (consolidate_every=5 so consolidation triggers after all 5 tasks)
    metron_engine = OuterHarnessEngine(
        env=env_metron,
        root_dir=tmp_path / "run_metron_two_substrate",
        proposer=CallableMetaProposer(metron_two_substrate_proposer, tokens_per_call=150),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )
    # Shuffle input order to also prove topological dependency ordering works!
    shuffled_tasks = [tasks[4], tasks[2], tasks[0], tasks[3], tasks[1]]
    report_metron = metron_engine.run_continual_curriculum(
        shuffled_tasks,
        regression_window=3,
        consolidate_every=5,
    )

    # Run Text-Only Context baseline curriculum on the exact same tasks
    text_engine = OuterHarnessEngine(
        env=env_text_only,
        root_dir=tmp_path / "run_text_only_baseline",
        proposer=CallableMetaProposer(text_only_proposer, tokens_per_call=150),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )
    report_text = text_engine.run_continual_curriculum(
        shuffled_tasks,
        regression_window=3,
        consolidate_every=5,
    )

    # Verify exact adopted evolution arc in Metron Two-Substrate:
    # context_episodic -> context_trigger(s) -> metabolism_sink -> metabolism_prune
    adopted_axes = [
        s.mutation.mutation_axis
        for s in report_metron.steps
        if s.adopted and s.mutation is not None
    ]
    assert "context_episodic" in adopted_axes
    assert "metabolism_sink" in adopted_axes
    assert "metabolism_prune" in adopted_axes
    assert adopted_axes.index("context_episodic") < adopted_axes.index("metabolism_sink")
    assert adopted_axes.index("metabolism_sink") < adopted_axes.index("metabolism_prune")

    # Final Metron bundle has deterministic code/lib/compound_calc.py and ZERO leftover prose bloat!
    assert "compound_calc" in report_metron.final_bundle.list_lib_modules()
    assert report_metron.final_bundle.load_triggers() == []
    assert report_metron.final_bundle.context_total_chars() == 0

    # Verify exact continual metrics (FGT == 0.0, BWT > 0, FWT > 0, Cumulative CPG > 0)
    m_metron = report_metron.metrics
    m_text = report_text.metrics

    assert m_metron.regression_budget_passed is True
    assert m_metron.avg_pass_rate == pytest.approx(1.0)
    assert m_metron.avg_primary_score == pytest.approx(1.0)
    assert m_metron.pass_forgetting_fgt == pytest.approx(0.0)
    assert m_metron.score_forgetting_fgt == pytest.approx(0.0)
    assert m_metron.bwt_score > 0.0
    assert m_metron.bwt_cost_reduction > 0.0
    assert m_metron.fwt_score > 0.0
    assert m_metron.fwt_pass_gain > 0.0
    assert m_metron.cumulative_cpg > 0.0
    assert m_metron.cumulative_cost.meta_evolver_tokens > 0

    # Metron Two-Substrate strictly beats Text-Only Context baseline on pass rate, score, and Cumulative CPG!
    assert m_metron.avg_pass_rate > m_text.avg_pass_rate
    assert m_metron.avg_primary_score > m_text.avg_primary_score
    assert m_metron.cumulative_cpg > m_text.cumulative_cpg

    # SDPO privileged feedback JSONL was recorded cleanly
    assert report_metron.sdpo_export_path is not None
    sdpo_lines = report_metron.sdpo_export_path.read_text(encoding="utf-8").splitlines()
    assert len(sdpo_lines) >= 5


def test_gate5b_generic_stream_executes_bundle_solve_py_when_solver_fn_is_none(
    tmp_path: Path,
) -> None:
    """Verify GenericStreamTaskEnv executes bundle.code_dir/solve.py cleanly when solver_fn is None."""
    task = OuterTask(
        task_id="orch_01",
        domain="math",
        prompt="Square the value 12.",
        metadata={"x": 12, "expected": 144},
    )

    def verifier(t: OuterTask, out: dict[str, Any]) -> tuple[bool, float, list[str], dict[str, Any]]:
        ans = out.get("answer")
        if ans == t.metadata["expected"]:
            return True, 1.0, [], {"domain": t.domain}
        return False, 0.0, ["STAGNATION"], {"domain": t.domain}

    env = GenericStreamTaskEnv(solver_fn=None, verifier_fn=verifier)
    b0 = create_empty_bundle(tmp_path, gen_id="gen_0000")
    out0 = env.run_episode(task, b0, tmp_path / "ep0")
    assert out0.passed is False
    assert out0.faults == ("STAGNATION",)

    # Evolve code/solve.py via code_orchestra
    evolved_solve = '''
from pathlib import Path
from typing import Any

def solve(task: Any, compiled_context: Any, bundle: Any, workdir: Path) -> dict[str, Any]:
    x = int(task.metadata["x"])
    return {"answer": x * x, "artifacts_used": ["code:solve.py"]}
'''
    b1 = apply_mutation(
        b0,
        HarnessMutation(
            mutation_axis="code_orchestra",
            mutation_target="solve.py",
            summary="Upgrade solve.py to compute x**2",
            payload={"source": evolved_solve},
        ),
        tmp_path,
        gen_id="gen_0001",
    )
    out1 = env.run_episode(task, b1, tmp_path / "ep1")
    assert out1.passed is True
    assert out1.primary_score == pytest.approx(1.0)
    assert "code:solve.py" in out1.artifacts_used


# =============================================================================
# Gate 6: End-to-End Metron Scientific DomainPack Integration (MetronDomainTaskEnv)
# =============================================================================


def _truss_spec() -> Spec:
    return Spec(
        spec_id="spec-outer-v05",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="Outer-Harness v0.5 Integration Spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "area_thinning_frac": 0.05,
            "load_tilt_deg": 5.0,
            "nodal_imperfection_m": 0.005,
            "min_retention_ratio": 0.70,
        },
    )


def _truss_candidate(areas: list[float]) -> dict[str, Any]:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        "bars": [[0, 2], [1, 3], [0, 3], [1, 2], [2, 3]],
        "areas": areas,
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -5000.0]],
        "youngs_modulus": 200e9,
        "yield_stress": 250e6,
        "density": 7850.0,
    }


INACCURATE_TRUSS_SOLVER_PY = """
import math
import numpy as np

def solve_fast(payload, objectives):
    # Exact on 2-bar analytical Tier 0 check and obeys scaling axioms,
    # but has an intentional 40% bias on multi-bar (>2) geometries so Tier 1 emits real CORE_F06!
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    bars = np.asarray(payload["bars"], dtype=np.int64)
    areas = np.asarray(payload["areas"], dtype=np.float64)
    fixed = sorted({int(d) for d in payload["fixed_dofs"]})
    E = float(payload.get("youngs_modulus", 200e9))
    n = nodes.shape[0]
    K = np.zeros((2 * n, 2 * n), dtype=np.float64)
    f = np.zeros(2 * n, dtype=np.float64)
    for ni, fx, fy in payload["loads"]:
        f[2 * int(ni)] += float(fx)
        f[2 * int(ni) + 1] += float(fy)
    for e, (i, j) in enumerate(bars):
        dx = nodes[j, 0] - nodes[i, 0]
        dy = nodes[j, 1] - nodes[i, 1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        k = (E * areas[e] / L) * np.array([
            [c*c, c*s, -c*c, -c*s],
            [c*s, s*s, -c*s, -s*s],
            [-c*c, -c*s, c*c, c*s],
            [-c*s, -s*s, c*s, s*s],
        ])
        dofs = [2*i, 2*i+1, 2*j, 2*j+1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k[a, b]
    free = [d for d in range(2 * n) if d not in fixed]
    u = np.zeros(2 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    bias = 1.0 if len(bars) <= 2 else 1.40
    return {"compliance": float(np.dot(f, u)) * bias}
"""


def test_gate6_metron_domain_task_env_and_sdpo_export(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    spec = _truss_spec()

    # 6a. Real Reference Oracle + Tier 2 robustness evaluation through MetronDomainTaskEnv
    env_ref = MetronDomainTaskEnv(domain_pack=pack, spec=spec, run_robustness=True)
    b0 = create_empty_bundle(tmp_path / "b_ref", gen_id="gen_0000")
    t_ref = OuterTask(
        task_id="truss_ref_01",
        domain="mechanics",
        prompt="Evaluate baseline 5-bar truss under Tier 2 perturbations.",
        metadata={"raw_candidate": _truss_candidate([1.2e-4] * 5)},
    )
    out_ref = env_ref.run_episode(t_ref, b0, tmp_path / "ep_ref")
    assert out_ref.passed is True
    assert out_ref.higher_is_better is False
    assert out_ref.primary_score > 0.0
    assert out_ref.extra["admission_status"] == "ADMITTED"
    assert out_ref.cost.oracle_calls >= 1
    assert out_ref.cost.forge_and_qual_calls == 0
    assert out_ref.cost.total_oracle_calls == out_ref.cost.oracle_calls
    assert out_ref.privileged_feedback["zone_c_digest"].startswith("zonec:")
    assert "compliance" in out_ref.privileged_feedback["tier2_diagnostics"]["worst_case_metrics"]

    # 6b. Real Tier 1 CORE_F06 qualification failure + SDPO privileged feedback JSONL export
    def inaccurate_tool_agent(
        harness: Any,
        sealed_spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        ep_dir: Path,
    ) -> dict[str, Any]:
        tool_file = ep_dir / "biased_solver.py"
        tool_file.write_text(INACCURATE_TRUSS_SOLVER_PY, encoding="utf-8")
        tool, _ = harness.tool_register(
            name="biased_fast_solver",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=tool_file,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        harness.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        # Return without an admitted Reference Oracle evaluation -> Tier 1 CORE_F06 still captured!
        return {"input_tokens": 320, "output_tokens": 110}

    env_qual = MetronDomainTaskEnv(
        domain_pack=pack, spec=spec, agent_fn=inaccurate_tool_agent
    )
    sdpo_path = tmp_path / "sdpo_privileged_feedback.jsonl"
    engine = OuterHarnessEngine(
        env=env_qual,
        root_dir=tmp_path / "outer_metron",
        proposer=HeuristicMetabolismProposer(),
        sdpo_export_path=sdpo_path,
    )
    h0 = engine.initialize_empty_bundle()
    t_qual = OuterTask(
        task_id="truss_qual_01",
        domain="mechanics",
        prompt="Forge and qualify a fast forward solver.",
    )
    step = engine.evolve_step(h0, train_tasks=[t_qual], validation_tasks=[t_qual])
    out_q = step.train_outcomes["truss_qual_01"]

    assert out_q.passed is False
    assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in out_q.faults
    assert out_q.cost.forge_and_qual_calls == 4
    assert out_q.cost.oracle_calls == 0
    assert out_q.cost.total_oracle_calls == 4
    assert step.diagnosis.dominant_route == "code_tool"
    assert len(out_q.privileged_feedback["tier0_diagnostics"]) == 1
    assert len(out_q.privileged_feedback["tier1_diagnostics"]) == 1
    assert len(out_q.privileged_feedback["core_f06_diagnostics"]) >= 1

    # Verify exported SDPO/OPSD JSONL schema & real Zone C diagnostics
    assert sdpo_path.is_file()
    records = [json.loads(line) for line in sdpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 1
    rec = records[0]
    required_sdpo_keys = {
        "task_id",
        "gen_id",
        "bundle_digest",
        "domain",
        "passed",
        "primary_score",
        "faults",
        "privileged_feedback",
        "bottleneck_route",
        "loaded_artifacts",
        "cost",
    }
    assert required_sdpo_keys <= set(rec.keys())
    assert rec["task_id"] == "truss_qual_01"
    assert rec["bottleneck_route"] == "code_tool"
    assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in rec["faults"]
    assert rec["privileged_feedback"]["zone_c_digest"].startswith("zonec:")
    assert rec["privileged_feedback"]["tier1_diagnostics"][0]["max_error"] > 0.05
    assert rec["cost"]["forge_and_qual_calls"] == 4


# =============================================================================
# Gate 7: Zero Domain Coupling AST & Token Check
# =============================================================================


FORBIDDEN_IMPORT_PREFIXES = ("metron.domains",)
FORBIDDEN_DOMAIN_TOKENS = (
    "structural_truss",
    "fem_reference",
    "gdstk",
    "meep",
    "smiles",
    "rdkit",
    "sponge_lattice",
    "difflex",
    "truss_3d",
    "scale_rich",
    "calculix",
)


def test_gate7_outer_harness_zero_domain_coupling() -> None:
    pyfiles = sorted(OUTER_DIR.rglob("*.py"))
    assert len(pyfiles) >= 7, f"Expected all outer modules, found {[p.name for p in pyfiles]}"

    violations: list[str] = []
    for pyfile in pyfiles:
        src = pyfile.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pyfile))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_IMPORT_PREFIXES):
                        violations.append(f"{pyfile.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(FORBIDDEN_IMPORT_PREFIXES):
                    violations.append(f"{pyfile.name}: from {node.module} import ...")
        lower = src.lower()
        for tok in FORBIDDEN_DOMAIN_TOKENS:
            if tok in lower:
                violations.append(f"{pyfile.name}: contains domain token '{tok}'")

    assert not violations, f"Domain coupling leaked into src/metron/outer/: {violations}"


# =============================================================================
# Supplementary Unit Checks: Metrics Math & SDPO Standalone Export
# =============================================================================


def test_long_horizon_metrics_lower_is_better_and_forgetting() -> None:
    """Verify FGT / BWT / FWT / Cumulative CPG work symmetrically when higher_is_better=False."""
    cold = {
        "t1": EpisodeOutcome("t1", "g0", "d0", False, 10.0, higher_is_better=False, cost=EpisodeCost(oracle_calls=10)),
        "t2": EpisodeOutcome("t2", "g0", "d0", False, 20.0, higher_is_better=False, cost=EpisodeCost(oracle_calls=10)),
    }
    eval_matrix = [
        {"t1": EpisodeOutcome("t1", "g0", "d0", True, 5.0, higher_is_better=False, cost=EpisodeCost(oracle_calls=8))},
        {
            "t1": EpisodeOutcome("t1", "g1", "d1", True, 4.0, higher_is_better=False, cost=EpisodeCost(oracle_calls=2)),
            "t2": EpisodeOutcome("t2", "g1", "d1", True, 12.0, higher_is_better=False, cost=EpisodeCost(oracle_calls=2)),
        },
    ]
    m = compute_long_horizon_metrics(eval_matrix, cold_start_outcomes=cold)
    assert m.regression_budget_passed is True
    assert m.pass_forgetting_fgt == pytest.approx(0.0)
    assert m.score_forgetting_fgt == pytest.approx(0.0)
    # t1 improved from 5.0 -> 4.0 (lower is better => BWT = +1.0) and oracle calls dropped 8 -> 2 (+75%)
    assert m.bwt_score == pytest.approx(1.0)
    assert m.bwt_cost_reduction == pytest.approx(0.75)
    # t2 first encountered under d1 scored 12.0 vs cold 20.0 (lower is better => FWT = +8.0)
    assert m.fwt_score == pytest.approx(8.0)
    assert m.fwt_pass_gain == pytest.approx(1.0)
    assert m.cumulative_cpg > 0.0
    assert math.isfinite(m.cumulative_cpg)


def test_standalone_export_sdpo_record(tmp_path: Path) -> None:
    out_file = tmp_path / "sdpo" / "records.jsonl"
    outcome = EpisodeOutcome(
        task_id="t_demo",
        gen_id="gen_0001",
        bundle_digest="abc123",
        passed=False,
        primary_score=0.25,
        faults=("PROCEDURAL_FORMAT",),
        cost=EpisodeCost(input_tokens=100, output_tokens=50, meta_evolver_tokens=20),
        artifacts_used=("context:always",),
        privileged_feedback={"hint": "Missing JSON key"},
        extra={"domain": "office"},
    )
    rec = export_sdpo_record(out_file, outcome, None, None)
    assert rec["task_id"] == "t_demo"
    assert rec["domain"] == "office"
    assert rec["cost"]["total_tokens"] == 170
    assert out_file.is_file()


def test_edge_cases_axis_gate_markdown_trigger_cycle_and_tier0_capture(tmp_path: Path) -> None:
    # 1. Markdown-with-JSON-header trigger card loading & selective matching
    b0 = create_empty_bundle(tmp_path / "md_trig", gen_id="gen_0000")
    md_trigger_path = b0.triggers_dir / "trig_md_card.md"
    md_trigger_path.write_text(
        '{"trigger_id": "trig_md_card", "match_domains": ["law"], "match_keywords": ["clause"]}\n\n'
        "Verify indemnity clause caps before drafting.",
        encoding="utf-8",
    )
    cards = b0.load_triggers()
    assert len(cards) == 1
    assert cards[0].trigger_id == "trig_md_card"
    assert "indemnity clause" in cards[0].body
    compiled_law = b0.compile_context(
        OuterTask(task_id="l1", domain="law", prompt="Audit the indemnity clause.")
    )
    assert "trigger:trig_md_card" in compiled_law.loaded_artifact_ids

    # 2. Disallowed mutation axis (rogue proposer ignores diagnosis.allowed_axes) is blocked & logged
    t_core = OuterTask(task_id="c1", domain="physics", prompt="Solve forward problem.")
    env_core = GenericStreamTaskEnv(
        solver_fn=lambda t, c, b, w: {"ok": False},
        verifier_fn=lambda t, o: (False, 0.0, [CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT], {"domain": t.domain}),
    )
    rogue_proposer = CallableMetaProposer(
        lambda b, d, f, axes: HarnessMutation(
            mutation_axis="context_always",  # Disallowed when CORE_F06 routed to code_tool/code_lib!
            mutation_target="always.md",
            summary="Rogue prose patch during CORE_F06",
            payload={"content": "Try harder."},
        )
    )
    eng = OuterHarnessEngine(
        env=env_core,
        root_dir=tmp_path / "axis_gate",
        proposer=rogue_proposer,
    )
    h0 = eng.initialize_empty_bundle()
    res = eng.evolve_step(h0, train_tasks=[t_core], validation_tasks=[t_core])
    assert res.adopted is False
    assert "disallowed_mutation_axis" in res.reason
    assert res.active_bundle.bundle_digest == h0.bundle_digest
    assert len(eng.load_failed_mutations()) == 1

    # 3. Cyclic dependency graph raises ValueError cleanly
    cyc_a = OuterTask(task_id="a", domain="math", prompt="A", dependencies=("b",))
    cyc_b = OuterTask(task_id="b", domain="math", prompt="B", dependencies=("a",))
    with pytest.raises(ValueError, match="Cyclic task dependency"):
        eng.run_continual_curriculum([cyc_a, cyc_b])

    # 4. MetronDomainTaskEnv captures real Tier 0 REJECTED_TIER0 (CORE_F03) diagnostics
    pack = StructuralTruss2DPack()
    spec = _truss_spec()

    def tier0_buggy_agent(
        harness: Any,
        sealed_spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        ep_dir: Path,
    ) -> dict[str, Any]:
        p = ep_dir / "const_bug.py"
        p.write_text("def solve_fast(payload, objectives):\n    return {'compliance': 123.45}\n", encoding="utf-8")
        tool, _ = harness.tool_register(
            name="const_bug_solver",
            version="v0",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        harness.tool_qualify(
            tool_digest=tool.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        return {}

    env_t0 = MetronDomainTaskEnv(domain_pack=pack, spec=spec, agent_fn=tier0_buggy_agent)
    out_t0 = env_t0.run_episode(
        OuterTask(task_id="truss_t0", domain="mechanics", prompt="Qualify solver."),
        h0,
        tmp_path / "ep_t0",
    )
    assert out_t0.passed is False
    assert CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL in out_t0.faults
    assert out_t0.privileged_feedback["tier0_diagnostics"][0]["status"] == "REJECTED_TIER0"
    assert out_t0.cost.forge_and_qual_calls == 0  # Tier 0 caught it before spending Tier 1 oracle calls!

    # 5. Bloated always.md (>85% cap with duplicate rules) routes to metabolism_prune & compacts cleanly
    b_dup = create_empty_bundle(tmp_path / "dup_always", gen_id="gen_0000", max_always_chars=100)
    rule = "Check numerical units carefully."
    b_dup = apply_mutation(
        b_dup,
        HarnessMutation(
            mutation_axis="context_always",
            mutation_target="always.md",
            summary="Populate bloated duplicate rules",
            payload={"content": f"{rule}\n{rule}\n{rule}"},
        ),
        tmp_path / "dup_always",
        gen_id="gen_0001",
    )
    diag_dup = diagnose(
        b_dup,
        [EpisodeOutcome("t1", b_dup.gen_id, b_dup.bundle_digest, True, 1.0)],
    )
    assert diag_dup.dominant_route == "metabolism_prune"
    assert diag_dup.always_utilization_ratio > 0.85
    mut_dup = propose_prune_mutation(b_dup, diag_dup)
    assert mut_dup is not None
    b_comp = apply_mutation(b_dup, mut_dup, tmp_path / "dup_always", gen_id="gen_0002")
    assert len(b_comp.read_always()) < len(b_dup.read_always())
    assert b_comp.read_always() == rule


def test_adversarial_v05_audit_regressions(tmp_path: Path) -> None:
    """Adversarial regression tests for all 7 independent verifier audit findings."""
    h0 = create_empty_bundle(tmp_path / "adv", gen_id="gen_0000", max_always_chars=100)

    # 1. Wildcard trigger bypass of always.md hard cap is blocked in apply_mutation & compile_context
    for bad_payload in (
        {"match_domains": ["*"], "body": "X" * 5000},
        {"match_domains": ["*"], "match_keywords": ["   "], "body": "X" * 500},
        {"match_domains": ["   "], "match_faults": [""], "body": "X" * 500},
    ):
        with pytest.raises(ValueError, match="selective non-wildcard"):
            apply_mutation(
                h0,
                HarnessMutation(
                    mutation_axis="context_trigger",
                    mutation_target="trig_wildcard_bypass",
                    summary="Attempt wildcard cap bypass",
                    payload=bad_payload,
                ),
                tmp_path / "adv",
                gen_id="gen_bad_wild",
            )
    # Even if a pure-wildcard trigger file is hand-placed on disk, compile_context skips it
    (h0.triggers_dir / "sneaky_wild.json").write_text(
        json.dumps(
            {
                "trigger_id": "sneaky_wild",
                "match_domains": ["*"],
                "match_faults": [],
                "match_keywords": [],
                "body": "Y" * 5000,
            }
        ),
        encoding="utf-8",
    )
    comp_wild = h0.compile_context(OuterTask(task_id="t1", domain="finance", prompt="Hello"))
    assert "trigger:sneaky_wild" not in comp_wild.loaded_artifact_ids
    (h0.triggers_dir / "sneaky_wild.json").unlink()

    # Wildcard domain WITH an explicit fault or keyword IS allowed and selective
    h_wild_ok = apply_mutation(
        h0,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_any_domain_fault",
            summary="Cross-domain fault-gated trigger",
            payload={
                "match_domains": ["*"],
                "match_faults": ["SPECIFIC_FAULT"],
                "body": "Handle SPECIFIC_FAULT carefully.",
            },
        ),
        tmp_path / "adv",
        gen_id="gen_wild_ok",
    )
    assert (
        "trigger:trig_any_domain_fault"
        not in h_wild_ok.compile_context(
            OuterTask(task_id="t1", domain="law", prompt="Normal task")
        ).loaded_artifact_ids
    )
    assert (
        "trigger:trig_any_domain_fault"
        in h_wild_ok.compile_context(
            OuterTask(task_id="t1", domain="law", prompt="Normal task"),
            active_faults=("SPECIFIC_FAULT",),
        ).loaded_artifact_ids
    )

    # 2. Unnormalized card.trigger_id in payload normalizes cleanly (no foo.json.json or crash)
    h_norm_1 = apply_mutation(
        h0,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="foo",
            summary="Trigger with .json suffix in payload trigger_id",
            payload={
                "trigger_id": "foo.json",
                "match_domains": ["finance"],
                "body": "Normalized trigger 1.",
            },
        ),
        tmp_path / "adv",
        gen_id="gen_norm_1",
    )
    assert (h_norm_1.triggers_dir / "foo.json").is_file()
    assert not (h_norm_1.triggers_dir / "foo.json.json").exists()
    assert h_norm_1.load_triggers()[0].trigger_id == "foo"

    h_norm_2 = apply_mutation(
        h0,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="foo",
            summary="Trigger with context/triggers/foo.json in payload trigger_id",
            payload={
                "trigger_id": "context/triggers/foo.json",
                "match_domains": ["finance"],
                "body": "Normalized trigger 2.",
            },
        ),
        tmp_path / "adv",
        gen_id="gen_norm_2",
    )
    assert (h_norm_2.triggers_dir / "foo.json").is_file()
    assert h_norm_2.load_triggers()[0].trigger_id == "foo"

    # 3. Newline / control-character injection blocked in code_lib and context_trigger
    for bad_lib in ("evil\n", "evil\n.py", "evil\r.py", "evil\x00.py"):
        with pytest.raises(ValueError):
            apply_mutation(
                h0,
                HarnessMutation(
                    mutation_axis="code_lib",
                    mutation_target=bad_lib,
                    summary="Newline injection into code_lib",
                    payload={"source": "def f(): return 1\n"},
                ),
                tmp_path / "adv",
                gen_id="gen_bad_nl",
            )
    for bad_trig in ("foo\n", "foo\n.json", "foo\tbar"):
        with pytest.raises(ValueError):
            apply_mutation(
                h0,
                HarnessMutation(
                    mutation_axis="context_trigger",
                    mutation_target=bad_trig,
                    summary="Control char injection into context_trigger",
                    payload={"match_domains": ["math"], "body": "Body."},
                ),
                tmp_path / "adv",
                gen_id="gen_bad_nl2",
            )

    # 4. gen_id path traversal blocked in both create_empty_bundle and apply_mutation
    for bad_gen in ("../../escaped", "../escape", "sub/dir", "gen\\bad", "gen_1\n"):
        with pytest.raises(ValueError, match="Unsafe gen_id"):
            create_empty_bundle(tmp_path / "adv", gen_id=bad_gen)
        with pytest.raises(ValueError, match="Unsafe gen_id"):
            apply_mutation(
                h0,
                HarnessMutation(
                    mutation_axis="context_always",
                    mutation_target="always.md",
                    summary="Valid edit with malicious gen_id",
                    payload={"content": "Short rule."},
                ),
                tmp_path / "adv",
                gen_id=bad_gen,
            )

    # 5. Updating a legacy .md trigger canonically replaces .md -> .json as 1 logical unit
    b_md = create_empty_bundle(tmp_path / "md_update", gen_id="gen_0000")
    (b_md.triggers_dir / "legacy_card.md").write_text(
        '{"trigger_id": "legacy_card", "match_domains": ["law"]}\n\nOld markdown body.',
        encoding="utf-8",
    )
    b_md_updated = apply_mutation(
        b_md,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="legacy_card",
            summary="Upgrade legacy .md trigger to canonical JSON",
            payload={
                "match_domains": ["law"],
                "body": "Updated canonical JSON trigger body.",
            },
        ),
        tmp_path / "md_update",
        gen_id="gen_0001",
    )
    assert b_md_updated.verify_integrity()
    assert not (b_md_updated.triggers_dir / "legacy_card.md").exists()
    assert (b_md_updated.triggers_dir / "legacy_card.json").is_file()
    assert b_md_updated.load_triggers()[0].body == "Updated canonical JSON trigger body."

    # 6. metabolism_sink cannot expand always.md or accept non-string new_always_text
    h_big_trig = apply_mutation(
        h0,
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="big_trig",
            summary="Large trigger to sink",
            payload={"match_domains": ["math"], "body": "P" * 500},
        ),
        tmp_path / "adv",
        gen_id="gen_big_trig",
    )
    with pytest.raises(ValueError, match="cannot expand context/always.md"):
        apply_mutation(
            h_big_trig,
            build_sink_mutation(
                lib_name="calc_helper",
                source="def add(a, b): return a + b\n",
                summary="Attempt to sneak text into always.md during sink",
                remove_trigger_ids=["big_trig"],
                new_always_text="S" * 80,
            ),
            tmp_path / "adv",
            gen_id="gen_bad_sink_expand",
        )
    with pytest.raises(ValueError, match="must be a string"):
        apply_mutation(
            h_big_trig,
            HarnessMutation(
                mutation_axis="metabolism_sink",
                mutation_target="calc_helper",
                summary="Non-string new_always_text",
                payload={
                    "lib_name": "calc_helper",
                    "source": "def add(a, b): return a + b\n",
                    "remove_trigger_ids": ["big_trig"],
                    "new_always_text": 12345,
                },
            ),
            tmp_path / "adv",
            gen_id="gen_bad_sink_type",
        )

    # 7. NaN / Inf primary_score MUST fail RegressionBudget and trigger rollback in evolve_step
    from metron.outer.metrics import check_regression_gate

    base_o = {"t1": EpisodeOutcome("t1", "g0", "d0", True, 1.0)}
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        cand_o = {"t1": EpisodeOutcome("t1", "g1", "d1", True, bad_score)}
        ok, viols, _, score_fgt = check_regression_gate(base_o, cand_o, RegressionBudget())
        assert ok is False
        assert math.isinf(score_fgt)
        assert any("non_finite_primary_score" in v for v in viols)

    # Also verify full OuterHarnessEngine.evolve_step rejects NaN candidate score & logs rollback
    t_nan = OuterTask(task_id="t_nan", domain="math", prompt="Compute finite value.")

    def nan_solver(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        if bundle.load_episodic():
            return {"passed": True, "score": float("nan")}
        return {"passed": False, "score": 0.2}

    env_nan = GenericStreamTaskEnv(
        solver_fn=nan_solver,
        verifier_fn=lambda t, o: (bool(o["passed"]), float(o["score"]), [] if o["passed"] else ["PROCEDURAL_ERR"], {"domain": t.domain}),
    )
    eng_nan = OuterHarnessEngine(
        env=env_nan,
        root_dir=tmp_path / "nan_engine",
        proposer=CallableMetaProposer(
            lambda b, d, f, axes: HarnessMutation(
                mutation_axis="context_episodic",
                mutation_target="epi_nan",
                summary="Mutation causing NaN score",
                payload={
                    "entry_id": "epi_nan",
                    "task_id": "t_nan",
                    "domain": "math",
                    "lesson": "Trigger NaN path.",
                },
            )
        ),
    )
    h_nan0 = eng_nan.initialize_empty_bundle()
    res_nan = eng_nan.evolve_step(h_nan0, train_tasks=[t_nan], validation_tasks=[t_nan])
    assert res_nan.adopted is False
    assert res_nan.active_bundle.bundle_digest == h_nan0.bundle_digest
    assert any("non_finite" in v for v in res_nan.regression_violations)
    assert len(eng_nan.load_failed_mutations()) == 1


# =============================================================================
# v0.5.1 Universal Two-Tier Gate Amortization Tests
# =============================================================================


def test_v051_pre_gate_rejects_broken_python_and_failing_self_test_at_zero_eval_cost(
    tmp_path: Path,
) -> None:
    """Broken Python syntax/compile errors, failing/hanging self_test(), and custom pre_gate_fn
    MUST reject & rollback BEFORE running any expensive validation or anchor evaluations."""
    t_train = OuterTask(task_id="t_train", domain="physics", prompt="Solve numeric problem.")
    t_val = OuterTask(task_id="t_val", domain="physics", prompt="Validate numeric problem.")
    t_anchor = OuterTask(task_id="t_anchor", domain="physics", prompt="Regression anchor.")

    call_log: list[tuple[str, str]] = []

    def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        call_log.append((task.task_id, bundle.gen_id))
        if task.task_id == "t_anchor":
            return {"passed": True, "score": 1.0, "faults": []}
        if "good_helper" in bundle.list_lib_modules():
            mod = bundle.load_lib_module("good_helper")
            return {"passed": True, "score": float(mod.score_val()), "faults": []}
        return {"passed": False, "score": 0.1, "faults": ["SOLVER_ERROR"]}

    env = GenericStreamTaskEnv(
        solver_fn=solver_fn,
        verifier_fn=lambda t, o: (bool(o["passed"]), float(o["score"]), list(o["faults"]), {"domain": t.domain}),
    )

    queued_mutations: list[HarnessMutation] = [
        # 1. Broken Python syntax error
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="broken_syntax",
            summary="Broken syntax code_lib",
            payload={"source": "def bad_fn(:\n    return 1\n"},
        ),
        # 2. Valid AST but invalid Python bytecode (top-level return caught by py_compile)
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="broken_compile",
            summary="Top-level return caught by py_compile",
            payload={"source": "return 42\n"},
        ),
        # 3. Valid syntax but failing self_test()
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="failing_selftest",
            summary="Failing self_test()",
            payload={
                "source": (
                    "def score_val() -> float:\n"
                    "    return 1.0\n\n"
                    "def self_test() -> None:\n"
                    "    assert score_val() == 2.0, 'expected 2.0'\n"
                )
            },
        ),
        # 4. Hanging self_test() caught by timeout
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="timeout_selftest",
            summary="Hanging self_test()",
            payload={
                "source": (
                    "import time\n"
                    "def self_test() -> None:\n"
                    "    time.sleep(5.0)\n"
                )
            },
        ),
        # 5. Valid code_lib with passing self_test() -> proceeds to validation & adopts!
        HarnessMutation(
            mutation_axis="code_lib",
            mutation_target="good_helper",
            summary="Valid helper with passing self_test()",
            payload={
                "source": (
                    "def score_val() -> float:\n"
                    "    return 1.0\n\n"
                    "def self_test() -> bool:\n"
                    "    assert score_val() == 1.0\n"
                    "    return True\n"
                )
            },
        ),
    ]
    idx = [0]

    def seq_proposer(b: HarnessBundle, d: Any, f: Sequence[dict[str, Any]], axes: Sequence[str]) -> HarnessMutation | None:
        m = queued_mutations[idx[0]]
        idx[0] += 1
        return m

    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "pre_gate_engine",
        proposer=CallableMetaProposer(seq_proposer),
        pre_gate_timeout_sec=0.35,
    )
    h0 = engine.initialize_empty_bundle()

    # Steps 1-4 MUST all fail at pre-gate with ZERO validation/anchor episodes run!
    expected_markers = (
        "compile_check_failed",
        "compile_check_failed",
        "self_test_failed",
        "self_test_timeout",
    )
    for expected_marker in expected_markers:
        call_log.clear()
        res = engine.evolve_step(
            h0,
            train_tasks=[t_train],
            validation_tasks=[t_val],
            regression_anchor_tasks=[t_anchor],
        )
        assert res.adopted is False
        assert res.active_bundle.bundle_digest == h0.bundle_digest
        assert res.reason.startswith("pre_gate_failed:")
        assert expected_marker in res.reason
        assert res.base_val_outcomes == {}
        assert res.cand_val_outcomes == {}
        assert res.base_anchor_outcomes == {}
        assert res.cand_anchor_outcomes == {}
        # ONLY the single train task ran; 0 validation and 0 anchor calls!
        assert call_log == [("t_train", h0.gen_id)]

    failed = engine.load_failed_mutations()
    assert len(failed) == 4
    assert all(f["reason"].startswith("pre_gate_failed:") for f in failed)

    # Step 5: passing self_test() passes pre-gate, runs validation + anchor, and adopts!
    call_log.clear()
    res_ok = engine.evolve_step(
        h0,
        train_tasks=[t_train],
        validation_tasks=[t_val],
        regression_anchor_tasks=[t_anchor],
    )
    assert res_ok.adopted is True
    assert "good_helper" in res_ok.active_bundle.list_lib_modules()
    assert "t_val" in res_ok.cand_val_outcomes
    assert "t_anchor" in res_ok.cand_anchor_outcomes

    # Custom pre_gate_fn also blocks BEFORE validation/anchor evals
    custom_called: list[str] = []

    def custom_gate(cand: HarnessBundle, mut: HarnessMutation) -> tuple[bool, str]:
        custom_called.append(mut.mutation_target)
        return False, "custom_policy_blocked"

    eng_custom = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "custom_pregate",
        proposer=CallableMetaProposer(lambda b, d, f, axes: queued_mutations[4]),
        pre_gate_fn=custom_gate,
    )
    hc0 = eng_custom.initialize_empty_bundle()
    call_log.clear()
    res_c = eng_custom.evolve_step(
        hc0,
        train_tasks=[t_train],
        validation_tasks=[t_val],
        regression_anchor_tasks=[t_anchor],
    )
    assert res_c.adopted is False
    assert res_c.reason == "pre_gate_failed: custom_policy_blocked"
    assert custom_called == ["good_helper"]
    assert call_log == [("t_train", hc0.gen_id)]


def test_v051_lightweight_episodic_dedup_vs_heavy_structural_gating(tmp_path: Path) -> None:
    """Lightweight episodic admission validates schema, evidence_ref, (domain, signature) dedup,
    and max_episodic_entries cap at 0 anchor eval calls, while heavy structural mutations ALWAYS
    run the full RegressionBudget gate."""
    t_train = OuterTask(task_id="t_proc", domain="finance", prompt="Format output carefully.")
    t_anchor = OuterTask(task_id="t_anchor", domain="finance", prompt="Previously solved anchor.")

    eval_calls: list[tuple[str, str]] = []

    def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
        eval_calls.append((task.task_id, bundle.gen_id))
        if task.task_id == "t_anchor":
            triggers = {c.trigger_id for c in bundle.load_triggers()}
            if "trig_bad_struct" in triggers:
                return {"passed": False, "score": 0.0, "faults": ["REGRESSION_BREAK"]}
            return {"passed": True, "score": 1.0, "faults": []}
        return {"passed": False, "score": 0.2, "faults": ["PROCEDURAL_FORMAT_ERR"]}

    env = GenericStreamTaskEnv(
        solver_fn=solver_fn,
        verifier_fn=lambda t, o: (bool(o["passed"]), float(o["score"]), list(o["faults"]), {"domain": t.domain}),
    )

    proposals = [
        # 1. Valid episodic entry (domain="finance", sig="sig_alpha") -> fast-admitted at 0 anchor calls
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_1",
            summary="First unique episodic lesson",
            payload={
                "entry_id": "epi_1",
                "task_id": "t_proc",
                "domain": "finance",
                "fault_codes": ["PROCEDURAL_FORMAT_ERR"],
                "signature": "sig_alpha",
                "lesson": "Keep decimal precision intact.",
                "evidence_ref": "trace:ep_001",
            },
        ),
        # 2. Duplicate (domain, signature) with different entry_id & casing -> rejected at 0 anchor calls!
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_dup",
            summary="Duplicate (domain, signature)",
            payload={
                "entry_id": "epi_dup",
                "task_id": "t_proc",
                "domain": "Finance",
                "fault_codes": ["PROCEDURAL_FORMAT_ERR"],
                "signature": "SIG_ALPHA",
                "lesson": "Redundant duplicate lesson.",
                "evidence_ref": "trace:ep_002",
            },
        ),
        # 3. Missing evidence_ref -> rejected at 0 anchor calls!
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_no_ref",
            summary="Missing evidence_ref",
            payload={
                "entry_id": "epi_no_ref",
                "task_id": "t_proc",
                "domain": "finance",
                "signature": "sig_beta",
                "lesson": "Lesson lacking evidence_ref.",
                "evidence_ref": "",
            },
        ),
        # 4. Second unique (domain, signature) reaches max_episodic_entries=2 -> fast-admitted!
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_2",
            summary="Second unique episodic lesson",
            payload={
                "entry_id": "epi_2",
                "task_id": "t_proc",
                "domain": "finance",
                "signature": "sig_beta",
                "lesson": "Validate table alignment.",
                "evidence_ref": "trace:ep_004",
            },
        ),
        # 5. Third unique entry exceeds max_episodic_entries=2 -> rejected at 0 anchor calls!
        HarnessMutation(
            mutation_axis="context_episodic",
            mutation_target="epi_3_overcap",
            summary="Third entry exceeds cap",
            payload={
                "entry_id": "epi_3_overcap",
                "task_id": "t_proc",
                "domain": "finance",
                "signature": "sig_gamma",
                "lesson": "Over-cap lesson.",
                "evidence_ref": "trace:ep_005",
            },
        ),
        # 6. Heavy structural mutation (context_trigger) MUST STILL run anchor RegressionBudget gate!
        HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_bad_struct",
            summary="Destructive trigger breaking anchor",
            payload={
                "trigger_id": "trig_bad_struct",
                "match_domains": ["finance"],
                "body": "Bad override breaking anchor.",
            },
        ),
    ]
    step_i = [0]

    def proposer_fn(b: HarnessBundle, d: Any, f: Sequence[dict[str, Any]], axes: Sequence[str]) -> HarnessMutation | None:
        m = proposals[step_i[0]]
        step_i[0] += 1
        return m

    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "lightweight_epi_engine",
        proposer=CallableMetaProposer(proposer_fn),
        lightweight_episodic=True,
        max_episodic_entries=2,
    )
    active = engine.initialize_empty_bundle()

    # Step 1: fast admit via empty validation_tasks -> 0 anchor calls!
    eval_calls.clear()
    r1 = engine.evolve_step(active, train_tasks=[t_train], validation_tasks=[], regression_anchor_tasks=[t_anchor])
    assert r1.adopted is True
    assert r1.reason == "adopted_lightweight_episodic"
    assert eval_calls == [("t_proc", active.gen_id)]
    active = r1.active_bundle
    assert len(active.load_episodic()) == 1

    # Step 2: duplicate (domain, signature) rejected at 0 anchor calls!
    eval_calls.clear()
    r2 = engine.evolve_step(active, train_tasks=[t_train], validation_tasks=[], regression_anchor_tasks=[t_anchor])
    assert r2.adopted is False
    assert "duplicate_domain_signature" in r2.reason
    assert eval_calls == [("t_proc", active.gen_id)]

    # Step 3: missing evidence_ref rejected at 0 anchor calls!
    eval_calls.clear()
    r3 = engine.evolve_step(active, train_tasks=[t_train], validation_tasks=[], regression_anchor_tasks=[t_anchor])
    assert r3.adopted is False
    assert "missing_evidence_ref" in r3.reason
    assert eval_calls == [("t_proc", active.gen_id)]

    # Step 4: explicit fast_episodic_admit=True even WITH non-empty validation_tasks -> 0 anchor/val calls!
    eval_calls.clear()
    r4 = engine.evolve_step(
        active,
        train_tasks=[t_train],
        validation_tasks=[t_train],
        regression_anchor_tasks=[t_anchor],
        fast_episodic_admit=True,
    )
    assert r4.adopted is True
    assert r4.reason == "adopted_lightweight_episodic"
    assert eval_calls == [("t_proc", active.gen_id)]
    active = r4.active_bundle
    assert len(active.load_episodic()) == 2

    # Step 5: cap exceeded (2 >= 2) rejected at 0 anchor calls!
    eval_calls.clear()
    r5 = engine.evolve_step(
        active,
        train_tasks=[t_train],
        validation_tasks=[t_train],
        regression_anchor_tasks=[t_anchor],
        fast_episodic_admit=True,
    )
    assert r5.adopted is False
    assert "episodic_cap_exceeded" in r5.reason
    assert eval_calls == [("t_proc", active.gen_id)]

    # Step 6: heavy structural mutation (context_trigger) STILL runs full anchor RegressionBudget gate!
    eval_calls.clear()
    r6 = engine.evolve_step(
        active,
        train_tasks=[t_train],
        validation_tasks=[t_train],
        regression_anchor_tasks=[t_anchor],
        fast_episodic_admit=True,
    )
    assert r6.adopted is False
    assert any("pass_forgetting_fgt" in v for v in r6.regression_violations)
    assert any(tid == "t_anchor" for tid, _ in eval_calls)


def test_v051_stochastic_anchor_majority_voting_neutralizes_jitter_and_catches_real_fgt(
    tmp_path: Path,
) -> None:
    """anchor_eval_repeats=3 aggregates passed by majority vote (> k/2) and primary_score by
    median, neutralizing a 1/3 stochastic flip while still blocking a genuine 2/3 regression."""
    t_anchor = OuterTask(task_id="anchor_1", domain="finance", prompt="Stable anchor task.")
    t_target = OuterTask(task_id="target_2", domain="finance", prompt="Target task to improve.")

    def make_stochastic_env(cand_anchor_outcomes: list[tuple[bool, float]]) -> GenericStreamTaskEnv:
        cand_anchor_calls = [0]

        def solver_fn(task: OuterTask, compiled: Any, bundle: HarnessBundle, workdir: Path) -> dict[str, Any]:
            has_trig = any(c.trigger_id == "trig_target_fix" for c in bundle.load_triggers())
            if task.task_id == "target_2":
                if has_trig:
                    return {"passed": True, "score": 1.0, "faults": []}
                return {"passed": False, "score": 0.2, "faults": ["PROCEDURAL_FORMAT_ERR"]}
            # anchor_1
            if not has_trig:
                return {"passed": True, "score": 1.0, "faults": []}
            idx = cand_anchor_calls[0] % len(cand_anchor_outcomes)
            cand_anchor_calls[0] += 1
            p_ok, p_score = cand_anchor_outcomes[idx]
            return {"passed": p_ok, "score": p_score, "faults": [] if p_ok else ["DECODE_JITTER"]}

        return GenericStreamTaskEnv(
            solver_fn=solver_fn,
            verifier_fn=lambda t, o: (bool(o["passed"]), float(o["score"]), list(o["faults"]), {"domain": t.domain}),
        )

    proposer = CallableMetaProposer(
        lambda b, d, f, axes: HarnessMutation(
            mutation_axis="context_trigger",
            mutation_target="trig_target_fix",
            summary="Fix target_2 formatting",
            payload={
                "trigger_id": "trig_target_fix",
                "match_domains": ["finance"],
                "body": "Follow exact target_2 format specification.",
            },
        )
    )

    # 1/3 stochastic flip on trial 0: [(False, 0.0), (True, 1.0), (True, 1.0)]
    # With anchor_eval_repeats=1 -> trial 0 flip triggers FALSE FGT rollback!
    eng_single = OuterHarnessEngine(
        env=make_stochastic_env([(False, 0.0), (True, 1.0), (True, 1.0)]),
        root_dir=tmp_path / "anch_k1",
        proposer=proposer,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        anchor_eval_repeats=1,
    )
    h1 = eng_single.initialize_empty_bundle()
    res_k1 = eng_single.evolve_step(
        h1, train_tasks=[t_target], validation_tasks=[t_target], regression_anchor_tasks=[t_anchor]
    )
    assert res_k1.adopted is False
    assert any("pass_forgetting_fgt" in v for v in res_k1.regression_violations)

    # With anchor_eval_repeats=3 -> majority vote (2/3 > 1.5) & median (1.0) neutralize 1/3 flip!
    eng_rep3 = OuterHarnessEngine(
        env=make_stochastic_env([(False, 0.0), (True, 1.0), (True, 1.0)]),
        root_dir=tmp_path / "anch_k3_ok",
        proposer=proposer,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        anchor_eval_repeats=3,
    )
    h3 = eng_rep3.initialize_empty_bundle()
    res_k3_ok = eng_rep3.evolve_step(
        h3, train_tasks=[t_target], validation_tasks=[t_target], regression_anchor_tasks=[t_anchor]
    )
    assert res_k3_ok.adopted is True
    assert res_k3_ok.cand_anchor_outcomes["anchor_1"].passed is True
    assert res_k3_ok.cand_anchor_outcomes["anchor_1"].primary_score == pytest.approx(1.0)
    assert res_k3_ok.cand_anchor_outcomes["anchor_1"].extra["anchor_eval_repeats"] == 3
    assert res_k3_ok.cand_anchor_outcomes["anchor_1"].extra["anchor_pass_votes"] == 2

    # Genuine regression (2/3 fail: [(False, 0.1), (True, 1.0), (False, 0.2)]) MUST STILL rollback!
    eng_rep3_bad = OuterHarnessEngine(
        env=make_stochastic_env([(False, 0.1), (True, 1.0), (False, 0.2)]),
        root_dir=tmp_path / "anch_k3_bad",
        proposer=proposer,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        anchor_eval_repeats=3,
    )
    h3b = eng_rep3_bad.initialize_empty_bundle()
    res_k3_bad = eng_rep3_bad.evolve_step(
        h3b, train_tasks=[t_target], validation_tasks=[t_target], regression_anchor_tasks=[t_anchor]
    )
    assert res_k3_bad.adopted is False
    assert res_k3_bad.cand_anchor_outcomes["anchor_1"].passed is False
    assert res_k3_bad.cand_anchor_outcomes["anchor_1"].primary_score == pytest.approx(0.2)
    assert any("pass_forgetting_fgt" in v for v in res_k3_bad.regression_violations)



