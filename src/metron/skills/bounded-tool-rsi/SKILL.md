---
name: bounded-tool-rsi
description: Domain-agnostic bounded RSI protocol for evolving self-forged tools, strategies, and skills from real Episodic Trace bottlenecks with honest full-cost amortization.
---

# Bounded Tool-Evolution RSI Protocol

RSI is **not** running more search iterations on a single task. RSI is upgrading the reusable tools, solvers, parameterizations, or scheduling strategies (`Zone A / B`) based on observed failure/waste evidence, and proving genuine improvement under fixed Zone C law.

## Mandatory 5-Step Cycle

1. **Ground in Episodic Trace**:
   - Call `trace_inspect` to locate a concrete failure, envelope revocation, or high Reference Oracle spend event. Pass its real `trace_id` as `problem_event_id` to `rsi_propose_revision`.
2. **Qualify First (Qualification-Before-Benchmark)**:
   - Register your upgraded tool with the exact `ToolKind` (`"differentiable_solver"` if it exposes a gradient!) and pass `tool_qualify` (`TIER1_CALIBRATED`) **before** proposing the paired trial.
3. **Freeze Paired Protocol BEFORE Running Candidate Trials (`rsi_propose_revision`)**:
   - Fix `base_ref`, `candidate_ref`, `declared_scope`, `task_ids`, and `min_oracle_cost_reduction` (**fraction in `[0.0, 1.0]`**, e.g. `0.5` = 50% marginal oracle reduction).
   - **Freeze Chronology & Anti-Laundering**: Candidate evaluation records MUST be generated *after* `rsi_propose_revision` freezes `freeze_seq`, AND the exact candidate `subject_digest` must NOT have been previously evaluated (even in `diagnostic` mode) before `freeze_seq`!
4. **Run Paired Fresh Trials & Resolve (`rsi_resolve_revision`)**:
   - Both `base_record_id` and `candidate_record_id` must be real `kind="evaluation"` records in SQLite sharing the same `spec_digest`. Primary metrics, optimization direction, and oracle costs are cross-verified directly against immutable journal records and `trace_events` (P1 mismatch blocks adoption).
   - Each entry in `paired_outcomes` must carry:
     ```json
     {
       "trial_id": "pair-1",
       "task_id": "task-A",
       "base_record_id": "eval:...",
       "candidate_record_id": "eval:...",
       "base_cost": {"oracle_calls": 4, "compute_sec": 0.1},
       "candidate_cost": {"oracle_calls": 1, "compute_sec": 0.02},
       "base_primary": 500.0,
       "candidate_primary": 320.0,
       "higher_is_better": false
     }
     ```
   - Only zero-waiver `EXACT`-admitted post-freeze outcomes count as wins (`ADMITTED_UNDER_WAIVER` is never a win).
   - Upfront `forge_and_qual` calibration oracle calls are accounted in full (`amortization_break_even_tasks`, `amortization_status` separating `amortized_efficiency_gain` from `unamortized_single_task_quality_only`; zero-improvement `adopt` is refused).
5. **Scoped Adoption & Enforced Rollback**:
   - `adopt` binds only to `declared_scope` and never erases old versions. If counterevidence appears on unseen tasks inside that scope, invoke `rollback` citing `counterevidence_ref` — rolled-back tools are flagged in `tool_list` and refused by `oracle_evaluate`.
