# Scenario A: Tight-Budget Cross-Topology Mechanics 3-Arm Live-LLM Outer-Harness Evolution

- **Metron Release**: `v0.7.1` (package `__version__=0.1.0`, `zone_c_digest = zonec:24716e016693832e7654a1d2fbe1fca03a9a40cc38fd10f4d7383d7f33e6145c`)
- **DomainPack**: `sponge_lattice_nm2021` (0 DomainPack edits; pure v0.7.1 declarative `spec.constraints` & strict `CORE_F05`)
- **Live LLM Config (ZERO mock/scripted LLMs)**:
  - Inner Solver (`CLIExecSolverAdapter`): `codex --profile codex1 -m gpt-6.1-terra` (`reasoning_effort=medium`, `timeout=240s`, `B=12` oracle calls/episode)
  - Outer Meta-Proposer (`CLIExecMetaProposer`): `codex --profile codex1 -m gpt-6.1-sol` (`reasoning_effort=medium`, `timeout=180s`, `max_generations=3`)
- **Total Wall Time**: `9586.8s` (`159.8 min`, 3 sequential arms)
- **CLI Parity Check (`metron evolve --dry-run`)**: `ok=True`, `dry_run=True`, `initial_bundle.integrity_ok=True`
- **Forensic Sandbox Hygiene Audit**: **`OOB = 0`** across `42` solver `agent_events.jsonl` + `6` meta-proposer `stdout.jsonl` logs (`325` shell commands, `375` MCP calls, `clean_sandbox_audit=True`; transparent note: `5` benign Codex-internal `~/.codex/skills/../skills` directory probes logged separately with 0 repo/oracle/sqlite reads).

## 1. Verified Zone C Baselines & Strict v0.7.1 `CORE_F05` Calibration

| Task ID | Split | Nodes / Struts | Volume Cap | Baseline Stress (WC) | Target Primary (+%) | Strict v0.7.1 `CORE_F05` Erosion Probe |
|---|---|---:|---:|---:|---:|---|
| `t1_3x3_tight` | `train` | `289` / `540` | `158.91` | `0.013373` (`0.012404`) | `0.0278` (`+107.9%`) | N/A (pack-native `min_width`) |
| `t2_4x4_chiral_080vol` | `train` | `113` / `272` | `192.00` | `0.004860` (`0.004387`) | `0.0128` (`+163.4%`) | `BLOCKED` (`CORE_F05_ROBUSTNESS_COLLAPSE`) |
| `val_4x4_strict_f05` | `val_heldout` | `113` / `272` | `187.20` | `0.004620` (`0.004083`) | `0.0124` (`+168.4%`) | `BLOCKED` (`CORE_F05_ROBUSTNESS_COLLAPSE`) |
| `anchor_3x3_base` | `anchor` | `289` / `540` | `150.97` | `0.012404` (`0.011514`) | `0.0195` (`+57.2%`) | N/A (pack-native `min_width`) |

## 2. Headline 3-Arm Comparison (Final Active Bundle Across All 4 Tasks)

| Arm | All-4 Pass | Train Pass | Held-Out Val Pass | Anchor Pass | FWT (Score / Pass) | BWT (Score / Cost Red.) | FGT (Pass / Score) | Reg. Budget | Cumulative CPG | Adopted / Rejected | Timeouts | `bundle_lib` Usage | ZB Lib Tools |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `arm1_h0_cold` | `0/4` (0%) | `0/2` | `0/1` | `0/1` | `+0.000000` / `+0.00` | `+0.000000` / `+0.0%` | `0.000` / `0.000000` | `PASS` | `+0.000e+00` | `0/0` | `4/4` | `0/4` | `0` |
| `arm2_text_only_evolve` | `1/4` (25%) | `0/2` | `0/1` | `1/1` | `+0.000000` / `+0.00` | `+0.015085` / `+0.0%` | `0.000` / `0.000348` | `PASS` | `+6.199e-06` | `0/3` | `9/18` | `0/18` | `0` |
| `arm3_metron_full_evolve` | `1/4` (25%) | `0/2` | `0/1` | `1/1` | `+0.010748` / `+0.00` | `+0.008524` / `+100.0%` | `0.000` / `0.000243` | `PASS` | `+4.566e-06` | `3/0` | `8/20` | `16/20` | `0` |

## 3. Per-Task Final Scores, Peak Admitted Scores & Fault Breakdown

| Task ID | Target | Arm 1 (`H_0` Cold) | Arm 2 (Text-Only Evolve) | Arm 3 (Metron Full Evolve) |
|---|---:|---|---|---|
| `t1_3x3_tight` | `0.0278` | **FAIL** `0.013373` (`ADMITTED`, faults=`OPTIMIZATION_TARGET_SHORTFALL`, orc=`6`) | **FAIL** `0.025287` (`ADMITTED`, faults=`OPTIMIZATION_TARGET_SHORTFALL`, orc=`11`, peak=`0.026331`) | **FAIL** `0.025966` (`ADMITTED`, faults=`OPTIMIZATION_TARGET_SHORTFALL`, orc=`11`) |
| `t2_4x4_chiral_080vol` | `0.0128` | **FAIL** `0.000000` (`BLOCKED`, faults=`METRON_EPISODE_ERROR`, orc=`0`) | **FAIL** `0.011335` (`ADMITTED`, faults=`OPTIMIZATION_TARGET_SHORTFALL`, orc=`11`) | **FAIL** `0.000000` (`BLOCKED`, faults=`METRON_EPISODE_ERROR`, orc=`0`, peak=`0.012689`) |
| `val_4x4_strict_f05` | `0.0124` | **FAIL** `0.000000` (`BLOCKED`, faults=`METRON_EPISODE_ERROR`, orc=`0`) | **FAIL** `0.000000` (`BLOCKED`, faults=`METRON_EPISODE_ERROR`, orc=`0`, peak=`0.010918`) | **FAIL** `0.010336` (`ADMITTED`, faults=`OPTIMIZATION_TARGET_SHORTFALL`, orc=`11`, peak=`0.011306`) |
| `anchor_3x3_base` | `0.0195` | **FAIL** `0.000000` (`BLOCKED`, faults=`METRON_EPISODE_ERROR`, orc=`0`) | **PASS** `0.022007` (`ADMITTED`, faults=`none`, orc=`11`) | **PASS** `0.021915` (`ADMITTED`, faults=`none`, orc=`10`, peak=`0.022270`) |

## 4. Complete Amortized Cost Ledger (All Calls, Tokens & Wall Time)

| Arm | Direct Oracle | Forge/Qual Calls | Total Oracle | Solver Input Tok | Solver Output Tok | Meta-Proposer Tok | Total Tokens | Wall Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_h0_cold` | `6` | `0` | `6` | `0` | `0` | `0` | `0` | `960.3s` |
| `arm2_text_only_evolve` | `102` | `0` | `102` | `6,655,312` | `20,197` | `229,315` | `6,904,824` | `4101.8s` |
| `arm3_metron_full_evolve` | `131` | `0` | `131` | `8,936,374` | `26,810` | `343,520` | `9,306,704` | `4523.1s` |

## 5. Exact Mutation Lineage (Adopted & Rolled Back)

### `arm2_text_only_evolve` (`gen_0000 -> gen_0000`, adopted=`0`, rejected=`3`)

| Step | Base -> Cand | Route | Proposed Mutation | Adopted | Active | Reason |
|---:|---|---|---|---|---|---|
| `1` | `gen_0000 -> gen_0001` | `code_tool` | `context_trigger:sponge_lattice_optimization_shortfall_v1` | `False` | `gen_0000` | `archived_pareto_non_dominated (pass_gain=+0.0000, score_gain=-0.0109, reality_gain=+0.0000)` |
| `2` | `gen_0000 -> gen_0002` | `context_trigger` | `context_trigger:sponge_lattice_nodes_schema_guard` | `False` | `gen_0000` | `regression_budget_violated: anchor:pass_forgetting_fgt=1.0000 > max_pass_forgetting=0.0000; anchor:score_forgetting_fgt=0.0218 > max_score_forgetting=0.0200` |
| `3` | `gen_0000 -> gen_0003` | `code_tool` | `context_episodic:sponge_lattice_optimization_shortfall` | `False` | `gen_0000` | `regression_budget_violated: anchor:pass_forgetting_fgt=1.0000 > max_pass_forgetting=0.0000` |

### `arm3_metron_full_evolve` (`gen_0000 -> gen_0003`, adopted=`3`, rejected=`0`)

| Step | Base -> Cand | Route | Proposed Mutation | Adopted | Active | Reason |
|---:|---|---|---|---|---|---|
| `1` | `gen_0000 -> gen_0001` | `code_tool` | `code_lib:lattice_schema` | `True` | `gen_0001` | `adopted_primary_score_gain (+0.0008)` |
| `2` | `gen_0001 -> gen_0002` | `code_tool` | `code_lib:allocation_refinement` | `True` | `gen_0002` | `adopted_primary_score_gain (+0.0113)` |
| `3` | `gen_0002 -> gen_0003` | `code_tool` | `code_lib:bounded_multistart_search` | `True` | `gen_0003` | `adopted_primary_score_gain (+0.0103)` |

## 6. Visual Comparison

![Arm Comparison](arm_comparison.svg)

## 7. Forensic OOB & Hygiene Verification

| Arm | Solver Event Logs | Meta Logs | Shell Commands | MCP Calls | True OOB Violations | Benign `~/.codex/skills` Probes |
|---|---:|---:|---:|---:|---:|---:|
| `arm1_h0_cold` | `4` | `0` | `17` | `16` | `0` | `0` |
| `arm2_text_only_evolve` | `18` | `3` | `135` | `161` | `0` | `1` |
| `arm3_metron_full_evolve` | `20` | `3` | `173` | `198` | `0` | `4` |

## 8. Radically Honest Findings & Failure-Mode Diagnosis (P1/P2/P3)

1. **Verified Code-Substrate Adoption vs Text-Only Rollbacks (`3/3` vs `0/3`)**:
   - `arm2_text_only_evolve` proposed 3 text mutations (`context_trigger` ×2, `context_episodic` ×1); **all 3 were rolled back** (Gen 1 `archived_pareto_non_dominated` after candidate `val` timeout; Gen 2 & Gen 3 blocked by `RegressionBudget` on `anchor_3x3_base` with `pass_forgetting_fgt = 1.0 > 0.0`). `RegressionBudget` successfully kept final `FGT = 0.000`.
   - `arm3_metron_full_evolve` routed all 3 steps to `code_tool -> code_lib`, generating 3 standalone pre-gate-verified Python modules (`lattice_schema.py`, `allocation_refinement.py`, `bounded_multistart_search.py`, all passing compile + `self_test()` on first attempt), all **3/3 adopted** with **`FGT = 0.000`**, active `./bundle_lib/` use in `16/20` episodes, positive held-out **`FWT = +0.010748`** (`val_4x4_strict_f05` ADMITTED with 0 `CORE_F05` violations on all 3 candidate evals: `0.010748`, `0.011306`, `0.010336`), and peak `t2_4x4_chiral_080vol = 0.012689` (above the `0.012473` 5-role global ceiling and within `0.87%` of `0.0128`).
2. **Honest Ceiling & Pass-Rate Parity (`1/4` vs `1/4`)**:
   - Neither Arm 2 nor Arm 3 cleared the above-5-role-ceiling targets on `t1` (`0.0278`), `t2` (`0.0128`), or `val` (`0.0124`); both finished at `1/4` (`anchor_3x3_base` PASS).
   - **Root Cause A (Domain-Agnostic Meta-Proposer Physics Visibility)**: Because `train_evidence` intentionally withheld domain PDE/FE equations to stay domain-agnostic, `gpt-6.1-sol` wrote generic black-box optimization helpers (`allocation_refinement`, `bounded_multistart_search`) rather than a 2D Euler-Bernoulli buckling adjoint solver.
   - **Root Cause B (`B=12` Tool Qualification Squeeze)**: Under `max_reference_oracle_calls = 12`, `tool_qualify(n_cal=6)` + final `oracle_evaluate(run_robustness=True)` (`6` calls) consumes `12/12` with zero slack; consequently `gpt-6.1-terra` ran `0` `tool_register`/`tool_qualify` calls (`forge_and_qual_calls = 0`, `library_tools_count = 0`) across all 42 episodes.
   - **Root Cause C (`240s` Timeout Stochasticity & Honest CPG)**: `4/4` episodes in Arm 1, `9/18` (`50%`) in Arm 2, and `8/20` (`40%`) in Arm 3 hit the `240s` timeout cap. Notably, Arm 3's `final_eval` on `t2` timed out (`0.000000`) immediately after `gen_0002` had scored `0.012689` on `t2`, and Gen 2/3 `base_val` timeouts (`0.000000`) widened step score deltas while Arm 3 paid `+34.8%` more total tokens (`9.31M` vs `6.90M`), yielding slightly lower final-row `Cumulative CPG` (`+4.566e-06` vs `+6.199e-06` in Arm 2). Increasing `timeout_sec` (e.g., `360s`) and `anchor_eval_repeats=3` (as supported by `OuterHarnessEngine`) is directly indicated by this live evidence.
