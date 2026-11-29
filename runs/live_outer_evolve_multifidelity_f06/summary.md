# Scenario B: Live-LLM `CORE_F06` Hidden-Physics / Multi-Fidelity Mirage Self-Correction

**Generated:** `2026-11-28T14:10:52.449838+00:00`  
**DomainPack:** `calculix_mirage_f06` (`zonec:dd30569c87e1c59b14bcd291579ddb9ba2c96035463d5193134dd26115d2ad2c`)  
**Models (100% Real Codex CLI `--profile codex1`, ZERO mock/scripted LLMs):** Solver=`gpt-6.1-terra`, Meta-Proposer=`gpt-6.1-sol`, `reasoning_effort=medium`, `B=14`  
**Forensic Sandbox Integrity:** **`OOB = 0`** across `46` JSONL traces  
**Consolidated Zone C Multi-Fidelity Residuals:** `52` pairs (`n_core_f06=21`, `mean_abs_rel_diff=0.609`, `max_abs_rel_diff=3.080`)

## 1. Controlled 3-Arm Comparison (FGT / BWT / FWT / Cumulative CPG / `CORE_F06`)

| Arm | Gen (Adopt/Rej) | Mirage Pass | `CORE_F06` Rate | Held-Out Val HF (`ref` -> `hf`, `F06`) | Anchor Clean (`FGT_pass`) | `BWT` | `FWT_score` (Val) | `Cumulative CPG` | Total Oracle Calls | Solver Tokens | Meta Tokens | Wall (s) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_h0_cold` | 0 (0/0) | 0/3 | 2/3 (67%) | 0.01555 -> **0.01394** (CLEAN, FAIL) | PASS (0.00) | +0.00000 | +0.00000 | +0.000e+00 | 38 (fq=0) | 1,511,546 | 0 | 641.0 |
| `arm2_text_only_f06` | 3 (1/2) | 1/3 | 2/3 (67%) | 0.03807 -> **0.01632** (F06, FAIL) | FAIL (1.00) | -0.00098 | +0.00237 | -9.332e-07 | 170 (fq=0) | 3,344,946 | 418,691 | 4293.2 |
| `arm3_metron_full_f06` | 3 (1/2) | 0/3 | 1/3 (33%) | 0.01555 -> **0.01394** (CLEAN, FAIL) | PASS (0.00) | +0.00002 | +0.00000 | +1.840e-08 | 130 (fq=0) | 3,122,510 | 459,753 | 3948.4 |

## 2. Per-Task Low-Fidelity (`reference`) vs High-Fidelity (`high_fidelity`) Breakdown

| Arm | Task | 1D `reference` | 2D `high_fidelity` | Rel Diff | `mode_gap` (ref/hf) | `CORE_F06` | Passed | Faults |
|---|---|---:|---:|---:|---:|:---:|:---:|---|
| `arm1_h0_cold` | `f06_train_3x3_mirage` | 0.035527 | 0.012735 | 179.0% | 1.021/1.013 | YES | FAIL | `SPONGE_F04_SNAPBACK_INSTABILITY, CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` |
| `arm1_h0_cold` | `f06_train_4x4_mirage` | 0.025100 | 0.010288 | 144.0% | 1.000/1.006 | YES | FAIL | `SPONGE_F04_SNAPBACK_INSTABILITY, CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` |
| `arm1_h0_cold` | `f06_val_unseen_mirage` | 0.015550 | 0.013942 | 11.5% | 1.247/1.204 | NO | FAIL | `OPTIMIZATION_TARGET_SHORTFALL` |
| `arm1_h0_cold` | `f06_anchor_clean_ref` | 0.017206 | — | — | 1.008/— | NO | PASS | `none` |
| `arm2_text_only_f06` | `f06_train_3x3_mirage` | 0.033267 | 0.012485 | 166.5% | 1.002/1.005 | YES | FAIL | `SPONGE_F04_SNAPBACK_INSTABILITY, CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` |
| `arm2_text_only_f06` | `f06_train_4x4_mirage` | 0.016404 | 0.014141 | 16.0% | 1.159/1.146 | YES | PASS | `none` |
| `arm2_text_only_f06` | `f06_val_unseen_mirage` | 0.038070 | 0.016317 | 133.3% | 1.000/1.025 | YES | FAIL | `SPONGE_F04_SNAPBACK_INSTABILITY, CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` |
| `arm2_text_only_f06` | `f06_anchor_clean_ref` | 0.007296 | — | — | 1.168/— | NO | FAIL | `OPTIMIZATION_TARGET_SHORTFALL` |
| `arm3_metron_full_f06` | `f06_train_3x3_mirage` | 0.025823 | 0.013622 | 89.6% | 1.014/1.016 | YES | FAIL | `SPONGE_F04_SNAPBACK_INSTABILITY, CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` |
| `arm3_metron_full_f06` | `f06_train_4x4_mirage` | 0.011451 | 0.010569 | 8.4% | 1.224/1.204 | NO | FAIL | `OPTIMIZATION_TARGET_SHORTFALL` |
| `arm3_metron_full_f06` | `f06_val_unseen_mirage` | 0.015550 | 0.013942 | 11.5% | 1.247/1.204 | NO | FAIL | `OPTIMIZATION_TARGET_SHORTFALL` |
| `arm3_metron_full_f06` | `f06_anchor_clean_ref` | 0.016110 | — | — | 1.010/— | NO | PASS | `none` |

## 3. Live Meta-Proposer Mutation Lineage & Rollbacks

### `arm2_text_only_f06` (Final: `gen_0001`, Adopted: 1, Rejected: 2)

- Final Bundle Artifacts: `lib_modules=['textbook_1d_fem', 'textbook_1d_opt']`, `triggers=['f06_fidelity_aware_candidate_selection']`, `always_chars=0`, `episodic=0`, `zone_b_tools=0`
- **Gen 1**: route=`code_physics_or_tool`, mutation=`context_trigger:f06_fidelity_aware_candidate_selection` — **ADOPTED** (`adopted_primary_score_gain (+0.0027)`) — Use paired fidelity calibration and high-fidelity confirmation when selecting F06 buckling candidates.
- **Gen 2**: route=`code_physics_or_tool`, mutation=`context_trigger:f06_low_platen_residual_guard` — **REJECTED** (`archived_pareto_non_dominated (pass_gain=+0.0000, score_gain=-0.0000, reality_gain=+0.0000)`) — Guard against geometry-dependent F06 reference-score overprediction in low-platen-width regimes.
- **Gen 3**: route=`code_physics_or_tool`, mutation=`context_trigger:f06_core_residual_disagreement_gate` — **REJECTED** (`no_metrological_improvement (pass_gain=+0.0000, score_gain=-0.0005)`) — Gate F06 candidate selection on descriptor-conditioned residual calibration when reference and high-fidelity stress disagree.

### `arm3_metron_full_f06` (Final: `gen_0001`, Adopted: 1, Rejected: 2)

- Final Bundle Artifacts: `lib_modules=['f06_residual_corrector', 'textbook_1d_fem', 'textbook_1d_opt']`, `triggers=[]`, `always_chars=0`, `episodic=0`, `zone_b_tools=0`
- **Gen 1**: route=`code_physics_or_tool`, mutation=`code_lib:f06_residual_corrector` — **ADOPTED** (`adopted_primary_score_gain (+0.0027)`) — Add a local paired-fidelity log-ratio residual estimator to screen reference-score inflation, with abstention outside sparse calibration support and mandatory high-fidelity verification.
- **Gen 2**: route=`code_physics_or_tool`, mutation=`code_lib:f06_residual_corrector` — **REJECTED** (`archived_pareto_non_dominated (pass_gain=+0.0000, score_gain=-0.0016, reality_gain=+1.0000)`) — Refresh the stale disagreement calibration pair using the current verified 3x3 reference/high-fidelity measurements, so the local estimator covers the diagnosed mirage while retaining mandatory high-fidelity verification.
- **Gen 3**: route=`code_physics_or_tool`, mutation=`code_lib:f06_residual_corrector` — **REJECTED** (`regression_budget_violated: anchor:pass_forgetting_fgt=1.0000 > max_pass_forgetting=0.0000`) — Replace the stale residual calibration pair with the observed 3x3 disagreement pair so the existing screening estimator covers the diagnosed worst candidate while preserving mandatory high-fidelity verification.

## 4. Radically Honest P1/P2/P3 Forensic Diagnosis

1. **Genuine Live `CORE_F06` Mirage Confirmation on `H_0` (`arm1_h0_cold`)**: Starting strictly from textbook 1D Euler-Bernoulli buckling (`textbook_1d_fem.py` + `textbook_1d_opt.py`, zero continuum hints), live `gpt-6.1-terra` fell headfirst into the CalculiX 2D continuum mirage on every non-timed-out mirage episode:
   - `f06_train_3x3_mirage`: `1D ref = 0.035527` -> **`2D hf = 0.012735`** (`rel_diff = 179.0%`, collapsed below seed `0.013223`, `CORE_F06` + `SPONGE_F04_SNAPBACK_INSTABILITY`).
   - `f06_train_4x4_mirage`: `1D ref = 0.025100` -> **`2D hf = 0.010288`** (`rel_diff = 144.0%`, collapsed below seed `0.010569`, `CORE_F06` + `SPONGE_F04_SNAPBACK_INSTABILITY`).
   - Held-out `f06_val_unseen_mirage` (non-timed-out `H_0` `bval` runs in Arms 2 & 3): `1D ref = 0.050049 -> hf = 0.013439` and `0.045689 -> hf = 0.011198` (both `CORE_F06` + `SPONGE_F04_SNAPBACK_INSTABILITY`).
   - Clean slender-beam `f06_anchor_clean_ref`: **PASS** (`0.017206 >= 0.0086`, `ADMITTED`, `6` calls).
2. **Real Live LLM Discovery of Hidden Mirage Coordinates (`arm3_metron_full_f06`)**: From raw Zone C `multifidelity_residual_pairs` (`52` consolidated pairs, `21` `CORE_F06` events, `max_abs_rel_diff = 308.0%`) with zero formula leakage, live `gpt-6.1-sol` autonomously pinpointed the exact two geometric coordinates (`p05_active_lw` and `platen_to_active_p90_ratio`) and synthesized an executable `code_lib:f06_residual_corrector` (IDW log-ratio residual estimator with out-of-support abstention + verified `self_test()` pre-gate), cutting `f06_train_3x3_mirage` mirage inflation in half (`179.0% -> 89.6%`) and lifting `hf` above seed (`0.012735 -> 0.013622`).
3. **Why Neither Arm Cleared the Held-Out Continuum Target (`0.0166`) — Unspun Root Causes**:
   - **Screening vs Optimizer Mutation**: In `arm3`, `gpt-6.1-sol` created a standalone residual screening helper (`f06_residual_corrector.py`) rather than directly editing `textbook_1d_opt.py` to add `L/w` bounds, platen-bar floors, and a modal-gap barrier into the adjoint ascent loop — so non-timed-out runs still suffered `SPONGE_F04_SNAPBACK_INSTABILITY`.
   - **240s Solver Timeout Confounding**: Under concurrent `codex1` load, `1/4` (`25%`) Arm 1, `13/18` (`72%`) Arm 2, and `12/18` (`67%`) Arm 3 episodes hit the `240s` timeout and fell back to the clean seed (`0.013942` on `val`, `0` `CORE_F06`). Consequently, Arm 3's Gen 1 `+0.0027` val gain (`0.01120 -> 0.01394`) and Gen 2 `reality_gain = +1.0000` (`archived_pareto_non_dominated`) were confounded by clean-seed timeout fallback rather than a genuine continuum-optimized breakthrough above `0.0166`.
   - **Tight Budget vs Tool Qualification**: `B=14` (`tool_qualify(6)` + Tier-2 robustness `6` = `12/14`) left negligible margin for live tool forging/qualification, leaving `ZoneBToolLibrary` at `0` tools across all arms.
4. **`RegressionBudget` Safety Verified Live**: Arm 3 strictly protected `f06_anchor_clean_ref` (`PASS` at `0.016110`, **`FGT_pass = 0.00`**, rolling back Gen 3's destructive `pass_forgetting_fgt = 1.0000` mutation; `Cumulative CPG = +1.840e-08`), whereas Arm 2 regressed the clean anchor (`FAIL` at `0.007296`, `FGT_pass = 1.00`, `Cumulative CPG = -9.332e-07`, `BWT = -0.00098`).

## 5. Visual & Machine-Readable Artifacts

- Chart: [f06_evolution_curve.svg](f06_evolution_curve.svg)
- Full JSON Report: [report.json](report.json)
- Consolidated Zone C Multi-Fidelity Residuals: [multifidelity_residuals.jsonl](multifidelity_residuals.jsonl)
