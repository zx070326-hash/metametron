# Scenario C: Live-LLM Non-Mechanics Multiband Photonic-Thermal-EMC Outer-Harness Evolution

## 1. Experiment Protocol & Integrity Verification
- **DomainPack**: `multiband_photonic_emc` (ZERO edits to `src/metron/*` or `tests/*`)
- **Zone C Digest**: `zonec:a21412572e68f533fe42c121620dbde6392a801dd596ebd53c5c59648d8afff8` (bit-identical across all episodes, arms, and CLI dry-run: `True`)
- **LLM Backbone**: REAL `/Users/alienation/.local/bin/codex --profile codex1 -m gpt-6.1-sol` (`model_reasoning_effort="medium"`) for BOTH inner Solver (`timeout=300s`) and outer Meta-Proposer (`timeout=180s`), executed sequentially, ZERO mocks/scripts.
- **Outer-Harness Driver**: Direct `CLIExecSolverAdapter` + `CLIExecMetaProposer` + `run_automated_outer_loop` (`max_generations=3`, `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)`, `ParetoArchive`).
- **CLI Zero-Glue Parity (`metron evolve --dry-run`)**: **`PASS`** (`returncode=0`, `wall=0.3908s`).
- **Forensic OOB Audit**: **`OOB = 0`** across `40` Codex JSONL traces (`{'arm1_h0_cold': 0, 'arm2_text_only_photonic': 0, 'arm3_metron_full_photonic': 0}`; `19` benign exclusion-glob / nonexistent `AGENTS.md` startup probes transparently logged in `report.json`).
- **Anti-Leakage Audit (Meta-Proposer inputs)**: **`0` leakage hits** (held-out `val_v3_strict_robust` & `anchor_broadband` NEVER visible to Meta-Proposer).
- **Solver Timeout Census (`timeout=300s`)**: `19/34` episodes timed out before turn completion (`{'arm1_h0_cold': 1, 'arm2_text_only_photonic': 7, 'arm3_metron_full_photonic': 11}`; timed-out turns report `saw_usage=False` / `0` billed tokens in Codex JSONL because `codex --json` emits usage only on `turn.completed`).

## 2. Pure v0.7.1 Declarative Spec Stream & Starting Seed
- **Starting Seed (`starting_design.json`)**: Suboptimal 6-layer, 5-material (`SiO2, PDMS, TiO2, MgF2, Ag`), `max_porosity=0.72`, `total_thickness_um=18.9 um` seed (`score=2.2462`, `gamut=27.84% sRGB`, fails all 4 declarative constraints on `train`/`val`).
- **`train_1_v2_parsimony`**: `n_layers <= 5`, `n_materials <= 4`, `max_porosity <= 0.65`, `total_thickness_um <= 18.0`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.
- **`val_v3_strict_robust`** (held-out): `n_layers <= 5`, `n_materials <= 4`, `max_porosity <= 0.62`, `total_thickness_um <= 17.5`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.
- **`anchor_broadband`**: `n_layers <= 15`, `total_thickness_um <= 20.0`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.

## 3. Final Cross-Arm Ground-Truth Comparison

| Arm | Final Bundle | Train Pass / Score | Held-Out Val Pass / Score | Anchor Pass / Score | FWT Val (Pass / Score) | FGT Anchor (Pass / Score) | BWT Train (Score) | Cumulative CPG | Oracle (Dir+FQ) | Solver Tokens | Meta Tokens | Lib Tools | OOB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arm1_h0_cold` | `gen_0000` | FAIL (`0.000`) | FAIL (`20.438`) | FAIL (`19.148`) | `+0.00` / `+0.000` | `0.00` / `0.000` | `+0.000` | `+0.000000` | `24` (`24+0`) | `1,243,857` | `0` | `0` | `0` |
| `arm2_text_only_photonic` | `gen_0002` | FAIL (`18.133`) | FAIL (`17.389`) | FAIL (`11.474`) | `+0.00` / `-3.049` | `0.00` / `7.674` | `+18.133` | `+0.001425` | `105` (`105+0`) | `4,735,124` | `211,977` | `0` | `0` |
| `arm3_metron_full_photonic` | `gen_0003` | FAIL (`0.000`) | FAIL (`19.977`) | FAIL (`2.246`) | `+0.00` / `-0.460` | `0.00` / `16.902` | `+0.000` | `-0.005342` | `94` (`94+0`) | `2,799,838` | `235,571` | `0` | `0` |

## 4. Detailed Final Design Metrics per Arm & Task

| Arm | Task | Admission | Score | Layers | Mats | Max Porosity | Thick (um) | Gamut % | dE00 / dEab | R_sol / R_NIR | eps_0 / eps_h | SE (dB) | WC Feasible | Faults |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arm1_h0_cold` | `train_1_v2_parsimony` | `BLOCKED` | `0.000` | `0` | `0` | `—` | `0.00` | `0.0%` | `999.00` / `999.00` | `0.000` / `0.000` | `0.000` / `0.000` | `0.0` | `False` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL, MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, MB_F05_RF_SHIELDING_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm1_h0_cold` | `val_v3_strict_robust` | `BLOCKED` | `20.438` | `4` | `2` | `0.600` | `16.95` | `105.0%` | `0.69` / `2.24` | `0.707` / `0.985` | `0.948` / `0.921` | `62.1` | `False` | `MB_F03_SOLAR_REFLECTANCE_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm1_h0_cold` | `anchor_broadband` | `BLOCKED` | `19.148` | `5` | `2` | `0.800` | `19.50` | `104.6%` | `1.11` / `2.19` | `0.712` / `0.985` | `0.946` / `0.902` | `62.1` | `False` | `MB_F03_SOLAR_REFLECTANCE_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm2_text_only_photonic` | `train_1_v2_parsimony` | `BLOCKED` | `18.133` | `3` | `2` | `0.600` | `17.15` | `94.8%` | `0.99` / `3.22` | `0.695` / `0.985` | `0.951` / `0.920` | `62.1` | `False` | `MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm2_text_only_photonic` | `val_v3_strict_robust` | `BLOCKED` | `17.389` | `3` | `3` | `0.600` | `17.12` | `95.2%` | `0.95` / `2.62` | `0.728` / `0.985` | `0.945` / `0.901` | `60.2` | `False` | `MB_F01_GAMUT_BELOW_SPEC, MB_F03_SOLAR_REFLECTANCE_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm2_text_only_photonic` | `anchor_broadband` | `BLOCKED` | `11.474` | `7` | `2` | `0.800` | `19.22` | `107.9%` | `0.61` / `3.38` | `0.510` / `0.963` | `0.915` / `0.875` | `60.2` | `False` | `MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm3_metron_full_photonic` | `train_1_v2_parsimony` | `BLOCKED` | `0.000` | `0` | `0` | `—` | `0.00` | `0.0%` | `999.00` / `999.00` | `0.000` / `0.000` | `0.000` / `0.000` | `0.0` | `False` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL, MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, MB_F05_RF_SHIELDING_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm3_metron_full_photonic` | `val_v3_strict_robust` | `BLOCKED` | `19.977` | `4` | `2` | `0.600` | `17.05` | `103.8%` | `1.11` / `2.83` | `0.693` / `0.985` | `0.949` / `0.908` | `62.1` | `False` | `MB_F03_SOLAR_REFLECTANCE_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE, CORE_F05_ROBUSTNESS_COLLAPSE` |
| `arm3_metron_full_photonic` | `anchor_broadband` | `DIAGNOSTIC_ONLY` | `2.246` | `6` | `5` | `—` | `18.90` | `27.8%` | `1.63` / `5.07` | `0.779` / `0.979` | `0.903` / `0.858` | `52.6` | `False` | `MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE, CORE_F05_ROBUSTNESS_COLLAPSE` |

## 5. Outer-Harness Mutation Lineage (Adopted & Rolled-Back)

### `arm2_text_only_photonic`
- Generations run: `3` | Adopted: `2` | Rejected: `1` | Final bundle: `gen_0002` (`4eb9446879daefafa3a02e17...`) | Pareto frontier size: `3` | SDPO records: `3`
- Final bundle contents: `always_chars=0`, `triggers=0`, `episodic=2`, `lib_modules=[]`, `zone_b_library_tools=0`

| Step | Base -> Active | Route | Proposed Axis / Target | Adopted | Reason | Reg Violations | Step Cost (Oracle / Solver Tok / Meta Tok) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `gen_0000` -> `gen_0001` | `context_episodic` | `context_episodic` / `multiband_feasibility_before_parsimony` | `True` | adopted_primary_score_gain (+7.9182) | `[]` | `35` / `1,953,974` / `69,818` |
| 2 | `gen_0001` -> `gen_0002` | `context_episodic` | `context_episodic` / `multiband_solar_and_perturbed_feasibility` | `True` | adopted_primary_score_gain (+5.9010) | `[]` | `28` / `1,081,340` / `70,535` |
| 3 | `gen_0002` -> `gen_0002` | `context_episodic` | `context_episodic` / `multiband_margin_first_robustness_gate` | `False` | regression_budget_violated: anchor:score_forgetting_fgt=11.4736 > max_score_forgetting=0.0200; val:score_forgetting_fgt=17.3891 > max_score_forgetting=0.0200 | `['anchor:score_forgetting_fgt=11.4736 > max_score_forgetting=0.0200', 'val:score_forgetting_fgt=17.3891 > max_score_forgetting=0.0200']` | `42` / `1,699,810` / `71,624` |

### `arm3_metron_full_photonic`
- Generations run: `3` | Adopted: `1` | Rejected: `2` | Final bundle: `gen_0003` (`5e6d408452fceeb3a09fba0e...`) | Pareto frontier size: `2` | SDPO records: `3`
- Final bundle contents: `always_chars=0`, `triggers=0`, `episodic=1`, `lib_modules=[]`, `zone_b_library_tools=0`

| Step | Base -> Active | Route | Proposed Axis / Target | Adopted | Reason | Reg Violations | Step Cost (Oracle / Solver Tok / Meta Tok) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `gen_0000` -> `gen_0000` | `context_episodic` | `context_episodic` / `multiband_feasibility_before_parsimony` | `False` | no_metrological_improvement (pass_gain=+0.0000, score_gain=+0.0000) | `[]` | `23` / `0` / `69,589` |
| 2 | `gen_0000` -> `gen_0000` | `context_episodic` | `context_trigger` / `multiband_nonempty_color_family_submission` | `False` | regression_budget_violated: val:score_forgetting_fgt=20.7354 > max_score_forgetting=0.0200 | `['val:score_forgetting_fgt=20.7354 > max_score_forgetting=0.0200']` | `36` / `1,673,638` / `95,337` |
| 3 | `gen_0000` -> `gen_0003` | `context_episodic` | `context_episodic` / `multiband_angular_delta_e_metric_identity` | `True` | adopted_primary_score_gain (+19.9775) | `[]` | `33` / `1,126,200` / `70,645` |

## 6. CORE_F05 & CORE_F02 Enforcement Census (Across All Episodes)
- Total episodes audited: `34`
- Episodes with at least one `CORE_F05_ROBUSTNESS_COLLAPSE` block: `34` (total `CORE_F05` blocked evaluations: `35`)
- Episodes with at least one `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` block: `18` (total `CORE_F02` blocked evaluations: `18`)
- Episodes with `worst_case_feasible == True`: `0`

## 7. Radically Honest Scientific & Architectural Findings (P1/P2/P3)
1. **Strict v0.7.1 Metrology & Declarative Specs Worked With Zero Pack Edits**: Pure declarative `spec.constraints` (`n_layers`, `n_materials`, `max_porosity`, `total_thickness_um`) and strict v0.7.1 `CORE_F05` operated across all 34 episodes with bit-identical `zone_c_digest`, `metron evolve --dry-run` PASS, `0` false admissions (`35` `CORE_F05` blocks across `34/34` episodes; `18` `CORE_F02` blocks), `0` held-out validation leakage hits, and `OOB = 0`.
2. **True 0/3 Tier-2 Admission Under Tight `B=12` Blind Multiphysics Budget**: Across all 3 arms (`34` episodes total), `0/34` episodes achieved Tier-2 `ADMITTED`. Non-timed-out episodes autonomously discovered compact 3–4 layer, 2–3 material porous-PDMS/Ag architectures clearing `gamut >= 100% sRGB`, `dE00 <= 1.1`, `dEab <= 2.9`, `eps_hemi >= 0.90`, `SE >= 60 dB`, and all 4 declarative caps (reaching peak parsimony score `20.735` on `H_0` `val` and `19.977` on `arm3` `val`), and `arm2` Step 2 (`s002_cval`) cleared `R_solar = 0.815 >= 0.80` (at `30.1%` gamut), yet no blind 12-call episode simultaneously satisfied `R_solar >= 0.80`, `gamut >= 100%`, and strict `CORE_F05`.
3. **Critical Bottleneck-Routing Finding (`diagnose.py` Route 6 Lock-In)**: Because `multiband_photonic_emc` failures produced domain postflight codes (`MB_F01`..`MB_F05`) plus `CORE_F02`/`CORE_F05` (and zero `CORE_F03`/`CORE_F04`/`CORE_F06` or `OPTIMIZATION_TARGET_SHORTFALL`), `diagnose()` routed ALL 3 generations of `arm3_metron_full_photonic` to Route 6 (`context_episodic` / `context_trigger`) — never unlocking `code_lib` or `code_tool`. Combined with the `B=12` budget squeeze (`tool_qualify(n_cal=4)` + `run_robustness(5)` = `9/12` calls), `arm3` forged `0` tools in `ZoneBToolLibrary` and `0` `code_lib` modules, making its effective outer search space identical to `arm2_text_only_photonic`.
4. **300s Timeout Variance & `RegressionBudget` Rollback Verification**: `19/34` (`55.9%`) episodes timed out at `300s` (often before writing `best_candidate.json`, yielding `score=0.0`), injecting large single-trial noise (`anchor_eval_repeats=1`) into Selection Gate score deltas (`arm2` Gen 1 `+7.92`, `arm3` Gen 3 `+19.98`). Crucially, `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)` genuinely caught and rolled back destructive regressions (`arm2` Step 3: `val fgt=17.389`, `anchor fgt=11.474`; `arm3` Step 2: `val fgt=20.735`), maintaining `pass_forgetting_fgt = 0.000` across all arms.

## 8. Artifact Index
- `report.json`: Complete structured ground-truth report (all episodes, Zone C digests, costs, OOB audit, mutation lineage).
- `photonic_evolve_progress.svg`: XML-validated data-driven visual comparison.
- `specs/`: Saved declarative Specs, `starting_design.json`, and `cli_evolve_dry_run.json`.
- `archive/`: Archived bundles, Zone C journals, SDPO feedback JSONL, Pareto archives, `ZoneBToolLibrary` (Arm 3), and `meta_proposer_logs` (with `.tool_cache/` and `/tmp/metron-live-evolve-c/` cleaned up).
