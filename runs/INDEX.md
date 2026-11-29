# Metron Experiment Archive Index (`runs/`)

Clean catalog of all preserved experimental evidence, forged tools, immutable Zone C SQLite ledgers, and verification reports. All transient `/tmp/metron-*` scratch workspaces, `.tool_cache/` directories, `stderr.log` files, and Colab upload bundles have been purged; raw per-episode logs for `ContinualSkillBench` are compressed into `raw_episode_logs.tar.gz`.

---

## 1. Published-Paper DomainPack Reference Runs (Referenced by `tests/` & `benchmarks/`)

| Directory | Paper / Pack | Headline Result (Zone C Verified) | Key Artifacts |
|---|---|---|---|
| `sponge_nm2021_exp/` | Fernandes & Bertoldi, *Nature Materials* 2021 (`sponge_lattice_nm2021`) | Worker Track S `+54.82%` nominal / `+54.29%` worst-case / `+2.98%` stiffness; Tier 1 caught `n_subdiv=1` shortcut (`31.7%` err) | `forged_tools/adjoint_buckling_solver.py`, `run_experiment.py`, `report.json` |
| `truss_pnas2022_exp/` | Bastek & Kochmann, *PNAS* 2022 (`truss_3d_pnas2022`) | Track S `tensor_nrmse -58.6%`, worst-case `-49.5%`, `-2.1%` mass, RSI `-88%` oracle calls | `forged_tools/fast_homog_adjoint.py`, `report.json` |
| `barabasi_nature2026_exp/` | Both, Portela, Barabási et al., *Nature* 2026 (`scale_rich_nature2026`) | Specific stiffness `+176.02%`, stress delocalization `+138.13%`, L5 knockout worst-case `+221.13%` | `forged_tools/adjoint_scale_rich_solver.py`, `run_experiment.py`, `report.json` |
| `difflex_nm2024_exp/` | Bordiga & Bertoldi, *Nature Materials* 2024 (`difflex_nm2024`) | Focusing `+5.84%` (`5.29×` vs init), worst-case `+5.72%`, energy ratio `+23.18%` (standalone pure-NumPy forged solver) | `forged_tools/adjoint_difflex_solver.py`, `report.json` |

---

## 2. Core Ablation, Live OS-Sandboxed `codex1` & Cross-Task RSI Runs

| Directory | Experiment | Model / Version | Headline Result (Forensic `OOB = 0`) | Key Artifacts |
|---|---|---|---|---|
| `ablation_blind_bench/` | 4-Axis Blind Ablation & Counterfactual L1 Twin Suite | Scripted 4-arm (`v0.5.0` digest) | Self-Tooling beats Tool-Fixed & Shuffled on all 4 tasks at matched `B=24`; OOD `nMAE 0.0002 vs 0.6062` | `summary.md`, `report.json`, `blind_packets.json` |
| `codex1_blind_exp/` | Live OS-Sandboxed Head-to-Head (`Tool-Fixed` vs `Full Metron`) on *Nat. Mater.* 2021 `3×3` | `gpt-6.1-sol` (`v0.3`) | Arm B forged 77-line adjoint (`err 2.73e-14`), reached **`0.032244` (`+141.1%` vs paper, `+13.1%` vs Arm A)** at **`-58.6%` agent oracle calls** | `arm_full_metron/archived_forged_solver.py`, `arm_full_metron/final_report.md`, `*/oracle_store/` |
| `codex1_cross_task_rsi/` | Live Cross-Task Tool-Transfer (`3×3` -> unseen `4×4` chiral, `0.80×` mass, `min_w=0.045`) | `gpt-6.1-sol` (`v0.3`) | Zero-shot V1 transfer: `0` cal calls, `1.80×` faster first verified `2.85×+` winner (`149.8s` vs `269.1s`), `-28.7%` out / `-35.2%` reasoning tokens; documented `-1.24%` envelope lock-in | `summary.md`, `report.json`, `*/oracle_store/` |

---

## 3. Independent High-Fidelity Physical Cross-Audits (Google Colab)

| Directory | Audits Executed | Compute | Headline Verdict | Key Artifacts |
|---|---|---|---|---|
| `colab_highfid_audit/` | **Audit A:** Official 64-bit JAX `DifFlexMM` (21 evals)<br>**Audit B:** Independent 2D Continuum `Gmsh` + `CalculiX` linear (`43k–52k CPE6`) & NLGEOM Neo-Hooke post-buckling | `0.12` Colab CU (`0` active VMs) | **Audit A:** `0.0056%` mean diff; Track S win confirmed on all metrics.<br>**Audit B:** Design A reproduced to `1.04%`; `codex1` winner holds **`2.14×–2.31×`** in true 2D nonlinear continuum while exposing 4 real 1D-beam blind spots (`L/w<2`, platen mass, `-8.88%` snap-back collapse) | `summary.md`, `report.json`, `audit_a_difflex_jax_results.json`, `audit_b_sponge_fem_results.json` |

---

## 4. Cross-Backbone Executable Tool Transfer (`gpt-6.1-sol` -> `gpt-6.1-terra` & `gpt-6-luna`)

| Directory | Version | Headline Result (Forensic `OOB = 0`) | Key Artifacts |
|---|---|---|---|
| `cross_backbone_transfer/` | `v0.5.0` (inline JSON) | `0/6` official Track S passes; uncovered 12 KB inline-JSON MCP serialization wall (`terra_metron_tool_transfer` reached `2.85×` local then halted; `luna` failed Tier 0 twice on text-only) | `summary.md`, `report.json`, `*/oracle_store/` |
| `cross_backbone_transfer_v051/` | **`v0.5.1` (`--candidate-root` + `candidate_path`)** | **`terra_metron_tool_transfer` PASSED official Zone C Track S `ADMITTED` (`0.013801` = `2.84×`, within `0.36%` of `gpt-6.1-sol`, only `12/30` oracle calls = half of `sol`)** vs `Cold Start` FAIL & `Text-Only` FAIL; `luna_metron_tool_transfer` reached `0`-fault `2.57×` local before `900s` cap | `summary.md`, `report.json`, `*/oracle_store/` |

---

## 5. External Domain-Agnostic Stress Test & Legacy Archive

| Directory | Scope | Headline Result | Key Artifacts |
|---|---|---|---|
| `continual_skill_bench/pilot24_gpt62sol/` | `ContinualSkillBench` Pilot-24 (`Finance-12` + `Math-12`, 4 arms on `gpt-6.2-sol`) | Proved `src/metron/outer/` zero-domain-coupling, **`18.2×` leaner context** (`806` vs `14,685` chars) & `12/12` Math-12, 3 live `code/lib/` modules sunk + 6 rollbacks; exposed upstream CSB label/SymPy bugs & led to v0.5.1 Two-Tier Gate Amortization | `summary.md`, `report.json`, `metron_outer_harness/outer_engine/`, `sdpo_privileged_feedback.jsonl` |

---

## 6. Real-World Non-Mechanics Multiphysics DomainPack (`multiband_photonic_emc`: Vis + Solar + TIR + RF)

| Directory | Stage / Version | Headline Result (Zone C Verified) | Key Artifacts |
|---|---|---|---|
| `multiband_photonic_emc_exp/` | **v1 Autonomous** (`v0.7.0`) | Proved LP ceiling (`RGB ≤ 71.6%` sRGB at `R_sol≥80%`, pure 1D TMM `≤3.4%` at `ΔE_00≤3`); `Gen4`: `15L / 4M / 18.00 μm`, `105.10%` sRGB, `ΔE_00=0.71`, `R_sol=80.23%`, `R_NIR=98.32%`, `ε_hemi=0.915`, `SE=56.64 dB` | `summary.md`, `report.json`, `figures/`, `forged_tools/` |
| `multiband_photonic_emc_v2/` | **v2 Human-Scientist Track A/B/C** (`v0.7.0`) | Self-dichroic `Ag(60)/Al(100)` + 1 emulsion-porous `PDMS(0.60)`: `15→4L` (`-73%`, 0 DBR), `4→3` commodity materials (`Al,Ag,PDMS`), `16.16 μm`, `101.30%` sRGB, `R_sol=80.09%`, `ε_hemi=0.910`, `SE=60.32 dB`, parsimony `+43.9%`; exposed `79.84%` worst-case `R_sol` slip under `±2%` jitter | `summary.md`, `report.json`, `v1_vs_v2_comparison.svg`, `forged_tools/` |
| `multiband_photonic_emc_v3/` | **v3 Colab 3D Full-Wave RCWA + Minimax Robust `AlOx`** (**`v0.7.1`**) | Planar `tmm`/`grcwa`/`torcwa` match to `1e-13..1.9e-7`; `2.5 nm Al2O3` barrier costs `-0.017% R_sol`; 74 real 3D RCWA meta-atoms expose 3 Maxwell walls (`3.74%` sRGB at `R≥80%`, `17.44%` vivid); published chromophore/QD ladder reaches **`21.6% → 64.1% → 89.9%` sRGB** at `R≥80.2%`, `ΔE_00≤1.83`; v0.7.1 strict `CORE_F05` blocks legacy `v2-A` (`79.84%`) & certifies `v3-Robust-5L-AlOx` (`ADMITTED`, `0` perturbed faults, `wc R_sol=80.07%`, `100.99%` sRGB) + `CORE_F06` residual export | `summary.md`, `report.json`, `colab_rcwa_results.json`, `v3_fullwave_vs_emt.svg`, `multifidelity_residuals.jsonl`, `forged_tools/` |
| `multiband_photonic_emc_v1_v2_v3_bundle.zip` | Complete packaged v1 + v2 + v3 + Colab 3D RCWA bundle | `0.56 MB`, `124` files, `testzip=OK` | `README.md`, `v1_autonomous/`, `v2_human_in_the_loop/`, `v3_fullwave_rcwa_and_robust/`, `colab_3d_rcwa_scripts/` |

---

## 7. Live Real-LLM Outer-Harness Evolution Benchmarks (`codex1` Solver + `codex1` Meta-Proposer, Zero Mocks, `OOB = 0`)

| Directory | Scenario / Regime | Traces & Wall Time | Headline Verified Result (Radically Honest) | Key Artifacts |
|---|---|---|---|---|
| `live_outer_evolve_mechanics/` | **Scenario A:** Tight-Budget (`B=12`) Cross-Topology Mechanics 3-Arm Ablation (`sponge_lattice_nm2021`, `terra` Solver + `sol` Meta) | `48` real `codex1` traces (`OOB=0`), `9,587s` | `arm3_metron_full` adopted **`3/3` `code_lib` modules** (`16/20` eps used `./bundle_lib/`), **`FWT=+0.010748`** (`val` `3/3` `ADMITTED` `0` `CORE_F05`, `t2` peak `0.012689`), **`FGT=0.000`** vs `arm2_text_only` `0/3` adopted (`3/3` rolled back by `RegressionBudget`, `FWT=0.0`) & `H_0` `0/4`; exposed `B=12` Zone-B qualification squeeze (`0` lib tools) & `240s` timeout variance | `summary.md`, `report.json`, `arm_comparison.svg`, `dry_run_check.json`, `arm1..arm3/` |
| `live_outer_evolve_multifidelity_f06/` | **Scenario B:** `CORE_F06` CalculiX-Calibrated Multi-Fidelity Mirage Self-Correction (`B=14`, `terra` Solver + `sol` Meta) | `46` real `codex1` traces (`OOB=0`), `52` paired residuals (`21` `CORE_F06`), `8,883s` | From raw Zone C residuals alone (0 formula hints), `gpt-6.1-sol` autonomously identified the exact 2 mirage features (`p05_active_lw`, `platen_to_active_p90_ratio`) and evolved `code_lib:f06_residual_corrector`, halving `3×3` mirage error (`179%→89.6%`), maintaining **`FGT=0.00`** & positive `CPG=+1.84e-8` vs `arm2_text_only` **`FGT=1.00` (anchor regression!)** & `CPG=-9.33e-7`; exposed `240s` timeout confounding (`67%–72%`) & need for inner adjoint injection | `summary.md`, `report.json`, `f06_evolution_curve.svg`, `multifidelity_residuals.jsonl`, `arm1..arm3/` |
| `live_outer_evolve_photonic/` | **Scenario C:** Non-Mechanics Multiband Photonic-Thermal-EMC Declarative `Spec_v1→v3` (`B=12`, `sol` Solver + `sol` Meta) | `40` real `codex1` traces (`OOB=0`, `0` val leakage), `10,131s` | `34/34` strict v0.7.1 `CORE_F05` enforcement (`35` `CORE_F05` + `18` `CORE_F02` blocked, **`0` false admissions**), `metron evolve --dry-run` PASS, `RegressionBudget` rolled back regressions (`pass_fgt=0.000`); exposed `diagnose.py` Route-6 lock-in on domain `MB_F01..F05`/`CORE_F05` postflight faults (never routed `arm3` to `code_lib`), `B=12` squeeze & `55.9%` `300s` timeout rate (`0/34` full Tier-2 `ADMITTED`) | `summary.md`, `report.json`, `photonic_evolve_progress.svg`, `specs/`, `archive/` |
