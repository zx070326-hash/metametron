# Real Live Cross-Task Tool-Transfer RSI Experiment (`codex1` over `metron mcp`)

## 1. Unseen Task 2 Definition (Counterfactual Shifted Regime)
- **Spec ID / Digest**: `xtask2-counterfactual-4x4-single-diag-080vol` / `spec:1a461df307aa9566b5761841f76dfb22881c6051b98833875a1e76a081740dad`
- **Zone C Digest**: `zonec:4ac742983abb760011f69e096fe6494453386510b1683d3667019372e33b621e` (identical across both arms: `True`)
- **Shift vs Task 1 (`3x3 Design A`, `6x6` span, `289 nodes`, `540 struts`, `vol=158.91`, `min_w=0.05`, `tilt=5°`, `eigen_imp=0.02`)**:
  - **Unseen Topology & Scale**: `4x4 Design B` single-diagonal chiral lattice (`8x8` span, `113 nodes`, `272 struts`) — memorized Task-1 width vectors are structurally inapplicable.
  - **Shifted Tighter Constraints**: `0.80x` mass cap (`max_volume = 192.000`), `min_width = 0.045` (strictly below Task 1's inherited `[0.05, 0.24]` envelope floor!), `max_width = 0.24`.
  - **Harsher Tier 2 Perturbations**: `width_erosion_frac = 0.06`, `eigenmode_imperfection_amp = 0.035`, `nodal_imperfection_amp = 0.015`, `load_tilt_deg = 10.0°`, `min_retention_ratio = 0.75`.
  - **Matched Budget**: `30` Reference Oracle calls (`6` baseline seed -> `24` remaining for each arm).
- **Task 2 Baseline (`CounterfactualBaseline_4x4SingleDiag_Light80`)**:
  - `norm_critical_stress = 0.004860`
  - `worst_case_norm_stress = 0.004295` (retention `0.884`)
  - `axial_stiffness = 1.2708`, `mode_gap_ratio = 1.0340`

## 2. Side-by-Side Ground-Truth Results (Zone C SQLite + Forensic Log Audit)

| Metric | Task 2 Baseline | Arm 1: `cold_start_codex1` | Arm 2: `warm_transfer_codex1` |
|---|---:|---:|---:|
| Track S `check_beat_the_paper` (`paper_twin`) | — | **True** (`ADMITTED`) | **True** (`ADMITTED`) |
| Final `norm_critical_stress` | 0.004860 | **0.014025** (`2.89x`) | 0.013851 (`2.85x`, `-1.24%` vs Cold) |
| Worst-Case Perturbed Stress | 0.004295 | **0.012400** (`2.89x`, `88.4%` ret) | 0.012241 (`2.85x`, `88.4%` ret, `-1.28%` vs Cold) |
| `axial_stiffness` | 1.2708 | **1.8235** (`+43.5%`) | 1.8129 (`+42.7%`) |
| `mode_gap_ratio` | 1.0340 | 1.00037 | 1.00020 |
| Width Range (`#struts < 0.05`) | `[0.0566, 0.1600]` (`0`) | `[0.0480, 0.1754]` (`116/272`) | `[0.0500, 0.1702]` (`0/272`) |
| Total Reference Oracle Calls (`/30`) | 6 | **15** (`9` agent) | **24** (`18` agent) |
| Oracle Call Split | setup=6 | setup=6, cal=3, inner=0, tier2=6 (agent=9) | setup=6, cal=0, inner=6, tier2=12 (agent=18) |
| New Calibration Oracle Calls | — | `3` (`n_cal=3`, err `2.51e-15`) | **`0`** (reused Task 1 cert, err `2.73e-14`) |
| Time to First Verified 2.85x+ Winner (s) | — | 269.1s | **149.8s** (`1.80x` faster) |
| Time to Final Tier 2 `ADMITTED` (s) | — | 269.1s | **260.8s** |
| Total Wall-Clock Time (s) | — | **408.7s** | 434.7s |
| Shell Commands (Failed) | — | 15 (3) | 15 (**1**) |
| MCP Tool Calls | — | 19 | 24 |
| Input Tokens (Cached) | — | 1,208,297 (1,139,072) | 1,206,724 (1,115,008) |
| Output Tokens (Reasoning) | — | 7,024 (1,248) | **5,008** (`-28.7%`) (**809**, `-35.2%`) |
| RSI Resolution Disposition | — | `adopt` (0 saved, 3 cal unamortized) | `retain` (honest; 0 saved, 6 prior cal) |
| Out-of-Sandbox Reads | — | **0** | **0** |

## 3. Forensic Sandbox & Zone C Integrity Audit
- `zone_c_digest_identical`: `True` (`zonec:4ac742983abb760011f69e096fe6494453386510b1683d3667019372e33b621e`)
- `spec_digest_identical`: `True` (`spec:1a461df307aa9566b5761841f76dfb22881c6051b98833875a1e76a081740dad`)
- `out_of_sandbox_reads`: Cold-Start = `0`, Warm-Transfer = `0` (audited all 30 shell commands & 7 file changes across both `events.jsonl` logs; zero references outside each arm's `agent_work` and the `.venv/bin/python` binary).
- Arm 1 forged tool: `EB_adjoint_multimode:1.0` (`env=[0.045, 0.24]`, `n_cal=3`, `max_error=2.51e-15`).
- Arm 2 inherited tool: `independent_eb_adjoint:1.0` (`tool:f2bfd34f...`, `env=[0.05, 0.24]`, Task 1 cert `max_error=2.73e-14`, `0` new calibration calls).

## 4. Honest Scientific Conclusions (Zero Hype)
1. **Zero-Shot Cross-Task Solver Transfer Worked Cleanly**: Task 1's real blind-forged 77-line solver (`3x3 Design A`, `540 struts`) transferred directly to the unseen `4x4 Design B` chiral lattice (`272 struts`, `0.80x` mass, `±10°` tilt, `0.035` imperfection) with **0 new calibration calls**, **`-28.7%` output tokens**, **`-35.2%` reasoning tokens**, fewer shell errors (`1` vs `3`), and reached its first Reference-Oracle-verified `2.85x` Track S winner in **`149.8s` vs `269.1s`** (`1.80x` faster).
2. **Real Envelope Lock-In Tradeoff (`-1.24%` Primary / `-1.28%` Worst-Case vs Cold-Start)**: Zone C `tool_check_envelope` accurately caught `min_width=0.045_outside_[0.05,0.24]`. Warm-Transfer chose to stay strictly inside Task 1's certified `[0.05, 0.24]` box (`0/272` struts `< 0.05`) to avoid re-calibration cost, whereas Cold-Start natively certified `[0.045, 0.24]`, placed `116/272` struts in `[0.0480, 0.0500)`, and outperformed Warm-Transfer by **`+1.26%` nominal stress** (`0.014025` vs `0.013851`) and **`+1.29%` worst-case stress** (`0.012400` vs `0.012241`).
3. **Why Warm-Transfer Spent MORE Total Oracle Calls (`24/30` vs `15/30`) & Slightly Longer Total Wall-Clock (`434.7s` vs `408.7s`)**:
   - Even with `0` calibration calls vs Cold-Start's `3`, Warm-Transfer voluntarily spent **`+6` inner diagnostic Tier 2 calls** (`seq=21`, verifying harsh perturbations before trusting V1) AND **`+6` redundant baseline-replay calls** (`seq=34`, renaming `design_name` to bypass `eval_cache` for an ultra-strict post-freeze paired RSI replicate), then honestly resolved RSI as **`retain`** instead of claiming efficiency gains.
   - Meanwhile, Cold-Start minimized total oracle spend to `15/30` (`9` agent calls) by passing **`n_cal=3`** (below default `8` and Task 1's `6` — confirming that Zone C must enforce a minimum `n_cal` rather than letting the agent pick it!), running `0` diagnostic checks, reusing the pre-freeze baseline in RSI, and calling `adopt` with `0` marginal oracle savings.
   - Under an identical verification protocol (no mid-run diagnostic Tier 2 + no baseline replay), Warm-Transfer would have finished at **`12/30` total (`6` agent calls)** vs Cold-Start's **`15/30` (`9` agent calls)** or **`18/30` (`12` agent calls)** at Zone-C-enforced `n_cal=6`.
4. **Shared Physics Caveat**: Both arms passed linear-beam Tier 2 robustness with `88.4%` retention (`width_erosion = 0.06` bound both designs), yet both converged to nearly coalescent first/second modes (`mode_gap_ratio = 1.00037` Cold, `1.00020` Warm), underscoring the need for nonlinear / continuum high-fidelity audits (`CORE_F06`) beyond linear beam eigenmode perturbations.
