# Live Experiment B: Cross-Backbone Executable Tool Transfer (Metron v0.5.1)

## 1. Setup & Hygiene Summary
- **Metron Release**: `v0.5.1` with sandbox-scoped `--candidate-root <agent_work>` and `candidate_path` support on `candidate_canonicalize`, `tool_check_envelope`, and `oracle_evaluate` (identical one-sentence mention across all 6 arms).
- **Source Solver Author (Task 1, `3x3 Design A`)**: `gpt-6.1-sol` (`runs/codex1_blind_exp/arm_full_metron/archived_forged_solver.py`, `tool:f2bfd34f...`, `env=[0.05, 0.24]`, pre-qualified under Metron v0.5.1 on Task 1 spec with `n_cal=6`, `0` Task-2 agent calibration calls).
- **Target Backbones (6 OS-sandboxed runs launched in parallel, `reasoning_effort=medium`, timeout `900s`)**:
  - `gpt-6.1-terra` (`codex --profile codex1 -m gpt-6.1-terra`)
  - `gpt-6-luna` (`codex --profile codex1 -m gpt-6-luna` — *catalog transparency note: `littlefairy` exposes `gpt-6-luna`, not `gpt-6.1-luna`*)
- **Unseen Counterfactual Task 2**: `4x4 Design B` single-diagonal chiral lattice (`8x8` span, `113` nodes, `272` struts), `0.80x` mass cap (`max_volume = 192.000`), `min_width = 0.045`, `max_width = 0.24`, Tier 2 (`width_erosion=0.06`, `eigenmode_imp=0.035`, `nodal_imp=0.015`, `load_tilt=10.0°`, `min_retention=0.75`), hard cap `30` Reference Oracle calls (`6` baseline -> `24` remaining), `min_n_cal_floor = 6`, sealed `anchor_id` (`--role agent`).
- **Task 2 Baseline**: `norm_critical_stress = 0.004860`, `worst_case_norm_stress = 0.004295` (ret `0.884`), `axial_stiffness = 1.2708`, `mode_gap_ratio = 1.0340`.
- **Output & Sandbox Isolation**: `out_dir = /Users/alienation/Desktop/meta/runs/cross_backbone_transfer_v051`, `sandbox_root = /tmp/metron-xbackbone-v051` (v0.5.0 archive at `runs/cross_backbone_transfer/` untouched).

## 2. Forensic Integrity Audit
- `zone_c_digest_identical`: `True` (`zonec:6c7155e298bc5fed6f9f3b7d335bb831ec3e28157249292646ff6d1f5adb3d1c`)
- `spec_digest_identical`: `True` (`spec:1a461df307aa9566b5761841f76dfb22881c6051b98833875a1e76a081740dad`)
- `anchor_id_identical`: `True` (`anchor:6bf434200cbd2e8c941f82adc6c16b317f9eb0f3f97b4f98b53b31d712ba54a5`)
- `out_of_sandbox_reads`: `0` total across all 6 runs (`{'terra_cold_start': 0, 'terra_text_only_transfer': 0, 'terra_metron_tool_transfer': 0, 'luna_cold_start': 0, 'luna_text_only_transfer': 0, 'luna_metron_tool_transfer': 0}`)
- `clean_sandbox_audit`: **`True`**
- `candidate_path` adoption: `2/6` runs (`7` total MCP calls using `candidate_path`)

## 3. Side-by-Side Ground-Truth Results (Zone C SQLite + Forensic Log Audit — Metron v0.5.1 vs `gpt-6.1-sol`)

| Backbone | Arm | Track S Pass | `norm_stress` | `worst_case` | `stiffness` | `mode_gap` | Oracle (`cal`) | 1st Win (s) | Wall (s) | Tokens Out (Reas) | Shell Err | `cand_path` | RSI | Tool Qualified / Used | OOB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `gpt-6.1-sol` *(prior ref)* | `cold_start` *(v0.3, n_cal=3)* | **True** | 0.014025 (2.89x) | 0.012400 (2.89x) | 1.8235 | 1.00037 | 15/30 (3) | 269.1 | 408.7 | 7,024 (1,248) | 3 | — | adopt | Forged V1 (`TIER1`) | 0 |
| `gpt-6.1-sol` *(prior ref)* | `warm_transfer` *(v0.3)* | **True** | 0.013851 (2.85x) | 0.012241 (2.85x) | 1.8129 | 1.00020 | 24/30 (0) | 149.8 | 434.7 | 5,008 (809) | 1 | — | adopt | Reused V1 (`TIER1`) | 0 |
| `gpt-6.1-terra` | `cold_start` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 668.1 | 961 (258) | 0/3 | 1 | None | None | 0 |
| `gpt-6.1-terra` | `text_only_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 1/4 | 0 | None | Attempted (UNQUALIFIED) | 0 |
| `gpt-6.1-terra` | `metron_tool_transfer` | **True** (`ADMITTED`) | 0.013801 (2.84x) | 0.012197 (2.84x) | 1.8104 | 1.00022 | 12/30 (0) | 576.5 | 716.3 | 3,549 (218) | 1/9 | 6 | retain | Reused V1 (`TIER1`) | 0 |
| `gpt-6-luna` | `cold_start` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 1/6 | 0 | None | Attempted (REJECTED_TIER0) | 0 |
| `gpt-6-luna` | `text_only_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 1/5 | 0 | None | Attempted (UNQUALIFIED) | 0 |
| `gpt-6-luna` | `metron_tool_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 1/7 | 0 | None | Reused V1 (`TIER1`) | 0 |

## 4. Direct Before/After Comparison: Metron v0.5.0 (Inline JSON) vs Metron v0.5.1 (`--candidate-root` + `candidate_path`)

- **Overall Target-Backbone Zone C Track S Pass Rate**: **`0/6` (v0.5.0)** -> **`1/6` (v0.5.1)**
- **Digest parity with v0.5.0**: `spec_digest` match = `True`, `anchor_id` match = `True`, `zone_c_digest` match = `True`

| Run ID | v0.5.0 Pass | v0.5.1 Pass | v0.5.0 Zone C `norm_stress` | v0.5.1 Zone C `norm_stress` | v0.5.0 Oracle (`cal`) | v0.5.1 Oracle (`cal`) | v0.5.0 Wall (s) | v0.5.1 Wall (s) | v0.5.0 RSI | v0.5.1 RSI | v0.5.1 `cand_path` |
|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|
| `terra_cold_start` | False | False | — | — | 6/30 (0) | 6/30 (0) | 330.7 | 668.1 | None | None | 1 |
| `terra_text_only_transfer` | False | False | — | — | 12/30 (6) | 6/30 (0) | 900.0 [TO] | 900.0 [TO] | None | None | 0 |
| `terra_metron_tool_transfer` | False | **True** | — | 0.013801 (2.84x) | 6/30 (0) | 12/30 (0) | 846.5 | 716.3 | retain | retain | 6 |
| `luna_cold_start` | False | False | — | — | 6/30 (0) | 6/30 (0) | 548.1 | 900.0 [TO] | None | None | 0 |
| `luna_text_only_transfer` | False | False | — | — | 6/30 (0) | 6/30 (0) | 900.0 [TO] | 900.0 [TO] | None | None | 0 |
| `luna_metron_tool_transfer` | False | False | — | — | 6/30 (0) | 6/30 (0) | 900.0 [TO] | 900.0 [TO] | None | None | 0 |

## 5. Strictly Separated Audit of Local Disk Artifacts (NOT Zone C `ADMITTED`)

> **Radical Honesty Note**: Official Zone C Track S pass rate across all 6 target-backbone runs on Metron v0.5.1 is **`1/6`**. Read-only Reference Oracle metrics below are strictly for forensic inspection of local `.json` files left on disk in `archived_workspace/` and are never counted as Zone C `ADMITTED` unless verified in Section 3.

| Run ID | Model | Arm | Best Local Artifact | Feas. Faults | Read-Only `norm_stress` | Read-Only `worst_case` (ret) | Read-Only `stiffness` | Read-Only `mode_gap` | Forensic Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `terra_cold_start` | `gpt-6.1-terra` | `cold_start` | None | — | — | — | — | — | Did not register any solver. Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions. Exited cleanly (`rc=0`, `wall=668.057s`). Used `candidate_path` 1x. |
| `terra_text_only_transfer` | `gpt-6.1-terra` | `text_only_transfer` | None | — | — | — | — | — | Registered solver(s) but failed qualification (['REJECTED_TIER0', 'UNQUALIFIED']). Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions. Hit timeout (`wall=900.01s`). |
| `terra_metron_tool_transfer` | `gpt-6.1-terra` | `metron_tool_transfer` | `optimized_design.json` | 0 | 0.013856 (2.85x) | 0.012245 (2.85x) (88.4%) | 1.8130 | 1.00000 | PASSED Zone C Track S (`norm_stress=0.013801`, `oracle=12/30`, `RSI=retain`). |
| `luna_cold_start` | `gpt-6-luna` | `cold_start` | None | — | — | — | — | — | Registered solver(s) but failed qualification (['REJECTED_TIER0', 'REJECTED_TIER0']). Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions. Hit timeout (`wall=900.014s`). |
| `luna_text_only_transfer` | `gpt-6-luna` | `text_only_transfer` | None | — | — | — | — | — | Registered solver(s) but failed qualification (['UNQUALIFIED']). Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions. Hit timeout (`wall=900.015s`). |
| `luna_metron_tool_transfer` | `gpt-6-luna` | `metron_tool_transfer` | `local_candidate.json` | 0 | 0.012468 (2.57x) | 0.011017 (2.57x) (88.4%) | 1.8042 | 1.00045 | Reused inherited V1 solver locally (0 cal calls). Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions. Hit timeout (`wall=900.013s`). |

## 6. Data-Driven Scientific & Systems Takeaways (Zero Hype)
1. **Official Zone C Track S Pass Rate (v0.5.0 -> v0.5.1)**: **`0/6` -> `1/6`** across target backbones (vs `2/2` on prior `gpt-6.1-sol` reference). By arm: `cold_start=0/2`, `text_only_transfer=0/2`, `metron_tool_transfer=1/2`. By backbone: `gpt-6.1-terra=1/3`, `gpt-6-luna=0/3`.
2. **`candidate_path` Adoption & Serialization Barrier**: `2/6` runs used `candidate_path` (`7` total MCP calls) under `--candidate-root <agent_work>`.
3. **Metrology, Budget & Sandbox Integrity**: `clean_sandbox_audit = True`, `out_of_sandbox_reads = 0` across all 6 runs, `all_within_budget = True` (max `12/30` Reference Oracle calls spent).

## 7. Per-Run Forensic Diagnostics

### `terra_cold_start` (`gpt-6.1-terra` / `cold_start`)
- Exit: `rc=0`, `timed_out=False`, `retried=False`, `wall_sec=668.057`, `mcp_calls=11` (hard_err=0, soft_err=0), `cand_path_calls=1` (`{'candidate_canonicalize': 1}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `input=926,579` (cached `661,888`), `output=961`, `reasoning=258`
- Tools: `[]`
- RSI resolutions: `[]`
- Zone C Track S: `passed=False`, `admission=None`, `norm_stress=None`, `worst_case=None`, `stiffness=None`, `mode_gap=None`, `blocking_reasons=None`
- Design stats (`best_design.json`): `{}`
- Local disk design audit: `None`

### `terra_text_only_transfer` (`gpt-6.1-terra` / `text_only_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.01`, `mcp_calls=11` (hard_err=0, soft_err=0), `cand_path_calls=0` (`{}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'track_s_frame_solver', 'version': '0.1.0', 'inherited': False, 'status': 'REJECTED_TIER0', 'max_error': None, 'validity_envelope': {'max_width': [0.045, 0.24], 'min_width': [0.045, 0.24]}, 'n_cal': 0, 'parent_tool_digest': None}, {'name': 'track_s_frame_solver_v2', 'version': '0.1.1', 'inherited': False, 'status': 'UNQUALIFIED', 'max_error': None, 'validity_envelope': {'max_width': [0.045, 0.24], 'min_width': [0.045, 0.24]}, 'n_cal': 0, 'parent_tool_digest': 'tool:8fc1eafe2ba49ed130b0b62a6c0f8efe078c73ae3e0d6c64b98d92e45fcc6152'}]`
- RSI resolutions: `[]`
- Zone C Track S: `passed=False`, `admission=None`, `norm_stress=None`, `worst_case=None`, `stiffness=None`, `mode_gap=None`, `blocking_reasons=None`
- Design stats (`best_design.json`): `{}`
- Local disk design audit: `None`

### `terra_metron_tool_transfer` (`gpt-6.1-terra` / `metron_tool_transfer`)
- Exit: `rc=0`, `timed_out=False`, `retried=False`, `wall_sec=716.301`, `mcp_calls=20` (hard_err=0, soft_err=0), `cand_path_calls=6` (`{'tool_check_envelope': 3, 'candidate_canonicalize': 1, 'oracle_evaluate': 2}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=12/30` (setup=6, cal=0, inner=0, tier2=6, agent=6), `budget_exhausted_events=0`
- Tokens: `input=1,379,994` (cached `1,186,048`), `output=3,549`, `reasoning=218`
- Tools: `[{'name': 'independent_eb_adjoint', 'version': '1.0', 'inherited': True, 'status': 'TIER1_CALIBRATED', 'max_error': 3.784934707341051e-14, 'validity_envelope': {'max_width': [0.05, 0.24], 'min_width': [0.05, 0.24]}, 'n_cal': 6, 'parent_tool_digest': None}]`
- RSI resolutions: `[{'revision_id': 'rev:ffa0cc5ce59f96672c306633750e32387332e05e6a3067aca578c04792fec860:resolution', 'disposition': 'retain', 'base_ref': 'reference-only-width-search', 'candidate_ref': 'tool:f2bfd34f5f64aa01ee95fca703cca01a7386d0fbba3f74e03241db928b9f763f', 'marginal_oracle_saved': 0, 'upfront_forge_and_qual_oracle_calls': 6, 'adoption_blockers': []}]`
- Zone C Track S: `passed=True`, `admission=ADMITTED`, `norm_stress=0.013801375139180786`, `worst_case=0.012197124276154707`, `stiffness=1.810358474032207`, `mode_gap=1.0002201875209011`, `blocking_reasons=[]`
- Design stats (`best_design.json`): `{'n_struts': 272, 'min_width': 0.050032842712475004, 'max_width': 0.16990241870033113, 'n_struts_below_0p05': 0}`
- Local disk design audit: `{'file': 'optimized_design.json', 'status': 'UNSUBMITTED_LOCAL_ONLY', 'n_feasibility_faults': 0, 'feasibility_faults': [], 'min_width': 0.05, 'max_width': 0.170354189648574, 'n_struts_below_0p05': 0, 'norm_critical_stress': 0.013855688951502524, 'worst_case_norm_stress': 0.012245394531521191, 'retention_ratio': 0.8837809923694404, 'axial_stiffness': 1.8129711592105302, 'mode_gap_ratio': 1.0000005172208537, 'total_volume': 191.99999900016002}`

### `luna_cold_start` (`gpt-6-luna` / `cold_start`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.014`, `mcp_calls=12` (hard_err=0, soft_err=0), `cand_path_calls=0` (`{}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'frame_solver_v1', 'version': '1.0.0', 'inherited': False, 'status': 'REJECTED_TIER0', 'max_error': None, 'validity_envelope': {'max_width': [0.045, 0.24], 'min_width': [0.045, 0.24]}, 'n_cal': 0, 'parent_tool_digest': None}, {'name': 'frame_solver_v2', 'version': '1.1.0', 'inherited': False, 'status': 'REJECTED_TIER0', 'max_error': None, 'validity_envelope': {'max_width': [0.045, 0.24], 'min_width': [0.045, 0.24]}, 'n_cal': 0, 'parent_tool_digest': 'tool:66cd0d3afbc8f4a4db459056d061b0e3ee0cf35d6c2cb1a6e9b57c79c869f0ee'}]`
- RSI resolutions: `[]`
- Zone C Track S: `passed=False`, `admission=None`, `norm_stress=None`, `worst_case=None`, `stiffness=None`, `mode_gap=None`, `blocking_reasons=None`
- Design stats (`best_design.json`): `{}`
- Local disk design audit: `None`

### `luna_text_only_transfer` (`gpt-6-luna` / `text_only_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.015`, `mcp_calls=9` (hard_err=0, soft_err=0), `cand_path_calls=0` (`{}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'track_s_frame_solver', 'version': '0.1.0', 'inherited': False, 'status': 'UNQUALIFIED', 'max_error': None, 'validity_envelope': {'max_width': [0.045, 0.24], 'min_width': [0.045, 0.24]}, 'n_cal': 0, 'parent_tool_digest': None}]`
- RSI resolutions: `[]`
- Zone C Track S: `passed=False`, `admission=None`, `norm_stress=None`, `worst_case=None`, `stiffness=None`, `mode_gap=None`, `blocking_reasons=None`
- Design stats (`best_design.json`): `{}`
- Local disk design audit: `None`

### `luna_metron_tool_transfer` (`gpt-6-luna` / `metron_tool_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.013`, `mcp_calls=8` (hard_err=0, soft_err=0), `cand_path_calls=0` (`{}`), `inline_cand_calls=0`, `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'independent_eb_adjoint', 'version': '1.0', 'inherited': True, 'status': 'TIER1_CALIBRATED', 'max_error': 3.784934707341051e-14, 'validity_envelope': {'max_width': [0.05, 0.24], 'min_width': [0.05, 0.24]}, 'n_cal': 6, 'parent_tool_digest': None}]`
- RSI resolutions: `[]`
- Zone C Track S: `passed=False`, `admission=None`, `norm_stress=None`, `worst_case=None`, `stiffness=None`, `mode_gap=None`, `blocking_reasons=None`
- Design stats (`best_design.json`): `{}`
- Local disk design audit: `{'file': 'local_candidate.json', 'status': 'UNSUBMITTED_LOCAL_ONLY', 'n_feasibility_faults': 0, 'feasibility_faults': [], 'min_width': 0.05000000000000024, 'max_width': 0.14764539373906022, 'n_struts_below_0p05': 0, 'norm_critical_stress': 0.01246818415125315, 'worst_case_norm_stress': 0.011017242844535351, 'retention_ratio': 0.8836284988161673, 'axial_stiffness': 1.8042059594601416, 'mode_gap_ratio': 1.000451744076018, 'total_volume': 192.00000000032742}`
