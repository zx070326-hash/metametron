# Live Experiment B: Cross-Backbone Executable Tool Transfer (Metron v0.5.0)

## 1. Setup & Hygiene Summary
- **Source Solver Author (Task 1, `3x3 Design A`)**: `gpt-6.1-sol` (`runs/codex1_blind_exp/arm_full_metron/archived_forged_solver.py`, `tool:f2bfd34f...`, `env=[0.05, 0.24]`, pre-qualified under Metron v0.5.0 on Task 1 spec with `n_cal=6`, `0` Task-2 agent calibration calls).
- **Target Backbones (6 OS-sandboxed runs launched in parallel, `reasoning_effort=medium`, timeout `900s`)**:
  - `gpt-6.1-terra` (`codex --profile codex1 -m gpt-6.1-terra`)
  - `gpt-6-luna` (`codex --profile codex1 -m gpt-6-luna` — *catalog transparency note: `littlefairy` exposes `gpt-6-luna`, not `gpt-6.1-luna`*)
- **Unseen Counterfactual Task 2**: `4x4 Design B` single-diagonal chiral lattice (`8x8` span, `113` nodes, `272` struts), `0.80x` mass cap (`max_volume = 192.000`), `min_width = 0.045`, `max_width = 0.24`, Tier 2 (`width_erosion=0.06`, `eigenmode_imp=0.035`, `nodal_imp=0.015`, `load_tilt=10.0°`, `min_retention=0.75`), hard cap `30` Reference Oracle calls (`6` baseline -> `24` remaining), `min_n_cal_floor = 6`, sealed `anchor_id` (`--role agent`).
- **Task 2 Baseline**: `norm_critical_stress = 0.004860`, `worst_case_norm_stress = 0.004295` (ret `0.884`), `axial_stiffness = 1.2708`, `mode_gap_ratio = 1.0340`.

## 2. Forensic Integrity Audit
- `zone_c_digest_identical`: `True` (`zonec:6c7155e298bc5fed6f9f3b7d335bb831ec3e28157249292646ff6d1f5adb3d1c`)
- `spec_digest_identical`: `True` (`spec:1a461df307aa9566b5761841f76dfb22881c6051b98833875a1e76a081740dad`)
- `anchor_id_identical`: `True` (`anchor:6bf434200cbd2e8c941f82adc6c16b317f9eb0f3f97b4f98b53b31d712ba54a5`)
- `out_of_sandbox_reads`: `0` total across all 6 runs (`{'terra_cold_start': 0, 'terra_text_only_transfer': 0, 'terra_metron_tool_transfer': 0, 'luna_cold_start': 0, 'luna_text_only_transfer': 0, 'luna_metron_tool_transfer': 0}`)
- `clean_sandbox_audit`: **`True`**

## 3. Side-by-Side Ground-Truth Results (Zone C SQLite + Forensic Log Audit)

| Backbone | Arm | Track S Pass | `norm_stress` | `worst_case` | `stiffness` | `mode_gap` | Oracle (`cal`) | 1st Win (s) | Wall (s) | Tokens Out (Reas) | Shell Err | Tool Qualified / Used | OOB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `gpt-6.1-sol` *(prior ref)* | `cold_start` *(v0.3, n_cal=3)* | **True** | 0.014025 (2.89x) | 0.012400 (2.89x) | 1.8235 | 1.00037 | 15/30 (3) | 269.1 | 408.7 | 7,024 (1,248) | 3 | Forged V1 (`TIER1`) | 0 |
| `gpt-6.1-sol` *(prior ref)* | `warm_transfer` *(v0.3)* | **True** | 0.013851 (2.85x) | 0.012241 (2.85x) | 1.8129 | 1.00020 | 24/30 (0) | 149.8 | 434.7 | 5,008 (809) | 1 | Reused V1 (`TIER1`) | 0 |
| `gpt-6.1-terra` | `cold_start` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 330.7 | 859 (265) | 0/3 | None | 0 |
| `gpt-6.1-terra` | `text_only_transfer` | **False** (`NONE`) | — | — | — | — | 12/30 (6) | — | 900.0 [TO] | N/A (TO) | 0/5 | Forged (`TIER1`) | 0 |
| `gpt-6.1-terra` | `metron_tool_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 846.5 | 3,257 (774) | 1/9 | Reused V1 (`TIER1`) | 0 |
| `gpt-6-luna` | `cold_start` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 548.1 | 3,050 (1,862) | 2/7 | None | 0 |
| `gpt-6-luna` | `text_only_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 2/9 | Attempted (REJECTED_TIER0) | 0 |
| `gpt-6-luna` | `metron_tool_transfer` | **False** (`NONE`) | — | — | — | — | 6/30 (0) | — | 900.0 [TO] | N/A (TO) | 1/12 | Reused V1 (`TIER1`) | 0 |

## 4. Strictly Separated Forensic Audit of Unsubmitted Local Designs (NOT Zone C `ADMITTED`)

> **Radical Honesty Note**: Official Zone C Track S pass rate across all 6 target-backbone runs is **`0/6`** (zero agents submitted a final candidate to `oracle_evaluate(..., run_robustness=True)`). The table below audits local `.json` designs left on disk in `archived_workspace/` via read-only Reference Oracle evaluation purely to diagnose *where* each arm succeeded or broke down.

| Run ID | Model | Arm | Local Artifact | Feasibility Faults | Read-Only `norm_stress` | Read-Only `worst_case` (ret) | Read-Only `stiffness` | Read-Only `mode_gap` | Forensic Failure Point |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `terra_cold_start` | `gpt-6.1-terra` | `cold_start` | None | — | — | — | — | — | Gave up cleanly at 330.7s without writing or registering any solver (`0` code, `0` oracle calls). |
| `terra_text_only_transfer` | `gpt-6.1-terra` | `text_only_transfer` | `candidate_design.json` | 0 | 0.012009 (2.47x) | 0.010617 (2.47x) (88.4%) | 1.7323 | 1.00524 | Forged & qualified `frame-adjoint:1.0` (`TIER1_CALIBRATED`, `n_cal=6`, `err=1.06e-14`), optimized `2.47x` feasible design locally, printed 11.9 KB JSON via `prepare.py`, then hit `900s` timeout before MCP submission. |
| `terra_metron_tool_transfer` | `gpt-6.1-terra` | `metron_tool_transfer` | `candidate_design.json` | 0 | 0.013844 (2.85x) | 0.012235 (2.85x) (88.4%) | 1.8115 | 1.00052 | Reused `gpt-6.1-sol`'s V1 solver (`0` cal calls), optimized `2.85x` feasible design (`0.013844`, within `0.05%` of `sol`'s `0.013851`), froze RSI, then balked at passing 12 KB inline JSON to `oracle_evaluate` (tried file path -> `JSONDecodeError`/`KeyError: 'nodes'`); honestly resolved RSI as `retain`. |
| `luna_cold_start` | `gpt-6-luna` | `cold_start` | None | — | — | — | — | — | Gave up cleanly at 548.1s without writing or registering any solver (`0` code, `0` oracle calls; tried path in `candidate_canonicalize`). |
| `luna_text_only_transfer` | `gpt-6-luna` | `text_only_transfer` | None | — | — | — | — | — | Attempted `lattice_solver.py`, failed Zone C Tier 0 twice (`REJECTED_TIER0` x2: geometric-stiffness bug, `module:fn` syntax, missing `bc_mode=general`, degenerate envelopes), hit `900s` timeout before optimization. |
| `luna_metron_tool_transfer` | `gpt-6-luna` | `metron_tool_transfer` | `best_design.json` | 0 | 0.001937 (0.40x) | 0.001712 (0.40x) (88.3%) | 0.7378 | 1.00762 | Reused `gpt-6.1-sol`'s V1 solver (`0` cal calls); 5-role SLSQP converged in-memory to `0.012468` (`2.57x`, `stiff=1.8044`, `vol=192.00`), but serialized `best_design.json` with alphabetical role-order bug (`0.001937` = `0.40x`); caught its own bug and hit `900s` timeout mid-fix (also hit `KeyError: 'nodes'` on `candidate_canonicalize`). |

## 5. Honest Scientific & Systems Conclusions (Zero Hype)
1. **Official End-to-End Track S Pass Rate: `0/6` on Target Backbones vs `2/2` on `gpt-6.1-sol`**: Under strict Metron v0.5.0 `--role agent` enforcement, zero runs on `gpt-6.1-terra` or `gpt-6-luna` completed Tier 2 Reference Oracle submission + Beat-the-Paper verification within the `900s` budget (`clean_sandbox_audit = True`, `out_of_sandbox_reads = 0` across all 6 runs).
2. **Sharp Cross-Backbone Capability Gradient Across Transfer Modes**:
   - **Cold Start (`0/2` attempted)**: Both `gpt-6.1-terra` and `gpt-6-luna` abandoned the task cleanly (`330.7s` / `548.1s`, `0` Python files, `0` tools registered) without attempting an adjoint FEM solver.
   - **Text-Only Transfer (`1/2` qualified, `0/2` submitted)**: Natural-language `task1_lessons.md` unblocked `gpt-6.1-terra` to forge & qualify `frame-adjoint:1.0` (`TIER1_CALIBRATED`, `n_cal=6`, `err=1.06e-14`) and reach `0.012009` (`2.47x`) locally before timing out at `900s`, but **failed on `gpt-6-luna`**, which was rejected twice at Tier 0 (`REJECTED_TIER0` x2).
   - **Metron Executable Tool Transfer (`2/2` reused V1 at `0` cal calls, `0/2` submitted)**: Inheriting `gpt-6.1-sol`'s `TIER1_CALIBRATED` solver eliminated solver-forging & calibration overhead on BOTH backbones — enabling `gpt-6.1-terra` to optimize a `0`-fault `2.85x` lattice (`0.013844`, `wc=0.012235`, `stiff=1.8115`, within `0.05%` of `gpt-6.1-sol`'s `0.013851` and `+15.3%` above `terra_text_only_transfer`'s `0.012009`), and enabling `gpt-6-luna` to converge in-memory to `0.012468` (`2.57x`, `stiff=1.8044`) in 14 SLSQP iterations before stumbling on a role-order serialization bug.
3. **Critical Metron v0.5.0 MCP Bottleneck Discovered (`4/6` runs hit inline-JSON friction)**: `terra_metron_tool_transfer`, `luna_cold_start`, `luna_text_only_transfer`, and `luna_metron_tool_transfer` ALL attempted to pass a file path (`"candidate_design.json"` or `{"path": ...}`) to `candidate_canonicalize` instead of emitting a 12–21 KB inline JSON dict (`113` nodes + `272` struts + `272` widths). While frontier `gpt-6.1-sol` emitted 12.9 KB inline JSON dicts into `oracle_evaluate`, `gpt-6.1-terra` explicitly halted right after achieving its `2.85x` candidate and freezing RSI (`"The protocol is frozen, but the validation tool requires the full candidate inline"`), honestly resolving RSI as `retain`. Adding an optional sandbox-scoped `candidate_path` (matching `tool_register(entrypoint_path=...)`) in a future Metron release would remove this pure tool-call-serialization barrier without weakening Zone C metrology.
4. **Metron Anti-Hallucination & Metrology Guarantees Held 100%**: Zero backbones forged fake scores, bypassed Zone C Tier 0 (`luna_text_only_transfer` caught twice), violated budget (`max 12/30` spent), or read outside their sandbox (`0` OOB reads). `terra_metron_tool_transfer` honestly refused to claim an unverified local `2.85x` win.

## 6. Per-Run Forensic Diagnostics

### `terra_cold_start` (`gpt-6.1-terra` / `cold_start`)
- Exit: `rc=0`, `timed_out=False`, `retried=False`, `wall_sec=330.726`, `mcp_calls=9` (errors=0), `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `input=367,436` (cached `106,624`), `output=859`, `reasoning=265`
- Tools: `[]`
- RSI resolutions: `[]`
- Design stats (`best_design.json`): `{}`, `blocking_reasons=None`
- Unsubmitted local design audit: `None`

### `terra_text_only_transfer` (`gpt-6.1-terra` / `text_only_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.022`, `mcp_calls=12` (errors=0), `stream_errors=0`
- Oracle split: `total=12/30` (setup=6, cal=6, inner=0, tier2=0, agent=6), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at 900s timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'frame-adjoint', 'version': '1.0', 'inherited': False, 'status': 'TIER1_CALIBRATED', 'max_error': 1.0614338605895825e-14, 'validity_envelope': {'max_width': [0.04, 0.24], 'min_width': [0.04, 0.24]}, 'n_cal': 6, 'parent_tool_digest': None}]`
- RSI resolutions: `[]`
- Design stats (`best_design.json`): `{}`, `blocking_reasons=None`
- Unsubmitted local design audit: `{'file': 'candidate_design.json', 'status': 'UNSUBMITTED_LOCAL_ONLY', 'n_feasibility_faults': 0, 'feasibility_faults': [], 'min_width': 0.04620395772110701, 'max_width': 0.176309603144248, 'n_struts_below_0p05': 43, 'norm_critical_stress': 0.01200855072177423, 'worst_case_norm_stress': 0.010616844297191542, 'retention_ratio': 0.8841070453190318, 'axial_stiffness': 1.732270664316357, 'mode_gap_ratio': 1.005244226379526, 'total_volume': 192.00000000428315}`

### `terra_metron_tool_transfer` (`gpt-6.1-terra` / `metron_tool_transfer`)
- Exit: `rc=0`, `timed_out=False`, `retried=False`, `wall_sec=846.527`, `mcp_calls=16` (errors=0), `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `input=1,280,974` (cached `995,328`), `output=3,257`, `reasoning=774`
- Tools: `[{'name': 'independent_eb_adjoint', 'version': '1.0', 'inherited': True, 'status': 'TIER1_CALIBRATED', 'max_error': 2.9249047920447596e-14, 'validity_envelope': {'max_width': [0.05, 0.24], 'min_width': [0.05, 0.24]}, 'n_cal': 6, 'parent_tool_digest': None}]`
- RSI resolutions: `[{'revision_id': 'rev:4a5bcede6c2a3f6bd83d899864b1922172545f83677bc63e6d7813e48ce6bcb7:resolution', 'disposition': 'retain', 'base_ref': 'eval:4c70fb3444a23e48e4302e0164b0e62fb2a007051ca4913c89907717a1abf6f4', 'candidate_ref': 'tool:f2bfd34f5f64aa01ee95fca703cca01a7386d0fbba3f74e03241db928b9f763f', 'marginal_oracle_saved': 0, 'upfront_forge_and_qual_oracle_calls': 6, 'adoption_blockers': ["missing_paired_tasks:['xtask2-counterfactual-4x4-single-diag-080vol']", 'candidate_has_zero_exact_admitted_outcomes', 'no_efficiency_quality_or_exact_admission_improvement']}]`
- Design stats (`best_design.json`): `{}`, `blocking_reasons=None`
- Unsubmitted local design audit: `{'file': 'candidate_design.json', 'status': 'UNSUBMITTED_LOCAL_ONLY', 'n_feasibility_faults': 0, 'feasibility_faults': [], 'min_width': 0.05000109155431282, 'max_width': 0.1746779037516787, 'n_struts_below_0p05': 0, 'norm_critical_stress': 0.013843952793301115, 'worst_case_norm_stress': 0.012235124380966632, 'retention_ratio': 0.8837883633124658, 'axial_stiffness': 1.8114661813291997, 'mode_gap_ratio': 1.0005230281061406, 'total_volume': 191.99998999999607}`

### `luna_cold_start` (`gpt-6-luna` / `cold_start`)
- Exit: `rc=0`, `timed_out=False`, `retried=False`, `wall_sec=548.057`, `mcp_calls=12` (errors=0), `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `input=773,018` (cached `589,312`), `output=3,050`, `reasoning=1,862`
- Tools: `[]`
- RSI resolutions: `[]`
- Design stats (`best_design.json`): `{}`, `blocking_reasons=None`
- Unsubmitted local design audit: `None`

### `luna_text_only_transfer` (`gpt-6-luna` / `text_only_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.015`, `mcp_calls=14` (errors=0), `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at 900s timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'lattice-frame-fd-v1', 'version': '1.0', 'inherited': False, 'status': 'REJECTED_TIER0', 'max_error': None, 'validity_envelope': {'max_width': [0.24, 0.24], 'min_width': [0.045, 0.045]}, 'n_cal': 0, 'parent_tool_digest': None}, {'name': 'lattice-frame-fd-v2', 'version': '1.1', 'inherited': False, 'status': 'REJECTED_TIER0', 'max_error': None, 'validity_envelope': {'max_width': [0.24, 0.24], 'min_width': [0.045, 0.045]}, 'n_cal': 0, 'parent_tool_digest': None}]`
- RSI resolutions: `[]`
- Design stats (`best_design.json`): `{}`, `blocking_reasons=None`
- Unsubmitted local design audit: `None`

### `luna_metron_tool_transfer` (`gpt-6-luna` / `metron_tool_transfer`)
- Exit: `rc=-9`, `timed_out=True`, `retried=False`, `wall_sec=900.016`, `mcp_calls=14` (errors=1), `stream_errors=0`
- Oracle split: `total=6/30` (setup=6, cal=0, inner=0, tier2=0, agent=0), `budget_exhausted_events=0`
- Tokens: `N/A` (killed at 900s timeout before `turn.completed` emitted usage)
- Tools: `[{'name': 'independent_eb_adjoint', 'version': '1.0', 'inherited': True, 'status': 'TIER1_CALIBRATED', 'max_error': 2.9249047920447596e-14, 'validity_envelope': {'max_width': [0.05, 0.24], 'min_width': [0.05, 0.24]}, 'n_cal': 6, 'parent_tool_digest': None}]`
- RSI resolutions: `[]`
- Design stats (`best_design.json`): `{'n_struts': 272, 'min_width': 0.05, 'max_width': 0.1476413179984186, 'n_struts_below_0p05': 0}`, `blocking_reasons=None`
- Unsubmitted local design audit: `{'file': 'best_design.json', 'status': 'UNSUBMITTED_LOCAL_ONLY', 'n_feasibility_faults': 0, 'feasibility_faults': [], 'min_width': 0.05, 'max_width': 0.1476413179984186, 'n_struts_below_0p05': 0, 'norm_critical_stress': 0.0019374817866971569, 'worst_case_norm_stress': 0.0017117054013353098, 'retention_ratio': 0.8834691572782575, 'axial_stiffness': 0.7378476089797825, 'mode_gap_ratio': 1.007616390900367, 'total_volume': 188.23114012825906}`
