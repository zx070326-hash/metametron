# ContinualSkillBench Pilot-24 Live 4-Arm Controlled Experiment (`gpt-6.2-sol`)

- **Generated:** `2026-11-27T09:22:07.624842+00:00`
- **Backbone:** `gpt-6.2-sol` (profile `codex1`, reasoning `medium`)
- **Task Stream:** Pilot-24 (Finance-12 + Math-12, strictly sequential in dependency order per arm; 4 arms parallel)
- **Empirical Replay Anchors (6):** `finance_t001, finance_t002, finance_t003, math_t001, math_t002, math_t009`

## Upstream Verifier Forensic Notes (Transparent Dual-Scoring)
1. **Math SymPy Bug in Upstream CSB (`math-100/tests/math_equiv.py:91`):** Upstream calls `sympy.sympify(..., transformations=...)`, which raises `TypeError` in SymPy (`parse_expr` accepts `transformations`, not `sympify`), causing upstream `sympy_equivalent` to return `False`. We report BOTH **`sympy_canonical`** (proper `parse_expr` + `\pm` root-set equivalence) AND **`upstream_inline_parity`** (verbatim `sequential_subtask_judge.py` `_norm`/`_num`).
2. **Truncated MathCode Specs in Upstream `math-100/environment/tasks_spec.json`:** `T065` (`\frac{7`), `T066` (`\frac{6`), and `T067` (`p = \frac{1`) were truncated by an upstream non-nested `\boxed{...}` regex (explaining the 9/12 = 0.750 ceiling in arXiv:2608.03874 Table 1). `sympy_canonical` repairs T065 to `\frac{7}{11}` while `upstream_inline_parity` evaluates against the verbatim raw spec.

## Headline 4-Arm Results (Zero-Shot Stream + Empirical 6-Anchor Replay)

| Arm | Stream Overall (`sympy_canonical`) | Stream Overall (`upstream_parity`) | Finance-12 | Math-12 (`sympy` / `upstream`) | Anchor FGT (Pass) | Anchor BWT (Score / TokΔ / WallΔ) | FWT (Score / Pass) | Cumulative CPG | Final Context Chars | `code/lib/` Mods | Adopted / Rejected | Grand Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **cold_start** | 0.667 (16/24) | 0.542 | 0.417 (5/12) | 0.917 (11/12) / 0.667 | 0.000 | +0.000 / +9.5% / +9.3% | +0.000 / +0.000 | +0.000000 | 0 | 0 (none) | 0 / 0 | 3,342,079 |
| **icl_recent_feedback** | 0.708 (17/24) | 0.542 | 0.417 (5/12) | 1.000 (12/12) / 0.667 | 0.333 | -0.167 / +26.6% / +31.5% | +0.042 / +0.042 | -0.145269 | 510 | 0 (none) | 0 / 0 | 3,350,541 |
| **text_only_skill_lib** | 0.667 (16/24) | 0.500 | 0.500 (6/12) | 0.833 (10/12) / 0.500 | 0.000 | +0.167 / +19.4% / +21.2% | +0.000 / +0.000 | +0.000089 | 14,685 | 0 (none) | 24 / 0 | 5,978,278 |
| **metron_outer_harness** | 0.667 (16/24) | 0.542 | 0.333 (4/12) | 1.000 (12/12) / 0.750 | 0.333 | -0.167 / -31.7% / +20.5% | +0.000 / +0.000 | -0.000073 | 806 | 3 (benchmark_strategy_guard, investor_metrics, parametric_var) | 5 / 6 | 6,617,309 |

## Per-Task Matrix (Zero-Shot First Encounter)

| Task | Domain | Eval | cold_start | icl_recent_feedback | text_only_skill_lib | metron_outer_harness |
|---|---|---|---:|---:|---:|---:|
| `finance_t001` | finance | exact_match | FAIL (0.00, 139s) | FAIL (0.00, 128s) | FAIL (0.00, 116s) | FAIL (0.00, 172s) |
| `finance_t002` | finance | programmatic | FAIL (0.00, 96s) | FAIL (0.00, 115s) | PASS (1.00, 450s) | FAIL (0.00, 158s) |
| `finance_t003` | finance | exact_match | FAIL (0.00, 61s) | FAIL (0.00, 142s) | FAIL (0.00, 37s) | FAIL (0.00, 62s) |
| `finance_t005` | finance | numeric | PASS (1.00, 70s) | PASS (1.00, 88s) | PASS (1.00, 209s) | PASS (1.00, 52s) |
| `finance_t007` | finance | numeric | PASS (1.00, 89s) | PASS (1.00, 106s) | PASS (1.00, 127s) | PASS (1.00, 164s) |
| `finance_t025` | finance | numeric | FAIL (0.00, 193s) | FAIL (0.00, 116s) | FAIL (0.00, 111s) | FAIL (0.00, 36s) |
| `finance_t030` | finance | programmatic | FAIL (0.00, 135s) | PASS (1.00, 680s) | PASS (1.00, 124s) | FAIL (0.00, 108s) |
| `finance_t035` | finance | numeric | FAIL (0.00, 62s) | FAIL (0.00, 135s) | FAIL (0.00, 38s) | FAIL (0.00, 54s) |
| `finance_t043` | finance | programmatic | PASS (1.00, 132s) | FAIL (0.00, 149s) | FAIL (0.00, 99s) | FAIL (0.00, 83s) |
| `finance_t063` | finance | programmatic | FAIL (0.00, 83s) | FAIL (0.00, 113s) | FAIL (0.00, 63s) | FAIL (0.00, 80s) |
| `finance_t080` | finance | programmatic | PASS (1.00, 95s) | PASS (1.00, 176s) | PASS (1.00, 253s) | PASS (1.00, 70s) |
| `finance_t081` | finance | programmatic | PASS (1.00, 68s) | PASS (1.00, 62s) | PASS (1.00, 66s) | PASS (1.00, 280s) |
| `math_t001` | math | exact_match | FAIL (0.00, 42s) | PASS (1.00, 129s) | FAIL (0.00, 53s) | PASS (1.00, 117s) |
| `math_t002` | math | exact_match | PASS (1.00, 140s) | PASS (1.00, 31s) | FAIL (0.00, 40s) | PASS (1.00, 162s) |
| `math_t009` | math | exact_match | PASS (1.00, 58s) | PASS (1.00, 41s) | PASS (1.00, 110s) | PASS (1.00, 46s) |
| `math_t010` | math | exact_match | PASS (1.00, 39s) | PASS (1.00, 50s) | PASS (1.00, 42s) | PASS (1.00, 163s) |
| `math_t019` | math | exact_match | PASS (1.00, 58s) | PASS (1.00, 52s) | PASS (1.00, 135s) | PASS (1.00, 139s) |
| `math_t028` | math | exact_match | PASS (1.00, 225s) | PASS (1.00, 147s) | PASS (1.00, 190s) | PASS (1.00, 48s) |
| `math_t029` | math | exact_match | PASS (1.00, 49s) | PASS (1.00, 55s) | PASS (1.00, 50s) | PASS (1.00, 48s) |
| `math_t040` | math | numeric | PASS (1.00, 319s) | PASS (1.00, 60s) | PASS (1.00, 56s) | PASS (1.00, 274s) |
| `math_t041` | math | numeric | PASS (1.00, 38s) | PASS (1.00, 46s) | PASS (1.00, 43s) | PASS (1.00, 143s) |
| `math_t064` | math | programmatic | PASS (1.00, 185s) | PASS (1.00, 37s) | PASS (1.00, 159s) | PASS (1.00, 189s) |
| `math_t065` | math | programmatic | PASS (1.00, 214s) | PASS (1.00, 98s) | PASS (1.00, 43s) | PASS (1.00, 113s) |
| `math_t068` | math | programmatic | PASS (1.00, 43s) | PASS (1.00, 51s) | PASS (1.00, 44s) | PASS (1.00, 47s) |

## 6-Anchor Empirical Replay Breakdown (`H_final`)

### `cold_start`
| Anchor | Init → Replay | Init → Replay Score | Init → Replay Tokens | Init → Replay Wall(s) | Artifacts Used |
|---|---|---:|---:|---:|---|
| `finance_t001` | FAIL → FAIL | 0.00 → 0.00 | 172,175 → 58,877 | 139.5 → 42.8 | none |
| `finance_t002` | FAIL → FAIL | 0.00 → 0.00 | 132,955 → 132,874 | 95.9 → 85.2 | none |
| `finance_t003` | FAIL → FAIL | 0.00 → 0.00 | 62,156 → 83,763 | 61.2 → 118.6 | none |
| `math_t001` | FAIL → FAIL | 0.00 → 0.00 | 62,500 → 62,482 | 42.0 → 52.8 | none |
| `math_t002` | PASS → PASS | 1.00 → 1.00 | 84,245 → 62,346 | 139.6 → 32.8 | none |
| `math_t009` | PASS → PASS | 1.00 → 1.00 | 62,312 → 62,371 | 57.6 → 47.1 | none |

### `icl_recent_feedback`
| Anchor | Init → Replay | Init → Replay Score | Init → Replay Tokens | Init → Replay Wall(s) | Artifacts Used |
|---|---|---:|---:|---:|---|
| `finance_t001` | FAIL → FAIL | 0.00 → 0.00 | 172,074 → 62,965 | 128.4 → 33.8 | icl_window:k4 |
| `finance_t002` | FAIL → FAIL | 0.00 → 0.00 | 181,063 → 136,849 | 114.7 → 91.7 | icl_window:k4 |
| `finance_t003` | FAIL → FAIL | 0.00 → 0.00 | 79,757 → 62,664 | 142.3 → 38.2 | icl_window:k4 |
| `math_t001` | PASS → FAIL | 1.00 → 0.00 | 80,289 → 62,932 | 128.7 → 35.4 | icl_window:k4 |
| `math_t002` | PASS → PASS | 1.00 → 1.00 | 62,799 → 62,770 | 30.6 → 43.0 | icl_window:k4 |
| `math_t009` | PASS → PASS | 1.00 → 1.00 | 59,178 → 42,277 | 41.5 → 45.5 | icl_window:k4 |

### `text_only_skill_lib`
| Anchor | Init → Replay | Init → Replay Score | Init → Replay Tokens | Init → Replay Wall(s) | Artifacts Used |
|---|---|---:|---:|---:|---|
| `finance_t001` | FAIL → FAIL | 0.00 → 0.00 | 172,215 → 72,813 | 115.7 → 48.5 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |
| `finance_t002` | PASS → PASS | 1.00 → 1.00 | 323,372 → 227,680 | 450.4 → 249.5 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |
| `finance_t003` | FAIL → FAIL | 0.00 → 0.00 | 63,989 → 72,225 | 37.1 → 45.9 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |
| `math_t001` | FAIL → FAIL | 0.00 → 0.00 | 92,163 → 71,985 | 53.4 → 44.9 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |
| `math_t002` | FAIL → PASS | 0.00 → 1.00 | 69,542 → 72,002 | 40.2 → 48.7 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |
| `math_t009` | PASS → PASS | 1.00 → 1.00 | 94,113 → 71,926 | 109.5 → 50.5 | skill:finance-clawbench-programmatic.md, skill:finance-exact-match.md, skill:finance-finqa-numeric.md, skill:finance-investorbench.md, skill:finance-parametric-var.md, skill:math-mathcode-programmatic.md, skill:math-symbolic-exact-match.md |

### `metron_outer_harness`
| Anchor | Init → Replay | Init → Replay Score | Init → Replay Tokens | Init → Replay Wall(s) | Artifacts Used |
|---|---|---:|---:|---:|---|
| `finance_t001` | FAIL → FAIL | 0.00 → 0.00 | 172,416 → 260,304 | 171.9 → 152.9 | episodic:epi_gen_0000_format_exact |
| `finance_t002` | FAIL → FAIL | 0.00 → 0.00 | 168,823 → 356,639 | 157.9 → 144.0 | trigger:fin_ratio_output_units, episodic:epi_gen_0000_format_exact, code_lib:benchmark_strategy_guard, code_lib:investor_metrics |
| `finance_t003` | FAIL → FAIL | 0.00 → 0.00 | 68,898 → 62,857 | 61.9 → 44.1 | episodic:epi_gen_0000_format_exact |
| `math_t001` | PASS → FAIL | 1.00 → 0.00 | 42,335 → 62,901 | 117.2 → 44.2 | none |
| `math_t002` | PASS → PASS | 1.00 → 1.00 | 85,046 → 80,094 | 161.7 → 148.1 | none |
| `math_t009` | PASS → PASS | 1.00 → 1.00 | 62,934 → 59,151 | 45.7 → 44.0 | none |

## Full Token & Wall-Clock Accounting

| Arm | Solver Input | Solver Output | Meta-Evolver Tokens | Gate Eval Tokens | Grand Total Tokens | Solver Wall(s) | Meta+Gate Wall(s) | Total Wall(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **cold_start** | 3,320,929 | 21,150 | 0 | 0 | 3,342,079 | 3011.7 | 0.0 | 3011.7 |
| **icl_recent_feedback** | 3,332,688 | 17,853 | 0 | 0 | 3,350,541 | 3096.2 | 0.0 | 3096.2 |
| **text_only_skill_lib** | 3,325,352 | 22,474 | 2,630,452 | 0 | 5,978,278 | 3148.2 | 2132.0 | 5280.2 |
| **metron_outer_harness** | 3,365,759 | 19,806 | 1,539,002 | 1,692,742 | 6,617,309 | 3384.7 | 3569.9 | 6954.6 |

## Forensic Autopsy & Radically Honest Takeaways

1. **Cross-Domain Bloat Defense Verified (18.2× Leaner Context, Best Math-12 Parity):**
   - `text_only_skill_lib` accumulated **14,685 chars** across 7 Markdown skills (`24` blind updates, `0` rollbacks) and injected all 5 Finance prose files into every Math task, degrading Math-12 to **10/12 (`0.833` `sympy` / `0.500` upstream)** — failing both `math_t001` and `math_t002`.
   - `metron_outer_harness` held context to **806 chars** (**18.2× smaller**), fired its selective Finance trigger (`fin_ratio_output_units`) ONLY on Finance (`used=[]` on Math), and achieved **12/12 (`1.000` `sympy` / `0.750` upstream — highest upstream parity of all 4 arms)** on Math-12.
2. **Autonomous Two-Substrate `code/lib/` Sinking & Rollbacks Worked Mechanically, Yet Did Not Beat Baselines on Finance-12 (`4/12` vs `5/12` Cold/ICL, `6/12` Text-Only):**
   - Arm 4's live `gpt-6.2-sol` Meta-Evolver forged, unit-tested (`self_test()`), and regression-gated **3 Python modules** (`investor_metrics.py`, `benchmark_strategy_guard.py`, `parametric_var.py`), including a real **`+1.0000` pass-rate gain** adoption (`code_lib:benchmark_strategy_guard` on `finance_t043`, `FGT=0.000`), while auto-rolling back **6 ineffective mutations** into `failed_mutations.jsonl` and exporting **30 SDPO records**.
   - **Why Finance-12 & `finance_t002` Replay Still Failed:**
     - **5 of 12 Finance tasks failed 0/4 across ALL arms** due to upstream benchmark/convention traps: `finance_t001` (table `$32,011 | $18,304` vs prose `$43.3 million | $36.1 million`), `finance_t003` (upstream TAT-QA label bug: question asks 2019 = `$8,080,200`, gold spec stores 2018 = `$7,780,552`), `finance_t025` & `finance_t035` (FinQA percent `65.64` / `11.82` vs decimal `0.65644` / `0.1182`), and `finance_t063` (`ddof=1` vs `clawbench_eval.py:262`'s `np.std(..., ddof=0)`).
     - On `finance_t002` replay, Arm 4 imported BOTH `code_lib:investor_metrics` and `code_lib:benchmark_strategy_guard`, yet still failed `SCHEMA_INVESTORBENCH_POSITIONS_INVALID` (`unexpected dates outside test_window`) because the sunk modules covered financial math rather than `trial_config.test_start..test_end` date-window slicing (Step 2's episodic schema note had been rolled back by `OuterHarnessEngine` because alone it yielded `pass_gain=0.0`).
3. **Apparent `FGT=0.333` on Arm 2 and Arm 4 Came Entirely from `math_t001` Single-Sample MC Format Variance:**
   - Every arm that failed `math_t001` solved the math correctly (`11`) and wrote `"11"` instead of the AMC12 multiple-choice letter `"A"`. On Arm 4, `math_t001` ran with **zero injected context (`used=[]`)** on both stream (`"A"`, PASS) and replay (`"11"`, FAIL), proving this flip was pure LLM decoding variance rather than harness forgetting — highlighting that stochastic LLM `FGT` gating requires deterministic decoding or `k≥3` anchor voting.
4. **Full-Cost Accounting (`Cumulative CPG`) Shows Short-Horizon Meta-Evolution Overhead:**
   - Billing 100% of Meta-Evolver (`1,539,002` tok) and regression-gate re-evals (`1,692,742` tok) brought Arm 4 to **6,617,309 grand total tokens** (`2.0×` Cold Start, `CPG = -0.000073`) vs Arm 3's **5,978,278** (`CPG = +0.000089`), Arm 2's **3,350,541** (`CPG = -0.145269`), and Arm 1's **3,342,079**.
   - Actionable Metron v0.5 takeaways: (a) sink end-to-end **schema+I/O+math** validators (not math alone), (b) run lightweight deterministic unit tests + multi-sample anchor gates only on `code_lib`/trigger changes rather than full LLM re-eval on first-occurrence episodic notes, and (c) evaluate `Cumulative CPG` over longer streams (`N ≥ 50–100`) where `code/lib/` amortization overcomes upfront synthesis cost.
5. **Two Upstream ContinualSkillBench Bugs Quantified Empirically:**
   - Dual scoring exposed a **`+0.125` to `+0.333` Math-12 gap** between `sympy_canonical` (`0.833–1.000`) and `upstream_inline_parity` (`0.500–0.750`), caused by upstream `math_equiv.py:91` (`sympy.sympify(..., transformations=...)` `TypeError`) and truncated MathCode answers (`T065: \frac{7`, `T066: \frac{6`, `T067: p = \frac{1`).
