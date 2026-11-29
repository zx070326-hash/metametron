# ContinualSkillBench Reconnaissance & Metron v0.5 Outer-Harness Adapter Plan

**Status:** `v0.5-blueprint` · **Paper:** *ContinualSkillBench: Can LLM Agents Truly Evolve Their Capabilities?* (Guan et al., Peking University & BIGAI, [arXiv:2608.03874](https://arxiv.org/abs/2608.03874)) · **Target Integration:** [`src/metron/outer/`](file:///Users/alienation/Desktop/meta/src/metron/outer/__init__.py)

---

## 1. Repository Status, License & Local Environment Audit

| Item | Verified Status |
|---|---|
| **Official Repo** | `https://github.com/gtynnn060110-hash/continual-skill-bench-final` |
| **Local Clone** | Clean public `git clone --depth 1` into [`external_refs/ContinualSkillBench/`](file:///Users/alienation/Desktop/meta/external_refs/ContinualSkillBench) (exit 0, 49,227 files) |
| **Pinned Commit** | `91c76f887c2a422d1f8d4c1adacc944c9c2ad6c1` (`2026-10-15`, branch `main`) |
| **License** | **Apache License 2.0** ([`LICENSE`](file:///Users/alienation/Desktop/meta/external_refs/ContinualSkillBench/LICENSE)) for benchmark/Harbor code; derived upstream datasets retain their original licenses (`source_license` recorded per row in `*_tasks_ordered.jsonl`) |
| **Upstream Harness** | Harbor (`v0.1.45`, Docker-based) under [`src/harbor/`](file:///Users/alienation/Desktop/meta/external_refs/ContinualSkillBench/src/harbor), with sequential agents `codex-seq`, `codex-seq-icl`, `claude-code-seq`, `claude-code-rag`, and inline judge [`sequential_subtask_judge.py`](file:///Users/alienation/Desktop/meta/external_refs/ContinualSkillBench/src/harbor/agents/installed/sequential_subtask_judge.py) |
| **Local Host Readiness** | `docker` is **not installed** (`DOCKER_RUNNING=false`); Python 3.12 `.venv` has `numpy`, `scipy`, `pytest`, and `/Users/alienation/.local/bin/codex` (`codex1`) is available. To run the deterministic adapter locally without Docker, install only **`sympy`** (for `math_equiv.py` / `mathcode_eval.py`) and **`pandas`** (for `finance-econ-100/tests/clawbench_eval.py`). |

### Repository Layout Relevant to Metron

```text
external_refs/ContinualSkillBench/
├── Continual-Skill-Bench/
│   ├── tasks/
│   │   ├── finance-econ-100/ (+ finance-econ-100-independent-trials/)
│   │   ├── law-100/          (+ law-100-independent-trials/)
│   │   ├── healthcare-100/   (+ healthcare-100-independent-trials/)
│   │   ├── math-100/         (+ math-100-independent-trials/)
│   │   ├── office-100/       (+ office-100-independent-trials/)
│   │   └── science-100/      (bonus 6th domain in repo, NOT in arXiv:2608.03874 Table 1)
│   ├── scripts/<domain>/*_tasks_ordered.jsonl   # Full ordering metadata & dependency edges
│   ├── scripts/meta_skills/{create-skill,modify-skill}/
│   └── pipeline/step3_skill_ordering/           # Pairwise transfer graph & Kahn toposort
└── src/harbor/agents/installed/                 # Reference baselines (codex_seq, codex_seq_icl, judge)
```

---

## 2. Exact Domain Breakdown, Data Schema & Dependency Graph Format

### 2.1 Five Paper Domains (500 Tasks) + Bonus `science-100`

Verified directly from each domain's `environment/tasks_spec.json` and `environment/data/`:

| Domain | Path (`Continual-Skill-Bench/tasks/`) | `exact_match` | `numeric` | `f1` | `programmatic` | `rubric_judge` | **Deterministic Local** (No LLM Judge) | **Strictly Offline** (No GAIA Web) | Sources | Local Data Files |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Mathematics** | `math-100` | 39 | 24 | 0 | 12 | 25 | **75 / 100** (`T001–T075`) | **75 / 100** | AMC12 (8), AIME (10), OlympiadBench (6), NuminaMath (3), OmniMath (12), Putnam-Axiom (24), MathCode (12), RealMath (25) | 0 (self-contained) |
| **Office** | `office-100` | 2 | 43 | 0 | 20 | 35 | **65 / 100** | **65 / 100** | OfficeQA (45), ClawBench (20), WritingBench (35) | 91 (Treasury bulletins + workspace fixtures) |
| **Law** | `law-100` | 40 | 0 | 0 | 10 | 50 | **50 / 100** | **50 / 100** | LegalBench (18), LawBench (18), Lexam (4), ClawBench (10), Harvey-Labs (25), OMBench (25) | 36 (contracts, CSVs) |
| **Finance** | `finance-econ-100` | 11 | 12 | 13 | 13 | 51 | **49 / 100** | **47 / 100** (excl. 2 GAIA: `T021`, `T049`) | TAT-QA (10), FinQA (11), FinBen (5), FinanceBench (8), InvestorBench (6), ClawBench (7), GAIA (2), OMBench (51) | 15 (ticker JSONs, CSVs, earnings) |
| **Healthcare** | `healthcare-100` | 28 | 0 | 0 | 4 | 68 | **32 / 100** | **31 / 100** (excl. 1 GAIA: `T005`) | MedAgentsBench (27), GAIA (1), ClawBench (4), HealthBench (27), PhysicianBench (22), OMBench (19) | 8 (EHR JSON, CSVs, notes) |
| **5-Domain Total** | — | **120** | **79** | **13** | **59** | **229** | **271 / 500 (54.2%)** | **268 / 500 (53.6%)** | 21 upstream benchmarks | All vendored locally |
| *(Bonus)* **Science** | `science-100` | 40 | 40 | 0 | 0 | 20 | **80 / 100** | **80 / 100** | SciBench (40), LAB-Bench (40), ScienceAgentBench (15), SkillsBench (5) | 53 |

> **Key Local-Execution Insight:** Every `clawbench_eval.py` across Finance, Office, Law, and Healthcare is pure local Python reading local fixtures via env vars (`CLAW_WORKSPACE`, `CLAWBENCH_DATA_ROOT`, `CLAWBENCH_OUTPUT_ROOT`; Finance also uses `setup_claw.sh <workspace>` with `random.seed(42)`). Every `InvestorBench` task reads local JSON price series via `INVESTORBENCH_DATA_ROOT`/`INVESTORBENCH_OUTPUT_ROOT`. Every `MathCode` task executes Python in a local subprocess (`numpy`, `sympy`). **268 / 500 paper tasks** (plus 80 bonus Science tasks) run **100% locally with zero Docker, zero web calls, and zero external LLM-judge API keys.**

### 2.2 Exact JSON / JSONL Schemas & Dependency Graph Format

1. **Runtime Evaluation Spec (`tasks/<domain>-100/environment/tasks_spec.json`)** — JSON list of 100 dicts ordered `task_id = 1..100`:
   - Common keys across all 5 domains: `task_id` (`int`, 1..100), `source` (`str`), `source_id` (`str`), `instruction` (`str`), `eval_type` (`"exact_match" | "numeric" | "f1" | "programmatic" | "rubric_judge"`), `rubrics` (`list[dict]`), `answer` (`str`), `numeric_tolerance` (`float | null`, typically `0.0001`).
   - Domain-specific extras:
     - `math-100`: `difficulty`, `domain`, `skill_layer` (`1,2,3,4,6`), `skill_tags` (`list[str]`), `output_file` (`"/app/task_NNN_output.json"`), and `answer_grader` (`"numeric" | "exact_match"` on the 12 `mathcode` tasks).
     - `finance-econ-100`: `difficulty` (`easy | medium | hard`), `domain`, and `f1_threshold` (`0.5` on `f1` tasks).
     - `office-100`: `llm_core_skill`, `llm_domain`.
   - `instruction.md`: the 100 subtasks concatenated with standalone delimiter lines `---TASK_BREAK---` (exact 1-to-1 alignment with `task_id = 1..100`).

2. **Dependency Graph & Ordering Metadata (`scripts/<domain>/*_tasks_ordered.jsonl`)** — 100 JSONL rows:
   - **Pairwise Transfer Graph (Finance, Law, Office, Healthcare):** Step 3 prompts GPT-5.4 on 200 unordered pairs (400 directional `YES/PARTIAL/NO` judgments; Appendix B Table 4: Finance 112 YES, Law 94 YES, Office 103 YES, Healthcare 121 YES, Math 76 YES) and orders via difficulty-constrained greedy Kahn topological sort.
     - Each row has `order` (`1..100`, matching final `tasks_spec.json` `task_id`), pre-order `task_id`, and `skill_transfer_out: list[str]` (e.g. `["task_71", "task_25", "task_62"]`, referencing **pre-order** `task_<id>`).
     - **Critical Adapter Invariant:** Raw `skill_transfer_out` contains cycles/backward edges across pre-order IDs (e.g. Finance has **245 strictly forward edges `u < v`** and **557 backward/self edges `u >= v`** after remapping to `order`). When populating `OuterTask.dependencies`, remap pre-order IDs to `order` and retain **only forward edges `u < v`** (guaranteed acyclic for `engine._toposort_tasks`).
   - **Layered Tag Prerequisites (Mathematics):** `math_tasks_ordered.jsonl` leaves `skill_transfer_out = []` and encodes dependencies via `skill_layer` (`1..6`), `difficulty_score`, `skill_tags`, and `prerequisite_tags` (populated on **92/100** rows, e.g. Layer 2 AIME tasks require `["basic_algebra_computation"]` taught in Layer 1 AMC12).

---

## 3. Exact Verifier Mechanics & Forensic Audit Findings

### 3.1 Exact Scoring Rules & Local Invocation

Upstream Harbor runs `sequential_subtask_judge.py` after each subtask, writing `/logs/verifier/task_NNN_feedback.json`; `tests/aggregate_reward.py` averages per-task `score ∈ [0, 1]` across all 100 tasks (`R_raw`; `R_norm` averages over tasks with valid output files in both compared settings).

| `eval_type` | Expected Agent Output | Exact Local Grading Invocation (Docker-Free) |
|---|---|---|
| **`exact_match`** | `<workdir>/task_NNN_output.json` with key in `("answer", "final_answer", "short_answer", "response", "submission", "solution")` | Lowercase, strip `, . ; :`, collapse whitespace, compare `norm(expected) == norm(actual)`. For `math-100`, `tests/qa_eval.py` delegates to `math_equiv.answers_match` (SymPy + LaTeX fraction/sqrt equivalence + numeric fallback). Score `1.0` or `0.0`. |
| **`numeric`** | Same JSON schema | Strip `, $ %`, parse `float`, pass iff `abs(e - a) / max(abs(e), 1e-12) <= tol` (`tol = spec.get("numeric_tolerance") or 1e-4`), else exact fallback. Score `1.0` or `0.0`. |
| **`f1`** | Same JSON schema | Lowercase, strip punctuation and articles (`a`, `an`, `the`), compute token-level F1 (`2*P*R/(P+R)`). `score = round(f1, 4)`; pass threshold `0.5` in `qa_eval.py` (`1.0` in inline judge `qa_passed`, though `score` uses raw continuous F1). |
| **`programmatic`** | `task_NNN_output.json` (`code` field for MathCode; `daily_positions` for InvestorBench) OR workspace JSON (ClawBench) | **MathCode (`math-100` T064–T075):** patch `out_path` or chroot `workdir` and call `mathcode_eval.execute_code(code)` + `math_equiv.answers_match`.<br>**InvestorBench (`finance` T002, T030, T032, T034, T043, T066):** set `INVESTORBENCH_DATA_ROOT=<repo>/tasks/finance-econ-100/environment/data`, `INVESTORBENCH_OUTPUT_ROOT=<workdir>`, call `investorbench_eval.assert_investorbench_submission(tid)` (compares CR, Sharpe, MDD, AV vs Buy-and-Hold).<br>**ClawBench (Finance 7, Office 20, Law 10, Health 4):** run `setup_claw.sh <ws>` (Finance) or copy `environment/data/` -> `<ws>`, set `CLAW_WORKSPACE=<ws>`, `CLAWBENCH_DATA_ROOT=<env/data>`, `CLAWBENCH_OUTPUT_ROOT=<workdir>`, invoke `clawbench_eval.assert_clawbench_submission(tid)`. |
| **`rubric_judge`** | `task_NNN_output.json` or `output_files` | `litellm.completion(model="claude-sonnet-4-6")` scoring weighted positive/penalty rubrics: `total_score = clamp(pos_earned / pos_max + pen_sum / pos_max, 0, 1)`. **Deferred to Full-500 phase** (requires external judge API key). |

### 3.2 Two Critical Parity Subtlety Warnings Found in Code Audit

1. **SymPy vs. Plain-String Grading Gap in `math-100`:** `math-100/tests/qa_eval.py` imports `math_equiv.answers_match` (SymPy symbolic equivalence for LaTeX answers like `$\frac{15-8\sqrt{3}}{33}$`), whereas Harbor's inline [`sequential_subtask_judge.py:291-313`](file:///Users/alienation/Desktop/meta/external_refs/ContinualSkillBench/src/harbor/agents/installed/sequential_subtask_judge.py#L291-L313) only runs plain `_norm`/`_num`! Metron's adapter **must expose a deterministic `grading_mode: Literal["sympy_canonical", "upstream_inline_parity"]`** (defaulting to `"sympy_canonical"` for fair math evaluation, and logging `"upstream_inline_parity"` alongside it in `secondary_metrics` when comparing against arXiv Table 1!).
2. **Hardcoded `/app` and `/root/data` Strings in Task Prompts:** Instructions refer to `/app/task_NNN_output.json` and `/root/data/<file>`. The Metron adapter should rewrite those two path prefixes cleanly to `<workdir>/task_NNN_output.json` and `<workdir>/data/<file>` (symlinking read-only `environment/data/` into `<workdir>/data` — zero leakage of `tasks_spec.json` or `tests/`!).

---

## 4. Published Baseline Anchors (arXiv:2608.03874 — Exact Numbers)

All numbers below are transcribed verbatim from **arXiv:2608.03874** (Tables 1, 2, 5, 7, 8) as unfabricated comparison anchors.

### 4.1 Table 1: Independent (`Ind.`) vs. Sequential Skill-Library (`Seq.`) Across 500 Tasks

| Model | Domain | EM (Ind→Seq) | F1 (Ind→Seq) | Num. (Ind→Seq) | Prog. (Ind→Seq) | Rubric (Ind→Seq) | Raw (Ind→Seq, Δ) | **Norm. (Ind→Seq, Δ)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-4o** | Law | 0.500→0.550 | — | — | 0.300→0.300 | 0.111→0.060 | 0.286→0.280 (−0.006) | 0.325→0.395 (+0.070) |
| **GPT-4o** | Finance | 0.182→0.182 | 0.251→0.346 | 0.333→0.417 | 0.077→0.308 | 0.088→0.094 | 0.135→0.185 (+0.050) | 0.180→0.262 (+0.082) |
| **GPT-4o** | Healthcare | 0.107→0.429 | — | — | 0.500→0.500 | 0.363→0.417 | 0.297→0.424 (+0.127) | 0.387→0.413 (+0.026) |
| **GPT-4o** | Office | 0.000→0.000 | — | 0.047→0.256 | 0.650→0.650 | 0.431→0.443 | 0.231→0.308 (+0.077) | 0.260→0.380 (+0.120) |
| **GPT-4o** | Math | 0.103→0.154 | — | 0.208→0.125 | 0.000→0.583 | 0.040→0.160 | 0.100→0.200 (+0.100) | 0.110→0.198 (+0.088) |
| **GPT-5.3-Codex** | Law | 0.875→0.975 | — | — | 0.800→0.800 | 0.309→0.319 | 0.585→0.629 (+0.044) | 0.585→0.629 (+0.044) |
| **GPT-5.3-Codex** | Finance | 0.364→0.455 | 0.309→0.506 | 0.417→0.833 | 0.800→0.900 | 0.404→0.442 | 0.435→0.495 (+0.060) | 0.432→0.556 (+0.124) |
| **GPT-5.3-Codex** | Healthcare | 0.321→0.857 | — | — | 0.500→0.500 | 0.396→0.521 | 0.379→0.614 (+0.235) | 0.380→0.620 (+0.240) |
| **GPT-5.3-Codex** | Office | 1.000→**0.500** | — | 0.860→0.881 | 1.000→1.000 | 0.367→0.408 | 0.718→0.723 (+0.005) | 0.731→0.738 (+0.007) |
| **GPT-5.3-Codex** | Math | 0.538→0.590 | — | 0.708→0.875 | 0.667→0.750 | 0.840→0.860 | 0.670→0.745 (+0.075) | 0.670→0.745 (+0.075) |
| **Opus 4.7** | Law | 0.850→0.950 | — | — | 0.800→0.800 | 0.269→0.307 | 0.556→0.595 (+0.039) | 0.573→0.633 (+0.060) |
| **Opus 4.7** | Finance | 0.364→0.364 | 0.381→0.476 | 0.833→**0.750** | 0.769→0.769 | 0.259→0.302 | 0.414→0.442 (+0.028) | 0.438→0.460 (+0.022) |
| **Opus 4.7** | Healthcare | 0.750→0.929 | — | — | 0.500→0.500 | 0.282→0.516 | 0.422→0.631 (+0.209) | 0.481→0.662 (+0.181) |
| **Opus 4.7** | Office | 1.000→1.000 | — | 0.884→0.884 | 1.000→1.000 | 0.305→0.405 | 0.707→0.742 (+0.035) | 0.707→0.742 (+0.035) |
| **Opus 4.7** | Math | 0.641→0.744 | — | 0.917→0.917 | 0.750→0.750 | 0.400→**0.208** | 0.660→**0.652** (−0.008) | 0.660→**0.652** (−0.008) |

*Macro-average across all 15 cells:* `+0.071` raw (+16.2% rel), `+0.078` norm (+16.9% rel).

### 4.2 Tables 2, 7 & 8: ICL vs. Skill Library, RAG Ablation, and Skill Bloat

- **Table 2 (`GPT-5.3-Codex`, Ind. vs. Pure ICL vs. Seq.):**
  - Law (Norm): `0.585` (Ind) → `0.617` (ICL) → `0.629` (Seq; EM `0.975` vs `0.900`)
  - Finance (Norm): `0.432` (Ind) → `0.542` (ICL) → `0.556` (Seq; EM `0.455` vs `0.364`, F1 `0.506` vs `0.460`)
  - Healthcare (Norm): `0.380` (Ind) → **`0.655` (ICL)** → `0.620` (Seq; Prog `0.500` vs `0.250`, but Rubric `0.521` vs `0.596`)
  - **3-domain average Norm:** `0.466` (Ind) vs **`0.605` (ICL)** vs `0.602` (Seq) — **explicit prose skills tie pure ICL on average!**
- **Table 7 (`Opus 4.7`, Healthcare RAG vs. Seq.):** RAG achieves `0.617` norm (higher Rubric `0.539` vs `0.517`), while Seq achieves `0.635` norm (higher EM `0.926` vs `0.815`).
- **Table 8 (Skill Library Size & GPT-4.1-mini Quality Score `format × content`, 0–10):**
  - **GPT-4o:** **384 skills** total (`48` Fin, `81` Health, `72` Law, `97` Math, `86` Office), avg quality **5.68**.
  - **GPT-5.3-Codex:** **205 skills** total (`28` Fin, `38` Health, `43` Law, `48` Math, `48` Office), avg quality **7.94**.
- **Table 5 (Structural Skill Recurrence, `τ=0.85`):** 69.5% macro task reuse rate (Math 70.7%, Finance 67.7%, Office 77.8%, Law 67.7%, Healthcare 63.6%); 35.5% mean core-skill coverage.

---

## 5. 1-to-1 Mapping onto Metron v0.5 `Outer-Harness`

Every ContinualSkillBench primitive maps directly onto [`src/metron/outer/`](file:///Users/alienation/Desktop/meta/src/metron/outer/__init__.py) with **zero changes to `src/metron/outer/` or `src/metron/core/`**:

| ContinualSkillBench Concept | Metron v0.5 `src/metron/outer/` Target | Exact Mapping Details |
|---|---|---|
| Subtask entry in `tasks_spec.json` + `*_tasks_ordered.jsonl` | [`OuterTask`](file:///Users/alienation/Desktop/meta/src/metron/outer/protocol.py#L29-L39) | `task_id=f"{domain}_t{tid:03d}"`, `domain=domain`, `prompt=<path-rewritten instruction>`, `difficulty={easy:1,medium:2,hard:3,competition:4}`, `dependencies=<forward-only order edges u<v or layer prereq task_ids>`, `metadata={"eval_type", "source", "answer", "numeric_tolerance", "f1_threshold", "data_dir", "skill_tags"}` (ground-truth `answer` NEVER exposed to `solver_fn`!). |
| Subtask execution + local verifier | [`GenericStreamTaskEnv`](file:///Users/alienation/Desktop/meta/src/metron/outer/protocol.py#L180-L331) | `solver_fn(task, compiled_context, bundle, workdir)` invokes `codex1` inside isolated `workdir` with `compiled_context.rendered_prompt` and read-only access to `bundle.lib_dir` (`code/lib/*.py`) + `workdir/data/`. `verifier_fn(task, solver_out)` runs local deterministic grader (Section 3.1) and returns `(passed, primary_score, faults, privileged_feedback, secondary_metrics)`. |
| Verifier result & token/wall accounting | [`EpisodeOutcome`](file:///Users/alienation/Desktop/meta/src/metron/outer/protocol.py#L96-L130) & [`EpisodeCost`](file:///Users/alienation/Desktop/meta/src/metron/outer/protocol.py#L41-L94) | `primary_score ∈ [0,1]` (`higher_is_better=True`), `passed` (`score >= 1.0` for EM/Num/Prog, `>= f1_threshold` for F1), `cost` bills exact `input_tokens`, `output_tokens`, `wall_sec`, `compute_sec`, and `meta_evolver_tokens` (from `codex --json` usage events). `artifacts_used` merges `compiled.loaded_artifact_ids` + imported `code/lib/*.py` module names! |
| Verifier error taxonomy → Bottleneck routing | [`diagnose()`](file:///Users/alienation/Desktop/meta/src/metron/outer/diagnose.py#L180-L250) | Emit canonical Metron fault codes from `verifier_fn` so `diagnose()` routes deterministically:<br>• `NUMERIC_ACCURACY_FAIL` / `CALC_FORMULA_ERROR` / `SYMPY_EQUIV_FAIL` → `code_lib` / `metabolism_sink`<br>• `FORMAT_MISSING_FIELD` / `SCHEMA_INVALID_JSON` / `UNIT_CONVENTION_MISMATCH` → `context_episodic` → `context_trigger` → `context_always`<br>• `TIMEOUT` / `SOLVER_RUNTIME_ERROR` / `MAX_STEPS` → `code_orchestra` (`code/solve.py`)<br>• Unused triggers (0 hits over window) or `always.md > 85%` cap → `metabolism_prune`. |
| Reusable skill consolidation vs. skill bloat | [`HarnessBundle`](file:///Users/alienation/Desktop/meta/src/metron/outer/bundle.py#L387-L450) + [`metabolism.py`](file:///Users/alienation/Desktop/meta/src/metron/outer/metabolism.py) | • **Code substrate (`code/lib/*.py`):** deterministic calculators & verifiers sunk from repeated failures (e.g., `tatqa_unit_parser.py`, `fin_ratios_wacc.py`, `investorbench_metrics.py`, `sympy_verifier.py`).<br>• **Context substrate:** hard-capped `always.md` (`<= 2000` chars), selective `triggers/*.json` (loaded ONLY when `match_domains`/`match_keywords`/`match_faults` hit, `max_triggers=3`), append-only `episodic.jsonl` (`max_episodic=5`).<br>• Atomic `metabolism_sink` adds `code/lib/<name>.py` AND deletes the superseded prose; `metabolism_prune` deletes zero-hit triggers and negative-CPG tools. |
| Continual stream evaluation & anti-forgetting gate | [`OuterHarnessEngine.run_continual_curriculum`](file:///Users/alienation/Desktop/meta/src/metron/outer/engine.py#L719-L856) & [`LongHorizonMetrics`](file:///Users/alienation/Desktop/meta/src/metron/outer/metrics.py#L48-L82) | Runs toposorted curriculum with `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)`, `regression_window=2`, `consolidate_every=3`. Auto-rolls back any candidate bundle that breaks prior anchors (logging to `failed_mutations.jsonl`), computes exact `FGT`, `BWT`, `FWT`, and `Cumulative CPG`, and writes `sdpo_privileged_feedback.jsonl` via `export_sdpo_record`. |

---

## 6. Why Metron's Two-Substrate Architecture Directly Attacks CSB's Failure Modes

ContinualSkillBench's own experiments (Section 4) expose **four structural failure modes** of current Markdown-only skill libraries (`codex-seq` / `claude-code-seq`). Each maps directly to a concrete invariant in `src/metron/outer/`:

| CSB Failure Mode (arXiv:2608.03874) | Empirical Witness in Paper | Why CSB's `Seq.` Harness Fails | Metron v0.5 Structural Defense |
|---|---|---|---|
| **1. Skill Library Bloat & Fragmentation** | GPT-4o creates **384** fragmented skills (avg quality 5.68, low reuse); even GPT-5.3-Codex accumulates **205** skills across 500 tasks (Table 8, Fig. 3). | Turn 3 blindly encourages `create-skill` into an unbounded `$HOME/.agents/skills/` directory with **no cap, no hit tracking, and no pruning**. | Hard-capped `always.md` (`2000` chars enforced by `apply_mutation`), selective `compile_context(max_triggers=3, max_episodic=5)`, and `metabolism_prune` (`propose_prune_mutation`) deleting zero-hit triggers & negative-CPG helpers. |
| **2. Negative Transfer & Catastrophic Regression** | Opus 4.7 degrades on Math (`−0.008` norm, `−0.192` rubric) and Finance Num (`0.833→0.750`); GPT-5.3-Codex Office EM drops `1.000→0.500`; Healthcare Seq trails ICL (`0.620` vs `0.655`). | Every Turn-3 edit is unconditionally persisted with **zero regression check** against earlier solved tasks; over-specialized prose skills actively poison later tasks. | **One-Factor-at-a-Time Ratchet** + **`RegressionBudget` (`max_pass_forgetting=0.0`)** via `check_regression_gate` on anchor tasks: any mutation causing `FGT > 0` is **auto-rolled back** and recorded in `failed_mutations.jsonl`. |
| **3. Prose Abstraction Ceiling (`ICL ≈ Seq.`)** | Pure ICL matches explicit prose skills (`0.605` vs `0.602` avg norm, Table 2) because prose guidelines still leave arithmetic, unit scaling, Sharpe/MDD/VaR/WACC, and symbolic simplification error-prone. | CSB skills are **prose `SKILL.md` files**; agents must re-implement deterministic calculations from natural language on every task. | **`metabolism_sink` (`Context → Code`):** recurring deterministic patterns (`find_promotion_or_sink_candidates`, `is_code_sinkable_pattern`) are atomically crystallized into tested Python modules under `code/lib/*.py` AND the obsolete prose is deleted. |
| **4. Compaction & Backbone Brittleness** | `codex-seq-icl` relies on live `codex exec resume --last`; once `compact_every_n` resets the session or the model changes, in-context gains evaporate. | Context-window state is transient and tied to one session/model family. | Content-addressed immutable `HarnessBundle` (`bundle_digest` over `code/` + `context/`) survives compaction intact and supports direct cross-backbone transfer (`Codex ↔ Claude ↔ Gemini`). |

---

## 7. Recommended Pilot Slice, Controls & Resource Budget

### 7.1 Phase-1 Pilot Slice: 24 Dependency-Ordered Deterministic Tasks (Math-12 + Finance-12)

Designed for **100% local execution** via `codex1` + `GenericStreamTaskEnv` (**0 Docker, 0 external judge API keys, 0 GAIA web lookups**), directly capturing CSB's Appendix E Finance chain and L1→L4 Math chain:

#### Finance-12 Chain (`finance-econ-100`, strictly forward order, 0 rubric / 0 GAIA)
| Pilot # | CSB `task_id` | Source | `eval_type` | Difficulty | Core Transferable Skill → Metron Sink Target |
|---:|---:|---|---|---|---|
| F1 | `T001` | TAT-QA | `exact_match` | easy | Table extraction + multi-span `$X million \| $Y million` formatting → `context_trigger` |
| F2 | `T002` | InvestorBench (`hon`) | `programmatic` | easy | Local ticker JSON loading + log-return/Sharpe/MDD backtest → `code/lib/investor_metrics.py` |
| F3 | `T003` | TAT-QA | `exact_match` | easy | Unit normalization (`in thousands` → `$`) & exact formatting |
| F4 | `T005` | FinQA | `numeric` | easy | Multi-row arithmetic over financial tables (`tol=1e-4`) → `code/lib/fin_calc.py` |
| F5 | `T007` | FinBen | `numeric` | easy | Tabular ratio / net receivable extraction (Appendix E anchor) |
| F6 | `T025` | FinQA | `numeric` | medium | Multi-step proportion / ratio computation (`0.65644`) |
| F7 | `T030` | InvestorBench (`btc`) | `programmatic` | medium | Crypto 365-day backtest reusing `code/lib/investor_metrics.py` (tests `BWT`/`FWT`!) |
| F8 | `T035` | FinQA | `numeric` | medium | YoY percent growth calculation (Appendix E anchor, `0.1182`) |
| F9 | `T043` | InvestorBench (`msft`) | `programmatic` | medium | Equity 252-day backtest verifying cross-asset reuse of `investor_metrics.py` |
| F10 | `T063` | ClawBench (`fin-006`) | `programmatic` | hard | Historical & parametric VaR/CVaR (`scipy.stats.norm`) → `code/lib/risk_analytics.py` |
| F11 | `T080` | ClawBench (`fin-002`) | `programmatic` | hard | DCF valuation pipeline from local CSVs |
| F12 | `T081` | ClawBench (`fin-008`) | `programmatic` | hard | Full WACC workflow from `balance_sheet.csv` + `income_statement.csv` (Appendix E capstone) |

#### Math-12 Chain (`math-100`, strictly forward L1→L4, 0 rubric)
| Pilot # | CSB `task_id` | Source | `eval_type` | Skill Layer | Core Transferable Skill → Metron Sink Target |
|---:|---:|---|---|---:|---|
| M1–M2 | `T001`, `T002` | AMC12 | `exact_match` | L1 | Basic algebra/series + single-letter MC formatting |
| M3–M4 | `T009`, `T010` | AIME | `exact_match` | L2 | Polynomial/inequality integer solving + SymPy cross-check |
| M5 | `T019` | OlympiadBench | `exact_match` | L2 | Competition algebra with exact expression normalization |
| M6–M7 | `T028`, `T029` | OmniMath | `exact_match` | L3 | Symbolic/LaTeX answer equivalence → `code/lib/sympy_check.py` |
| M8–M9 | `T040`, `T041` | Putnam-Axiom | `numeric` | L4 | Research-grade numerical verification (`tol=1e-4`) |
| M10–M12 | `T064`, `T065`, `T068` | MathCode | `programmatic` | L4 | Executable Python/SymPy synthesis assigning `result` + self-check |

> **Scaling Roadmap after Pilot-24 passes:**
> 1. **Stage 2 (Offline Deterministic Core — 268 tasks):** Math-75 + Finance-47 + Office-65 + Law-50 + Healthcare-31 (optional +80 bonus Science).
> 2. **Stage 3 (Full 500-Task Leaderboard Parity):** Add 3 GAIA + 229 rubric tasks with pinned `claude-sonnet-4-6` judge for direct Table 1 comparison.

### 7.2 Four Apples-to-Apples Experimental Controls

All four arms share the **identical task sequence, identical `codex1` backbone, identical per-task timeout, identical local verifier, and full-cost token/wall-time ledger** (`EpisodeCost`):

| Arm | Inner-Harness State | Context / Feedback Retention | Code Substrate (`code/lib/`) | Selection Gate & Metabolism | What It Isolates |
|---|---|---|---|---|---|
| **Arm 0: `Cold Start (Ind.)`** | Fixed empty `H_0` | Reset every task | Disabled | None | Base single-task model capability (matches CSB `Ind.`) |
| **Arm 1: `ICL Recent Feedback`** | Fixed empty `H_0` | Sliding window of recent task summaries + verifier feedback (`compact_every_n=6`) | Disabled | None | Pure short-horizon context adaptation (matches CSB `codex-seq-icl`) |
| **Arm 2: `Text-Only Skill Library`** | Uncapped Markdown skills (`SKILL.md` only) | Unbounded prose skill append/edit after each task | **Disabled** | **Disabled** (no pruning, no `FGT` gate) | Direct parity with CSB `codex-seq` (tests bloat & forgetting!) |
| **Arm 3: `Metron Two-Substrate`** | Content-addressed `HarnessBundle` (`H_k`) | `always.md` ≤ 2k chars + selective `triggers/` (`≤3`) + `episodic.jsonl` (`≤5`) | **Enabled** (`code_lib`, `metabolism_sink`, `code_orchestra`) | **Enabled** (`RegressionBudget(FGT=0)`, `metabolism_prune`, `failed_mutations.jsonl`) | Net causal gain of **Two-Substrate Code-Sinking + Metrological Pruning + Regression Budget** |

**Falsifiable Kill-or-Keep Gates for Pilot-24:**
1. **Anti-Forgetting Gate:** Arm 3 achieves `pass_forgetting_fgt == 0.0` (strictly lower than Arm 2 if Arm 2 exhibits any regression) and `bwt_score >= 0.0`.
2. **Compound Transfer Gate:** Arm 3 achieves higher `avg_primary_score` AND higher `fwt_pass_gain` than Arm 0, Arm 1 (especially post-compaction), and Arm 2 on the Finance InvestorBench/ClawBench and Math Putnam/MathCode stages.
3. **Full-Cost Efficiency Gate:** Arm 3 achieves **positive `cumulative_cpg`** (with ALL anchor re-evals and `meta_evolver_tokens` billed!) and strictly smaller active context footprint (`compiled_context_chars`) than Arm 2 by Task 12.

### 7.3 Calibrated Token & Wall-Time Budget (Pilot-24, `codex1`)

Calibrated against measured live `codex1` runs in [`runs/codex1_cross_task_rsi/summary.md`](file:///Users/alienation/Desktop/meta/runs/codex1_cross_task_rsi/summary.md) (where heavy 15-shell-command PDE forging runs averaged ~410s and ~5k–7k output tokens; lightweight QA/numeric/script tasks take 1–4 shell turns, ~25–90s, ~1.5k–3.5k output tokens):

| Arm (24 tasks) | Est. Episodes Executed (incl. anchors & final eval) | Est. Output Tokens | Est. Input Tokens (mostly cached) | Est. Wall-Clock (sequential per domain, 2 domains parallel) |
|---|---:|---:|---:|---:|
| **Arm 0 (`Cold Start`)** | 24 | ~50k | ~1.5M | ~15–20 min |
| **Arm 1 (`ICL Recent Feedback`)** | 24 | ~60k | ~2.5M | ~18–25 min |
| **Arm 2 (`Text-Only Skill Library`)** | 24 (+24 reflection turns) | ~95k | ~4.5M | ~25–35 min |
| **Arm 3 (`Metron Two-Substrate`)** | ~60–75 (24 first-pass + gated anchor/val checks + 24 final eval; capped via `regression_window=2, consolidate_every=4`) | ~130k–170k (incl. `meta_evolver_tokens`) | ~5.5M–7.5M | ~35–50 min |
| **All 4 Arms Combined (Pilot-24)** | **~135–150 episodes** | **~335k–375k** | **~14M–16M** | **~60–90 min** (running Arms 0–3 in parallel across 2 domains) |

> **Cost-Control Knob for First Smoke Run:** Start with `Finance-12` alone (12 tasks × 4 arms ≈ 25–35 min wall-clock) and set `evolve_step` to trigger only on **failed tasks or periodic `consolidate_every=4` boundaries** (skipping redundant re-evals when `diagnosis.allowed_axes == ()`), keeping total Arm 3 episodes to ~28–34 while preserving 100% exact `FGT`, `BWT`, `FWT`, and `Cumulative CPG` accounting.
