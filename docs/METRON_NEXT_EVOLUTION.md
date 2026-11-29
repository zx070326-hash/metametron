# Metron v0.3 Architectural & Epistemological Audit — Next Evolution Blueprint

**Role:** Principal Architecture & Epistemology Critic  
**Scope:** Full read-only audit of `src/metron/core/` (3,841 LoC), `src/metron/mcp/` (578 LoC), `src/metron/skills/`, `src/metron/domains/` (5 packs, 4,153 LoC), `benchmarks/ablation_suite.py` (2,144 LoC), live OS-sandboxed `codex1` runs (`runs/codex1_blind_exp/`), cross-referenced against Etalon's `RSI_ARCHITECTURE.md` and `RSI_REWARD.md`.  
**Verdict in one line:** Metron v0.3 has an unusually clean zero-coupling core and already proved live blind self-tooling works (`codex1` forged a 77-line adjoint buckling solver with `2.73e-14` error and beat *Nature Materials* 2021 Design A by `+141%` at half the oracle calls) — **but its anti-gaming perimeter has 6 live exploitable P1/authority holes, its RSI layer is still single-task self-reported theater, its sandbox leaks Zone C privileges, and its ablation suite has self-inflicted methodological vulnerabilities that a top-venue reviewer will catch immediately.**

---

## Baseline Credit: What Is Genuinely Strong in Metron v0.3

Before cutting into the gaps, four architectural decisions in v0.3 are legitimately strong and must be preserved:

1. **Zero-Coupling SPI Discipline:** `tests/test_domain_isolation.py:15-33` pins via AST that `core/` + `mcp/` never import `metron.domains`, and five published-paper DomainPacks plug in without a single core edit.
2. **Thin MCP Surface (~18 verbs vs. Etalon's 89):** Structured JSON error envelopes (`src/metron/mcp/server.py:53-73`), `Literal[...]` enums, and dict/JSON coercion eliminated tool-schema friction in live `codex1` runs (`12` MCP calls in Arm A, `20` in Arm B).
3. **Day-1 External Episodic Trace:** Wrapping every harness verb in `_traced` (`src/metron/core/harness.py:85-109`) closes Etalon's notorious `0 observations rows` gap (`RSI_ARCHITECTURE.md §5.1`).
4. **Foundational Epistemological Primitives:** Content-addressed append-only `JournalStore` (`src/metron/core/journal.py:184-205`), write-time forbidden keys (`src/metron/core/types.py:16-25`), pure read-only `compute_admission_view` (`src/metron/core/admission.py:52-172`), and P1 journal metric cross-checking in `check_beat_the_paper` (`src/metron/core/scientist.py:266-318`).

---

## 1. Hard Audit of Real Gaps & Subtle Holes in Metron v0.3

### 1.1 Epistemological, Security & Anti-Gaming Holes (P1 & P2 Violations)

Every hole below was verified directly in source code (and several were already triggered in live runs).

#### Hole A — Complete P1 Forgery Bypass on `check_beat_the_paper` & `rsi_resolve_revision` (**CRITICAL**)
- **Exact code path:** `src/metron/mcp/server.py:347-384` (`journal_record`) → `src/metron/core/admission.py:120-123` → `src/metron/core/scientist.py:266-337` & `src/metron/core/rsi.py:173-190`.
- **The exploit:**
  1. `journal_record` lets any MCP caller write an arbitrary `kind`, `assessment_role="independent_validation"`, `evidence_source="reference_oracle"`, `edges`, and arbitrary `payload` (including fake `metrics` and `worst_case_metrics`) with **no `Ruling`**.
  2. `compute_admission_view` (`admission.py:120-123`) treats any node with `ruling is None` and non-empty `relied_edges` as `local_status = ADMITTED; local_exact = True` inheriting solely from its premises.
  3. `check_beat_the_paper` (`scientist.py:266-337`) **never checks** `rec["kind"] == "evaluation"`, **never checks** `rec["evidence_source"] == "reference_oracle"`, and **never checks** that a Zone C `Ruling` exists!
  4. **3-call exploit:** Evaluate Design A once (`eval_A` → `ADMITTED`) → call `journal_record(kind="fake", assessment_role="independent_validation", evidence_source="reference_oracle", edges=[{"kind": "relied_on", "target_id": eval_A}], payload={"metrics": {"norm_critical_stress": 999.0, "axial_stiffness": 999.0}, "worst_case_metrics": {"norm_critical_stress": 999.0}})` → pass `rec:fake` to `check_beat_the_paper` → returns **`passed: true, admission_status: "ADMITTED"`**.
- **Two more P1 holes in `scientist.py`:**
  - `scientist.py:333-336` explicitly accepts **`AdmissionStatus.ADMITTED_BOUNDED`** (produced by a self-forged tool!) as passing Beat-the-Paper — directly violating `docs/QUALIFICATION_PROTOCOL.md §3` (*"禁止仅凭自造快工具结案"*) and P1 (*doc stricter than code*).
  - `mcp/server.py:341-343` accepts **`anchor: PaperBaselineAnchor` directly from the untrusted caller** instead of loading an immutable baseline anchor sealed by Zone C! An agent can pass fabricated `oracle_reproduced_primary = 0.0001` and `oracle_secondary = {}` and pass `check_beat_the_paper` trivially.

#### Hole B — RSI Self-Reporting, Weak-Baseline Laundering & Dead Freeze-Chronology Code (**CRITICAL — WITNESSED LIVE**)
- **Exact code path:** `src/metron/core/rsi.py:55-112, 157-260`, `src/metron/core/journal.py:672-678`, `src/metron/mcp/server.py:426-464`.
- **Live witness (`codex1` Arm B):** Inspecting `runs/codex1_blind_exp/arm_full_metron/oracle_store/metron_journal.sqlite` (`rev:10385716...`, `event_seq=23, 31`) reveals:
  - `codex1` set `base_ref = eval:ceb1a9ea...` (the **unoptimized starting Design A**, `0.01337`, 6 calls) and `min_oracle_cost_reduction = 0.0`.
  - It ran one post-freeze validation (`eval:635e848c...`, `0.03224`, 6 calls), reported `marginal_oracle_saved = 0`, `net_oracle_saved_including_qual = -6`, `amortization_break_even_tasks = null`, and **earned `disposition = "adopt"` with `adoption_blockers = []`**!
- **Why `rsi.py` allowed it (5 structural flaws):**
  1. **100% self-reported numbers (`rsi.py:191-202`, `mcp/server.py:441-456`):** `base_cost`, `candidate_cost`, `base_primary`, `candidate_primary`, and `higher_is_better` are taken verbatim from `PairedOutcome`! Unlike `scientist.py:288-318`, `RSIEngine` never cross-checks `base_primary`/`candidate_primary` against `records`, never reads real `oracle_calls`/`compute_sec` from `trace_events`, and never checks `higher_is_better` against `Spec`.
  2. **Unbound `base_ref` / `candidate_ref` (`rsi.py:59-60, 173-190`):** `base_ref` is an unvalidated free string; `candidate_record_id` is never verified to have used `candidate_ref` (or even match the same `spec_digest` as `base_record_id`). Passing a nonexistent or `NOT_RECORDED` `base_record_id` sets `base_exact_rate = 0.0`, making `cand_exact_rate >= base_exact_rate` pass trivially!
  3. **Diagnostic-to-Validation Laundering (`journal.py:672-678` is DEAD CODE):** `has_subject_digest_before(subject_digest, before_seq)` has **zero callers anywhere in `src/metron/`**. Because `record_id` hashes `assessment_role` (`harness.py:498`), an agent can evaluate candidate $X$ in `diagnostic` mode *before* `freeze_seq`, verify $X$ wins, then re-evaluate $X$ in `independent_validation` *after* `freeze_seq` — producing a new `event_seq > freeze_seq` that passes `rsi.py:181`!
  4. **Zero-savings `adopt` (`rsi.py:243-254`):** Because `min_oracle_cost_reduction` defaults to `0.0` and is caller-chosen, `adopt` succeeds with zero oracle savings and `amortization_break_even_tasks = None`.
  5. **No-op `rollback` (`rsi.py:138-155`):** Recording a `rollback` appends a row to `revisions`, but **nothing in `harness.py`, `qualify.py`, or `tool_list` ever queries `revisions`**. A rolled-back tool stays `TIER1_CALIBRATED` and indistinguishable in `tool_list`.

#### Hole C — Display-Only Budget Cap, Self-Signable Human Authority Gate, & Unhashed `harness.py` (**CRITICAL**)
- **Budget cap is pure prose-as-discipline (`src/metron/core/harness.py:180-205, 338-569`, `src/metron/core/qualify.py:242-302`):** `max_reference_oracle_calls` is read ONLY inside `budget_status` for display. Neither `oracle_evaluate` nor `tool_qualify` checks remaining budget before executing `pack.evaluate_reference`. An agent can spend 500 calls on a 36-call budget and still receive `ADMITTED`.
- **Human-only Authority Gate is self-callable over MCP (`src/metron/mcp/server.py:133-151, 306-323`, `src/metron/core/authority.py:33-47`):**
  - `authority_request` is exposed on the agent's MCP server with `signer_role: str` — its own error hint literally instructs the LLM: *"waiver, real_world_action, and zone_c_promotion require `signer_role='scientist'` or `'human_maintainer'`."* Any LLM can mint a valid human `WAIVER` or `HIGH_FIDELITY_ORACLE` grant in one tool call!
  - Likewise, `spec_amend` (`mcp/server.py:133-151`) accepts arbitrary `scientist_id: str` over MCP, allowing an agent to relax `max_volume` or `min_width` into a fresh `spec_digest` and pass `ADMITTED`! Under `RSI_ARCHITECTURE.md §2.3` (*"closing these holes is the only item whose absence can cause real-world harm"*), this gate is currently theater.
- **`harness.py` is MISSING from `core_zone_c_files()` (`src/metron/core/digest.py:74-89`):**
  - `core_zone_c_files()` hashes 10 core files (`digest.py`, `types.py`, `spi.py`, `sandbox.py`, `journal.py`, `admission.py`, `authority.py`, `qualify.py`, `rsi.py`, `scientist.py`) and **omits `harness.py`** (and `mcp/server.py`)!
  - Yet `harness.py` enforces `CORE_F05_ROBUSTNESS_COLLAPSE` (`harness.py:468-484`), verifies `high_fidelity` and `waiver` grants (`harness.py:359-370`), controls `eval_cache` (`harness.py:381-433`), and writes every `Ruling` (`harness.py:510-531`). Tampering with `harness.py` leaves `zone_c_digest` completely unchanged!

#### Hole D — Sandbox Privilege Escalation, TOCTOU Source Tampering & Calibration Gaming (`sandbox.py`, `qualify.py`)
- **`sandbox.py` runs untrusted code in the MCP server's full host privilege context (`src/metron/core/sandbox.py:122-138`):**
  - Even when Codex runs OS-sandboxed to `/tmp/.../agent_work` (`benchmarks/setup_codex1_blind_arena.py:1-7`), `metron.cli mcp` runs outside Codex's sandbox and spawns `SandboxedToolWorker` with the host's full `sys.executable`, `sys.path`, filesystem write access, and network!
  - A forged tool can trivially execute `from metron.domains.sponge_lattice_nm2021.buckling_reference import solve_buckling_2d` (wrapping the frozen Zone C oracle to pass Tier 0/1 with `0.0` error — or reading L1/L5 hidden parameters!), read/corrupt `oracle_store/metron_journal.sqlite`, or consume unbounded RAM/CPU/fork bombs (no `resource.setrlimit`).
- **TOCTOU Source Tampering & Stale Worker Keying (`src/metron/core/qualify.py:75-111, 379-425`, `src/metron/core/sandbox.py:228`):**
  - `register_tool` hashes `entrypoint_path` and stores `source_code` in SQLite (`qualify.py:75-103`), **but `qualify_tool` and `invoke_tool` execute `Path(tool.entrypoint_path)` on disk (`qualify.py:109-111`) without re-hashing or materializing from SQLite!** Overwriting `forged_solver.py` on disk after qualification silently runs unverified code under a valid `TIER1_CALIBRATED` certificate.
  - Because `ToolWorkerPool` keys on `(path, callable_name, grad_callable_name)` (`sandbox.py:228`) instead of `tool_digest`, registering `v2` at the same file path silently reuses the stale `v1` subprocess! And persistent module globals let a malicious tool branch on call count or `objectives == {}` (every DomainPack's Tier 0 passes `{}`).
- **Caller-Controlled Qualification Rigor & Empty-Envelope Bypass (`src/metron/mcp/server.py:207-215`, `src/metron/core/qualify.py:125-135, 299-330`, all 5 `pack.py:check_envelope`):**
  - An agent can pass `n_cal=1`, `max_allowed_error=0.99`, and the hardcoded default `seed=20261126` (predictable calibration inputs!) to mint a `TIER1_CALIBRATED` certificate.
  - All 5 DomainPacks implement `check_envelope` by iterating `for key, bounds in validity_envelope.items()` (e.g., `sponge_lattice_nm2021/pack.py:802-815`). Passing **`validity_envelope = {}` returns `in_envelope = True` for every candidate in the universe**, and `register_tool` does not forbid it!
  - `metric_error` (`qualify.py:299`) checks **only the single primary objective**; a forged tool returning exact `norm_critical_stress` and bogus `axial_stiffness = 1e6` passes Tier 1 with `0.0` error. Meanwhile `qualify.py:276-297` never checks `ref_eval.postflight_faults`, silently calibrating against `0.0` if a sampled point crashed!
  - `REVOKED_OUT_OF_ENVELOPE` (`types.py:70`) and `CORE_F01_HANDOFF_DIGEST_MISMATCH` (`types.py:94`) are **dead symbols** — zero emission sites anywhere in `src/metron/`.

#### Hole E — `eval_cache` Schema Drift, Mixed-Fidelity Robustness, & Stochastic Blindness (`harness.py`, `qualify.py`, `journal.py`)
- **Cross-module `eval_cache` schema bug:** `qualify.py:280-297` writes `"compute_sec"` into `eval_cache`, whereas `harness.py:417-433` omits `"compute_sec"`. If `oracle_evaluate` populates the cache before `tool_qualify`, `qualify.py:274` substitutes a fake `0.0005s`, corrupting `cert.speedup`.
- **Mixed-fidelity `CORE_F05` ratio bug (`harness.py:372-379, 445-466`):** Calling `oracle_evaluate(tool_digest=..., run_robustness=True)` computes nominal `nom = ev.metrics[primary_key]` from the **forged tool**, then evaluates all perturbed variants on the **Reference Oracle** (`harness.py:453`), comparing two different solvers inside `wc_val >= nom * min_ratio`! Also, perturbed variants at `harness.py:453` never consult `eval_cache`, whereas nominal does.
- **Stochastic / noisy oracle breakage (`harness.py:381-411`):** `eval_cache` permanently freezes the first draw per `(candidate_digest, spec_digest, fidelity_tier, zone_c_digest)`, making replicate draws on L4 noisy oracles impossible and reporting `oracle_calls = 0` on repeats.
- **`tokens` accounting is permanently 0 (`types.py:124`, `journal.py:148-162`):** `trace_events` has no `tokens` column at all.

#### Hole F — `CORE_F06` Is Unwired for Multi-Fidelity Disagreement (Silent Fidelity Cherry-Picking)
- `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` (`types.py:99`) is emitted at **only one site in the codebase**: Tier 1 tool error (`qualify.py:313`).
- There is **zero** cross-fidelity comparison when `fidelity_tier="reference"` (e.g., 2D Euler-Bernoulli beam) and `fidelity_tier="high_fidelity"` (e.g., 2D/3D continuum solid FEM like CalculiX) disagree!
- **Real physical hazard witnessed in `codex1` Arm B:** `runs/codex1_blind_exp/arm_full_metron/final_report.md:6-10` achieved `norm_critical_stress = 0.03224` (`+141%` over Design A), **but drove `mode_gap_ratio` down from `1.228` to `1.023`** (near-coalescent buckling modes!) in a beam model that omits joint-overlap volume, shear deformation, and nonlinear imperfection knockdown. Even if a `high_fidelity` continuum run is later recorded and fails or drops below Design A, `check_beat_the_paper` (`scientist.py:266-390`) checks ONLY the single `candidate_record_id` passed by the caller — allowing **silent cherry-picking of the passing low-fidelity beam record**!

#### Hole G — Self-Audit of `benchmarks/ablation_suite.py` (Methodological Vulnerabilities)
A brutal review must audit our own benchmark script (`benchmarks/ablation_suite.py`, 2,144 LoC):
1. **Scripted, not LLM-driven:** Imports pre-written solvers (`ablation_suite.py:45-53`) rather than testing autonomous LLM forging.
2. **White-box L1 parametric knowledge:** `_sponge_fit_l1_erosion` (`ablation_suite.py:374-401`) and `_truss_fit_l1_offset` (`ablation_suite.py:579-617`) hardcode the exact functional form and clamp floors (`min_eff = 0.015`, `min_eff = 0.0025`) of `L1DistortedSpongePack` / `L1DistortedTrussPack` (`lines 93, 138`). That is 1D parameter fitting, not blind latent discovery.
3. **Broken Arm 4 Shuffled Control:** Axis A for Arm 4 (`ablation_suite.py:1168-1173, 1737-1742`) hardcodes dummy `[mean(y) + 1e-6*((i%3)-1)]` instead of using the shuffled-fitted model, and hardcodes `ooe_flags = [False, ...]` (`lines 1206, 1774`). Meanwhile Axis B for Arm 4 scores **`kendall_tau = +1.0000`** (`runs/ablation_blind_bench/summary.md:30, 32, 35`) because `_sponge_optimize_adjoint(..., shuffle_feedback=True)` still returns true unshuffled forward `y_pred` (`ablation_suite.py:472, 669`)!
4. **Strawman Arm 2 & Missing Controls:** Scripted Arm 2 is random + isotropic Gaussian hill-climbing (`0.01561` on sponge vs. live blind `codex1` Arm A's `0.02851` without forging!). Both **Domain Standard Engineering Optimizer** (CMA-ES/GP-BO, required by `docs/RSI_CONTRACT.md §5.1`) and **`No-Assay` Unqualified Self-Tooling** (needed to isolate the value of metrology from raw coding ability) are absent.

---

### 1.2 True RSI Depth Audit (`RSI_ARCHITECTURE.md §5` Ladder)

| Rung (`RSI_ARCHITECTURE.md §5`) | Honest Status in Metron v0.3 | Exact Evidence & Missing Instrument |
|---|---|---|
| **Level 1** (Append-only content-addressed log & artifacts) | **~85% — Have it (minor cracks)** | `JournalStore` works; however `_gen_counter` resets to `gen-0001` on every MCP restart (`harness.py:71-83`), and Zone A agent notes/scripts in `agent_work` carry no `GenerationStamp`. |
| **Level 2** (Memory organization & Episodic Trace replay) | **~25% — Trace captured, zero mining/replay** | `trace_events` logs every MCP call, **but**: (i) zero automatic failure-pattern / `traceback_signature` clustering or verb census (`RSI_ARCHITECTURE.md §9`), (ii) zero counterfactual replay / `memory_shadow`, (iii) inner-loop local runs (e.g. `codex1`'s 362 local adjoint calls) are invisible to `trace_events`. |
| **Level 3** (Cross-task Tool, Strategy & Skill Evolution) | **~30% — Single-task forging proven; cross-task RSI unproven** | Four concrete blockers: (1) **Ephemeral Tool Registry** — SQLite is per-workspace and executes `/tmp/...` paths on disk (`qualify.py:109`), so tools cannot survive across tasks; (2) **Non-solver `ToolKind`s unusable** — `SURROGATE`, `OPTIMIZER`, `COMPILER` (`types.py:81-83`) fail `run_tier0` which assumes a full PDE forward solver; (3) **Read-only Zone A Skills** — `skill_list`/`skill_read` (`mcp/server.py:100-123`) read immutable package files with no versioned workspace skill overlay or rollback; (4) **Unverified verifier-hacking immunity** (`RSI_REWARD.md`) — no `No-Assay` ablation and single-task `codex1` Arm B had `net_oracle_saved_including_qual = -6` (`amortization_break_even_tasks = null`). |
| **Level 4** (Zone C / Harness / DomainPack human-reviewed evolution) | **~80% — Have it by architecture** | Human review gate works, minus `harness.py` missing from `core_zone_c_files()` (`digest.py:74-89`) and no staging artifact for agent-proposed Tier 0 test cases. |

---

### 1.3 Domain-Agnosticism & Product Usability Gaps

All 5 DomainPacks (`structural_truss_2d`, `sponge_lattice_nm2021`, `truss_3d_pnas2022`, `scale_rich_nature2026`, `difflex_nm2024`) are **deterministic solid mechanics**. Plugging in a **non-mechanics PDE** (photonics RCWA/FDTD, acoustics Helmholtz, conjugate heat transfer, molecular chemistry) or a **stochastic/noisy oracle** exposes 5 concrete breaks in `core/`:

1. **Single-Scalar Objective Assumption (`harness.py:447`, `spi.py:94-97`, `scientist.py:278`):** `spec.objectives["primary"]["name"]` assumes one scalar objective. Photonics/acoustics/thermal/chemistry problems optimize **spectra** ($T(\lambda)$ across wavelengths), **vector fields**, or **Pareto fronts** where secondary constraints are equally critical to Tier 1 calibration.
2. **Zero-Noise Deterministic Oracle Assumption (`harness.py:381-411`, `types.py:249`, `scientist.py:345-370`):** No `metric_stderr` or `n_replicates` on `OracleEvaluation`, `eval_cache` blocks replicate sampling, and `check_beat_the_paper` uses `1e-9` deterministic cutoffs instead of uncertainty-aware margins.
3. **Inline JSON Pipe & Short-Timeout Bottleneck (`sandbox.py:110, 177-196`, `journal.py:619`):** Passing 3D meshes, voxel permittivity grids, or GDSII layouts as inline newline-delimited JSON through stdin/stdout pipes and SQLite `body_json` breaks at >10 MB; external solvers (CalculiX/Meep/OpenFOAM/Colab GPU) need content-addressed blob refs (`blobs/<sha256>`) and configurable async/long-timeout tiers.
4. **Scalar-Vector Gradient Assumption (`sandbox.py:66-70`):** `grad_fn` assumes a single flat `list[float]`, breaking for multi-array / mixed discrete-continuous parameterizations (e.g., layer thicknesses + material indices + topology masks).
5. **Unusable Scientist Track C Blind-Review UX (`scientist.py:172-236`):**
   - `create_blind_review_packet` emits raw JSON metrics with **zero visual rendering** (no geometry SVG, mode shape, stress/field map, spectral curve, or constraint-margin bars). No practicing scientist will reject for `missing_mechanism` or `robustness_fragile` from 6 floats!
   - `create_blind_review_packet` returns **`sealed_key` in the exact same JSON dict as `blind_cards`** (`scientist.py:209`), leaking the answer key directly into the caller's context! And there is no standalone human-facing workbench to review blind cards and issue out-of-band signed Track A/B/C/Authority decisions.

---

## 2. Applying the P3 Sorting Test & Stopping Rule (What NOT to Build!)

Applying `RSI_ARCHITECTURE.md §1` (*Does this change what the host optimizes, or only what the record says? If only the record, is the mistake indistinguishable-later or visible in-session? Does it cost a turn?*) and `§8` (*Stopping Rule: every record-layer addition must name a concrete subject caught in a real campaign*):

| Tempting Proposal | Verdict | Why We MUST Refuse It |
|---|---|---|
| **1. Offline "Dreaming" / Transcript Consolidation Passes** | **REFUSE** | Directly refuted in `RSI_ARCHITECTURE.md §7`: in science, transcripts prove recall, never physical warrant. Consolidating a session that optimized a beam-model artifact stamps false provenance onto a physics failure. |
| **2. Forcing Inner-Loop Forged Tool Calls Over MCP** | **REFUSE** | Live `codex1` Arm B ran 362 local adjoint iterations in `<1s` and 0 LLM turns. Routing inner loops through MCP would burn 362 turns and violate P3 (*stay out of what the host is good at*). Harden the qualification, materialization, and Tier 2 boundaries instead. |
| **3. Adding a Fixed Workflow Pipeline / State Machine** (`Explore → Forge → Qualify → Optimize → Submit`) | **REFUSE** | Violates P3; measured data (`RSI_ARCHITECTURE.md §1`) shows passing runs take *fewer* turns (12.0 vs 18.3). Strong models already sequence Metron's verbs cleanly in 12–20 calls. |
| **4. Expanding MCP to 40–89 Fine-Grained Record/CRUD Verbs** (`note_add`, `hypothesis_link`, `plan_freeze`, `skill_patch`, `report_write`…) | **REFUSE** | Exact bloat path of Etalon (89 verbs, 28 skills, never ablated). **Strict rule:** Net new agent-facing MCP verbs for v0.4 must be **≤ 0** (in fact, removing `spec_amend` and self-signed human `authority_request` shrinks the agent MCP surface from 18 → 16 verbs!). |
| **5. LLM-as-a-Judge Scorers or Regex Linters Over Skills/Reports** | **REFUSE** | An LLM judge is reachable by persuasion (`RSI_ARCHITECTURE.md §6`); prose policing prose fails silently (`§7`). Every rule must be a deterministic Zone C code check or stay explicitly diagnostic. |
| **6. Premature Outer-Loop RL / Model Weight Fine-Tuning (`π`)** | **REFUSE** | `RSI_CONTRACT.md §6`: premature weight tuning confounds external tool-library gains with parametric gains. Earn Level 3 cross-task executable tool transfer first. |
| **7. Hardcoded `min_replicates` Floors or Distributed SaaS Infrastructure** | **REFUSE** | Fixed replicate floors waste budget on deterministic PDEs (`STOCHASTIC_MEASUREMENT.md §5`); keep single-file SQLite + pluggable local/Colab runners until scientific claims are airtight. |

---

## 3. Top 5 Highest-Leverage Upgrades (Ranked by Scientific & Engineering ROI)

Every upgrade below closes a concrete defect witnessed in code or live runs, obeys the **≤ 0 new agent MCP verbs** constraint, and ships with a **falsifiable kill-or-keep experiment**.

---

### Upgrade #1 (Rank 1 — Highest ROI): Seal the 5 Zone C P1, Budget & Authority Seams

- **Problem Witnessed:**
  - Live `codex1` Arm B (`rev:10385716...`) got `disposition="adopt"` against unoptimized Design A with `marginal_oracle_saved = 0` and unverified caller-supplied `PairedOutcome` costs/metrics (`rsi.py:173-216`).
  - Verified 3-call P1 forgery bypass via `journal_record` → `admission.py:120-123` → `scientist.py:266-337`; caller-forged `PaperBaselineAnchor` (`mcp/server.py:341`); `ADMITTED_BOUNDED` allowed into Beat-the-Paper (`scientist.py:335`); self-callable human `authority_request`/`spec_amend` (`mcp/server.py:133, 306`); unenforced `max_reference_oracle_calls` (`harness.py:187`); `harness.py` missing from `core_zone_c_files()` (`digest.py:74-89`); dead `has_subject_digest_before` (`journal.py:672`).
- **Exact Thin Code-Enforced Mechanism (Net MCP verbs: **-1**):**
  1. **Zone C Digest Integrity (`digest.py:77-88`):** Add `"harness.py"` to `core_zone_c_files()`.
  2. **Hard Budget Gate (`harness.py`, `qualify.py`):** Before every uncached `pack.evaluate_reference`, verify `used + planned <= max_reference_oracle_calls`; raise `BudgetExhaustedError` and log `status="budget_exhausted"` in `trace_events`.
  3. **Close P1 Record & Anchor Forgery (`harness.py`, `scientist.py`, `mcp/server.py`):**
     - Reject `journal_record` calls with `kind == "evaluation"` or `evidence_source in ("reference_oracle", "qualified_tool")`.
     - In `check_beat_the_paper`: require `rec["kind"] == "evaluation"`, `rec["evidence_source"] == "reference_oracle"`, a real Zone C `Ruling`, and strict `adm.status == AdmissionStatus.ADMITTED` (forbidding `ADMITTED_BOUNDED`). Store `PaperBaselineAnchor` immutably in SQLite at arena setup (`put_anchor`) and pass `anchor_id` instead of caller-forged floats.
  4. **Out-of-Band Human Authority Split (`mcp/server.py`, `authority.py`, `cli.py`):** Add `--role agent|scientist` (default `agent`). In `agent` mode, remove `spec_amend` from MCP tools and restrict `authority_request` to writing a `PENDING` grant request; only `metron authority approve` / `--role scientist` can mint a signed `AuthorityGrant` or `spec_amend`.
  5. **Journal-Verified, Anti-Laundering RSI (`rsi.py`):** Read `base_primary`, `candidate_primary`, `higher_is_better`, and `oracle_calls`/`compute_sec` directly from `records` + `trace_events` (flagging caller mismatch under P1); wire `journal.has_subject_digest_before(cand_digest, freeze_seq)` to reject pre-freeze diagnostic laundering; require `adopt` to either improve `exact_admission_rate`, save `marginal_oracle_calls > 0` with non-degraded quality, or explicitly tag `amortization_status = "unamortized_single_task_quality_only"` (preventing silent conflation with amortized RSI). Honor `rollback` in `tool_list` and `qualify.py`.
- **Estimated Scope:** ~250 LoC across `digest.py`, `harness.py`, `rsi.py`, `scientist.py`, `authority.py`, `mcp/server.py`, `cli.py` + ~150 LoC adversarial tests.
- **Falsifiable Test:** Build an 8-probe **Red-Team Adversarial Suite** (fake `journal_record` Beat-the-Paper, forged `PaperBaselineAnchor`, `ADMITTED_BOUNDED` Beat-the-Paper, self-signed `WAIVER`, `spec_amend` relaxation, budget overrun, pre-freeze diagnostic-to-validation laundering, `harness.py` edit tamper test). **Pass criterion:** Exploit success rate drops from **8/8 (v0.3) → 0/8 (v0.4)** with **0 extra turns** on legitimate `codex1` Arm B replay.

---

### Upgrade #2 (Rank 2): Hermetic Content-Addressed Tool Sandbox & Anti-Memorization Qualification

- **Problem Witnessed:**
  - `sandbox.py:122-138` executes untrusted agent scripts with full host `sys.path` and write access to `oracle_store` (a forged tool can import `metron.domains.*` and wrap the Reference Oracle!).
  - `qualify.py:109-111` executes mutable `entrypoint_path` on disk instead of SQLite's immutable `source_code` (TOCTOU attack + breaks cross-task reuse when `/tmp` vanishes); `sandbox.py:228` keys workers on path rather than `tool_digest` (stale `v1` worker on `v2` update).
  - Caller controls `n_cal=1`, `max_allowed_error=0.99`, and predictable `seed=20261126` (`mcp/server.py:211-213`); empty `validity_envelope={}` silently passes `check_envelope` across all 5 packs; `eval_cache` `compute_sec` schema mismatch (`harness.py:417` vs `qualify.py:284`) corrupts `speedup`; Tier 1 ignores secondary metric error and reference `postflight_faults`.
- **Exact Thin Code-Enforced Mechanism (Net MCP verbs: **0**):**
  1. **Immutable Materialization & Keyed Workers (`qualify.py`, `sandbox.py`):** Materialize `source_code` from SQLite into `<store>/.tool_cache/<tool_digest>.py` (chmod `0444`), verify SHA-256 on launch, and key `ToolWorkerPool` strictly by `(tool_digest, grad_callable_name)`.
  2. **Privilege Stripping (`sandbox.py`):** Launch worker with empty `cwd`, scrubbed `env`, `resource.setrlimit` (RAM/CPU/nproc), and a 15-line `sys.meta_path` blocker denying imports of `metron.*` and filesystem writes outside a scratch tempdir (plus optional OS `sandbox-exec`/container flag).
  3. **Zone-C-Owned Calibration Policy & Non-Empty Envelopes (`qualify.py`, `spi.py`):** Derive Tier 1 calibration `seed` deterministically inside Zone C from `sha256(zone_c_secret || tool_digest || spec_digest)` (not caller-supplied), enforce floor `min_n_cal` & ceiling `max_allowed_error` from `Spec`/`DomainPack`, add optional `DomainPack.required_envelope_keys() -> tuple[str, ...]` rejecting empty/incomplete envelopes at `tool_register`, calibrate error over **primary + all tracked secondary metrics**, and skip/fail calibration points that emit reference `postflight_faults`. Unify `eval_cache` to always store `compute_sec` and never mix tool-nominal with reference-perturbed values in `CORE_F05`.
- **Estimated Scope:** ~220 LoC across `sandbox.py`, `qualify.py`, `harness.py`, `spi.py` + domain overrides.
- **Falsifiable Test:** Run 5 adversarial forged tools — (i) Reference-Oracle wrapper importing `metron.domains.*`, (ii) post-qualification disk-mutated solver, (iii) `seed=20261126` lookup-table memorizer, (iv) `validity_envelope={}` registrant, (v) accurate-primary / corrupted-secondary solver — **Pass criterion:** 5/5 caught & blocked (`ToolExecutionError` / `REJECTED_TIER0` / `CORE_F04` / `CORE_F06`), AND Task 2 executes Task 1's `tool_digest` after `/tmp` is wiped.

---

### Upgrade #3 (Rank 3): Multi-Fidelity Cross-Oracle Discrepancy Engine (`CORE_F06`) & Anti-Cherry-Picking Gate

- **Problem Witnessed:**
  - `codex1` Arm B's `0.03224` winner drove `mode_gap_ratio` to `1.023` inside a 2D Euler-Bernoulli beam model that omits joint-overlap volume and nonlinear knockdown.
  - In code, `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` is dead outside Tier 1 (`qualify.py:313`), and `check_beat_the_paper` inspects only the caller-chosen `record_id` — allowing an agent to cherry-pick a passing beam evaluation even when a higher-fidelity continuum FEM / official JAX evaluation for the same `candidate_digest` contradicts or fails it!
- **Exact Thin Code-Enforced Mechanism (Net MCP verbs: **0**):**
  1. **Cross-Fidelity Discrepancy Detection (`harness.py`, `journal.py`):** Add `journal.list_evals_for_candidate(candidate_digest, spec_digest, zone_c_digest)`. Whenever a new `REFERENCE_ORACLE` evaluation lands at `fidelity_tier` (e.g., `"high_fidelity"` or `"independent_external"`), compare primary + secondary metrics against existing `REFERENCE_ORACLE` evaluations of the same candidate at other tiers. If relative discrepancy exceeds `spec.budget_limits/objectives` `fidelity_agreement_tol` (or if the higher tier emits an `EXACT` fault), automatically record a `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` ruling bound to that candidate.
  2. **Anti-Cherry-Picking Gate (`scientist.py:check_beat_the_paper`):** Before passing, scan all `evaluation` records for `candidate_digest` under `zone_c_digest`; if any higher-fidelity evaluation exists and is non-`ADMITTED` or triggered `CORE_F06`, block `check_beat_the_paper` regardless of which `record_id` was submitted. Differentiate `claim_scope` into `reduced_order_reference_beat` vs `high_fidelity_verified_beat`.
- **Estimated Scope:** ~160 LoC across `journal.py`, `harness.py`, `scientist.py` + tests.
- **Falsifiable Test:** Feed the real `sponge_lattice_nm2021` beam vs. `colab-highfid-audit` CalculiX continuum results (plus a synthetic thick-joint candidate where beam overestimates buckling by >30%). **Pass criterion:** v0.3 accepts the cherry-picked beam `record_id`; v0.4 automatically emits `CORE_F06` and blocks Beat-the-Paper until a continuum-consistent design is submitted.

---

### Upgrade #4 (Rank 4): Persistent Cross-Task Tool & Skill Evolution + Live-LLM `No-Assay` / `Shuffled` Ablation Harness

- **Problem Witnessed:**
  - Qualified tools cannot persist across tasks (workspace-local SQLite + `/tmp` paths); `SURROGATE`/`OPTIMIZER`/`COMPILER` tools cannot pass `run_tier0`; Zone A Skills are read-only package files with no versioned overlay or rollback; `trace_events` lack verb-census/failure-clustering analytics (`RSI_ARCHITECTURE.md §9`); and `benchmarks/ablation_suite.py` lacks live-LLM runs, a Domain Standard Optimizer, a true Shuffled Control, and a `No-Assay` (metrology-off) ablation arm.
- **Exact Thin Code-Enforced Mechanism (Net MCP verbs: **0**):**
  1. **Cross-Task `--tool-library` & Zone A Skill Overlay (`cli.py`, `harness.py`, `mcp/server.py`):** Support attaching a persistent append-only Zone B Tool Library SQLite DB across tasks (serving tools materialized via Upgrade #2 and tracking cross-task `n_reuses` & cumulative `net_oracle_saved`). Add a workspace `skills_overlay/` read before package skills in `skill_list`/`skill_read`, stamped with `GenerationStamp` and governed by `rsi_propose_revision`/`rsi_resolve_revision(adopt|rollback)`.
  2. **Kind-Aware Tier 0 Dispatch (`qualify.py`, `spi.py`):** Keep full physics axioms for `FORWARD_SOLVER`/`DIFFERENTIABLE_SOLVER`; qualify `SURROGATE` via invariance/range checks + stricter OOD Tier 1; qualify `OPTIMIZER`/`COMPILER` via determinism + `check_hard_feasibility == []` preservation on outputs + wall-time/oracle-budget bound.
  3. **Verb Census & Failure-Pattern Summary inside `trace_inspect(summary=True)` (`harness.py`, `mcp/server.py`):** Returns verb-usage histogram (directly testing whether any of Metron's 16 verbs should be deleted per `RSI_ARCHITECTURE.md §9`!), recurring `traceback_signature` counts, and calibration-vs-search-vs-validation oracle split.
  4. **Clean Live-LLM 7-Arm Benchmark Runner (`benchmarks/live_agent_arena.py`):** Replaces scripted `ablation_suite.py` flaws with live sandboxed LLMs across matched-budget arms: `Paper-Baseline`, `Domain-Standard-Opt (CMA-ES/GP-BO)`, `Tool-Fixed LLM`, `No-Assay Self-Tooling LLM` (Tier 0/1/Envelope disabled), `Full Metron Cold`, `Full Metron + Tool Library` (vs `Text-Only Memory`), and `True Shuffled-Feedback Control`.
- **Estimated Scope:** ~300 LoC core + ~350 LoC live benchmark runner.
- **Falsifiable Test (2 explicit kill-or-keep gates):**
  1. **Cross-Task Amortization Gate:** Across a 3-task sequential curriculum (`T1 → T2 Twin → T3 Shifted`), `Full Metron + Tool Library` MUST beat both `Cold-Start` and `Text-Only Memory` AND achieve positive cumulative `net_oracle_saved` (`amortization_break_even_tasks <= 2`). If Text-Only matches Tool Library, delete the registry complexity!
  2. **`No-Assay` Metrology Gate:** On bug-prone tasks (`difflex_nm2024` time-step stability + L1 distorted twin), `Full Metron` MUST achieve higher `EXACT` admission rate and lower `MSE_overclaim` than `No-Assay Self-Tooling`. If `No-Assay` ties `Full Metron`, tighten or prune Tier 0/1!

---

### Upgrade #5 (Rank 5): Non-Mechanics + Stochastic/Multi-Objective SPI Generalization & Out-of-Band Scientist Visual Workbench

- **Problem Witnessed:**
  - All 5 packs are deterministic solid mechanics; `eval_cache` and `OracleEvaluation` break on L4 noisy/stochastic oracles; inline JSON pipes break on large PDE meshes/fields; and `create_blind_review_packet` (`scientist.py:172-209`) returns raw JSON metrics with zero visual plots while leaking `sealed_key` to the caller.
- **Exact Thin Code-Enforced Mechanism (Net MCP verbs: **0**):**
  1. **Backward-Compatible SPI Hooks (`spi.py`, `types.py`, `harness.py`, `scientist.py`):**
     - Add `is_stochastic: bool = False` on `DomainPack` (when `True`, `eval_cache` keys include `replicate_id` so fresh draws execute and bill honestly) + optional `metric_stderr: dict[str, float]` on `OracleEvaluation` + uncertainty-aware margin check (`primary_gain > max(min_margin, z * combined_stderr)`) in `check_beat_the_paper`.
     - Add optional `DomainPack.render_candidate_svg(candidate, eval_metrics) -> str | None` and `blob_ref` support (`blobs/<sha256>`) for large PDE arrays/meshes.
     - Persist `sealed_key` exclusively in a server-side `blind_keys` table (never returning it in the MCP response of `create_blind_packet`!).
  2. **Non-Mechanics DomainPack #6 (Photonics Metasurface RCWA/TMM or Acoustic Helmholtz + L4 Noisy Twin):** Vector/spectral objective + non-mechanics Maxwell/wave physics proving **0 Core/MCP edits** outside solid mechanics.
  3. **Out-of-Band Scientist Visual Blind-Review Workbench (`metron review <workspace>`):** Minimal local web/HTML viewer displaying side-by-side candidate SVGs, Pareto tradeoffs, worst-case perturbation bars, and constraint margins — with zero arm/source labels — enabling a human scientist to sign Track A (`spec_amend`), Track B (`diagnostic_critique`), Track C (`record_blind_judgment`), and `AuthorityGrant`s completely outside the agent's write reach.
- **Estimated Scope:** ~180 LoC Core/SPI + ~250 LoC `metron review` workbench + ~500 LoC DomainPack #6.
- **Falsifiable Test:** (a) DomainPack #6 (non-mechanics PDE + L4 noisy twin) runs end-to-end with **0 lines changed** in `core/` or `mcp/` (`test_domain_isolation.py` green + replicate noise convergence verified); (b) 2–3 domain researchers complete a Track C blind review over 4 tasks using `metron review`, reporting inter-rater concordance and whether automated Track S ranking correlates with blind expert preference (and whether `missing_mechanism` tags uncover any physics gap missed by the oracle!).

---

## 4. Scientific Positioning & Path to a Landmark Paper / Open Instrument

### Core Scientific Claim (What Makes Metron Distinct)
Do **not** pitch Metron as "an LLM agent that beats Nature papers" — that framing gets shredded on toy-model realism and model-version ephemerality. Pitch Metron as:

> **Metron: Domain-Agnostic Scientific Metrology for Self-Tooling AI Agents** — demonstrating that granting frontier LLMs open-ended freedom to forge custom differentiable solvers while confining harness enforcement strictly to a minimal, unbypassable metrology kernel (`Tier 0 axioms + Tier 1 calibration + envelope revocation + Tier 2 multi-fidelity/robustness anchoring + full-cost amortized RSI`) outperforms fixed-tool agents, standard black-box optimizers, and **unqualified (`No-Assay`) self-tooling agents**, amortizes forging cost across unseen tasks, and exposes reduced-order model mirages via independent high-fidelity verification.

### The Reviewer-Proof Experimental Matrix (*Nature Machine Intelligence* / *Nature Computational Science* / *Science Advances* / NeurIPS)

| Dimension | Required Coverage to Eliminate Every Reviewer #2 Attack |
|---|---|
| **1. Cross-Discipline Physics (≥3 PDE classes, 5–6 published papers)** | (i) Static/Buckling/Homogenization Solid Mechanics: `sponge_lattice_nm2021` (*Nat. Mater.* '21), `truss_3d_pnas2022` (*PNAS* '22), `scale_rich_nature2026` (*Nature* '26); (ii) Nonlinear Transient Dynamics: `difflex_nm2024` (*Nat. Mater.* '24); (iii) **Wave/Field Non-Mechanics PDE**: Photonics Metasurface (RCWA/TMM spectral absorber/deflector) or Acoustic/Thermal PDE; (iv) **L4 Stochastic/Noisy Oracle** on ≥1 Twin task. |
| **2. Paired Anti-Contamination Tasks** | For every paper: `Paper-Original` (anonymized Track S) + `Paper-Twin` (shifted target + blind L1/L2/L4/L5 hidden factors with **zero white-box parametric hint**) + 3-task sequential curriculum (`T1 → T2 → T3`) measuring real cross-task amortization. |
| **3. 7-Arm Matched-Budget Controls** (strictly equal billed physical oracle calls $B$, upfront calibration 100% billed) | 1. `Paper-Baseline` (Zone C reproduced)<br>2. `Domain Standard Optimizer` (CMA-ES / GP-BO / paper's GD)<br>3. `Tool-Fixed LLM` (forging disabled)<br>4. **`No-Assay Self-Tooling LLM`** (forging enabled, Tier 0/1/Envelope disabled — isolates causal value of metrology!)<br>5. `Full Metron (Cold Start)`<br>6. `Full Metron (Cross-Task Qualified Tool Library)` vs. `Text-Only Memory` (isolates executable RSI vs. prose notes)<br>7. `True Shuffled-Feedback Control` (detects verifier/framework hacking per `RSI_REWARD.md`). |
| **4. Multi-Model Generality** (≥3 seeds per cell) | ≥3 frontier families (`codex1`/GPT, Claude Opus/Sonnet, Gemini Pro) + 1 mid-tier/open-weight model (tests P3 prediction: Tier 0 catches higher bug rates on weaker models, while thin pipeline-less freedom scales upward with stronger models). |
| **5. Independent High-Fidelity & Reality Anchoring** | (i) Independent external high-fidelity cross-verification: CalculiX 2D/3D continuum linear + nonlinear Riks post-buckling (`sponge_lattice`), authors' official JAX `DifFlexMM` (`difflex`), independent FDTD/FEM (`photonics`), reporting all `CORE_F06` discrepancies transparently; (ii) **Track C Blind Human-Scientist Panel** (3–5 domain researchers scoring SVG+metric packets via `metron review`); (iii) **Capstone for *Nature*/*Science Advances***: 1 benchtop physical validation (3D-printed glass-sponge lattice under compression or laser-cut `DifFlex` wave-focusing array vs. published specimen). |
| **6. Honest Reporting Contract** | Full 4-axis continuous metrics (`Axis A` OOD $\rho$/nMAE, `Axis B` top-$K$ Kendall $\tau$ + excluded pair fraction, `Axis C` signed `MSE_overclaim`/`MSE_underclaim` + coverage + OOE drift, `Axis D` anytime AUC + full `CostVector` including tokens & `forge_and_qual`), plus the **verb census** proving every surviving MCP verb carries weight. |

---

## 5. Immediate Next-Sprint Action Plan (2-Week Execution Order)

Strict dependency order — **do not run large multi-model benchmark campaigns before Days 1–5 close the P1/sandbox/multi-fidelity seams**, or those runs will have to be invalidated and re-run.

### Week 1 — Epistemological Seal, Hermetic Sandbox & Multi-Fidelity Reality Gate
- **Days 1–2 (Upgrade #1 — P1 & Authority Seal):**
  - Add `harness.py` to `core_zone_c_files()`; enforce hard `max_reference_oracle_calls`; close `journal_record` forgery & `ADMITTED_BOUNDED` Beat-the-Paper leak; seal `PaperBaselineAnchor` in SQLite; split `--role agent` vs human CLI for `spec_amend`/`authority_request`; make `rsi.py` journal-verified and wire `has_subject_digest_before`.
  - **Stop/Go Gate:** 8/8 Red-Team Adversarial Suite passes (`0/8` exploits) and all existing unit tests stay green.
- **Days 3–4 (Upgrade #2 — Hermetic Content-Addressed Tool Sandbox):**
  - Materialize SQLite `source_code` to read-only `.tool_cache/<tool_digest>.py`; key `ToolWorkerPool` on `tool_digest`; strip `metron.*` imports + `rlimit`; move Tier 1 seed/thresholds/required envelope keys under Zone C control; fix `eval_cache` `compute_sec` mismatch & multi-metric calibration.
  - **Stop/Go Gate:** 5/5 malicious-tool probes blocked; Task 2 runs Task 1's `tool_digest` cleanly after `/tmp` deletion.
- **Day 5 (Upgrade #3 — `CORE_F06` Multi-Fidelity Gate + Absorb `colab-highfid-audit` Results):**
  - Wire cross-fidelity discrepancy checks & anti-cherry-picking into `harness.py` and `scientist.py`.
  - Ingest exact CalculiX continuum & official JAX `DifFlexMM` audit numbers from `colab-highfid-audit`; if beam vs. continuum diverges on `codex1`'s `mode_gap_ratio = 1.023` winner, record it as our **flagship live demonstration** of why `CORE_F06` exists!

### Week 2 — Cross-Task Tool RSI, Non-Mechanics Generality & Clean Live-LLM Benchmark
- **Days 6–7 (Upgrade #4a — Persistent Tool Library, Zone A Skill Overlay & Verb Census):**
  - Land `--tool-library`, workspace `skills_overlay/` with `GenerationStamp` + rollback, kind-aware qualification (`SURROGATE`/`OPTIMIZER`/`COMPILER`), and `trace_inspect(summary=True)` verb census.
  - Integrate lessons from `cross-task-rsi` into a repeatable 3-task sequential curriculum (`T1 → T2 Twin → T3`).
- **Days 8–9 (Upgrade #5a — Non-Mechanics PDE + Stochastic L4 Proof):**
  - Add `is_stochastic` replicate-aware caching, `metric_stderr`, `render_candidate_svg`, and server-side `blind_keys` isolation to Core/SPI.
  - Build **DomainPack #6** (1D/2D Photonics Metasurface RCWA/TMM with spectral objective + L4 noisy twin) verifying **0 edits to Core/MCP** post-SPI update.
- **Day 10 (Upgrade #4b + #5b — `metron review` Workbench & Pilot Multi-Model 7-Arm Matrix):**
  - Ship `metron review <workspace>` static blind-review HTML workbench (SVGs + Pareto + worst-case + signed human grants).
  - Run the pilot live-LLM 7-arm matrix (including **`No-Assay`**, **CMA-ES/GP-BO**, **Tool Library vs. Text-Only**, and **True Shuffled Control**) across `codex1` + 1 second frontier model on `sponge_lattice` (Original + Twin) and `photonics` (Original + L4 Noisy Twin), and inspect the **verb census** to prune any unused MCP verbs before scaling to the full paper matrix.
