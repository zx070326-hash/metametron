# Metron v5.2 — Pre-Registered Top-Venue Evaluation & Ablation Protocol

> **Status**: Architecture Frozen at `v5.2` (for confirmatory real-LLM evaluation)  
> **Target Venues**: NeurIPS / ICML / ICLR / *Nature Machine Intelligence*  
> **Core Principle**: Same model, same hard Oracle call budget, same wall-clock cap, same random seeds (`>= 3` seeds per arm), zero cherry-picking, zero post-hoc threshold tuning.

---

## 1. Three Orthogonal Scientific Pillars (Paper Narrative Spine)

To prevent *kitchen-sink* dilution, the main manuscript organizes Metron around **three falsifiable, orthogonal pillars** (auxiliary systems such as sandbox profiles and HTML dashboards live in the engineering appendix):

1. **Pillar 1 — Epistemic Substrate & Hooked Memory (`Layer 0–1`)**:
   - Domain-neutral `LawCourt` (byte-identical across physics domains) + declarative `PosetSpec` dominance coverage `U(W)` + 0-prompt-tax lifecycle hooks (`Pre-Solve` dominance short-circuit / `warm_start.json`, `Pre-Oracle` deductive `red_line` + conformal LF cascade, `Post-Episode` write-time verification + `commons_hash` deterministic retirement).
2. **Pillar 2 — Guarded Dual-Timescale Evolution Kernel (`Layer 2–4`)**:
   - Guide-never-command 4-section falsifiable `SKILL.md` micro-contracts (mutually exclusive `<= 1`, append-only, continuous `HyperBox` failure carving) + noise-invariant AST anti-unification `scratch -> Tool` compilation with **Reverse-Slimming** + Micro MAP-Elites QD stepping stones paired with same-seed counterfactual `ACTIVE` trunk ratchets (`FGT == 0`, `OOB == 0`) + cross-generation phase-locked `EvolvingVerifier`.
3. **Pillar 3 — Dual-Frontier Curriculum & Two-Tier Zero-Shot Meta-Compounding (`Layer 5`)**:
   - `2/3` Frontier + `<= 1/3` **Anchor-Twist-Tighten** escalated curriculum (`U(W)` vs `s*`, or LawCourt-free `ActiveCurriculumSampler` on external `BYO-Task` streams) + delta-event hysteresis sleep consolidation + `Domain -> base_v0` promotion of domain-agnostic tools and universal-meta-coordinate skills (`Transfer Gain > 0`, `Negative Transfer == 0`).

---

## 2. Four-Domain Evaluation Matrix (Internal + External OOD Validity)

| Domain | Type | Candidate Artifact | Verification Substrate | Role in Paper |
| :--- | :--- | :--- | :--- | :--- |
| **D1. `metamaterials`** | Planar/2D EM Inverse Design | JSON multilayer stack | Whitebox TMM + `LawCourt` (`L-0001..L-0004`, `s*`) | Primary long-horizon compounding (8–12 gens) |
| **D2. `acoustics`** | Planar Acoustic Absorber | JSON MPP/porous stack | Whitebox Acoustic TMM + **byte-identical** `LawCourt` (`L-0001..L-0002`) | Cross-physics symmetry & byte-identical court generality |
| **D3. `pde_topology`** | Continuum Multiphysics PDE (`skfem`) | Continuous tensor / geometry params | Variational FEM + **byte-identical** `LawCourt` (Wiener / Hele-Shaw bounds) | Non-wave high-cost FEM + multi-fidelity LF cascade savings |
| **D4. OOD `BYO-Task` (`--task-stream`)** | External Algorithmic / Numerical Kernel Optimization | **Executable Python `solution.py` code artifact** | External frozen Harbor `verify_candidate.py` (**ZERO `LawCourt`**) | **External validity**: disproves self-generated benchmark circularity & JSON-only limitation; tests Zero-Shot `base_v0` transfer |

---

## 3. Pre-Registered Falsifiable Hypotheses (`H1–H5`)

All primary comparisons report **mean ± 95% bootstrap CI** across `>= 3` seeds and exact two-sided paired sign-test `p`-values (`metron.dualpack.convergence.sign_test_p`):

- **H1 (Monotonic Frontier Compounding & Zero Forgetting)**: Across `G >= 8` generations on D1–D3, Full Metron achieves strictly positive slope in solved rate and reachable frontier `s*` progression while maintaining `FGT == 0` on compacted anchor tasks and `OOB == 0` across all episodes.
- **H2 (0-Prompt-Tax Memory Efficiency vs Text/RAG Memory)**: Under identical Oracle and token budgets, Hooked Memory + 3-stage verification cascade (`U(W)` + `red_line` + Conformal LF) reduces HF Oracle calls per solved task by `>= 25%` vs `B1_TextMem` / `Abl_NoLFCascade` without increasing prompt token length across generations.
- **H3 (Stepping-Stone QD + Paired Ratchet Anti-Noise Dominance)**: Micro MAP-Elites QD + same-seed paired counterfactual ratchets outperform both strict-elitist (`Abl_NoMultiNicheQD`, which stalls on multi-step refactorings) and unpaired `pass@n` selection (which admits regression noise `FGT > 0`).
- **H4 (Zero-Shot OOD Transfer via Tier-2 `base_v0` Meta-Compounding)**: A `base_v0` enriched via Sleep Step 4 from D1 + D2 (domain-agnostic tools + universal-meta-coordinate skills) achieves strictly higher Generation-1 pass rate / lower calls-to-pass on unseen D3 and D4 (`BYO-Task` code-artifact stream) than cold `base_v0` (`Transfer Gain > 0`, `Negative Transfer == 0`).
- **H5 (External LawCourt-Free Generality)**: On D4 (`--task-stream` with executable `solution.py` artifacts and zero analytical bounds), `ActiveCurriculumSampler` + Metron's evolution loop strictly improves empirical solve rate over `B0_Bare` under identical Oracle call budgets.
- **H6 (Principled Heterogeneity Escape & Harness-vs-Scale Transfer)**: When evolution plateaus for `>= 3` generations (`STAGNATION_PARADIGM_SHIFT`), pulling in a clean-slate / alternate-backend **Challenger Agent** under the same paired counterfactual ratchet (`FGT == 0`, `OOB == 0`) breaks monoculture plateaus without regressions; furthermore, freezing an evolved Metron harness and transferring it to a weaker/cheaper model backend matches or outperforms a bare frontier model at lower HF Oracle cost.

---

## 3.5 Three Formal Propositions (Triple Entropy Collapse Conservation)

1. **Monotonic Coverage & Zero-Forgetting Guarantee**: Under write-verified `LawBook` updates and paired counterfactual ratchets, $U(W_{g+1}) \supseteq U(W_g)$ whenever `commons_hash` is invariant and $\text{FGT} = 0$ on compacted anchors.
2. **Constant-Order Prompt Memory Tax**: Through `Hooked Memory`, AST `scratch -> Tool` compilation, and **Reverse-Slimming**, resident inference context stays $O(1)$ bounded (`thin_mem <= 1200` chars, `<= 1` `SKILL.md <= 40` lines) independent of generation count $g$.
3. **Finite-Sample Conformal LF Safety**: Stage-2 conformal low-fidelity screening bounds false rejection probability by $\mathbb{P}(\text{false reject}) \le \alpha$ under exchangeable `(LF, HF)` residual calibration.

---

## 3.6 Adversarial Stress-Test Suite (Self-Attack Protocol)

Before publishing aggregate benchmarks, Metron MUST pass three controlled poisoning stress tests (implemented in `tests/test_v52_stress_and_heterogeneity.py`):
1. **Poisoned `LawCourt` Conjectures**: Submit plausible-but-false physical laws across EM, Acoustics, and PDE (over-tight constants, missing physical premises) — target: `100%` refuted, `0` false laws admitted to `REGISTRY.json`.
2. **World Drift Poisoning (`commons_hash` Shift)**: Mutate underlying material constants mid-run — target: `100%` stale `LawBook` cards deterministically retired at `0` LLM calls (vs stale hallucinations in RAG/text memory).
3. **Toxic & Free-Rider Skill Injection**: Inject zero-gain free-rider, zombie, and dual-falsified narrow skills — target: pruned/blocked during Sleep Consolidation at `0` extra Oracle exploration.

---

## 4. Controlled Baseline & Ablation Matrix

Executed via `pipelines/benchmark.py` and `pipelines/run_generation.py --ablation`:

| Group | Arms | Scientific Question Isolated |
| :--- | :--- | :--- |
| **External Baselines** | `B0_Bare`, `B1_TextMem` (Reflexion-style), `B2_SkillLib` (unfalsifiable prose skills), `B3_ToolOnly`, `B4_PromptJudge`, `B5_Orchestrate` | Does Metron beat standard self-evolving / memory / judge paradigms under identical budgets? |
| **Pillar Ablations** | `Full_v52` vs `Abl_NoLFCascade`, `Abl_NoMultiNicheQD`, `Abl_NoSleep`, `Abl_NoRecert`, `Abl_NoCasebook`, `Abl_NoBoxCarving` | Exact marginal contribution of each pillar (measured in pass rate, HF calls saved, `s*` gain, and `frontier_gain_per_usd`). |

---

## 5. Mandatory Honest Reporting Checklist (Cost & Failure Transparency)

Every confirmatory run MUST export `archive/telemetry.jsonl`, `report.json`, and self-contained dashboard HTML via `--export-dashboard`, reporting without omission:
1. **Full Economic Ledger**: Total LLM input/output tokens, estimated USD cost, wall-clock seconds, HF Oracle calls, LF/Red-Line/`U(W)` calls saved, and **Break-Even Generation** (when cumulative Oracle savings exceed Outer-Harness evolution overhead).
2. **Failure Mode Breakdown**:
   - `SKILL.md` 4-state *SkillPlumber* distribution (`not_triggered`, `ignored`, `falsified_cleanly`, `adopted_and_helped`);
   - `Casebook` semantic duplicate rejections (`blocked_by_casebook`);
   - `LawCourt` adversarial attack rejection rate on solver-submitted `claims/*.py` (quantifying false conjectures caught automatically);
   - Conformal LF warm-up cost and audited `false_replacement_rate` (target `<= alpha = 0.10`, ideally `0.0`).

---

## 6. Reproducible Execution Commands

```bash
# 1. Built-in 3-domain ablation matrix with economic ledger + HTML dashboard
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generation.py \
  --domain metamaterials --generations 8 --tasks-per-gen 3 \
  --sandbox-mode auto --ablation --out-dir runs/prereg_em \
  --export-dashboard runs/prereg_em/dashboard.html

# 2. External OOD BYO-Task code-artifact stream (zero LawCourt)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generation.py \
  --task-stream /path/to/external_harbor_code_tasks --generations 5 --tasks-per-gen 3 \
  --sandbox-mode auto --out-dir runs/prereg_ood \
  --export-dashboard runs/prereg_ood/dashboard.html

# 3. 10-arm controlled baseline & ablation benchmark
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m metron.cli benchmark \
  --workers 4 --resume --include-outer-ab --out-dir runs/prereg_bench10
```
