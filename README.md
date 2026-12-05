# Metron v3 — First-Principles 4-Layer Scientific RSI & Asymmetric Domain-Pack Harbor Suite

Metron v3 unifies **Dual-Track Harbor v1.0 Scientific Benchmark Generation** and **4-Layer Dual-Evolution Scientific Recursive Self-Improvement (RSI)** around ONE clean, first-principles Harbor + Archive architecture.

---

## Architecture Overview

### 1. Asymmetric Progressive-Disclosure Domain Packs (`packs/<domain>/{public, private}`)
Domain knowledge is physically partitioned at the filesystem boundary using the **Agent Skills Progressive Disclosure** convention:

```text
packs/
├── metamaterials/
│   ├── public/                  # Solver & Generator SHARED — ONLY layer ever mounted into Harbor /app/domain_pack/
│   │   ├── PACK.md              # Tier 1 YAML frontmatter (~80 tok) + Tier 2 physics conventions & index (~700 tok)
│   │   ├── assets/materials.json
│   │   └── scripts/materials_lib.py
│   └── private/                 # GENERATOR-ONLY — physically unmounted from Solvers & enforced by AST isolation tests
│       ├── seeds.yaml           # 12 Golden Seeds (including all 6 human-scientist challenges + civilian framing)
│       ├── rubric.md            # Physics/conservation synthesis & CodexTaskAuditor rubric
│       └── oracles/manifest.json
└── pde_topology/
    ├── public/
    │   ├── PACK.md
    │   ├── assets/constants.json
    │   └── scripts/pde_utils.py
    └── private/
        ├── seeds.yaml           # 3 skfem PDE Golden Seeds
        ├── rubric.md
        └── oracles/manifest.json
```

Loaded by a single minimal loader ([src/metron/packs/loader.py](file:///Users/alienation/Desktop/meta/src/metron/packs/loader.py), `<= 180` lines):
- `discover_packs()` (**Tier 1**): reads ONLY YAML frontmatter from `packs/*/public/PACK.md`.
- `load_public_pack(domain_id)` (**Tier 2/3 Public**): exposes `PACK.md`, `assets/`, `scripts/` — structurally holds **zero** reference to `private/`.
- `load_generator_pack(domain_id)` (**Generator-Only**): adds `private/seeds.yaml`, `private/rubric.md`, and `private/oracles/`.
- `generic_generator_pack(domain_id, description)`: zero-pack fallback for any arbitrary open scientific domain.

### 2. Clear Separation: Static `TaskOracle` ($O_x$) vs `EvolvingVerifier` ($V_t$)
- **`TaskOracle` ($O_x$ / `求`)** (`src/metron/generator/`): Method-neutral, static physical truth evaluator (`verify.py`) audited across G1–G5 (`audit_task_oracle`, `run_task_oracle`, `TaskOracleAuditReport`, `TaskOraclePackage`) and exported into standard `laude-institute/harbor` v1.0 task directories (`tests/verify_candidate.py`).
- **`EvolvingVerifier` ($V_t$)** (`src/metron/verifier/`): Layer 1 evolving 3-tier scientific judgment model combining:
  - **T1** Conformal Multi-Fidelity Router (`HarborFidelityRouter`, safe oracle replacement),
  - **T2** OS-Isolated Executable Taste Checkers & AST-Verified Predicates (`ExecutableTasteChecker`),
  - **T3** Calibrated Bradley-Terry Preferences + **Consistency Ratchet** (`0` regression on prior human consensus).

### 3. Four-Layer Harbor + Archive RSI Stack
| Layer | Package | Responsibility |
|---|---|---|
| **Layer 0 (Immutable TCB)** | `src/metron/kernel/archive.py`, `src/metron/core/` | Filesystem-first `MetronArchive` (`lineage.jsonl`, raw `traces/`, `verifiers/`, `inner_harnesses/`, `outer_harnesses/`, `meta_traces/`), immutable `check_inner_ratchet` (`FGT == 0`, `OOB == 0`) and `check_outer_meta_ratchet`. |
| **Layer 1 (`EvolvingVerifier` $V_t$)** | `src/metron/verifier/` | Signal 1 Distill-Verify-Ratchet ($V_0 \to V_t$), blind Mimic-Human eval, Side Bonus exports (`ModelJudgmentBench`, DPO, SDPO, RLVR). |
| **Layer 2 (OO `Inner-Harness` $A_t$)** | `src/metron/actor/` | Single unified `BaseInnerHarness` ($A_0$) with 3-tier Progressive Disclosure + Letta 3-tier memory (`thin_mem.md <= 1200`), real Python OO subclassing, OS-isolated asset `self_test()`, and `MetaDecomp` coverage-gated router (`< min_coverage` or `STALE` falls back to `base_v0`). |
| **Layer 3 (Guarded `Outer-Harness` $O_t$)** | `src/metron/evolution/` | Signal 2 `OuterHarnessOptimizer` + VERSE 0-Oracle pre-verification (`replay_check.py`) + `reproject_and_recertify`; Signal 3 2nd-order `OuterHarnessEvolver` ($O_0 \to O_t$) gated by the 5-canary Anti-Vacuous-VERSE TCB suite. |
| **Coordinator & Unified Arms** | `src/metron/loop/rsi_loop.py` (`<= 250` L), `src/metron/baselines/` | Lean 4-layer `DualEvolutionLoop` + all 10 academic comparison & ablation arms (`B0_Bare`..`B5_Orchestrate`, `Abl_V0`, `Abl_PromptV`, `Abl_NoRecert`, `Ours_DualEvolution`) on ONE Harbor + Archive interface. |

---

## Official Pipelines & CLI

### CLI (`python -m metron.cli`)
```bash
# Discover Tier 1 Domain Packs
.venv/bin/python -m metron.cli packs

# Probe installed physics solvers (torcwa, skfem) & built-in engines
.venv/bin/python -m metron.cli check-solvers

# Export one validated Harbor v1.0 task (Track A or Track B)
.venv/bin/python -m metron.cli export-harbor \
  --family multiband_photonic_thermal_rf_metasurface \
  --track whitebox_multifidelity --out-dir /tmp/harbor_demo

# Run unified 4-layer closed-loop evolution (--dry-run or live codex exec)
.venv/bin/python -m metron.cli evolve --dry-run --evolve-outer --out-dir /tmp/evolve_demo

# Run unified parallel resumable multi-arm benchmark
.venv/bin/python -m metron.cli benchmark --dry-run --workers 4 --resume --include-outer-ab --out-dir /tmp/bench_demo
```

### Three Official Pipelines (`pipelines/`)
1. **`pipelines/generate.py`**: Unified Dual-Track Harbor `TaskOracle` generator (`--pack metamaterials|pde_topology|open`, `--mode engines|whitebox-2d|seed-grounded|paper-free`, `--track`, `--export-harbor`, `--codex-audit`, `--run-ruler`).
2. **`pipelines/evolve.py`**: Unified 4-layer Metron closed-loop runner (Signal 1 Verifier + Signal 2 OO Inner + Optional `--evolve-outer` Signal 3 Meta-Evolution).
3. **`pipelines/benchmark.py`**: Unified parallel resumable (`--workers`, `--resume`, `--dry-run`) 10-arm benchmark + Mimic-Human + Side Bonus + optional `O_0 vs O_1` Meta-Val A/B.

---

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/
```
