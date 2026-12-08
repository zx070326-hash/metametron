# Metron — Unified Scientific RSI (`v3 Evolution Engine × v4.4 Epistemic Substrate`)

Metron unifies the **4-Layer Guarded Scientific RSI Evolution Engine (`v3`)** and the **Epistemic Environment & Verification Substrate (`v4.4`)** around a single Harbor v1.0 + Filesystem-First Archive closed loop:
- **`v3` Evolution Engine** (`src/metron/{kernel,verifier,actor,evolution,loop}/`): Immutable `MetronArchive` TCB, two-timescale `EvolvingVerifier` ($V_t$), OO `Inner-Harness` ($A_t$) with hooked memory, falsifiable `skills/` micro-contracts, and AST-compiled `tools/`, `SIM Casebook`-guided `Outer-Harness` ($O_t$) under Dual-Pool (`INCUBATING` stepping-stone vs paired counterfactual `ACTIVE` Trunk) ratchets, plus **Delta-Event Hysteresis Sleep Consolidation & Two-Tier `Domain -> base_v0` Meta-Compounding** (`sleep_consolidation.py`).
- **`v4.4` Epistemic Environment & Verification Substrate** (`packs/<domain>/{public,solver,private}` + `src/metron/dualpack/`): Shared whitebox physics `commons`, cross-domain byte-identical `LawCourt` tracking universal bounds (`L-xxxx`) and reachable attainment frontiers (`s*`), write-verified `LawBook` (`witness` dominance coverage `U(W)`, deductive `red_line`, `failure_region`), read-only numeric capability boundary `solver/VIEW.json` (`coverage_boundary` & `slice_boundary`), and **`2/3` Frontier + `<= 1/3` Anchor-Twist-Tighten Escalated Consolidation** Harbor task synthesis (`harbor_bridge.py`).

> **Authoritative Architecture Specification**: [`docs/METRON_V5_UNIFIED_ARCHITECTURE.md`](docs/METRON_V5_UNIFIED_ARCHITECTURE.md)  
> *(Lineage design records: [`docs/METRON_V3_DESIGN.md`](docs/METRON_V3_DESIGN.md) · [`docs/METRON_V4_DUAL_DOMAIN.md`](docs/METRON_V4_DUAL_DOMAIN.md) · [`docs/METRON_V44_LAW_LOOP.md`](docs/METRON_V44_LAW_LOOP.md))*

---

## Architecture & Directory Map

```text
metron/
├── docs/
│   ├── METRON_V5_UNIFIED_ARCHITECTURE.md  # Authoritative v5 unified spec (v3 Engine × v4.4 Substrate)
│   └── METRON_V3_DESIGN.md / METRON_V4_DUAL_DOMAIN.md / METRON_V44_LAW_LOOP.md
├── packs/                                 # Asymmetric Progressive-Disclosure Domain Packs
│   ├── metamaterials/{public,solver,private}  # Planar/2D EM absorbers: whitebox TMM, LawCourt, 12 Golden Seeds
│   ├── acoustics/{public,private}             # Planar acoustic absorbers: byte-identical LawCourt & quad
│   └── pde_topology/{public,private}          # Continuum PDE / skfem multiphysics topology seeds & engines
├── pipelines/                             # Official Top-Level Entrypoints
│   ├── run_generation.py                  # Unified Gen g -> Gen g+1 closed loop (<= 95 L: harbor_bridge <-> loop.{generation,sleep_consolidation})
│   ├── generate.py                        # Dual-Track Harbor v1.0 TaskOracle synthesis & G1-G5 audit
│   ├── evolve.py                          # 4-Layer RSI runner (Signal 1 Verifier + Signal 2 Inner + Signal 3 Outer)
│   └── benchmark.py                       # Parallel resumable 10-arm benchmark + Mimic-Human + Side Bonus
├── src/metron/
│   ├── cli.py                             # Unified CLI (<= 280 L): packs, check-solvers, generate, export-harbor, evolve, benchmark
│   ├── core/                              # Domain-agnostic Harbor v1.0 specs, digests, types, agent adapters
│   ├── packs/loader.py                    # Minimal 3-tier pack loader (<= 180 L; zero solver access to private/)
│   ├── dualpack/                          # v4.4 LawBook, dominance U(W), VIEW.json, Casebook, harbor_bridge.py (2/3 Frontier + 1/3 Anchor-Twist-Tighten)
│   ├── kernel/archive.py                  # Layer 0 Immutable TCB Archive, ACTIVE Trunk & 3-slot INCUBATING ratchets
│   ├── verifier/                          # Layer 4c EvolvingVerifier (T1 conformal router, T2 taste checkers, T3 BT)
│   ├── actor/                             # OO BaseInnerHarness, memory_hooks.py, 4-section skill_contract.py
│   ├── evolution/                         # OuterHarnessOptimizer (SIM Casebook + VERSE) & OuterHarnessEvolver (5-canary)
│   ├── loop/                              # generation.py (<= 260 L), sleep_consolidation.py (<= 250 L) & rsi_loop.py (<= 250 L)
│   ├── baselines/                         # 10 unified academic comparison & ablation arms on Harbor + Archive
│   └── generator/                         # Generator-only TaskOracle synthesis, Harbor export & tamper-proof MCP server
└── tests/                                 # Full regression, AST asymmetric isolation, dual-domain LawCourt & generation suite
```

### Six-Layer Single Source of Truth (`docs/METRON_V5_UNIFIED_ARCHITECTURE.md` §2–§3)
| Layer | Location | Role & Hard Invariants |
|---|---|---|
| **0. Commons + `LawCourt` + Frontier `s*`** | `packs/<domain>/public/`, `src/metron/kernel/archive.py` | Shared physics evaluators, cross-domain byte-identical `lawcourt.py` (`L-xxxx` bounds + court-recomputed reachable frontier `s*`), append-only `MetronArchive` (`OOB == 0`). |
| **1. Hooked Memory** | `<pack_or_solver>/knowledge/laws.jsonl`, `thin_mem.md` | 0-prompt-tax lifecycle hooks (`memory_hooks.py`): `Pre-Solve` `U(W)` exact/rescaled dominance short-circuit or `warm_start.json`; `Pre-Oracle` deductive `red_line` gate; write-verified `commons_hash`-bound cards; `thin_mem.md <= 1200` chars. |
| **2. Skill (`skills/`)** | `inner_harnesses/*/skills/<id>/SKILL.md`, `actor/skill_contract.py` | Guide-never-command 4-section falsifiable micro-contracts (`<= 40` lines: `when`, `hypothesis`, `falsify_if`, `provenance`); `0` activation inside `U(W)`, `<= 1` mutual exclusion, append-only budget, 4-state *SkillPlumber* attribution. |
| **3. Tool (`tools/`, `policies/`)** | `inner_harnesses/*/{tools,policies}/*.py` | Stdlib AST cluster detection across `>= 3` `scratch/*.py` episodes compiles deterministic tools (`< 5s self_test()` + timeout/NaN guards) and enforces **Reverse-Slimming** of parent `SKILL.md`. |
| **4. Three-Way Decoupled Verification** | `tests/verify_candidate.py`, `public/scripts/lawcourt.py`, `src/metron/verifier/` | Frozen per-task `TaskOracle` ($O_x$) × universal bound/frontier `LawCourt` × two-timescale phase-locked `EvolvingVerifier` ($V_t$, frozen intra-generation; inter-generation Consistency Ratchet). |
| **5. 2nd-Order `SIM Casebook`, Dual-Pool & Sleep Meta-Compounding** | `archive/{casebook.jsonl,sleep_state.json}`, `evolution/outer_harness.py`, `loop/sleep_consolidation.py` | Blocks repeated falsified mutations; pairs 3-slot `INCUBATING` stepping stones (`TTL=2`) with paired `ACTIVE` Trunk (`FGT == 0`, `OOB == 0`); hysteresis sleep (`min_gap=2, max_gap=5`) runs 4-step 0-Oracle pruning/compaction, pyrrhic `scratch -> Tool` distillation, failure-region-guarded grafting/merge, and AST domain-decoupled `Domain -> base_v0` Meta promotion. |

---

## Official Pipelines & CLI

### Four Official Pipelines (`pipelines/`)
1. **`pipelines/run_generation.py`**: Unified multi-generation closed-loop runner (`Gen g -> Gen g+1`) bridging `v4.4` substrate (`2/3` `"own"` Frontier + `<= 1/3` `"consolidation_escalated"` **Anchor-Twist-Tighten** Harbor task synthesis with `spec_distance >= 0.12` & `scan_hint_leaks == []`, verified `LawBook`/`s*` updates, `VIEW.json` refresh) and `v3` `metron.loop.{generation,sleep_consolidation}`.
2. **`pipelines/generate.py`**: Dual-Track Harbor `TaskOracle` benchmark generator (`--pack metamaterials|pde_topology|open`, `--mode engines|whitebox-2d|seed-grounded|paper-free`, `--track`, `--export-harbor`, `--codex-audit`, `--run-ruler`).
3. **`pipelines/evolve.py`**: 4-layer RSI runner (Signal 1 `EvolvingVerifier` + Signal 2 OO `Inner-Harness` + optional `--evolve-outer` Signal 3 Meta-Evolution).
4. **`pipelines/benchmark.py`**: Parallel resumable (`--workers`, `--resume`, `--dry-run`) 10-arm comparison & ablation suite (`B0_Bare`..`B5_Orchestrate`, `Abl_V0`, `Abl_PromptV`, `Abl_NoRecert`, `Ours_DualEvolution`) + Mimic-Human & Side Bonus exports.

### CLI & Quickstart
```bash
# Run unified multi-generation closed loop (2/3 Frontier + 1/3 Anchor-Twist-Tighten + Hysteresis Sleep)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generation.py --domain metamaterials --generations 4 --tasks-per-gen 3 --dry-run
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generation.py --domain acoustics --generations 3 --tasks-per-gen 3 --dry-run

# Discover Tier 1 Domain Packs & probe installed physics solvers
.venv/bin/python -m metron.cli packs
.venv/bin/python -m metron.cli check-solvers

# Export a validated Harbor v1.0 task, run 4-layer evolution, or run the 10-arm benchmark
.venv/bin/python -m metron.cli export-harbor \
  --family multiband_photonic_thermal_rf_metasurface \
  --track whitebox_multifidelity --out-dir /tmp/harbor_demo
.venv/bin/python -m metron.cli evolve --dry-run --evolve-outer --out-dir /tmp/evolve_demo
.venv/bin/python -m metron.cli benchmark --dry-run --workers 4 --resume --include-outer-ab --out-dir /tmp/bench_demo
```

---

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/
```
