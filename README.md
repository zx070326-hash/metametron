# METRON v2 + Generator v3

**3-Layer Dual-Evolution Scientific RSI (`Human -> Verifier -> Actor`) & Dual-Track Harbor Metamaterial Benchmark Generator.**

---

## Architecture Overview

Metron v2 cleanly separates domain-agnostic scientific recursive self-improvement from open-world physics task synthesis:

1. **Artifact 1 · Generator v3 (`src/metron/generator/`)**
   - **Dual-Track Benchmark Split**:
     - **Track A (`whitebox_multifidelity`)**: 100% transparent literature-cited `public_materials.json` + executable `low_fidelity_baseline.py` + multi-fidelity reality gap against full-wave/high-fidelity physics.
     - **Track B (`blackbox_discovery`)**: Sealed black-box oracle discovery via parent-owned stdio MCP (`blackbox_mcp.py`).
   - **8 Built-In High-Fidelity Engines (`src/metron/generator/engines/`)**:
     - 6 Frontier v2 engines (`multiband_emc`, `photothermal_rcwa`, `viscoelastic_psv`, `architected_3d_truss`, `bistable_multimode`, `grazing_flow_acoustic`)
     - 2 Track A White-Box 2D Full-Wave `torcwa` RCWA engines (`rcwa_2d_whitebox`: `wb2d_01_human_mil_03_angular_thermal`, `wb2d_02_human_rad_01_adaptive_cooler`)
   - **Autonomous Open-World Synthesis (`codex_auditor.py`, `golden_seeds.py`)**: `seed_grounded` (including all 6 Human-Scientist grand challenges) + `paper_free_autonomous`, gated by 5-Gate physical audit (`verifier_audit.py`), AST structural deduplication (`dedup.py`), live community solver cross-validation (`external_solvers.py`: `torcwa`, `skfem`), and `laude-institute/harbor` v1.0 packaging (`harbor_export.py`).

2. **Artifact 3 · Human-Mimicking 3-Tier Compilable Hybrid Verifier (`src/metron/verifier/`)**
   - **T1 (`PhysicsEnvelopeRule`)**: Hard metrology faults, perturbed feasibility, box + ellipsoidal trust regions, and Mondrian conformal multi-fidelity residual bounds.
   - **T2 (`TastePredicate`)**: Deterministic executable human-taste predicates (declarative + AST-whitelisted pure `expr`) compiled via Consistency Ratchet (`evolver.py`).
   - **T3 (`PreferenceWeights`)**: Calibrated Bradley-Terry preference ranker with Fisher uncertainty active querying.
   - **Side-Bonus Exports (`model_export.py`)**: Model Judgment Bench, DPO/SDPO distillation packs, and RLVR reward functions.

3. **Artifact 2 · 3-Substrate Signal-Routed Actor Harness (`src/metron/actor/`)**
   - Strictly factorized `Exec-Tools` / `Exec-Policy` / capped `Thin-Mem` substrates (`harness.py`, `runtime.py`, `router.py`, `evolver.py`).
   - Non-stationary verifier shift handling via `CapitalRecertifier` (`recertify.py`), white-box `HarnessDiffReport`, `FGT == 0` regression gate (`diff_audit.py`), and 5 academic self-evolving baselines (`src/metron/baselines/`).

4. **Layer 3 · Thin Emergent RSI Loop (`src/metron/loop/`)**
   - Lean `<= 250`-line closed-loop coordinator (`rsi_loop.py`) chaining Signal 1 (`Human -> Verifier`), Signal 2 (`Verifier -> Actor`), and `FrontierBlindspotSignal` back to Generator v3 (`rsi_bridge.py`), plus the 10-arm benchmark protocol (`benchmark_protocol.py`).

---

## Repository Structure

```text
├── docs/
│   ├── BENCHMARK_GENERATOR_SPEC.md
│   ├── DUAL_EVOLUTION_CONTRACT.md
│   └── metron_v2_architecture.html
├── pipelines/
│   ├── run_generator.py          # Unified Generator v3 CLI (engines / whitebox-2d / seed-grounded / paper-free)
│   └── run_rsi_benchmark.py      # 10-arm Dual-Domain Real-Physics RSI Benchmark (Exp 1 / 2a / 2b / 3)
├── src/metron/
│   ├── cli.py                    # Lean v2 CLI (generate, export-harbor, dual-evolve, benchmark-rsi, check-solvers)
│   ├── core/                     # Shared domain-agnostic primitives (digest.py, types.py)
│   ├── verifier/                 # 3-Tier Compilable Hybrid Verifier & Signal 1 Evolver
│   ├── actor/                    # 3-Substrate Actor Harness, Signal Router, Recertifier & Runtime
│   ├── baselines/                # 5 canonical self-evolving baselines + Cold-Start + PromptJudge
│   ├── loop/                     # Thin <=250-line Emergent RSI coordinator & benchmark protocol
│   └── generator/                # Generator v3 (Harbor v1.0, Dual-Track, Public Materials, Audits, Probes)
│       └── engines/              # 6 Frontier v2 engines + 2D White-Box torcwa RCWA engine + base contract
└── tests/                        # 6 focused verification suites (100% domain-isolation + RSI + Generator v3)
```

---

## Quick Start

```bash
# 1. Inspect installed physics solvers (torcwa, skfem, ...) and built-in engines
.venv/bin/python -m metron.cli check-solvers

# 2. Run the full 10-arm Dual-Domain Real-Physics RSI Benchmark
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_rsi_benchmark.py --eval-budget 3 --seed 2026

# 3. Synthesize & export Generator v3 benchmarks (with validated Harbor v1.0 packaging)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generator.py \
  --mode engines --families multiband_photonic_thermal_rf_metasurface \
  --track whitebox_multifidelity --export-harbor --out-dir runs/gen_demo

# 4. Run 2D White-Box full-wave torcwa RCWA synthesis + Codex audit + 900s ruler
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python pipelines/run_generator.py \
  --mode whitebox-2d --track whitebox_multifidelity \
  --export-harbor --codex-audit --run-ruler --ruler-timeout 900 --out-dir runs/wb2d_demo

# 5. Export a single built-in engine directly to Harbor v1.0 via CLI
.venv/bin/python -m metron.cli export-harbor \
  --family multiband_photonic_thermal_rf_metasurface \
  --track whitebox_multifidelity --out-dir /tmp/harbor_demo

# 6. Run the full verification suite
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/
```

---

## Collaboration & Write Access Policy

- This is a **Public Repository** — feel free to inspect, cite, and reproduce all code, benchmarks, and protocols.
- **Direct push / collaborator write access to `main` is by invitation only** from repository owner `@zx070326-hash`; external contributions are welcome via **Fork + Pull Request** or **Issues**.
