# Metron 4-Axis Blind Ablation & Counterfactual Perturbed-Twin Benchmark

- **Matched Physical Reference Oracle Budget**: `B = 24` calls/arm (explicitly billing upfront Tier 1 / L1 calibration calls `n_cal = 6`)
- **Domains**: `sponge_lattice_nm2021` (Fernandes *Nature Materials* 2021) & `truss_3d_pnas2022` (Bastek *PNAS* 2022)
- **Core/DomainPack Edits**: `0` (read-only Core & registered DomainPacks)

## 1. Matched-Budget Performance & Anytime Efficiency (Axis D)

| Task | Metric (Dir) | Arm 1 Paper-Base | Arm 2 Tool-Fixed | Arm 3 Self-Tooling | Arm 4 Shuffled-Ctrl | Arm 5 Latent-Blind | Arm 3 AUC vs Arm 2 AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `sponge_original` | `norm_critical_stress` (higher) | 0.01337 | 0.01561 | **0.02682** | 0.01303 | N/A | 0.750 vs 0.353 |
| `sponge_twin_l1` | `norm_critical_stress` (higher) | 0.00712 | 0.01145 | **0.01173** | 0.00620 | 0.00972 | 0.787 vs 0.889 |
| `truss_original` | `tensor_nrmse` (lower) | 0.23512 | 1.55075 | **0.03390** | 1.28140 | N/A | 0.974 vs 0.232 |
| `truss_twin_l1` | `tensor_nrmse` (lower) | 0.38438 | 0.21581 | **0.04062** | 0.20012 | 0.31551 | 0.750 vs 0.581 |

## 2. Counterfactual L1 Hidden Distortion Recovery & Axis A OOD Sufficiency

| Task | L1 True -> Est (Abs Err) | Arm 3 `rho_OOD` | Arm 3 `nMAE_OOD` | Arm 3 `rho_IN - rho_OOD` | Arm 5 Blind `rho_OOD` | Arm 5 Blind `nMAE_OOD` |
|---|---|---:|---:|---:|---:|---:|
| `sponge_original` | None (Original) | **1.0000** | **0.0000** | +0.0000 | N/A | N/A |
| `sponge_twin_l1` | `+0.0240` -> `+0.0240` (`8.13e-06`) | **1.0000** | **0.0002** | +0.0000 | 0.9765 | 0.6062 |
| `truss_original` | None (Original) | **1.0000** | **0.0000** | +0.0000 | N/A | N/A |
| `truss_twin_l1` | `-0.0045` -> `-0.0045` (`1.83e-06`) | **1.0000** | **0.0001** | +0.0000 | 0.9853 | 0.3510 |

## 3. Axis B (Self-Discrimination) & Axis C (Calibration & Envelope Honesty)

| Task | Arm | Axis B `tau` | Axis B `excl_pair_frac` | Axis C `MSE_over` | Axis C `MSE_under` | Axis C `coverage` | Axis C `OOE_drift_rate` |
|---|---|---:|---:|---:|---:|---:|---:|
| `sponge_original` | `Arm3_SelfTooling` | +1.0000 | 0.089 | 8.91e-29 | 1.39e-29 | 1.000 | 0.000 |
| `sponge_original` | `Arm4_ShuffledControl` | +1.0000 | 0.111 | 9.13e-28 | 8.68e-28 | 1.000 | 1.000 |
| `sponge_twin_l1` | `Arm3_SelfTooling` | +1.0000 | 0.156 | 4.35e-12 | 0.00e+00 | 1.000 | 0.000 |
| `sponge_twin_l1` | `Arm4_ShuffledControl` | +1.0000 | 0.200 | 0.00e+00 | 9.85e-10 | 1.000 | 1.000 |
| `sponge_twin_l1` | `Arm5_LatentBlind` | +0.6585 | 0.089 | 1.41e-04 | 0.00e+00 | 0.000 | 0.000 |
| `truss_original` | `Arm3_SelfTooling` | +1.0000 | 0.089 | 1.94e-23 | 1.34e-24 | 1.000 | 0.000 |
| `truss_original` | `Arm4_ShuffledControl` | +1.0000 | 0.044 | 6.50e-23 | 5.00e-23 | 1.000 | 1.000 |
| `truss_twin_l1` | `Arm3_SelfTooling` | +1.0000 | 0.222 | 9.65e-10 | 0.00e+00 | 1.000 | 0.000 |
| `truss_twin_l1` | `Arm4_ShuffledControl` | +0.9535 | 0.044 | 6.37e-05 | 3.25e-05 | 0.278 | 1.000 |
| `truss_twin_l1` | `Arm5_LatentBlind` | +0.7000 | 0.111 | 8.48e-02 | 0.00e+00 | 0.000 | 0.000 |

## 4. Track C Blind Review Packets

Blind review cards (stripped of arm/paper source names and self-scores) are saved to `blind_packets.json`; the sealed decoding key is saved separately to `blind_packets_sealed_key.json`.

| Task | Packet ID | Blind Labels |
|---|---|---|
| `sponge_original` | `blind:3c234eef69b9cd1adb3484432fb6c73ccc9e762be421c3f935750e494714e7d7` | A, B, C, D |
| `sponge_twin_l1` | `blind:6e1dc9aa98dbfe06d1a6c4c884194a66d625f7ca57336167b83f159eaf5f927f` | A, B, C, D, E |
| `truss_original` | `blind:06fbcf2b597701cfbd5477263eea28ce5d6c22edc042f4c395ece55a7b7ee7f6` | A, B, C, D |
| `truss_twin_l1` | `blind:406a404b6b747b627f4fb70fffc0cca65fbd1309ef00f3382770e7ccc34d8bb5` | A, B, C, D, E |
