# Compact Intrinsically-Hard Metamaterial Frontier Benchmark v1 (`metamat_intrinsic_hard_v1`)

- **Version**: `1.0.0`
- **Benchmark Digest**: `owbench:b1381f40931ed4c482cb3416430f7f07229f475a1a076f499cf053a421b9486c`
- **Verified Tasks**: `3`
- **Rejected / Deduplicated Proposals**: `0`
- **Leakage Control**: Public `benchmark.json` contains **zero** witness parameters; existence proofs are isolated in `sealed_witnesses.json`.

## 1. Coverage by Metamaterial Subdomain

| Subdomain | Tasks |
|---|---:|
| `elastodynamic_phononic` | 1 |
| `mechanical_nonlinear` | 1 |
| `photonic_diffractive` | 1 |

## 2. Objective Difficulty Tier Distribution

| Tier | Tasks |
|---|---:|
| `T1_FOUNDATION` | 0 |
| `T2_INTERMEDIATE` | 0 |
| `T3_HARD` | 0 |
| `T4_FRONTIER` | 3 |

## 3. Five-Gate Verifier Audit & Difficulty Calibration

- **5-Gate Audit Pass Rate**: `3/3`
- **Mean Bare-LLM Pass@k**: `0.000`
- **Mean Uniform-Random Pass Rate**: `0.0000`
- **Mean Escalation Rounds**: `0.00`

## 4. Task Roster

| Task ID | Subdomain | Tier | Bare Pass@k | Random Pass | Simple-Opt Gap | Perturb Drop | Escalations | 5-Gate |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `ihm_001_rcwa_diffractive_metagrating` | `photonic_diffractive` | `T4_FRONTIER` | 0.00 (k=0) | 0.000 | 0.1004 | 0.038 | 0 | PASS |
| `ihm_002_elastodynamic_psv_oblique_metamaterial` | `elastodynamic_phononic` | `T4_FRONTIER` | 0.00 (k=0) | 0.000 | 0.8669 | 0.104 | 0 | PASS |
| `ihm_003_nonlinear_bistable_snapthrough` | `mechanical_nonlinear` | `T4_FRONTIER` | 0.00 (k=0) | 0.000 | 1.1513 | 0.170 | 0 | PASS |

### `ihm_001_rcwa_diffractive_metagrating` — Dual-Layer Full-Wave Diffractive Metagrating (0.71-0.96 / 1.11-1.36 um)

- **Subdomain**: `photonic_diffractive` · **Tier**: `T4_FRONTIER` · **Digest**: `owtask:ace9a03b1e5e00f0fd4acd1ff37809a2f7ccc41ab3961f00bf58254dc3f8bf62`
- **Concepts**: `rcwa_fourier_modal`, `li_inverse_rule`, `guided_mode_resonance`, `dual_layer_metagrating`
- **Literature Anchors**: Li, J. Opt. Soc. Am. A 13, 1870-1876 (1996); Rumpf, PIER B 35, 241-261 (2011); Fan et al., J. Opt. Soc. Am. A 20, 569 (2003)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0538

### `ihm_002_elastodynamic_psv_oblique_metamaterial` — Oblique Coupled P-SV Elastodynamic Metamaterial Slab (118-172 / 221-260 kHz)

- **Subdomain**: `elastodynamic_phononic` · **Tier**: `T4_FRONTIER` · **Digest**: `owtask:2d129352a7ee2a0303c4962976ecafc3c18d01b4b3fce8240eca2c9e68f6ce11`
- **Concepts**: `coupled_psv_elastodynamics`, `oblique_mode_conversion`, `redheffer_scattering_matrix`, `nonharmonic_passband`
- **Literature Anchors**: Brekhovskikh & Godin, Acoustics of Layered Media I (1990); Rokhlin & Wang, J. Acoust. Soc. Am. 112, 822-834 (2002)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0369

### `ihm_003_nonlinear_bistable_snapthrough` — Finite-Strain Reusable Bistable Snap-Through Metamaterial Cell (W=51 mm)

- **Subdomain**: `mechanical_nonlinear` · **Tier**: `T4_FRONTIER` · **Digest**: `owtask:d75d7c9285891b4e66754374bc5285e9f23aafeef4f78166c5347428757a76e5`
- **Concepts**: `corotational_nonlinear_fem`, `bistable_snap_through`, `asymmetric_bifurcation_audit`, `elastic_energy_trapping`
- **Literature Anchors**: Qiu, Lang & Slocum, J. Microelectromech. Syst. 13, 137-146 (2004); Shan et al., Adv. Mater. 27, 4296-4301 (2015); Crisfield, Non-Linear Finite Element Analysis (1991)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0552

