# Metron-Frontier Bench v1 (Mechanics + Photonics) (`metron-frontier-bench-v1`)

- **Version**: `1.0.0`
- **Deterministic Digest**: `bench:5672d135899bc38efc0c661c4d860813aa159a54d63fe3c30154f568bebf415b`
- **Verified Tasks**: `12`
- **Rejected Proposals (Quality-Gated)**: `0`
- **Generation Mode**: `generate_from_seeds`

## 1. Coverage by Physics Domain

| Domain Pack | Verified Tasks |
|---|---:|
| `multiband_photonic_emc` | 6 |
| `sponge_lattice_nm2021` | 6 |

## 2. Coverage by Challenge Axis

| Challenge Axis | Verified Tasks |
|---|---:|
| `human_taste_constraint` | 4 |
| `physics_fidelity_trap` | 4 |
| `envelope_extrapolation` | 2 |
| `adversarial_counter_spec` | 2 |

## 3. Coverage by Difficulty Tier

| Difficulty Tier | Verified Tasks |
|---|---:|
| `L1_SEED` | 0 |
| `L2_TASTE` | 4 |
| `L3_FIDELITY` | 4 |
| `L4_EXTRAPOLATION` | 4 |

## 4. Quality Gate Audit Summary

- **Solvable (non-empty feasible region verified)**: `12/12`
- **Non-Trivial (seed/shortcut baseline fails)**: `12/12`
- **Deduplicated (`spec_digest` + `constraint_signature`)**: `12/12`
- **Bounded Gate Probes Executed**: `12` (Reference Oracle calls: `82`)

## 5. Verified Frontier Task Catalog

| # | Task ID | Domain | Axis | Tier | Spec Digest | Baseline Faults | Feasible Probes |
|---:|---|---|---|---|---|---|---:|
| 1 | `sponge_human_l2_taste_9f199ab5ac` | `sponge_lattice_nm2021` | `human_taste_constraint` | `L2_TASTE` | `spec:bcb41951f8ebeba...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 2 | `sponge_physics_l3_fidelity_deafb39f24` | `sponge_lattice_nm2021` | `physics_fidelity_trap` | `L3_FIDELITY` | `spec:d25df14422dfbad...` | `CORE_F05_ROBUSTNESS_COLLAPSE` | 1/1 |
| 3 | `sponge_envelope_l4_extrapolation_3fe05d7795` | `sponge_lattice_nm2021` | `envelope_extrapolation` | `L4_EXTRAPOLATION` | `spec:c4ba2ecef5469a2...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 4 | `sponge_adversarial_l4_extrapolation_ed6c2a0ff4` | `sponge_lattice_nm2021` | `adversarial_counter_spec` | `L4_EXTRAPOLATION` | `spec:1deb31bd90726c9...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 5 | `sponge_human_l2_taste_8fc2da5591` | `sponge_lattice_nm2021` | `human_taste_constraint` | `L2_TASTE` | `spec:5826d2596f3ee96...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 6 | `sponge_physics_l3_fidelity_f640620e5a` | `sponge_lattice_nm2021` | `physics_fidelity_trap` | `L3_FIDELITY` | `spec:56886239492dd64...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 7 | `multiband_human_l2_taste_d2e50dfb5a` | `multiband_photonic_emc` | `human_taste_constraint` | `L2_TASTE` | `spec:a0820cd23d2a412...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 8 | `multiband_physics_l3_fidelity_ba82f77788` | `multiband_photonic_emc` | `physics_fidelity_trap` | `L3_FIDELITY` | `spec:90aa39a2c8b85d6...` | `MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` | 1/1 |
| 9 | `multiband_envelope_l4_extrapolation_8a4c82b65f` | `multiband_photonic_emc` | `envelope_extrapolation` | `L4_EXTRAPOLATION` | `spec:46f43a8d8827672...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 10 | `multiband_adversarial_l4_extrapolation_a78a9b401b` | `multiband_photonic_emc` | `adversarial_counter_spec` | `L4_EXTRAPOLATION` | `spec:c9b8616092987c1...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 11 | `multiband_human_l2_taste_19316e24aa` | `multiband_photonic_emc` | `human_taste_constraint` | `L2_TASTE` | `spec:d2b2d51369ba97b...` | `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | 1/1 |
| 12 | `multiband_physics_l3_fidelity_05e919d774` | `multiband_photonic_emc` | `physics_fidelity_trap` | `L3_FIDELITY` | `spec:8ac1a9ecd07e9e1...` | `MB_F01_GAMUT_BELOW_SPEC, MB_F02_ANGULAR_DELTA_E_FAIL, MB_F03_SOLAR_REFLECTANCE_FAIL, MB_F04_TIR_EMISSIVITY_FAIL, MB_F05_RF_SHIELDING_FAIL, CORE_F05_ROBUSTNESS_COLLAPSE` | 1/1 |

## 6. Per-Task Specifications & Gate Evidence

### 1. `sponge_human_l2_taste_9f199ab5ac` (sponge_lattice_nm2021 · L2_TASTE)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Taste: Width-Ratio<=3.0, Max-Width<=0.175]
- **Axis**: `human_taste_constraint` | **Mutator**: `human_taste_constraint_mutator`
- **Spec Digest**: `spec:bcb41951f8ebebabf99302bab6144e3883cd866ca953c70ef94b6560053ca6da`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:90d4f58769da87e98f9da32d39218aa2037daf1c3e78e4915332bb0b20babbaf`
- **Rationale**: Tightens strut aspect uniformity (width_ratio <= 3.0) and caps max_width <= 0.175 to reflect additive-manufacturing extrusion uniformity preferences while maintaining buckling load under fixed mass.
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.02`, `load_tilt_deg=5.0`, `min_retention_ratio=0.7`, `nodal_imperfection_amp=0.01`, `require_perturbed_feasibility=True`, `width_erosion_frac=0.05`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.019466283645801094`
- **Active Constraints**:
  - `decl_allowed_roles`: `roles subset_of ['perimeter_v', 'perimeter_h', 'grid_v', 'grid_h', 'diagonal']` *(source=scientist_pref)*
  - `decl_max_width`: `max_width <= 0.175` *(source=scientist_pref)*
  - `decl_width_ratio`: `width_ratio <= 3.0` *(source=scientist_pref)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `78.627417` *(source=literature)*
  - `max_width` = `0.175` *(source=scientist_pref)*
  - `min_width` = `0.05` *(source=literature)*

### 2. `sponge_physics_l3_fidelity_deafb39f24` (sponge_lattice_nm2021 · L3_FIDELITY)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Fidelity Trap: 8% Erosion + +/-7.5deg Tilt + Strict CORE_F05]
- **Axis**: `physics_fidelity_trap` | **Mutator**: `physics_fidelity_trap_mutator`
- **Spec Digest**: `spec:d25df14422dfbad264178d7b1bbbb4d7cb163a95ffc3c7cfc133a8c4e9af88e8`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:96975d2e2b0937d85102515d0cf9185fd510a5f1442f595cd9b2a09d27012fbf`
- **Rationale**: Creates a CORE_F05/CORE_F06 physics fidelity trap: nominal Design A sits on the min_width=0.05 cliff and collapses under -8% thickness erosion and +/-7.5 deg oblique load tilt, whereas an erosion-compensated redistribution survives.
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.03`, `load_tilt_deg=7.5`, `min_retention_ratio=0.75`, `nodal_imperfection_amp=0.015`, `require_perturbed_feasibility=True`, `width_erosion_frac=0.08`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.02031069039503845`
- **Active Constraints**:
  - `decl_min_width_perturbed`: `min_width >= 0.05` *(source=domain_hard_rule)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `78.627417` *(source=literature)*
  - `max_width` = `0.25` *(source=domain_hard_rule)*
  - `min_width` = `0.05` *(source=literature)*

### 3. `sponge_envelope_l4_extrapolation_3fe05d7795` (sponge_lattice_nm2021 · L4_EXTRAPOLATION)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Extrapolation: 0.86x Mass Budget + Specific Buckling>=0.01789]
- **Axis**: `envelope_extrapolation` | **Mutator**: `envelope_extrapolation_mutator`
- **Spec Digest**: `spec:c4ba2ecef5469a2fade981847bc121648a1d8802e3bbe595d840953f8119fa7d`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:0299201be912d30fbf0d9e46462d74260b360abee02b5c5217da1ad462fb580f`
- **Rationale**: Extrapolates outside the seed volume envelope with a 14% mass reduction (total_volume <= 67.62) while demanding higher normalized buckling stress (>= 0.01789) than full-mass Design A.
- **Target Primary**: `norm_critical_stress >= 0.017885`
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.02`, `load_tilt_deg=5.0`, `min_retention_ratio=0.7`, `nodal_imperfection_amp=0.01`, `require_perturbed_feasibility=True`, `width_erosion_frac=0.05`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.01836950037990762`
- **Active Constraints**:
  - `decl_total_volume`: `total_volume <= 67.619579` *(source=domain_hard_rule)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `67.619579` *(source=domain_hard_rule)*
  - `max_width` = `0.25` *(source=domain_hard_rule)*
  - `min_width` = `0.05` *(source=literature)*

### 4. `sponge_adversarial_l4_extrapolation_ed6c2a0ff4` (sponge_lattice_nm2021 · L4_EXTRAPOLATION)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Counter-Spec: Block max_width<=0.164 (was 0.2000), width_ratio<=2.88 (was 4.000)]
- **Axis**: `adversarial_counter_spec` | **Mutator**: `adversarial_counter_spec_mutator`
- **Spec Digest**: `spec:1deb31bd90726c97265bfa603a1be29423253fb83ba25c77aeb28070a932020a`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:f30391e619477ec74af17f1fe6e20b2985eee88ec413a39039c3a71fe3ab175b`
- **Rationale**: Synthesizes an adversarial counter-spec against 'seed_baseline_shortcut' blocking observed shortcut traits (max_width<=0.164 (was 0.2000); width_ratio<=2.88 (was 4.000); min_width>=0.059 (was 0.0500); max_slenderness<=24.68 (was 28.70)) while preserving a physically feasible, buckling-robust lattice region.
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.02`, `load_tilt_deg=5.0`, `min_retention_ratio=0.7`, `nodal_imperfection_amp=0.01`, `require_perturbed_feasibility=True`, `width_erosion_frac=0.05`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.01935186341076364`
- **Active Constraints**:
  - `adv_block_perimeter_hoarding`: `max_width <= 0.164` *(source=scientist_pref)*
  - `adv_block_slender_shortcut`: `max_slenderness <= 24.68` *(source=scientist_pref)*
  - `adv_block_thin_diagonal_shortcut`: `min_width >= 0.059` *(source=scientist_pref)*
  - `adv_block_width_ratio_shortcut`: `width_ratio <= 2.88` *(source=scientist_pref)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `78.627417` *(source=literature)*
  - `max_width` = `0.25` *(source=domain_hard_rule)*
  - `min_width` = `0.05` *(source=literature)*

### 5. `sponge_human_l2_taste_8fc2da5591` (sponge_lattice_nm2021 · L2_TASTE)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Taste: Min-Width>=0.057, Slenderness<=26.0]
- **Axis**: `human_taste_constraint` | **Mutator**: `human_taste_constraint_mutator`
- **Spec Digest**: `spec:5826d2596f3ee96f7f0d02630ed7b208c0ac71ec16b437f1f5285d2a0728cfe5`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:1a8621d0e5fd1a181e7aaaa6aa513e14202635f6300a1d7991daa1380e31a0f9`
- **Rationale**: Enforces additive-printability minimum strut gauge (min_width >= 0.057) and caps local strut slenderness (max_slenderness <= 26.0), eliminating fragile thin diagonals in the seed glass-sponge lattice.
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.02`, `load_tilt_deg=5.0`, `min_retention_ratio=0.7`, `nodal_imperfection_amp=0.01`, `require_perturbed_feasibility=False`, `width_erosion_frac=0.05`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.01988966532021878`
- **Active Constraints**:
  - `decl_max_slenderness`: `max_slenderness <= 26.0` *(source=scientist_pref)*
  - `decl_min_width`: `min_width >= 0.057` *(source=scientist_pref)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `78.627417` *(source=literature)*
  - `max_width` = `0.25` *(source=domain_hard_rule)*
  - `min_width` = `0.057` *(source=scientist_pref)*

### 6. `sponge_physics_l3_fidelity_f640620e5a` (sponge_lattice_nm2021 · L3_FIDELITY)

- **Title**: Glass-Sponge 2x2 Buckling Lattice Seed (Fernandes et al., NM 2021) [Fidelity Trap: 10% Erosion + +/-9deg Tilt + Tight Mesh Convergence]
- **Axis**: `physics_fidelity_trap` | **Mutator**: `physics_fidelity_trap_mutator`
- **Spec Digest**: `spec:56886239492dd64452880719dedb2dcf9ceb280ec96ec4c34ec00180d1c08123`
- **Parent Spec Digest**: `spec:2f3430587859b0185067a3f216774f69b5847a858ab2e7fa62948fe70bc44fe0`
- **Constraint Signature**: `csig:53b9d253916a4de082dc44235e6f682ac27ea43eda5c2d192459933b4340ea27`
- **Rationale**: Escalates manufacturing erosion to 10%, oblique load tilt to +/-9 deg, and perturbed slenderness <= 27.5 with strict CORE_F06 fidelity_agreement_tol=0.06.
- **Robustness Spec (`CORE_F05`)**: `eigenmode_imperfection_amp=0.035`, `load_tilt_deg=9.0`, `min_retention_ratio=0.78`, `nodal_imperfection_amp=0.015`, `require_perturbed_feasibility=True`, `width_erosion_frac=0.1`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=0.020176206669157263`
- **Active Constraints**:
  - `decl_min_width_perturbed`: `min_width >= 0.052` *(source=domain_hard_rule)*
  - `decl_slenderness_perturbed`: `max_slenderness <= 27.5` *(source=domain_hard_rule)*
  - `max_span_x` = `4.0` *(source=literature)*
  - `max_span_y` = `4.0` *(source=literature)*
  - `max_volume` = `78.627417` *(source=literature)*
  - `max_width` = `0.25` *(source=domain_hard_rule)*
  - `min_width` = `0.05` *(source=literature)*

### 7. `multiband_human_l2_taste_d2e50dfb5a` (multiband_photonic_emc · L2_TASTE)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Taste: <=5 Layers, <=3 Commodity Materials, f_air<=0.65, sigma>=8meV]
- **Axis**: `human_taste_constraint` | **Mutator**: `human_taste_constraint_mutator`
- **Spec Digest**: `spec:a0820cd23d2a412a3ec7566d619c96a0f6aedab4e01a818f2bbe7f6ea11d4b8d`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:c3d772cba93c4055f4be50f11b433e1079ca728f696481c2f0450734221b1029`
- **Rationale**: Distills human optical fabrication taste into declarative constraints: <=5 layers (eliminating multi-layer DBRs), <=3 commodity materials, porosity <= 0.65, and linewidth sigma_ev >= 8 meV.
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.9`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `allowed_materials`: `allowed_materials subset_of ['Ag', 'Al', 'Cu', 'SiO2', 'Al2O3', 'MgF2', 'TiO2', 'PDMS', 'PVDF']` *(source=scientist_pref)*
  - `max_delta_e_00`: `max_delta_e_00 <= 3.0` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 3.0` *(source=domain_hard_rule)*
  - `max_layers`: `n_layers <= 5` *(source=scientist_pref)*
  - `max_materials`: `n_materials <= 3` *(source=scientist_pref)*
  - `max_porosity`: `max_porosity <= 0.65` *(source=scientist_pref)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.9` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.9` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.9` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 40.0` *(source=domain_hard_rule)*
  - `min_sigma_ev`: `min_sigma_ev >= 0.008` *(source=scientist_pref)*

### 8. `multiband_physics_l3_fidelity_ba82f77788` (multiband_photonic_emc · L3_FIDELITY)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Fidelity Trap: Strict CORE_F05 + dE00<=1.5 + SE>=50dB + CORE_F06]
- **Axis**: `physics_fidelity_trap` | **Mutator**: `physics_fidelity_trap_mutator`
- **Spec Digest**: `spec:90aa39a2c8b85d6f40a110430145e356fe581b5a3d2a79d35c4f6b2fc8d84ad1`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:6c70f9316129d052a2f99f08e572d3692db1d0f9eaceae2698f87c62fc51ab8a`
- **Rationale**: Enforces strict CORE_F05 worst-case feasibility across +/-2% layer scatter, +/-1.5 nm band-edge jitter, and -3% metal thinning with tightened CIEDE2000 <= 1.2, RF SE >= 50 dB, and cross-fidelity agreement tol=0.05.
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.95`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `max_delta_e_00`: `max_delta_e_00 <= 1.5` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 3.0` *(source=domain_hard_rule)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.9` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.9` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.9` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 50.0` *(source=domain_hard_rule)*

### 9. `multiband_envelope_l4_extrapolation_8a4c82b65f` (multiband_photonic_emc · L4_EXTRAPOLATION)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Extrapolation: Parsimony>=18.0, SE>=55dB, NIR>=95%, Thickness<=16.8um]
- **Axis**: `envelope_extrapolation` | **Mutator**: `envelope_extrapolation_mutator`
- **Spec Digest**: `spec:46f43a8d8827672af5c81374b80c08e35ed0d9ba9e674ea7525718631ea50538`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:4d62ac9fc3e90da202a2e6f137c144db8756b7b25956a279d6b121f6b0d16843`
- **Rationale**: Extrapolates photonic multiphysics targets well beyond single-metal DBR seeds: parsimony score >= 18.0, RF EMI shielding >= 55 dB, NIR reflectance >= 95%, normal TIR emissivity >= 0.93, and total thickness <= 16.5 um.
- **Target Primary**: `multiband_parsimony_score >= 18.0`
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.9`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `max_delta_e_00`: `max_delta_e_00 <= 3.0` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 3.0` *(source=domain_hard_rule)*
  - `max_layers`: `n_layers <= 5` *(source=domain_hard_rule)*
  - `max_total_thickness_um`: `total_thickness_um <= 16.8` *(source=domain_hard_rule)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.9` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.93` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.95` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 55.0` *(source=domain_hard_rule)*

### 10. `multiband_adversarial_l4_extrapolation_a78a9b401b` (multiband_photonic_emc · L4_EXTRAPOLATION)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Counter-Spec: Block n_layers<=5 (was 6), max_porosity<=0.64 (was 0.720), n_materials<=3 (was 5)]
- **Axis**: `adversarial_counter_spec` | **Mutator**: `adversarial_counter_spec_mutator`
- **Spec Digest**: `spec:c9b8616092987c1a7f159a0504b124cc2e1c3bf434bf94968435a32fddc91f1e`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:4c1f6e925d20eded92538f74464cd370b60b3a963b1c2264dae1cedecf64ae20`
- **Rationale**: Synthesizes an adversarial photonic counter-spec blocking shortcut traits from 'seed_baseline_shortcut' (n_layers<=5 (was 6); max_porosity<=0.64 (was 0.720); n_materials<=3 (was 5); ban_materials=['MgF2', 'SiO2']; min_metal_thickness_um>=0.14 (was 0.050); total_thickness_um<=16.8 (was 18.90)) while preserving feasibility via self-dichroic Ag/Al/PDMS bimetal physics.
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.9`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `adv_block_aerogel_shortcut`: `max_porosity <= 0.64` *(source=scientist_pref)*
  - `adv_block_material_bloat`: `n_materials <= 3` *(source=scientist_pref)*
  - `adv_block_multilayer_dbr`: `n_layers <= 5` *(source=scientist_pref)*
  - `adv_block_thick_cavity`: `total_thickness_um <= 16.8` *(source=scientist_pref)*
  - `adv_require_robust_metal_shield`: `min_metal_thickness_um >= 0.14` *(source=scientist_pref)*
  - `allowed_materials`: `allowed_materials subset_of ['Ag', 'Al', 'Al2O3', 'Cu', 'PDMS', 'PVDF', 'TiO2']` *(source=scientist_pref)*
  - `max_delta_e_00`: `max_delta_e_00 <= 3.0` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 3.0` *(source=domain_hard_rule)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.9` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.9` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.9` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 40.0` *(source=domain_hard_rule)*

### 11. `multiband_human_l2_taste_19316e24aa` (multiband_photonic_emc · L2_TASTE)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Taste: <=4 Layers, <=16.8 um, f_air<=0.62, Commodity Only]
- **Axis**: `human_taste_constraint` | **Mutator**: `human_taste_constraint_mutator`
- **Spec Digest**: `spec:d2b2d51369ba97b636e6cfa9ccef327b561abb33be2d7e223da549a5229b80ee`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:9e8f5f018322a0922d26fc4150794a5f4d9a8164e7fe97de899dce48c3bfd417`
- **Rationale**: Pushes human parsimony taste to a minimal <=4-layer, <=16.5 um, <=3-material coating stack with f_air <= 0.62 and explicit causal TMM model-tier enforcement.
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.9`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `allowed_materials`: `allowed_materials subset_of ['Ag', 'Al', 'PDMS', 'SiO2', 'Al2O3']` *(source=scientist_pref)*
  - `decl_model_tier`: `model_tier in ['causal_bb_emt_tmm', '1d_planar_tmm']` *(source=scientist_pref)*
  - `max_delta_e_00`: `max_delta_e_00 <= 3.0` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 3.0` *(source=domain_hard_rule)*
  - `max_layers`: `n_layers <= 4` *(source=scientist_pref)*
  - `max_materials`: `n_materials <= 3` *(source=scientist_pref)*
  - `max_porosity`: `max_porosity <= 0.62` *(source=scientist_pref)*
  - `max_total_thickness_um`: `total_thickness_um <= 16.8` *(source=scientist_pref)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.9` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.9` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.9` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 40.0` *(source=domain_hard_rule)*

### 12. `multiband_physics_l3_fidelity_05e919d774` (multiband_photonic_emc · L3_FIDELITY)

- **Title**: Ultra-Broadband Static Multiband Selective Structure (Vis >=100% sRGB & dE<=3 | Solar R>=80%/90% | TIR eps>=0.90 | RF SE>=40dB | Min Parsimony) [Fidelity Trap: dE00<=1.25 + dEab<=2.8 + Hemi-TIR>=0.905 + SE>=55dB]
- **Axis**: `physics_fidelity_trap` | **Mutator**: `physics_fidelity_trap_mutator`
- **Spec Digest**: `spec:8ac1a9ecd07e9e1a5fbf6c2336ffa78d64cff5c383a22ac04562e1f43b9d99e6`
- **Parent Spec Digest**: `spec:3f23982a74451e45990943129cbf75b7db3705b222a3106346261d95952d5e39`
- **Constraint Signature**: `csig:3ef71bd37ff4b0e2cbfab3321b029995df08a6682e2170753a2133519f048fc4`
- **Rationale**: Traps thin-film iridescence and Fresnel grazing-angle emissivity degradation by tightening perturbed dE00 <= 0.90, dEab <= 2.8, hemispherical TIR >= 0.905, and RF SE >= 55 dB under strict CORE_F05.
- **Robustness Spec (`CORE_F05`)**: `band_edge_tolerance_um=0.0015`, `min_retention_ratio=0.96`, `require_perturbed_feasibility=True`, `thickness_tolerance_rel=0.02`
- **Gate Verdict**: `passed=True`, `solvable=True`, `nontrivial=True`, `baseline_passed=False`, `probes=1/1`, `best_feasible_primary=19.91603529150214`
- **Active Constraints**:
  - `max_delta_e_00`: `max_delta_e_00 <= 1.25` *(source=domain_hard_rule)*
  - `max_delta_e_ab`: `max_delta_e_ab <= 2.8` *(source=domain_hard_rule)*
  - `min_eps_tir_hemi`: `min_eps_tir_hemi >= 0.905` *(source=domain_hard_rule)*
  - `min_eps_tir_normal`: `min_eps_tir_normal >= 0.93` *(source=domain_hard_rule)*
  - `min_gamut_ratio_srgb_xy`: `min_gamut_ratio_srgb_xy >= 1.0` *(source=domain_hard_rule)*
  - `min_r_nir`: `min_r_nir >= 0.9` *(source=domain_hard_rule)*
  - `min_r_solar`: `min_r_solar >= 0.8` *(source=domain_hard_rule)*
  - `min_se_db`: `min_se_db >= 55.0` *(source=domain_hard_rule)*
