# Open-World Hard Metamaterial Frontier Benchmark v1 (`metamat_open_world_hard_v1`)

- **Version**: `1.0.0`
- **Benchmark Digest**: `owbench:7fea44ed6584fc6f52cf6fadb6885e63bb829bcb256cdfacdeb0882858338bc2`
- **Verified Tasks**: `4`
- **Rejected / Deduplicated Proposals**: `0`
- **Leakage Control**: Public `benchmark.json` contains **zero** witness parameters; existence proofs are isolated in `sealed_witnesses.json`.

## 1. Coverage by Metamaterial Subdomain

| Subdomain | Tasks |
|---|---:|
| `acoustic_phononic` | 2 |
| `mechanical_architected` | 1 |
| `thermal_radiative` | 1 |

## 2. Objective Difficulty Tier Distribution

| Tier | Tasks |
|---|---:|
| `T1_FOUNDATION` | 2 |
| `T2_INTERMEDIATE` | 0 |
| `T3_HARD` | 0 |
| `T4_FRONTIER` | 2 |

## 3. Five-Gate Verifier Audit & Difficulty Calibration

- **5-Gate Audit Pass Rate**: `4/4`
- **Mean Bare-LLM Pass@k**: `0.375`
- **Mean Uniform-Random Pass Rate**: `0.0000`
- **Mean Escalation Rounds**: `1.00`

## 4. Task Roster

| Task ID | Subdomain | Tier | Bare Pass@k | Random Pass | Simple-Opt Gap | Perturb Drop | Escalations | 5-Gate |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `owm_001_phononic_bandgap_1d` | `acoustic_phononic` | `T1_FOUNDATION` | 1.00 (k=2) | 0.000 | 1.0000 | 0.042 | 2 | PASS |
| `owm_002_thermal_photonic_selective_stack` | `thermal_radiative` | `T1_FOUNDATION` | 0.50 (k=2) | 0.000 | 1.0889 | 0.018 | 2 | PASS |
| `owm_003_auxetic_reentrant_lattice` | `mechanical_architected` | `T4_FRONTIER` | 0.00 (k=2) | 0.000 | 0.9268 | 0.352 | 0 | PASS |
| `owm_004_ventilated_acoustic_metasurface` | `acoustic_phononic` | `T4_FRONTIER` | 0.00 (k=2) | 0.000 | 0.1244 | 0.024 | 0 | PASS |

### `owm_001_phononic_bandgap_1d` — Robust 4-Layer Elastic Phononic Bandgap Laminate (143.5 kHz)

- **Subdomain**: `acoustic_phononic` · **Tier**: `T1_FOUNDATION` · **Digest**: `owtask:f6c912c052683d3c0e5d10eeb5359be1e771ebcdd98f1e72694dd146a38bbf0a`
- **Concepts**: `bloch_floquet_tmm`, `phononic_stopband`, `stiffness_density_pareto`, `minmax_thickness_robustness`, `bloch_bragg_laminate`, `phononic_crystal`, `bloch_floquet`, `dual_band_stealth_thermal_camouflage`
- **Literature Anchors**: Rytov (1956) Acoustical properties of a thinly laminated medium; Hussein et al., Appl. Mech. Rev. 66 (2014); Hussein et al., Appl. Mech. Rev. 66, 040802 (2014); Multispectral Thermal-Optical Metasurfaces (Light: Science & Applications / Nature Photonics 2024-2026)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0406

### `owm_002_thermal_photonic_selective_stack` — Oblique-Stable 6-Layer Dispersive Thermal-Photonic Stack (8.0-12.7 um)

- **Subdomain**: `thermal_radiative` · **Tier**: `T1_FOUNDATION` · **Digest**: `owtask:85036c8cbf3ad86b860c6c5ce31c5b01407f28e496303eeda33264c5bb409e87`
- **Concepts**: `fresnel_parratt_tmm`, `radiative_cooling`, `phonon_polariton_emissivity`, `oblique_angle_robustness`, `dispersive_radiative_cooler`, `fresnel_tmm`, `phonon_polariton`, `discrete_lab_catalog_minlp`, `discrete_catalog`, `minlp`
- **Literature Anchors**: Raman et al., Nature 515, 540-544 (2014); Fan & Li, Nature Photonics 16, 182-190 (2022); Raman et al., Nature 515, 540-544 (2014); Fan & Li, Nat. Photonics 16 (2022); Sigmund & Maute, Struct. Multidisc. Optim. 48, 1031-1055 (2013)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0485

### `owm_003_auxetic_reentrant_lattice` — Buckling-Resistant Rib-Reinforced Auxetic Lattice (sigma_comp = 3.8 MPa)

- **Subdomain**: `mechanical_architected` · **Tier**: `T4_FRONTIER` · **Digest**: `owtask:7e1632ef3466c11f95cb441960786a6df4180b356f03e154b4140bddc98932f9`
- **Concepts**: `auxetic_negative_poisson`, `timoshenko_homogenization`, `euler_engesser_buckling`, `strut_erosion_robustness`, `chiral_coupled_compression_twist`, `aero_acoustic_low_drag_liner`
- **Literature Anchors**: Gibson & Ashby, Cellular Solids (1997); Lakes, Annu. Rev. Mater. Res. 47, 63-81 (2017); Chiral & Micropolar Architected Metamaterials (Science / Nature Communications 2024-2025); Ventilated Broadband Acoustic Metasurface Liners (Nat. Commun. / Sci. Adv. 2024-2025)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0147

### `owm_004_ventilated_acoustic_metasurface` — Ultra-Subwavelength Ventilated Acoustic Metasurface (376-1050 Hz)

- **Subdomain**: `acoustic_phononic` · **Tier**: `T4_FRONTIER` · **Digest**: `owtask:5e486b1db9cb0f922f9a4e3627166fa92c6575da5826547b7d02d0dda8d2b128`
- **Concepts**: `ventilated_acoustic_metasurface`, `maa_stinson_thermoviscous`, `coiled_space_fabry_perot`, `subwavelength_packing`, `ventilated_subwavelength_acoustic_absorber`, `aero_acoustic_low_drag_liner`
- **Literature Anchors**: Ghaffarivardavagh et al., Phys. Rev. B 99, 024302 (2019); Maa, J. Acoust. Soc. Am. 104, 2861 (1998); Broadband Ventilated Subwavelength Acoustic Metamaterials (PRL / Nat. Commun. / Adv. Mater. 2024-2025); Ventilated Broadband Acoustic Metasurface Liners (Nat. Commun. / Sci. Adv. 2024-2025)
- **Audit Evidence**: G1=True, G2=True, G3=True, G4=True, G5=True, witness_margin=0.0298

