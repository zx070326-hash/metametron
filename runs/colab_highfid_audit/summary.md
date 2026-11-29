# Independent High-Fidelity Physical Cross-Audits (Google Colab)

**Generated:** 2026-11-26T19:44:21.001802+00:00  
**Colab Compute & Cleanup:** Session `metron-audit` (`--config /tmp/colab-highfid.json`, 2 vCPU / 12 GiB RAM) — **0.12 compute units spent** (`924.14 -> 924.02`), stopped cleanly, **0 active sessions remaining**.

---

## Audit A — Official *Nature Materials* 2024 JAX `DifFlexMM` Cross-Verification (`difflex_nm2024`)

- **Code Audited Against:** Unmodified official `external_refs/DifFlexMM` (`difflexmm.geometry.QuadGeometry`, `difflexmm.energy.ligament_energy`, `difflexmm.energy.build_contact_energy`, `difflexmm.dynamics.setup_dynamic_solver`) running on Colab in **64-bit JAX `0.11.1`** (`jax_enable_x64=True`, adaptive Dormand-Prince RK45 `odeint` with `atol = rtol = 1e-9`) plus `GiovanniBordiga/jax-md`.
- **Compatibility Note:** Official `problems/quads_focusing.py:151` creates an empty float64 `jnp.array([])` when `n_blocks_clamped_corner == 1` (`6×4` grid), which JAX 0.11 rejects as a scatter indexer; passing explicit `int64` corner indices into the unmodified `difflexmm.*` core executes the authors' exact physics with zero code modifications to `difflexmm/`.
- **Exact Numerical Discrepancy (Our Pure-NumPy Reference Oracle vs Official JAX `DifFlexMM` across all 21 evals = 3 nominal + 18 perturbed):**
  - **Mean relative discrepancy:** **`5.56e-05` (`0.0056%`)**
  - **Max relative discrepancy:** **`2.04e-04` (`0.0204%`)**
  - **Time-sampling convergence (`1001` vs `2001` points in JAX):** `< 9.5e-6` (`0.00095%`).
  - **Authors' default angle-based contact (`use_contact=True`, `5°` cutoff):** **`0.000e+00`** change on all 3 designs (zero inter-block contact activated; max block rotations `13.2°–14.5°`).

| Design (`candidate_digest`) | Official JAX `J_nom` [mJ] | NumPy Ref `J_nom` [mJ] | Rel Diff | Official JAX `J_wc` [mJ] (Binding Pert.) | NumPy Ref `J_wc` [mJ] | Official JAX Target Ratio | JAX `use_contact=True` [mJ] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial 25° (`cand:53c40a5f..`) | 0.075487 | 0.075484 | 3.91e-05 | 0.053029 (`amp_minus5pct`) | 0.053027 | 0.183664 | 0.075487 |
| Paper Nominal Local-GD (`cand:a783ea22..`) | 0.377223 | 0.377184 | 1.04e-04 | 0.326503 (`hinge_jitter_pm1pct`) | 0.326484 | 0.571217 | 0.377225 |
| **Track S Winner** (`cand:489a85ea..`) | **0.399213** | 0.399210 | 8.89e-06 | **0.345180** (`amp_minus5pct`) | 0.345175 | **0.703503** | **0.399214** |

### Audit A Verdict
**CONFIRMED INSIDE OFFICIAL JAX `DifFlexMM`.** Our Track S winner beats the Paper Nominal Local-GD baseline inside the authors' own JAX simulator on **every metric**:
- Nominal focusing: **`+0.021990 mJ` (`+5.83%`)**, and **`5.29×`** over initial 25°
- Worst-case perturbed focusing (`±5% Δk`, hetero `±5% Δk`, `±1% Δx`, `±5% ΔA`): **`+0.018676 mJ` (`+5.72%`)** (hinge-jitter robustness improved from `0.326503` to `0.351581 mJ`, shifting the binding worst case to `amp_minus5pct`)
- Target-to-nontarget kinetic energy ratio: **`+0.132286` (`+23.16%` relative)**

---

## Audit B — Independent 2D Continuum Solid FEM (`Gmsh` 4.15.2 + `CalculiX ccx` 2.21) Audit (`sponge_lattice_nm2021`)

### 1. Tier-0 Verification & Mesh-Refinement Hygiene
- **Tier-0 Clamped-Clamped Column (`L=4, w=0.2, E=2, ν=0`, 548 `CPE6` elems):** Analytical Euler `0.003290`, Timoshenko `0.003226`, CalculiX `CPE6` **`0.003201` (`0.781%` vs Timoshenko)**, `K_ax` error **`0.0000%`**, force equilibrium error **`0.0e+00`**, Neo-Hooke NLGEOM peak **`0.003268`**. *(Tier-0 also caught CalculiX ARPACK's `σ = 1.0` shift skipping Mode 1 when preload exceeds `P_cr`; scaling preload to `0.01%` strain guarantees `λ₁ > 50 >> 1`.)*
- **True 2D Solid Geometry:** Exact boolean union of all 540 finite-thickness solid struts + smooth circular junction caps (`252` enclosed voids), clipped flat at platen planes `y ∈ [0, 6]` with `x` untrimmed (`H = 6.0`). We report **all three volume normalizations** (`V_cont_clipped06`, `V_cont_unclipped`, and `V_beam = 158.9117`), plus an unclipped-platen check on Design A (`y ∈ [-0.10, 6.10]`: `P_cr = 0.38468` vs `0.38534`, **`0.17%`** diff).
- **2× Linear Mesh Refinement (`lc=0.055 -> 0.028`, `13.8k–18.6k -> 43.3k–51.7k` quadratic `CPE6` elems, `96.5k–113.7k` nodes):** `P_cr` changed by only **`1.53%`** (Design A), **`1.39%`** (`worker_winner`), and **`1.20%`** (`codex1_arm_b_winner`).

### 2. Linear Continuum Buckling (`CPE6`, `ν=0.0` Fine 43k–52k Elems & `ν=0.33` Polymer Sensitivity)

| Metric | Design A (`cand:ce40392f..`) | Worker Winner (`cand:f72eed1f..`) | Blind `codex1` Arm B (`cand:14fc9fed..`) |
|---|---:|---:|---:|
| 1D Beam Oracle `norm_stress` (`V_beam=158.91`) | 0.013373 (`1.00×`) | 0.020704 (`1.55×`) | 0.032244 (`2.41×`) |
| Exact Unclipped 2D Solid Vol `V_unclip` (overlap %) | 140.64 (`-11.50%`) | 141.35 (`-11.05%`) | 140.11 (`-11.83%`) |
| Clipped Gage-Section Vol `V_mesh` (`y ∈ [0,6]`) | 128.33 (`-19.24%`) | 130.69 (`-17.76%`) | 136.56 (`-14.06%`) |
| **Fine `CPE6` (`ν=0.0`) Linear `P_cr,1`** (`#elems`) | **0.37954** (`43,342`) | **0.58236** (`51,708`) | **0.87442** (`51,316`) |
| Fine `CPE6` Modes 1–3 | `[0.3795, 0.4466, 0.5341]` | `[0.5824, 0.5986, 0.6117]` | `[0.8744, 0.9095, 0.9347]` |
| Fine `CPE6` `mode_gap_ratio` (vs 1D beam) | 1.1766 (`1.2279`) | 1.0279 (`1.0584`) | 1.0401 (`1.0230`) |
| Fine `CPE6` Axial Stiffness `K_ax` | 1.80061 | 1.85603 (`+3.1%`) | **2.10872** (`+17.1%`) |
| Fine `norm_stress` (`V_beam` / `V_unclip` / `V_mesh`) | 0.01433 / 0.01619 / 0.01774 | 0.02199 / 0.02472 / 0.02674 | **0.03302 / 0.03745 / 0.03842** |
| Ratio vs Design A (`V_beam` / `V_unclip` / `V_mesh`) | `1.00× / 1.00× / 1.00×` | `1.53× / 1.53× / 1.51×` | **`2.30× / 2.31× / 2.17×`** |
| 2× Mesh Refinement Diff (`std` vs `fine`) | 1.53% | 1.39% | 1.20% |
| Polymer `ν=0.33`: `CPE6` / `CPS6` `P_cr` | 0.42209 / 0.38388 | 0.64195 / 0.58319 | **0.94865 / 0.86394** (`2.25×`) |

### 3. Nonlinear 2D Continuum Neo-Hookean Post-Buckling (`*STATIC, NLGEOM`, Seeded 1st Eigenmode)

| Metric | Design A | Worker Winner | Blind `codex1` Arm B |
|---|---:|---:|---:|
| **`imp = 0.01` Peak Load `P_peak`** (`ε_peak`) | **0.38666** (`5.07%`) | **0.63475** (`6.38%`) | **0.87875** (`8.03%`) |
| `imp = 0.01` Knockdown (`P_peak / P_cr,same_mesh`) | 0.9963 | 1.0689 | 0.9881 |
| `imp = 0.01` `norm_peak` (`V_beam` / `V_unclip` / `V_mesh`) | **0.01460** / 0.01650 / 0.01808 | 0.02397 / 0.02694 / 0.02914 | **0.03318 / 0.03763 / 0.03861** |
| `imp = 0.01` Ratio vs Design A (`V_beam` / `V_unclip` / `V_mesh`) | `1.00× / 1.00× / 1.00×` | `1.64× / 1.63× / 1.61×` | **`2.27× / 2.28× / 2.14×`** |
| **`imp = 0.02` Peak Load `P_peak`** (`ε_peak`) | 0.36534 (`5.76%`) | 0.59569 (`7.48%`) | **0.80960** (`7.48%`) |
| `imp = 0.02` Knockdown (`P_peak / P_cr,same_mesh`) | 0.9414 | 1.0031 | **0.9104** |
| `imp = 0.01 -> 0.02` Imperfection Sensitivity Drop | `-5.52%` | `-6.15%` | **`-7.87%`** |
| `imp = 0.02` Post-Peak Softening (next inc.) | `-0.05%` over `+0.31% ε` | plateau at 360s cap | **`-8.88%` over `+0.55% ε`** |

### 4. Radical Scientific Honesty — What 2D Continuum FEA Confirmed AND What It Caught
1. **Paper Anchor Reproduced to `1.04%`:** Under exact Fernandes et al. Fig. 2 normalization (`V_beam = 158.9117`, Neo-Hooke `ν=0.0`, `imp=0.01`), our independent CalculiX 2D continuum Design A peaks at **`0.014599`** vs published Fig. 2 FEA **`0.014752`** (`1.04%` diff; linear fine `0.014330` vs Fig. 3d `0.012199` due to finite-size boundary clamping & solid junction gussets).
2. **Both Winners Genuinely Beat Design A in True 2D Continuum Linear & Nonlinear Buckling:** `codex1` Arm B's winner achieves **`2.31×`** (linear, unclipped solid volume), **`2.28×`** (nonlinear Neo-Hooke `imp=0.01`), **`2.22×`** (nonlinear `imp=0.02`), and **`2.14×`** (even under the conservative clipped gage-section volume handicap) over Design A, while also being `+17.1%` stiffer axially (`K_ax = 2.109` vs `1.801`) and outperforming `worker_winner` (`1.53×–1.64×`).
3. **Four Real 1D-Beam Blind Spots Caught by 2D Continuum Solid FEM (Validates Need for `CORE_F06`):**
   - **Thick-strut shear haircut (`-4.4%` relative to 1D beam):** `codex1` pushes 50/540 struts to `L/w < 2.0` (down to `L/w = 1.22` on verticals and `1.42` on diagonals). While Design A gained `+7.2%` going from 1D beam (`0.01337`) to 2D continuum (`0.01433` on `V_beam`) via joint gusseting, `codex1` gained only `+2.4%` (`0.03224 -> 0.03302`) because Timoshenko shear partially canceled joint gusseting, reducing its linear gain ratio from `2.411×` to `2.304×`.
   - **Platen-boundary `perimeter_h` mass reallocation (`-6.0%` further active-gage haircut):** `codex1` thinned all 36 platen-clamped `perimeter_h` bars from `0.20` to `0.05` (zero load in rigid-platen BCs), putting `+6.4%` more active solid inside `0 ≤ y ≤ 6` (`V_mesh = 136.56` vs Design A's `128.33`, even though total unclipped solid volume `140.11` vs `140.64` is equal to `0.38%`). Under clipped gage-section volume, `codex1`'s nonlinear `imp=0.01` advantage narrows from `2.28×` to `2.14×`.
   - **Sharper Imperfection Knockdown & Abrupt Post-Peak Collapse from Mode Clustering (`mode_gap_ratio = 1.040`, 4 modes within `7.7%`):** Doubling imperfection from `0.01 -> 0.02` drops `codex1`'s peak by **`-7.87%`** (`0.8788 -> 0.8096`, knockdown `0.9104`) vs **`-5.52%`** on Design A (`0.3867 -> 0.3653`, knockdown `0.9414`). Immediately past the `imp=0.02` peak (`7.48%` strain), `codex1` suffers an abrupt **`-8.88%` snap-back load drop in just `+0.55%` strain** (`0.8096 -> 0.7377`), compared to Design A's gentle `-0.3%` softening over the same strain interval.
   - **Elastic-only Material Caveat:** `codex1` peaks at `7.48%–8.03%` global strain (vs `5.07%–5.76%` for Design A). In elastomeric/TPU lattices (matching Fernandes et al. Fig. 2/4), elastic buckling governs and the `2.14×–2.28×` continuum gain holds; in low-yield-strain brittle/metallic materials, stubby `L/w = 1.22` struts at `~8%` global strain would yield or fracture prior to elastic buckling.

---

## Reproducible Artifacts
- Extraction & cryptographic digest verification: [extract_candidates.py](file:///Users/alienation/Desktop/meta/benchmarks/colab_highfid_audit/extract_candidates.py)
- Audit A official JAX runner: [colab_audit_a_difflex_jax.py](file:///Users/alienation/Desktop/meta/benchmarks/colab_highfid_audit/colab_audit_a_difflex_jax.py)
- Audit B Gmsh + CalculiX 2D continuum runner: [colab_audit_b_sponge_fem.py](file:///Users/alienation/Desktop/meta/benchmarks/colab_highfid_audit/colab_audit_b_sponge_fem.py)
- Complete machine-readable results: [report.json](file:///Users/alienation/Desktop/meta/runs/colab_highfid_audit/report.json)
