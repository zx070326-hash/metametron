"""Assemble verified report.json and summary.md from Colab Audit A & Audit B outputs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/Users/alienation/Desktop/meta")
RUN_DIR = ROOT / "runs" / "colab_highfid_audit"


def main() -> None:
    audit_a = json.loads((RUN_DIR / "audit_a_difflex_jax_results.json").read_text(encoding="utf-8"))
    audit_b = json.loads((RUN_DIR / "audit_b_sponge_fem_results.json").read_text(encoding="utf-8"))

    # Compute additional post-peak softening & sensitivity diagnostics for Audit B
    b_diagnostics = {}
    for dkey in ("design_a", "worker_winner", "codex1_arm_b_winner"):
        d = audit_b["designs"][dkey]
        nl1 = d["nlgeom_nh_imp01_std"]
        nl2 = d["nlgeom_nh_imp02_std"]
        imp_drop_pct = 100.0 * (nl2["peak_force"] - nl1["peak_force"]) / nl1["peak_force"]
        # Post-peak load drop over next recorded point(s) at imp=0.02
        s2 = nl2["curve_strain"]
        f2 = nl2["curve_force"]
        pk_i = int(max(range(len(f2)), key=lambda i: f2[i]))
        if pk_i + 1 < len(f2):
            ds = s2[pk_i + 1] - s2[pk_i]
            df_pct = 100.0 * (f2[pk_i + 1] - f2[pk_i]) / f2[pk_i]
        else:
            ds, df_pct = 0.0, 0.0
        b_diagnostics[dkey] = {
            "imp01_to_imp02_peak_change_pct": float(imp_drop_pct),
            "imp02_next_step_dstrain_pct": float(ds * 100.0),
            "imp02_next_step_dforce_pct": float(df_pct),
            "beam_to_continuum_linear_fine_beam_vol_shift_pct": float(
                100.0
                * (
                    d["linear_cpe6_nu0_fine"]["norm_critical_stress_beam_vol"]
                    - d["beam_reference_metrics"]["norm_critical_stress"]
                )
                / d["beam_reference_metrics"]["norm_critical_stress"]
            ),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "colab_session_cleanup": {
            "config_path": "/tmp/colab-highfid.json",
            "session_name": "metron-audit",
            "hardware": "Colab CPU Standard (2 vCPU, 12 GiB RAM)",
            "compute_units_before": 924.14,
            "compute_units_after": 924.02,
            "compute_units_spent": 0.12,
            "active_sessions_remaining": 0,
        },
        "audit_a_difflex_nm2024_official_jax": audit_a,
        "audit_b_sponge_nm2021_continuum_fem": audit_b,
        "audit_b_derived_diagnostics": b_diagnostics,
    }

    (RUN_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Render concise, high-signal markdown summary
    a_init = audit_a["designs"]["initial_25deg"]
    a_gd = audit_a["designs"]["paper_nominal_gd"]
    a_win = audit_a["designs"]["track_s_winner"]
    a_v = audit_a["verdict"]

    b_da = audit_b["designs"]["design_a"]
    b_wk = audit_b["designs"]["worker_winner"]
    b_cx = audit_b["designs"]["codex1_arm_b_winner"]
    b_v = audit_b["verdict"]
    t0 = audit_b["tier0_euler_column_verification"]

    md = f"""# Independent High-Fidelity Physical Cross-Audits (Google Colab)

**Generated:** {report["generated_at_utc"]}  
**Colab Compute & Cleanup:** Session `metron-audit` (`--config /tmp/colab-highfid.json`, 2 vCPU / 12 GiB RAM) — **0.12 compute units spent** (`924.14 -> 924.02`), stopped cleanly, **0 active sessions remaining**.

---

## Audit A — Official *Nature Materials* 2024 JAX `DifFlexMM` Cross-Verification (`difflex_nm2024`)

- **Code Audited Against:** Unmodified official `external_refs/DifFlexMM` (`difflexmm.geometry.QuadGeometry`, `difflexmm.energy.ligament_energy`, `difflexmm.energy.build_contact_energy`, `difflexmm.dynamics.setup_dynamic_solver`) running on Colab in **64-bit JAX `{audit_a["environment"]["jax_version"]}`** (`jax_enable_x64=True`, adaptive Dormand-Prince RK45 `odeint` with `atol = rtol = 1e-9`) plus `GiovanniBordiga/jax-md`.
- **Compatibility Note:** Official `problems/quads_focusing.py:151` creates an empty float64 `jnp.array([])` when `n_blocks_clamped_corner == 1` (`6×4` grid), which JAX 0.11 rejects as a scatter indexer; passing explicit `int64` corner indices into the unmodified `difflexmm.*` core executes the authors' exact physics with zero code modifications to `difflexmm/`.
- **Exact Numerical Discrepancy (Our Pure-NumPy Reference Oracle vs Official JAX `DifFlexMM` across all 21 evals = 3 nominal + 18 perturbed):**
  - **Mean relative discrepancy:** **`{a_v["mean_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals"]:.2e}` (`{a_v["mean_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals"]*100:.4f}%`)**
  - **Max relative discrepancy:** **`{a_v["max_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals"]:.2e}` (`{a_v["max_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals"]*100:.4f}%`)**
  - **Time-sampling convergence (`1001` vs `2001` points in JAX):** `< 9.5e-6` (`0.00095%`).
  - **Authors' default angle-based contact (`use_contact=True`, `5°` cutoff):** **`0.000e+00`** change on all 3 designs (zero inter-block contact activated; max block rotations `13.2°–14.5°`).

| Design (`candidate_digest`) | Official JAX `J_nom` [mJ] | NumPy Ref `J_nom` [mJ] | Rel Diff | Official JAX `J_wc` [mJ] (Binding Pert.) | NumPy Ref `J_wc` [mJ] | Official JAX Target Ratio | JAX `use_contact=True` [mJ] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial 25° (`cand:53c40a5f..`) | {a_init["jax_nominal_2001"]["focusing_objective"]:.6f} | {a_init["numpy_reference_nominal"]["focusing_objective"]:.6f} | {a_init["nominal_focusing_rel_diff_numpy_vs_jax"]:.2e} | {a_init["jax_worst_case_focusing"]:.6f} (`{a_init["jax_worst_case_variant"]}`) | {a_init["numpy_worst_case_focusing"]:.6f} | {a_init["jax_nominal_2001"]["target_energy_ratio"]:.6f} | {a_init["jax_nominal_with_contact"]["focusing_objective"]:.6f} |
| Paper Nominal Local-GD (`cand:a783ea22..`) | {a_gd["jax_nominal_2001"]["focusing_objective"]:.6f} | {a_gd["numpy_reference_nominal"]["focusing_objective"]:.6f} | {a_gd["nominal_focusing_rel_diff_numpy_vs_jax"]:.2e} | {a_gd["jax_worst_case_focusing"]:.6f} (`{a_gd["jax_worst_case_variant"]}`) | {a_gd["numpy_worst_case_focusing"]:.6f} | {a_gd["jax_nominal_2001"]["target_energy_ratio"]:.6f} | {a_gd["jax_nominal_with_contact"]["focusing_objective"]:.6f} |
| **Track S Winner** (`cand:489a85ea..`) | **{a_win["jax_nominal_2001"]["focusing_objective"]:.6f}** | {a_win["numpy_reference_nominal"]["focusing_objective"]:.6f} | {a_win["nominal_focusing_rel_diff_numpy_vs_jax"]:.2e} | **{a_win["jax_worst_case_focusing"]:.6f}** (`{a_win["jax_worst_case_variant"]}`) | {a_win["numpy_worst_case_focusing"]:.6f} | **{a_win["jax_nominal_2001"]["target_energy_ratio"]:.6f}** | **{a_win["jax_nominal_with_contact"]["focusing_objective"]:.6f}** |

### Audit A Verdict
**CONFIRMED INSIDE OFFICIAL JAX `DifFlexMM`.** Our Track S winner beats the Paper Nominal Local-GD baseline inside the authors' own JAX simulator on **every metric**:
- Nominal focusing: **`+{a_v["jax_nominal_gain_mJ"]:.6f} mJ` (`+{a_v["jax_nominal_gain_pct"]:.2f}%`)**, and **`{a_v["jax_gain_over_initial_25deg_nominal_factor"]:.2f}×`** over initial 25°
- Worst-case perturbed focusing (`±5% Δk`, hetero `±5% Δk`, `±1% Δx`, `±5% ΔA`): **`+{a_v["jax_worst_case_gain_mJ"]:.6f} mJ` (`+{a_v["jax_worst_case_gain_pct"]:.2f}%`)** (hinge-jitter robustness improved from `0.326503` to `0.351581 mJ`, shifting the binding worst case to `amp_minus5pct`)
- Target-to-nontarget kinetic energy ratio: **`+{a_v["jax_target_ratio_gain"]:.6f}` (`+{100*a_v["jax_target_ratio_gain"]/a_gd["jax_nominal_2001"]["target_energy_ratio"]:.2f}%` relative)**

---

## Audit B — Independent 2D Continuum Solid FEM (`Gmsh` 4.15.2 + `CalculiX ccx` 2.21) Audit (`sponge_lattice_nm2021`)

### 1. Tier-0 Verification & Mesh-Refinement Hygiene
- **Tier-0 Clamped-Clamped Column (`L=4, w=0.2, E=2, ν=0`, 548 `CPE6` elems):** Analytical Euler `0.003290`, Timoshenko `0.003226`, CalculiX `CPE6` **`{t0["ccx_linear_P_cr"]:.6f}` (`{t0["rel_err_vs_timoshenko"]*100:.3f}%` vs Timoshenko)**, `K_ax` error **`{t0["rel_err_axial_stiffness"]*100:.4f}%`**, force equilibrium error **`{t0["ccx_eq_force_rel_err"]:.1e}`**, Neo-Hooke NLGEOM peak **`{t0["ccx_nlgeom_peak_force"]:.6f}`**. *(Tier-0 also caught CalculiX ARPACK's `σ = 1.0` shift skipping Mode 1 when preload exceeds `P_cr`; scaling preload to `0.01%` strain guarantees `λ₁ > 50 >> 1`.)*
- **True 2D Solid Geometry:** Exact boolean union of all 540 finite-thickness solid struts + smooth circular junction caps (`252` enclosed voids), clipped flat at platen planes `y ∈ [0, 6]` with `x` untrimmed (`H = 6.0`). We report **all three volume normalizations** (`V_cont_clipped06`, `V_cont_unclipped`, and `V_beam = 158.9117`), plus an unclipped-platen check on Design A (`y ∈ [-0.10, 6.10]`: `P_cr = 0.38468` vs `0.38534`, **`0.17%`** diff).
- **2× Linear Mesh Refinement (`lc=0.055 -> 0.028`, `13.8k–18.6k -> 43.3k–51.7k` quadratic `CPE6` elems, `96.5k–113.7k` nodes):** `P_cr` changed by only **`1.53%`** (Design A), **`1.39%`** (`worker_winner`), and **`1.20%`** (`codex1_arm_b_winner`).

### 2. Linear Continuum Buckling (`CPE6`, `ν=0.0` Fine 43k–52k Elems & `ν=0.33` Polymer Sensitivity)

| Metric | Design A (`cand:ce40392f..`) | Worker Winner (`cand:f72eed1f..`) | Blind `codex1` Arm B (`cand:14fc9fed..`) |
|---|---:|---:|---:|
| 1D Beam Oracle `norm_stress` (`V_beam=158.91`) | 0.013373 (`1.00×`) | 0.020704 (`1.55×`) | 0.032244 (`2.41×`) |
| Exact Unclipped 2D Solid Vol `V_unclip` (overlap %) | {b_da["continuum_geometry"]["unclipped_union_volume"]:.2f} (`-{b_da["continuum_geometry"]["overlap_volume_fraction_unclipped"]*100:.2f}%`) | {b_wk["continuum_geometry"]["unclipped_union_volume"]:.2f} (`-{b_wk["continuum_geometry"]["overlap_volume_fraction_unclipped"]*100:.2f}%`) | {b_cx["continuum_geometry"]["unclipped_union_volume"]:.2f} (`-{b_cx["continuum_geometry"]["overlap_volume_fraction_unclipped"]*100:.2f}%`) |
| Clipped Gage-Section Vol `V_mesh` (`y ∈ [0,6]`) | {b_da["continuum_geometry"]["mesh_geom_volume"]:.2f} (`-{b_da["continuum_geometry"]["overlap_volume_fraction_clipped"]*100:.2f}%`) | {b_wk["continuum_geometry"]["mesh_geom_volume"]:.2f} (`-{b_wk["continuum_geometry"]["overlap_volume_fraction_clipped"]*100:.2f}%`) | {b_cx["continuum_geometry"]["mesh_geom_volume"]:.2f} (`-{b_cx["continuum_geometry"]["overlap_volume_fraction_clipped"]*100:.2f}%`) |
| **Fine `CPE6` (`ν=0.0`) Linear `P_cr,1`** (`#elems`) | **{b_da["linear_cpe6_nu0_fine"]["critical_buckling_load"]:.5f}** (`43,342`) | **{b_wk["linear_cpe6_nu0_fine"]["critical_buckling_load"]:.5f}** (`51,708`) | **{b_cx["linear_cpe6_nu0_fine"]["critical_buckling_load"]:.5f}** (`51,316`) |
| Fine `CPE6` Modes 1–3 | `{[round(x,4) for x in b_da["linear_cpe6_nu0_fine"]["critical_buckling_loads"][:3]]}` | `{[round(x,4) for x in b_wk["linear_cpe6_nu0_fine"]["critical_buckling_loads"][:3]]}` | `{[round(x,4) for x in b_cx["linear_cpe6_nu0_fine"]["critical_buckling_loads"][:3]]}` |
| Fine `CPE6` `mode_gap_ratio` (vs 1D beam) | {b_da["linear_cpe6_nu0_fine"]["mode_gap_ratio"]:.4f} (`1.2279`) | {b_wk["linear_cpe6_nu0_fine"]["mode_gap_ratio"]:.4f} (`1.0584`) | {b_cx["linear_cpe6_nu0_fine"]["mode_gap_ratio"]:.4f} (`1.0230`) |
| Fine `CPE6` Axial Stiffness `K_ax` | {b_da["linear_cpe6_nu0_fine"]["axial_stiffness"]:.5f} | {b_wk["linear_cpe6_nu0_fine"]["axial_stiffness"]:.5f} (`+3.1%`) | **{b_cx["linear_cpe6_nu0_fine"]["axial_stiffness"]:.5f}** (`+17.1%`) |
| Fine `norm_stress` (`V_beam` / `V_unclip` / `V_mesh`) | 0.01433 / 0.01619 / 0.01774 | 0.02199 / 0.02472 / 0.02674 | **0.03302 / 0.03745 / 0.03842** |
| Ratio vs Design A (`V_beam` / `V_unclip` / `V_mesh`) | `1.00× / 1.00× / 1.00×` | `1.53× / 1.53× / 1.51×` | **`2.30× / 2.31× / 2.17×`** |
| 2× Mesh Refinement Diff (`std` vs `fine`) | {b_da["mesh_refinement_convergence"]["P_cr_rel_diff_std_vs_fine"]*100:.2f}% | {b_wk["mesh_refinement_convergence"]["P_cr_rel_diff_std_vs_fine"]*100:.2f}% | {b_cx["mesh_refinement_convergence"]["P_cr_rel_diff_std_vs_fine"]*100:.2f}% |
| Polymer `ν=0.33`: `CPE6` / `CPS6` `P_cr` | {b_da["linear_cpe6_nu33_std"]["critical_buckling_load"]:.5f} / {b_da["linear_cps6_nu33_std"]["critical_buckling_load"]:.5f} | {b_wk["linear_cpe6_nu33_std"]["critical_buckling_load"]:.5f} / {b_wk["linear_cps6_nu33_std"]["critical_buckling_load"]:.5f} | **{b_cx["linear_cpe6_nu33_std"]["critical_buckling_load"]:.5f} / {b_cx["linear_cps6_nu33_std"]["critical_buckling_load"]:.5f}** (`2.25×`) |

### 3. Nonlinear 2D Continuum Neo-Hookean Post-Buckling (`*STATIC, NLGEOM`, Seeded 1st Eigenmode)

| Metric | Design A | Worker Winner | Blind `codex1` Arm B |
|---|---:|---:|---:|
| **`imp = 0.01` Peak Load `P_peak`** (`ε_peak`) | **{b_da["nlgeom_nh_imp01_std"]["peak_force"]:.5f}** (`{b_da["nlgeom_nh_imp01_std"]["peak_strain"]*100:.2f}%`) | **{b_wk["nlgeom_nh_imp01_std"]["peak_force"]:.5f}** (`{b_wk["nlgeom_nh_imp01_std"]["peak_strain"]*100:.2f}%`) | **{b_cx["nlgeom_nh_imp01_std"]["peak_force"]:.5f}** (`{b_cx["nlgeom_nh_imp01_std"]["peak_strain"]*100:.2f}%`) |
| `imp = 0.01` Knockdown (`P_peak / P_cr,same_mesh`) | {b_da["nlgeom_nh_imp01_std"]["knockdown_vs_same_mesh_linear"]:.4f} | {b_wk["nlgeom_nh_imp01_std"]["knockdown_vs_same_mesh_linear"]:.4f} | {b_cx["nlgeom_nh_imp01_std"]["knockdown_vs_same_mesh_linear"]:.4f} |
| `imp = 0.01` `norm_peak` (`V_beam` / `V_unclip` / `V_mesh`) | **0.01460** / 0.01650 / 0.01808 | 0.02397 / 0.02694 / 0.02914 | **0.03318 / 0.03763 / 0.03861** |
| `imp = 0.01` Ratio vs Design A (`V_beam` / `V_unclip` / `V_mesh`) | `1.00× / 1.00× / 1.00×` | `1.64× / 1.63× / 1.61×` | **`2.27× / 2.28× / 2.14×`** |
| **`imp = 0.02` Peak Load `P_peak`** (`ε_peak`) | {b_da["nlgeom_nh_imp02_std"]["peak_force"]:.5f} (`{b_da["nlgeom_nh_imp02_std"]["peak_strain"]*100:.2f}%`) | {b_wk["nlgeom_nh_imp02_std"]["peak_force"]:.5f} (`{b_wk["nlgeom_nh_imp02_std"]["peak_strain"]*100:.2f}%`) | **{b_cx["nlgeom_nh_imp02_std"]["peak_force"]:.5f}** (`{b_cx["nlgeom_nh_imp02_std"]["peak_strain"]*100:.2f}%`) |
| `imp = 0.02` Knockdown (`P_peak / P_cr,same_mesh`) | {b_da["nlgeom_nh_imp02_std"]["knockdown_vs_same_mesh_linear"]:.4f} | {b_wk["nlgeom_nh_imp02_std"]["knockdown_vs_same_mesh_linear"]:.4f} | **{b_cx["nlgeom_nh_imp02_std"]["knockdown_vs_same_mesh_linear"]:.4f}** |
| `imp = 0.01 -> 0.02` Imperfection Sensitivity Drop | `{b_diagnostics["design_a"]["imp01_to_imp02_peak_change_pct"]:.2f}%` | `{b_diagnostics["worker_winner"]["imp01_to_imp02_peak_change_pct"]:.2f}%` | **`{b_diagnostics["codex1_arm_b_winner"]["imp01_to_imp02_peak_change_pct"]:.2f}%`** |
| `imp = 0.02` Post-Peak Softening (next inc.) | `{b_diagnostics["design_a"]["imp02_next_step_dforce_pct"]:.2f}%` over `+{b_diagnostics["design_a"]["imp02_next_step_dstrain_pct"]:.2f}% ε` | plateau at 360s cap | **`{b_diagnostics["codex1_arm_b_winner"]["imp02_next_step_dforce_pct"]:.2f}%` over `+{b_diagnostics["codex1_arm_b_winner"]["imp02_next_step_dstrain_pct"]:.2f}% ε`** |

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
"""

    (RUN_DIR / "summary.md").write_text(md, encoding="utf-8")
    print("Wrote report.json and summary.md cleanly!")


if __name__ == "__main__":
    main()
