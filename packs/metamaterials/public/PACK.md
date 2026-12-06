---
name: Computational Metamaterials & Multiphysics Metasurfaces
domain_id: metamaterials
summary: Causal dispersive optics, 2D torcwa RCWA, thermal-RF metasurfaces, mechanical and aeroacoustic lattices.
allowed_solvers: ["numpy", "scipy", "torch", "torcwa", "skfem"]
auditor_role: senior computational metamaterials physicist
synthesizer_role: computational metamaterials physicist and inverse-design benchmark author
---

# Computational Metamaterials Public Domain Pack

> **Progressive Disclosure**: Read this Tier 2 reference on demand. Do **not** paste raw JSON tables into prompts — inspect `assets/materials.json` or import `scripts/materials_lib.py` directly from Python.

## Core Physical Conventions

1. **Time-Harmonic & Passivity Sign Convention**
   - Optical/EM convention: `exp(-i * omega * t)` (`n_complex = n + i * k` with `n >= 0`, `k >= 0`, passive `Im(eps) >= 0`).
   - Note: if using `exp(+j * omega * t)` in RF transmission-line formulas, conjugate consistently so passive attenuation stays strictly decaying and energy conservation `R + T + A = 1` holds identically (`0 <= R, T, A <= 1`).
   - Photon energy: `E_eV = 1.239841984 / lambda_um`.

2. **Causal Dispersion & Thin-Film Corrections**
   - **Drude-Lorentz Metals & TCOs**: `eps(E) = eps_inf - wp^2 / (E^2 + i*gamma_eff*E) + sum_j f_j*w0_j^2 / (w0_j^2 - E^2 - i*g_j*E)`.
   - **Fuchs-Sondheimer Ultrathin Metal Scattering** (`d < 30 nm`): `gamma_eff = gamma * fs_factor(d_nm)` where `fs_factor(d) = 1 + 0.375*(1 - p_spec)*(mfp/d_eff) + 0.18*(mfp/d_eff)^1.25`, `d_eff = max(d_nm, 1.5)`. Bulk Drude constants mispredict both optical loss and RF sheet resistance.
   - **Sellmeier + Reststrahlen Phonon Dielectrics**: UV Sellmeier term plus IR Lorentz phonon oscillators (`SiO2`, `Si3N4`, `Al2O3`, `SiC`, `ZnS`, `BaF2`, `PVDF`, `PDMS`).
   - **Thermochromic Mott Mixing (`VO2`, `W_VO2`)**: Smooth logistic metallic volume fraction `f_m(T)` combined via symmetric 3D Bruggeman effective-medium equation selecting the passive root `Im(eps_eff) >= 0`.
   - **Full-Wave & Multiphysics Fidelity**: Oblique TE/TM Parratt/Redheffer TMM, 2D periodic `torcwa` RCWA (`order=[2,2]`), 3D Timoshenko/corotational frames, viscoelastic P-SV 4x4 S-matrix, and grazing-flow multi-mode aeroacoustics.

3. **SI & Engineering Units**
   - Wavelengths: `um` (optical/IR), layer thicknesses: `nm` or `um`, frequencies: `Hz` or `GHz`, temperatures: `deg C` or `K`, stresses/moduli: `MPa`/`GPa`, density: `kg/m^3`.
   - Always check worst-case fabrication tolerance corners (thickness drift, CD bias, etch depth, oblique angles) before spending oracle evaluations.

## Public Asset & Script Directory Index (Tier 3 — Load On Demand)

- `assets/materials.json` — Complete literature-cited catalog of 38 optical, thermal-IR, phase-change, electrochromic, RF, and mechanical metamaterial constituents with exact citations and dispersion formulas.
- `scripts/materials_lib.py` — Standalone executable helper (`load_materials_catalog`, `get_public_material`, `list_public_materials`, `eval_optical_permittivity`, `fuchs_sondheimer_factor`, `export_public_materials_json`, `render_public_materials_python_literal`).

## Commons (v4): white-box physics, bounds, invariants, shared vocabulary

This `public/` directory is the **commons** of the dual-pack design: everything here is
white-box and readable by both the task generator and the solver. Black-box physics never
lives here. Each side keeps its own evolving pack (generator: `private/`, solver: `solver/`).

- `assets/ontology.json` — coordinate vocabulary (physics family, task type, bound proximity, band ratio, thickness/λ, mechanisms, assumptions). Index every note, skill and episode by these names.
- `assets/rf_absorber_materials.json` — causal, passive RF constituents (foam, FR4-like, Debye lossy dielectric, two Lorentz ferrites) plus resistive-sheet range; static values feed the Rozanov bound.
- `scripts/tmm_whitebox.py` — transfer-matrix solver for (ε, μ) layers and resistive sheets, oblique TE/TM, PEC-backed or open; causal Debye/Lorentz helpers; `self_test()`.
- `scripts/bounds.py` — Rozanov / Kirchhoff / Yablonovitch bounds, each with its assumption set; `rozanov_bound_proximity` gives the task coordinate η.
- `scripts/invariants.py` — passivity, power balance, and executable checks that a design really violates a named assumption.
