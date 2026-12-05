---
name: Physical PDE & Continuum Topology Optimization
domain_id: pde_topology
summary: 2D/3D continuum skfem PDE topology optimization across conjugate thermal-fluid, plane-stress mechanics, and Helmholtz acoustics.
allowed_solvers: ["numpy", "scipy", "skfem"]
auditor_role: senior computational continuum-mechanics and multiphysics PDE engineer
synthesizer_role: computational PDE physics and topology-optimization benchmark author
---

# Physical PDE & Continuum Topology Optimization Public Domain Pack

> **Progressive Disclosure**: Read this Tier 2 reference on demand. Do **not** paste raw JSON property tables into prompts — inspect `assets/constants.json` or import `scripts/pde_utils.py` directly from Python.

## Core Governing PDE Conventions

1. **SI Base Units**: `m`, `kg`, `s`, `K`, `Pa`, `W` unless explicitly suffixed (`_mm`, `_MPa`, `_GPa`, `_kPa`).
2. **Darcy-Forchheimer Thermal-Fluid Conjugate Heat Transfer**:
   - Hele-Shaw parallel-plate fluid permeability: `K_f = H_z^2 / 12`.
   - RAMP solid-fluid interpolation: `K_eff(gamma) = K_s + (K_f - K_s) * (1 - gamma) / (1 + q_K * gamma)` with `K_s = 1e-5 * K_f`.
   - Temperature-dependent dynamic viscosity: `mu(T) = mu_ref * exp(-b_visc * (T - 300) / (T - 300 + dT_ref))`.
   - Forchheimer inertial drag: `kappa_eff = K_eff / (mu(T) + rho_f * c_F * sqrt(K_eff) * |u|)`.
   - Exact global conservation: Darcy mass balance `Vdot_in == Vdot_out` and First Law energy balance `Q_in == Q_out_advected` (2D `skfem` P1 FEM + SUPG streamline stabilization).
3. **2D Isotropic Plane-Stress Elasticity**:
   - `lambda = E * nu / (1 - nu^2)`, `mu = E / (2 * (1 + nu))`, SIMP `E_eff(rho) = E_min + (E - E_min) * rho^p`.
   - von Mises stress: `sigma_vm = sqrt(s_xx^2 - s_xx*s_yy + s_yy^2 + 3*s_xy^2)`.
4. **2D Time-Harmonic Acoustic Helmholtz**:
   - `-div(grad(p) / rho_eff) - (omega^2 / K_eff) * p = 0`, sound speed `c = sqrt(K / rho)`, Robin/radiation inlet-outlet impedance boundaries.
5. **LPBF & Machining Tolerance Corners**:
   - Always verify eroded (thinned walls / wider channels) and dilated (thickened walls / pinched channels) fabrication corners before spending oracle evaluations.

## Public Asset & Script Directory Index (Tier 3 — Load On Demand)

- `assets/constants.json` — Complete handbook table of 7 engineering alloys, ceramics, and coolant fluids (`AlSi10Mg`, `Cu_OFHC`, `Ti6Al4V`, `SiC_Ceramic`, `Water_300K`, `Air_300K`, `Dielectric_Coolant`) with SI units and citations.
- `scripts/pde_utils.py` — Standalone executable helpers (`load_pde_constants`, `export_pde_public_constants_json`, `render_pde_constants_python_literal`, `hele_shaw_permeability`, `coolant_viscosity`, `plane_stress_lame`).
