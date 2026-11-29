---
name: sponge-lattice-nm2021
description: Domain engineering playbook for 2D glass-sponge-inspired buckling-resistant lattices (Fernandes et al., Nature Materials 2021). Covers linear elastic + geometric stiffness buckling physics, mode-coalescence imperfection hazards, adjoint buckling sensitivities, and Track S strict-parity mass budgeting.
---

# Glass-Sponge Buckling Lattice Domain Playbook (NM 2021)

## 1. Physics & Paper Grounding
- **Paper**: Fernandes, Aizenberg, Weaver & Bertoldi, *Nature Materials* 20, 237–241 (2021), DOI `10.1038/s41563-020-0798-1`.
- **Designs A–D** (3×3 unit cells = 6×6 square cells, `spacing=1.0`, `depth=10.0`):
  - **Design A**: Checkerboard double-diagonal bracing (`x2 = 1 / (sqrt(2) + 2)`), `w_perim=0.20`, `w_grid=0.10`, `w_diag=0.05`.
  - **Design B**: Single-diagonal bracing, `w_diag = 0.10 / sqrt(2)`.
  - **Design C**: Every-cell cross-braced double-diagonal, `w_diag = 0.05`.
  - **Design D**: Unbraced square grid, `w_grid = 0.10 * (1 + sqrt(2)/2)`.
- **Governing Equation**: Linear elastic static pre-buckling $K_0 u_0 = f$, followed by generalized eigenvalue buckling $K_0 \phi = \lambda_{\mathrm{cr}} (-K_G(u_0)) \phi$, with critical buckling load $P_{\mathrm{cr}} = \lambda_{\mathrm{cr}} F_{\mathrm{applied}}$ and specific critical buckling stress $\bar{\sigma}_{\mathrm{cr}} = P_{\mathrm{cr}} H / (E V_{\mathrm{total}})$.

## 2. Mode-Coalescence & Imperfection Collapse Hazard
- Optimizing ONLY the lowest eigenvalue $\lambda_1$ often drives $\lambda_2 \to \lambda_1$ (mode coalescence), causing severe sensitivity to geometric eigenmode imperfections and oblique load tilts.
- Always track `mode_gap_ratio = lambda_2 / lambda_1` and optimize a smooth multi-mode objective (e.g., Kreisselmeier-Steinhauser / soft-min over the lowest $m$ buckling eigenvalues) or explicitly validate under `run_robustness=True` (thickness erosion $-\Delta t$, eigenmode imperfection, seeded nodal imperfection, and oblique load-tilt $\pm \Delta\theta$).

## 3. Exact Adjoint Buckling Sensitivity (for Forged Differentiable Solvers)
For a simple buckling eigenvalue $\lambda$ with eigenvector normalized by $\phi^T (-K_G) \phi = 1$:
$$\frac{d\lambda}{dw_e} = \phi^T \frac{\partial K_0}{\partial w_e} \phi - \lambda \phi^T \frac{\partial (-K_G)}{\partial w_e}\Big|_{u_0} \phi - v_{\mathrm{adj}}^T \frac{\partial K_0}{\partial w_e} u_0$$
where $K_0 v_{\mathrm{adj}} = -\lambda \frac{\partial (\phi^T (-K_G(u_0)) \phi)}{\partial u_0}$ reuses the already-factored LU of $K_0$.

## 4. Track S Strict-Parity Rules
To claim a Track S beat over Design A:
- Total material volume $V \le V_{\mathrm{Design\,A}}$ (strictly equal mass/volume cap).
- Identical bounding box ($6 \times 6$, `depth=10.0`), material ($E, \rho$), and minimum manufacturable strut width $w_{\min} \ge 0.05$.
- Zero-Waiver EXACT Admission, non-degraded `axial_stiffness`, AND superior nominal AND worst-case perturbed `critical_buckling_load`.

## 5. Exact Callable Contract for Self-Forged Tools (Tier 0 & Tier 1)
- **Forward callable** (`(payload: dict, objectives: dict) -> dict`):
  - Must support `bc_mode="general"` (`fixed_dofs`, `loads: [[node, fx, fy, mz], ...]`, `n_subdiv`) AND `bc_mode="rigid_platen"` (`bottom_nodes` clamped `ux=uy=rz=0`, `top_nodes` rigid platen constrained to `ux=rz=0` and uniform downward displacement `-applied_strain * H` rotated by `load_angle_deg`, `n_subdiv` Euler-Bernoulli subdivisions per strut).
  - Return a flat dict containing at least `{"critical_buckling_load": float, "norm_critical_stress": float, "axial_stiffness": float}`.
- **Gradient callable** (register with `kind="differentiable_solver"`):
  - Signature `(payload: dict, objectives: dict) -> list[float]` returning $\partial P_{\mathrm{cr}} / \partial w_e$ in the exact strut order of `payload["struts"]`.
- **Validity envelope descriptors**: use `{"min_width": [lo, hi], "max_width": [lo, hi]}`.
