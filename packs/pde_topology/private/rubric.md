# Continuum PDE & Topology Optimization Generator & Audit Rubric (Private)

> **Generator-Only Artifact**: Never mounted into Solver / Harbor `/app/` workspaces.

## Physics, FEM Patch-Test & Conservation Audit Checklist
1. **Exact Conservation & FEM Patch Tests (`self_test()`)**:
   - Thermal-fluid `skfem` oracles MUST verify exact Darcy mass conservation (`|Vdot_in - Vdot_out| / Vdot_in < 1e-6`), exact global First Law energy balance (`|Q_in - Q_out| / Q_in < 1e-5`), and uniform Poiseuille analytical limit.
   - Plane-stress elasticity `skfem` oracles MUST pass a constant-strain/linear-displacement FEM patch test and symmetry/positivity of stiffness assembly.
   - Acoustic Helmholtz `skfem` oracles MUST satisfy acoustic energy passivity (`|R|^2 + |T|^2 <= 1 + 1e-6`) and 1D plane-wave uniform duct analytical limit.
2. **Public Handbook Constant Parity (Track A)**:
   - Every alloy, ceramic, and coolant property in `verify.py` and `low_fidelity_baseline.py` MUST match `public/assets/constants.json` (`pde_utils.py`) with exact SI units and zero hidden constants.
3. **Genuine 1D-vs-2D Fidelity Gap**:
   - `low_fidelity_baseline.py` must implement an honest 1D analytical/lumped reduced-order model (e.g., straight parallel-channel Poiseuille/fin model, Euler-Bernoulli flexure beam, or 1D plane-wave expansion chamber) exhibiting genuine >15–30% physical discrepancy against 2D `skfem` FEM.
4. **Robust LPBF Erosion-Dilation Corners & Isolation**:
   - Evaluate nominal, eroded, and dilated/clogged tolerance corners cleanly; keep `verify.py` standalone (`G1` safe-mode `skfem` without `skfem.io`) and method-neutral.
