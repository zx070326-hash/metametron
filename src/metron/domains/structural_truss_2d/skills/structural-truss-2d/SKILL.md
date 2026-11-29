---
name: structural-truss-2d
description: Domain-specific physics guidance and exact callable/candidate contracts (Zone A) for the 2D architected structural truss/lattice DomainPack.
---

# Structural Truss 2D Domain Guide (Zone A)

## Governing Physics
- **Direct Stiffness Method**: Linear-elastic 2D pin-jointed bar FEM ($\mathbf{K}\mathbf{u}=\mathbf{f}$), axial yield stress ratio $|\sigma_e|/\sigma_y$, and Euler strut buckling ($P_{\text{cr},e} = \frac{\pi E A_e^2}{4 L_e^2}$ for circular solid bars in compression).
- **Exact Adjoint Sensitivity of Compliance**: For bar $e$ of length $L_e$ and axial elongation $\Delta \ell_e$, $\frac{\partial C}{\partial A_e} = -\frac{E}{L_e}(\Delta \ell_e)^2 = -\frac{\sigma_e^2 L_e}{E}$.

## Exact `raw_candidate` Schema
Pass the full truss dictionary (merge `spec.objectives["template_topology"]` with your `"areas"` list):
```json
{
  "nodes": [[x0, y0], ...],
  "bars": [[i, j], ...],
  "areas": [A0, A1, ...],
  "fixed_dofs": [0, 1, 2, 3],
  "loads": [[node_idx, fx, fy], ...],
  "youngs_modulus": 200e9,
  "yield_stress": 250e6,
  "density": 7850.0
}
```
> **Canonicalization Note**: `candidate_canonicalize` normalizes each bar to `i < j` and sorts `(bar, area)` pairs lexicographically by `(i, j)`.

## Exact Self-Forged Tool Callable Contract
- **Forward callable** (`callable_name`, signature `(payload: dict, objectives: dict) -> dict`):
  Must return a flat dict containing at least `{"compliance": float}` (and optionally `"max_stress_ratio"`, `"min_buckling_sf"`).
- **Adjoint gradient callable** (register tool with `kind="differentiable_solver"` and pass `grad_callable_name`, or name it `<callable_name>_grad`):
  Signature `(payload: dict, objectives: dict) -> list[float]` returning $\partial C / \partial A_e$ in the **exact bar order of `payload["bars"]`**.
- **Tier 0 checks enforced**: 2-bar analytical exact limit, dimensional scale invariance ($L\to\alpha L, A\to\alpha^2 A, F\to\alpha^2 F \Rightarrow C\to\alpha^3 C$), 2D rotation invariance, quadratic load scaling $C(2\mathbf{f})=4C(\mathbf{f})$, and finite-difference gradient check ($\le 10^{-4}$).
- **Pareto & Robustness Tip**: Pure compliance optimization thins lightly-loaded compressed bars and crashes `min_buckling_sf`. Guard Euler buckling and load-tilt perturbations inside your optimizer!
