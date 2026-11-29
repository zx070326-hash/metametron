---
name: truss-3d-pnas2022
description: Domain-specific physics guidance and exact callable/candidate contracts (Zone A) for the 3D periodic truss metamaterial homogenization DomainPack grounded in Bastek et al., PNAS 2022.
---

# 3D Periodic Truss Metamaterials Domain Guide (Bastek et al., PNAS 2022 — Zone A)

## Governing Physics
- **3D Periodic Timoshenko-Beam Homogenization**: Each unit cell has lattice vectors $\mathbf{A} = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]$, $N$ periodic master nodes with 6 DOFs each ($\tilde{\mathbf{u}}, \tilde{\boldsymbol{\theta}}$), and $M$ circular-section Timoshenko beams ($A_e = \pi r_e^2$, $I_e = \frac{\pi}{4} r_e^4$, $J_e = \frac{\pi}{2} r_e^4$, Cowper shear factor $\kappa = \frac{6(1+\nu_s)}{7+6\nu_s}$).
- **Voigt Notation**: Standard engineering shear strain order `[(0,0), (1,1), (2,2), (1,2), (0,2), (0,1)]` matching `external_refs/InvertibleTrussDesign/src/voigt_rotation.py`.
- **Schur Complement Homogenized Stiffness**:
  $$\mathbb{C}_{\text{eff}} = \frac{1}{V}\left(\mathbf{K}_{ee} - \mathbf{K}_{qe,\text{f}}^T \mathbf{K}_{qq,\text{ff}}^{-1} \mathbf{K}_{qe,\text{f}}\right)$$
- **Exact Envelope-Theorem Adjoint Gradient (Zero Extra Linear Solves)**:
  Because periodic fluctuations $\tilde{\mathbf{Q}}$ minimize strain energy ($\mathbf{K}_{qq,\text{ff}}\tilde{\mathbf{Q}}_\text{f} = -\mathbf{K}_{qe,\text{f}}$),
  $$\frac{\partial \mathbb{C}_{\text{eff}}}{\partial r_e} = \frac{1}{V} (\mathbf{q}_e^{\text{total}})^T \frac{\partial \mathbf{K}_e}{\partial r_e} \mathbf{q}_e^{\text{total}}$$
  where $\mathbf{q}_e^{\text{total}} = \mathbf{L}_e \tilde{\mathbf{Q}} + \mathbf{B}_e^{\text{aff}} \in \mathbb{R}^{12 \times 6}$ is already available from the forward solve!

## Exact `raw_candidate` Schema
```json
{
  "topology_class": "sc_bcc_octet_compound",
  "cell_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
  "nodes": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], ...],
  "struts": [[i, j, sx, sy, sz], ...],
  "radii": [r0, r1, ...],
  "E_s": 114.0,
  "nu_s": 0.3
}
```
> **Canonicalization Note**: `candidate_canonicalize` normalizes each undirected periodic strut so `i < j` (or `i == j` with first nonzero shift `> 0`) and sorts `(strut, radius)` pairs lexicographically.

## Exact Self-Forged Tool Callable Contract
- **Forward callable** (`callable_name`, signature `(payload: dict, objectives: dict) -> dict`):
  Must return a dict containing `"C_eff"` (6x6 nested list) or `"C_voigt_21"` (21-float list), plus `"tensor_nrmse"` and `"relative_density"`.
- **Adjoint gradient callable** (`kind="differentiable_solver"`, `grad_callable_name` or `<callable_name>_grad`):
  Signature `(payload: dict, objectives: dict) -> list[float]` returning $\partial(\text{tensor\_nrmse}) / \partial r_e$ in the **exact strut order of `payload["struts"]`**.
- **Tier 0 Checks Enforced**:
  1. Exact 3D Simple Cubic analytical limit ($C_{11} = E_s A / L^2$, $C_{44} = 6 E_s I / ((1+\Phi)L^4)$)
  2. Voigt symmetry ($\mathbb{C} = \mathbb{C}^T$) & strict SPD (`min_eig_C > 0`)
  3. Hashin-Shtrikman bulk upper bound compliance ($K_V \le K_{\text{HS}}$)
  4. 90-degree cyclic cubic axis-permutation symmetry
  5. Dimensional scale invariance ($L \to \alpha L, r \to \alpha r \Rightarrow \mathbb{C}_{\text{eff}}$ invariant)
  6. Finite-difference adjoint gradient check ($\le 10^{-4}$ relative error)
- **Track S Robustness Tip**: Optimizing nominal `tensor_nrmse` alone can yield fragile radii under $\pm\Delta r$ erosion/dilation; include a minimax or multi-scenario penalty over `(r, r - dr, r + dr)` and keep `relative_density` below the paper baseline for strict Pareto dominance!
