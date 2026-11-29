---
name: difflex-nm2024
description: Nonlinear dynamic metamaterial inverse design grounded in Bordiga et al. (Nature Materials 2024, DifFlexMM).
---

# DifFlexMM Nonlinear Dynamic Metamaterials (`difflex_nm2024`)

## Physics & Governing Equations
- 2D aperiodic lattice of rigid quadrilateral polygons connected by finite-length flexible elastic ligaments (`QuadGeometry`).
- Exact finite-rotation kinematics: each block $b$ has 3 DOFs $q_b = (u_{bx}, u_{by}, \theta_b)$ with mass $m_b = \rho A_b$ and rotational inertia $J_b = \rho I_{p,b}$.
- Nonlinear ligament potential energy:
  $$U = \sum_{\text{bonds}} \left[ \tfrac{1}{2} k_{\text{stretch}} (l - l_0)^2 + \tfrac{1}{2} k_{\text{shear}} (l_0 \gamma)^2 + \tfrac{1}{2} k_{\text{rot}} (\theta_2 - \theta_1)^2 \right]$$
  where $\gamma$ is the exact frame-invariant shear angle between the deformed bond vector and the mean-rotated reference vector.
- Driving impact pulse: raised-cosine displacement $u_d(t) = \frac{A}{2}(1 - \cos(2\pi f (t - t_d)))$ on $t - t_d \in (0, 1/f)$ applied to left-edge blocks with clamped corners and viscous damping.

## Hard Fabrication Constraints (EXACT)
- Every quadrilateral block must be strictly simple (non-self-intersecting) with positive area and polar moment of inertia.
- Minimum void angle $\theta_{\text{void}} \ge \theta_{\text{void,min}}$ (0° hard floor; maximize margin for robustness).
- Minimum block interior angle $\theta_{\text{unit}} \ge 30^\circ$.
- Minimum edge length $e_{\min} \ge 3.0\text{ mm}$ ($0.2 \times \text{spacing}$).
- Mandatory time-step convergence postflight audit (`dt` vs `dt/2`, fault `DIFFLEX_F04_TIMESTEP_NOT_CONVERGED`).

## Optimization Pitfalls & Robust Design Strategy
1. **Single-start nominal gradient descent gets trapped in brittle local optima**: Nominal-only GD (as in standard DifFlexMM) exploits sharp nonlinear wave interference peaks that collapse under $\pm 5\%$ stiffness scatter ($\Delta k$), geometric hinge jitter ($\Delta x$), or $\pm 5\%$ pulse amplitude scatter ($\Delta A$), and frequently pushes void/block angles straight onto the fabrication boundary.
2. **Forged tool strategy**: Combine exact **discrete-adjoint** backpropagation through the symplectic Velocity-Verlet trajectory with **multi-start continuation** and **minimax worst-case robust optimization** over $(\pm\Delta k, \pm\Delta x, \pm\Delta A)$ plus a smooth interior barrier on fabrication angles (`min_angle_margin`).
3. **Qualification**: Always register differentiable solvers with `ToolKind.DIFFERENTIABLE_SOLVER` and qualify against Tier 0 (undamped energy conservation $\le 10^{-4}$, rigid-body translation/rotation invariance, harmonic oscillator frequency $\omega = \sqrt{2k/m}$, discrete-adjoint FD gradient check) and Tier 1 Reference Oracle calibration.
