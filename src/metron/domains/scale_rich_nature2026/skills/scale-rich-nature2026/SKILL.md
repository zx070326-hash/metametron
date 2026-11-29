---
name: scale-rich-nature2026
description: Domain engineering playbook for 2D Scale-Rich network-based metamaterials (Both, Portela, Barabasi et al., Nature 2026). Covers Cowan area-weighted cell-division growth, power-law thickness hierarchy, Timoshenko frame-network physics, stress delocalization, L5 ligament-knockout resilience, and adjoint inverse design.
---

# Scale-Rich Network-Based Metamaterials Playbook (Nature 2026)

## 1. Paper Grounding & Generative Rules
- **Paper**: Both, Chen, Gao, Mooij, Charara, Wadhwa, Portela & Barabási, *"Scale-rich network-based metamaterials"*, *Nature* 659, 345–356 (2026), DOI `10.1038/s41586-026-11191-2`.
- **Two-Parameter Growth Model** (`lambda_0`, `alpha`):
  - Iteratively select an existing void polygon with probability proportional to its area (Cowan's area-weighted cell division), sample a nucleation point and orientation angle, and grow a ligament bidirectionally until intersecting two polygon edges.
  - Assign ligament thickness by birth order $n$: $t(n) = \lambda_0 n^{-\alpha}$.
  - Higher $\alpha$ concentrates mass into early spanning backbone ligaments while retaining fine secondary webs, increasing directional stiffness and delocalizing deformation compared to uniform lattices.

## 2. Reference Physics & Key Metrics
- **2D Timoshenko Frame-Network Oracle** ($\kappa = 5/6$, $\nu = 0.35$):
  - `specific_stiffness`: $E_{\mathrm{spec}} = E_{\mathrm{eff}} / (E_s \bar{\rho})$. Exact analytical limit on an $n_x \times n_y$ uniform square grid: $(n_x + 1)/(n_x + n_y + 2)$.
  - `stress_delocalization_index` (SDI): $\bar{\sigma}_V / \sigma_{\max} \in (0, 1]$, capturing the paper's core stress-delocalization claim ($\text{SDI} = 1$ is perfectly uniform stress).
  - `damage_resilience_ratio`: worst-case stiffness retention $E_{\mathrm{eff, dmg}} / E_{\mathrm{eff, intact}}$ under deterministic single-ligament knockout of the top-3 highest-stress ligaments.
- **Modeling Transparency (Iron Law 1)**: 1D Timoshenko beam elements capture axial, bending, and shear mechanics and reproduce the exact monotonic scaling trends with $\alpha$, while differing quantitatively from 2D plane-strain continuum FEA (`CPE6`/`CPE8R`) at high $\bar{\rho} \approx 0.40$ due to finite-width junction gussets and plane-strain factor $1/(1-\nu^2)$.

## 3. Adjoint Inverse Design Strategy (Track S Strict Parity)
- Forward birth-order thickness assignment $t(n) = \lambda_0 n^{-\alpha}$ is blind to load-path alignment, stress hotspots, and single-point-of-failure bottlenecks.
- Using exact analytical adjoint sensitivities $\partial E_{\mathrm{spec}} / \partial t_e$ and $\partial \sigma_p / \partial t_e$ (reusing the single sparse LU factorization of $K_{ff}$), project thicknesses onto the exact Track S mass simplex $\sum_e L_e t_e \le \bar{\rho}_{\mathrm{cap}} W H$ with $t_{\min} \le t_e \le t_{\max}$:
  1. Reallocate mass from low-stress transverse deadwood into primary and secondary load-bearing paths to maximize `specific_stiffness`.
  2. Thicken stress-hotspot ligaments via smooth $p$-norm stress minimization to maximize `stress_delocalization_index`.
  3. Balance parallel load paths (and avoid single-backbone concentration) so worst-case L5 ligament-knockout stiffness and `damage_resilience_ratio` strictly exceed the forward-growth baseline.
