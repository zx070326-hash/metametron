# Bound card: sum rule for coatings on a dielectric half-space (no PEC)

Status: trial (batch 4, agent-derived and numerically checked; executable in `proposals/modules/b4-p05.py`; not in commons).

Statement (passive, causal, linear, time-invariant planar stack, NO static conductivity -- no resistive sheets -- on a lossless,
nondispersive half-space eps_sub > 1, normal incidence; r0 = (1 - sqrt(eps_sub))/(1 + sqrt(eps_sub)) is the bare reflection):

    int_0^inf ln(|r0| / |r(lam)|) dlam  <=  2 pi^2 * sum_i d_i (mu_s,i eps_sub - eps_s,i) / (eps_sub - 1)

with equality when r has no zeros in the upper half frequency plane (a SUM RULE, like Rozanov's; pb-0005).
PEC limit (eps_sub -> inf): 2 pi^2 sum mu_s d = commons Rozanov.

Derivation sketch: thin-layer characteristic matrix -> input admittance Y = Y_sub + i k0 d (mu Y_sub^2 - eps) + O(k0^2) (layers add at
first order); r = (1 - Y)/(1 + Y) gives ln(r/r0) = 2 i k0 d (mu eps_sub - eps)/(eps_sub - 1) + O(k0^2); Rozanov's contour argument
(coefficient a of i/lam -> (pi/2) a) and Blaschke factors for zeros give the inequality. Sheets (static conductivity) change r(0):
with C_tot = Y_sub + sum g, the first-order coefficient becomes 2 i k0 [C_tot sum_i mu_i d_i C_i - sum_i eps_i d_i - sum_j g_j S_j] /
(C_tot^2 - 1) with r0 -> r_static (C_i = Y_sub + sheets behind layer i, S_j = sum_{layers behind sheet j} mu_i d_i C_i) --
derived, NOT yet checked numerically.

Per-mm weights at eps_sub = 16 (every catalog material positive): foam 0.997, fr4_like 0.76, lossy_dielectric_A 0.133,
ferrite_B 2.07, ferrite_A 3.47. At eps_sub = 9 lossy_dielectric_A is negative (-0.625): a layer denser than the substrate
raises the low-frequency reflection.

Numerical evidence (batch 4): 18 random 1-3 layer catalog stacks on eps_sub 4 / 9 / 16 and 88 admissible random stacks at 16:
minimum-phase stacks give ratio 1.0000 (max 1.000005 with the module quadrature); stacks with zeros give < 1 (lossless foam on
eps 16: 0.013; one stack -1.15, i.e. |r| > |r0| on average). Quadrature lessons: a uniform grid in k = 1/lam (>= 100 points per
period of the thickest layer) from 1e-3 nd to nd, a coarser uniform-k extension to 1e-4 nd for thin layers, a log grid above nd,
two tail corrections. Without the thin-layer extension a micron-thin FRONT layer biased the result by up to 3.5e-4 (the
high-frequency tail mean covered less than one period of the thin layer) -- a DE maximizing lhs/rhs found exactly that.

Why the sum rule alone is not a thickness bound here: unlike the PEC case the integrand can be negative (|r| > |r0| out of band),
so an in-band target can be "paid" with out-of-band reflection. With the contract primitive 'never worse than bare' for f <= f_c:
sum w_i d_i >= [ln(|r0|/r_max)(lam_lo' - lam_hi') - lam_c ln(1/|r0|)] / (2 pi^2)   (|r| <= 1 bounds what f > f_c can borrow).

Catalog frontier at eps_sub = 16 (batch 4, 1-D scans + DE over 14 templates):
| band | -10 dB passing designs | best |
|---|---|---|
| 3-5 GHz | fr4_like quarter-wave 8.40-9.10 mm (eta 0.155); single ferrite_B 2.85-3.75 mm (eta 0.456) | ferrite_B 3.3 mm -11.93 dB |
| 2-4 GHz | single ferrite_B 4.65-4.90 mm only (fr4 best -9.05 dB) | -10.4 dB |
| 4-8 GHz | none (fr4 -9.08, ferrite_B -9.09) | -- |
| 2-6 GHz | ferrite_B 2.53 + ferrite_A 1.91 mm (-10.2 dB, 4.44 mm) | -- |
ferrite_A alone never beats -6.8 dB and lossy_dielectric_A -5.6 dB on this substrate: the PEC ranking (ferrite_A best) inverts,
although ferrite_A has the largest sum-rule weight. Hypothesis (untested): what matters is the in-band impedance match to the
substrate (ferrite_B: lower eps, resonance above the band), not mu_s; the weight only caps what is possible.

Assumptions (ontology names): linear, time_invariant, passive, causal, planar_layered, normal_incidence; dropped relative to commons
Rozanov: pec_backed. Extra (not in ontology): no static conductivity; lossless nondispersive substrate.
Ref: method of K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000); the constant was derived and checked here, not cited.
