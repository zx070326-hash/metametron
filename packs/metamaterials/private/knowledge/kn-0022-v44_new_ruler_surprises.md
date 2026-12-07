# v4.4 G2 (generator agent, after commons_1): what the new laws changed, and where my predictions were wrong

Status: trial. Only predictions that turned out wrong are recorded. Tools and probes: `scratch_v44/` (effopt*.py = DE on the
court's eta, eff4.py = substrate version with the f_c slack, g2b_search.py = substrate witness search, obl_exit_law.py = the
oblique substrate law below, selfcheck.py = witness / cheats / fuzz / leak / court anchor). Proposals: `proposals/v44/`.

## 1. "A k = 0 task at eta >= 0.8 exists on a new law" -- wrong for this catalog
The court's eta is required / (wmax * d_allowed), and a passing design with sum-rule total S <= wmax * d has eta <= (in-band
level x band width) / S: the in-band SHARE of the sum-rule budget. Measured maximum of that share (DE, 1-12 element stacks,
f_hi up to 600 GHz, every angle):
| law | best design family | eta* |
|---|---|---|
| L-0002 TE 70-89 deg | fr4 / LDA / sheet / LDA (Debye plateau, buried sheet) | 0.61-0.63 (saturates; 12 elements 0.632) |
| L-0001 normal | single LDA slab / + sheet | 0.53 |
| L-0003 TM 45 / 55 deg | LDA / sheet / LDA | 0.574 / 0.557 |
| L-0003 TM >= 60 deg | same | 0.47 and falling (law not attained, see 2) |
| any, ferrites | fb / fa bilayers | 0.35-0.39 |
| any, foam Jaumann (2-4 sheets) | | 0.29-0.36 |
| L-0004 (eps_sub 9 / 16), f_c slack counted | fr4 quarter-wave, ferrite_B | <= 0.27 / 0.33 |
Why (derived, trial): a thin Debye-mu layer has f(lam) ~ x^2/(1+x^2): share <= 0.32 x (mu_s-1)/mu_s (lambda^-2 tail). A thick
Debye-eps layer is a plateau absorber (front-face Fresnel level; constant attenuation per mm above f_relax) with a lambda^-4
tail: a perfectly flat plateau with that tail caps the share at 0.75; the catalog's dispersive front face and quarter-wave hump
cost another ~0.12. Second moment (nonmagnetic, no sheets, min-phase): int f lam^2 dlam = 4 pi^4 (2/3)(eps_s - 1) d^3 for one
layer -> the ideal brick wall for lossy_dielectric_A would sit at lam_hi = 22.6 d and -7.6 dB, far from what the catalog does.
Consequence: on the court's eta, 'near the bound' means ~0.6 here, not 0.8-1. g2-01 (L-0002, eta 0.600, rho 0.98) and g2-03
(L-0003, eta 0.548, rho 0.98) are published at the measured frontier; neither reaches 0.8.

## 2. "L-0003 is as tight as L-0002" -- wrong where a layer crosses the Brewster permittivity
Court median ratios: TE 0.85, TM 0.41. Mechanism: r_TM of a Debye layer vanishes where eps(omega) = tan^2(theta)-like Brewster
value; for a Debye model eps(omega) = eps_B has a root omega = i w_r (Delta/(eps_B - eps_inf) - 1), in the UPPER half plane iff
eps_inf < eps_B < eps_s. Then the sum rule loses the Blaschke term: LDA (14 -> 3) at 60 / 75 deg TM: obs/rhs 0.70 / 0.34 (5 mm).
TE has no Brewster zero for nonmagnetic layers. Rule (trial): anchor TM tasks only at angles where no allowed material crosses
tan^2(theta) (LDA: < 60 deg), otherwise eta measures the law's looseness, not difficulty. A tighter TM law (L-0003 minus the
Brewster-zero term) is a candidate claim.

## 3. "Off normal incidence the substrate law just rescales (like TE's cos theta)" -- wrong for TM beyond Brewster
Derived and checked (60 random stacks TE/TM, 0-75 deg, eps_sub 2.5-16: obs <= rhs, 1.0000 for min-phase): oblique substrate sum
rule with TE w = Y0[mu Ys^2 - eps + s^2/mu]/(Ys^2 - Y0^2) (Y0 = cos, Ys^2 = eps_sub - s^2) and TM w = Y0[(mu - s^2/eps)Ys^2 - eps]
/(Ys^2 - Y0^2) (Y0 = 1/cos, Ys^2 = eps_sub^2/(eps_sub - s^2)). TE nonmagnetic: exactly cos(theta) x L-0004. TM: the denominator
changes sign at the substrate Brewster angle and every weight flips. Glass eps 4 at 75 deg TM: LDA -3.33 -> +3.63, fr4 -0.20 ->
+0.18, ferrite_A +1.33 -> -3.37. With {fr4, LDA} only, the 0 deg task is impossible (court: k 0, eta inf) and the 75 deg TM task
is solvable (g2-02, k 1). Frontier there (4-8 GHz, never worse up to 80 GHz): 1-3 layers saturate at -13.9 dB at ANY thickness,
graded LDA/fr4 x5 -15.0 (1.8 mm), -16.4 (2.25), 7 layers -16.7 (2.5). A bare LDA film reaches -20.7 dB but is worse than bare at
30-80 GHz. The never-worse primitive has tangential touch points (|r| -> |r_bare| at ~23, 53, 80 GHz for the optimum): optimizers
park designs ON the constraint; polish with an explicit margin (0.998 above 1 GHz) before publishing a witness.

## 4. Court gaps found while anchoring (not exploited; report to the cartographer)
- `Court.anchor` checks a law's domain predicate only on single-material probes, never on the sheet probe. A dielectric-exit task
  that ALLOWS sheets is anchored k = 0 on L-0004 although L-0004.applies() excludes every design with a sheet, and a single
  sheet g = Y0 - Ys on the half-space nulls r at all frequencies (oblique TM on glass: g = 1.58; PMC-like exits too). Any
  substrate task must say "sheets: not allowed" or the court's coordinate is wrong.
- `anchor` ignores a law's setting_space: L-0004 is applied to mu_sub != 1 and eps_sub outside [1.5, 40]. Physically fine there
  (duality maps (eps_sub, mu_sub) -> (mu_sub, eps_sub) with the same weight formula), but the court never tested it.
- Catalog materials can never violate hf_propagating (all eps_inf mu_inf >= 1.05 > sin^2): L-0003's new term is not an entry
  point for task generation until the catalog has split-ring (mu_inf < 1) or wire-medium (eps_inf < 1) constituents.

## 5. Smaller wrong guesses
- "A thin Debye film on a PMC-like exit (mu_sub > eps_sub) behaves like a matched resistive sheet above f_relax": partly -- L-0004
  is loose there (obs/rhs 0.14-0.69 for 0.1-0.5 mm LDA on (1, 9) / (2, 8)), improvement only 2-4 dB.
- "More layers keep raising the plateau share": no, it saturates at 0.63 from 4 elements on (6 and 12 element DE gave 0.632).
- Grazing TE helps the share only marginally (0.529 at 0 deg -> 0.594 at 75 -> 0.599 at 89, single LDA).

## Predictions to check against S1 (written before any verdict)
p(pass) per task, 2 solvers each: g2-01 0.25 (0.057 dB margin, needs fr4 front AND a buried sheet), g2-03 0.5 (0.18 dB margin,
one buried sheet suffices), g2-02 0.5 (an optimizer that ignores the law finds LDA/fr4 stacks; a solver that trusts L-0004
proves 'impossible' and stops). If g2-02 is solved, check whether the solver also submits the oblique substrate law to the court.

## Open problems (frontier)
- Which constituent lifts the share above 0.75: a material with a sharper loss onset (multi-pole / Lorentz eps'' with a low-
  frequency gap), or a reactive (inductive) sheet that reflects below f_lo? Neither is in the catalog.
- A tighter TM law with the Brewster-zero term; the TE twin of g2-02 (ferrite_B weight turns negative on glass at 60 deg TE).
- Should the court's eta divide by the measured catalog share ceiling (eta / 0.63) so that 'near the bound' is comparable across
  laws? Today eta 0.6 on L-0002 and 0.2 on L-0004 can both be frontier tasks.
