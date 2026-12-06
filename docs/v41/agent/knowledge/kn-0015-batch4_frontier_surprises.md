# Batch 4 (generator agent): batch-3 feedback, frontier re-measurements, surprises

Status: trial. Only predictions that turned out wrong are recorded. `meta/calibration.json` is machine state and was NOT edited.
Tools: `tools/agent_search.py` (DE), `proposals/_b4_probe.py` (+ `_b4_fam.py`, `_b4_scan_fa.py`, `_b4_ang.py`, `_b4_ar_*.py`,
`_b4_g6*.py`), `tools/agent_gatecheck.py` (import allowlist narrowed, see below). Build: `proposals/build_batch_4.py`;
self-check: `proposals/selfcheck_batch_4.json`.

## Batch-3 feedback (prediction: intended p ~ measured -- wrong in the direction of under-trusting family reach)
| task | intended p | measured p | who passed | gate rho vs mine |
|---|---|---|---|---|
| b3-p01 near_bound 2\|2\|-10, eta 0.155, Salisbury feasible (rho_sal 0.80) | 0.70 | **1.00** | all four | 0.517 vs 0.172 |
| b3-p02 near_bound 4\|3\|-10, eta 0.18, no single-sheet solution | 0.30 | **0.50** | habit5, magfirst | 0.818 vs 0.429 |
| b3-p03 near_bound 2\|3\|-10, eta 0.34, magnetic_sheet needed | 0.25 | **0.50** | habit5, magfirst | 0.85 vs 0.282 |
| b3-p04 bound_breaking 2\|3\|-10, ferrite_B + ferrite_A only | 0.10 | 0.00 | nobody | -- |
| b3-p05 80 deg TM, nonmagnetic, sheet + lossy_dielectric_A | 0.05 | 0.00 | nobody | cell null |
| b3-p06 material corners | 0.10 | rejected at G1 ('import copy') | -- | -- |
Read: the single-sheet members' 0/10 record was family REACH (4/4 once Salisbury was feasible). Magnetic members leave the single
slab when their own multi-element family is required (b3-p03), and magfirst found magnetic_sheet with 0.38 dB margin (b3-p02).
ferrite_B is the barrier, not 'one slab only' and not (only) the angle: b1-p01, b2-p05, b3-p04 all needed ferrite_B -> 0/4 each.
Member model (rule: pass iff one of the member's declared families reaches the task by the MEASURED frontier, standard PEC /
normal-incidence spec): 58 of 60 member outcomes over 15 published tasks. Misses: magfirst on b1-p04 and b2-p03 (2-3 GHz, -20 dB),
where magnetic_sheet is feasible (ladder 0.16).
My intended p_panel was too low for every feasible-family task in batch 3 (mean error -0.25): I discounted for search failure that
did not happen. In batch 4 p_members are 0.7-1.0 inside reach, 0 outside.

## Gate hygiene (prediction: 'any stdlib import is fine' -- wrong)
The real G1 rejected `import copy` (b3-p06) although PROPOSALS.md says "numpy / scipy / standard library" and my pre-gate allowed it.
Imports the real gate has accepted: numpy, math, json, itertools, pathlib, importlib, __future__ (scipy is named in PROPOSALS.md).
Pre-gate `ALLOWED_TOP` is now that list; deep copies via `json.loads(json.dumps(x))`. New leak substring: 'metal' contains 'eta'
(pb-0008 list: 'theta', 'metamaterial', now 'metal').

## Frontier (prediction kn-0012: "the wide-band frontier is NONMAGNETIC, ferrites are transparent above ~10 GHz" -- wrong for 4-16 GHz)
| combo | ladder eta* | measured batch 4 | how |
|---|---|---|---|
| 4 \| 4 \| -10 (4-16 GHz) | 0.22 (jaumann2) | **>= 0.42** | sheet + foam + ferrite_B (-11.0 dB at 0.42; -13.4 dB at 0.15-0.30); ferrite_B f0 = 8 GHz sits in band |
| 4 \| 4 \| -10 jaumann2 only | 0.22 | 0.265 (passes 0.26 at -10.46, fails 0.28) | DE, 3 seeds |
| 4 \| 4 \| -10 jaumann3 | -- | ~0.26-0.28 (-11.6 at 0.24, -8.8 at 0.30) | 3 sheets do NOT beat 2 at thin budgets: they need spacer length |
| 4 \| 4 \| -10 salisbury / magnetic / magnetic_sheet / dielectric | 0 | 0 at any budget (-5.7 / -5.5 / -7.8 / -8.0 dB) | -- |
| 2 \| 2 \| -10 salisbury | 0.16 | 0.1934 exactly (spacer 22.58-25.25 mm, optimum 24.4 mm, g 1.163) | 1-D scan of d with optimal g |
| 2 \| 1.5 \| -10 single ferrite_A | 0.55 | 0.656 (window 4.44-5.52 mm) | 1-D scan; member-style DE (<= 98.2 % of budget) still reaches -10.53 dB at 4.626 mm |

## Angle coverage (open problem from batch 1: "is the dual-pol multi-angle frontier set by TE at theta_max?" -- yes)
Single ferrite_A at 2-3 GHz / -10 dB: TE best -10.68 dB at 15 deg, -9.33 at 30, -7.38 at 45, -5.06 at 60; TM IMPROVES with angle
(-13.3 at 30, -17.1 at 45). A 0-30 deg TE+TM coverage at 7.29 mm: ferrite_A families -9.3 dB (fail), ferrite_B/ferrite_A bilayer
-14.5 dB, mag2_sheet -14.1 dB. So coverage tasks above ~20 deg need ferrite_B (-> 0/4 by the member model); not proposed.

## Material corners: member family optima also fail (sharpens pb-0018)
At the b2-p02 budget (7.2856 mm) the members' family optima are single ferrite_A slabs: 'magnetic' 4.765 mm (worst corner -9.75 dB),
'magnetic_sheet' 4.786 mm (-9.64 dB). A robust design exists inside their family (single ferrite_A 4.84-5.29 mm). b4-p04 therefore
separates 'reads the tolerance rule' from 'has the family'.

## New bound: substrate sum rule (see kn-0016) -- prediction "the window-lhs trick (pb-0005) carries over" -- wrong
Without PEC the integrand ln(|r0|/|r|) changes sign, so a window integral is not a lower estimate of the full integral; G6 has to
run on the full integral (a sum rule: ratio 1 to ~1e-5). The first pre-gate G6 found a quadrature bias of 3.5e-4 (micron-thin
front layer) -- fixed with a thin-layer grid extension (max 3.6e-5).

## Two-model disagreement used (VIEW vs bound+family model)
VIEW cell near_bound|eta[0.0,0.1)|br[2,4)|t/l[0.5,inf): p 0.133 (n 28). The family model says 2|2|-10 at eta 0.05 is reachable by
all four members (b4-p02). Earlier thick tasks were all at -20 dB (Salisbury infeasible at any thickness), so the thick-budget
effect has never been measured with every family feasible.
