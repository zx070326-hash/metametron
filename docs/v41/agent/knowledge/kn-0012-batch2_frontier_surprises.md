# Batch 2 (generator agent): frontier re-measurements, surprises, intent vs measured

Status: trial. Only predictions that turned out wrong are recorded. `meta/calibration.json` is machine state and was NOT
edited; the numbers live here until the machine absorbs them. Tools: `tools/agent_search.py` (DE), 1-D slab scans,
`tools/agent_gatecheck.py` (now also checks coords against the ontology). Build script: `proposals/build_batch_2.py`.

## Batch-1 feedback (prediction: intended p_panel ~ measured -- wrong for near-frontier designs)
| task | intended p | measured p | who passed |
|---|---|---|---|
| b1-p01 near_bound 4\|3\|-15, eta 0.38, rho 1.0 (ferrite_B witness) | 0.20 | 0.00 | nobody |
| b1-p02 bound_breaking 2\|4\|-6, eta 1.12, rho 0.95 (single ferrite_A) | 0.45 | 0.50 | habit5, magfirst |
| b1-p04 near_bound 2\|1.5\|-20, eta 0.05, t/lambda 0.78 | 0.35 | 0.25 | habit5 |
| b1-p06 tolerance corners, eta 0.44 | 0.30 | 0.00 | nobody |
Rejected: b1-p03 (G4: commons verify_mechanism crashes on non-dict input, 10/11), b1-p05 (G1: coords axis 'binding_bound').
Read: tasks whose witness needs a material/family outside the single-slab habit (ferrite_B, 4-entry corner-robust stacks)
got 0/4; single-ferrite_A bound-breaking got the two magnetic-capable members. rho_view was null for habit2/restart6
(their declared families never reach the first rung), consistent with nonmagnetic-only pipelines.

## Frontier (prediction: ferrite_B lifts every combo, as it did 4|3|-15 -- wrong for wide bands)
| combo (f_lo, ratio, dB, type) | calibrated eta* | measured batch 2 | how |
|---|---|---|---|
| 4 \| 6 \| -10 near_bound | 0.22 (jaumann2) | 0.30 | 3-sheet Jaumann + fr4 spacer (-10.2 dB); pure 3/4/5-sheet 0.29; every magnetic family fails at 0.22 |
| 2 \| 6 \| -10 near_bound | 0.22 | >= 0.35 | jaumann_mag (sheets + ferrite_A) |
| 2 \| 1.5 \| -10 near_bound | 0.55 | 0.656 | single ferrite_A, passing window 4.44-5.52 mm; DE at 0.68 fails for all families |
| 1 \| 1.5 \| -10 near_bound | 0.55 | 0.648 | single ferrite_A 9.0-9.9 mm |
| 2 \| 1.5 \| -20 near_bound | 0.16 | 0.25 | sheet/foam/ferrite_B/ferrite_A (-20.1 dB); nonmagnetic Jaumann: -24.4 @0.12, -22.2 @0.13, -19.5 @0.15 |
| 2 \| 3 \| -8 bound_breaking | 1.05 | 1.179 | single ferrite_A, window 3.955-4.49 mm |
| 2 \| 3 \| -6 bound_breaking | none (written off, kn-0006 "still none") | 1.04 | single ferrite_A 3.357 mm |
| 2 \| 2.5 \| -8 bound_breaking | none (written off) | 1.05 | single ferrite_A 3.987 mm |
| 2 \| 4 \| -5 / -6 bound_breaking | 1.05 | 1.11 / 1.18 | single ferrite_A |
| 1 \| 4 \| -5 / -6 bound_breaking | 1.05 / none | 1.04 / 1.04 | ferrite_A (+15 % ferrite_B front for -6) |
Still no ferrite_B+ferrite_A witness (thickness grid, B fraction 0-0.5): 1|2.5|*, 1|3|*, 2|2.5|-5/-6, 2|3|-5, 1|4|-8, 2|4|-8.
Lesson: the wide-band frontier is NONMAGNETIC (ferrites are transparent above ~10 GHz); the narrow-band and BB frontiers are
single ferrite_A slabs found by a < 1 s 1-D scan. DE with a fixed template and one seed misses them (written-off combos).

## Thick-budget paradox, sharpened (prediction: b1-p04 was hard only for magnetic-poor solvers -- wrong)
At eta 0.05 (b1-p04) a nonmagnetic 2-sheet Jaumann reaches -34.5 dB, i.e. the task was easy for EVERY family, yet 3/4
failed. b2-p03 (same band/target, eta 0.13, t/lambda 0.30) keeps both families feasible, so it isolates budget size.

## Open-backed transmission bound (new, see kn-0013): the catalog cannot approach it
Prediction: a sheet-free 'shield' task near the transmission bound would be a rich design problem. Wrong: DE over 7
multi-layer templates collapses to a single thick ferrite_A slab (eta* 0.153 for 2-6 GHz -10 dB; 0.144 for -20 dB).
Adding a reflection target (free-standing absorber) hits a front-face mismatch floor of about -8.3 dB (ferrite_B front)
independent of thickness. Not proposed.

## Dual-band target (2-3 + 6-9 GHz, -10 dB)
Rozanov is additive over disjoint bands (ln|r| <= 0 everywhere), so the gap is 'free' in the bound. Measured frontier
0.30 in dual-band eta (= 0.525 in envelope-band eta; mag2_sheet). The gap is barely exploited. Not proposed.

## Mechanism identification (prediction: the three counterfactuals give similar drops -- wrong)
b1-p03 design: drops substitute 0.587 / lossless 0.134 / delete 0.661 for ferrite_B. Making the dominant ferrite lossless
leaves its real mu' in place and ferrite_A (at the PEC) absorbs part of the power instead. Consensus must use per-operator
argmax margins (>= 0.10 each) plus 'collapse under at least one' (>= 0.25), not one common 0.25 threshold.
Loss channel of ferrite_B: zeroing Im(mu) -0.125, zeroing Im(eps) +0.0007 -> catalog ferrites are always magnetic-loss
dominated in 2-12 GHz (tan_m / tan_e ~ 16-40), so the channel primitive will agree with a lookup table for this catalog.

## Oblique TE 45 deg, 2-6 GHz, -6 dB (b2-p05)
Single ferrite_A cannot pass at 45 deg TE at any thickness <= 4.666 mm (best -5.80 dB @ 4.30 mm). Two-material
ferrite_B/ferrite_A passes (-6.5 dB). A ferrite_B/ferrite_A stack optimized at NORMAL incidence still passes at 45 deg TE
(-6.35 dB): the angle is binding only for single-material designs (extends pb-0007).
