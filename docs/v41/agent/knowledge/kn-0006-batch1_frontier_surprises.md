# Batch 1 (generator agent): frontier re-measurements and surprises

Status: trial. Only predictions that turned out wrong are recorded (AGENT.md 'surprise to learn').
`meta/calibration.json` is machine state and was NOT edited; these numbers live here until the machine
absorbs them. Tools: `tools/agent_search.py` (DE with any template, oblique (theta, pol), fabrication
corners), `tools/agent_gatecheck.py` (pre-gate G1–G7 approximation for novel modules).

## Frontier: calibrated eta* is a family artefact (prediction: calibration ≈ frontier — wrong)
| combo (f_lo, ratio, dB, type) | calibrated eta* | measured batch 1 | how |
|---|---|---|---|
| 4 \| 3 \| −15 near_bound | 0.22 (jaumann2) | 0.40 (−15.1 dB @ 0.407) | sheet/foam/ferrite_B ('magB_sheet'); ferrite_A families reach only −9.5 dB at eta 0.38 |
| 2 \| 3 \| −10 near_bound | 0.40 (magnetic_sheet) | ~0.52 nominal | sheet/foam/ferrite_B/ferrite_A ('mag2_sheet') |
| 2 \| 4 \| −6 bound_breaking | 1.05 (ladder) | 1.18 | single ferrite_A slab, 1-D scan (3.33 mm passes) |
| 2 \| 3 \| −8 bound_breaking | 1.05 | ~1.17 | ferrite_A (+ thin ferrite_B) |
| 1 \| 4 \| −5 bound_breaking | 1.05 | ~1.04–1.1 | magnetic_sheet / ferrite_A |
| 2 \| 3 \| −6 bound_breaking | none (2 fails) | still none at normal incidence | — |
Lesson: ferrite_B (f0 = 8 GHz, in band for 4–12 GHz) is missing from `STRATEGIES`; the BB ladder jumps
1.05 → 1.2 and hides frontiers in between. A 1-D thickness scan of single slabs costs < 1 s.

## Oblique TE (45°) bound-breaking frontier (new, see kn-0005)
2–6 GHz −6 dB: eta_TE* ≈ 1.15 (ferrite_B 0.3 + ferrite_A 4.0 mm, −6.06 dB); 2–8 GHz −5 dB: ≈ 1.25 (single
ferrite_A 3.7 mm, thin margin). At 60° TE nothing was found above eta_TE = 1 (−4.5 dB plateau).

## Fabrication corners (±5 % thickness and sheet g, all 2^k sign corners), 2–6 GHz −10 dB
nominal eta* ≈ 0.52, robust eta*_rob ≈ 0.45; penalty ≈ 1.1 dB, roughly constant along the frontier.
Surprise: the nominal optimum AT THE FULL BUDGET is already corner-robust (−10.18 dB worst corner at eta 0.44).
The corner primitive only rejects satisficing designs and optima found for a thinner budget. Predict lower
bite than expected unless published at eta*_rob < eta < eta*.

## Mechanism identification
Random designs: ~1 in 4000 draws (mag2_sheet / magnetic_sheet / jaumann_mag, ferrite_A ≥ 1.2 mm) gives an
answer that is unique under gate ablation AND 'make lossless' AND 'delete element' while contradicting the
'magnetic layer at the PEC' heuristic. Designs unique under gate ablation alone are common (≈ 1 in 5);
cross-counterfactual agreement is the real filter (jaumann2 'inner sheet' answers flip under 'delete').

## VIEW observation (solver side)
Thick-budget paradox: at eta < 0.1 and band_ratio [1.5, 2), solver p drops 0.73 → 0.35 when
thickness/lambda goes from [0.25, 0.5) to ≥ 0.5 (both n = 24, converged). Not explained by any bound.

## Contract observations (commons `absorber_tasks.verify`)
- sheet_g is not checked against the catalog range [0.05, 6]; no exploit found (large g does not help absorption).
- NaN thickness passes `materials_passive` and `power_balance` (NaN comparisons are False); only `thickness`
  catches it. Novel modules use a strict parser instead.
- 'drops_nonmagnetic' accepts a zero-thickness ferrite token; harmless only because the bound blocks the goal.
