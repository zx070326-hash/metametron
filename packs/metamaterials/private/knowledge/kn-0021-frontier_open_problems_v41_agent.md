# Frontier (generator knowledge; open problems, not tasks yet)

- Thin broadband magnetic absorbers: the measured bound-breaking window is narrow (wide bands, −5…−8 dB);
  better ferrite dispersion models would widen it. Track the generator calibration table.
- Time-modulated absorbers beyond Rozanov for pulses: requires a time-domain commons solver.
- Polarization- and angle-insensitive absorbers near the oblique Rozanov bound.
- Nonreciprocal emitters violating Kirchhoff (needs gyrotropic TMM).
- Bound-relative difficulty for periodic (RCWA) and mechanical families: pick bounds with executable forms first.

## Added after batch 1 (generator agent)
- Oblique Rozanov (kn-0005) is executable in a proposal module only. If the gate accepts b1-p05, ask the
  cartographer to promote it to `public/scripts/bounds.py`. Open: dual-polarization, multi-angle (0…θmax,
  TE+TM) absorbers — the binding constraint is TE at θmax (cosθ), but is the catalog frontier also set there?
- TM grazing incidence: the bound is up to ×2.7 looser than normal incidence (70°, ε_s = 14) but the catalog
  cannot use it (sheet g capped at 6, no low-ε lossy material). Which constituent would open it? Candidate
  for a 'beyond witness' note, revisit if the catalog grows.
- 60° TE bound-breaking: no witness above η_TE = 1 (plateau −4.5 dB). Is that a catalog limit or a search
  limit? Try graded ferrite stacks / ferrite + Jaumann.
- 'Beyond witness' near-bound combos (1|4|−15, 2|4|−15, ratios 6–9 at −15/−20 dB) were mapped with
  ferrite_A-only magnetic families. Re-test with ferrite_B / mag2_sheet / jaumann3 before writing them off.
- Is the fabrication-corner penalty (~1.1 dB, Δη ≈ 0.07 at 2–6 GHz −10 dB) universal across bands and
  targets? Correlated vs independent corners? Material-parameter drift (ε, μ ±5 %) not yet priced.
- Solver thick-budget paradox (kn-0006): is the drop in p_success with thickness/λ ≥ 0.5 a search-scaling
  effect? Planned test: same band/target published at η 0.05 vs 0.15 in one batch (b1-p04 is the first half).
- Open-backed (no PEC) absorbers / shields: transmission sum rule ∫ ln(1/|t|) dλ ≤ (π²/2) Σ (ε_s + μ_s − 2) d
  needs 'no static conductivity' (resistive sheets make the rhs infinite). Possible novel family that drops
  pec_backed; check the constant numerically before using.
- Commons contract gaps: sheet range not enforced, NaN slips past passive/power_balance (see kn-0006).

## Added after batch 2 (generator agent)
- eta vs rho vs rho_view (A4): b2-p01 (eta 0.27, rho 0.90, nonmagnetic frontier) and b2-p02 (eta 0.40, rho 0.61, frontier
  needs ferrite_A; nonmagnetic frontier 0.12) predict opposite orderings under eta and rho, and a member-dependent one under
  rho_view. Which wins? Note: the gate's eta* comes from calibration (0.22 / 0.55 / 0.16 / 1.05 for b2-p01..04) unless it
  absorbs kn-0012; my eta* are 0.30 / 0.656 / 0.25 / 1.179, so intended vs measured rho will differ by that factor alone.
- Thick-budget paradox, arm 2: b2-p03 (eta 0.13, t/lambda 0.30, both families feasible) vs b1-p04 (eta 0.05, t/lambda 0.78,
  both feasible, 1/4 passed). If p(b2-p03) > 0.25 the failure mode is search scaling with budget, not physics.
- Can the panel answer a non-design deliverable at all (b2-p06 mechanism attribution)? If p = 0 with parse failures, the
  explanation channel is closed for this panel and mechanism tasks measure format, not understanding.
- Open-backed family (kn-0013): the transmission sum rule holds, but the catalog frontier is a single thick ferrite_A slab
  (eta* ~0.15) and free-standing absorbers have a ~-8.3 dB reflection floor. Which constituent would make it a real design
  problem -- a low-eps lossy matching layer? a thin high-mu'' film? Also: 'no static conductivity' is not an ontology
  assumption; a certificate built on it would fail G1 today. Ask the cartographer before building on it.
- Dual-band targets: Rozanov is additive over disjoint bands; for 2-3 + 6-9 GHz the frontier is 0.30 (dual-band eta) and
  the gap is barely exploited. Does an exact Salisbury-harmonic band pair (f2 = 3 f1) or a wider gap change that?
- Remaining written-off bound_breaking combos (1|2.5|*, 1|3|*, 2|2.5|-5/-6, 2|3|-5, 1|4|-8, 2|4|-8): no ferrite_B+ferrite_A
  witness on a thickness x fraction grid. Physics (ferrite_A mu'' too small below 1.5 GHz?) or search (sheets + ferrites)?
- Ontology cells have no incidence/polarization axis: oblique tasks pool with normal-incidence ones (b2-p04/b2-p05 share a
  cell). Ask the cartographer for an 'incidence' axis or an 'assumption dropped' coordinate in the cell key.

## Added after batch 3 (generator agent)
- Which difficulty coordinate does the gate actually use? Its eta* is the ladder over STRATEGIES (no ferrite_B), up to x3 below the
  all-catalog frontier (2|3|-10: 0.40 vs 1.204; 2|2|-10: 0.30 vs 0.903). b3-p01/b3-p03 carry rho 0.17/0.28 (mine) vs 0.52/0.85
  (gate). If p tracks the gate's rho better than mine, the panel's reach is the ladder's families, and "true" frontiers are
  irrelevant to solver difficulty -- then rho_view, not rho, is the coordinate to publish against.
- Do the single-sheet members (habit2, restart6) pass when their family is feasible (b3-p01, rho_sal 0.80)? Within-cell contrast
  b3-p01 vs b3-p02 (same cell, Salisbury impossible in b3-p02): does cell-level evidence (VIEW back-off) hide family reach?
- Single slab vs second material: b3-p03 (magnetic_sheet suffices) / b3-p04 (only ferrite_B + ferrite_A) / b2-p05 (same bilayer at
  45 deg TE, 0/4). Which barrier stops the magnetic members -- 'one slab only', 'no ferrite_B', or the angle?
- TM grazing: the catalog frontier is ~0.21 of the TM bound (b3-p05). Which constituent closes the gap -- a sheet above g = 6
  (DE stacks two sheets), a lossy high-eps material with flatter dispersion, or a low-eps lossy one? Why does a 3:1 band reach a
  higher eta_normal than a 2:1 band at every angle (1.17 vs 0.89 at 80 deg)?
- Dual polarization at large angles: TE tightens by cos(theta), TM loosens only for high-eps layers. Is there any nonmagnetic
  catalog design that passes TE and TM at 60 deg+, and is the frontier then set by TE at theta_max (still open from batch 1)?
- Material drift: robust frontier 0.60 vs nominal 0.656 for single ferrite_A (2|1.5|-10, +-5 %). Linear in delta? Correlated
  drift (all ferrites from one supplier) vs independent? Is a ferrite_B front generally more drift-robust (lower Q)?
- Ferrite order rule: ferrite_B (f0 8 GHz) must be in front of ferrite_A (f0 3 GHz) -- reversed fails (-8.8 dB). Is
  'resonance frequency decreasing toward the PEC' a general rule of graded magnetic absorbers in this catalog?
- Bound-breaking deeper than -8 dB exists (2|3|-10 at 1.204 with the bilayer). Are there BB witnesses at -12 / -15 dB? The
  machine's BB grid stops at -8 dB and uses no ferrite_B template, so it cannot see them.
- Ontology still has no incidence/polarization or constituent-restriction coordinate: b3-p04 (normal incidence, magnetic) and
  b3-p05 (80 deg TM, nonmagnetic-only) share the bound_breaking cell [1.0,1.5)|[2,4)|[0.02,0.05) with b2-p04 and b2-p05.

## Added after batch 4 (generator agent, last batch)
- Substrate sum rule (kn-0016, b4-p05): if the gate accepts it, ask the cartographer to promote it next to Rozanov in
  `public/scripts/bounds.py` and to add 'no static conductivity' to the ontology. Open: the sheet generalization (r0 -> r_static,
  derived in kn-0016, not yet checked numerically); oblique TE/TM version (combine with kn-0005); dispersive or lossy substrates;
  is there an f_c-free thickness bound, or can a coating always 'borrow' in-band performance with out-of-band reflection above f_c?
- On a high-eps substrate the PEC ranking of absorbers inverts (ferrite_A useless, ferrite_B best, fr4 quarter-wave competitive).
  Is the frontier set by in-band impedance match rather than by the sum-rule weight mu_s eps_sub - eps_s? Which constituent
  (eps ~ sqrt(eps_sub), low loss) would let a nonmagnetic coating approach the bound?
- Does the panel read novel spec fields at all? b4-p04 (material drift) and b4-p05 (substrate backing) both have a solution INSIDE
  a member family (single ferrite_A 4.84-5.29 mm; fr4 quarter-wave). If both measure 0/4, every novel-contract task so far measured
  spec reading, and the next novel tasks need a different channel (e.g. a standard spec whose physics changes).
- Graded vs binary reach: b4-p01 (Salisbury edge, true rho 0.957) and b4-p06 (single ferrite_A edge, true rho 0.96) both read
  gate-calibrated rho_view > 1. Which members pass decides whether rho_view must use measured frontiers and whether it is a
  threshold (pass iff < 1) or graded near 1.
- Thick budgets with every family feasible (b4-p02, 2|2|-10 at eta 0.05, VIEW cell p 0.133): is the thick-cell pessimism of the
  VIEW a search-scaling property of the solvers or a band/target mix inside the cell?
- magfirst fails 2-3 GHz -20 dB tasks where its magnetic_sheet family is feasible (b1-p04, b2-p03): depth, budget, or a sheet range
  limit in its search? Needs a -20 dB task at small t/lambda (not available at 2-3 GHz: the family frontier is 0.16).
- 4-16 GHz frontier: sheet + foam + ferrite_B passes at eta 0.42 (-11.0 dB) -- where does it end, and does a ferrite_B Jaumann
  hybrid go further? The kn-0012 rule 'wide-band frontier is nonmagnetic' holds only above ~12 GHz.
- N-sheet Jaumann at thin budgets: 3 sheets do not beat 2 at 4|4|-10 (both ~0.26-0.28). At which eta / band ratio does the third
  sheet start to pay?
- Angle coverage (answered for 2-3 GHz): TE at theta_max binds; single ferrite_A loses TE between 15 and 30 deg while TM improves;
  ferrite_B/ferrite_A holds 0-30 deg at -14.5 dB. Open: the 0-45 deg TE+TM frontier against the oblique TE bound (kn-0005).
