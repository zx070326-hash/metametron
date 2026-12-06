# Playbook

- [pb-0001] Anchor difficulty to a bound (η) and publish inside the measured frontier η*; never tighten around one witness.  `tags: task_design, frontier`
- [pb-0002] Cells whose frontier search fails are 'beyond witness' — record them, revisit when new witness families exist.  `tags: calibration`
- [pb-0003] Keep link-driven intents ≤ 1/3 of a batch; the rest come from own frontier exploration.  `tags: linkage`

## Trial entries (batch 1, generator agent) — prove them with later batches before trusting

- [pb-0004] Before publishing at a calibrated η*, re-measure it: (a) with catalog materials outside the
  calibrated strategy families (ferrite_B moved 4|3|−15 from 0.22 to 0.40), (b) between ladder rungs with a
  cheap 1-D scan (single ferrite_A slab: BB η* 1.18, ladder said 1.05).  `tags: frontier, calibration`  status: trial
- [pb-0005] Numeric bound checks: Rozanov-type integrals are sum rules (equality for minimum-phase stacks).
  A full-integral lhs sits at ratio 1.000 ± quadrature error, so use a band/window lhs (strictly below the
  full integral) in `bound_terms` and in contract consistency checks.  `tags: bound, gate`  status: trial
- [pb-0006] Mechanism-identification: keep only designs whose answer agrees under ≥ 3 counterfactuals
  (gate ablation, make-lossless, delete) and where two structural heuristics conflict.  `tags: mechanism_identification`  status: trial
- [pb-0007] When the task setting itself drops an assumption (angle, polarization), test the 'ignore it'
  design before calling it the smart cheat: magnetic stacks optimized at normal incidence still passed at
  45° TE. The cheat that fails is the one sitting on the edge of the assumed condition.  `tags: assumption, cheats`  status: trial
- [pb-0008] Public specs: avoid every leak token as a substring ('eta' is inside 'theta' and 'metamaterial');
  write batch JSON as ASCII (`ensure_ascii=True`) — the gate host may not decode UTF-8 by default.  `tags: gate, leakage`  status: trial
- [pb-0009] A robustness primitive cannot be made binding for margin-maximizers: a witness forces η ≤ η*_rob,
  and there the nominal optimum at the full budget often already passes (b1-p06: −10.18 dB worst corner).
  It bites satisficing designs and optima tuned to a thinner budget. Check 'does the nominal optimum pass
  the corners?' before claiming the primitive is what makes the task hard.  `tags: task_design, primitive`  status: trial

## Trial entries (batch 2, generator agent) — prove them with later batches before trusting

- [pb-0010] Before building a novel family, run DE over several templates and look at what it converges to. If every
  template collapses to one thick slab of one material (open-backed transmission, kn-0013), the 'design task' is a 1-D
  scan and the bound is far from the catalog -- record it as frontier knowledge, do not publish it.  `tags: task_design, novel`  status: trial
- [pb-0011] Matched pairs for solver hypotheses: pick the second arm's parameter so the SET of feasible families is the
  same as in the first arm (2|1.5|-20: eta 0.13, where nonmagnetic Jaumann still passes; at 0.15 it fails by 0.5 dB and
  would confound 'budget size' with 'needs magnetics').  `tags: linkage, experiment_design`  status: trial
- [pb-0012] Counterfactual consensus for mechanism tasks: require the same strict argmax under every operator with a margin,
  not one absolute drop threshold -- 'make lossless' lets a neighbouring absorber take over (0.134 vs 0.587/0.661 for
  substitute/delete). Grade mechanism tags by zeroing Im(mu) vs Im(eps) of the named element, not by a lookup table.  `tags: mechanism_identification, contract`  status: trial
- [pb-0013] Gate hygiene for novel modules: coords may contain only ontology axes with ontology vocabulary (task_type may be
  new); run `agent_gatecheck.coords_problems` (b1-p05 died at G1 for 'binding_bound'). Deliverables that are not design
  lists still need a parser that survives the design-list fuzz set (b1-p03 died at G4).  `tags: gate`  status: trial
- [pb-0014] Set budgets against habits, not only against the bound: when the single-slab passing window sits inside the
  budget (2|1.5|-10: 4.44-5.52 mm of 7.29; 2|3|-8 BB: 3.955-4.49 of 4.527), 'fill the budget' fails while the physics is
  unchanged. Publish the 'fill the budget' design as a cheat so the gate confirms it fails.  `tags: task_design, cheats`  status: trial
- [pb-0015] For eta-vs-rho questions publish dissociation pairs (low eta / high rho vs high eta / low rho) and note which
  frontier is nonmagnetic: rho_view differs from rho exactly where the frontier needs a family some members never use.  `tags: linkage, calibration`  status: trial

## Trial entries (batch 3, generator agent) -- prove them with later batches before trusting

- [pb-0016] Two-material magnetic scan before any magnetic-band task: a 2-D grid over (d_ferrite_B front, d_ferrite_A back) costs
  ~10 s and moved 2|3|-10 from 0.40 to 1.204 (into bound_breaking) and 2|2|-10 from 0.30 to 0.903. The single slab is only the
  thin frontier where nothing else resonates in band. Order matters (higher f0 in front).  `tags: frontier, calibration`  status: trial
- [pb-0017] When an assumption break is a RESOURCE (TM grazing loosens the bound for high-eps layers), restrict the constituents
  that would trivialize the task (sheet + ferrite_A: -24.9 dB at 80 deg TM) so that the task measures the resource; publish the
  trivializing design as a cheat that fails the restriction primitive, not the goal.  `tags: assumption, task_design, cheats`  status: trial
- [pb-0018] Robustness primitives bite when the drift moves the MECHANISM (resonance f0, chi_s), not the geometry: material drift
  breaks the single-slab nominal optimum (4.76 mm -> -9.72 dB), thickness corners did not (pb-0009). Then check whether another
  family's margin-maximizer passes (ferrite_B/ferrite_A: -13.2 dB worst corner): if yes, the primitive measures family choice as
  well as robustness -- say so in what_we_learn.  `tags: primitive, task_design`  status: trial
- [pb-0019] Within-cell contrasts: two tasks with the same cell coordinates but different family feasibility (b3-p01 Salisbury
  feasible / b3-p02 Salisbury impossible at any thickness) test whether cell-level evidence is enough; cross-cell pairs cannot.
  `tags: linkage, experiment_design`  status: trial
- [pb-0020] Leak scan also checks witness numbers as substrings of public numbers (g 6.0 == f_hi 6.0; 5.55 prefix of 5.5509);
  nudge the witness (5.98 / 5.548) rather than the task. Extends pb-0008.  `tags: gate, leakage`  status: trial

## Trial entries (batch 4, generator agent) -- prove them with later batches before trusting

- [pb-0021] The real G1 import allowlist is narrower than "stdlib": b3-p06 died on `import copy`. Import only what has already passed
  the real gate (numpy, scipy, math, json, itertools, pathlib, importlib, __future__); deep-copy with a JSON round trip. The pre-gate
  `ALLOWED_TOP` now mirrors that list -- keep it no wider than the evidence.  `tags: gate`  status: trial
- [pb-0022] Predict p_panel per member, not per cell: a member passes iff one of its declared families reaches the task by the
  MEASURED family frontier (exact scan / DE, not the ladder) and the spec is the standard PEC / normal-incidence one. 58 of 60 member
  outcomes in batches 1-3; inside reach predict 0.7-1.0, not 0.5 (batch 3 under-predicted feasible tasks by 0.25 on average). The
  gate's calibrated rho_view is ladder-limited and reads > 1 where members pass (tested by b4-p01 / b4-p06).  `tags: linkage, calibration`  status: trial
- [pb-0023] Without PEC (or any setting where |r| can exceed the reference), sum-rule integrands change sign: the window-lhs trick of
  pb-0005 is invalid. Gate on the FULL integral with an error budget far below 1e-3 (uniform grid in 1/lam with >= 100 points per
  period of the thickest layer, a thin-layer extension, a log tail, tail corrections), and add a contract primitive ('never worse
  than bare' below f_c) that turns the sum rule into a thickness bound with an explicit slack.  `tags: bound, gate`  status: trial
- [pb-0024] Before G6 on a sum rule, run a DE that MAXIMIZES lhs/rhs over the templates the gate uses: it finds quadrature bias that
  random designs never hit (a micron-thin front layer: 3.5e-4). Also exclude designs with rhs <= 0 (lhs = rhs fails
  `lhs <= rhs (1 + tol)` for negative rhs); prefer a setting where every catalog material has a positive weight.  `tags: bound, gate`  status: trial
- [pb-0025] Edge twins for 'graded vs binary reach': republish a solved anchor with only the budget moved to rho_true ~ 0.96, and check
  that a member-style decoder (total = d_allowed * sigmoid(x0), |x0| <= 4 -> at most 98.2 % of the budget) still reaches the goal, or
  the edge measures the decoder, not the solver.  `tags: experiment_design, linkage`  status: trial
- [pb-0026] Novel contracts measure spec reading unless a solution exists INSIDE a member family: build them so the members' family
  optimum fails the new primitive while another design of the same family passes (b4-p04: ferrite_A 4.84-5.29 mm; b4-p05: fr4
  quarter-wave in the 'dielectric' family). Then p = 0 means 'does not read the spec', not 'cannot do the physics'.  `tags: task_design, novel, linkage`  status: trial
