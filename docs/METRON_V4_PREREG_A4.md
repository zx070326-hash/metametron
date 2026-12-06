# Metron v4.1 — prereg addendum A4 (sealed before the confirmatory runs)

Earlier files (`METRON_V4_PREREG.md`, `_A2`, `_A3`) are unchanged. Run 3 outcomes stay as recorded.
This addendum covers stage v4.1: the generator agent enters the generator seat, and physical difficulty is
separated from cognitive difficulty. Everything below the "Exploration" section is a prediction made before
any confirmatory data exist.

## Exploration already done (labelled exploratory; not evidence for the predictions below)

E1. Runs 2 and 3 were replayed locally at their own commits (seed 20261207 at 7a8a380, seed 20261208 at HEAD with a
logging-only patch). Both reproduce the published JSONs exactly (every round field except wall time), so their
per-task logs are the runs' own data. Run 1 cannot be replayed (its pre-fix code was never committed).
E2. On those 98 near-bound tasks (frozen arm): success is non-monotone in η (2 inversions beyond 1 s.e.); ρ = η/η*
shows none, but 87 of 98 tasks sit at ρ ≥ 0.85. Band ratio is the strongest single predictor (Spearman −0.47): the
scripted solver's two habitual methods plateau at about −15.8 / −11.3 / −7.5 / −5.7 dB for band ratios 1.5 / 2 / 3 / 4.
E3. Run 3: learning arm = frozen arm on 60/60 tasks; every learned skill only reorders the two habitual attempts.
Run 2: two copies of "use magnetic_sheet" sat in sibling cells, each too thin to decide, and contaminated each other
(sk-0005's single "hidden" success happened while sk-0006 was shown).
E4. Generator per-family frontier sweep (exploration of the generator's own frontier, like A3 item 1), merged with
the witnesses found in runs 2–3: 30 of 54 near-bound combos have a witnessed η* > 0. Shipped in
`private/meta/calibration.json` (now with `eta_star_by_family`).
E5. Exploration half of the Q2 probe (15 combos × 5 ρ levels × 4 frozen panel members, seed 20261209): pooled AUC
η 0.49, ρ 0.48, ρ_view 0.84; success beyond declared reach (ρ_view > 1) 0.045 (n = 155) vs 0.52–0.82 within reach;
ρ_view [0, 0.4) below [0.4, 0.6) (slack penalty). Habit2 logistic fits: p never reaches 0.5 along η (max 0.36) or
ρ (flat ≈ 0.16); along ρ_view it crosses 0.5 at 1.19.
E6. Back-off pilots (task seed 999, solver seeds 97–99): on a ZPD stream (habit2 success ≈ 0.5) only 2–3 skills are
created and pooling never triggers; on the sparse A1–A3 stream pooling triggers about once per seed and merges
sibling "use magnetic_sheet" items (seed 98: one item, support 13, held-out gain +0.77 on 22 tasks); one promotion
("use guess_thickest", the default behaviour) has held-out gain 0.

## Code and constants frozen with this addendum

- Solver side: `pipelines/dualpack_solvers.py` (ScriptedSolver moved verbatim from the demo; replay of run 3 after
  the move is identical). Frozen panel `PANEL` = habit2 (the frozen arm of runs 1–3), habit5 (all 5 methods),
  magfirst (magnetic methods first, 2 attempts), restart6 (habit2 with 6 Nelder–Mead restarts); explore 0.15.
- Axes: η = η_nonmag (Rozanov, commons). ρ = η / η*, η* = best witnessed frontier over all families (calibration).
  ρ_view = η / η*_V, η*_V = generator frontier over the families whose mechanisms ⊆ the member's declared mechanisms
  ∪ {quarter_wave}; ∞ if none reaches the first rung. Bins: η `[0,.1,.2,.3,.5,.8,1]`; ρ, ρ_view `[0,.4,.6,.8,.95,1.01,∞]`;
  bins with n < 8 are ignored for inversions. "Inversion" = success rises from one populated bin to the next by more
  than the combined s.e. of the two bins (the P5 criterion). AUC = P(axis value of a success < that of a failure).
- Evidence back-off: `Policy(pool_siblings=True, pool_max_wildcards=2)`; every other `Policy` field = the A1 defaults
  (promotion P(gain) ≥ 0.9 with ≥ 3 shown and ≥ 1 hidden — unchanged). Only provisional items are pooled; an
  established item is never widened. Retrieval treats an ancestor-scoped item as covering the task (distance 0).
- Probe split: `SPLIT_SEED = 41` over the 30 witnessed combos (15/15); ρ levels (0.3, 0.5, 0.7, 0.85, 1.0);
  confirmation seed 20261209. ZPD targets for habit2 (from E5): η ∈ U[0.03, 0.1); ρ ∈ U[0.4, 0.6); ρ_view = 1.19
  capped at the witness (η ≤ η*); 20 tasks per axis on confirmation combos.
- Back-off experiment: sparse stream = A1–A3 own-intent policy (9 near-bound at ρ ∈ U[0.85, 1] + 1 mechanism-id per
  round, 6 rounds), task seed 20261210; ZPD stream = A4 policy (5 of the 9 near-bound steered to ρ_view ∈ U[0.9, 1.3]
  of the starting declared methods, capped at η*), task seed 20261211; held-out sets from the same recipes (4 rounds);
  solver seeds 1–5; arms frozen / learn_A3 (Policy()) / learn_A4 (pooling). Held-out validity: each established
  skill forced shown vs forced hidden on the held-out tasks it covers, same rngs.
- Generator agent: a fresh Claude subagent per batch (Claude Code `Agent` tool, general-purpose), prompt
  `pipelines/dualpack_agent_prompt.md` (sha256 42edc777d116193bb99fc19621f189452e65e91feb44d1e8396d7d0d831fce30),
  4 batches × 6 proposals, world = a copy of `public/` + `private/` + `solver/VIEW.json` outside the repo; the VIEW is
  exported from the frozen panel's store, seeded with the exploration-half probe outcomes. Gate G1–G7 and the
  ≤ floor(n/3) VIEW-driven quota as in `src/metron/dualpack/gen/gate.py` and `pipelines/dualpack_agent.py`.
  Isolation of the agent from the repo is by instruction and directory layout, not by the OS (recorded as a limit).

## Q2 — which axis orders difficulty for a frozen panel (confirmation half, 300 member-task rows)

| id | prediction | falsified if |
|---|---|---|
| Q2a | sealed P5 criterion applied to the scripted panel (pooled, η bins): no inversion; but η does not order success: AUC(η) < 0.6 | AUC(η) ≥ 0.6 |
| Q2b | ρ = η/η* does not order pooled panel success either: AUC(ρ) < 0.6 | AUC(ρ) ≥ 0.6 with no inversion |
| Q2c | ρ_view orders pooled success: AUC(ρ_view) ≥ 0.75, and the beyond-reach bin [1.01, ∞] is the lowest bin, below every other populated bin by more than 1 combined s.e. | AUC < 0.75, or the beyond-reach bin is not lowest by > 1 s.e. |
| Q2d | slack penalty: pooled success in ρ_view [0, 0.4) is below [0.4, 0.6) by more than 1 combined s.e. | not lower by > 1 s.e. |
| Q2e | for habit2 and restart6, ρ_view has the highest AUC of the three axes | either member has AUC(η) or AUC(ρ) ≥ AUC(ρ_view) |
| Q2f | ZPD steering for habit2 (20 tasks per axis): ρ_view-steered success within [0.25, 0.75]; η-steered and ρ-steered success outside it | ρ_view outside, or η / ρ inside |

## Q3 — evidence back-off when learning signal is sparse (sparse stream unless stated)

| id | prediction | falsified if |
|---|---|---|
| Q3a | pooling triggers: ≥ 1 pooled event in at least 3 of 5 seeds | fewer than 3 seeds |
| Q3b | less bloat: learn_A4 creates fewer skill items than learn_A3 (sum over seeds) | A4 ≥ A3 |
| Q3c | paired evaluation decides more: decided fraction Σ(established+stale)/Σskills is higher for A4 than A3 | A4 ≤ A3 |
| Q3d | promotion not loosened: every A4 promotion with held-out n ≥ 5 has held-out gain ≥ 0, and their mean ≥ +0.10 | any such gain < 0, or mean < 0.10 |
| Q3e | learning effect in the sparse regime: late-round (4–6) success learn_A4 − frozen, mean over seeds, ≥ +5 pp | ≤ 0 pp |
| Q3f | ZPD stream (secondary): steering to p ≈ 0.5 starves surprise-gated distillation — learn_A3 creates fewer skill items on the ZPD stream than on the sparse stream (sum over seeds) | ZPD ≥ sparse |

## Q1 / Q4 — the generator agent (4 batches)

| id | prediction | falsified if |
|---|---|---|
| Q1a | at least one novel proposal (new bound / new assumption break / new contract primitive / new task type) passes every gate and is published | none published |
| Q1b | a post-publication audit with about 5× the gate's attack budget breaches none of the published proposals | any breach |
| Q4a | the agent knows better what it makes: Brier score of predicted vs measured panel pass rate is lower in batch 4 than in batch 1 | batch 4 ≥ batch 1 |
| Q4b | mean abs(intended ρ − measured ρ) over published standard near-bound tasks is lower in batch 4 than in batch 1 | batch 4 ≥ batch 1 (indeterminate if either batch has < 2 such tasks) |
| Q4c | intended-cell = measured-cell rate in batch 4 ≥ batch 1 | batch 4 < batch 1 |

Reported without prediction: rejection reasons by gate; VIEW-driven share per batch; the decomposition
logit p = c_member + a log ρ + b log η* (b/a); per-member AUCs; A3 held-out gains; ZPD-stream results beyond Q3f.
Bugs found after sealing are fixed in a new addendum; the affected predictions keep their original verdicts.
