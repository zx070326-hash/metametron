# Metron v4.2 — prereg addendum A5 (sealed before the confirmatory run)

Earlier files (`METRON_V4_PREREG.md`, `_A2`, `_A3`, `_A4`) are unchanged; Run 1–4 verdicts stay as recorded.
This addendum covers stage v4.2: strict adoption, a law layer between episodes and skills, executable skill
preconditions, and a deductive red-line card. It answers v4.1's observed failures F1 (promotion too loose), F2 (one
skill name, opposite effects across merged cells) and F5 (experience jumps straight to a skill). The infrastructure
changes for F3 (isolation), F4 (coarse verdicts) and F6 (the ruler lags the agent) carry no prediction here; they are
checked as pass/fail infrastructure. Everything below "Exploration" is a prediction made before any confirmatory data exist.

## Exploration already done (labelled exploratory; not evidence for the predictions below)

All exploration ran on the **run-4 sparse stream** (task seed 20261210: S = 60 tasks in 6 rounds, H = 40; published in
`docs/v41/run4/`), solver seeds 1–5, plus a confirmation pool C (240) and a bound-breaking stream B (30, 3 rounds) built by
`dualpack_v42.make(20261210)`. Summaries and per-seed outputs are in `docs/v42/exploration/`.

E1. Sandbox (`docs/v42/sandbox_check.json`): the 8 novel v4.1 proposals get identical gate verdicts in-process, sandboxed
and in Run 4; 12 red-team modules (repo read, solver-pack read, directory listing, writes outside scratch, writes into the
commons copy, subprocess, subprocess via importlib, socket, ctypes, delete, environment secrets, infinite loop) escape 0 times.
E2. The v4.2 runner's A3 arm reproduces Run 4's learn_A3 exactly on the same stream (late success, skills, established,
stale, per seed 1–5). The A3 arm here is the sealed A1 policy.
E3. Exact witness reuse alone (the frozen arm re-checking its own earlier designs), replayed on run-4 streams
(`explore_span_reuse.py`, `span_reuse.json`): late success 0.193 → 0.233 on the sparse stream, 0.473 → 0.533 on the ZPD
stream. Margins from the typed verdict were not analysed in any saved exploration, so the margin-as-signal idea stays a
candidate (M) with no exploratory number.
E4. Strict adoption window. 16 pairs: 0 promotions in 5 seeds; a "use jaumann2" item whose A3 twin has held-out gain +0.22
went 4–0 (p = 0.0625) and was never retried. 24 pairs: 2 promotions (held-out +0.22, +0.25), the salisbury item that A3
promoted with held-out gain 0.00 went 0–0 and was retired. 32 pairs: the same 2 promotions. S and A3 give identical per-task
outcomes on all 5 seeds (strictness changes what is adopted, not online success over 60 tasks).
E5. Probe margin alone is the wrong precondition: at δ = 2 dB the admitted set's paired held-out gain is 0.036 against 0.103
for the rejected set; at δ = 8 dB, 0.063 against 0.027. Splitting the δ = 8 pairs three ways: **inside the span** (a rescaled
witness of M or of a default method already meets the target) gain 0.000 (n = 135, 0 discordant); **boundary band**
(0 < margin ≤ δ, default does not reach) 0.119 (n = 151, 18–0); far 0.027 (n = 110). Within the band, "use salisbury"
(a default attempt, so the skill only reorders) has gain 0.000 on 96 pairs. Hence the necessity rule below.
E6. Final configuration (δ = 8 dB, necessity on, window 24): late success (rounds 4–6) frozen 0.193, A3 0.260, S 0.260,
W 0.340, L 0.393, LS 0.360; L − A3 per seed +0.20, +0.03, 0, +0.33, +0.10; L − W +0.07, 0, 0, +0.13, +0.07. L creates 12 skill
items against A3's 33; its 3 promotions have held-out gains +0.14, +0.27, +0.18. Probe split on H: admitted 0.298 (n = 57,
17–0), rejected 0.034 (n = 87, 3–0); inside-span pairs n = 77, 0 discordant. δ = 6 dB gave admitted 0.289 against
rejected 0.162 (weaker separation), so δ = 8 is frozen.
E7. Bound-breaking stream: round-1 success frozen 0.04, A3 0.10, W 0.16, R 1.00, L 1.00; over all 3 rounds A3 0.413,
W 0.487, R 1.0. The red-line card decides from the commons bound, not from episodes, so R is expected to pass by
construction; it is sealed as a mechanism check that quantifies the episodes it saves.
E8. Periodic re-confirmation (`reconfirm_every = 10`) never fired in 60-task streams; it is reported, not predicted.

## Code and constants frozen with this addendum

- Commit: the commit that adds this file. Solver side, commons-only (test-enforced): `pipelines/dualpack_solvers_v42.py`
  (`LawSolver`, `law_distiller`); with every switch off `LawSolver` is bit-identical to `ScriptedSolver` (tested). Library:
  `src/metron/dualpack/{convergence,store,laws,casebook}.py`. Runner: `pipelines/dualpack_v42.py`.
- Arms (all: habit2 = ScriptedSolver defaults, attempts 2, restarts 2, explore 0.15):
  **frozen** no store; **A3** `Policy()` (the A1 policy), template distiller, cells; **S** = A3 with
  `Policy(confirm_window=24, confirm_alpha=0.05, confirm_min_pairs=8, confirm_max_tries=2, ablate_p=0.2, reconfirm_every=10)`;
  **W** = A3 policy and distiller plus a law book and `span` (witness re-check and rescaling before optimizing);
  **R** = A3 plus the red-line card only; **L** = `Policy()` with the law distiller (no-op check against the default attempts
  dielectric, salisbury), skills filed at family|task_type, `span`, `probe_db = 8.0`, `necessity = True`, `warm`, `red_line`;
  **LS** = L with the S policy. S stream arms: frozen, A3, S, W, L, LS. B stream arms: frozen, A3, W, R, L.
- Precondition of a "use M" skill (L, LS): admitted iff M is not a default attempt, the best rescaled witness of M lands within
  0 < margin ≤ 8 dB of the target (40-point worst dB), and no rescaled witness of a default method meets the target.
- In-domain set for an item: A3/S/W items, the cell rule (`_covers`); L/LS items with a family, the precondition above.
- Confirmation windows draw unseen in-domain tasks from the pool C in order (rng `[seed, 50000 + i]`); held-out pairs use
  `[seed, 70000 + j]`, the probe split `[seed, 80000 + j]`. Paired = the same task and rngs with the item forced shown vs hidden.
- **Confirmatory data:** `python pipelines/dualpack_v42.py make --seed 20261212 --pool 240 --bb 30` (never used before),
  solver seeds 11–20 (10 seeds). Late = rounds 4–6 of S. "Promotion" = an item with status established at the end of S.
  A promotion is **measured** if it has ≥ 5 in-domain H tasks; its held-out gain = mean(shown − hidden) over them.
  **Null promotion** = measured with gain ≤ 0; **positive** = measured with gain > 0.

## Predictions

| id | prediction | falsified if |
|---|---|---|
| S1 | strict adoption leaves no null promotions: S has at most 1 null promotion over 10 seeds, and its null share (null / measured) is below A3's | S has ≥ 2 null promotions, or S's null share ≥ A3's (if neither arm has a null promotion: S1 passes on the first clause and the comparison is indeterminate) |
| S2 | strict adoption keeps the useful ones: S's positive promotions ≥ ½ of A3's | fewer than ½ (indeterminate if A3 has < 2 positive) |
| S3 | no online cost: mean late success S − A3 ≥ −0.02 | < −0.02 |
| L1 | the law layer helps: mean late success L − A3 ≥ +0.06, and seeds with L > A3 outnumber seeds with L < A3 | either fails |
| L2 | witnesses carry most of it: mean late W − A3 ≥ +0.03 | < +0.03 |
| L3 | skills on the boundary band add to witnesses: mean late L − W > 0 | ≤ 0 |
| L4 | the executable precondition separates where a skill matters: over L's skill items × H absorber tasks, paired gain admitted ≥ 0.15 and admitted − rejected ≥ 0.10 | either fails (indeterminate if admitted n < 20) |
| L5 | inside the span a skill is exactly redundant: among those pairs (min(margin, default margin) ≤ 0), at most 1 pair with shown > hidden and at most 1 with hidden > shown | more (indeterminate if n < 20) |
| L6 | fewer and cleaner skills: L's skill items ≤ ½ of A3's (sum over seeds), and L has at most 1 null promotion | either fails |
| R1 | a deduction replaces learning on bound-breaking tasks: round-1 success R ≥ 0.9 and A3 ≤ 0.5; over the whole B stream R − A3 ≥ +0.3 | any clause fails |

Infrastructure checks (pass/fail, not predictions; run before the confirmatory run and reported with it): the full test
suite passes except the 3 pre-existing scikit-fem CLI tests; sandbox regression identical and 0 escapes (E1); every A5
change is in the casebook (`docs/v42/casebook.jsonl`), and the verdict script appends one outcome per prediction.

Reported without prediction: LS against L and S; success paths (`via`: habit / skill / span_exact / span_rescaled);
confirmation-pool consumption; number of laws; re-confirmation events; per-seed tables; A3, S and L held-out gains.

## Sealed, not run in A5 (candidates; each needs its own run and keeps this text)

| id | idea (source) | prediction | falsified if |
|---|---|---|---|
| N | meta-ability to make task-specific tools (the GSO claim, now [C], since arXiv 2609.32274 is SkillDelta) | on the 6 novel v4.1 families (b1-p06, b2-p05, b2-p06, b3-p05, b4-p04, b4-p05; frozen panel 0/6 by construction), a fresh LLM solver agent with commons only, allowed to write its own checking tools in scratch and judged by each module's own `verify` run in the sandbox, passes ≥ 4/6; the same agent without tool writing passes ≤ 2/6 | < 4/6 with tools, or tools − no tools < 2 |
| C | casebook as second-order memory (SIM) | asked to propose the next mechanism for a recurring problem in this book, fresh agents that can query `Casebook.by_problem` re-propose a falsified alternative in ≤ 1 of 6 cases; agents without it in ≥ 3 of 6 | with ≤ without, or with > 1 |
| M | typed verdict margins as signal (ARBITER, GSR) | on failed episodes, goal margin < 3 dB predicts success of the same method with 6 restarts at AUC ≥ 0.75 | AUC < 0.75 |
| F6 | ruler intake (`accept_frontier_claims`) | rerun of A4's Q4b with the intake on: batch-4 abs(intended ρ − measured ρ) < batch 1 | ≥ batch 1 |

Bugs found after sealing are fixed in a new addendum; the affected predictions keep their original verdicts.
