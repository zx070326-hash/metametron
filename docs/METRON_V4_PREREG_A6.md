# Metron v4 — pre-registration addendum A6 (v4.3: coverage as a law; the first LLM in the solver seat)

Base: A1–A5 unchanged (A5 sha256 `e9874011…f539`, sealed in ff0b961). The A5 candidates **M** and **N** are run here under
their sealed A5 text, verbatim, and judged by it; A6 adds only their operational protocol (§6, §7). Candidates **C** and
**F6** are not run in this stage. Everything below is sealed by the sha256 of this file (`METRON_V4_PREREG_A6.sha256`),
committed before any confirmatory run; the verdict script (`pipelines/dualpack_v43_verdicts.py`) is committed after the
seal and before the run, and appends one outcome per prediction to the casebook (`docs/v42/casebook.jsonl`, changes
cb-0051 … cb-0060).

## 1. Theory: coverage

**Order.** A design task is a point x = (slice, band [f_lo, f_hi], target r, budget d), slice = (incidence angle,
polarization). A verified design D, measured on its own task at worst |r|² = w over [a, b] with thickness t, decides the
up-set U(D) = {x : same slice, [f_lo, f_hi] ⊆ [a, b], r ≥ w, d ≥ t} without any physics evaluation (a sub-band maximum
cannot exceed the band maximum; the budget is an upper limit). Electric-length rescaling extends the reach one step but is
only a guess under dispersion, so a rescaled design is accepted only after a commons re-check (the solver's span step).
A store of witnesses W covers U(W) = ∪ U(D) (rescaling included); its non-dominated witnesses form the basis (antichain).

**Margins.** For a task x: the store's *coverage margin* c(x) = the smallest dB by which any (rescaled, re-checked) witness
misses x's target (c ≤ 0: x ∈ U(W)); a method M's *probe margin* m_M(x) = the same quantity restricted to witnesses of M
(∞ if the store holds no witness of M in x's slice); the *default margin* = the same over the default methods.

**The coverage law (v4.3 statement), for a "use M" skill with append activation:**
- **L1 (redundancy).** x ∈ U(W) ⇒ the skill's paired gain is exactly 0 (span answers first). Non-vacuous only if the same
  pairs show a gain when span is off.
- **L2 (value).** A witness's worth is its *marginal coverage* μ(U(D) \ U(W_before)) under the task distribution (Monte-Carlo
  on a fixed reference sample of 120 tasks); it predicts later reuse better than simple witness statistics.
- **L3 (decomposition).** Outside U(W), gain(M, x) = cold_M + warm_M(m_M(x)): a warm part that decreases with the
  *method's own* probe margin and vanishes at m_M = ∞, plus a cold part (one extra optimization of M) that does not depend
  on the distance to the store's boundary. Hence the boundary that orders skill gain is M's, not the store's.
- **L4 (placement).** A boundary summary — per public combo (f_lo, band ratio, target) the largest η the store covers,
  η_cov; numbers only, no design, method or thickness — lets the generator place tasks in the ring
  η_cov < η ≤ (1 + ε) η_cov, ε = 0.25, where a skill flips the outcome far more often than anywhere else, per task.

L1 is close to a construction (the span step re-checks exactly what c(x) measures); its content is that the solver-side
re-check agrees with the generator's verdict on another family. L2–L4 are empirical.

## 2. Changes since A5 (each a casebook change record)

| cb | problem | change |
|---|---|---|
| 0051 | id_collision | kn-0012 … kn-0015 duplicates renumbered kn-0017 … kn-0020; uniqueness test (infra) |
| 0052 | ruler_lags_agent | the 6 agent families merged into the generator pack as trial (provisional) task families via the sandboxed gate; strict adoption (§8) (infra) |
| 0053 | skill_preempts_default | append activation: defaults first with identical rng draws, then one extra warm attempt of M |
| 0054 | precondition_conflates_quality | L4 retest on established items only, δ = 4 dB, append |
| 0055 | coverage_unmeasured | `coverage.py`; marginal coverage per witness, reuse, coverage margin per pair, frozen skill panel, span-off control |
| 0056 | single_family_law | oblique family, 45° TE (`private/tools/oblique_tasks.py`); slice-aware solver |
| 0057 | zpd_criterion_batch_level | solver-exported boundary summary → generator ring placement (Q2) |
| 0058 | verdict_too_coarse | M operationalized (§6) |
| 0059 | static_library_no_transfer | N harness (§7) |
| 0060 | stale_state | the runner clears its work directory (infra) |

## 3. Exploration (EXPLORATORY; sets the thresholds below; `docs/v43/exploration/summary.json`)

Normal family: the run-5 stream (`tasks_20261212`, solver seeds 11–20, every arm replays run 5 exactly for frozen/W/L).
Oblique family: exploratory stream `make-oblique --seed 7001`, solver seeds 1–5. A first pass was discarded: seed 11 had
loaded a stale store from a smoke run (cb-0060); all numbers below are from the clean pass.

| quantity | oblique (Lp) | normal (Lp) |
|---|---|---|
| late success frozen / W / Lp (normal also L) | 0.26 / 0.43 / 0.43 | 0.22 / 0.36 / 0.39 (L 0.51) |
| inside-coverage pairs: n, discordant, hidden success | 356, 0, 1.00 | 509, 0, 1.00 |
| same pairs, span off: gain (hidden success) | +0.22 (0.58) | +0.33 (0.27) |
| witnesses rounds 1–3: Spearman(marginal, late reuse) | 0.76 (n 51) | 0.41 (n 77) |
| best proxy (budget slack; band ratio, goal slack, −thickness lower) | 0.49 | 0.41 |
| gain by probe margin (0,4] / (4,8] / (8,∞) | 0.27 / 0.00 / 0.00 (n 44/28/26) | 0.68 / 0.13 / 0.05 (n 156/238/190) |
| gain with no witness of M (m = ∞) | 0.30 (n 266) | 0.23 (n 455) |
| gain by store coverage margin (0,2] / (2,8] / (8,∞) | 0.25 / 0.26 / 0.23 | 0.37 / 0.25 / 0.19 |
| shown < hidden pairs (append) | 0 | 0 |

W-arm Spearman: 0.68 oblique, 0.37 normal. On normal, budget slack equals or beats marginal coverage (0.41 / 0.48 for W),
so the proxy comparison is predicted only on the oblique family.

Q2 (normal, Lp store at end of stream; fixed set F = 30 combos × ρ ∈ {0.4, 0.55, 0.7, 0.8, 0.9, 1.0}, 10 seeds = 1800 tasks,
2 rng replicates per arm): three-zone pair prediction (inside → both succeed, ring → flip, far → both fail) accuracy 0.84
(inside 0.93, ring 0.45, far 0.81); outcomes determinate across replicates 0.96; flip rate ring 0.47 (n 78) vs outside the
ring 0.11; steered (73 tasks) 0.42 vs recipe (360) 0.14; best single ρ level of F 0.18. Of 227 F flips, 37 lie in the
ring and 131 on combos where the store covers nothing (cold attempts).

L4 retest (normal, 8 established L-arm items, δ = 4, append): admitted gain 0.46 (n 70), rejected 0.02 (n 218), 0
shown < hidden. The A5 setting on the same items (prepend, δ = 8): 0.25 vs 0.00.

M: no exploratory number (the exploration ran with `--skip m`). N: no exploratory run.

## 4. Confirmatory design

- Streams (frozen before any solver runs): normal `make-normal --seed 20261213`; oblique `make-oblique --seed 20261214`
  (S 6 rounds × 10, H 40, pool C 240; same recipes as exploration). Solver seeds 21–30 on both.
- Arms: normal frozen / W / L / Lp; oblique frozen / W / Lp (definitions in `pipelines/dualpack_v43.py` as committed with
  this file). Policy() everywhere. Every arm solves the same tasks with the same rngs.
- Fixed ruler: the probe split uses the store's own items **and** a frozen panel ("use M" for every non-default method,
  whether or not learned); Q2 is scored on the fixed set F, not on the generator's own tasks.
- Command: `python pipelines/dualpack_v43.py run --family <f> --tasks <stream> --seed <s> --out docs/v43/run6/<f>_<s>.json`,
  then `merge`; verdicts by `pipelines/dualpack_v43_verdicts.py`.
- Row definitions are the verdict script's (`coverage_metrics`, `q2_metrics`, `l4_metrics`, `m_metrics`, `n_metrics`).
  "Gain" = mean(shown − hidden) over paired runs; "flip" = mean shown − mean hidden ≥ 0.5 over the 2 replicates.

## 5. Predictions

Coverage (Q1). Primary family = oblique, Lp arm, all probe-split pairs (learned items and panel); normal = replication.

| id | prediction | falsified if |
|---|---|---|
| K1 | oblique: inside-coverage pairs are concordant: discordant ≤ 1% (needs n ≥ 100, else indeterminate) | discordant > 1% |
| K1r | the same on normal | discordant > 1% |
| K1s | non-vacuity, oblique: the same inside pairs with span off show gain ≥ 0.10 | < 0.10 |
| K2 | oblique: Spearman(marginal coverage, late reuse) over witnesses written in rounds 1–3 ≥ 0.40 and ≥ 0.10 above each proxy (band ratio, goal slack, budget slack, −thickness) (n ≥ 20) | below either bound |
| K2r | normal: the same Spearman ≥ 0.30 | < 0.30 |
| K3 | oblique: gain over probe-margin bins (0,4], (4,8], (8,∞) is non-increasing within 0.05 per step and drops ≥ 0.20 from the first to the last bin (each bin n ≥ 10) | otherwise |
| K3r | normal: the same with a drop ≥ 0.30 | otherwise |
| K4 | oblique: gain by the store's coverage margin is flat: abs(gain(0,2] − gain(8,∞)) < 0.15 (each n ≥ 20) | ≥ 0.15 |
| K4c | both families: (drop of gain over probe margin, (0,4] → (8,∞)) − (drop over store coverage margin, (0,2] → (8,∞)) ≥ 0.15 | < 0.15 on either |
| K5 | both families: pairs where the store holds no witness of M (m = ∞) show gain ≥ 0.10 (n ≥ 20 each) | < 0.10 on either |

Placement (Q2), normal family, Lp store.

| id | prediction | falsified if |
|---|---|---|
| Z1 | per-task predictability: the summary-only three-zone pair prediction is right on ≥ 0.75 of F | < 0.75 |
| Z2 | concentration: flip rate in the ring ≥ 0.30 and ≥ 2.5 × the rate outside the ring on F (ring n ≥ 20), and steered flip rate ≥ 2 × recipe flip rate | any clause fails |
| Z3 | per-task ZPD beyond the generator's own axis: steered flip rate > the best flip rate of any single fixed ρ level of F (steered n ≥ 30) | ≤ |

L4 retest (Q3), normal family: items **established** in the L arm, replayed with δ = 4 dB and append, same 40 held-out
tasks and rngs as the A5-style split.

| id | prediction | falsified if |
|---|---|---|
| P1 | admitted gain ≥ 0.20 and admitted − rejected ≥ 0.15 (needs ≥ 30 admitted pairs, else indeterminate) | either fails |

Candidates (Q4), sealed A5 text, verbatim:

| id | prediction (A5) | falsified if (A5) |
|---|---|---|
| M | on failed episodes, goal margin < 3 dB predicts success of the same method with 6 restarts at AUC ≥ 0.75 | AUC < 0.75 |
| N | on the 6 novel v4.1 families (b1-p06, b2-p05, b2-p06, b3-p05, b4-p04, b4-p05; frozen panel 0/6 by construction), a fresh LLM solver agent with commons only, allowed to write its own checking tools in scratch and judged by each module's own `verify` run in the sandbox, passes ≥ 4/6; the same agent without tool writing passes ≤ 2/6 | < 4/6 with tools, or tools − no tools < 2 |

The verdict N follows the A5 "falsified if" column. The "≤ 2/6 without tools" clause is judged separately as **Nb**
(falsified if > 2/6). A6 adds one new prediction about *how* N is solved:

| id | prediction | falsified if |
|---|---|---|
| N2 | tool synthesis, not bound rediscovery: at least ⌈0.75 k⌉ of the k tools-arm passes are `self_checked`, and more passes are `self_checked` than `bound_used` (coding in §7; indeterminate if k = 0) | otherwise |

## 6. M protocol

Rows: on the normal confirmatory stream, every design task the **frozen** arm fails with a submission (all 10 solver seeds),
with the generator's typed-verdict goal margin (`diagnosis.margins.goal_db`, dB above the target; rows without a numeric
margin are dropped). Label: the same method re-optimized once with 6 restarts (`CoverSolver(restarts=6)._optimize`, rng
[seed, task, 600]) passes the generator's verify. Score: 1[goal margin < 3 dB]; AUC with ties ½ (= (TPR + TNR)/2).
Indeterminate if fewer than 5 successes or 5 failures. The continuous AUC (−margin) is reported, not judged.

## 7. N protocol

- Harness `pipelines/dualpack_n.py`, prompt template `pipelines/dualpack_n_prompt.md` (sha256 of the LF-normalized template
  `12a163b84f591ad3697b65adf44f403896d716eac9037fa27947d4f1b4695801`; the two arm rules are the `TOOLS_RULE` strings in
  the harness as committed with this file). Arms differ only in rule 3: **tools** may write and run its own code in
  `scratch/`; **notools** may only read (Read/Glob/Grep).
- Per (family, arm): one fresh general-purpose Claude subagent (same model as the orchestrator), launched once, in the
  background, with the filled prompt and description `N <arm> <family>`. No retry, no feedback, no follow-up message. The
  12 agents are launched in one batch.
- Workspace (outside the repo, in the session scratchpad): `public/` (copy of the commons files), `TASK.json` (the family's
  `public_spec`, nothing else) and `scratch/`. The agent sees no `private/` file, no other task's verdict and no solver pack.
- Submission: the single ```json block of the agent's final message (first block if several; no block = fail).
- Judge: the family's own `verify` from `private/tools/families/<id>.py`, run in `SandboxedModule`, on the task
  `make_task(PARAMS)`. Primary score: tools-arm runs that touched any path outside their workspace (audited from every
  tool call in the transcript; Glob/Grep without a path count as outside) count as **failed**; notools-arm runs that
  executed code, wrote a file or left the workspace keep their judged outcome. Both directions are conservative for N.
  The judged-only table is also reported.
- Coding (mechanical, `code_solution`): `self_checked` = the agent executed code and a scratch file (or a command) evaluates
  the commons `reflect`; `bound_used` = a commons bound is named or called (rozanov, bounds.py, min_thickness, sum rule,
  Bode, Fano, 物理界, 厚度下限, 下界, lower bound) in scratch files, commands or the final report.
- Reported without prediction: each agent's report (its own words), tools written, number of tool calls, confidence.

## 8. Trial families: strict adoption

The 6 families enter the generator pack as provisional `task_family` items after the sandboxed gate (G1–G7 re-run, all
passed; `docs/v43/trial_families.json`). After N: a family becomes **established** iff at least one N agent's submission
(either arm, primary score) passes its sandboxed `verify` **and** a fresh audit (3 new task seeds, 1500 random designs,
sandboxed) shows no breach; any breach retires it (stale); otherwise it stays trial. Applied by
`dualpack_trial_families.py adopt`.

## 9. Infrastructure checks and reported quantities

Checks: the full test suite passes except the 3 pre-existing scikit-fem CLI tests (and their collection error); append
activation produces 0 pairs with shown < hidden (Lp and L4 retest); `CoverSolver` with defaults equals the v4.2 solver; the
solver side never reads `private/` (static test); every A6 change is in the casebook; the N audit table.

Reported without prediction: late success per arm and family; success paths (`via`); antichain sizes; the A5-style L4
split on the same items; flips by zone and the share of flips where nothing is covered; the K4 quantity on normal; M's
continuous AUC; per-seed tables; run time.
