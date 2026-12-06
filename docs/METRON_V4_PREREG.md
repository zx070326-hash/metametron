# Metron v4 — pre-registration (sealed before any run)

Sealed: 2026-12-06 (Asia/Shanghai). The SHA-256 of this file is stored in `METRON_V4_PREREG.sha256`
and in the commit that adds it. Any change after a run is a new prereg, not an edit.

## A. Mechanism checks for this stage (scripted, no-LLM solver; `pipelines/dualpack_demo.py`)

These test that the machinery behaves as designed. They are not scientific claims about LLM agents.

Setup fixed in advance: domain `metamaterials`, task family PEC-backed planar absorbers (commons TMM),
6 rounds × 10 tasks, seed 20261206, two solver arms on the *same* tasks each round:
`learning` (ingests episodes into `solver/`) and `frozen` (same solver, pack never updated).
Solver budget: 2 strategy attempts per task; default habit order is nonmagnetic-first.
Round 1 uses only the generator's own intents; from round 2 the generator reads `solver/VIEW.json`.

| id | prediction | falsified if |
|---|---|---|
| D1 | learning − frozen success rate over rounds 4–6 ≥ +10 pp | difference ≤ 0 pp |
| D2 | ≥ 1 provisional→established and ≥ 1 provisional→stale transition | either count is 0 |
| D3 | from round 2, ≥ 1 assumption-channel intent targeting `nonmagnetic`; every realized `bound_breaking` task has η_nonmag > 1; link-driven share ≤ 1/3 in every round | any of the three fails |
| D4 | stored solver skills (all statuses) ≤ 0.35 × learning-arm episodes | ratio > 0.35 |
| D5 | generator frontier searches per realized task fall from round 1 to round 6 (calibration cache) | round-6 value ≥ round-1 value |

## B. Science-level hypotheses for the LLM-agent stage (sealed now, not run in this stage)

| id | hypothesis | prediction | falsified if |
|---|---|---|---|
| P1 | method-assumption attacks teach more transferable skills than gap filling | at equal generator budget, held-out-cell success after an assumption-attack curriculum exceeds a gap-filling curriculum by ≥ 5 pp | difference ≤ 0 pp |
| P2 | layers converge in order of verifiability | tools/knowledge reach K=5 no-change runs before skills; meta (playbook) last | skills converge before tools/knowledge |
| P3 | surprise gating limits bloat at no cost | vs distilling every episode: ≥ 50 % fewer stored skills and ≤ 2 pp loss in held-out success | fewer than 50 % saved, or loss > 2 pp |
| P4 | most one-shot skills do not survive matched evaluation | provisional→established rate < 30 % | rate ≥ 30 % |
| P5 | the bound coordinate η orders difficulty | solver success decreases monotonically across η bins within a physics family | any adjacent η bin inversion beyond 1 s.e. |

## C. Thresholds frozen with this prereg

`metron.dualpack.convergence.Policy` defaults (surprise ≥ 1 bit, ≤ 3 provisional per cell, explore 0.5,
promote at P(gain) ≥ 0.9 with ≥ 3 showings, demote at P(gain) ≤ 0.3 with ≥ 6 observations, TTL 8 showings,
compile queue at ≥ 5 uses, convergence K = 5) and `metron.dualpack.gen.linkage.LinkPolicy` defaults
(link share ≤ 1/3, gap if n < 3 or p ≤ 0.35).
