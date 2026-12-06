# Metron v4 — prereg addendum A2 (sealed before run 2)

`METRON_V4_PREREG.md` is unchanged. Run 1 (seed 20261206) outcomes are final:
D1 PASS (+20.0 pp), D2 PASS (2 established, 1 stale), D4 PASS (0.133 skills/episode),
**D3 FALSIFIED** (0 bound-breaking tasks realized), **D5 FALSIFIED** (searches/task 1.1 → 1.3).

Root causes found after run 1 (bugs, not tuning):
1. Calibration wrote a (band, target) combo off as infeasible after ONE failed differential-evolution
   search; the search is stochastic, so all 9 bound-breaking combos tried were killed, including one
   that had a witness in earlier testing. Fix: write off only after 2 independent failures; reuse
   known-feasible combos (with cached witness) with probability 0.5.
2. The assumption channel targeted every assumption in the Rozanov card (incl. `normal_incidence`,
   `pec_backed`) although the absorber family can only realize `nonmagnetic` drops; those intents were
   silently realized as nonmagnetic tasks. Fix: `plan_next` takes `breakable` (assumption → bound) from
   the domain tool and never emits unrealizable intents.
3. The mechanism-identification intent was the last own intent and was truncated by the link quota.
   Fix: it is placed first.
D5 is withdrawn as ill-posed: per-task search cost is dominated by deliberate exploration of new combos.

Run 2: identical setup to section A except seed **20261207**.

| id | prediction | falsified if |
|---|---|---|
| D1r | learning − frozen success, rounds 4–6, ≥ +10 pp (replication) | ≤ 0 pp |
| D2r | ≥ 1 provisional→established and ≥ 1 provisional→stale (replication) | either is 0 |
| D3r | ≥ 2 bound-breaking tasks realized in rounds 2–6; all have η_nonmag > 1; assumption intents ⊆ {nonmagnetic}; link share ≤ 1/3 every round | any fails |
| D4r | solver skills ≤ 0.35 × episodes (replication) | > 0.35 |
| D6r | realization rate of assumption-channel intents over rounds 2–6 ≥ 40 % | < 40 % |
| D7r | on bound-breaking tasks (pooled rounds 2–6) learning-arm success ≥ frozen-arm success | learning < frozen |
