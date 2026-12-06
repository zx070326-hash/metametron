# Metron v4 — prereg addendum A3 (sealed before run 3)

Earlier files unchanged. Run 2 (seed 20261207) final: D1r +10.0 pp exactly (meets "≥ +10" by the letter;
not significant), D2r FALSIFIED (0 established / 3 stale), D3r/D6r/D7r FALSIFIED (0 bound-breaking tasks),
D4r PASS (0.117).

Changes since run 2 (all decided before run 3):
1. The generator pack ships the post-run-2 feasibility sweep in `private/meta/calibration.json`
   (5 of 18 bound-breaking combos feasible, all at η = 1.05). Exploration, not a test.
2. Generator write path: every task outcome becomes a generator episode in `private/` through the same
   `ingest_episode`; the generator's capability map is its model of the solver; surprising outcomes become
   provisional lessons.
3. ZPD steering: up to half of the generator's own near-bound intents target the η bin where its model of the
   solver predicts success closest to 0.5 (published thicker than the witness, so the witness stays valid).
4. `private/AGENT.md`: the generator-agent brief (not executed by the scripted run).

Run 3: section-A setup, seed **20261208**.

| id | prediction | falsified if |
|---|---|---|
| D1a | learning − frozen, rounds 4–6, ≥ +10 pp | ≤ 0 pp |
| D2a | ≥ 1 provisional→established and ≥ 1 →stale | either is 0 |
| D3a | ≥ 2 bound-breaking tasks in rounds 2–6; all η_nonmag > 1; assumption intents ⊆ {nonmagnetic}; link share ≤ 1/3 | any fails |
| D6a | assumption-intent realization rate, rounds 2–6, ≥ 40 % | < 40 % |
| D7a | bound-breaking tasks: learning-arm success ≥ frozen-arm success (pooled) | learning < frozen |
| D8a | learning-arm success on ZPD-steered tasks, rounds 3–6 pooled, within [0.25, 0.75] | outside |
| D9a | generator pack gains ≥ 1 provisional lesson from its own episodes | 0 |
