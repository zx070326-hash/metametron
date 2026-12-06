# Generator skill: near-bound design task

When: you want hard, witnessed design tasks in `task_type=near_bound_design`.
Procedure: choose band and target → `absorber_tasks.feasibility_frontier` climbs the η ladder with
differential evolution over all families → publish at η ∈ [0.85, 1.0]·η* (thicker than the witness, so the
witness stays valid). Contract: passive, power_balance, thickness, goal (201-pt band), rozanov_consistent.
Never: tighten a target around a single witness; publish without a witness.
Cache η* per (band, target) in `meta/calibration.json`.
