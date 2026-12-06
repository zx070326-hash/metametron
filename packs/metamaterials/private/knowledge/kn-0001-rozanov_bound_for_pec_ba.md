# Bound card: Rozanov (planar, PEC-backed absorbers)

Statement: |∫₀^∞ ln|r(λ)| dλ| ≤ 2π² Σᵢ μ_s,i dᵢ. Executable: `public/scripts/bounds.py`
(`rozanov_min_thickness_nonmagnetic`, `rozanov_bound_proximity`, `rozanov_integral_numeric`).
Commons self-test: random passive causal stacks never exceed it; a Salisbury screen sits at ≈0.999 of it.

Assumptions and how each can be dropped (each drop opens a task family):
- nonmagnetic (μ_s = 1): add magnetic layers; the general bound still holds with real μ_s, so the contract
  checks Σμ_s d. Implemented: `bound_breaking` tasks with η_nonmag > 1.
- time_invariant: temporal switching / modulation; for pulses, Bode–Fano and Rozanov limits can be
  exceeded (Shlivinski & Hadad, PRL 2018 and follow-ups). Needs a time-domain solver — not in commons yet.
- normal_incidence: oblique TE/TM versions of the bound differ; commons TMM supports oblique incidence.
- passive: active/gain media — outside the current catalog, keep as a frontier note.

Generator use: η = required Σμ_s d / available Σμ_s d. Near-bound tasks are published just inside the
measured feasibility frontier η* (witnessed), bound-breaking tasks at η_nonmag > 1 (certified by this card).
