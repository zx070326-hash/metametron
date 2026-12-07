---
name: Planar acoustic absorbers (rigid-backed and fluid-backed layered media)
domain_id: acoustics
summary: Causal, passive layered fluids (porous equivalent fluids, Helmholtz-resonator layers) and micro-perforated panels.
allowed_solvers: ["numpy", "scipy"]
---

# Acoustics commons (v4.4, second domain)

Everything in `public/` is white-box and readable by both the task generator and the solver. Conventions:
time dependence exp(-i ω t); lengths in mm, frequencies in kHz, c_air = 343 m/s; density ρ and compressibility κ are
relative to air (air: ρ = κ = 1); κ is relative to the ADIABATIC compressibility of air, so a porous layer is isothermal at
low frequency (κ_s = γ φ = 1.4 φ) and adiabatic at high frequency (κ_∞ = φ). Viscous flow makes a porous layer's density
diverge at low frequency (drude model, static value infinite). Pressure reflection r; passive means Im ρ >= 0, Im κ >= 0.

- `assets/acoustic_materials.json` — porous layers (foam_A, fiber_B, felt_C), Helmholtz-resonator layers (hr_layer_A/B),
  air, and the micro-perforated panel range (series impedance z = r - i (2π/λ) m).
- `scripts/tmm_acoustic.py` — transfer matrix for (ρ, κ) layers and panels, oblique incidence, rigid wall or fluid exit;
  `self_test()`.
- `scripts/bounds.py` — the rigid-backed absorber bound (cited, Yang et al. 2017) with its assumptions; `required_integral`.
- `scripts/invariants.py` — passivity and power balance.
- `scripts/court_adapter.py`, `scripts/quad.py` — the commons court's evaluator for laws (observables, assumption checkers,
  samplers); `quad.py` is byte-identical to the electromagnetic commons'.
- `laws/` — the commons laws: `REGISTRY.json`, one module per law, `LEDGER.jsonl`, and `CLAIMS.md` (how to submit a claim).
- `assets/ontology.json` — coordinate vocabulary.

Duality with the EM commons (planar layers): (v, p) <-> (E, H) for TM, ρ <-> ε, κ <-> μ, rigid wall <-> PEC, micro-perforated panel (series) <-> resistive sheet (shunt). One caution:
a law does not transfer by renaming alone. Its hidden assumptions transfer too, and the materials that are typical here
(viscous porous layers, ρ_s = ∞; resonators with κ_∞ < 1) sit in corners that are rare in the EM catalog.
