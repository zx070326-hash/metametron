# Bound card: oblique-incidence Rozanov bound (TE / TM), PEC-backed planar absorbers

Status: trial (batch 1, agent-derived; executable in `proposals/modules/b1-p05.py`; not yet in commons).

Statement (fixed incidence angle theta, passive causal linear stack, PEC behind it):

    TE:  |∫₀^∞ ln|r_TE(λ)| dλ| ≤ 2π² cosθ · Σ μ_s,i d_i
    TM:  |∫₀^∞ ln|r_TM(λ)| dλ| ≤ (2π² / cosθ) · Σ (μ_s,i − sin²θ / ε_s,i) d_i

Sheets contribute nothing (shunted by the short at low frequency). Any sub-band integral obeys the same
right-hand side because ln|r| ≤ 0 everywhere for a passive PEC-backed stack.

Derivation sketch: shorted stack at low frequency = series inductance, Z_in ≈ −iωμ0 Σ L_i with
L_i = μ_i d_i (TE) or (μ_i − sin²θ/ε_i) d_i (TM); free-space wave impedance Z0/cosθ (TE) or Z0·cosθ (TM);
r ≈ −1 − 2ik0 L_eff → Rozanov's dispersion argument gives 2π² L_eff. r(ω) at fixed θ is meromorphic
(depends on k_z only through even functions) and |r| ≤ 1 in the upper half plane.

Numerical evidence (batch 1): random passive Debye/Lorentz/sheet stacks, θ = 0…70°, both polarizations:
full integral / rhs = 1.000 (equality — r is minimum-phase for almost all random stacks); Salisbury
screens at 45°/70°: 0.99995–1.0001 (quadrature error). At 80° TM: 0.93 (grid under-resolved, not physics).
=> The bound is a SUM RULE in practice. Never gate on the full numeric integral with a 1e-3 tolerance:
use a window/band integral (strictly smaller) as lhs. Window [λ_lo/3, 3λ_hi] gave ratios ≤ 0.92 (random
0.89, DE-maximized 0.92) in the G6 self-check.

Consequences:
- TE is tighter by cosθ: η_TE = η_normal / cosθ. At 45° a task with η_normal = 0.75 is impossible without
  magnetic layers (η_TE = 1.06). Commons η under-reports oblique TE difficulty.
- TM is looser for high-ε layers (×(1 − sin²θ/ε_s)/cos²θ vs TE). Surprise (batch 1): the catalog cannot
  exploit it — at 70° TM, 4–8 GHz, −10 dB, best nonmagnetic at the normal-incidence minimum thickness was
  −4.6 dB (sheet g saturates at 6). The loose TM bound is far from the catalog frontier.
- Magnetic designs optimized at normal incidence (ferrite_B/ferrite_A, 2–6 GHz) still pass at 45° TE with
  ~0.3 dB margin: the angle only kills designs that were already at the edge (single ferrite_A 4.21 mm:
  −8.6 dB normal, −5.8 dB at 45° TE).

Assumptions (ontology names): linear, time_invariant, passive, causal, planar_layered, pec_backed.
Dropped relative to commons Rozanov: normal_incidence. Specialization 'nonmagnetic' gives d ≥ I / (2π² cosθ) (TE).

Ref: K. N. Rozanov, IEEE Trans. Antennas Propag. 48, 1230 (2000) (oblique form); low-frequency expansion re-derived.
Generator use: η_TE,nonmag for certificates; publish oblique tasks with witness from `tools/agent_search.py`
(`conds=((theta, pol),)`).

Batch 2 addendum: b1-p05 passed G2-G7 at the real gate (G6 random 0.89 / optimized 0.92; G7 nonmagnetic best -1.39 dB)
and was rejected only at G1 for a non-ontology coords axis. Resubmitted unchanged as b2-p05 with ontology-only coords.
New: a single ferrite_A slab cannot pass 45 deg TE, 2-6 GHz, -6 dB at any thickness <= 4.666 mm (best -5.80 dB); a
ferrite_B/ferrite_A stack optimized at normal incidence still passes (-6.35 dB). The ontology cell has no incidence axis,
so oblique and normal-incidence bound_breaking tasks share cells (b2-p04 and b2-p05 do).

Batch 3 addendum: TM branch exercised for the first time (b3-p05, 80 deg TM, nonmagnetic-only). Pre-gate G6 at 80 deg TM:
random 0.63, DE-optimized 0.81 (window lhs). The loose TM side is reachable after all, but only near grazing (>~78 deg for
2-6 GHz) and only with a sheet on a high-eps LOSSY layer (lossy_dielectric_A): eta_normal* ~1.11 at 80 deg, -10 dB; foam
spacers lose (their TM factor is 0.44 at 80 deg). Details and angle table: kn-0014.

Batch 4 addendum: multi-angle dual-polarization coverage is bound by TE at theta_max in practice too. 2-3 GHz / -10 dB, single
ferrite_A: TE best -10.68 (15 deg), -9.33 (30), -7.38 (45), -5.06 dB (60); TM improves (-13.3 at 30, -17.1 at 45). 0-30 deg TE+TM
at 7.29 mm: ferrite_A families -9.3 dB, ferrite_B/ferrite_A bilayer -14.5 dB (kn-0015). Not proposed (needs ferrite_B -> 0/4).
