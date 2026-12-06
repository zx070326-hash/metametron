# Bound card: transmission sum rule for open (no PEC) planar slabs

Status: trial (batch 2, agent-derived and numerically checked; not yet in commons, not yet used in a published task).

Statement (passive, causal, linear, time-invariant planar stack in vacuum, NO static conductivity -- no resistive sheets,
no Drude layers; normal incidence):

    |∫₀^∞ ln|t(λ)| dλ|  ≤  (π²/2) · Σ_i (ε_s,i + μ_s,i − 2) d_i          (static form; physically rigorous)

Within the catalog's dispersion models the exact identity is

    ∫₀^∞ ln|t(λ)|⁻¹ dλ  =  (π²/2) · Σ_i (ε_s,i + μ_s,i − 2·sqrt(ε_∞,i μ_∞,i)) d_i  −  (transmission-zero terms ≥ 0)

i.e. the bound is again a SUM RULE (pb-0005): catalog slabs sit at ratio 0.999 of the ε_∞ form. Use a window integral
for any gate check.

Derivation sketch: thin-slab characteristic matrix gives t·e^{−ik0 d} ≈ 1 + i k0 d ((ε_s+μ_s)/2 − 1) at low frequency,
so ln t_rel ≈ iπ d (ε_s+μ_s−2)/λ; Rozanov's argument (coefficient a of i/λ → bound (π/2)·a) gives (π²/2)(ε_s+μ_s−2)d.
The high-frequency phase term (n_∞ − 1) d enters with the opposite sign, hence the ε_∞ refinement and the strict
inequality of the static form (lossless ε = 4 slab: ratio exactly 1/3 = (4+1−2·2)/(4+1−2)).
A resistive sheet makes ln|t| → ln(2/(2+g)) ≠ 0 as λ → ∞: the lhs diverges, the bound does not apply ("no static
conductivity" is an assumption; it is NOT in the ontology assumption list -- would need the cartographer).

Numerical evidence (batch 2): 40 random passive Debye/Lorentz stacks (1-3 layers): ratio 0.76-0.97 (static form).
Catalog single slabs: foam 0.012, fr4_like 0.42, lossy_dielectric_A 0.89, ferrite_A 0.69, ferrite_B 0.61.

Catalog frontier (see kn-0012): best (ε_s+μ_s−2) per mm is ferrite_A (14); for |t|² ≤ −10 dB over 2-6 GHz the bound
needs ≥ 1.67 mm, the catalog needs a 10.9 mm ferrite_A slab (eta* 0.153); multi-layer stacks do not help. Free-standing
absorbers (R and T both small) hit a ≈ −8.3 dB reflection floor from front-face mismatch.

Ref (from memory, citation not re-checked inside this pack): M. Gustafsson & D. Sjöberg, "Sum rules and physical bounds on
passive metamaterials", New J. Phys. 12, 043046 (2010) (slab transmission sum rule); the constant above was re-derived and
checked numerically here, so it does not rest on the citation; K. N. Rozanov, IEEE TAP 48, 1230 (2000) for the method.
Assumptions (ontology names where they exist): linear, time_invariant, passive, causal, planar_layered, normal_incidence;
dropped relative to commons Rozanov: pec_backed; extra (not in ontology): no static conductivity.

Batch 4 cross-reference: the reflection-side sibling for a stack on a dielectric HALF-SPACE (still no PEC) is kn-0016:
int ln(|r0|/|r|) dlam <= 2 pi^2 sum d (mu_s eps_sub - eps_s)/(eps_sub - 1), first used in b4-p05. Unlike this card's free-standing
case, the half-space version gives a real design problem in the catalog (fr4 quarter-wave vs single ferrite_B).
