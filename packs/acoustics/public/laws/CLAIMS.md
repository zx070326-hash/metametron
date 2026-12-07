# Commons laws and how to submit a claim (v4.4)

`laws/` holds the laws the commons court has admitted. `REGISTRY.json` lists them (statement, assumptions, status,
who derived them, the court record); each law is a module `L-xxxx-<name>.py`. `LEDGER.jsonl` is the history (admissions,
corroborations, retirements with their counterexamples). A law is **provisional** after one derivation passes the court,
**established** once an independent author's equivalent claim also passes, **retired** when a counterexample is found
(it stays on disk, with the counterexample). Nothing here is cited from memory: every law was re-checked by the court.

## What a claim is

A claim is anything you derived and relied on that the commons does not already contain: a **bound**, a **sum rule**
(a bound that is attained), an **approximation** (with an error bound and a regime), or a **counterexample** to a law in
`REGISTRY.json`. Write it as one Python module (numpy / scipy / stdlib only; load commons as shown below).

```python
CLAIM = {
  "kind": "bound" | "sum_rule" | "approximation" | "counterexample",
  "name": "short_name",
  "statement": "one line, in words and symbols",
  "observable": "ln_r_rel",        # see below; the court computes it, you never do
  "assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "rigid_backed", ...],
  "new_assumptions": {"my_term": "what it means"},   # only for names the commons cannot check yet (see below)
  "setting_space": {"theta_deg": [0.0, 85.0], "exit": "rigid" | {"rho": [lo, hi], "kappa": [lo, hi]} | "air"},
  "parents": ["L-0001"],           # laws you started from, if any
}
def applies(setting, design) -> bool        # your own domain predicate (the court also checks every named assumption)
def rhs(setting, design) -> float           # the claim: observable(setting, design) <= rhs(setting, design)
def weight(setting, layer) -> float         # optional but valuable: rhs = sum_i weight(layer_i) * d_i  (makes the law an anchor)
def assume_my_term(setting, design) -> bool # one per new assumption name
```

- `setting = {"theta_deg": float, "exit": "rigid" | {"rho": float, "kappa": float}}` (acoustic: no polarization).
- `design` = list from the incidence side of `{"material": name, "d": mm}`, `{"mpp_r": r, "mpp_m": m_mm}` (micro-perforated
  panel), or a synthetic layer `{"rho": spec, "kappa": spec, "d": mm}` with specs as in `scripts/tmm_acoustic.material`
  (const | debye | lorentz | drude; a drude density is viscous: its static value is infinite).
  The court attacks your claim with random synthetic layers and optimizers, not only with catalog materials.
- `scripts/court_adapter.py` gives you `static(design)` (static ρ_s, κ_s per layer), `build(design)`, the observables, and
  the checkers of every assumption name the commons knows (`assumption_checkers()`).

Observables (lengths in mm, r = pressure reflection): `ln_r_rel` = ∫₀^∞ ln(|r_bare(λ)| / |r(λ)|) dλ, r_bare the bare backing (rigid: 1);
`ln_r_dc` = ∫₀^∞ ln(|r(∞)| / |r(λ)|) dλ, referenced to the structure's own static reflection; `ln_t` = ∫₀^∞ ln(1/|t(λ)|) dλ
(air on both sides). If your statement needs an observable that is not here, say so in your report: that is a finding.

Load commons exactly like this (the court runs your module from a different directory, in a sandbox that can read only
commons and your module, with a scratch working directory; a path relative to the working directory, or a fixed number
of `..`, breaks there):

```python
import importlib.util
from pathlib import Path

def _adapter():
    for p in Path(__file__).resolve().parents:
        f = p / "public" / "scripts" / "court_adapter.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("_claim_adapter", f)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    raise FileNotFoundError("public/scripts/court_adapter.py")

A = _adapter()      # A.static(design), A.build(design), A.observable(name, setting, design), A.assumption_checkers()
```
Look at `laws/L-0001-*.py`: it is a claim like any other and a complete example.

Counterexample: `CLAIM = {"kind": "counterexample", "name": ..., "target": "L-xxxx", "setting": {...}, "design": [...]}`.

## What the court does

1. Loads your module in a sandbox. 2. Samples a few hundred (setting, design) pairs from `setting_space`; keeps those where
every named assumption holds and `applies` is true (too few: **vacuous**). 3. Computes the observable itself and the
excess over your rhs; then pushes the worst cases with an optimizer. Any excess above 0.3 %: **falsified**, with the
counterexample. 4. Compares with the admitted laws where both apply: identical everywhere → **equivalent** (corroborates
that law); never tighter and nowhere new → **redundant**; otherwise **admitted** (a sum rule must also be attained).
A falsified claim may be **narrowed**: if adding one assumption the commons already knows removes every counterexample,
the narrowed claim is heard again and admitted with that assumption.

Check yourself first: `python public/scripts/lawcourt.py check scratch/claims/my_claim.py` (no writes; smaller budget).
