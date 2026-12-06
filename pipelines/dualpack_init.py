"""Seed the v4 dual packs for a domain (idempotent: refuses to reseed a non-empty INDEX).

  generator pack  packs/<d>/private/   curated bound cards, task-type recipes, frontier, playbook, tool index
  solver pack     packs/<d>/solver/    skeleton only — it must converge from its own episodes

Usage: python pipelines/dualpack_init.py [--domain metamaterials] [--packs-root packs]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metron.dualpack import solver_store  # noqa: E402
from metron.dualpack.gen import generator_store  # noqa: E402

WEP = {"physics_family": "wave_em_planar"}
PROV = {"origin": "curated_v4_seed", "evidence": "literature + commons self_test"}

GEN_DOMAIN_MD = """# Generator pack — metamaterials (generator-only)

You make tasks whose difficulty is essential, not arbitrary. Locate every task in the shared
coordinate space (`public/assets/ontology.json`); anchor targets to a physical bound (coordinate
`bound_proximity` = η) and publish only what you can witness or what a bound certifies.

Read order: this file → `meta/playbook.md` → the SKILL.md of the task type you are making →
bound cards in `knowledge/` → `tools/absorber_tasks.py` (realize / verify / public_spec).
Your only window into the solver is `../solver/VIEW.json` (coordinates, counts, declared
assumptions). Never read anything else under `../solver/`.

Legacy assets kept here: `seeds.yaml` (human seeds), `rubric.md`, `oracles/` (black-box, never mounted).
"""

SOLVER_DOMAIN_MD = """# Solver pack — metamaterials (solver-owned)

This pack starts almost empty on purpose: it grows only from your own episodes.

1. Locate the task: compute its coordinates with commons (`public/scripts/bounds.py` gives η;
   `public/assets/ontology.json` gives the vocabulary). If η > 1 under a bound's assumptions,
   the task cannot be solved while all those assumptions hold — decide which one to drop.
2. Retrieve by coordinates (`LayeredStore.retrieve`): established skills are always shown; a
   provisional skill is shown to about half of matching tasks so its value can be measured.
3. Solve with white-box commons physics (`public/scripts/tmm_whitebox.py`) and your own tools.
4. Self-check with `public/scripts/invariants.py` before submitting.
5. Record the episode (success or failure, approach, failure_mode, used_items with shown flags).
   Surprising episodes may become provisional skills; matched outcomes promote or demote them.
"""

ROZANOV = """# Bound card: Rozanov (planar, PEC-backed absorbers)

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
"""

KIRCHHOFF = """# Bound card: Kirchhoff (thermal radiation)

Statement: spectral directional emissivity = absorptivity, both ≤ 1. Executable: `bounds.kirchhoff_ok`.
Assumptions: linear, reciprocal, thermal_equilibrium. Dropping reciprocity (magneto-optical media) allows
emissivity ≠ absorptivity (Zhu & Fan, PRB 90, 220301(R), 2014). Needs a nonreciprocal (gyrotropic) solver;
frontier only for now.
"""

YABLONOVITCH = """# Bound card: Yablonovitch 4n² light-trapping limit

Statement: path-length enhancement ≤ 4n² (`bounds.yablonovitch_limit`). Assumptions: geometric_optics,
ergodic_light_trapping, isotropic, weak_absorption, time_invariant. Wave-optical (nanophotonic) structures
can exceed it over limited bands/angles (Yu, Raman & Fan, PNAS 107, 17491, 2010). Needs RCWA (torcwa
engines in the generator) — frontier only in this commons.
"""

FRONTIER = """# Frontier (generator knowledge; open problems, not tasks yet)

- Thin broadband magnetic absorbers: the measured bound-breaking window is narrow (wide bands, −5…−8 dB);
  better ferrite dispersion models would widen it. Track the generator calibration table.
- Time-modulated absorbers beyond Rozanov for pulses: requires a time-domain commons solver.
- Polarization- and angle-insensitive absorbers near the oblique Rozanov bound.
- Nonreciprocal emitters violating Kirchhoff (needs gyrotropic TMM).
- Bound-relative difficulty for periodic (RCWA) and mechanical families: pick bounds with executable forms first.
"""

NB_SKILL = """# Generator skill: near-bound design task

When: you want hard, witnessed design tasks in `task_type=near_bound_design`.
Procedure: choose band and target → `absorber_tasks.feasibility_frontier` climbs the η ladder with
differential evolution over all families → publish at η ∈ [0.85, 1.0]·η* (thicker than the witness, so the
witness stays valid). Contract: passive, power_balance, thickness, goal (201-pt band), rozanov_consistent.
Never: tighten a target around a single witness; publish without a witness.
Cache η* per (band, target) in `meta/calibration.json`.
"""

BB_SKILL = """# Generator skill: bound-breaking task

When: a bound in commons has an assumption that a real design can drop, or the solver VIEW shows skills
that rely on that assumption (linkage channel `assumption`).
Procedure: set η_assumption > 1 (impossible while the assumption holds — essential by the bound itself),
then find a witness that drops it. Contract adds `drops_<assumption>` (executable check in
`public/scripts/invariants.py`) and keeps `rozanov_consistent` (beating the general bound = bug).
"""

MID_SKILL = """# Generator skill: mechanism-identification task

When: you want tasks that test explanation, not optimization.
Procedure: build an absorbing stack; compute counterfactual drops (remove sheet / make a layer lossless).
Publish only if the largest drop ≥ 0.25 band-mean absorptance and beats the second by ≥ 0.10 (unique answer).
Contract: the named element must give the largest counterfactual drop; the mechanism tag must match the element.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="metamaterials")
    ap.add_argument("--packs-root", default=str(ROOT / "packs"))
    a = ap.parse_args()
    ddir = Path(a.packs_root) / a.domain
    gen = generator_store(ddir)
    if gen.index()["items"]:
        print("generator pack already seeded; refusing to reseed"); return
    gen.init(GEN_DOMAIN_MD)
    gen.add("knowledge", "bound_card", "Rozanov bound for PEC-backed absorbers", {**WEP, "task_type": "near_bound_design"}, ROZANOV,
            status="established", applicability={"assumptions": ["linear", "time_invariant", "passive", "causal", "planar_layered", "pec_backed", "normal_incidence", "nonmagnetic"]}, provenance=PROV)
    gen.add("knowledge", "bound_card", "Kirchhoff emissivity absorptivity", {"physics_family": "thermal_radiative"}, KIRCHHOFF,
            status="established", applicability={"assumptions": ["linear", "reciprocal", "thermal_equilibrium"]}, provenance=PROV)
    gen.add("knowledge", "bound_card", "Yablonovitch light trapping limit", {"physics_family": "wave_em_periodic"}, YABLONOVITCH,
            status="established", applicability={"assumptions": ["geometric_optics", "ergodic_light_trapping", "isotropic", "weak_absorption"]}, provenance=PROV)
    gen.add("knowledge", "frontier", "Frontier open problems", {}, FRONTIER, status="established", provenance=PROV)
    gen.add("skills", "task_recipe", "near bound design task recipe", {**WEP, "task_type": "near_bound_design"}, NB_SKILL, status="established", provenance=PROV)
    gen.add("skills", "task_recipe", "bound breaking task recipe", {**WEP, "task_type": "bound_breaking"}, BB_SKILL, status="established", provenance=PROV)
    gen.add("skills", "task_recipe", "mechanism identification task recipe", {**WEP, "task_type": "mechanism_identification"}, MID_SKILL, status="established", provenance=PROV)
    gen.register_existing("tools", "task_family", "absorber task family realize verify", WEP, "tools/absorber_tasks.py", provenance=PROV)
    gen.add_bullet("Anchor difficulty to a bound (η) and publish inside the measured frontier η*; never tighten around one witness.", ["task_design", "frontier"])
    gen.add_bullet("Cells whose frontier search fails are 'beyond witness' — record them, revisit when new witness families exist.", ["calibration"])
    gen.add_bullet("Keep link-driven intents ≤ 1/3 of a batch; the rest come from own frontier exploration.", ["linkage"])
    sol = solver_store(ddir)
    if not sol.index()["items"]:
        sol.init(SOLVER_DOMAIN_MD)
    print(f"seeded generator pack ({len(gen.index()['items'])} items) and solver skeleton at {ddir}")


if __name__ == "__main__":
    main()
