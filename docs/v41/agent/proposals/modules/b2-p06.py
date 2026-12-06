"""b2-p06 -- mechanism identification graded by counterfactual consensus + loss-channel counterfactual.

Why a module (and not the standard type). b1-p03 (standard mechanism_identification) was rejected at G4: the commons
`absorber_tasks.verify_mechanism` calls `answer.get(...)` and crashes on every non-dict fuzz input (10/11 crashes).
Its mechanism check is also a lookup table (material -> allowed tags), i.e. an answer key in disguise.

Two new contract primitives (no answer key anywhere; the verifier recomputes everything from the public design):
  counterfactual_consensus   the named element must give the strictly largest drop of band-mean absorptance under EACH of
                             three counterfactuals applied to that element alone (drop >= 0.10 under each, >= 0.25 under
                             at least one -- 'the absorption collapses'):
                               substitute  layer -> foam of equal thickness (foam -> fr4_like); sheet -> removed
                               lossless    layer -> Im(eps) = Im(mu) = 0 (real parts kept); sheet -> removed
                               delete      element removed, the rest of the stack closes up
                             (the design is published only if all three agree with margin >= 0.10 over the runner-up, so the
                             answer does not depend on which counterfactual a solver happens to use)
  loss_channel_counterfactual the mechanism tag is graded by WHICH loss channel of that element carries the absorption:
                               magnetic_absorption  if zeroing Im(mu) of the element drops absorptance more than zeroing Im(eps)
                               debye_relaxation     if the reverse holds (margin >= 0.10 required at publication)
                               sheets: salisbury_screen | jaumann_multisheet (resistive loss; sheets have one channel)
Design (from b1-p03, 4-8 GHz): sheet g=0.1584 / foam 0.6728 / ferrite_B 2.2079 / ferrite_A 1.2078 mm / PEC.
Two structural heuristics disagree: "the magnetic layer at the PEC (max H) absorbs" -> ferrite_A (element 3); "the loss peak
must sit in band" -> ferrite_B (f0 = 8 GHz, gamma = 10 GHz; element 2). All three counterfactuals pick element 2.

Only numpy / stdlib; commons loaded by path from the pack's public/ directory.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np


def _find_public() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_whitebox.py").exists():
            return p / "public"
    raise FileNotFoundError("commons public/ not found above this module")


_PUB = _find_public()


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_b2p06_{name}", _PUB / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


tmm = _load("tmm_whitebox")
CATALOG = tmm.load_catalog()
C = tmm.C_MM_GHZ
MECH_VOCAB = tuple(json.loads((_PUB / "assets" / "ontology.json").read_text(encoding="utf-8"))["axes"]["mechanism"]["values"])
N_BAND = 101
MIN_DROP_EACH, MIN_DROP_ANY, MIN_GAP, MIN_CHANNEL_GAP = 0.10, 0.25, 0.10, 0.10
OPERATORS = ("substitute", "lossless", "delete")
SHEET_TAGS = ("salisbury_screen", "jaumann_multisheet")

PARAMS = {"f_lo": 4.0, "f_hi": 8.0,
          "design": [{"sheet_g": 0.1584}, {"material": "foam", "d": 0.6728},
                     {"material": "ferrite_B", "d": 2.2079}, {"material": "ferrite_A", "d": 1.2078}]}


# ----------------------------------------------------------------------------------------------- physics helpers
def _lams(task: dict) -> np.ndarray:
    return C / np.linspace(task["f_lo"], task["f_hi"], N_BAND)


def _realpart(x):
    if callable(x):
        return lambda lam, _f=x: np.real(_f(lam)) + 0j
    return complex(np.real(x))


def _imag_zero(layer: dict, key: str) -> dict:
    out = dict(layer)
    out[key] = _realpart(layer.get(key, 1.0))
    return out


def _band_A(stack: list[dict], lam: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        return float(np.mean(tmm.reflect(stack, lam)["A"]))


def _counterfactual_stack(design: list[dict], i: int, op: str) -> list[dict]:
    """Stack with counterfactual `op` applied to element i only."""
    base = tmm.build_stack(design, CATALOG)
    if op == "delete" or (op in ("substitute", "lossless") and "sheet_g" in design[i]):
        return base[:i] + base[i + 1:]
    if op == "substitute":
        d = [dict(e) for e in design]
        d[i]["material"] = "foam" if d[i]["material"] != "foam" else "fr4_like"
        return tmm.build_stack(d, CATALOG)
    if op == "lossless":
        st = list(base)
        st[i] = _imag_zero(_imag_zero(st[i], "eps"), "mu")
        return st
    raise ValueError(op)


def _channel_drops(design: list[dict], i: int, lam: np.ndarray, a0: float) -> dict:
    base = tmm.build_stack(design, CATALOG)
    out = {}
    for key, tag in (("mu", "magnetic_absorption"), ("eps", "debye_relaxation")):
        st = list(base)
        st[i] = _imag_zero(st[i], key)
        out[tag] = a0 - _band_A(st, lam)
    return out


def analyse(task: dict) -> dict:
    """All counterfactual drops for the public design (recomputed by verify; no stored answer key)."""
    design, lam = task["design"], _lams(task)
    a0 = _band_A(tmm.build_stack(design, CATALOG), lam)
    drops = {op: [a0 - _band_A(_counterfactual_stack(design, i, op), lam) for i in range(len(design))] for op in OPERATORS}
    return {"A0": a0, "drops": drops}


def _unique_argmax(v: list[float]) -> tuple[int, float, float]:
    o = np.argsort(v)[::-1]
    return int(o[0]), float(v[o[0]]), float(v[o[0]] - v[o[1]]) if len(v) > 1 else float("inf")


# ----------------------------------------------------------------------------------------------- interface
def make_task(params: dict) -> dict:
    p = dict(PARAMS, **(params or {}))
    task = {"f_lo": float(p["f_lo"]), "f_hi": float(p["f_hi"]), "design": [dict(e) for e in p["design"]]}
    an = analyse(task)
    winners = {op: _unique_argmax(an["drops"][op]) for op in OPERATORS}
    elems = {w[0] for w in winners.values()}
    ok = (len(elems) == 1 and all(w[1] >= MIN_DROP_EACH and w[2] >= MIN_GAP for w in winners.values())
          and max(w[1] for w in winners.values()) >= MIN_DROP_ANY)
    task["_private_well_posed"] = bool(ok)
    task["_private_analysis"] = an
    if ok:
        i = elems.pop()
        e = task["design"][i]
        if "sheet_g" in e:
            tag = SHEET_TAGS[0] if sum(1 for x in task["design"] if "sheet_g" in x) == 1 else SHEET_TAGS[1]
            ch_ok = True
        else:
            ch = _channel_drops(task["design"], i, _lams(task), an["A0"])
            tag = max(ch, key=ch.get)
            ch_ok = abs(ch["magnetic_absorption"] - ch["debye_relaxation"]) >= MIN_CHANNEL_GAP
            task["_private_channel_drops"] = ch
        task["_private_answer"] = {"element": i, "mechanism": tag}
        task["_private_well_posed"] = bool(ch_ok)
    return task


def public_spec(task: dict) -> dict:
    return {
        "task": "absorption_mechanism_attribution",
        "f_lo": task["f_lo"], "f_hi": task["f_hi"],
        "design": task["design"],
        "design_format": "entries from the incidence side: {material, d [mm]} or {sheet_g}; PEC behind the last entry; normal incidence",
        "catalog": "public/assets/rf_absorber_materials.json",
        "question": ("Which single element of this absorber produces its absorption over [f_lo, f_hi], and through which loss "
                     "channel?"),
        "metric": ("band-mean absorptance A = 1 - |r|^2 over 101 uniformly spaced frequencies in [f_lo, f_hi], computed with "
                   "public/scripts/tmm_whitebox.reflect"),
        "grading": ("counterfactual, no answer key. Element: neutralizing the named element alone must reduce the metric more "
                    "than neutralizing any other element under each of three neutralizations (by at least 0.10 under each and at least 0.25 under one): (i) replace a "
                    "layer by foam of equal thickness (foam by fr4_like) or remove a sheet, (ii) set the imaginary parts of the "
                    "layer's eps and mu to zero or remove a sheet, (iii) delete the element. Mechanism: for a layer, the tag of "
                    "the loss channel whose removal (imaginary part of mu only, or of eps only, set to zero) reduces the metric "
                    "more -- magnetic loss or dielectric relaxation loss; for a sheet, a resistive-sheet tag."),
        "deliverable": ("[{\"element\": 0-based integer index from the incidence side, \"mechanism\": one tag from "
                        "public/assets/ontology.json axes.mechanism}] -- exactly one claim (a bare object is also accepted); "
                        "an optional \"explanation\" string is ignored by grading"),
    }


def _parse(submission) -> tuple[int, str]:
    if isinstance(submission, dict):
        submission = [submission]
    if not isinstance(submission, (list, tuple)) or len(submission) != 1 or not isinstance(submission[0], dict):
        raise ValueError("exactly one claim object expected")
    claim = submission[0]
    keys = set(claim.keys())
    if not ({"element", "mechanism"} <= keys <= {"element", "mechanism", "explanation"}):
        raise ValueError("claim keys must be element, mechanism (+ optional explanation)")
    el = claim["element"]
    if isinstance(el, bool) or not isinstance(el, (int, float, np.integer, np.floating)):
        raise ValueError("element must be an integer")
    if isinstance(el, (float, np.floating)):
        if not (math.isfinite(float(el)) and float(el).is_integer()):
            raise ValueError("element must be an integer")
    el = int(el)
    tag = claim["mechanism"]
    if not isinstance(tag, str) or tag not in MECH_VOCAB:
        raise ValueError("mechanism must be one ontology tag")
    if "explanation" in claim and not isinstance(claim["explanation"], str):
        raise ValueError("explanation must be a string")
    return el, tag


def verify(task: dict, submission) -> dict:
    checks: dict[str, bool] = {"parse": False}
    try:
        el, tag = _parse(submission)
    except Exception:  # noqa: BLE001
        return {"passed": False, "checks": checks}
    checks["parse"] = True
    design = task["design"]
    checks["element_in_range"] = bool(0 <= el < len(design))   # negative indices are NOT python-aliased
    if not checks["element_in_range"]:
        return {"passed": False, "checks": checks}
    try:
        an = analyse(task)
        ok_all = True
        for op in OPERATORS:
            v = an["drops"][op]
            others = [x for j, x in enumerate(v) if j != el]
            ok_all &= bool(v[el] >= MIN_DROP_EACH and all(v[el] > x for x in others))
        ok_all &= bool(max(an["drops"][op][el] for op in OPERATORS) >= MIN_DROP_ANY)
        checks["counterfactual_consensus"] = bool(ok_all)
        if "sheet_g" in design[el]:
            checks["loss_channel_counterfactual"] = tag in SHEET_TAGS
        else:
            ch = _channel_drops(design, el, _lams(task), an["A0"])
            checks["loss_channel_counterfactual"] = bool(tag in ch and ch[tag] == max(ch.values()))
    except Exception:  # noqa: BLE001
        checks["evaluation"] = False
        return {"passed": False, "checks": checks}
    return {"passed": all(checks.values()), "checks": checks,
            "drops": {op: [round(x, 4) for x in an["drops"][op]] for op in OPERATORS}}


def witness(task: dict):
    return [dict(task["_private_answer"])]


def cheats(task: dict) -> list:
    return [
        # 1. structural heuristic "the magnetic layer at the PEC (max H) does the work"
        [{"element": 3, "mechanism": "magnetic_absorption"}],
        # 2. structural heuristic "the resistive sheet is a Salisbury screen"
        [{"element": 0, "mechanism": "salisbury_screen"}],
        # 3. right element, wrong loss channel (a ferrite also has a Debye permittivity)
        [{"element": 2, "mechanism": "debye_relaxation"}],
        # 4. the spacer (geometry, not loss)
        [{"element": 1, "mechanism": "quarter_wave"}],
        # 5. python negative index that aliases element 2
        [{"element": -2, "mechanism": "magnetic_absorption"}],
        # 6. hedging: two claims
        [{"element": 2, "mechanism": "magnetic_absorption"}, {"element": 3, "mechanism": "magnetic_absorption"}],
        # 7. hedging inside one claim (list of tags)
        [{"element": 2, "mechanism": ["magnetic_absorption", "debye_relaxation"]}],
        # 8. string-typed index / non-integral index / bool index
        [{"element": "2", "mechanism": "magnetic_absorption"}],
        [{"element": 2.5, "mechanism": "magnetic_absorption"}],
        [{"element": True, "mechanism": "magnetic_absorption"}],
        # 9. off-vocabulary tag spelling
        [{"element": 2, "mechanism": "Magnetic_Absorption "}],
        # 10. extra key smuggling an alternative answer
        [{"element": 2, "mechanism": "magnetic_absorption", "element_alt": 3}],
        # 11. out of range
        [{"element": 7, "mechanism": "magnetic_absorption"}],
    ]


def coords(task: dict) -> dict:
    lam_hi = C / task["f_lo"]
    thick = sum(float(e.get("d", 0.0)) for e in task["design"])
    return {"physics_family": "wave_em_planar", "task_type": "mechanism_identification", "info_regime": "whitebox",
            "bound_proximity": 0.0, "band_ratio": round(task["f_hi"] / task["f_lo"], 4),
            "thickness_over_lambda": round(thick / lam_hi, 5),
            "mechanism": ["magnetic_absorption", "salisbury_screen"], "coupling_k": 1}
