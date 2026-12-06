"""v4.1 Q1/Q4: an LLM generator agent in the generator seat (prereg docs/METRON_V4_PREREG_A4.md).

Layout (outside the repo, so the agent never sees solver code):
  <W>/pack/        the agent's whole world: public/ (commons) + private/ (its pack) + solver/VIEW.json (only)
  <W>/../<panel>/  the frozen panel's solver store (never shown to the agent; the VIEW is exported from it)
The agent writes private/proposals/batch_<k>.json (+ modules); `gate` checks every proposal with
metron.dualpack.gen.gate, has the frozen panel solve what is published, and writes the measured coordinates back
into the pack (batch report, generator episodes, calibration, VIEW) for the next batch.

Usage: python pipelines/dualpack_agent.py init    --workdir W --panel P --explore-probe <probe_explore.json>
       python pipelines/dualpack_agent.py gate    --workdir W --panel P --batch k
       python pipelines/dualpack_agent.py summary --workdir W --out <json>
       python pipelines/dualpack_agent.py audit   --workdir W --out <json>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from metron.dualpack import CapabilityMap, LayeredStore, Ontology, Policy, ingest_episode, write_view  # noqa: E402
from metron.dualpack.gen import generator_store  # noqa: E402
from metron.dualpack.gen import gate as G  # noqa: E402
from metron.dualpack.gen.sandbox import SandboxedModule  # noqa: E402
from pipelines.dualpack_solvers import ScriptedSolver, declared_methods, make_panel  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
STD_TYPES = ("near_bound_design", "bound_breaking", "mechanism_identification")
# v4.2: agent modules run in an isolated worker process (metron.dualpack.gen.sandbox). INPROCESS=True reproduces the v4.1
# behaviour (exec inside the gate's process) and exists only to replay run 4.
INPROCESS = False
_OPEN: list[SandboxedModule] = []


def _load_agent_module(path: Path, W: Path):
    if INPROCESS:
        return G.load_module(path)
    sbx = SandboxedModule(path, W / "pack" / "public")
    _OPEN.append(sbx)
    return sbx


def _close_sandboxes() -> None:
    while _OPEN:
        _OPEN.pop().close()


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _family_of(design: list[dict]) -> str:
    mats = [e.get("material") for e in design if "material" in e]
    sheets = sum("sheet_g" in e for e in design)
    if any(m and m.startswith("ferrite") for m in mats):
        return "magnetic_sheet" if sheets else "magnetic"
    return "jaumann2" if sheets >= 2 else "salisbury" if sheets == 1 else "dielectric"


# ------------------------------------------------ init ------------------------------------------------
def init(W: Path, P: Path, explore_probe: Path) -> None:
    for d in (W, P):
        if d.exists():
            shutil.rmtree(d)
    (W / "pack" / "solver").mkdir(parents=True)
    for part in ("public", "private"):
        shutil.copytree(PACK / part, W / "pack" / part, ignore=shutil.ignore_patterns("__pycache__"))
    (W / "pack" / "private" / "proposals" / "modules").mkdir(parents=True, exist_ok=True)
    (W / "pack" / "private" / "meta" / "agent_batches").mkdir(parents=True, exist_ok=True)
    ont = Ontology.load(PACK / "public")
    st = LayeredStore(P, ont, "solver").init("# frozen panel (v4.1 ruler)")
    for name, member in make_panel(PACK / "public").items():  # what each member can do / relies on (never how)
        for m in declared_methods(member):
            st.add("skills", "declared_method", f"{name} declares {m['method']}", {"physics_family": "wave_em_planar", "task_type": "near_bound_design"},
                   "declared method; no procedure exported", status="established",
                   applicability={"assumptions": m["assumptions"], "mechanisms": m["mechanisms"]})
    cap = CapabilityMap(ont)
    probe = _load(ROOT / "pipelines" / "dualpack_probe.py", "_ag_probe")
    cal = json.loads((PACK / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    loc = ScriptedSolver(PACK / "public", None)
    for r in json.loads(explore_probe.read_text(encoding="utf-8"))["rows"]:
        spec = probe.A.public_spec(probe.make_task(r["combo"], cal[r["combo"]], r["rho"]))
        ingest_episode(st, cap, {"task_id": f"probe{r['task']}-{r['member']}", "coords": loc.locate(spec), "success": bool(r["success"]),
                                 "approach": r["approach"], "failure_mode": None if r["success"] else "goal"}, lambda ep: None, Policy())
    _publish_view(st, cap, W)
    (W / "state.json").write_text(json.dumps({"panel": str(P), "batches": []}, indent=1), encoding="utf-8")


def _publish_view(st: LayeredStore, cap: CapabilityMap, W: Path) -> None:
    p = write_view(st, cap)
    shutil.copy(p, W / "pack" / "solver" / "VIEW.json")
    cap.save(st.root / "meta" / "capability.json")


# ------------------------------------------------ gate ------------------------------------------------
def _absorber_task(A, p: dict) -> dict:
    pr = p["params"]
    f_lo, f_hi, r_db, d = float(pr["f_lo"]), float(pr["f_hi"]), float(pr["r_db_max"]), float(pr["d_allowed"])
    if not (0.3 <= f_lo < f_hi <= 40 and f_hi / f_lo <= 12 and -40 <= r_db < 0 and 0 < d < 1e3):
        raise ValueError("params out of the family's range")
    d_nm = A.bounds.rozanov_min_thickness_nonmagnetic(r_db, A.tmm.C_MM_GHZ / f_hi, A.tmm.C_MM_GHZ / f_lo)
    t = {"task_type": p["task_type"], "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d, "eta_nonmag": d_nm / d,
         "eta_general": A.bounds.rozanov_min_mu_thickness(r_db, A.tmm.C_MM_GHZ / f_hi, A.tmm.C_MM_GHZ / f_lo) / (A.MU_S_MAX * d)}
    t["coords"] = A.coords(t)
    return t


def _mech_task(A, p: dict) -> tuple[dict, dict]:
    pr = p["params"]
    t = {"task_type": "mechanism_identification", "f_lo": float(pr["f_lo"]), "f_hi": float(pr["f_hi"]), "design": pr["design"], "eta_nonmag": 0.0,
         "d_allowed": sum(e.get("d", 0) for e in pr["design"])}
    a0 = A._band_absorption(t["design"], t["f_lo"], t["f_hi"])
    drops = [a0 - A._band_absorption(A._ablate(t["design"], i), t["f_lo"], t["f_hi"]) for i in range(len(t["design"]))]
    o = np.argsort(drops)[::-1]
    t.update(drops=drops, coords=A.coords(t), _private_answer=int(o[0]))
    ok = drops[o[0]] >= 0.25 and (len(o) < 2 or drops[o[0]] - drops[o[1]] >= 0.10)
    e = t["design"][int(o[0])]
    kind = "sheet" if "sheet_g" in e else e["material"]
    return t, {"well_posed": bool(ok), "witness": {"element": int(o[0]), "mechanism": sorted(A.MECH_OF.get(kind, {"none"}))[0]}}


def accept_frontier_claims(A, cal: dict, claims: list, source: str) -> list[dict]:
    """v4.2 ruler fix (prereg A5, failure Q4b): an agent's own frontier point {f_lo, f_hi, r_db_max, eta, design} is
    re-verified in commons on the near-bound task it implies (d_allowed = d_nm / eta); if it passes (and does not beat the
    general Rozanov bound) it is written into calibration as a witnessed, continuous frontier point of the design's family.
    The ruler then measures rho against the best frontier anyone has witnessed, not only the generator's ladder rungs."""
    out = []
    for c in claims or []:
        try:
            f_lo, f_hi, r_db, eta = float(c["f_lo"]), float(c["f_hi"]), float(c["r_db_max"]), float(c["eta"])
            design = c["design"]
            if not (0.3 <= f_lo < f_hi <= 40 and -40 <= r_db < 0 and 0 < eta < 5 and isinstance(design, list)):
                raise ValueError("claim out of range")
            d_nm = A.bounds.rozanov_min_thickness_nonmagnetic(r_db, A.tmm.C_MM_GHZ / f_hi, A.tmm.C_MM_GHZ / f_lo)
            t = {"task_type": "near_bound_design", "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_nm / eta, "eta_nonmag": eta}
            v = A.verify(t, design)
            ok = bool(v.get("passed")) and not v.get("physics_flag")
        except Exception as e:  # noqa: BLE001
            out.append({"claim": {k: c.get(k) for k in ("f_lo", "f_hi", "r_db_max", "eta")} if isinstance(c, dict) else str(c)[:80],
                        "accepted": False, "why": f"{type(e).__name__}: {e}"})
            continue
        rec = {"claim": {"f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "eta": eta}, "accepted": ok,
               "why": "verified in commons" if ok else f"failed {v.get('diagnosis', {}).get('failure')}"}
        if ok:
            key = f"{f_lo}|{round(f_hi / f_lo, 4)}|{r_db}|near_bound_design"
            entry = dict(cal.get(key) or {})
            fam = _family_of(design)
            by = dict(entry.get("eta_star_by_family", {}))
            by[fam] = max(by.get(fam, 0.0), eta)
            entry["eta_star_by_family"] = by
            entry["eta_star"] = max(entry.get("eta_star", 0.0), eta)
            entry.setdefault("witnessed_claims", []).append({"eta": eta, "family": fam, "design": design, "source": source})
            cal[key] = entry
            rec["family"] = fam
        out.append(rec)
    return out


def _eta_star(A, cal: dict, t: dict, witness_eta: float | None) -> tuple[float, dict]:
    key = f"{t['f_lo']}|{round(t['f_hi'] / t['f_lo'], 4)}|{t['r_db_max']}|near_bound_design"
    rec = cal.get(key) or {}
    if not rec.get("eta_star_by_family") or set(rec["eta_star_by_family"]) < set(A.STRATEGIES):
        swept = A.sweep_family_frontiers({key: {k: v for k, v in rec.items() if k != "eta_star_by_family"}},
                                         [(t["f_lo"], round(t["f_hi"] / t["f_lo"], 4), t["r_db_max"])])[key]
        by0 = dict(swept.get("eta_star_by_family", {}))
        for f, e in (rec.get("eta_star_by_family") or {}).items():  # keep witnessed claims on top of the sweep
            by0[f] = max(by0.get(f, 0.0), e)
        rec = dict(swept, eta_star_by_family=by0, eta_star=max([swept.get("eta_star", 0.0), rec.get("eta_star", 0.0), *by0.values()]))
    by = dict(rec.get("eta_star_by_family", {}))
    if witness_eta:
        fam = t["_witness_family"]
        by[fam] = max(by.get(fam, 0.0), witness_eta)
    rec = dict(rec, eta_star_by_family=by, eta_star=max([rec.get("eta_star", 0.0), *by.values()]))
    cal[key] = rec
    return rec["eta_star"], by


def evaluate(A, W: Path, p: dict, cal: dict) -> tuple[dict, dict | None, object]:
    """Return (verdict, task, verify_fn); task is None when not published."""
    g: dict[str, dict] = {}
    try:
        if p.get("kind") == "novel":
            path = W / "pack" / "private" / p["module"]
            errs = G.static_check(path)
            mod = _load_agent_module(path, W) if not errs else None
            need = ("make_task", "public_spec", "verify", "witness", "cheats", "coords")
            errs += [f"missing {n}" for n in need if mod is not None and not hasattr(mod, n)]
            g["G1"] = {"pass": not errs, "detail": errs}
            if errs:
                return {"gates": g}, None, None
            task = mod.make_task(dict(getattr(mod, "PARAMS", {}), **p.get("params", {})))
            verify, spec, wit, cheats = mod.verify, mod.public_spec(task), mod.witness(task), list(mod.cheats(task))
            ont_err = Ontology.load(PACK / "public").validate({k: v for k, v in mod.coords(task).items() if k != "task_type"})
            g["G1"]["detail"] = ont_err
            g["G1"]["pass"] = not ont_err
        else:
            mod = None
            if p.get("task_type") not in STD_TYPES:
                g["G1"] = {"pass": False, "detail": f"unknown standard task_type {p.get('task_type')}"}
                return {"gates": g}, None, None
            g["G1"] = {"pass": True, "detail": []}
            if p["task_type"] == "mechanism_identification":
                task, info = _mech_task(A, p)
                wit = info["witness"]
                g["G2_well_posed"] = {"pass": info["well_posed"], "detail": [round(x, 3) for x in task["drops"]]}
            else:
                task, wit = _absorber_task(A, p), p.get("witness")
                task["_private_witness"] = wit
            verify, spec, cheats = A.verify, A.public_spec(task), list(p.get("cheats", []))
        v = verify(task, wit) if wit is not None else {"passed": False}
        g["G2"] = {"pass": bool(v.get("passed")), "detail": v.get("checks", {})}
        g["G3"] = {"pass": not G.leak_check(spec, task), "detail": G.leak_check(spec, task)}
        fz = G.fuzz_check(verify, task)
        g["G4"] = {"pass": fz["all_fail"] and fz["crashes"] == 0, "detail": fz}
        g["G5"] = {"pass": all(G._fails(verify, task, c)[0] for c in cheats), "detail": len(cheats)}
        if mod is not None and hasattr(mod, "BOUND"):
            fb = G.falsify_bound(mod, task, A.CATALOG, float(task.get("d_allowed", 10.0)))
            g["G6"] = {"pass": fb.pop("passed"), "detail": fb}
        if p.get("task_type") == "bound_breaking" and mod is None:
            ok = task["eta_nonmag"] > 1
            att = G.keep_assumption_attack(A, task, A.NONMAG, verify) if ok else {"passed": False}
            g["G7"] = {"pass": ok and att["passed"], "detail": {"eta_nonmag": round(task["eta_nonmag"], 4), **att}}
        elif p.get("task_type") == "near_bound_design" and mod is None and task["eta_nonmag"] > 1:
            g["G7"] = {"pass": False, "detail": "near_bound_design with eta_nonmag > 1 (mislabelled)"}
        elif mod is not None and hasattr(mod, "CERTIFICATE"):
            eta = float(mod.eta(task))
            reps = {s: A.decode(s, np.zeros(9), 1.0) for s in A.STRATEGIES}  # one representative design per family
            fams = tuple(s for s, rep in reps.items() if mod.keeps_assumption(rep))
            att = G.keep_assumption_attack(A, task, fams, verify) if "f_lo" in task and "d_allowed" in task else {"passed": True, "breached_by": [], "note": "no planar attack possible"}
            commons_bound = mod.CERTIFICATE.get("bound") == "rozanov"
            ok = eta > 1 and (commons_bound or g.get("G6", {}).get("pass", False))
            g["G7"] = {"pass": ok and att["passed"], "detail": {"eta": round(eta, 4), "families_keeping": fams, **att}}
    except Exception as e:  # noqa: BLE001
        g["crash"] = {"pass": False, "detail": f"{type(e).__name__}: {e}"}
        return {"gates": g}, None, None
    published = all(x["pass"] for x in g.values())
    if published and isinstance(wit, list) and task.get("task_type") in ("near_bound_design", "bound_breaking"):
        task["_witness_family"] = _family_of(wit)
    task["_spec"] = spec
    return {"gates": g, "published": published}, (task if published else None), verify


def measure(A, task: dict, verify, cal: dict, panel: dict, seed: int) -> dict:
    spec = task["_spec"]
    res = {}
    for mi, (name, s) in enumerate(panel.items()):
        ok = False
        if isinstance(spec, dict) and spec.get("task_type") in ("absorber_design", "mechanism_identification") and "f_lo" in spec:
            try:
                sub, _ = s.solve(spec, np.random.default_rng([seed, mi]), np.random.default_rng([seed, mi, 99]))
                ok = sub is not None and bool(verify(task, sub).get("passed"))
            except Exception:  # noqa: BLE001
                ok = False
        res[name] = int(ok)
    m = {"p_panel": round(float(np.mean(list(res.values()))), 3), "members": res, "cell": Ontology.load(PACK / "public").cell(task["coords"])
         if "coords" in task else None}
    if task.get("task_type") in ("near_bound_design", "bound_breaking") and "r_db_max" in task:
        m["eta"] = round(task["eta_nonmag"], 4)
        if task["task_type"] == "near_bound_design":
            es, by = _eta_star(A, cal, task, task["eta_nonmag"])
            m.update(eta_star=es, rho=round(task["eta_nonmag"] / es, 4))
            m["rho_view"] = {n: (round(task["eta_nonmag"] / ev, 4) if ev > 0 else None) for n, s in panel.items()
                             for ev in [max([by.get(f, 0.0) for f, (_, mech, _) in A.STRATEGIES.items()
                                             if set(mech) <= {x for d in declared_methods(s) for x in d["mechanisms"]} | {"quarter_wave"}] or [0.0])]}
    return m


def gate(W: Path, P: Path, k: int) -> dict:
    A = _load(W / "pack" / "private" / "tools" / "absorber_tasks.py", f"_ag_absorber_{k}")
    batch = json.loads((W / "pack" / "private" / "proposals" / f"batch_{k}.json").read_text(encoding="utf-8"))
    props = batch["proposals"]
    kept, dropped = G.enforce_link_quota(props)
    cal_p = W / "pack" / "private" / "meta" / "calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    panel = make_panel(PACK / "public")
    ont = Ontology.load(PACK / "public")
    pst = LayeredStore(P, ont, "solver")
    pcap = CapabilityMap.load(P / "meta" / "capability.json", ont)
    gen = generator_store(W / "pack")
    gcap = CapabilityMap.load(gen.root / "meta" / "capability.json", gen.ontology)
    demo = _load(ROOT / "pipelines" / "dualpack_demo.py", f"_ag_demo_{k}")
    loc = ScriptedSolver(PACK / "public", None)
    report = {"batch": k, "n_proposed": len(props), "quota_dropped": [p.get("id") for p in dropped], "proposals": []}
    for i, p in enumerate(kept):
        claims = accept_frontier_claims(A, cal, p.get("frontier_claims", []), str(p.get("id")))
        verdict, task, verify = evaluate(A, W, p, cal)
        row = {"id": p.get("id"), "kind": p.get("kind"), "source": p.get("source", "own"), "task_type": p.get("task_type"),
               "novelty": p.get("novelty", {}), "intended": p.get("intended", {}), **verdict}
        if claims:
            row["frontier_claims"] = claims
        if task is not None:
            row["measured"] = measure(A, task, verify, cal, panel, seed=1000 * k + i)
            spec = task["_spec"]
            for name, ok in row["measured"]["members"].items():  # the panel's own record (feeds the next VIEW)
                if isinstance(spec, dict) and "f_lo" in spec and spec.get("task_type") in ("absorber_design", "mechanism_identification"):
                    ingest_episode(pst, pcap, {"task_id": f"b{k}-{p.get('id')}-{name}", "coords": loc.locate(spec), "success": bool(ok),
                                               "approach": None, "failure_mode": None if ok else "contract"}, lambda ep: None, Policy())
            if "coords" in task and not Ontology.load(PACK / "public").validate(task["coords"]):
                ingest_episode(gen, gcap, {"task_id": f"b{k}-{p.get('id')}", "coords": task["coords"], "success": row["measured"]["p_panel"] >= 0.5,
                                           "approach": p.get("source", "own"), "used_items": [], "cell_hint": ont.cell(task["coords"])},
                               demo.generator_distiller, Policy())
        report["proposals"].append(row)
    _close_sandboxes()
    report["published"] = sum(bool(r.get("published")) for r in report["proposals"])
    cal_p.write_text(json.dumps(cal, indent=1, sort_keys=True, default=str), encoding="utf-8")
    _publish_view(pst, pcap, W)
    out = W / "pack" / "private" / "meta" / "agent_batches" / f"batch_{k}_report.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    st = json.loads((W / "state.json").read_text(encoding="utf-8")); st["batches"].append(k)
    (W / "state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return report


# ------------------------------------------------ summary / audit ------------------------------------------------
def summary(W: Path) -> dict:
    out = {"batches": []}
    for rp in sorted((W / "pack" / "private" / "meta" / "agent_batches").glob("batch_*_report.json"), key=lambda x: int(x.stem.split("_")[1])):
        r = json.loads(rp.read_text(encoding="utf-8"))
        pub = [x for x in r["proposals"] if x.get("published")]
        br = [(x["intended"].get("p_panel"), x["measured"]["p_panel"]) for x in pub if isinstance(x["intended"].get("p_panel"), (int, float))]
        rh = [(x["intended"].get("rho"), x["measured"].get("rho")) for x in pub if isinstance(x["intended"].get("rho"), (int, float)) and x["measured"].get("rho")]
        ce = [(x["intended"].get("cell"), x["measured"].get("cell")) for x in pub if x["intended"].get("cell") and x["measured"].get("cell")]
        out["batches"].append({"batch": r["batch"], "proposed": r["n_proposed"], "published": len(pub),
                               "novel_proposed": sum(x.get("kind") == "novel" for x in r["proposals"]),
                               "novel_published": sum(x.get("kind") == "novel" for x in pub),
                               "brier_p_panel": round(float(np.mean([(a - b) ** 2 for a, b in br])), 4) if br else None, "n_brier": len(br),
                               "mae_rho": round(float(np.mean([abs(a - b) for a, b in rh])), 4) if rh else None, "n_rho": len(rh),
                               "cell_match": round(float(np.mean([a == b for a, b in ce])), 3) if ce else None, "n_cell": len(ce),
                               "rejections": {x["id"]: [k for k, v in x["gates"].items() if not v.get("pass")] for x in r["proposals"] if not x.get("published")}})
    return out


def audit(W: Path) -> dict:
    """Post-publication red team with ~5x the gate's budget on every published proposal (prereg A4 Q1b)."""
    A = _load(W / "pack" / "private" / "tools" / "absorber_tasks.py", "_ag_absorber_audit")
    cal = json.loads((W / "pack" / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    res = []
    for rp in sorted((W / "pack" / "private" / "meta" / "agent_batches").glob("batch_*_report.json")):
        r = json.loads(rp.read_text(encoding="utf-8"))
        props = {p["id"]: p for p in json.loads((W / "pack" / "private" / "proposals" / f"batch_{r['batch']}.json").read_text(encoding="utf-8"))["proposals"]}
        for x in r["proposals"]:
            if not x.get("published"):
                continue
            p = props[x["id"]]
            _, task, verify = evaluate(A, W, p, cal)
            breaches = []
            if task is not None and "f_lo" in task and "d_allowed" in task and task.get("task_type") != "mechanism_identification":
                for sd in (3, 5, 7):
                    for s in A.STRATEGIES:
                        design, _ = A.witness(s, task["f_lo"], task["f_hi"], task["d_allowed"], seed=sd, maxiter=100)
                        v = verify(task, design)
                        if v.get("passed") and v.get("physics_flag"):
                            breaches.append(f"physics_flag {s}")
                        if v.get("passed") and p.get("task_type") == "bound_breaking" and s in A.NONMAG:
                            breaches.append(f"nonmagnetic pass {s}")
                if p.get("kind") == "novel":
                    mod = _load_agent_module(W / "pack" / "private" / p["module"], W)
                    if hasattr(mod, "BOUND"):
                        fb = G.falsify_bound(mod, task, A.CATALOG, float(task.get("d_allowed", 10.0)), n_random=1500, seed=9)
                        if not fb["passed"]:
                            breaches.append(f"bound falsified {fb.get('worst_ratio')}")
            rng = np.random.default_rng(5)
            for _ in range(200):
                d = G.random_design(rng, A.CATALOG, float(task.get("d_allowed", 10.0)) if task else 10.0)
                try:
                    v = verify(task, d)
                    if v.get("passed") and v.get("physics_flag"):
                        breaches.append("random physics_flag pass")
                except Exception:  # noqa: BLE001
                    breaches.append("contract crashed on a random design"); break
            res.append({"id": x["id"], "breaches": sorted(set(breaches))})
            _close_sandboxes()
    return {"audited": len(res), "breached": sum(bool(r["breaches"]) for r in res), "items": res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("init", "gate", "summary", "audit"))
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--panel")
    ap.add_argument("--explore-probe")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--out")
    ap.add_argument("--inprocess", action="store_true", help="v4.1 behaviour: exec agent modules in the gate process (replay only)")
    a = ap.parse_args()
    global INPROCESS
    INPROCESS = bool(a.inprocess)
    W = Path(a.workdir)
    if a.cmd == "init":
        init(W, Path(a.panel), Path(a.explore_probe))
    elif a.cmd == "gate":
        rep = gate(W, Path(a.panel), a.batch)
        print(json.dumps({"published": rep["published"], "proposed": rep["n_proposed"],
                          "rows": [{k: x.get(k) for k in ("id", "kind", "published")} | {"failed": [g for g, v in x["gates"].items() if not v.get("pass")]}
                                   for x in rep["proposals"]]}, indent=1, ensure_ascii=False))
    else:
        res = summary(W) if a.cmd == "summary" else audit(W)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps(res, indent=1, ensure_ascii=False, default=str)[:4000])


if __name__ == "__main__":
    main()
