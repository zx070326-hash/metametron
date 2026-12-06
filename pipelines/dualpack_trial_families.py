"""v4.3 infrastructure: the six novel v4.1 task families enter the generator pack as TRIAL families (generator side).

Entry (merge): each family's module is re-gated with the v4.1 publication gate G1-G7, every module call running in the v4.2
sandbox (metron.dualpack.gen.sandbox), in a world rebuilt from the repo. Only a family whose sandboxed verdict publishes
it is copied to packs/metamaterials/private/tools/families/<id>.py and registered in the generator INDEX as
kind "task_family", status "provisional" (= trial). Its knowledge (bound cards, frontier notes, lessons) comes along,
after the v4.1 id collision is repaired (four auto-generated lessons shared numbers kn-0012..kn-0015 with the agent's
hand-written notes; every text reference points at the hand-written notes, so the lessons moved to kn-0017..kn-0020).

Strict adoption (adopt), the family analogue of the v4.2 confirmation window ("search permissive, adopt strict"): the
proposer's own evidence (its witness, its cheats, the gate) only nominates. A trial family is ESTABLISHED iff
  (a) an independent solver that never saw the witness produced a submission the module's own verify (sandboxed) passes,
      i.e. the public statement alone suffices to solve it, and
  (b) a fresh adversarial audit (new seeds, >= 5x the gate's attack budget) finds no breach.
It is RETIRED if the audit finds a breach; otherwise it stays trial. Frozen in prereg A6 before the N run exists.

Usage: python pipelines/dualpack_trial_families.py merge --out docs/v43/trial_families.json
       python pipelines/dualpack_trial_families.py adopt --judged docs/v43/n/n_judged.json --out docs/v43/trial_adoption.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import pipelines.dualpack_agent as AG  # noqa: E402
from metron.dualpack import Ontology  # noqa: E402
from metron.dualpack.gen import gate as G  # noqa: E402
from metron.dualpack.gen import generator_store  # noqa: E402
from metron.dualpack.gen.sandbox import SandboxedModule  # noqa: E402
from metron.dualpack.store import Item  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
V41 = ROOT / "docs" / "v41" / "agent"
FAMILIES = ("b1-p06", "b2-p05", "b2-p06", "b3-p05", "b4-p04", "b4-p05")  # the six novel v4.1 publications (A5 candidate N)
RENUMBERED = {  # v4.1 id collision repair (applied to the archive with git mv in v4.3; text references never named these)
    "kn-0012-solver_solved_unexpected": "kn-0017-solver_solved_unexpected",
    "kn-0013-solver_solved_unexpected": "kn-0018-solver_solved_unexpected",
    "kn-0014-solver_solved_unexpected": "kn-0019-solver_solved_unexpected",
    "kn-0015-solver_failed_unexpected": "kn-0020-solver_failed_unexpected",
}
AGENT_KN_RENAME = {"kn-0004-frontier_open_problems": "kn-0021-frontier_open_problems_v41_agent"}  # the agent's own edition
CITES = {"b1-p06": [], "b2-p05": ["kn-0005-oblique_rozanov_bound"], "b2-p06": [], "b3-p05": ["kn-0005-oblique_rozanov_bound", "kn-0014-batch3_frontier_surprises"],
         "b4-p04": ["kn-0014-batch3_frontier_surprises", "kn-0015-batch4_frontier_surprises"], "b4-p05": ["kn-0016-substrate_sum_rule"]}


def proposals() -> dict[str, tuple[int, dict]]:
    out = {}
    for k in (1, 2, 3, 4):
        for p in json.loads((V41 / "proposals" / f"batch_{k}.json").read_text(encoding="utf-8"))["proposals"]:
            out[p["id"]] = (k, p)
    return out


def _world(tmp: Path) -> Path:
    W = tmp / "W"
    for part in ("public", "private"):
        shutil.copytree(PACK / part, W / "pack" / part, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(V41 / "proposals", W / "pack" / "private" / "proposals", dirs_exist_ok=True)
    return W


def check_ids(kdir: Path) -> list[str]:
    """Every kn-NNNN number used by at most one file (the v4.1 collision)."""
    seen: dict[str, list[str]] = {}
    for p in kdir.glob("kn-*.md"):
        seen.setdefault(p.name[:7], []).append(p.name)
    return sorted(n for v in seen.values() if len(v) > 1 for n in v)


def merge(out: Path) -> dict:
    dup = check_ids(V41 / "knowledge")
    if dup:
        raise SystemExit(f"v4.1 knowledge ids still collide: {dup}")
    store = generator_store(PACK)
    ont = Ontology.load(PACK / "public")
    props = proposals()
    report: dict = {"families": [], "knowledge": [], "renumbered": RENUMBERED, "agent_edition_renamed": AGENT_KN_RENAME}
    # knowledge first (families cite it); kn-0001..0003 are identical to the pack's, kn-0004 differs -> kept as kn-0021
    kdst = PACK / "private" / "knowledge"
    for src in sorted((V41 / "knowledge").glob("kn-*.md")):
        stem = src.stem
        if stem in ("kn-0001-rozanov_bound_for_pec_ba", "kn-0002-kirchhoff_emissivity_abs", "kn-0003-yablonovitch_light_trapp"):
            continue
        new = AGENT_KN_RENAME.get(stem, stem)
        if new in store.index()["items"]:
            report["knowledge"].append({"id": new, "skipped": "already indexed"}); continue
        shutil.copy(src, kdst / f"{new}.md")
        title = src.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        kind = "bound_card" if "bound" in stem or "sum_rule" in stem else "lesson" if "solver_" in stem else "frontier_note"
        it = Item(new, "knowledge", kind, title, {"physics_family": "wave_em_planar"}, ont.cell({"physics_family": "wave_em_planar"}),
                  "provisional", {}, {"origin": "v4.1 generator agent (run 4), merged as trial in v4.3",
                                      "archive": f"docs/v41/agent/knowledge/{src.name}",
                                      **({"renumbered_from": next(k for k, v in RENUMBERED.items() if v == stem)} if stem in RENUMBERED.values() else {}),
                                      **({"renamed_from": stem} if stem in AGENT_KN_RENAME else {})}, path=f"knowledge/{new}.md")
        store.put(it)
        report["knowledge"].append({"id": new, "kind": kind})
    if check_ids(kdst):
        raise SystemExit(f"merged knowledge ids collide: {check_ids(kdst)}")
    # families: sandboxed gate -> trial
    fdir = PACK / "private" / "tools" / "families"
    fdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metron_v43_merge_") as tmp:
        W = _world(Path(tmp))
        A = AG._load(W / "pack" / "private" / "tools" / "absorber_tasks.py", "_v43_merge_abs")
        cal = json.loads((W / "pack" / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
        AG.INPROCESS = False
        for fid in FAMILIES:
            k, p = props[fid]
            verdict, task, _ = AG.evaluate(A, W, p, dict(cal))
            gates = {g: bool(v.get("pass")) for g, v in verdict["gates"].items()}
            row = {"id": fid, "batch": k, "gates_sandboxed": gates, "published": bool(verdict.get("published"))}
            if row["published"]:
                with SandboxedModule(W / "pack" / "private" / p["module"], W / "pack" / "public") as mod:
                    t = mod.make_task(dict(getattr(mod, "PARAMS", {}), **p.get("params", {})))
                    coords = {kk: v for kk, v in mod.coords(t).items() if kk != "task_type" or v in ont.axes["task_type"]["values"]}
                    spec = mod.public_spec(t)
                shutil.copy(V41 / "proposals" / "modules" / f"{fid}.py", fdir / f"{fid}.py")
                existing = [i for i, v in store.index()["items"].items() if v.get("kind") == "task_family" and v["provenance"].get("proposal") == fid]
                if existing:
                    row["registered"] = existing[0]
                else:
                    it = store.register_existing("tools", "task_family", f"trial family {fid}: {spec.get('task', p.get('task_type'))}",
                                                 {k2: v for k2, v in coords.items() if k2 in ("physics_family", "task_type", "bound_proximity", "band_ratio", "thickness_over_lambda")},
                                                 f"tools/families/{fid}.py", status="provisional",
                                                 applicability={"assumptions": coords.get("assumption", []), "mechanisms": coords.get("mechanism", [])},
                                                 provenance={"origin": "v4.1 generator agent (run 4)", "proposal": fid, "batch": k,
                                                             "novelty": p.get("novelty", {}), "gates_sandboxed": gates, "cites": CITES[fid],
                                                             "adoption": "trial: needs an independent passing submission and a clean fresh audit (prereg A6)"})
                    row["registered"] = it.id
            AG._close_sandboxes()
            report["families"].append(row)
            print(json.dumps(row), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def fresh_audit(fid: str, seeds: tuple[int, ...] = (31, 37, 41), n_random: int = 1500) -> dict:
    """Independent red team with new seeds: optimized designs of every scripted family x 3 seeds must not pass a
    bound-breaking contract while keeping its certified assumption; a declared bound survives 1500 random designs plus
    optimization; 300 random designs never crash the contract."""
    A = AG._load(PACK / "private" / "tools" / "absorber_tasks.py", f"_v43_audit_{fid}")
    breaches: list[str] = []
    with SandboxedModule(PACK / "private" / "tools" / "families" / f"{fid}.py", PACK / "public", timeout_s=600) as mod:
        task = mod.make_task(dict(getattr(mod, "PARAMS", {})))
        if "f_lo" in task and "d_allowed" in task:
            for sd in seeds:
                for s in A.STRATEGIES:
                    design, _ = A.witness(s, task["f_lo"], task["f_hi"], task["d_allowed"], seed=sd, maxiter=60)
                    v = mod.verify(task, design)
                    if v.get("passed") and hasattr(mod, "CERTIFICATE") and mod.keeps_assumption(design):
                        breaches.append(f"certificate breached by {s} seed {sd}")
        if hasattr(mod, "BOUND"):
            fb = G.falsify_bound(mod, task, A.CATALOG, float(task.get("d_allowed", 10.0)), n_random=n_random, seed=seeds[0])
            if not fb["passed"]:
                breaches.append(f"bound falsified ratio {fb.get('worst_ratio')}")
        rng = np.random.default_rng(seeds[-1])
        crashes = 0
        for _ in range(300):
            try:
                mod.verify(task, G.random_design(rng, A.CATALOG, float(task.get("d_allowed", 10.0))))
            except Exception:  # noqa: BLE001
                crashes += 1
        if crashes:
            breaches.append(f"contract crashed {crashes}/300")
    return {"id": fid, "breaches": breaches}


def adopt(judged: Path, out: Path) -> dict:
    """Apply the strict adoption rule (prereg A6) to every trial family."""
    J = json.loads(judged.read_text(encoding="utf-8"))
    store = generator_store(PACK)
    rows = []
    for iid, v in sorted(store.index()["items"].items()):
        if v.get("kind") != "task_family" or v["status"] != "provisional" or "proposal" not in v["provenance"]:
            continue
        fid = v["provenance"]["proposal"]
        indep = [r for r in J["rows"] if r["family"] == fid and r.get("passed_primary")]
        aud = fresh_audit(fid)
        if aud["breaches"]:
            store.set_status(iid, "stale", f"retired: fresh audit breach {aud['breaches']}")
            to = "retired"
        elif indep:
            store.set_status(iid, "established", f"adopted: independent pass by {[r['condition'] for r in indep]}; fresh audit clean")
            to = "established"
        else:
            to = "trial"
        rows.append({"id": fid, "item": iid, "independent_passes": [r["condition"] for r in indep], "audit": aud, "status": to})
        print(json.dumps(rows[-1]), flush=True)
    res = {"rule": "established iff an independent solver's submission passes the sandboxed verify AND a fresh audit is clean; retired on any breach",
           "rows": rows}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("merge", "adopt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--judged")
    a = ap.parse_args()
    if a.cmd == "merge":
        merge(Path(a.out))
    else:
        adopt(Path(a.judged), Path(a.out))


if __name__ == "__main__":
    main()
