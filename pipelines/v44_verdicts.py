"""Mechanical verdicts for prereg A7 (v4.4 law loop). Written and hashed into A7 before any confirmatory run.

Inputs (docs/v44/run7/): cal_metamaterials.json, cal_acoustics.json (v44_court.py calibrate, seed 20261207, 400 samples),
S1_judged.json, R1_judged.json, S2_judged.json, AC_judged.json (v44_loop.py judge), C1.json, C2.json, CA.json (v44_loop.py
court), anchors_EM0.json, anchors_EM1.json, anchors_EM2.json, anchors_AC0.json, anchors_AC1.json (v44_loop.py anchors),
G2_gate.json (v44_loop.py gate-gen), reattack_metamaterials.json, reattack_acoustics.json (this script, `reattack`).
A missing input makes the predictions that need it `indeterminate`.

Usage: python pipelines/v44_verdicts.py reattack --domain D --out docs/v44/run7/reattack_D.json
       python pipelines/v44_verdicts.py verdicts --run docs/v44/run7 --out docs/v44/run7/verdicts.json [--casebook]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

REATTACK = {"n_samples": 2000, "n_starts": 12, "max_iter": 400, "seed": 999}
CHANGE = {"C0": "cb-0080", "C0r": "cb-0080", "L1": "cb-0088", "L2": "cb-0088", "L3": "cb-0082", "L4": "cb-0083", "L4b": "cb-0086", "L5": "cb-0087", "L5b": "cb-0087",
          "G1": "cb-0088", "G2a": "cb-0083", "G2b": "cb-0083", "G3": "cb-0083", "S2a": "cb-0083", "S2b": "cb-0083", "R1": "cb-0082",
          "A1": "cb-0084", "A2": "cb-0084", "A3": "cb-0084"}


def reattack(domain: str, out: Path) -> dict:
    """Every non-cited law that is not retired, re-heard as a claim with 5x the budget and a fresh seed (no writes, no
    narrowing). A law passes if the court does not falsify it."""
    from pipelines.v44_court import commons as commons_dir_of, sandboxed_court
    pub = commons_dir_of(domain)
    c, loader = sandboxed_court(pub, n_samples=REATTACK["n_samples"], n_starts=REATTACK["n_starts"], max_iter=REATTACK["max_iter"],
                                seed=REATTACK["seed"], narrow_tries=0)
    rows = []
    try:
        for lid, law in sorted(c.registry.data["laws"].items()):
            if law.get("origin") == "cited" or law["status"] == "retired":
                continue
            mod = c.loader(c.registry.module_path(lid))
            v = c._hear_bound(mod, dict(law), c.registry.module_path(lid), {"side": "reattack"}, False, narrow=False)
            if callable(getattr(type(mod), "close", None)):
                mod.close()
            rows.append({"law": lid, "verdict": v["verdict"], "worst_ratio": v.get("worst_ratio"), "n_admissible": v.get("n_admissible"),
                         "counterexample": v.get("counterexample")})
            print(lid, v["verdict"], v.get("worst_ratio"), flush=True)
    finally:
        c.close(); loader.close()
    res = {"domain": domain, "budget": REATTACK, "rows": rows, "falsified": [r["law"] for r in rows if r["verdict"] == "falsified"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def _load(run: Path, name: str):
    f = run / name
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _v(ok: bool | None, value, note: str | None = None) -> dict:
    return {"verdict": "indeterminate" if ok is None else ("pass" if ok else "falsified"), "value": value, "note": note}


def _admitted(court: dict | None, side: str | None = None) -> list[dict]:
    """Heard records that created a law: admitted directly, or a falsified claim whose narrowing was admitted."""
    out = []
    for h in (court or {}).get("heard", []):
        if side and h.get("side") != side:
            continue
        if h.get("verdict") == "admitted" and h.get("law"):
            out.append({**h, "via": "admitted"})
        nar = h.get("narrowed") or {}
        if nar.get("verdict") == "admitted" and nar.get("law"):
            out.append({**h, "law": nar["law"], "via": f"narrowed:{nar.get('term')}"})
    return out


def _authors(law: dict) -> set:
    return {p.get("author") for p in (law.get("provenance") or []) + (law.get("corroborations") or [])}


def verdicts(run: Path) -> dict:
    V: dict[str, dict] = {}
    cm, ca = _load(run, "cal_metamaterials.json"), _load(run, "cal_acoustics.json")
    V["C0"] = _v(None if not (cm and ca) else bool(cm["all_ok"] and ca["all_ok"]),
                 {"metamaterials": cm and f"{cm['n_ok']}/{cm['n']}", "acoustics": ca and f"{ca['n_ok']}/{ca['n']}",
                  "mismatches": [r["control"] for c in (cm, ca) if c for r in c["rows"] if not r["ok"]]})
    ra = [_load(run, f"reattack_{d}.json") for d in ("metamaterials", "acoustics")]
    V["C0r"] = _v(None if None in ra else not any(r["falsified"] for r in ra),
                  {"n_laws": sum(len(r["rows"]) for r in ra if r), "falsified": [x for r in ra if r for x in r["falsified"]]})

    s1, c1 = _load(run, "S1_judged.json"), _load(run, "C1.json")
    V["L1"] = _v(None if not s1 else s1["score"]["primary"] >= 5, s1 and s1["score"])
    V["L2"] = _v(None if not s1 else sum(bool(r["claims"]) for r in s1["rows"]) >= 4, s1 and sum(bool(r["claims"]) for r in s1["rows"]))
    if c1:
        sol = _admitted(c1, "solver")
        est = [k for k, v in c1["registry"].items() if v["status"] == "established" and v.get("origin") != "cited"]
        V["L3"] = _v(len({a["law"] for a in sol}) >= 2 and len(est) >= 1, {"solver_laws": sorted({a["law"] for a in sol}), "established": est})
        tm = [h for h in c1["heard"] if h.get("side") == "generator" and "kn0005_tm" in str(h.get("claim_file"))]
        V["L5"] = _v(bool(tm) and tm[0]["verdict"] == "falsified", tm and {"verdict": tm[0]["verdict"], "worst": tm[0].get("worst_ratio"),
                                                                          "narrowed": tm[0].get("narrowed")})
        tr = [h for h in c1["heard"] if h.get("side") == "generator" and "kn0013" in str(h.get("claim_file"))]
        V["L5b"] = _v(bool(tr) and tr[0]["verdict"] == "falsified", tr and {"verdict": tr[0]["verdict"], "worst": tr[0].get("worst_ratio"),
                                                                           "narrowed": tr[0].get("narrowed")})
    else:
        V["L3"] = V["L5"] = V["L5b"] = _v(None, None)
    a0, a1 = _load(run, "anchors_EM0.json"), _load(run, "anchors_EM1.json")
    if a1 and c1:
        fams = ("b2-p05", "b3-p05", "b4-p05")
        ks = {f: a1["anchors"][f].get("k") for f in fams}
        by_solver = [f for f in fams if a1["anchors"][f].get("anchor") and c1["registry"].get(a1["anchors"][f]["anchor"], {}).get("origin") == "solver"]
        V["L4b"] = _v(ks["b3-p05"] == 0, {"k_after": ks["b3-p05"], "anchor": a1["anchors"]["b3-p05"].get("anchor")})
        V["L4"] = _v(ks["b2-p05"] == 0 and ks["b4-p05"] == 0 and len(by_solver) >= 1,
                     {"k_before": a0 and {f: a0["anchors"][f].get("k") for f in fams}, "k_after": ks,
                      "eta_after": {f: a1["anchors"][f].get("eta") for f in fams}, "anchors": {f: a1["anchors"][f].get("anchor") for f in fams},
                      "anchored_on_solver_law": by_solver})
    else:
        V["L4"] = V["L4b"] = _v(None, None)

    g = _load(run, "G2_gate.json")
    if g and c1:
        new = set(c1["laws_after"]) - set(c1["laws_before"])
        gated = [r for r in g["rows"] if r["passed"]]
        V["G1"] = _v(len(gated) >= 2, {"gated": [r["fid"] for r in gated], "n": len(g["rows"])})
        k0 = [r["fid"] for r in gated if r["G8_anchor"].get("k") == 0 and r["G8_anchor"].get("anchor") in new and (r["G8_anchor"].get("eta") or 0) >= 0.8]
        V["G2a"] = _v(bool(k0), k0)
        kb = []
        for r in gated:
            a, d = r["G8_anchor"], r.get("declared") or {}
            br = d.get("broken") or {}
            if (a.get("k") or 0) >= 1 and br.get("law") in new and br.get("assumption") in a["per_law"].get(br.get("law"), {}).get("violates", []):
                kb.append(r["fid"])
        V["G2b"] = _v(bool(kb), kb)
        mism = [r["fid"] for r in gated if (r.get("declared") or {}).get("k") != r["G8_anchor"].get("k")]
        V["G3"] = _v(None if not gated else not mism, {"mismatch": mism,
                                                        "declared_vs_measured": {r["fid"]: [(r.get("declared") or {}).get("k"), r["G8_anchor"].get("k"),
                                                                                            (r.get("declared") or {}).get("eta"), r["G8_anchor"].get("eta")] for r in gated}})
    else:
        V["G1"] = V["G2a"] = V["G2b"] = V["G3"] = _v(None, None)
        kb, gated = [], []

    s2, c2, a2 = _load(run, "S2_judged.json"), _load(run, "C2.json"), _load(run, "anchors_EM2.json")
    if not kb:
        V["S2a"] = _v(None, None, "no gated k >= 1 family (G2b not met)")
    elif c2 and a2:
        sol2 = {a["law"]: a for a in _admitted(c2, "solver") if a.get("task") in kb}
        closed = [f for f in kb if a2["anchors"].get(f, {}).get("k") == 0 and a2["anchors"][f].get("anchor") in sol2]
        V["S2a"] = _v(bool(closed), {"k_ge_1_tasks": kb, "s2_solver_laws": sorted(sol2), "closed_by_s2_law": closed,
                                     "k_after": {f: a2["anchors"].get(f, {}).get("k") for f in kb}})
    else:
        V["S2a"] = _v(None, None)
    V["S2b"] = _v(None if not (s1 and s2 and s2["score"]["n"]) else s2["score"]["primary"] / s2["score"]["n"] <= s1["score"]["primary"] / s1["score"]["n"],
                  s2 and {"S2": s2["score"], "S1": s1 and s1["score"]})

    r1 = _load(run, "R1_judged.json")
    if r1 and c1:
        ids = set(c1["laws_after"]) - set(c1["laws_before"])
        used = []
        for r in r1["rows"]:
            blob = json.dumps(r.get("final_message", ""), ensure_ascii=False)
            if r.get("transcript") and Path(r["transcript"]).is_file():
                blob += Path(r["transcript"]).read_text(encoding="utf-8")
            hit = sorted(i for i in ids if re.search(rf"\b{re.escape(i)}\b", blob))
            used.append({"key": r["key"], "laws_named": hit})
        V["R1"] = _v(sum(bool(u["laws_named"]) for u in used) >= 1, used)
    else:
        V["R1"] = _v(None, None)

    ac, cA, aA1 = _load(run, "AC_judged.json"), _load(run, "CA.json"), _load(run, "anchors_AC1.json")
    V["A1"] = _v(None if not ac else ac["score"]["primary"] >= 3, ac and ac["score"])
    if cA and aA1:
        a = aA1["anchors"].get("a2-o01", {})
        V["A2"] = _v(a.get("k") == 0 and a.get("anchor") in {x["law"] for x in _admitted(cA)}, {"k": a.get("k"), "eta": a.get("eta"), "anchor": a.get("anchor")})
        rate = {}
        for arm in ("plain", "neighbor"):
            hs = [h for h in cA["heard"] if h.get("key", "").startswith(arm + "/") and h.get("verdict") not in ("not heard", "interface")]
            rate[arm] = (sum(h["verdict"] == "falsified" for h in hs), len(hs))
        V["A3"] = _v(None if not (rate["plain"][1] and rate["neighbor"][1]) else rate["neighbor"][0] / rate["neighbor"][1] > rate["plain"][0] / rate["plain"][1],
                     {"falsified/heard": rate})
    else:
        V["A2"] = V["A3"] = _v(None, None)
    return V


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("reattack", "verdicts"))
    ap.add_argument("--domain"); ap.add_argument("--run"); ap.add_argument("--out"); ap.add_argument("--casebook", action="store_true")
    a = ap.parse_args()
    if a.cmd == "reattack":
        r = reattack(a.domain, Path(a.out)); print(json.dumps({"falsified": r["falsified"], "n": len(r["rows"])}))
        return
    V = verdicts(Path(a.run))
    Path(a.out).write_text(json.dumps(V, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for k, v in V.items():
        print(f"{k:5s} {v['verdict']:13s} {json.dumps(v['value'], ensure_ascii=False, default=str)[:180]}")
    if a.casebook:
        from metron.dualpack.casebook import Casebook
        cb = Casebook(ROOT / "docs" / "v42" / "casebook.jsonl")
        for k, v in V.items():
            cb.append({"kind": "outcome", "change_id": CHANGE[k], "prediction": k, "verdict": v["verdict"], "value": v["value"],
                       "run": str(Path(a.run) / "verdicts.json"), "note": v.get("note")})


if __name__ == "__main__":
    main()
