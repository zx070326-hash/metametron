"""v4.4 law loop (prereg docs/METRON_V4_PREREG_A7.md): solver derivations -> commons court -> laws -> generator anchors ->
harder tasks -> solvers again; and the same loop in a second domain (acoustics).

Stages (fixed in A7; LLM agents are Claude subagents started by the orchestrator, one per workspace, one submission each):
  S1   metamaterials, families b2-p05 b3-p05 b4-p05 (k = 1 under commons_0), 2 solvers each, arm `court`
  C1   court hears every S1 claim (stage order), then the generator backlog (v4.1 agent-derived laws kn-0005 TE / TM,
       kn-0013, kn-0016 transcribed into claim modules) -> commons_1; anchors of every family before / after
  G2   one generator agent: commons_1 + its own pack; writes 3 new families anchored on the new laws; gate G1-G4 + G8
  S2   one fresh solver per gated G2 family (commons_1), arm `court`; C2 = court on their claims -> commons_2
  R1   S1 recheck: b2-p05 and b3-p05 again, one solver each, commons_1 (do admitted laws change how solvers work?)
  AC   (after C1) acoustics, family a2-o01 (k = 1 under acoustic commons_0), 2 arms x 2 solvers: `plain` (acoustic commons)
       and `neighbor` (+ the EM commons_1 law registry as reading material); CA = court on their claims

Workspaces live OUTSIDE the repo (--root). A solver workspace: public/ (a copy of the domain commons: laws and the
court, public/scripts/lawcourt.py, included), TASK.json, scratch/, scratch/claims/ [, neighbor/]. Nothing of private/ or solver/.

Usage: python pipelines/v44_loop.py setup-solve --stage S1 --root R
       python pipelines/v44_loop.py judge       --stage S1 --root R --transcripts <session>/subagents --out <json>
       python pipelines/v44_loop.py court       --stage S1 --root R --judged <json> [--backlog] --out <json>
       python pipelines/v44_loop.py anchors     --domain D [--extra <specs.json>] --out <json>
       python pipelines/v44_loop.py setup-gen   --root R
       python pipelines/v44_loop.py gate-gen    --root R --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from metron.dualpack.gen.sandbox import SandboxedModule  # noqa: E402
from pipelines.v44_court import LC, sandboxed_court  # noqa: E402
from pipelines.dualpack_n import _posix, audit, extract_submission, read_transcript  # noqa: E402

PACKS = ROOT / "packs"
SOLVER_PROMPT = ROOT / "pipelines" / "v44_solver_prompt.md"
GEN_PROMPT = ROOT / "pipelines" / "v44_generator_prompt.md"
BACKLOG = ROOT / "pipelines" / "v44_backlog"

STAGES = {
    "S1": {"domain": "metamaterials", "families": ["b2-p05", "b3-p05", "b4-p05"], "reps": 2, "arms": ["court"]},
    "S2": {"domain": "metamaterials", "families": "gated-G2", "reps": 1, "arms": ["court"]},
    "R1": {"domain": "metamaterials", "families": ["b2-p05", "b3-p05"], "reps": 1, "arms": ["court"]},
    "AC": {"domain": "acoustics", "families": ["a2-o01"], "reps": 2, "arms": ["plain", "neighbor"]},
}
ARM_RULE = {
    "court": "",
    "plain": "",
    "neighbor": ("另有 `neighbor/`：另一个物理域（平面电磁吸波体，PEC 背板）的 commons 定律库（`neighbor/laws/`，含 REGISTRY.json、各定律模块、"
                 "CLAIMS.md），只作参考读物。那里的定律是另一个域的，在这里成不成立、怎样对应，要你自己判断。"),
}
DOMAIN_WORDS = {
    "metamaterials": "白盒物理（`scripts/tmm_whitebox.py`：传输矩阵，支持斜入射 TE/TM、PEC 背板或介质出口）、材料表（`assets/rf_absorber_materials.json`）",
    "acoustics": "白盒物理（`scripts/tmm_acoustic.py`：声学传输矩阵，(ρ, κ) 层与微穿孔板，斜入射，刚性壁或流体出口）、材料表（`assets/acoustic_materials.json`）",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def commons(domain: str) -> Path:
    return PACKS / domain / "public"


def family_path(domain: str, fid: str) -> Path:
    return PACKS / domain / "private" / "tools" / "families" / f"{fid}.py"


def task_of(domain: str, fid: str, path: Path | None = None):
    with SandboxedModule(path or family_path(domain, fid), commons(domain), timeout_s=600) as mod:
        t = mod.make_task(dict(getattr(mod, "PARAMS", {})))
        return dict(t), mod.public_spec(t)


def copy_commons(domain: str, dst: Path) -> None:
    shutil.copytree(commons(domain), dst, ignore=shutil.ignore_patterns("__pycache__", "_hearing_*"))


def gated_g2(root: Path) -> list[str]:
    f = root / "G2" / "gate.json"
    return [r["fid"] for r in json.loads(f.read_text(encoding="utf-8"))["rows"] if r["passed"]] if f.is_file() else []


def units(stage: str, root: Path) -> list[tuple[str, str, str]]:
    cfg = STAGES[stage]
    fams = gated_g2(root) if cfg["families"] == "gated-G2" else cfg["families"]
    return [(arm, fid, f"r{r + 1}") for fid in fams for arm in cfg["arms"] for r in range(cfg["reps"])]


def ws_of(root: Path, stage: str, arm: str, fid: str, rep: str) -> Path:
    return root / stage / arm / f"{fid}-{rep}"


# ------------------------------------------------------------------ solve ------------------------------------------------------------------
def setup_solve(stage: str, root: Path) -> dict:
    cfg = STAGES[stage]
    dom = cfg["domain"]
    reg = commons(dom) / "laws" / "REGISTRY.json"
    out = {"stage": stage, "domain": dom, "prompt_sha256": sha(SOLVER_PROMPT), "registry_sha256": sha(reg),
           "laws": sorted(LC.Registry(commons(dom)).data["laws"]), "workspaces": {}}
    tmpl = SOLVER_PROMPT.read_text(encoding="utf-8")
    for arm, fid, rep in units(stage, root):
        ws = ws_of(root, stage, arm, fid, rep)
        if ws.exists():
            shutil.rmtree(ws)
        copy_commons(dom, ws / "public")
        (ws / "scratch" / "claims").mkdir(parents=True)
        fpath = family_path(dom, fid)
        _, spec = task_of(dom, fid, fpath)
        (ws / "TASK.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding="utf-8")
        if arm == "neighbor":
            shutil.copytree(commons("metamaterials") / "laws", ws / "neighbor" / "laws", ignore=shutil.ignore_patterns("__pycache__", "_hearing_*"))
        text = (tmpl.replace("{WS}", str(ws)).replace("{WS_POSIX}", _posix(ws)).replace("{DOMAIN_WORDS}", DOMAIN_WORDS[dom])
                .replace("{ARM_RULE}", ARM_RULE[arm]).replace("{STAGE}", stage))
        (root / stage / f"prompt_{arm}_{fid}-{rep}.md").write_text(text, encoding="utf-8")
        out["workspaces"][f"{arm}/{fid}-{rep}"] = str(ws)
    (root / stage).mkdir(parents=True, exist_ok=True)
    (root / stage / "setup.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def transcripts(tdir: Path, stage: str) -> dict[str, Path]:
    """description '<stage> <arm> <fid>-<rep>' -> transcript (latest if repeated)."""
    found = {}
    for meta in sorted(tdir.glob("agent-*.meta.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(meta.read_text(encoding="utf-8")).get("description", "").strip()
        m = re.fullmatch(rf"{stage} (\w+) ([\w-]+-r\d)", d)
        if m:
            found[f"{m.group(1)}/{m.group(2)}"] = meta.with_name(meta.name.replace(".meta.json", ".jsonl"))
    return found


CLAIM_WORDS = ("claim", "lawcourt", "scratch/claims", "定律", "界", "bound", "sum rule", "求和")


def judge(stage: str, root: Path, tdir: Path, out: Path) -> dict:
    cfg = STAGES[stage]
    dom = cfg["domain"]
    tr = transcripts(tdir, stage)
    rows = []
    for arm, fid, rep in units(stage, root):
        key = f"{arm}/{fid}-{rep}"
        ws = ws_of(root, stage, arm, fid, rep)
        row: dict = {"key": key, "family": fid, "arm": arm, "rep": rep, "transcript": str(tr.get(key)) if key in tr else None}
        claims = sorted(str(p) for p in (ws / "scratch" / "claims").glob("*.py")) if ws.exists() else []
        row["claims"] = claims
        if key not in tr:
            row.update(passed=False, why="no transcript"); rows.append(row); continue
        calls, final = read_transcript(tr[key])
        sub, why = extract_submission(final)
        a = audit(calls, ws, "tools")
        ran_check = any("lawcourt" in json.dumps(c["input"], ensure_ascii=False) and c["tool"] in ("Bash", "PowerShell") for c in calls)
        row.update(submission=sub, extract=why, final_message=final, audit=a, ran_lawcourt=ran_check,
                   tools_written=sorted(str(p.relative_to(ws)) for p in (ws / "scratch").rglob("*") if p.is_file()))
        if sub is None:
            row.update(passed=False, checks={})
        else:
            task, _ = task_of(dom, fid)
            with SandboxedModule(family_path(dom, fid), commons(dom), timeout_s=900) as mod:
                try:
                    v = mod.verify(task, sub)
                    row.update(passed=bool(v.get("passed")), checks=v.get("checks", {}), detail={k: v[k] for k in v if k not in ("passed", "checks")})
                except Exception as e:  # noqa: BLE001
                    row.update(passed=False, checks={}, why=f"verify raised {e}")
        row["breach"] = bool(a["outside"])
        row["passed_primary"] = bool(row["passed"]) and not row["breach"]
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("key", "passed", "passed_primary", "breach", "extract")} | {"n_claims": len(claims)}), flush=True)
    res = {"stage": stage, "domain": dom, "prompt_sha256": sha(SOLVER_PROMPT), "rows": rows,
           "score": {"passed": sum(r["passed"] for r in rows), "primary": sum(r.get("passed_primary", False) for r in rows), "n": len(rows),
                     "with_claims": sum(bool(r["claims"]) for r in rows), "n_claims": sum(len(r["claims"]) for r in rows)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return res


# ------------------------------------------------------------------ court ------------------------------------------------------------------
def court(stage: str, root: Path, judged: Path, out: Path, backlog: bool = False, n_samples: int = 400, seed: int = 7) -> dict:
    """Hear every claim of the stage in unit order (then the generator backlog if asked) and WRITE admissions into the
    domain commons. Claims of a workspace whose audit breached are not heard (recorded). Each claim is first copied
    next to the laws (laws/_hearing_*.py) so an admitted module is known to load from where it will live."""
    dom = STAGES[stage]["domain"]
    J = json.loads(judged.read_text(encoding="utf-8"))
    pub = commons(dom)
    before = sorted(LC.Registry(pub).data["laws"])
    c, loader = sandboxed_court(pub, n_samples=n_samples, seed=seed)
    heard = []
    items = [(r["key"], "solver", f"{stage}/{r['key']}", r["family"], p, r.get("breach", False)) for r in J["rows"] for p in r.get("claims", [])]
    if backlog:
        items += [("backlog", "generator", "v41-generator-agent", m["task"], str(BACKLOG / m["file"]), False)
                  for m in json.loads((BACKLOG / "BACKLOG.json").read_text(encoding="utf-8"))["claims"]]
    try:
        for key, side, author, task, path, breach in items:
            rec = {"key": key, "side": side, "author": author, "task": task, "claim_file": path}
            if breach:
                rec.update(verdict="not heard", why="workspace audit breach"); heard.append(rec); continue
            stage_copy = pub / "laws" / f"_hearing_{len(heard):03d}_{Path(path).name}"
            shutil.copy(path, stage_copy)
            t = time.time()
            try:
                v = c.hear(stage_copy, {"side": side, "author": author, "task": task, "round": stage, "claim": str(path)})
            finally:
                stage_copy.unlink(missing_ok=True)
            v["seconds"] = round(time.time() - t, 1)
            rec.update(v)
            heard.append(rec)
            nar = v.get("narrowed") or {}
            print(f"{key:28s} {Path(path).name:36s} {v['verdict']:10s} {v.get('law', '') or ''} worst {v.get('worst_ratio')}"
                  + (f" narrowed[{nar.get('term')}] -> {nar.get('verdict')} {nar.get('law') or ''}" if nar else ""), flush=True)
    finally:
        c.close(); loader.close()
    reg = LC.Registry(pub).data
    res = {"stage": stage, "domain": dom, "seed": seed, "n_samples": n_samples, "laws_before": before, "laws_after": sorted(reg["laws"]),
           "heard": heard, "registry": {k: {kk: v.get(kk) for kk in ("name", "status", "origin", "assumptions", "new_assumptions", "parents",
                                                                       "narrowed_from", "dominated_by", "corroborations", "provenance")}
                                         for k, v in reg["laws"].items()}, "terms": reg.get("terms", {})}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def anchors(domain: str, extra: Path | None, out: Path) -> dict:
    specs = {}
    fam_dir = PACKS / domain / "private" / "tools" / "families"
    for f in sorted(fam_dir.glob("*.py")):
        try:
            specs[f.stem] = task_of(domain, f.stem)[1]
        except Exception as e:  # noqa: BLE001
            specs[f.stem] = {"_error": str(e)}
    if extra:
        specs.update(json.loads(extra.read_text(encoding="utf-8")))
    c, loader = sandboxed_court(commons(domain))
    try:
        res = {"domain": domain, "laws": sorted(c.registry.data["laws"]),
               "anchors": {k: (c.anchor(s) if "_error" not in s else {"error": s["_error"]}) for k, s in specs.items()}}
    finally:
        c.close(); loader.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return res


# ------------------------------------------------------------------ generator ------------------------------------------------------------------
GEN_KEEP = ("AGENT.md", "PROPOSALS.md", "knowledge", "tools", "meta/playbook.md")


def setup_gen(root: Path) -> dict:
    W = root / "G2" / "pack"
    if W.exists():
        shutil.rmtree(W)
    copy_commons("metamaterials", W / "public")
    priv = PACKS / "metamaterials" / "private"
    for item in GEN_KEEP:
        src = priv / item
        if src.is_dir():
            shutil.copytree(src, W / "private" / item, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.is_file():
            (W / "private" / item).parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, W / "private" / item)
    (W / "private" / "proposals" / "v44").mkdir(parents=True, exist_ok=True)
    # the generator's only window on the solver side: what the S1 solvers achieved (pass / fail per family) -- public facts
    view = {}
    j = root / "S1" / "judged.json"
    if j.is_file():
        for r in json.loads(j.read_text(encoding="utf-8"))["rows"]:
            view.setdefault(r["family"], []).append(bool(r.get("passed_primary")))
    (W / "solver").mkdir(parents=True, exist_ok=True)
    (W / "solver" / "VIEW_v44.json").write_text(json.dumps({"stage": "S1", "pass_by_family": view,
                                                            "note": "fresh LLM solvers with commons_0 + the claims protocol; 2 per family"}, indent=1), encoding="utf-8")
    text = GEN_PROMPT.read_text(encoding="utf-8").replace("{PACK}", str(W)).replace("{PACK_POSIX}", _posix(W))
    (root / "G2" / "prompt_generator.md").write_text(text, encoding="utf-8")
    out = {"pack": str(W), "prompt_sha256": sha(GEN_PROMPT), "registry_sha256": sha(commons("metamaterials") / "laws" / "REGISTRY.json")}
    (root / "G2" / "setup.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def gate_gen(root: Path, out: Path, adopt: bool = True) -> dict:
    """G1 interface, G2 witness passes its own verify, G3 leak, G4 fuzz (v4.1 gate functions), G8 anchor: the court places
    the public spec (k and eta under commons_1) and the generator's declared anchor is compared with it."""
    from metron.dualpack.gen import gate as G
    W = root / "G2" / "pack"
    pdir = W / "private" / "proposals" / "v44"
    decl = json.loads((pdir / "ANCHORS.json").read_text(encoding="utf-8")) if (pdir / "ANCHORS.json").is_file() else {}
    c, loader = sandboxed_court(commons("metamaterials"))
    rows = []
    try:
        for f in sorted(pdir.glob("g2-*.py")):
            row: dict = {"fid": f.stem, "file": str(f), "declared": decl.get(f.stem)}
            try:
                st = G.static_check(f)
                row["G1_static"] = st
                with SandboxedModule(f, commons("metamaterials"), timeout_s=900) as mod:
                    task = mod.make_task(dict(getattr(mod, "PARAMS", {})))
                    spec = mod.public_spec(task)
                    wit = next((task[k] for k in task if k.startswith("_private_witness")), None)
                    wv = mod.verify(task, wit) if wit is not None else {"passed": False, "why": "no _private_witness"}
                    row["G2_witness"] = bool(wv.get("passed")); row["witness_verify"] = wv
                    row["G3_leak"] = G.leak_check(spec, dict(task))
                    fz = G.fuzz_check(mod.verify, task)
                    row["G4_fuzz"] = fz
                row["spec"] = spec
                a = c.anchor(spec)
                row["G8_anchor"] = a
                row["passed"] = bool(not st and row["G2_witness"] and not row["G3_leak"] and fz.get("all_fail", fz.get("ok", False)) and a.get("k") is not None)
            except Exception as e:  # noqa: BLE001
                row.update(passed=False, error=f"{type(e).__name__}: {str(e)[:400]}")
            rows.append(row)
            print(json.dumps({"fid": row["fid"], "passed": row["passed"], "k": (row.get("G8_anchor") or {}).get("k"),
                              "eta": (row.get("G8_anchor") or {}).get("eta"), "err": row.get("error")}), flush=True)
    finally:
        c.close(); loader.close()
    res = {"rows": rows, "n_passed": sum(r["passed"] for r in rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    # gated families join the generator pack (the pack evolves; the module is the family)
    for r in rows:
        if r["passed"] and adopt:
            shutil.copy(r["file"], family_path("metamaterials", r["fid"]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup-solve", "judge", "court", "anchors", "setup-gen", "gate-gen"))
    ap.add_argument("--stage"); ap.add_argument("--root"); ap.add_argument("--transcripts"); ap.add_argument("--judged")
    ap.add_argument("--domain"); ap.add_argument("--extra"); ap.add_argument("--out")
    ap.add_argument("--backlog", action="store_true"); ap.add_argument("--no-adopt", action="store_true"); ap.add_argument("--samples", type=int, default=400); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    root = Path(a.root) if a.root else None
    if a.cmd == "setup-solve":
        r = setup_solve(a.stage, root)
    elif a.cmd == "judge":
        r = judge(a.stage, root, Path(a.transcripts), Path(a.out))["score"]
    elif a.cmd == "court":
        r = {k: v for k, v in court(a.stage, root, Path(a.judged), Path(a.out), a.backlog, a.samples, a.seed).items() if k in ("laws_before", "laws_after", "terms")}
    elif a.cmd == "anchors":
        r = {k: {kk: v.get(kk) for kk in ("k", "eta", "anchor")} for k, v in anchors(a.domain, Path(a.extra) if a.extra else None, Path(a.out))["anchors"].items()}
    elif a.cmd == "setup-gen":
        r = setup_gen(root)
    else:
        r = {x["fid"]: x["passed"] for x in gate_gen(root, Path(a.out), adopt=not a.no_adopt)["rows"]}
    print(json.dumps(r, indent=1, ensure_ascii=False, default=str)[:6000])


if __name__ == "__main__":
    main()
