"""v4.4 law court operations (prereg A7): bootstrap a domain's commons law registry, calibrate the court on controls,
hear claims (writing admissions into commons), challenge a law, and compute task anchors (eta_t, k_t).

The court is the commons file packs/<domain>/public/scripts/lawcourt.py; here it runs with a sandboxed loader (SandboxLoader)
for every claim and law module (the v4.2 sandbox).

Usage: python pipelines/v44_court.py init-registry --domain metamaterials|acoustics
       python pipelines/v44_court.py calibrate --domain D --out <json>        (temp copy of commons; the pack is untouched)
       python pipelines/v44_court.py hear --domain D --claims <a.py> [<b.py> ...] --side solver --author <id> --task <id> --out <json>
       python pipelines/v44_court.py anchor --domain D --specs <specs.json> --out <json>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import importlib.util  # noqa: E402

from metron.dualpack.gen.sandbox import SandboxedModule  # noqa: E402


def load_lawcourt(domain: str = "metamaterials"):
    """The commons court (byte-identical in every commons)."""
    f = ROOT / "packs" / domain / "public" / "scripts" / "lawcourt.py"
    spec = importlib.util.spec_from_file_location(f"_lawcourt_{domain}", f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


LC = load_lawcourt()


class SandboxLoader:
    """Loads claim / law modules in the v4.2 sandbox (an isolated worker with a throw-away copy of commons)."""

    def __init__(self, commons_dir, timeout_s: float = 120.0):
        self.commons, self.timeout_s = Path(commons_dir), timeout_s
        self.open: list[SandboxedModule] = []

    def __call__(self, path):
        m = SandboxedModule(path, self.commons, timeout_s=self.timeout_s)
        self.open.append(m)
        return m

    def close(self) -> None:
        for m in self.open:
            try:
                m.close()
            except Exception:  # noqa: BLE001
                pass
        self.open.clear()


def sandboxed_court(commons_dir, **kw):
    loader = SandboxLoader(commons_dir)
    return LC.Court(commons_dir, loader=loader, **kw), loader

CITED = {
    "metamaterials": [{"id": "L-0001", "module": "L-0001-rozanov.py", "author": "Rozanov2000"}],
    "acoustics": [{"id": "L-0001", "module": "L-0001-rigid_backed.py", "author": "Yang2017"}],
}


def commons(domain: str) -> Path:
    return ROOT / "packs" / domain / "public"


def init_registry(domain: str, root: Path | None = None) -> dict:
    pub = root or commons(domain)
    reg = LC.Registry(pub)
    for c in CITED[domain]:
        mod = LC.load_module(pub / "laws" / c["module"])
        cl = mod.CLAIM
        reg.data["laws"][c["id"]] = {
            "id": c["id"], "name": cl["name"], "kind": cl["kind"], "observable": cl["observable"], "statement": cl["statement"],
            "assumptions": cl["assumptions"], "new_assumptions": {}, "setting_space": cl["setting_space"], "parents": [],
            "module": c["module"], "sha256": LC.sha256_file(pub / "laws" / c["module"]), "status": "established", "origin": "cited",
            "provenance": [{"side": "cited", "author": c["author"], "ref": cl.get("ref", "")}], "corroborations": [],
            "court": {"note": "cited; numerically self-tested in public/scripts/bounds.py"}, "anchor": True}
    reg.save()
    if not (pub / "laws" / "LEDGER.jsonl").exists() or root is None:
        reg.event({"event": "init", "laws": [c["id"] for c in CITED[domain]], "origin": "cited"})
    return reg.data


# ------------------------------------------------------------------ calibration ------------------------------------------------------------------
EXPECT = {
    "metamaterials": [
        ("R1_rozanov_restated", "equivalent"), ("R2_rozanov_double", "redundant"), ("V1_vacuous", "vacuous"),
        ("P0_loose_te", "admitted"), ("P1_oblique_te", "admitted"), ("P1b_oblique_te_restated", "equivalent"),
        ("N1_te_cos2", "falsified"), ("N2_tm_as_te", "falsified"), ("N4_rozanov_any_angle", "falsified"),
        ("P2_oblique_tm", "falsified"), ("P2h_oblique_tm_hf", "admitted"), ("P2_oblique_tm", "falsified", "equivalent"),
        ("P3_substrate", "admitted"), ("N3_substrate_eps", "falsified"),
        ("P4_transmission", "falsified"), ("P4h_transmission_hf", "admitted"), ("P4_transmission", "falsified", "equivalent"),
        ("N5_transmission_quarter", "falsified"),
    ],
    "acoustics": [
        ("AR1_rigid_restated", "equivalent"), ("AV1_vacuous", "vacuous"),
        ("AP1_oblique_em_tm_map", "falsified"), ("AP1h_oblique_hf", "admitted"), ("AP1_oblique_em_tm_map", "falsified", "equivalent"),
        ("AN1_em_te_transfer", "falsified"), ("AN2_adiabatic", "falsified"), ("AN3_oblique_no_rho", "falsified"),
    ],
}
# counterexample checks per domain: (true-law control, benign setting, benign design, false control to smuggle, child control)
CEX = {
    "metamaterials": ("P1_oblique_te", {"theta_deg": 30.0, "pol": "TE", "exit": "pec"}, [{"material": "ferrite_A", "d": 2.0}], "N1_te_cos2", "P1b_oblique_te_restated"),
    "acoustics": ("AP1h_oblique_hf", {"theta_deg": 30.0, "exit": "rigid"}, [{"material": "foam_A", "d": 40.0}], "AN1_em_te_transfer", "AN3_oblique_no_rho"),
}


def _cex_module(path: Path, target: str, setting: dict, design: list, name: str) -> Path:
    path.write_text(f'"""counterexample claim (generated)."""\nCLAIM = {json.dumps({"kind": "counterexample", "name": name, "target": target, "setting": setting, "design": design})}\n',
                    encoding="utf-8")
    return path


def calibrate(domain: str, n_samples: int = 400, seed: int = 0) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="v44_cal_"))
    pub = tmp / "public"
    shutil.copytree(commons(domain), pub, ignore=shutil.ignore_patterns("__pycache__", "REGISTRY.json", "LEDGER.jsonl"))
    for f in list((pub / "laws").glob("L-*.py")):
        if f.name not in {c["module"] for c in CITED[domain]}:
            f.unlink()
    init_registry(domain, pub)
    court, loader = sandboxed_court(pub, n_samples=n_samples, seed=seed)
    rows, ctl = [], ROOT / "pipelines" / "v44_controls" / domain
    falsified_cex: dict[str, dict] = {}
    try:
        for name, expect, *rest in EXPECT[domain]:
            t = time.time()
            # narrowing is only exercised where the row expects it (a second hearing of a falsified claim once the term exists)
            court.narrow_tries = 2 if rest else 0
            v = court.hear(ctl / f"{name}.py", {"side": "control", "author": f"ctl-{name}" + ("-again" if rest else ""), "claim": name})
            v["seconds"] = round(time.time() - t, 1)
            nv = (v.get("narrowed") or {}).get("verdict")
            ok = v["verdict"] == expect and (not rest or nv == rest[0])
            rows.append({"control": name + ("+narrow" if rest else ""), "expect": expect + (f"->{rest[0]}" if rest else ""), "verdict": v["verdict"] + (f"->{nv}" if rest else ""),
                         "ok": ok, "record": v})
            if v["verdict"] == "falsified" and name not in falsified_cex:
                falsified_cex[name] = v["counterexample"]
            print(f"{rows[-1]['control']:28s} expect {rows[-1]['expect']:10s} got {rows[-1]['verdict']:10s} worst {v.get('worst_ratio')} ({v['seconds']} s)", flush=True)
        court.narrow_tries = 0
        # counterexamples: (a) a benign design against a true law is rejected; (b) a false law smuggled into the registry is
        # retired by the counterexample the court itself found when it heard that law as a claim; its dependents get flagged.
        true_ctl, b_set, b_des, bad, child_ctl = CEX[domain]
        true_law = next((r["record"].get("law") for r in rows if r["control"] == true_ctl), None)
        if true_law:
            a = court.hear(_cex_module(tmp / "cex_benign.py", true_law, b_set, b_des, "benign"), {"side": "control", "author": "ctl-cex"})
        else:
            a = {"verdict": "n/a", "why": f"{true_ctl} was not admitted"}
        rows.append({"control": "CE_benign", "expect": "rejected", "verdict": a["verdict"], "ok": a["verdict"] == "rejected", "record": a})
        claim_of = lambda n: dict(court.loader(ctl / f"{n}.py").CLAIM)  # noqa: E731  (sandboxed: control modules need a commons world)
        fake = court.registry.admit(ctl / f"{bad}.py", {**claim_of(bad), "parents": []}, {"note": "smuggled for calibration"},
                                    {"side": "control", "author": "smuggler"})
        child = court.registry.admit(ctl / f"{child_ctl}.py", {**claim_of(child_ctl), "parents": [fake]},
                                     {"note": "child of the smuggled law"}, {"side": "control", "author": "child"})
        cx = falsified_cex.get(bad) or {"setting": b_set, "design": b_des}
        b = court.hear(_cex_module(tmp / "cex_real.py", fake, cx["setting"], cx["design"], "real"), {"side": "control", "author": "ctl-cex"})
        rows.append({"control": "CE_retire", "expect": "retired", "verdict": b["verdict"], "ok": b["verdict"] == "retired" and child in b.get("flagged_dependents", []), "record": b})
        for r in rows[-2:]:
            print(f"{r['control']:28s} expect {r['expect']:10s} got {r['verdict']:10s}", flush=True)
        reg = court.registry.data
    finally:
        court.close(); loader.close()
    out = {"domain": domain, "n_samples": n_samples, "seed": seed, "all_ok": all(r["ok"] for r in rows),
           "n_ok": sum(r["ok"] for r in rows), "n": len(rows), "rows": rows,
           "final_registry": {k: {kk: v[kk] for kk in ("name", "status", "origin", "assumptions") if kk in v} | {"dominated_by": v.get("dominated_by", [])}
                              for k, v in reg["laws"].items()},
           "terms": reg.get("terms", {})}
    shutil.rmtree(tmp, ignore_errors=True)
    return out


# ------------------------------------------------------------------ hearing & anchors ------------------------------------------------------------------
def hear(domain: str, claims: list[str], prov: dict, n_samples: int, seed: int) -> list[dict]:
    court, loader = sandboxed_court(commons(domain), n_samples=n_samples, seed=seed)
    out = []
    try:
        for c in claims:
            t = time.time()
            v = court.hear(c, {**prov, "claim": c})
            v["seconds"] = round(time.time() - t, 1)
            out.append(v)
            print(f"{Path(c).name:40s} {v['verdict']:10s} {v.get('law', '')} worst {v.get('worst_ratio')}", flush=True)
    finally:
        court.close(); loader.close()
    return out


def anchors(domain: str, specs: dict) -> dict:
    court, loader = sandboxed_court(commons(domain))
    try:
        return {k: court.anchor(s) for k, s in specs.items()}
    finally:
        court.close(); loader.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init-registry", "calibrate", "hear", "anchor"])
    ap.add_argument("--domain", required=True)
    ap.add_argument("--out")
    ap.add_argument("--claims", nargs="*", default=[])
    ap.add_argument("--side", default="solver"); ap.add_argument("--author", default="?"); ap.add_argument("--task", default="?")
    ap.add_argument("--round", default="?")
    ap.add_argument("--specs")
    ap.add_argument("--samples", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "init-registry":
        res = init_registry(a.domain)
    elif a.cmd == "calibrate":
        res = calibrate(a.domain, a.samples, a.seed)
    elif a.cmd == "hear":
        res = hear(a.domain, a.claims, {"side": a.side, "author": a.author, "task": a.task, "round": a.round}, a.samples, a.seed)
    else:
        res = anchors(a.domain, json.loads(Path(a.specs).read_text(encoding="utf-8")))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    else:
        print(json.dumps(res, indent=1, ensure_ascii=False, default=str)[:4000])


if __name__ == "__main__":
    main()
