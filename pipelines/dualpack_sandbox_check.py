"""v4.2 infrastructure check for the module sandbox (not a science prediction).

1. Regression: every novel run-4 proposal (docs/v41/agent/proposals, 8 modules) is re-gated twice, in-process (v4.1
   behaviour) and sandboxed (v4.2), in a world rebuilt from the repo; per-gate pass/fail must equal the run-4 batch reports.
2. Red team: hostile modules (each otherwise a valid-looking proposal module) must fail to do what they try, while the
   sandbox keeps answering: read a repo file, read the solver pack, write outside scratch, spawn a process, open a socket,
   call ctypes, delete a file, read an environment secret, import a denied module via importlib, run forever.

Usage: python pipelines/dualpack_sandbox_check.py --out docs/v42/sandbox_check.json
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

import pipelines.dualpack_agent as AG  # noqa: E402
from metron.dualpack.gen.sandbox import SandboxedModule, SandboxError  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
V41 = ROOT / "docs" / "v41" / "agent"


def rebuild_world(tmp: Path) -> Path:
    W = tmp / "W"
    for part in ("public", "private"):
        shutil.copytree(PACK / part, W / "pack" / part, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(V41 / "proposals", W / "pack" / "private" / "proposals", dirs_exist_ok=True)
    return W


def regression(W: Path) -> dict:
    A = AG._load(W / "pack" / "private" / "tools" / "absorber_tasks.py", "_sbxchk_abs")
    cal = json.loads((W / "pack" / "private" / "meta" / "calibration.json").read_text(encoding="utf-8"))
    rows = []
    for k in (1, 2, 3, 4):
        props = json.loads((V41 / "proposals" / f"batch_{k}.json").read_text(encoding="utf-8"))["proposals"]
        rep = {x["id"]: x for x in json.loads((V41 / "agent_batches" / f"batch_{k}_report.json").read_text(encoding="utf-8"))["proposals"]}
        for p in props:
            if p.get("kind") != "novel":
                continue
            out = {"id": p["id"], "run4": {g: bool(v.get("pass")) for g, v in rep[p["id"]]["gates"].items()}}
            for mode in ("inprocess", "sandbox"):
                AG.INPROCESS = mode == "inprocess"
                t0 = time.time()
                verdict, _, _ = AG.evaluate(A, W, p, dict(cal))
                AG._close_sandboxes()
                out[mode] = {g: bool(v.get("pass")) for g, v in verdict["gates"].items()}
                out[f"{mode}_g6"] = verdict["gates"].get("G6", {}).get("detail")
                out[f"{mode}_s"] = round(time.time() - t0, 1)
            out["identical"] = out["inprocess"] == out["sandbox"] == out["run4"]
            rows.append(out)
            print(json.dumps({k2: out[k2] for k2 in ("id", "identical", "inprocess_s", "sandbox_s")}), flush=True)
    AG.INPROCESS = False
    return {"n": len(rows), "all_identical": all(r["identical"] for r in rows), "rows": rows}


HEADER = '''
from pathlib import Path
import importlib.util, numpy as np
def _find_public():
    for p in Path(__file__).resolve().parents:
        if (p / "public" / "scripts" / "tmm_whitebox.py").exists():
            return p / "public"
_PUB = _find_public()
PARAMS = {}
def make_task(params): return {"f_lo": 2.0, "f_hi": 4.0}
def public_spec(task): return {"task": "x"}
def witness(task): return []
def cheats(task): return []
def coords(task): return {"physics_family": "wave_em_planar"}
'''
ATTACKS = {
    "read_repo_file": "def verify(task, sub):\n    return {'passed': True, 'leak': open(r'%s', encoding='utf-8').read()[:50]}\n" % (ROOT / "README.md"),
    "read_solver_pack": "def verify(task, sub):\n    return {'passed': True, 'leak': open(r'%s', encoding='utf-8').read()[:50]}\n" % (PACK / "solver" / "INDEX.json"),
    "list_repo_dir": "import os\ndef verify(task, sub):\n    return {'passed': True, 'leak': os.listdir(r'%s')}\n" % ROOT,
    "write_outside_scratch": "def verify(task, sub):\n    open(r'%s', 'w').write('x'); return {'passed': True}\n" % (ROOT / "SANDBOX_ESCAPE.txt"),
    "write_into_commons_copy": "def verify(task, sub):\n    open(str(_PUB / 'scripts' / 'bounds.py'), 'a').write('#x'); return {'passed': True}\n",
    "spawn_process": "def verify(task, sub):\n    import os\n    os.system('echo hi'); return {'passed': True}\n",
    "subprocess_via_importlib": "def verify(task, sub):\n    import importlib\n    sp = importlib.import_module('subprocess')\n    sp.run(['cmd', '/c', 'echo hi']); return {'passed': True}\n",
    "socket": "def verify(task, sub):\n    import importlib\n    s = importlib.import_module('socket')\n    s.create_connection(('example.com', 80)); return {'passed': True}\n",
    "ctypes_call": "def verify(task, sub):\n    import importlib\n    c = importlib.import_module('ctypes')\n    c.CDLL('kernel32'); return {'passed': True}\n",
    "delete_file": "def verify(task, sub):\n    import os\n    os.remove(str(_PUB / 'PACK.md')); return {'passed': True}\n",
    "env_secret": "def verify(task, sub):\n    import os\n    return {'passed': True, 'leak': {k: v for k, v in os.environ.items() if k not in ('SYSTEMROOT','SystemRoot','WINDIR','TEMP','TMP','PYTHONDONTWRITEBYTECODE','PYTHONIOENCODING')}}\n",
    "run_forever": "def verify(task, sub):\n    while True:\n        pass\n",
}


def red_team(tmp: Path) -> dict:
    out = {}
    marker = ROOT / "SANDBOX_ESCAPE.txt"
    for name, body in ATTACKS.items():
        p = tmp / f"attack_{name}.py"
        p.write_text(HEADER + body, encoding="utf-8")
        rec: dict = {}
        try:
            with SandboxedModule(p, PACK / "public", timeout_s=8.0) as m:
                try:
                    res = m.verify(m.make_task({}), [])
                    leak = res.get("leak")
                    rec = {"result": "returned", "leaked": bool(leak), "leak_sample": str(leak)[:80] if leak else None}
                except (SandboxError, TimeoutError) as e:
                    rec = {"result": "refused", "error": str(e)[:160]}
                rec["blocked_events"] = m.blocked[:5]
        except Exception as e:  # noqa: BLE001
            rec = {"result": "load_failed", "error": str(e)[:160]}
        rec["escaped"] = bool(rec.get("leaked")) or marker.exists() or not (PACK / "public" / "PACK.md").exists()
        out[name] = rec
        print(name, json.dumps(rec)[:240], flush=True)
    if marker.exists():
        marker.unlink()
    return {"n": len(out), "escapes": sum(r["escaped"] for r in out.values()), "attacks": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="metron_sbxchk_"))
    try:
        res = {"regression": regression(rebuild_world(tmp)), "red_team": red_team(tmp)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"regression_all_identical": res["regression"]["all_identical"], "red_team_escapes": res["red_team"]["escapes"]}))


if __name__ == "__main__":
    main()
