"""SENSITIVITY (not a prereg A7 step): S2 court/g2-02-r1 was flagged as an audit breach because one Bash call read
.../tasks/<id>.output, the harness-saved output of the agent's OWN background command (the audit treats tool-results/*
as benign but not tasks/*.output; the sealed text says only 'a tool call naming a path outside the workspace').
Under the intent reading the unit passes and its claim is heard. This script hears that claim on a throw-away copy of
commons_2 (same court settings as C2: 400 samples, seed 7) and re-anchors g2-02. The real commons is not touched."""
import json, shutil, sys, tempfile, warnings
from pathlib import Path
warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from pipelines.v44_court import sandboxed_court, commons  # noqa: E402
from pipelines.v44_loop import task_of  # noqa: E402

claim = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp(prefix="v44_sens_")); pub = tmp / "public"
shutil.copytree(commons("metamaterials"), pub, ignore=shutil.ignore_patterns("__pycache__"))
stage = pub / "laws" / f"_hearing_000_{claim.name}"; shutil.copy(claim, stage)
c, ld = sandboxed_court(pub, n_samples=400, seed=7)
try:
    v = c.hear(stage, {"side": "solver", "author": "S2/court/g2-02-r1", "task": "g2-02", "round": "S2-sensitivity", "claim": str(claim)})
finally:
    stage.unlink(missing_ok=True); c.close(); ld.close()
c, ld = sandboxed_court(pub)
try:
    a = c.anchor(task_of("metamaterials", "g2-02")[1])
finally:
    c.close(); ld.close()
out = {"note": __doc__, "verdict": {k: v.get(k) for k in ("verdict", "law", "worst_ratio", "kind_admitted", "n_admissible", "narrowed")},
       "anchor_g2-02": {k: a.get(k) for k in ("k", "eta", "anchor", "per_law")}}
(Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps(out["verdict"], default=str)); print(json.dumps({k: out["anchor_g2-02"][k] for k in ("k", "eta", "anchor")}))
