"""v4.2 exploration driver (NOT confirmatory): the A5 arms on the run-4 sparse stream (S, H from
docs/v41/run4/backoff_tasks_sparse.json, seed 20261210, already published) with a confirmation pool and a bound-breaking
stream built by `dualpack_v42.make` from the same seed. Used to choose the probe margin PROBE_DB before sealing A5.
Usage: python docs/v42/exploration/explore_v42.py tasks <out.json>
       python docs/v42/exploration/explore_v42.py run <tasks.json> <solver seed> <probe_db> <necessity 0|1> <window> <out.json>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import pipelines.dualpack_v42 as V  # noqa: E402

if sys.argv[1] == "tasks":
    T = V.make(20261210, 240, 30)
    r4 = json.loads((ROOT / "docs" / "v41" / "run4" / "backoff_tasks_sparse.json").read_text(encoding="utf-8"))
    T["S"], T["H"] = r4["S"], r4["H"]
    Path(sys.argv[2]).write_text(json.dumps(T, indent=1, default=float), encoding="utf-8")
else:  # run <tasks> <solver seed> <probe_db> <necessity 0|1|none> <confirm_window> <out>  (round 2 ran "none" = probe margin only)
    from metron.dualpack import Policy
    tasks, seed, db, cdb, win, out = Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], int(sys.argv[6]), Path(sys.argv[7])
    V.configure(db, cdb == "1", Policy(confirm_window=win, ablate_p=0.2, reconfirm_every=10))
    V.run(tasks, seed, out, ROOT / "runs" / "v42" / "_explore_work" / f"{out.stem}")
