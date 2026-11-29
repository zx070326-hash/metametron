"""Install independent full-wave EM solvers (torcwa, grcwa, tmm) on Colab T4 and verify precision."""

import subprocess
import sys
import time

t0 = time.perf_counter()
print(f"Python: {sys.version}", flush=True)

# Install independent EM solvers: torcwa (PyTorch 3D RCWA), grcwa (Stanford/Fan-group 3D RCWA), tmm (Byrnes 1D TMM)
for pkg in ["torcwa", "grcwa", "tmm"]:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", pkg],
        capture_output=True,
        text=True,
    )
    print(f"pip install {pkg}: rc={r.returncode} stderr={r.stderr.strip()[:200]}", flush=True)

import numpy as np
import scipy
import torch

print(f"numpy={np.__version__}, scipy={scipy.__version__}, torch={torch.__version__}", flush=True)
print(f"CUDA available: {torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

for mod_name in ["torcwa", "grcwa", "tmm"]:
    try:
        mod = __import__(mod_name)
        print(f"IMPORT OK: {mod_name} -> {getattr(mod, '__file__', 'builtin')}", flush=True)
    except Exception as exc:
        print(f"IMPORT FAIL: {mod_name} -> {exc}", flush=True)

# Quick API inspection of torcwa and grcwa
try:
    import torcwa
    print("torcwa dir:", [x for x in dir(torcwa) if not x.startswith("_")], flush=True)
    import inspect
    print("torcwa.rcwa sig:", inspect.signature(torcwa.rcwa.__init__), flush=True)
except Exception as exc:
    print("torcwa inspect error:", exc, flush=True)

try:
    import grcwa
    print("grcwa dir:", [x for x in dir(grcwa) if not x.startswith("_")], flush=True)
except Exception as exc:
    print("grcwa inspect error:", exc, flush=True)

print(f"Setup finished in {time.perf_counter() - t0:.2f}s", flush=True)
