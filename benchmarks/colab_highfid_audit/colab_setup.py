"""Install remaining lightweight jax_md deps and verify official DifFlexMM import."""

import subprocess
import sys
import traceback

subprocess.run("pip install -q --no-deps ml-collections flax optax absl-py contextlib2", shell=True, check=True)

sys.path.insert(0, "/content/audit_work/DifFlexMM")
try:
    import jax
    jax.config.update("jax_enable_x64", True)
    from problems.quads_focusing import ForwardProblem  # noqa: F401
    print("SUCCESS: Official DifFlexMM ForwardProblem imported cleanly!", flush=True)
except Exception:
    traceback.print_exc()
