"""v4.2 sandbox for agent-written modules (generator side; never imported by solver code).

Before v4.2 the publication gate exec'd an agent module inside the gate's own process (`gate.load_module`), so a module
could read or write anything the gate could. Here the module runs in a separate interpreter:

  * a throw-away world: <tmp>/world/public (a copy of commons) + <tmp>/world/private/proposals/modules/<module>.py, so
    the module finds commons the way it was written to (walking up from its own file) and nothing else of the repo;
  * `python -I` (no user site, no PYTHON* env), a scrubbed environment, cwd = <tmp>/world/scratch;
  * a PEP 578 audit hook installed after numpy/scipy are imported and before the module is: no subprocess / os.system /
    exec / spawn, no sockets, no ctypes calls, no deletes/renames/chmod/env writes; `open` for writing only inside
    scratch; `open` for reading only inside the world and the Python installation; newly imported module names are
    checked against a deny list (network, processes, ctypes, registry);
  * every call has a timeout; on timeout the worker is killed and the call raises.

The parent sees a `SandboxedModule` proxy with the module's interface (callables + JSON-safe constants such as PARAMS,
BOUND, CERTIFICATE). Objects a module function returns are kept in the worker and travel as handles (`TaskRef`, a dict
copy that remembers its handle), so a task dict round-trips unchanged to later calls. Values cross the boundary as JSON.
Limits (recorded, not hidden): no memory cap on Windows; the audit hook is the CPython in-process mechanism, which is
defence in depth on top of the G1 static check, not an OS sandbox.
"""
from __future__ import annotations

import collections
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any



# ------------------------------------------------------------------ parent side ------------------------------------------------------------------
class SandboxError(RuntimeError):
    """An exception raised inside the sandboxed module (type and message are carried over)."""


class TaskRef(dict):
    """A JSON copy of an object that stays alive in the worker; passing it back sends the handle, not the copy."""
    _sbx_handle: str = ""


def _jsonable(x: Any) -> Any:
    if isinstance(x, TaskRef):
        return {"__handle__": x._sbx_handle}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return _jsonable(x.tolist())
    if isinstance(x, complex):
        return {"__complex__": [x.real, x.imag]}
    return x


def _revive(x: Any) -> Any:
    if isinstance(x, dict):
        if "__ref__" in x:
            r = TaskRef(_revive(x["copy"]) if isinstance(x["copy"], dict) else {})
            r._sbx_handle = x["__ref__"]
            return r
        if "__complex__" in x:
            return complex(*x["__complex__"])
        return {k: _revive(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_revive(v) for v in x]
    return x


class SandboxedModule:
    """Proxy to an agent module running in an isolated worker process. Use as a context manager or call close()."""

    def __init__(self, module_path: str | Path, commons_dir: str | Path, *, timeout_s: float = 120.0, keep_world: bool = False):
        self.module_path, self.commons_dir = Path(module_path).resolve(), Path(commons_dir).resolve()
        self.timeout_s, self.keep_world = timeout_s, keep_world
        self.tmp = Path(tempfile.mkdtemp(prefix="metron_sbx_"))
        world = self.tmp / "world"
        shutil.copytree(self.commons_dir, world / "public", ignore=shutil.ignore_patterns("__pycache__"))
        mod_dir = world / "private" / "proposals" / "modules"
        mod_dir.mkdir(parents=True)
        self.world_module = mod_dir / self.module_path.name
        shutil.copy(self.module_path, self.world_module)
        (world / "scratch").mkdir()
        self.world = world
        env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "TEMP": str(world / "scratch"), "TMP": str(world / "scratch")}
        for k in ("SYSTEMROOT", "SystemRoot", "WINDIR"):  # Windows needs these to start an interpreter; nothing else is passed
            if k in os.environ:
                env[k] = os.environ[k]
        worker = Path(__file__).resolve().parent / "_sandbox_worker.py"
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", str(worker), str(self.world_module), str(world)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(world / "scratch"),
                                     env=env, text=True, encoding="utf-8", bufsize=1)
        # one reader thread per worker (a queue of stdout lines) and one stderr drain: a worker that writes much to stderr
        # (numpy warnings) must never block on a full pipe, and a long session must not accumulate threads (v4.4 fix)
        self._lines: queue.Queue = queue.Queue()
        self._err: collections.deque = collections.deque(maxlen=200)
        threading.Thread(target=self._pump, args=(self.proc.stdout, self._lines.put), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc.stderr, self._err.append), daemon=True).start()
        hello = self._recv()
        if not hello.get("ok"):
            self.close()
            raise SandboxError(f"module failed to load in sandbox: {hello.get('error')}")
        self._callables: set[str] = set(hello["callables"])
        self._consts: dict[str, Any] = hello["constants"]
        self.blocked: list[str] = []

    # --- plumbing ---
    @staticmethod
    def _pump(stream: Any, sink: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                sink(line)
        except (OSError, ValueError):
            pass
        sink("") if sink.__name__ == "put" else None

    def _recv(self) -> dict:
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty:
            self.proc.kill()
            raise TimeoutError(f"sandboxed call exceeded {self.timeout_s:.0f} s") from None
        if not line:
            raise SandboxError(f"sandbox worker exited: {''.join(self._err)[-2000:]}")
        return json.loads(line)

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self.proc.poll() is not None:
            raise SandboxError("sandbox worker is not running")
        self.proc.stdin.write(json.dumps({"fn": name, "args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)}, allow_nan=True) + "\n")  # type: ignore[union-attr]
        self.proc.stdin.flush()  # type: ignore[union-attr]
        res = self._recv()
        self.blocked += res.get("blocked", [])
        if not res.get("ok"):
            raise SandboxError(res.get("error", "unknown error"))
        return _revive(res["value"])

    # --- module interface ---
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._consts:
            return self._consts[name]
        if name in self._callables:
            return lambda *a, **k: self._call(name, *a, **k)
        raise AttributeError(name)

    def __dir__(self) -> list[str]:
        return sorted(self._callables | set(self._consts))

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()  # type: ignore[union-attr]
                self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        finally:
            for s in (self.proc.stdout, self.proc.stderr):
                try:
                    s.close()  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001
                    pass
            if not self.keep_world:
                shutil.rmtree(self.tmp, ignore_errors=True)

    def __enter__(self) -> "SandboxedModule":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
