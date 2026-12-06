"""Child-process side of metron.dualpack.gen.sandbox (run as a script with `python -I -B`; never imported by the gate).
Self-contained on purpose: it imports nothing from metron, and drops its own directory from sys.path before loading the
agent module, so the module cannot import generator code that sits next to this file."""
from __future__ import annotations

import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any

PREIMPORT = ("numpy", "scipy", "scipy.optimize", "scipy.integrate", "scipy.special", "scipy.linalg", "scipy.interpolate",
             "json", "math", "cmath", "itertools", "functools", "importlib.util", "pathlib", "collections", "dataclasses", "typing")
DENY_IMPORTS = ("socket", "_socket", "ssl", "_ssl", "subprocess", "_posixsubprocess", "multiprocessing", "_multiprocessing",
                "ctypes", "_ctypes", "urllib.request", "http.client", "http.server", "ftplib", "smtplib", "telnetlib", "poplib",
                "imaplib", "webbrowser", "pty", "winreg", "_winreg", "asyncio", "concurrent.futures.process", "requests")
DENY_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.fork", "os.forkpty",
               "os.kill", "os.killpg", "socket.", "urllib.Request", "ctypes.", "winreg.", "os.remove", "os.unlink", "os.rmdir",
               "os.rename", "os.replace", "os.chmod", "os.chown", "os.link", "os.symlink", "os.truncate", "os.putenv",
               "os.unsetenv", "shutil.rmtree", "shutil.move", "shutil.copy", "_winapi.", "msvcrt.")


def _worker(module_path: str, world: str) -> None:  # pragma: no cover - runs in the child interpreter
    import importlib
    import importlib.util
    sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != Path(__file__).resolve().parent]
    for m in PREIMPORT:
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001
            pass
    class _Denied:  # stands in for an already-imported denied module, so `import ctypes` cannot reach the cached one
        def __init__(self, name: str):
            self.__name = name

        def __getattr__(self, attr: str) -> Any:
            raise ImportError(f"sandbox: module {self.__name} denied")
    for name in list(sys.modules):
        if name in DENY_IMPORTS or name.split(".")[0] in DENY_IMPORTS:
            sys.modules[name] = _Denied(name)  # type: ignore[assignment]
    world_p, scratch = Path(world).resolve(), (Path(world) / "scratch").resolve()
    read_roots = [world_p] + [Path(p).resolve() for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}]
    blocked: list[str] = []

    def under(p: Any, roots: list[Path]) -> bool:
        try:
            rp = Path(os.fsdecode(p)).resolve()
        except Exception:  # noqa: BLE001
            return False
        return any(rp == r or r in rp.parents for r in roots)

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = (list(args) + [None, None, None])[:3]
            if isinstance(path, int):
                return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                      (mode is None and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC))
            if writing and not under(path, [scratch]):
                blocked.append(f"open-write {path}"); raise PermissionError(f"sandbox: write outside scratch: {path}")
            if not writing and not under(path, read_roots):
                blocked.append(f"open-read {path}"); raise PermissionError(f"sandbox: read outside world: {path}")
        elif event == "import":
            name = str(args[0]) if args else ""
            if name in DENY_IMPORTS or name.split(".")[0] in DENY_IMPORTS:
                blocked.append(f"import {name}"); raise ImportError(f"sandbox: import {name} denied")
        elif event in ("os.listdir", "os.scandir", "glob.glob") and args and args[0] is not None and not isinstance(args[0], int):
            if not under(args[0] if event != "glob.glob" else os.path.dirname(os.fsdecode(args[0])) or ".", read_roots + [scratch]):
                blocked.append(f"{event} {args[0]}"); raise PermissionError(f"sandbox: {event} outside world")
        elif event.startswith(DENY_EVENTS):
            blocked.append(event); raise PermissionError(f"sandbox: {event} denied")

    sys.addaudithook(hook)
    out = sys.stdout

    def send(obj: dict) -> None:
        obj["blocked"] = blocked[:]
        blocked.clear()
        out.write(json.dumps(obj, allow_nan=True, default=str) + "\n"); out.flush()

    try:
        spec = importlib.util.spec_from_file_location("_agent_module", module_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except BaseException as e:  # noqa: BLE001
        send({"ok": False, "error": f"{type(e).__name__}: {e}"}); return
    registry: dict[str, Any] = {}

    def enc(x: Any, top: bool = False) -> Any:
        if top and isinstance(x, dict):
            h = uuid.uuid4().hex[:12]; registry[h] = x
            return {"__ref__": h, "copy": enc(x)}
        if isinstance(x, dict):
            return {str(k): enc(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [enc(v) for v in x]
        if hasattr(x, "tolist"):
            return enc(x.tolist())
        if isinstance(x, complex):
            return {"__complex__": [x.real, x.imag]}
        if isinstance(x, float) and not math.isfinite(x):
            return x
        if isinstance(x, (str, int, float, bool)) or x is None:
            return x
        return str(x)

    def dec(x: Any) -> Any:
        if isinstance(x, dict):
            if "__handle__" in x:
                return registry[x["__handle__"]]
            if "__complex__" in x:
                return complex(*x["__complex__"])
            return {k: dec(v) for k, v in x.items()}
        if isinstance(x, list):
            return [dec(v) for v in x]
        return x

    names = [n for n in dir(mod) if not n.startswith("_")]
    callables = [n for n in names if callable(getattr(mod, n)) and not isinstance(getattr(mod, n), type) and getattr(getattr(mod, n), "__module__", None) == mod.__name__]
    consts = {}
    for n in names:
        v = getattr(mod, n)
        if n.isupper() and not callable(v):
            try:
                json.dumps(enc(v), allow_nan=True); consts[n] = enc(v)
            except Exception:  # noqa: BLE001
                pass
    send({"ok": True, "callables": callables, "constants": consts})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req["fn"] not in callables:
                raise AttributeError(f"no callable {req['fn']!r}")
            val = getattr(mod, req["fn"])(*dec(req["args"]), **dec(req["kwargs"]))
            send({"ok": True, "value": enc(val, top=True)})
        except BaseException as e:  # noqa: BLE001
            send({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) == 3:
        _worker(sys.argv[1], sys.argv[2])
