"""Hermetic, privilege-stripped, timeout-bounded persistent subprocess runner for AI-forged tools.

Security & Speed Architecture (v0.4):
- Never executes untrusted AI-forged Python code inside the Harness/MCP server process.
- Runs each worker inside a private empty scratch `cwd` with a scrubbed environment
  (no `PYTHONPATH`, single-threaded BLAS/OpenMP, isolated `TMPDIR`).
- Strips Metron package paths from `sys.path`, installs a `sys.meta_path` import blocker
  at index 0, installs a permanent `sys.addaudithook` blocking `metron.*` imports,
  sensitive journal/store access, writes/modifications outside the worker scratch dir,
  subprocess execution, and network sockets, and applies safe `resource.setrlimit` caps.
- Keys reusable workers strictly on `(tool_digest, callable_name, grad_callable_name)`
  communicating via newline-delimited JSON over stdin/stdout pipes (<2ms steady-state IPC).
- Enforces strict per-call wall-clock timeout; hung or crashed workers are killed and purged.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


_DEFAULT_FSIZE_LIMIT_BYTES = 16 * 1024 * 1024  # 16 MB


_WORKER_DRIVER = r'''
import ctypes  # Pre-import before installing audit hook (emits 1 benign dlopen(None); NumPy/SciPy emit 0 ctypes.* afterward)
import fcntl
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None


_WRITE_FLAGS = (
    getattr(os, "O_WRONLY", 0)
    | getattr(os, "O_RDWR", 0)
    | getattr(os, "O_CREAT", 0)
    | getattr(os, "O_TRUNC", 0)
    | getattr(os, "O_APPEND", 0)
)

_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)

_BLOCKED_EXEC_EVENTS = frozenset({
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.posix_spawnp",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "os.spawn",
    "pty.spawn",
    "os.kill",
    "os.killpg",
    "signal.pthread_kill",
    "os.chroot",
    "os.fchdir",
    "os.startfile",
    "webbrowser.open",
})

_BLOCKED_NET_EVENTS = frozenset({
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.sendmsg",
    "urllib.Request",
})

_SINGLE_MUTATION_EVENTS = frozenset({
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.utime",
    "shutil.rmtree",
    "shutil.chown",
    "shutil.make_archive",
})

_DUAL_MUTATION_EVENTS = frozenset({
    "os.rename",
    "os.replace",
    "shutil.move",
})

_BLOCKED_LINK_EVENTS = frozenset({
    "os.symlink",
    "os.link",
})

_COPY_EVENTS = frozenset({
    "shutil.copyfile",
    "shutil.copy",
    "shutil.copy2",
    "shutil.copytree",
    "shutil.copymode",
    "shutil.copystat",
})


class _MetronImportBlocker:
    """sys.meta_path finder denying any import of `metron`, `metron.*`, or `cffi`."""

    def find_spec(self, fullname, path=None, target=None):
        if (
            fullname == "metron"
            or fullname.startswith("metron.")
            or fullname == "cffi"
            or fullname.startswith("cffi.")
            or fullname == "_cffi_backend"
        ):
            raise ImportError(f"Blocked import in Metron tool sandbox: {fullname}")
        return None


def _is_within(path_str: str, base_dir: str, *, allow_equal: bool = False) -> bool:
    if allow_equal and path_str == base_dir:
        return True
    return path_str.startswith(base_dir + os.sep)


def _resolve_dir_fd(dir_fd: int) -> str | None:
    if hasattr(fcntl, "F_GETPATH"):
        try:
            raw = fcntl.fcntl(dir_fd, fcntl.F_GETPATH, b"\x00" * 1024)
            return os.path.realpath(os.fsdecode(raw.split(b"\x00", 1)[0]))
        except OSError:
            return None
    proc_fd = f"/proc/self/fd/{dir_fd}"
    if os.path.exists(proc_fd):
        try:
            return os.path.realpath(proc_fd)
        except OSError:
            return None
    return None


def _resolve_path_arg(path_arg, dir_fd=None) -> str | None:
    if path_arg is None or isinstance(path_arg, int):
        return None
    try:
        p = os.fsdecode(os.fspath(path_arg))
    except TypeError:
        return None
    if not p:
        return None
    if isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(p):
        base = _resolve_dir_fd(dir_fd)
        if base is None:
            raise PermissionError(
                "Blocked relative dir_fd filesystem access in Metron tool sandbox."
            )
        return os.path.realpath(os.path.join(base, p))
    return os.path.realpath(p)


def _is_sensitive_path(resolved: str, metron_pkg_dir: str) -> bool:
    lower = resolved.lower()
    if lower.endswith((".sqlite", ".sqlite-wal", ".sqlite-shm")):
        return True
    if "oracle_store" in lower or "metron_journal" in lower:
        return True
    if metron_pkg_dir and _is_within(resolved, metron_pkg_dir, allow_equal=True):
        return True
    return False


def _strip_metron_from_sys_path(metron_pkg_dir: str) -> None:
    metron_src_root = os.path.realpath(os.path.dirname(metron_pkg_dir)) if metron_pkg_dir else ""
    cleaned = []
    for entry in sys.path:
        if not entry:
            continue
        rp = os.path.realpath(entry)
        lower = rp.lower()
        is_site = ("site-packages" in lower) or ("dist-packages" in lower)
        if metron_pkg_dir and _is_within(rp, metron_pkg_dir, allow_equal=True):
            continue
        if not is_site:
            if metron_src_root and rp == metron_src_root:
                continue
            if os.path.isdir(os.path.join(rp, "metron")):
                continue
        cleaned.append(entry)
    sys.path[:] = cleaned
    for mod_name in list(sys.modules):
        if mod_name == "metron" or mod_name.startswith("metron."):
            del sys.modules[mod_name]


def _apply_rlimits(cpu_limit_sec: int, fsize_limit_bytes: int) -> None:
    if resource is None:
        return
    for lim_name, desired in (
        ("RLIMIT_CPU", cpu_limit_sec),
        ("RLIMIT_FSIZE", fsize_limit_bytes),
    ):
        lim_const = getattr(resource, lim_name, None)
        if lim_const is None or desired <= 0:
            continue
        try:
            soft, hard = resource.getrlimit(lim_const)
            if hard == resource.RLIM_INFINITY:
                target_soft = desired
                target_hard = desired
            else:
                target_soft = min(desired, hard)
                target_hard = hard
            if soft != resource.RLIM_INFINITY:
                target_soft = min(target_soft, soft) if target_soft > hard else target_soft
            resource.setrlimit(lim_const, (target_soft, target_hard))
        except (ValueError, OSError):
            pass


def _install_audit_hook(
    allowed_entry: str,
    scratch_dir: str,
    metron_pkg_dir: str,
    allowed_list_roots: tuple[str, ...],
) -> None:
    def _audit_hook(event: str, args: tuple) -> None:
        if event == "import":
            if args and isinstance(args[0], str):
                mod = args[0]
                if (
                    mod == "metron"
                    or mod.startswith("metron.")
                    or mod == "cffi"
                    or mod.startswith("cffi.")
                    or mod == "_cffi_backend"
                ):
                    raise ImportError(f"Blocked import in Metron tool sandbox: {mod}")
            return

        if event.startswith("ctypes."):
            raise PermissionError(
                f"Blocked ctypes operation '{event}' in Metron tool sandbox."
            )

        if event in _BLOCKED_EXEC_EVENTS:
            raise PermissionError(
                f"Blocked process/signal operation '{event}' in Metron tool sandbox."
            )

        if event in _BLOCKED_LINK_EVENTS:
            raise PermissionError(
                f"Blocked link operation '{event}' in Metron tool sandbox."
            )

        if event in _BLOCKED_NET_EVENTS:
            raise PermissionError(
                f"Blocked network operation '{event}' in Metron tool sandbox."
            )

        if event == "sqlite3.connect":
            db_arg = args[0] if args else ""
            db_str = os.fsdecode(db_arg) if isinstance(db_arg, (str, bytes, os.PathLike)) else str(db_arg)
            if db_str != ":memory:":
                raise PermissionError(
                    f"Blocked sqlite3.connect('{db_str}') in Metron tool sandbox."
                )
            return

        if event == "os.chdir":
            if not args:
                return
            arg0 = args[0]
            if isinstance(arg0, int):
                resolved = _resolve_dir_fd(arg0)
                if resolved is None:
                    raise PermissionError("Blocked os.chdir(fd) in Metron tool sandbox.")
            else:
                resolved = _resolve_path_arg(arg0)
            if resolved != scratch_dir:
                raise PermissionError(
                    f"Blocked os.chdir outside worker scratch dir in Metron tool sandbox: {resolved}"
                )
            return

        if event in ("os.listdir", "os.scandir"):
            arg0 = args[0] if args else None
            if arg0 is None:
                resolved = os.path.realpath(os.getcwd())
            elif isinstance(arg0, int):
                resolved = _resolve_dir_fd(arg0)
                if resolved is None:
                    raise PermissionError(
                        f"Blocked directory enumeration '{event}' on unresolved fd."
                    )
            else:
                resolved = _resolve_path_arg(arg0)
            if resolved is None:
                return
            if _is_sensitive_path(resolved, metron_pkg_dir):
                raise PermissionError(
                    f"Blocked sensitive directory enumeration '{event}' in Metron tool sandbox: {resolved}"
                )
            if not any(_is_within(resolved, root, allow_equal=True) for root in allowed_list_roots):
                raise PermissionError(
                    f"Blocked directory enumeration '{event}' outside allowed roots: {resolved}"
                )
            return

        if event == "open":
            if not args:
                return
            path_arg = args[0]
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            resolved = _resolve_path_arg(path_arg)
            if resolved is None:
                return
            is_write = False
            if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
                is_write = True
            if isinstance(flags, int) and (flags & _WRITE_FLAGS):
                is_write = True

            # Block opening directories outside scratch_dir to prevent os.open(..., dir_fd=...) escapes.
            is_dir = bool(isinstance(flags, int) and _O_DIRECTORY and (flags & _O_DIRECTORY))
            if not is_dir:
                try:
                    is_dir = os.path.isdir(resolved)
                except OSError:
                    is_dir = False
            if is_dir and not _is_within(resolved, scratch_dir, allow_equal=True):
                raise PermissionError(
                    f"Blocked directory open outside worker scratch dir in Metron tool sandbox: {resolved}"
                )

            # Allow read-only access to the exact content-addressed materialized tool file.
            if not is_write and resolved == allowed_entry:
                return

            if _is_sensitive_path(resolved, metron_pkg_dir):
                raise PermissionError(
                    f"Blocked sensitive file access in Metron tool sandbox: {resolved}"
                )
            if is_write and not _is_within(resolved, scratch_dir, allow_equal=False):
                raise PermissionError(
                    f"Blocked write outside worker scratch dir in Metron tool sandbox: {resolved}"
                )
            return

        if event in _SINGLE_MUTATION_EVENTS:
            if not args:
                return
            dir_fd = None
            if event in ("os.remove", "os.unlink", "os.rmdir") and len(args) >= 2:
                dir_fd = args[1]
            elif event in ("os.mkdir", "os.chmod") and len(args) >= 3:
                dir_fd = args[2]
            elif event == "os.chown" and len(args) >= 4:
                dir_fd = args[3]
            resolved = _resolve_path_arg(args[0], dir_fd=dir_fd)
            if resolved is not None and not _is_within(resolved, scratch_dir, allow_equal=False):
                raise PermissionError(
                    f"Blocked filesystem mutation '{event}' outside scratch dir: {resolved}"
                )
            return

        if event in _DUAL_MUTATION_EVENTS:
            if len(args) < 2:
                return
            src_fd = args[2] if event in ("os.rename", "os.replace") and len(args) >= 3 else None
            dst_fd = args[3] if event in ("os.rename", "os.replace") and len(args) >= 4 else None
            src = _resolve_path_arg(args[0], dir_fd=src_fd)
            dst = _resolve_path_arg(args[1], dir_fd=dst_fd)
            for label, target in (("src", src), ("dst", dst)):
                if target is not None and not _is_within(target, scratch_dir, allow_equal=False):
                    raise PermissionError(
                        f"Blocked filesystem mutation '{event}' ({label}) outside scratch dir: {target}"
                    )
            return

        if event in _COPY_EVENTS:
            if len(args) < 2:
                return
            src = _resolve_path_arg(args[0])
            dst = _resolve_path_arg(args[1])
            if src is not None and src != allowed_entry and _is_sensitive_path(src, metron_pkg_dir):
                raise PermissionError(
                    f"Blocked sensitive file copy '{event}' in Metron tool sandbox: {src}"
                )
            if dst is not None and not _is_within(dst, scratch_dir, allow_equal=False):
                raise PermissionError(
                    f"Blocked '{event}' destination outside scratch dir: {dst}"
                )
            return

    sys.addaudithook(_audit_hook)


def main():
    ipc_out = sys.stdout
    # Redirect stray print() inside forged tools to stderr so JSON-lines IPC stays clean.
    sys.stdout = sys.stderr

    entry = Path(sys.argv[1]).resolve()
    fn_name = sys.argv[2]
    grad_name = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "__NONE__" else None
    scratch_dir = os.path.realpath(sys.argv[4]) if len(sys.argv) > 4 else os.path.realpath(os.getcwd())
    metron_pkg_dir = os.path.realpath(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else ""
    cpu_limit_sec = int(sys.argv[6]) if len(sys.argv) > 6 else 40
    fsize_limit_bytes = int(sys.argv[7]) if len(sys.argv) > 7 else 16 * 1024 * 1024

    sys.dont_write_bytecode = True
    _strip_metron_from_sys_path(metron_pkg_dir)
    allowed_list_roots_list = [scratch_dir]
    for sp_entry in sys.path:
        if not sp_entry:
            continue
        sp_real = os.path.realpath(sp_entry)
        if not sp_real:
            continue
        if metron_pkg_dir and _is_within(sp_real, metron_pkg_dir, allow_equal=True):
            continue
        if sp_real not in allowed_list_roots_list:
            allowed_list_roots_list.append(sp_real)
    _apply_rlimits(cpu_limit_sec, fsize_limit_bytes)
    sys.meta_path.insert(0, _MetronImportBlocker())
    _install_audit_hook(
        os.path.realpath(str(entry)),
        scratch_dir,
        metron_pkg_dir,
        tuple(allowed_list_roots_list),
    )

    try:
        spec = importlib.util.spec_from_file_location("metron_sandbox_tool", str(entry))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load tool module from {entry}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            raise AttributeError(f"Callable '{fn_name}' not found in {entry}")

        grad_fn = None
        if grad_name:
            grad_fn = getattr(mod, grad_name, None)
            if not callable(grad_fn):
                raise AttributeError(f"Gradient callable '{grad_name}' not found in {entry}")
        elif hasattr(mod, f"{fn_name}_grad") and callable(getattr(mod, f"{fn_name}_grad")):
            grad_fn = getattr(mod, f"{fn_name}_grad")
    except Exception as exc:
        ipc_out.write(
            json.dumps(
                {
                    "ready": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            + "\n"
        )
        ipc_out.flush()
        return

    ipc_out.write(json.dumps({"ready": True, "has_grad": grad_fn is not None}) + "\n")
    ipc_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            mode = req.get("mode", "call")
            payload = req["payload"]
            objectives = req.get("objectives", {})
            if mode == "grad":
                if grad_fn is None:
                    raise AttributeError("Tool does not expose a gradient callable.")
                res = grad_fn(payload, objectives)
                if hasattr(res, "tolist"):
                    res = res.tolist()
            else:
                res = fn(payload, objectives)
                if isinstance(res, dict):
                    res = {
                        k: (v.tolist() if hasattr(v, "tolist") else v)
                        for k, v in res.items()
                    }
            ipc_out.write(json.dumps({"ok": True, "result": res}) + "\n")
            ipc_out.flush()
        except Exception as exc:
            ipc_out.write(
                json.dumps(
                    {
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                + "\n"
            )
            ipc_out.flush()


if __name__ == "__main__":
    main()
'''

# Backward-compatible alias
_WORKER_BOOTSTRAP = _WORKER_DRIVER


def _metron_package_dir() -> Path:
    """Return the resolved `metron` package directory (`.../src/metron`)."""
    return Path(__file__).resolve().parent.parent


def _scrubbed_worker_env(scratch_dir: Path) -> dict[str, str]:
    """Build a minimal scrubbed environment without `PYTHONPATH`."""
    env: dict[str, str] = {}
    for key in ("PATH", "HOME"):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    # Direct TMPDIR into the worker's private scratch directory so any temp files stay isolated.
    env["TMPDIR"] = str(scratch_dir)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


class ToolExecutionError(RuntimeError):
    """Raised when an AI-forged tool crashes, violates sandbox policy, times out, or returns invalid data."""


class SandboxedToolWorker:
    """Persistent privilege-stripped subprocess serving calls to one content-addressed tool file."""

    def __init__(
        self,
        entrypoint_path: Path,
        callable_name: str,
        grad_callable_name: str | None = None,
        startup_timeout_sec: float = 10.0,
        *,
        cpu_limit_sec: int | None = None,
        fsize_limit_bytes: int = _DEFAULT_FSIZE_LIMIT_BYTES,
    ) -> None:
        self.entrypoint_path = Path(entrypoint_path).resolve()
        self.callable_name = callable_name
        self.grad_callable_name = grad_callable_name
        self.has_grad = False
        self._startup_timeout_sec = float(startup_timeout_sec)
        self._cpu_limit_sec = (
            int(cpu_limit_sec)
            if cpu_limit_sec is not None
            else max(30, int(self._startup_timeout_sec * 4))
        )
        self._fsize_limit_bytes = int(fsize_limit_bytes)
        self._scratch_dir: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._start(self._startup_timeout_sec)

    @property
    def scratch_dir(self) -> Path | None:
        return self._scratch_dir

    def _start(self, timeout_sec: float) -> None:
        if not self.entrypoint_path.is_file():
            raise FileNotFoundError(f"Tool entrypoint not found: {self.entrypoint_path}")
        if self._scratch_dir is None or not self._scratch_dir.is_dir():
            self._scratch_dir = Path(tempfile.mkdtemp(prefix="metron_worker_")).resolve()

        cpu_limit = max(30, int(timeout_sec * 4), self._cpu_limit_sec)
        cmd = [
            sys.executable,
            "-u",
            "-c",
            _WORKER_DRIVER,
            str(self.entrypoint_path),
            self.callable_name,
            self.grad_callable_name or "__NONE__",
            str(self._scratch_dir),
            str(_metron_package_dir()),
            str(cpu_limit),
            str(self._fsize_limit_bytes),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(self._scratch_dir),
            env=_scrubbed_worker_env(self._scratch_dir),
        )
        line = self._readline_with_timeout(timeout_sec)
        msg = json.loads(line)
        if not msg.get("ready"):
            err_type = msg.get("error_type", "StartupError")
            err_msg = msg.get("error", str(msg))
            self.close()
            raise ToolExecutionError(f"{err_type}: {err_msg}")
        self.has_grad = bool(msg.get("has_grad", False))

    def _readline_with_timeout(self, timeout_sec: float) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + timeout_sec
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise ToolExecutionError(
                    f"AI-forged tool '{self.entrypoint_path.name}:{self.callable_name}' "
                    f"timed out after {timeout_sec:.2f}s."
                )
            rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
            if rlist:
                line = self._proc.stdout.readline()
                if not line:
                    err = ""
                    if self._proc.stderr is not None:
                        err = self._proc.stderr.read()
                    self.close()
                    raise ToolExecutionError(
                        f"AI-forged tool worker terminated unexpectedly. stderr={err.strip()}"
                    )
                return line

    def call(
        self,
        payload: dict[str, Any],
        objectives: dict[str, Any],
        *,
        mode: str = "call",
        timeout_sec: float = 10.0,
    ) -> Any:
        if self._proc is None or self._proc.poll() is not None:
            self._start(timeout_sec)
        assert self._proc is not None and self._proc.stdin is not None
        req = json.dumps({"mode": mode, "payload": payload, "objectives": objectives})
        try:
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            self.close()
            raise ToolExecutionError(f"Tool worker pipe broken: {exc}") from exc

        line = self._readline_with_timeout(timeout_sec)
        resp = json.loads(line)
        if not resp.get("ok"):
            raise ToolExecutionError(
                f"{resp.get('error_type', 'Error')}: {resp.get('error', 'unknown error')}"
            )
        return resp["result"]

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            finally:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None
        if self._scratch_dir is not None:
            try:
                shutil.rmtree(self._scratch_dir, ignore_errors=True)
            except Exception:
                pass
            self._scratch_dir = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass


class ToolWorkerPool:
    """Reuses sandboxed worker subprocesses keyed strictly on (tool_digest, callable, grad_callable)."""

    def __init__(self) -> None:
        self._workers: dict[tuple[str, str, str | None], SandboxedToolWorker] = {}

    def get_worker(
        self,
        module_path: Path,
        callable_name: str,
        grad_callable_name: str | None = None,
        tool_digest: str | None = None,
        *,
        timeout_sec: float = 10.0,
    ) -> SandboxedToolWorker:
        resolved = Path(module_path).resolve()
        key_id = tool_digest if tool_digest is not None else str(resolved)
        key = (key_id, callable_name, grad_callable_name)
        worker = self._workers.get(key)
        if (
            worker is None
            or worker._proc is None
            or worker._proc.poll() is not None
            or worker.entrypoint_path != resolved
        ):
            if worker is not None:
                worker.close()
            worker = SandboxedToolWorker(
                resolved,
                callable_name,
                grad_callable_name,
                startup_timeout_sec=max(10.0, float(timeout_sec)),
                cpu_limit_sec=max(30, int(float(timeout_sec) * 4)),
            )
            self._workers[key] = worker
        return worker

    def close_all(self) -> None:
        for w in self._workers.values():
            w.close()
        self._workers.clear()
