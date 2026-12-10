"""Direction 2 of Metron v5.2: Unobtrusive Workspace Scratch I/O Probe & Persistent Conformal Calibration.

Provides two production-ready live runtime probes for inner-loop workspaces:
  1. `install_scratch_io_probe` + `merge_probe_env`: installs a zero-dependency stdlib
     `sitecustomize.py` profiler hook that unobtrusively records real public `scratch/*.py`
     function call arguments & return values to `.metron_tool_io.jsonl` (matching
     `metron.actor.tool_synthesis.record_tool_io` and `extract_function_replay_probes`).
  2. `ConformalCalibrationState` + `PersistentConformalCalibrator`: persists cross-episode
     `(LF, HF)` residual calibration pairs atomically on disk, hydrates `HarborFidelityRouter`
     warm across generations/subprocesses, syncs updates from child MCP processes, and exports
     clean `--conformal-state-json` snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from metron.verifier.fidelity_router import (
    HarborFidelityRouter,
    extract_report_margin,
    extract_report_score,
)

IO_TRACE_FILENAME = ".metron_tool_io.jsonl"
DEFAULT_PROBE_SUBDIR = ".metron_probe"

__all__ = [
    "ConformalCalibrationState",
    "DEFAULT_PROBE_SUBDIR",
    "IO_TRACE_FILENAME",
    "PersistentConformalCalibrator",
    "install_scratch_io_probe",
    "merge_probe_env",
]


_SITECUSTOMIZE_TEMPLATE = '''"""Metron v5.2 unobtrusive workspace scratch I/O probe (stdlib-only, fail-silent)."""

from __future__ import annotations

import atexit
import json
import math
import os
import sys

_DEFAULT_TRACE_PATH = __DEFAULT_TRACE_PATH__
_DEFAULT_SCRATCH_ROOT = __DEFAULT_SCRATCH_ROOT__
_DEFAULT_MAX_RECORDS = __DEFAULT_MAX_RECORDS__
_DEFAULT_MAX_PAYLOAD_BYTES = __DEFAULT_MAX_PAYLOAD_BYTES__


def _parse_int_env(name: str, default: int, floor: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return max(floor, default)
    try:
        return max(floor, int(raw))
    except Exception:
        return max(floor, default)


_TRACE_PATH = os.environ.get("METRON_IO_TRACE_PATH") or _DEFAULT_TRACE_PATH
_RAW_SCRATCH_ROOT = os.environ.get("METRON_IO_SCRATCH_ROOT") or _DEFAULT_SCRATCH_ROOT
try:
    _SCRATCH_ROOT = os.path.realpath(_RAW_SCRATCH_ROOT) if _RAW_SCRATCH_ROOT else ""
except Exception:
    _SCRATCH_ROOT = ""
try:
    _INIT_CWD = os.getcwd()
except Exception:
    _INIT_CWD = ""

_MAX_RECORDS = _parse_int_env("METRON_IO_MAX_RECORDS", _DEFAULT_MAX_RECORDS, 0)
_MAX_PAYLOAD_BYTES = _parse_int_env("METRON_IO_MAX_PAYLOAD_BYTES", _DEFAULT_MAX_PAYLOAD_BYTES, 128)
_FILE_CACHE: dict[str, tuple[bool, str]] = {}
_PENDING: dict[int, tuple[str, str, list, dict]] = {}
_RECORDS_WRITTEN = 0


def _match_scratch_file(filename: str) -> tuple[bool, str]:
    cached = _FILE_CACHE.get(filename)
    if cached is not None:
        return cached
    res = (False, "")
    try:
        if filename and filename[0] != "<" and filename.endswith(".py"):
            cand = filename
            if not os.path.isabs(cand) and not os.path.exists(cand) and _INIT_CWD:
                alt = os.path.join(_INIT_CWD, cand)
                if os.path.exists(alt):
                    cand = alt
            real_f = os.path.realpath(cand)
            if _SCRATCH_ROOT and real_f.startswith(_SCRATCH_ROOT + os.sep):
                rel = os.path.relpath(real_f, _SCRATCH_ROOT).replace(os.sep, "/")
                res = (True, "scratch/" + rel)
            elif (
                os.path.basename(os.path.dirname(real_f)) == "scratch"
                and "site-packages" not in real_f
                and "dist-packages" not in real_f
            ):
                res = (True, "scratch/" + os.path.basename(real_f))
    except Exception:
        res = (False, "")
    _FILE_CACHE[filename] = res
    return res


def _to_json_safe(val, depth: int = 0):
    try:
        if val is None or isinstance(val, (bool, int)):
            return val
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        if isinstance(val, str):
            return val if len(val) <= 1024 else val[:1024]
        if isinstance(val, os.PathLike):
            s = str(os.fspath(val))
            return s if len(s) <= 1024 else s[:1024]
        if isinstance(val, (bytes, bytearray)):
            return val[:256].decode("utf-8", errors="replace")
        if isinstance(val, complex):
            r = val.real if math.isfinite(val.real) else None
            im = val.imag if math.isfinite(val.imag) else None
            return {"real": r, "imag": im}
        if not isinstance(val, (dict, list, tuple, set, frozenset)):
            item_fn = getattr(val, "item", None)
            ndim = getattr(val, "ndim", None)
            if callable(item_fn) and (ndim is None or ndim == 0):
                try:
                    scalar = item_fn()
                    if scalar is not val:
                        return _to_json_safe(scalar, depth + 1)
                except Exception:
                    pass
            tolist_fn = getattr(val, "tolist", None)
            shape = getattr(val, "shape", None)
            if callable(tolist_fn) and shape is not None:
                size = getattr(val, "size", None)
                if isinstance(size, int) and size <= 256:
                    try:
                        return _to_json_safe(tolist_fn(), depth + 1)
                    except Exception:
                        pass
                try:
                    return {"__ndarray_shape__": [int(d) for d in shape][:8]}
                except Exception:
                    return "<ndarray>"
        if depth >= 4:
            return repr(val)[:128]
        if isinstance(val, (list, tuple)):
            return [_to_json_safe(x, depth + 1) for x in val[:64]]
        if isinstance(val, dict):
            out = {}
            for i, (k, v) in enumerate(val.items()):
                if i >= 64:
                    break
                out[str(k)[:128]] = _to_json_safe(v, depth + 1)
            return out
        if isinstance(val, (set, frozenset)):
            out = []
            for i, x in enumerate(val):
                if i >= 64:
                    break
                out.append(_to_json_safe(x, depth + 1))
            return out
        return repr(val)[:128]
    except Exception:
        return "<unserializable>"


def _append_record(rec: dict) -> bool:
    try:
        line = json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        raw = (line + "\\n").encode("utf-8")
        if len(raw) > _MAX_PAYLOAD_BYTES:
            compact = dict(rec)
            compact["result"] = "<truncated>"
            line = json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            raw = (line + "\\n").encode("utf-8")
            if len(raw) > _MAX_PAYLOAD_BYTES:
                return False
        parent = os.path.dirname(_TRACE_PATH)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        fd = os.open(_TRACE_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            view = memoryview(raw)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    break
                view = view[written:]
        finally:
            os.close(fd)
        return True
    except Exception:
        return False


def _profile(frame, event, arg) -> None:
    global _RECORDS_WRITTEN
    try:
        if event == "return":
            if not _PENDING:
                return
            entry = _PENDING.pop(id(frame), None)
            if entry is None:
                return
            rel_path, fn_name, args_list, kw_dict = entry
            rec = {
                "file": rel_path,
                "func": fn_name,
                "args": args_list,
                "kwargs": kw_dict,
                "result": _to_json_safe(arg),
                "ok": True,
            }
            if _append_record(rec):
                _RECORDS_WRITTEN += 1
                if _RECORDS_WRITTEN >= _MAX_RECORDS:
                    _PENDING.clear()
                    sys.setprofile(None)
            return

        if event != "call":
            return
        if _RECORDS_WRITTEN >= _MAX_RECORDS:
            sys.setprofile(None)
            return
        code = frame.f_code
        func_name = code.co_name
        if not func_name or func_name[0] == "_" or func_name[0] == "<" or func_name == "self_test":
            return
        matched, rel_path = _match_scratch_file(code.co_filename)
        if not matched or len(_PENDING) >= 256:
            return
        loc = frame.f_locals
        varnames = code.co_varnames
        n_pos = code.co_argcount
        args_list = [_to_json_safe(loc.get(name)) for name in varnames[:n_pos]]
        n_kw = code.co_kwonlyargcount
        kw_dict = {}
        if n_kw > 0:
            for name in varnames[n_pos : n_pos + n_kw]:
                if name in loc:
                    kw_dict[name] = _to_json_safe(loc[name])
        idx = n_pos + n_kw
        if (code.co_flags & 0x04) and idx < len(varnames):
            extra = loc.get(varnames[idx])
            if isinstance(extra, tuple):
                args_list.extend(_to_json_safe(x) for x in extra[:32])
            idx += 1
        if (code.co_flags & 0x08) and idx < len(varnames):
            extra_kw = loc.get(varnames[idx])
            if isinstance(extra_kw, dict):
                for k, v in list(extra_kw.items())[:32]:
                    kw_dict[str(k)[:128]] = _to_json_safe(v)
        _PENDING[id(frame)] = (rel_path, func_name, args_list, kw_dict)
    except Exception:
        pass


def _disable() -> None:
    try:
        if sys.getprofile() is _profile:
            sys.setprofile(None)
        _PENDING.clear()
    except Exception:
        pass


try:
    if (
        os.environ.get("METRON_IO_PROBE_DISABLE") != "1"
        and _MAX_RECORDS > 0
        and _TRACE_PATH
        and sys.getprofile() is None
    ):
        sys.setprofile(_profile)
        atexit.register(_disable)
except Exception:
    pass
'''


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _split_pythonpath(value: str) -> list[str]:
    return [part for part in value.split(os.pathsep) if part]


def install_scratch_io_probe(
    work_dir: Path | str,
    *,
    probe_subdir: str = DEFAULT_PROBE_SUBDIR,
    max_records_per_proc: int = 64,
    max_payload_bytes: int = 4096,
) -> dict[str, str]:
    """Install a stdlib-only `sitecustomize.py` scratch I/O probe and return its env overlay."""
    work_abs = Path(os.path.abspath(work_dir))
    work_resolved = Path(work_dir).resolve()
    probe_dir = work_resolved / probe_subdir
    trace_path = work_abs / IO_TRACE_FILENAME
    scratch_root = (work_abs / "scratch").resolve()

    max_rec = max(1, int(max_records_per_proc))
    max_bytes = max(128, int(max_payload_bytes))

    script = (
        _SITECUSTOMIZE_TEMPLATE
        .replace("__DEFAULT_TRACE_PATH__", repr(str(trace_path)))
        .replace("__DEFAULT_SCRATCH_ROOT__", repr(str(scratch_root)))
        .replace("__DEFAULT_MAX_RECORDS__", str(max_rec))
        .replace("__DEFAULT_MAX_PAYLOAD_BYTES__", str(max_bytes))
    )
    _atomic_write_text(probe_dir / "sitecustomize.py", script)

    existing_pp = os.environ.get("PYTHONPATH", "").strip()
    pp_parts = [str(probe_dir)]
    if existing_pp:
        for part in _split_pythonpath(existing_pp):
            if part not in pp_parts:
                pp_parts.append(part)

    return {
        "PYTHONPATH": os.pathsep.join(pp_parts),
        "METRON_IO_TRACE_PATH": str(trace_path),
        "METRON_IO_SCRATCH_ROOT": str(scratch_root),
    }


def merge_probe_env(
    base_env: Mapping[str, str],
    probe_env: Mapping[str, str],
) -> dict[str, str]:
    """Overlay `probe_env` onto `base_env`, prepending `probe_env['PYTHONPATH']` cleanly."""
    merged = {str(k): str(v) for k, v in base_env.items()}
    for k, v in probe_env.items():
        if k == "PYTHONPATH":
            continue
        merged[str(k)] = str(v)

    probe_pp = str(probe_env.get("PYTHONPATH", "")).strip()
    base_pp = str(base_env.get("PYTHONPATH", "")).strip()
    if probe_pp or base_pp:
        ordered: list[str] = []
        for entry in (*_split_pythonpath(probe_pp), *_split_pythonpath(base_pp)):
            if entry not in ordered:
                ordered.append(entry)
        merged["PYTHONPATH"] = os.pathsep.join(ordered)
    return merged


def _safe_slug(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(name).strip())
    return cleaned.strip("_") or "global"


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if hasattr(val, "item") and callable(val.item):
        try:
            val = val.item()
        except Exception:
            pass
    if isinstance(val, (int, float)):
        vf = float(val)
        if math.isfinite(vf):
            return vf
    return None


def _conformal_quantile(errors: Sequence[float], alpha: float) -> float:
    if not errors:
        return 0.0
    ordered = sorted(max(0.0, float(v)) for v in errors)
    n = len(ordered)
    a = min(max(float(alpha), 1e-3), 0.5)
    rank = int(math.ceil((n + 1) * (1.0 - a)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(ordered[idx])


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _coerce_record(
    raw: Any,
    *,
    default_domain: str = "",
) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    if isinstance(raw.get("lf_report"), Mapping) and isinstance(raw.get("hf_report"), Mapping):
        lf_s = extract_report_score(raw["lf_report"])
        hf_s = extract_report_score(raw["hf_report"])
        lf_m = extract_report_margin(raw["lf_report"])
        hf_m = extract_report_margin(raw["hf_report"])
    else:
        lf_s = _finite_float(raw.get("lf_score"))
        hf_s = _finite_float(raw.get("hf_score"))
        lf_m = _finite_float(raw.get("lf_margin"))
        hf_m = _finite_float(raw.get("hf_margin"))
    if lf_s is None or hf_s is None or lf_m is None or hf_m is None:
        return None
    return {
        "lf_score": round(float(lf_s), 9),
        "hf_score": round(float(hf_s), 9),
        "lf_margin": round(float(lf_m), 9),
        "hf_margin": round(float(hf_m), 9),
        "domain_id": str(raw.get("domain_id") or default_domain),
        "task_id": str(raw.get("task_id") or ""),
    }


def _record_dedup_key(rec: Mapping[str, Any]) -> tuple[str, float, float, float, float]:
    return (
        str(rec.get("task_id", "")),
        round(float(rec["lf_score"]), 9),
        round(float(rec["hf_score"]), 9),
        round(float(rec["lf_margin"]), 9),
        round(float(rec["hf_margin"]), 9),
    )


@dataclass
class ConformalCalibrationState:
    """Serializable persistent cross-episode `(LF, HF)` conformal calibration observations."""

    domain_id: str = ""
    records: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = 1
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "domain_id": str(self.domain_id),
            "updated_at": float(self.updated_at),
            "records": [dict(r) for r in self.records],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_domain: str = "") -> ConformalCalibrationState:
        dom = str(data.get("domain_id") or default_domain)
        raw_recs = data.get("records")
        cleaned: list[dict[str, Any]] = []
        if isinstance(raw_recs, list):
            for item in raw_recs:
                norm = _coerce_record(item, default_domain=dom)
                if norm is not None:
                    cleaned.append(norm)
        updated = _finite_float(data.get("updated_at"))
        version = int(data.get("schema_version", 1)) if isinstance(data.get("schema_version"), int) else 1
        return cls(
            domain_id=dom,
            records=cleaned,
            schema_version=version,
            updated_at=updated if updated is not None else 0.0,
        )


class PersistentConformalCalibrator:
    """Disk-backed cross-episode `(LF, HF)` conformal calibration store and router hydrator."""

    def __init__(
        self,
        state_dir: Path | str,
        *,
        domain_id: str = "",
        max_records: int = 512,
        alpha: float = 0.10,
    ) -> None:
        base = Path(state_dir)
        self.domain_id = str(domain_id)
        self.max_records = max(1, int(max_records))
        self.alpha = min(max(float(alpha), 1e-3), 0.5)
        if base.suffix.lower() == ".json":
            self.path = base
        else:
            self.path = base / f"conformal_calibration_{_safe_slug(self.domain_id)}.json"
        self.state = self.load()

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self.state.records)

    def load(self) -> ConformalCalibrationState:
        if not self.path.is_file():
            return ConformalCalibrationState(domain_id=self.domain_id)
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return ConformalCalibrationState(domain_id=self.domain_id)
        if isinstance(raw, Mapping):
            st = ConformalCalibrationState.from_dict(raw, default_domain=self.domain_id)
        elif isinstance(raw, list):
            st = ConformalCalibrationState.from_dict({"records": raw}, default_domain=self.domain_id)
        else:
            st = ConformalCalibrationState(domain_id=self.domain_id)
        if len(st.records) > self.max_records:
            st.records = st.records[-self.max_records:]
        return st

    def save(self) -> Path:
        _atomic_write_json(self.path, self.state.to_dict())
        return self.path

    def record_pair(
        self,
        lf_report: Mapping[str, Any],
        hf_report: Mapping[str, Any],
        *,
        domain_id: str = "",
        task_id: str = "",
    ) -> dict[str, Any] | None:
        """Extract finite `(primary_score, min_margin)` pair, append capped at `max_records`, save atomically."""
        lf_score = extract_report_score(lf_report)
        hf_score = extract_report_score(hf_report)
        lf_margin = extract_report_margin(lf_report)
        hf_margin = extract_report_margin(hf_report)
        if lf_score is None or hf_score is None or lf_margin is None or hf_margin is None:
            return None
        rec: dict[str, Any] = {
            "lf_score": round(float(lf_score), 9),
            "hf_score": round(float(hf_score), 9),
            "lf_margin": round(float(lf_margin), 9),
            "hf_margin": round(float(hf_margin), 9),
            "domain_id": str(domain_id or self.domain_id),
            "task_id": str(task_id),
        }
        self.state.records.append(rec)
        if len(self.state.records) > self.max_records:
            self.state.records = self.state.records[-self.max_records:]
        self.state.updated_at = time.time()
        self.save()
        return dict(rec)

    def hydrate_router(
        self,
        router: HarborFidelityRouter,
        *,
        domain_id: str | None = None,
    ) -> int:
        """Warm-start `HarborFidelityRouter` with persisted `(LF, HF)` calibration pairs."""
        target_domain = str(domain_id) if domain_id is not None else ""
        recs = [
            r for r in self.state.records
            if not target_domain or str(r.get("domain_id", "")) == target_domain
        ]
        if not recs:
            return 0

        has_observe_hf = callable(getattr(router, "observe_hf_calibration", None))
        has_observe_pair = callable(getattr(router, "observe_pair", None))
        existing_cids = {
            str(getattr(s, "candidate_id", ""))
            for s in getattr(router, "samples", ())
        }

        applied = 0
        seen_occ: dict[tuple[str, float, float, float, float], int] = {}
        for rec in recs:
            key = _record_dedup_key(rec)
            occ = seen_occ.get(key, 0)
            seen_occ[key] = occ + 1
            digest = hashlib.sha256(f"{key!r}:{occ}".encode("utf-8")).hexdigest()[:12]
            cid = f"cal_persist_{digest}"
            if cid in existing_cids:
                continue

            lf_rep = {
                "passed": float(rec["lf_margin"]) >= 0.0,
                "primary_score": float(rec["lf_score"]),
                "min_margin": float(rec["lf_margin"]),
            }
            hf_rep = {
                "passed": float(rec["hf_margin"]) >= 0.0,
                "primary_score": float(rec["hf_score"]),
                "min_margin": float(rec["hf_margin"]),
            }
            if has_observe_hf:
                router.observe_hf_calibration(lf_rep, hf_rep)  # type: ignore[attr-defined]
                applied += 1
            elif has_observe_pair:
                router.observe_pair({}, lf_rep, hf_rep, candidate_id=cid, refit=False)
                existing_cids.add(cid)
                applied += 1

        if applied > 0 and not has_observe_hf and callable(getattr(router, "refit", None)):
            router.refit()
        return applied

    def sync_from_file(self, path: Path | str) -> int:
        """Merge newly recorded pairs from a child subprocess file, deduplicating cleanly."""
        src = Path(path)
        if not src.is_file():
            return 0
        try:
            text = src.read_text(encoding="utf-8")
        except OSError:
            return 0
        if not text.strip():
            return 0

        raw_items: list[Any] = []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("records"), list):
                raw_items = list(parsed["records"])
            elif isinstance(parsed, list):
                raw_items = list(parsed)
            elif isinstance(parsed, Mapping):
                raw_items = [parsed]
        except json.JSONDecodeError:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        if not raw_items:
            return 0

        seen = {_record_dedup_key(r) for r in self.state.records}
        added = 0
        for item in raw_items:
            norm = _coerce_record(item, default_domain=self.domain_id)
            if norm is None:
                continue
            key = _record_dedup_key(norm)
            if key in seen:
                continue
            seen.add(key)
            self.state.records.append(norm)
            added += 1

        if added > 0:
            if len(self.state.records) > self.max_records:
                self.state.records = self.state.records[-self.max_records:]
            self.state.updated_at = time.time()
            self.save()
        return added

    def export_mcp_payload(self, dst_path: Path | str) -> Path:
        """Write an atomic JSON snapshot suitable for `blackbox_mcp.py --conformal-state-json`."""
        dst = Path(dst_path)
        payload: dict[str, Any] = {
            "schema_version": int(self.state.schema_version),
            "domain_id": self.domain_id,
            "alpha": self.alpha,
            "max_records": self.max_records,
            "updated_at": float(self.state.updated_at),
            "summary": self.summary(),
            "records": [dict(r) for r in self.state.records],
        }
        _atomic_write_json(dst, payload)
        return dst

    def quantile_margin_error(self, alpha: float | None = None) -> float:
        errs = [abs(float(r["hf_margin"]) - float(r["lf_margin"])) for r in self.state.records]
        return round(_conformal_quantile(errs, self.alpha if alpha is None else float(alpha)), 6)

    def quantile_score_error(self, alpha: float | None = None) -> float:
        errs = [abs(float(r["hf_score"]) - float(r["lf_score"])) for r in self.state.records]
        return round(_conformal_quantile(errs, self.alpha if alpha is None else float(alpha)), 6)

    def summary(self) -> dict[str, Any]:
        recs = self.state.records
        margin_errs = [abs(float(r["hf_margin"]) - float(r["lf_margin"])) for r in recs]
        score_errs = [abs(float(r["hf_score"]) - float(r["lf_score"])) for r in recs]

        domain_counts: dict[str, int] = {}
        tasks: set[str] = set()
        for r in recs:
            dom = str(r.get("domain_id") or "")
            if dom:
                domain_counts[dom] = domain_counts.get(dom, 0) + 1
            tid = str(r.get("task_id") or "")
            if tid:
                tasks.add(tid)

        return {
            "count": len(recs),
            "alpha": self.alpha,
            "domain_id": self.domain_id,
            "margin_error_quantile": round(_conformal_quantile(margin_errs, self.alpha), 6),
            "score_error_quantile": round(_conformal_quantile(score_errs, self.alpha), 6),
            "margin_error_median": round(_median(margin_errs), 6),
            "score_error_median": round(_median(score_errs), 6),
            "margin_error_max": round(max(margin_errs), 6) if margin_errs else 0.0,
            "score_error_max": round(max(score_errs), 6) if score_errs else 0.0,
            "domains": sorted(domain_counts),
            "domain_counts": dict(sorted(domain_counts.items())),
            "task_count": len(tasks),
            "path": str(self.path),
        }
