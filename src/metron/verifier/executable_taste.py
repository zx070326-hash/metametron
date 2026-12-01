"""Domain-Agnostic Executable Python Tier-2 Taste Checkers (`metron.verifier.executable_taste`).

Moves Tier-2 human-taste verification beyond flat scalar regexes and single-line
expressions by compiling scientist intuition into standalone Python checker modules:

    def check_taste(candidate: dict, report: dict) -> dict:
        ...
        return {"passed": True, "margin": 0.12, "reason": "ok", "details": {...}}

Rich scientific Python (classes, `numpy`, `scipy`, array/spectral/2D-field/PDE
morphology checks) is fully permitted and safely executed via OS-isolated
subprocesses (`python -I`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, isolated temp cwd, and
hard wall-clock kill) for BOTH pre-adoption sandbox unit-test gating and live
evaluation.
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Literal, Mapping, Sequence

from metron.core.digest import content_digest

_RESULT_CACHE_MAX = 512
_RESULT_CACHE: OrderedDict[tuple[str, str], tuple[bool, dict[str, Any] | None]] = OrderedDict()


def clear_executable_taste_cache() -> None:
    """Clear the bounded in-process cache of OS-isolated checker evaluations."""
    _RESULT_CACHE.clear()


def _has_check_taste_binding(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check_taste":
            return True
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "check_taste":
                    return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "check_taste":
                return True
    return False


@dataclass(frozen=True)
class ExecutableTasteChecker:
    """Tier-2 standalone Python taste checker executed in an OS-isolated subprocess."""

    checker_id: str
    source_code: str
    description: str = ""
    domain_id: str = "*"
    severity: Literal["hard_reject", "soft_penalty"] = "hard_reject"
    penalty_weight: float = 0.25
    source_feedback_ids: tuple[str, ...] = ()
    timeout_sec: float = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.checker_id, str) or not self.checker_id.strip():
            raise ValueError("ExecutableTasteChecker requires non-empty checker_id.")
        if not isinstance(self.source_code, str) or not self.source_code.strip():
            raise ValueError(f"ExecutableTasteChecker {self.checker_id!r} requires non-empty source_code.")
        if self.severity not in ("hard_reject", "soft_penalty"):
            raise ValueError(
                f"Unsupported ExecutableTasteChecker severity {self.severity!r}; "
                "expected 'hard_reject' or 'soft_penalty'."
            )
        if not math.isfinite(float(self.timeout_sec)) or float(self.timeout_sec) <= 0.0:
            raise ValueError(f"ExecutableTasteChecker timeout_sec must be > 0, got {self.timeout_sec!r}.")
        try:
            tree = ast.parse(self.source_code, filename=f"{self.checker_id}.py")
        except SyntaxError as exc:
            raise ValueError(
                f"ExecutableTasteChecker {self.checker_id!r} has SyntaxError: {exc}"
            ) from exc
        if not _has_check_taste_binding(tree):
            raise ValueError(
                f"ExecutableTasteChecker {self.checker_id!r} must define top-level `check_taste(candidate, report)`."
            )

    @property
    def code_digest(self) -> str:
        return content_digest(self.source_code)[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["source_feedback_ids"] = list(self.source_feedback_ids)
        d["code_digest"] = self.code_digest
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutableTasteChecker:
        return cls(
            checker_id=str(data["checker_id"]),
            source_code=str(data["source_code"]),
            description=str(data.get("description", "")),
            domain_id=str(data.get("domain_id", "*")),
            severity=str(data.get("severity", "hard_reject")),  # type: ignore[arg-type]
            penalty_weight=float(data.get("penalty_weight", 0.25)),
            source_feedback_ids=tuple(str(x) for x in (data.get("source_feedback_ids") or ())),
            timeout_sec=float(data.get("timeout_sec", 5.0)),
        )


def checker_from_rule_dict(
    rule: Mapping[str, Any],
    *,
    default_domain: str = "*",
    source_feedback_ids: Sequence[str] = (),
) -> ExecutableTasteChecker:
    """Construct an `ExecutableTasteChecker` from a structured rule/compiler payload."""
    cid = str(rule.get("checker_id") or rule.get("predicate_id") or "").strip()
    src = str(rule.get("source_code") or "").strip()
    return ExecutableTasteChecker(
        checker_id=cid,
        source_code=src,
        description=str(rule.get("description", "")),
        domain_id=str(rule.get("domain_id") or default_domain or "*"),
        severity=str(rule.get("severity", "hard_reject")),  # type: ignore[arg-type]
        penalty_weight=float(rule.get("penalty_weight", 0.25)),
        source_feedback_ids=tuple(str(x) for x in source_feedback_ids),
        timeout_sec=float(rule.get("timeout_sec", 5.0)),
    )


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _json_safe(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _json_safe(obj.item())
        except Exception:
            pass
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def extract_candidate_and_report(
    candidate: Any,
    report: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Normalize either a `CandidateRecord` or raw `(candidate_dict, report_dict)` pair."""
    if hasattr(candidate, "descriptors") and hasattr(candidate, "metrics") and hasattr(candidate, "metadata"):
        meta = dict(getattr(candidate, "metadata") or {})
        raw_cand = meta.get("raw_candidate")
        cand_dict = (
            dict(raw_cand)
            if isinstance(raw_cand, Mapping)
            else dict(getattr(candidate, "descriptors") or {})
        )
        harbor_rep = meta.get("harbor_report")
        rep_dict: dict[str, Any] = dict(harbor_rep) if isinstance(harbor_rep, Mapping) else {}
        rep_dict.setdefault("descriptors", dict(getattr(candidate, "descriptors") or {}))
        rep_dict.setdefault("metrics", dict(getattr(candidate, "metrics") or {}))
        rep_dict.setdefault("primary_score", float(getattr(candidate, "primary_score", 0.0)))
        rep_dict.setdefault("domain_id", str(getattr(candidate, "domain_id", "*")))
        rep_dict.setdefault("task_id", str(getattr(candidate, "task_id", "")))
        rep_dict.setdefault("metadata", meta)
        if report is not None:
            rep_dict.update(dict(report))
        dom = str(getattr(candidate, "domain_id", "*"))
        return _json_safe(cand_dict), _json_safe(rep_dict), dom

    cand_dict = dict(candidate) if isinstance(candidate, Mapping) else {}
    rep_dict = dict(report) if isinstance(report, Mapping) else {}
    dom = str(rep_dict.get("domain_id", "*"))
    return _json_safe(cand_dict), _json_safe(rep_dict), dom


_EXEC_TASTE_DRIVER = r'''
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback

try:
    import resource
except ImportError:
    resource = None

_MARKER = "__METRON_TASTE_RESULT__:"


def _apply_limits(cpu_sec, max_fsize_bytes):
    if resource is None:
        return
    limits = (
        ("RLIMIT_CPU", max(1, int(math.ceil(cpu_sec)))),
        ("RLIMIT_FSIZE", int(max_fsize_bytes)),
    )
    for name, val in limits:
        const = getattr(resource, name, None)
        if const is None:
            continue
        try:
            soft, hard = resource.getrlimit(const)
            t_hard = val if hard == resource.RLIM_INFINITY else min(val, hard)
            t_soft = min(val, t_hard)
            resource.setrlimit(const, (t_soft, t_hard))
        except (ValueError, OSError):
            pass


def _clean(obj):
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _clean(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _clean(obj.item())
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return str(obj)


def _normalize_result(raw):
    if not isinstance(raw, dict):
        return None, f"check_taste must return dict, got {type(raw).__name__}"
    passed_raw = raw.get("passed")
    if hasattr(passed_raw, "item") and callable(passed_raw.item):
        try:
            passed_raw = passed_raw.item()
        except Exception:
            pass
    if not isinstance(passed_raw, bool):
        return None, f"check_taste dict['passed'] must be bool, got {type(passed_raw).__name__}"
    margin_raw = raw.get("margin")
    margin = None
    if margin_raw is not None:
        if hasattr(margin_raw, "item") and callable(margin_raw.item):
            try:
                margin_raw = margin_raw.item()
            except Exception:
                pass
        if isinstance(margin_raw, bool) or not isinstance(margin_raw, (int, float)):
            return None, f"check_taste dict['margin'] must be numeric or None, got {type(margin_raw).__name__}"
        mf = float(margin_raw)
        if not math.isfinite(mf):
            return None, f"check_taste dict['margin'] must be finite, got {margin_raw!r}"
        margin = round(mf, 6)
    reason = str(raw.get("reason", ""))
    details = _clean(raw.get("details", {}))
    if not isinstance(details, dict):
        details = {"value": details}
    return {"passed": passed_raw, "margin": margin, "reason": reason, "details": details}, None


def _emit(payload):
    sys.stdout.write("\n" + _MARKER + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def main():
    req = json.loads(sys.stdin.read())
    _apply_limits(float(req.get("timeout_sec", 5.0)), int(req.get("max_fsize_bytes", 4 * 1024 * 1024)))
    mod_path = Path(req["module_path"])
    mod_name = "_isolated_taste_checker"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
        if spec is None or spec.loader is None:
            _emit({"ok": False, "errors": ["failed_to_create_module_spec"]})
            return
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    except Exception as exc:
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1:]
        _emit({"ok": False, "errors": [f"module_load_error: {type(exc).__name__}: {exc} ({tb[0] if tb else ''})"]})
        return

    fn = getattr(mod, "check_taste", None)
    if not callable(fn):
        _emit({"ok": False, "errors": ["missing_callable_check_taste"]})
        return

    mode = req.get("mode", "evaluate")
    if mode == "verify":
        errors = []
        results = []
        for idx, probe in enumerate(req.get("probes") or []):
            cand = probe.get("candidate") or {}
            rep = probe.get("report") or {}
            try:
                r1_raw = fn(copy.deepcopy(cand), copy.deepcopy(rep))
                r2_raw = fn(copy.deepcopy(cand), copy.deepcopy(rep))
            except Exception as exc:
                errors.append(f"probe[{idx}] raised {type(exc).__name__}: {exc}")
                continue
            r1, err1 = _normalize_result(r1_raw)
            if err1:
                errors.append(f"probe[{idx}] invalid_return: {err1}")
                continue
            r2, err2 = _normalize_result(r2_raw)
            if err2:
                errors.append(f"probe[{idx}] invalid_return_repeat: {err2}")
                continue
            if r1 != r2:
                errors.append(f"probe[{idx}] nondeterministic: {r1!r} != {r2!r}")
                continue
            results.append(r1)
        _emit({"ok": len(errors) == 0, "errors": errors, "results": results})
        return

    cand = req.get("candidate") or {}
    rep = req.get("report") or {}
    try:
        raw = fn(cand, rep)
    except Exception as exc:
        _emit({"ok": False, "errors": [f"runtime_exception: {type(exc).__name__}: {exc}"]})
        return
    norm, err = _normalize_result(raw)
    if err:
        _emit({"ok": False, "errors": [err]})
        return
    _emit({"ok": True, "errors": [], "result": norm})


if __name__ == "__main__":
    main()
'''


def _isolated_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    return env


def _run_checker_subprocess(
    source_code: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float,
    max_fsize_bytes: int = 4 * 1024 * 1024,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Run checker module inside an OS-isolated `python -I` subprocess with rlimits & hard kill."""
    eff_timeout = max(0.25, float(timeout_sec))
    with tempfile.TemporaryDirectory(prefix="metron_t2_iso_") as tmp_s:
        tmp = Path(tmp_s)
        mod_path = tmp / "taste_checker.py"
        mod_path.write_text(source_code, encoding="utf-8")
        req = {
            **payload,
            "module_path": str(mod_path),
            "timeout_sec": eff_timeout,
            "max_fsize_bytes": int(max_fsize_bytes),
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _EXEC_TASTE_DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(tmp),
            env=_isolated_env(),
        )
        try:
            stdout, stderr = proc.communicate(input=json.dumps(req, ensure_ascii=False), timeout=eff_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False, {}, [f"subprocess_timeout: exceeded {eff_timeout:.2f}s wall-clock cap"]

        if proc.returncode != 0:
            tail = (stderr or stdout or "").strip().splitlines()[-1:] or [f"exit_code={proc.returncode}"]
            return False, {}, [f"subprocess_crash_or_rlimit(rc={proc.returncode}): {tail[0]}"]

        marker = "__METRON_TASTE_RESULT__:"
        parsed: dict[str, Any] | None = None
        for line in reversed((stdout or "").splitlines()):
            if line.startswith(marker):
                try:
                    parsed = json.loads(line[len(marker):])
                except Exception as exc:
                    return False, {}, [f"subprocess_ipc_decode_error: {exc}"]
                break
        if parsed is None:
            return False, {}, ["subprocess_ipc_missing_result_marker"]
        errs = [str(e) for e in (parsed.get("errors") or ())]
        return bool(parsed.get("ok", False)), parsed, errs


def verify_executable_taste_checker(
    checker: ExecutableTasteChecker,
    probe_candidates: Sequence[Any] = (),
    *,
    timeout_sec: float | None = None,
) -> tuple[bool, list[str]]:
    """OS-isolated sandbox unit-test pre-gate for a compiled Python T2 `ExecutableTasteChecker`.

    Verifies inside `python -I` + `RLIMIT_CPU` / `RLIMIT_FSIZE` + hard wall-clock kill:
      1. Clean module compilation & `check_taste(candidate, report)` binding (classes/numpy/scipy allowed).
      2. Null/empty input safety (`check_taste({}, {})` returns valid dict without raising).
      3. Strict determinism across repeated calls on every probe.
      4. Valid return contract (`passed: bool`, optional finite `margin`).
    """
    probes: list[dict[str, Any]] = [{"candidate": {}, "report": {}}]
    for item in probe_candidates:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Mapping):
            c_d, r_d, _ = extract_candidate_and_report(item[0], item[1])
        else:
            c_d, r_d, _ = extract_candidate_and_report(item)
        probes.append({"candidate": c_d, "report": r_d})

    eff_timeout = float(timeout_sec if timeout_sec is not None else checker.timeout_sec)
    ok, _, errs = _run_checker_subprocess(
        checker.source_code,
        {"mode": "verify", "probes": probes},
        timeout_sec=eff_timeout,
    )
    return ok, errs


def evaluate_executable_taste_checker(
    checker: ExecutableTasteChecker,
    candidate: Any,
    report: Mapping[str, Any] | None = None,
    *,
    timeout_sec: float | None = None,
    use_cache: bool = True,
) -> tuple[bool, dict[str, Any] | None]:
    """Evaluate one `ExecutableTasteChecker` in an OS-isolated subprocess.

    Returns `(passed, failure_dict_or_None)` compatible with `VerifierCertificate.t2_failed_predicates`.
    """
    cand_dict, rep_dict, dom = extract_candidate_and_report(candidate, report)
    if checker.domain_id not in ("*", dom):
        return True, None

    cache_key: tuple[str, str] | None = None
    if use_cache:
        cache_key = (
            checker.code_digest,
            content_digest({"candidate": cand_dict, "report": rep_dict})[:24],
        )
        if cache_key in _RESULT_CACHE:
            _RESULT_CACHE.move_to_end(cache_key)
            return _RESULT_CACHE[cache_key]

    eff_timeout = float(timeout_sec if timeout_sec is not None else checker.timeout_sec)
    ok_exec, resp, errs = _run_checker_subprocess(
        checker.source_code,
        {"mode": "evaluate", "candidate": cand_dict, "report": rep_dict},
        timeout_sec=eff_timeout,
    )

    if not ok_exec:
        failure = {
            "predicate_id": checker.checker_id,
            "checker_id": checker.checker_id,
            "field": "__python_checker__",
            "op": "python_checker",
            "limit": None,
            "observed": None,
            "margin": None,
            "severity": checker.severity,
            "reason": "; ".join(errs) if errs else "Executable taste checker execution failed.",
            "description": checker.description,
            "source_feedback_ids": list(checker.source_feedback_ids),
        }
        return False, failure

    res = resp.get("result") or {}
    passed = bool(res.get("passed", False))
    if passed:
        outcome: tuple[bool, dict[str, Any] | None] = (True, None)
    else:
        outcome = (
            False,
            {
                "predicate_id": checker.checker_id,
                "checker_id": checker.checker_id,
                "field": "__python_checker__",
                "op": "python_checker",
                "limit": None,
                "observed": res.get("details", {}),
                "margin": res.get("margin"),
                "severity": checker.severity,
                "reason": str(res.get("reason") or checker.description or "Executable taste check failed."),
                "description": checker.description,
                "source_feedback_ids": list(checker.source_feedback_ids),
            },
        )

    if use_cache and cache_key is not None:
        _RESULT_CACHE[cache_key] = outcome
        while len(_RESULT_CACHE) > _RESULT_CACHE_MAX:
            _RESULT_CACHE.popitem(last=False)
    return outcome
