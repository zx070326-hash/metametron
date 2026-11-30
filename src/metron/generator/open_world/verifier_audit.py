"""Five-gate physical verifier auditor (`G1`-`G5`) with AST checks and isolated execution.

Gates:
  - G1 (AST & Sandbox Safety): static AST inspection forbidding dangerous imports/calls/escapes
  - G2 (`self_test()`): isolated subprocess execution verifying analytical/conservation physics
  - G3 (Witness Solvability): `verify(witness_solution)` passes with finite score & `min_margin >= 0`
  - G4 (Null / Trivial / Random Rejection): trivial constant designs fail (`0%`) and random pass
    rate stays strictly below `max_random_pass_rate`
  - G5 (Neighborhood Smoothness): `+/-0.5%` continuous perturbations around `witness_solution`
    remain finite and free of singular explosions
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from typing import Any

from metron.generator.open_world.schema import VerifierAuditReport

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "__future__",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "numpy",
        "operator",
        "re",
        "scipy",
        "statistics",
        "typing",
    }
)

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "asyncio",
        "builtins",
        "ctypes",
        "ftplib",
        "glob",
        "http",
        "importlib",
        "io",
        "marshal",
        "metron",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "requests",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "sqlite3",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
    }
)

FORBIDDEN_METHOD_CALLS: frozenset[str] = frozenset(
    {
        "chmod",
        "chown",
        "eval",
        "exec",
        "execv",
        "fromfile",
        "genfromtxt",
        "load",
        "loadtxt",
        "makedirs",
        "mkdir",
        "open",
        "popen",
        "remove",
        "rmdir",
        "rmtree",
        "save",
        "savetxt",
        "savez",
        "savez_compressed",
        "spawn",
        "system",
        "tofile",
        "unlink",
    }
)


def check_ast_safety(verifier_source: str) -> tuple[bool, list[str]]:
    """Statically inspect `verifier_source` AST for sandbox safety and required entrypoints."""
    reasons: list[str] = []
    if not isinstance(verifier_source, str) or not verifier_source.strip():
        return False, ["G1: verifier_source is empty"]

    try:
        tree = ast.parse(verifier_source, filename="verify.py")
    except SyntaxError as exc:
        return False, [f"G1: SyntaxError in verifier_source: {exc}"]

    top_level_funcs: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_level_funcs.add(node.name)

    if "verify" not in top_level_funcs:
        reasons.append("G1: missing required top-level function `verify(candidate)`")
    if "self_test" not in top_level_funcs:
        reasons.append("G1: missing required top-level function `self_test()`")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_IMPORT_ROOTS or root not in ALLOWED_IMPORT_ROOTS:
                    reasons.append(f"G1: forbidden import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                reasons.append("G1: relative imports are forbidden in standalone verifier")
                continue
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root in FORBIDDEN_IMPORT_ROOTS or root not in ALLOWED_IMPORT_ROOTS:
                reasons.append(f"G1: forbidden from-import `{mod}`")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                reasons.append(f"G1: forbidden call `{node.func.id}(...)`")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_METHOD_CALLS:
                    reasons.append(f"G1: forbidden method call `.{node.func.attr}(...)`")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS:
                reasons.append(f"G1: forbidden dunder attribute access `.{node.attr}`")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_DUNDER_ATTRS or node.id in {"__builtins__", "__import__"}:
                reasons.append(f"G1: forbidden identifier `{node.id}`")

    # Deduplicate while preserving order.
    deduped = list(dict.fromkeys(reasons))
    return (len(deduped) == 0), deduped


# Isolated subprocess runner script (JSON over stdin/stdout, capturing verifier prints).
_SUBPROCESS_RUNNER = r"""
import contextlib
import io
import json
import math
import signal
import sys

def _check_finite(obj):
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True, obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return False, str(obj)
        return True, float(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _check_finite(obj.item())
        except Exception:
            pass
    if isinstance(obj, dict):
        ok_all = True
        out = {}
        for k, v in obj.items():
            ok, cv = _check_finite(v)
            if not ok:
                ok_all = False
            out[str(k)] = cv
        return ok_all, out
    if isinstance(obj, (list, tuple)):
        ok_all = True
        out = []
        for v in obj:
            ok, cv = _check_finite(v)
            if not ok:
                ok_all = False
            out.append(cv)
        return ok_all, out
    return True, str(obj)

def _alarm_handler(signum, frame):
    raise TimeoutError("Verifier call timed out")

def main():
    payload = json.loads(sys.stdin.read())
    source = payload["verifier_source"]
    mode = payload["mode"]
    per_call_timeout = int(max(1, math.ceil(float(payload.get("per_call_timeout", 5.0)))))

    ns = {"__name__": "__verifier_sandbox__"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(source, "verify.py", "exec"), ns)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"load error: {type(exc).__name__}: {exc}"}))
        return

    has_alarm = hasattr(signal, "SIGALRM")

    if mode == "self_test":
        fn = ns.get("self_test")
        if not callable(fn):
            sys.stdout.write(json.dumps({"ok": False, "error": "self_test is not callable"}))
            return
        try:
            if has_alarm:
                signal.signal(signal.SIGALRM, _alarm_handler)
                signal.alarm(per_call_timeout)
            with contextlib.redirect_stdout(buf):
                res = fn()
            if has_alarm:
                signal.alarm(0)
            finite_ok, clean = _check_finite(res)
            sys.stdout.write(json.dumps({"ok": True, "finite": finite_ok, "result": clean}))
        except Exception as exc:
            if has_alarm:
                signal.alarm(0)
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return

    if mode == "batch_verify":
        fn = ns.get("verify")
        if not callable(fn):
            sys.stdout.write(json.dumps({"ok": False, "error": "verify is not callable"}))
            return
        candidates = payload.get("candidates", [])
        results = []
        for cand in candidates:
            try:
                if has_alarm:
                    signal.signal(signal.SIGALRM, _alarm_handler)
                    signal.alarm(per_call_timeout)
                with contextlib.redirect_stdout(buf):
                    res = fn(cand)
                if has_alarm:
                    signal.alarm(0)
                finite_ok, clean = _check_finite(res)
                results.append({"ok": True, "finite": finite_ok, "result": clean})
            except Exception as exc:
                if has_alarm:
                    signal.alarm(0)
                results.append({"ok": False, "finite": False, "error": f"{type(exc).__name__}: {exc}"})
        sys.stdout.write(json.dumps({"ok": True, "results": results}))
        return

    sys.stdout.write(json.dumps({"ok": False, "error": f"unknown mode: {mode}"}))

if __name__ == "__main__":
    main()
"""


def _exec_isolated(
    payload: dict[str, Any],
    *,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Run `_SUBPROCESS_RUNNER` in a clean temp directory with bounded timeout."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    if "HOME" in os.environ:
        env["HOME"] = os.environ["HOME"]

    with tempfile.TemporaryDirectory(prefix="ow_verify_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_RUNNER],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"subprocess timed out after {timeout_sec:.1f}s"}
        except Exception as exc:
            return {"ok": False, "error": f"subprocess launch error: {type(exc).__name__}: {exc}"}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return {"ok": False, "error": f"subprocess exited {proc.returncode}: {err[:400]}"}

    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"invalid runner JSON output: {exc}; raw={proc.stdout[:200]!r}",
        }


def run_verifier_self_test(
    verifier_source: str,
    *,
    timeout_sec: float = 10.0,
) -> tuple[bool, dict[str, Any], str | None]:
    """Execute `self_test()` in an isolated subprocess (assumes G1 already checked)."""
    resp = _exec_isolated(
        {
            "verifier_source": verifier_source,
            "mode": "self_test",
            "per_call_timeout": timeout_sec,
        },
        timeout_sec=timeout_sec + 1.0,
    )
    if not resp.get("ok"):
        return False, {}, str(resp.get("error", "self_test execution failed"))
    if not resp.get("finite", True):
        return False, {"raw": resp.get("result")}, "self_test returned non-finite numeric values"

    res = resp.get("result")
    if res is True:
        return True, {"passed": True}, None
    if isinstance(res, dict) and res.get("passed") is True:
        return True, res, None
    return False, (res if isinstance(res, dict) else {"raw": res}), f"self_test returned failure: {res!r}"


def _extract_verify_fields(entry: dict[str, Any]) -> tuple[bool, bool, float | None, float | None, dict[str, Any], str | None]:
    """Parse one `batch_verify` entry into `(ok, passed, primary_score, min_margin, report, error)`."""
    if not entry.get("ok"):
        return False, False, None, None, {}, str(entry.get("error", "verify raised exception"))
    if not entry.get("finite", True):
        return False, False, None, None, entry.get("result", {}), "verify returned NaN or Inf"
    res = entry.get("result")
    if not isinstance(res, dict):
        return False, False, None, None, {}, f"verify returned non-dict: {type(res).__name__}"

    passed_raw = res.get("passed")
    if not isinstance(passed_raw, bool):
        return False, False, None, None, res, "verify dict missing boolean `passed`"

    score_raw = res.get("primary_score", res.get("score"))
    score: float | None = None
    if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool):
        if math.isfinite(float(score_raw)):
            score = float(score_raw)
        else:
            return False, False, None, None, res, "primary_score is not finite"

    margin_raw = res.get("min_margin")
    min_margin: float | None = None
    if isinstance(margin_raw, (int, float)) and not isinstance(margin_raw, bool):
        if math.isfinite(float(margin_raw)):
            min_margin = float(margin_raw)
        else:
            return False, False, score, None, res, "min_margin is not finite"
    elif isinstance(res.get("margins"), dict) and res["margins"]:
        vals: list[float] = []
        for mv in res["margins"].values():
            if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv)):
                vals.append(float(mv))
            else:
                return False, False, score, None, res, "margins contains non-finite value"
        if vals:
            min_margin = min(vals)

    return True, passed_raw, score, min_margin, res, None


def run_verifier_on_candidates(
    verifier_source: str,
    candidates: list[dict[str, Any]],
    *,
    timeout_sec: float = 15.0,
    per_call_timeout: float = 4.0,
    skip_ast_check: bool = False,
) -> list[dict[str, Any]]:
    """Run `verify(candidate)` on a batch of candidates inside an isolated subprocess."""
    if not skip_ast_check:
        safe, ast_reasons = check_ast_safety(verifier_source)
        if not safe:
            return [
                {
                    "ok": False,
                    "passed": False,
                    "primary_score": None,
                    "min_margin": None,
                    "report": {},
                    "error": "; ".join(ast_reasons),
                }
                for _ in candidates
            ]

    if not candidates:
        return []

    resp = _exec_isolated(
        {
            "verifier_source": verifier_source,
            "mode": "batch_verify",
            "candidates": candidates,
            "per_call_timeout": per_call_timeout,
        },
        timeout_sec=timeout_sec,
    )
    if not resp.get("ok"):
        err = str(resp.get("error", "batch verify failed"))
        return [
            {
                "ok": False,
                "passed": False,
                "primary_score": None,
                "min_margin": None,
                "report": {},
                "error": err,
            }
            for _ in candidates
        ]

    parsed: list[dict[str, Any]] = []
    for entry in resp.get("results", []):
        ok, passed, score, min_margin, report, err = _extract_verify_fields(entry)
        parsed.append(
            {
                "ok": ok,
                "passed": passed,
                "primary_score": score,
                "min_margin": min_margin,
                "report": report,
                "error": err,
            }
        )
    return parsed


def run_verifier_single(
    verifier_source: str,
    candidate: dict[str, Any],
    *,
    timeout_sec: float = 10.0,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper to verify a single candidate in an isolated subprocess."""
    results = run_verifier_on_candidates(
        verifier_source,
        [candidate],
        timeout_sec=timeout_sec,
        per_call_timeout=timeout_sec,
        skip_ast_check=skip_ast_check,
    )
    return results[0]


# ---------------------------------------------------------------------------
# Schema-driven candidate generation & perturbation helpers
# ---------------------------------------------------------------------------


def _sample_schema_node(node: dict[str, Any], mode: str, rng: random.Random) -> Any:
    """Recursively instantiate a value from a JSON-Schema node.

    `mode` in {"midpoint", "lower", "upper", "random"}.
    """
    if "enum" in node and isinstance(node["enum"], list) and node["enum"]:
        choices = node["enum"]
        if mode == "lower":
            return choices[0]
        if mode == "upper":
            return choices[-1]
        if mode == "midpoint":
            return choices[len(choices) // 2]
        return rng.choice(choices)

    ntype = node.get("type", "object")
    if ntype == "object":
        props = node.get("properties", {})
        return {k: _sample_schema_node(sub, mode, rng) for k, sub in props.items()}

    if ntype == "array":
        min_items = int(node.get("minItems", node.get("maxItems", 1)))
        max_items = int(node.get("maxItems", min_items))
        if mode == "lower":
            length = min_items
        elif mode == "upper":
            length = max_items
        elif mode == "midpoint":
            length = (min_items + max_items) // 2
        else:
            length = rng.randint(min_items, max_items)
        item_schema = node.get("items", {"type": "number", "minimum": 0.0, "maximum": 1.0})
        if isinstance(item_schema, list):
            return [
                _sample_schema_node(item_schema[min(i, len(item_schema) - 1)], mode, rng)
                for i in range(length)
            ]
        return [_sample_schema_node(item_schema, mode, rng) for _ in range(length)]

    if ntype == "integer":
        lo = int(node.get("minimum", 0))
        hi = int(node.get("maximum", lo + 10))
        if mode == "lower":
            return lo
        if mode == "upper":
            return hi
        if mode == "midpoint":
            return (lo + hi) // 2
        return rng.randint(lo, hi)

    if ntype == "number":
        lo = float(node.get("minimum", 0.0))
        hi = float(node.get("maximum", lo + 1.0))
        if mode == "lower":
            return lo
        if mode == "upper":
            return hi
        if mode == "midpoint":
            return 0.5 * (lo + hi)
        return rng.uniform(lo, hi)

    if ntype == "boolean":
        if mode == "lower":
            return False
        if mode == "upper":
            return True
        if mode == "midpoint":
            return False
        return bool(rng.randint(0, 1))

    return node.get("default", "")


def generate_trivial_candidates(
    candidate_schema: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Generate deterministic trivial constant candidates (midpoint, lower, upper)."""
    rng = random.Random(0)
    return [
        ("midpoint", _sample_schema_node(candidate_schema, "midpoint", rng)),
        ("lower_bound", _sample_schema_node(candidate_schema, "lower", rng)),
        ("upper_bound", _sample_schema_node(candidate_schema, "upper", rng)),
    ]


def sample_random_candidates(
    candidate_schema: dict[str, Any],
    n: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample `n` uniform random in-bounds candidates from `candidate_schema`."""
    rng = random.Random(seed)
    return [_sample_schema_node(candidate_schema, "random", rng) for _ in range(max(0, n))]


def _collect_continuous_leaves(
    schema_node: dict[str, Any],
    value: Any,
    path: tuple[Any, ...] = (),
) -> list[tuple[tuple[Any, ...], float, float, float]]:
    """Collect `(path, current_val, lo, hi)` for all continuous numeric leaves."""
    if "enum" in schema_node:
        return []
    ntype = schema_node.get("type", "object")
    out: list[tuple[tuple[Any, ...], float, float, float]] = []

    if ntype == "object" and isinstance(value, dict):
        props = schema_node.get("properties", {})
        for k, sub in props.items():
            if k in value:
                out.extend(_collect_continuous_leaves(sub, value[k], path + (k,)))
    elif ntype == "array" and isinstance(value, list):
        item_schema = schema_node.get("items", {})
        for idx, elem in enumerate(value):
            sub = item_schema[min(idx, len(item_schema) - 1)] if isinstance(item_schema, list) else item_schema
            out.extend(_collect_continuous_leaves(sub, elem, path + (idx,)))
    elif ntype == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
        lo = float(schema_node.get("minimum", -1e12))
        hi = float(schema_node.get("maximum", 1e12))
        out.append((path, float(value), lo, hi))
    return out


def _set_nested(obj: Any, path: tuple[Any, ...], new_val: Any) -> None:
    cur = obj
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = new_val


def generate_neighborhood_perturbations(
    candidate_schema: dict[str, Any],
    witness: dict[str, Any],
    *,
    rel_eps: float = 0.005,
    max_coord_dims: int = 8,
    n_joint_samples: int = 4,
    seed: int = 42,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate `+/-rel_eps` perturbations on continuous fields of `witness` (clamped to bounds)."""
    leaves = _collect_continuous_leaves(candidate_schema, witness)
    if not leaves:
        return []

    rng = random.Random(seed + 1337)
    selected = leaves[:max_coord_dims]
    if len(leaves) > max_coord_dims:
        # Spread evenly across all continuous dimensions.
        step = len(leaves) / float(max_coord_dims)
        selected = [leaves[int(i * step)] for i in range(max_coord_dims)]

    perturbations: list[tuple[str, dict[str, Any]]] = []
    for path, val, lo, hi in selected:
        span = hi - lo if math.isfinite(hi - lo) else 1.0
        delta = max(abs(val) * rel_eps, span * rel_eps * 0.1)
        label_path = ".".join(str(p) for p in path)
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            cand = copy.deepcopy(witness)
            nv = min(hi, max(lo, val + sign * delta))
            _set_nested(cand, path, nv)
            perturbations.append((f"{label_path}:{tag}", cand))

    for j in range(n_joint_samples):
        cand = copy.deepcopy(witness)
        for path, val, lo, hi in leaves:
            span = hi - lo if math.isfinite(hi - lo) else 1.0
            delta = max(abs(val) * rel_eps, span * rel_eps * 0.1)
            sign = 1.0 if rng.random() >= 0.5 else -1.0
            nv = min(hi, max(lo, val + sign * delta))
            _set_nested(cand, path, nv)
        perturbations.append((f"joint_{j}", cand))

    return perturbations


# ---------------------------------------------------------------------------
# Main 5-Gate Auditor
# ---------------------------------------------------------------------------


def audit_verifier_package(
    verifier_source: str,
    candidate_schema: dict[str, Any],
    witness_solution: dict[str, Any],
    *,
    random_samples: int = 64,
    seed: int = 42,
    timeout_sec: float = 10.0,
    max_random_pass_rate: float = 0.10,
    neighborhood_rel_eps: float = 0.005,
    max_neighborhood_score_jump_rel: float = 0.50,
    max_neighborhood_margin_jump: float = 5.0,
) -> VerifierAuditReport:
    """Audit a standalone metamaterial `verify.py` across all 5 hard gates (G1-G5)."""
    t0 = time.perf_counter()
    reasons: list[str] = []

    # ---- Gate 1: Static AST & Sandbox Safety ----
    g1_ok, g1_reasons = check_ast_safety(verifier_source)
    reasons.extend(g1_reasons)
    if not g1_ok:
        return VerifierAuditReport(
            g1_ast_safe=False,
            g2_self_test_passed=False,
            g3_witness_passed=False,
            g4_trivial_rejected=False,
            g5_neighborhood_smooth=False,
            random_pass_rate=1.0,
            witness_margin=-1.0,
            reasons=tuple(reasons),
            max_random_pass_rate=max_random_pass_rate,
            elapsed_sec=time.perf_counter() - t0,
        )

    # ---- Gate 2: Isolated `self_test()` Physics Conservation / Analytical Limits ----
    g2_ok, self_test_details, g2_err = run_verifier_self_test(
        verifier_source,
        timeout_sec=timeout_sec,
    )
    if not g2_ok:
        reasons.append(f"G2: self_test failed ({g2_err})")

    # ---- Assemble Batch for Gates 3, 4, 5 ----
    trivial_pairs = generate_trivial_candidates(candidate_schema)
    random_cands = sample_random_candidates(candidate_schema, random_samples, seed=seed)
    neighbor_pairs = generate_neighborhood_perturbations(
        candidate_schema,
        witness_solution,
        rel_eps=neighborhood_rel_eps,
        seed=seed,
    )

    batch: list[dict[str, Any]] = [witness_solution]
    idx_trivial_start = 1
    batch.extend(c for _, c in trivial_pairs)
    idx_random_start = idx_trivial_start + len(trivial_pairs)
    batch.extend(random_cands)
    idx_neighbor_start = idx_random_start + len(random_cands)
    batch.extend(c for _, c in neighbor_pairs)

    batch_timeout = max(timeout_sec, 12.0)
    results = run_verifier_on_candidates(
        verifier_source,
        batch,
        timeout_sec=batch_timeout,
        per_call_timeout=min(timeout_sec, 5.0),
        skip_ast_check=True,
    )

    # ---- Gate 3: Witness Solvability ----
    w_res = results[0]
    w_score = w_res["primary_score"]
    w_margin = w_res["min_margin"]
    g3_ok = (
        w_res["ok"]
        and w_res["passed"] is True
        and w_score is not None
        and math.isfinite(w_score)
        and w_margin is not None
        and math.isfinite(w_margin)
        and w_margin >= 0.0
    )
    if not g3_ok:
        reasons.append(
            f"G3: witness_solution failed verification "
            f"(ok={w_res['ok']}, passed={w_res['passed']}, score={w_score}, "
            f"min_margin={w_margin}, err={w_res['error']})"
        )

    # ---- Gate 4: Null / Trivial / Random Rejection ----
    trivial_results = results[idx_trivial_start:idx_random_start]
    random_results = results[idx_random_start:idx_neighbor_start]

    trivial_pass_count = sum(1 for r in trivial_results if r["ok"] and r["passed"])
    trivial_total = len(trivial_results)
    random_pass_count = sum(1 for r in random_results if r["ok"] and r["passed"])
    random_total = len(random_results)
    random_pass_rate = (random_pass_count / random_total) if random_total > 0 else 0.0

    # Ensure valid schema inputs don't crash the verifier indiscriminately.
    g4_error_count = sum(1 for r in (trivial_results + random_results) if not r["ok"])
    g4_total_count = max(1, trivial_total + random_total)
    g4_error_rate = g4_error_count / g4_total_count

    g4_ok = (
        trivial_pass_count == 0
        and random_pass_rate < max_random_pass_rate
        and g4_error_rate <= 0.10
    )
    if trivial_pass_count > 0:
        passing_names = [
            name
            for (name, _), r in zip(trivial_pairs, trivial_results)
            if r["ok"] and r["passed"]
        ]
        reasons.append(
            f"G4: trivial candidates passed ({trivial_pass_count}/{trivial_total}: {passing_names})"
        )
    if random_pass_rate >= max_random_pass_rate:
        reasons.append(
            f"G4: random_pass_rate={random_pass_rate:.4f} >= max_random_pass_rate={max_random_pass_rate:.4f} "
            f"({random_pass_count}/{random_total})"
        )
    if g4_error_rate > 0.10:
        reasons.append(
            f"G4: verifier crashed/returned non-finite on {g4_error_count}/{g4_total_count} valid in-schema inputs"
        )

    # ---- Gate 5: Neighborhood Smoothness ----
    neighbor_results = results[idx_neighbor_start:]
    max_rel_jump = 0.0
    max_margin_jump = 0.0
    bad_neighbors: list[str] = []

    if not neighbor_results:
        g5_ok = g3_ok
    elif not w_res["ok"] or w_score is None or w_margin is None:
        g5_ok = False
        reasons.append("G5: skipped smoothness comparison because witness evaluation failed")
    else:
        score_denom = max(abs(w_score), 0.5)
        for (label, _), nr in zip(neighbor_pairs, neighbor_results):
            if not nr["ok"] or nr["primary_score"] is None or nr["min_margin"] is None:
                bad_neighbors.append(f"{label}({nr['error'] or 'non-finite'})")
                continue
            rel_jump = abs(nr["primary_score"] - w_score) / score_denom
            m_jump = abs(nr["min_margin"] - w_margin)
            if rel_jump > max_rel_jump:
                max_rel_jump = rel_jump
            if m_jump > max_margin_jump:
                max_margin_jump = m_jump
            if rel_jump > max_neighborhood_score_jump_rel or m_jump > max_neighborhood_margin_jump:
                bad_neighbors.append(
                    f"{label}(rel_jump={rel_jump:.3f}, margin_jump={m_jump:.3f})"
                )

        g5_ok = len(bad_neighbors) == 0
        if not g5_ok:
            reasons.append(
                f"G5: neighborhood smoothness failed on {len(bad_neighbors)}/{len(neighbor_results)} "
                f"perturbations: {bad_neighbors[:4]}"
            )

    neighborhood_details = {
        "n_perturbations": len(neighbor_results),
        "rel_eps": neighborhood_rel_eps,
        "max_score_jump_rel": round(max_rel_jump, 6),
        "max_margin_jump": round(max_margin_jump, 6),
        "failed_samples": bad_neighbors[:5],
    }

    return VerifierAuditReport(
        g1_ast_safe=g1_ok,
        g2_self_test_passed=g2_ok,
        g3_witness_passed=g3_ok,
        g4_trivial_rejected=g4_ok,
        g5_neighborhood_smooth=g5_ok,
        random_pass_rate=random_pass_rate,
        witness_margin=float(w_margin) if w_margin is not None else -1.0,
        reasons=tuple(reasons),
        trivial_pass_count=trivial_pass_count,
        trivial_total=trivial_total,
        random_pass_count=random_pass_count,
        random_total=random_total,
        max_random_pass_rate=max_random_pass_rate,
        witness_score=w_score,
        self_test_details=self_test_details,
        neighborhood_details=neighborhood_details,
        elapsed_sec=time.perf_counter() - t0,
    )
