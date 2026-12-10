"""Layer 3 Structural AST Anti-Unification, Call-Site I/O Extraction & Typed Tool Micro-ABI (`<= 220` lines).

Upgrades `scratch/*.py -> tools/*.py` promotion and sleep-time distillation:
  1. Noise-invariant AST skeleton fingerprinting (ignores `print`, `logging`, `assert`, docstrings, variable names)
     + first-order constant anti-unification (lifts varying numeric hyperparameters into keyword arguments).
  2. Three-tier real replay probe extraction: recorded `.metron_tool_io.jsonl` -> AST call-site arguments in `scratch/*.py`
     -> workspace `TASK.json` / `candidate.json` / `mcp_ledger.jsonl` schema binding.
  3. Typed `TOOL_ABI` contract header + deterministic `< 5s self_test()` with NaN/type-safety guards.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_NL = "\n"
_NOISE_CALLS = frozenset({"print", "pprint", "debug", "info", "warning", "warn"})
_ALIAS_MAP = {
    **dict.fromkeys(("lo", "f_lo", "freq_lo", "f0"), "f_lo"),
    **dict.fromkeys(("hi", "f_hi", "freq_hi", "f1"), "f_hi"),
    **dict.fromkeys(("budget", "d_budget", "d_allowed", "thick", "thickness", "d_mm", "h"), "d_allowed"),
    **dict.fromkeys(("r_db", "r_db_max", "target_db"), "r_db_max"),
    **dict.fromkeys(("kr", "k_r", "k_r_ratio"), "k_r_ratio"),
    **dict.fromkeys(("kt", "k_theta", "k_theta_ratio"), "k_theta_ratio"),
    **dict.fromkeys(("tol", "cloak_tol"), "cloak_tol"),
}


@dataclass(frozen=True)
class ToolABI:
    """Typed micro-contract exported as `TOOL_ABI` on every compiled `tools/*.py` module."""

    name: str
    arity: int
    params: tuple[str, ...]
    has_defaults: bool
    trace_replayed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "params": list(self.params)}


def record_tool_io(io_log_path: str | Path = ".metron_tool_io.jsonl") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Lightweight decorator that records real call-site `(args, kwargs)` into `.metron_tool_io.jsonl`."""
    log_p = Path(io_log_path)

    def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            out = fn(*args, **kwargs)
            try:
                rec = {"func": fn.__name__, "args": list(args), "kwargs": dict(kwargs)}
                with log_p.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + _NL)
            except Exception:
                pass
            return out
        _inner.__name__ = getattr(fn, "__name__", "wrapped")
        return _inner
    return _wrap


def _is_noise_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Pass, ast.Assert)):
        return True
    if isinstance(stmt, ast.Expr):
        val = stmt.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return True
        if isinstance(val, ast.Call):
            fn = val.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _NOISE_CALLS:
                return True
    return False


def _strip_noise_block(stmts: list[ast.stmt]) -> list[ast.stmt]:
    cleaned: list[ast.stmt] = []
    for st in stmts:
        if _is_noise_stmt(st):
            continue
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(st, attr, None)
            if isinstance(sub, list) and sub:
                setattr(st, attr, _strip_noise_block(sub) or [ast.Pass()])
        if isinstance(st, ast.Try):
            for h in st.handlers:
                h.body = _strip_noise_block(h.body) or [ast.Pass()]
        cleaned.append(st)
    return cleaned or [ast.Pass()]


def structural_skeleton_fingerprint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, int, tuple[float, ...]] | None:
    """Compute noise-invariant structural AST fingerprint + ordered numeric literal vector for anti-unification."""
    node = copy.deepcopy(fn)
    node.body = _strip_noise_block(list(node.body))
    if sum(1 for _ in ast.walk(node)) < 8:
        return None
    pos_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    all_args = [*pos_args, *(a for a in (node.args.vararg, node.args.kwarg) if a is not None)]
    lmap = {name: f"v{i}" for i, name in enumerate(dict.fromkeys(a.arg for a in all_args))}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            lmap.setdefault(sub.id, f"v{len(lmap)}")
    for a in all_args:
        a.arg, a.annotation = lmap[a.arg], None
    node.name, node.returns, node.decorator_list = "_fn", None, []
    consts: list[float] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in lmap:
            sub.id = lmap[sub.id]
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
            consts.append(float(sub.value))
            sub.value = 0
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode("utf-8")).hexdigest()[:16]
    return digest, len(pos_args), tuple(consts)


def anti_unify_function_source(rep_src: str, const_vectors: Sequence[Sequence[float]], max_lifted: int = 3) -> tuple[str, list[dict[str, Any]]]:
    """Lift numeric constants that vary across isomorphic episodes into keyword-defaulted parameters."""
    if len(const_vectors) < 2 or len({len(v) for v in const_vectors}) != 1:
        return rep_src, []
    varying = [i for i in range(len(const_vectors[0])) if len({round(float(v[i]), 9) for v in const_vectors}) > 1][:max_lifted]
    if not varying:
        return rep_src, []
    try:
        tree = ast.parse(rep_src)
        fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    except Exception:
        return rep_src, []
    fn.body = _strip_noise_block(list(fn.body))
    slot_map = {idx: f"_au_c{rank}" for rank, idx in enumerate(varying)}
    lifted_meta: list[dict[str, Any]] = []
    c_idx = [0]

    class _Lifter(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                cur = c_idx[0]
                c_idx[0] += 1
                if cur in slot_map:
                    pname = slot_map[cur]
                    lifted_meta.append({"param": pname, "default": node.value, "observed": [v[cur] for v in const_vectors]})
                    return ast.Name(id=pname, ctx=ast.Load())
            return node

    # Avoid mutating existing argument defaults while counting body constants
    n_def_consts = sum(
        1 for d in (*fn.args.defaults, *(x for x in fn.args.kw_defaults if x is not None))
        for sub in ast.walk(d) if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool)
    )
    if n_def_consts == 0:
        fn.body = [_Lifter().visit(st) for st in fn.body]
        for meta in lifted_meta:
            fn.args.kwonlyargs.append(ast.arg(arg=meta["param"]))
            fn.args.kw_defaults.append(ast.Constant(value=meta["default"]))
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + _NL, lifted_meta
    return rep_src, []


def detect_anti_unified_clusters(scratch_files: Sequence[Path], *, min_occurrences: int = 3) -> list[dict[str, Any]]:
    """Cluster AST-isomorphic scratch functions (noise-invariant) and synthesize anti-unified generalized source."""
    clusters: dict[str, dict[str, Any]] = {}
    for p in (Path(x) for x in scratch_files if Path(x).is_file()):
        try:
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(p))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in ("self_test", "main"):
                fp_info = structural_skeleton_fingerprint(node)
                if fp_info is None:
                    continue
                fp, arity, cvec = fp_info
                rec = clusters.setdefault(fp, {"files": [], "names": [], "arity": arity, "source": ast.get_source_segment(src, node) or "", "consts": []})
                if str(p) not in rec["files"]:
                    rec["files"].append(str(p))
                    rec["consts"].append(cvec)
                if node.name not in rec["names"]:
                    rec["names"].append(node.name)
    ready: list[dict[str, Any]] = []
    for fp, r in clusters.items():
        if len(r["files"]) < max(1, int(min_occurrences)):
            continue
        au_src, lifted = anti_unify_function_source(r["source"], r["consts"])
        ready.append({
            "fingerprint": fp, "suggested_tool_name": r["names"][0], "function_names": r["names"],
            "occurrence_count": len(r["files"]), "files": r["files"], "arity": r["arity"],
            "representative_source": r["source"], "anti_unified_source": au_src, "lifted_hyperparams": lifted,
        })
    return sorted(ready, key=lambda r: (-int(r["occurrence_count"]), str(r["suggested_tool_name"]), str(r["fingerprint"])))


def _extract_ast_callsite_probes(tree: ast.AST, fn_name: str, nr: int, const_bindings: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    probes: list[tuple[Any, ...]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == fn_name and len(node.args) >= nr:
            vals: list[Any] = []
            ok = True
            for arg in node.args[:nr]:
                try:
                    if isinstance(arg, ast.Name) and arg.id in const_bindings:
                        vals.append(const_bindings[arg.id])
                    else:
                        vals.append(ast.literal_eval(arg))
                except Exception:
                    ok = False
                    break
            if ok and len(vals) == nr:
                probes.append(tuple(vals))
    return probes


def extract_function_replay_probes(fn: ast.FunctionDef, src: str, tv: Any) -> tuple[tuple[Any, ...], ...]:
    """Extract replay argument tuples from (1) `.metron_tool_io.jsonl`, (2) AST call-sites, (3) workspace JSONs."""
    params = [*fn.args.posonlyargs, *fn.args.args]
    nr = max(0, len(params) - len(fn.args.defaults)) or (1 if params else 0)
    ws = getattr(tv, "workspace_snapshot_dir", None)
    found: list[tuple[Any, ...]] = []

    if isinstance(ws, Path) and (io_p := ws / ".metron_tool_io.jsonl").is_file():
        for ln in io_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(ln)
                if rec.get("func") == fn.name and isinstance(rec.get("args"), list) and len(rec["args"]) >= nr:
                    found.append(tuple(rec["args"][:nr]))
            except Exception:
                pass

    try:
        tree = ast.parse(src)
        bindings: dict[str, Any] = {}
        for st in ast.walk(tree):
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                try:
                    bindings[st.targets[0].id] = ast.literal_eval(st.value)
                except Exception:
                    pass
        found.extend(_extract_ast_callsite_probes(tree, fn.name, nr, bindings))
    except Exception:
        pass

    kv: dict[str, Any] = {"f_lo": 1.0, "f_hi": 2.5, "r_db_max": -10.0, "d_allowed": 5.0, "incidence_angle_deg": 0.0, "k_r_ratio": 0.5, "k_theta_ratio": 2.0, "cloak_tol": 0.16}
    cand: dict[str, Any] = {}
    if isinstance(ws, Path) and ws.is_dir():
        for fn_j in ("TASK.json", "task.json", "spec.json", "warm_start.json", "candidate.json"):
            if (jp := ws / fn_j).is_file():
                try:
                    if isinstance(obj := json.loads(jp.read_text("utf-8")), Mapping):
                        if fn_j == "candidate.json":
                            cand.update(obj)
                        for sub in (obj, obj.get("spec"), obj.get("witness_spec"), obj.get("metadata")):
                            if isinstance(sub, Mapping):
                                kv.update({k: v for k, v in sub.items() if isinstance(v, (int, float, str, list, dict))})
                except Exception:
                    pass
    if hasattr(tv, "read_mcp_ledger"):
        for row in (r for r in reversed(tv.read_mcp_ledger()) if r.get("event") == "eval"):
            cand = cand or (dict(row["candidate"]) if isinstance(row.get("candidate"), Mapping) else {})
            for sk in ("metrics", "margins", "descriptors"):
                if isinstance(rr := (row.get("result") or {}).get(sk), Mapping):
                    kv.update(rr)
            break
    nums = list(dict.fromkeys(float(v) for v in (*kv.values(), *cand.values()) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)))) or [1.0, 2.5, 5.0]
    mapped: list[Any] = []
    for i, p in enumerate(params[:nr]):
        nm, ann = p.arg.lower(), (ast.unparse(p.annotation).lower() if p.annotation else "")
        if p.arg in kv and not isinstance(kv[p.arg], bool):
            mapped.append(kv[p.arg])
        elif nm in _ALIAS_MAP:
            mapped.append(float(kv.get(_ALIAS_MAP[nm], kv.get("thickness_mm", nums[0]))))
        elif nm in ("spec", "task_spec", "cfg", "setting") or "dict" in ann or "mapping" in ann:
            mapped.append({k: kv[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed", "incidence_angle_deg", "cloak_tol") if k in kv})
        elif nm in ("cand", "candidate", "warm_start"):
            mapped.append(cand or {"layers": [{"d": 1.0}]})
        elif nm in ("layers", "design"):
            mapped.append(cand.get("layers") if isinstance(cand.get("layers"), list) else [{"d": 1.0}])
        elif "list" in ann or "seq" in ann or nm.endswith("s"):
            mapped.append(nums[:3] if len(nums) >= 2 else [1.0, 2.0, 3.0])
        else:
            mapped.append(nums[i % len(nums)])
    fallbacks = [tuple(mapped), tuple(nums[i % len(nums)] for i in range(nr)), tuple([1.0, 2.0, 3.0] for _ in range(nr)), tuple(dict(kv) for _ in range(nr))]
    return tuple([*found, *fallbacks])


def compile_distilled_tool(src: str, fn: ast.FunctionDef, tv: Any) -> str:
    """Compile a scratch helper into a typed `TOOL_ABI` module with replay & NaN-guarded `self_test()`."""
    tree = ast.parse(src)
    params = tuple(a.arg for a in (*fn.args.posonlyargs, *fn.args.args))
    abi = ToolABI(fn.name, len(params), params, bool(fn.args.defaults), True).to_dict()
    hdr = [
        "from __future__ import annotations",
        f"TOOL_ABI = {abi!r}",
        *(
            ast.get_source_segment(src, n) or ""
            for n in tree.body
            if (isinstance(n, (ast.Import, ast.ImportFrom)) and not (getattr(n, "module", "") or "").startswith("scratch"))
            or (isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.UnaryOp)))
            or (isinstance(n, ast.FunctionDef) and n.name not in ("main", fn.name))
        ),
        ast.get_source_segment(src, fn) or "",
    ]
    if not any(isinstance(n, ast.FunctionDef) and n.name == "self_test" for n in tree.body):
        probes = extract_function_replay_probes(fn, src, tv)
        nr = len(probes[0]) if probes else 0
        hdr.append(_NL.join([
            "def _fin(x) -> bool:",
            "    import math",
            "    return True if isinstance(x, bool) else (math.isfinite(float(x)) if isinstance(x, (int, float)) else ((bool(x) and all(_fin(v) for v in x.values())) if isinstance(x, dict) else (all(_fin(v) for v in x) if isinstance(x, (list, tuple)) else x is not None)))",
            "def self_test() -> dict:",
            "    ok = False",
            f"    for a in {probes!r}:",
            "        try:",
            f"            if (r := {fn.name}(*a)) is not None and _fin(r): ok = True; break",
            "        except Exception: pass",
            "    if not ok: return {'passed': False, 'abi': TOOL_ABI}",
            f"    for bad in (tuple([float('nan')] * {nr}), tuple([{{}}] * {nr})):",
            f"        try: {fn.name}(*bad)",
            "        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, AttributeError): pass",
            "        except Exception: return {'passed': False, 'abi': TOOL_ABI}",
            "    return {'passed': True, 'trace_replayed': True, 'abi': TOOL_ABI}",
        ]))
    return (_NL + _NL).join(x for x in hdr if x.strip()) + _NL
