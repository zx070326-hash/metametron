"""Artifact 2: Streamlined 3-Substrate Actor Harness (`Exec-Tools / Exec-Policy / Thin-Mem`).

Replaces sprawling context-heavy bundles with 3 strictly orthogonal, runtime-bound,
individually ablatable substrates:
  1. `exec_tools`  : Certified executable physics operators / residual correctors
                     bound directly into the runtime tool registry.
  2. `exec_policy` : Deterministic feasible-space projections (compiled from
                     Verifier T2 taste predicates) & constraint-aware search /
                     decomposition code compiled from T3 preference weights.
  3. `thin_mem`    : Strictly capped (`<= 1200` chars, `<= 8` entries) high-level
                     strategic index (with `sink_thin_mem_to_policy` metabolism).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from metron.core.digest import content_digest
from metron.core.types import utc_now_iso
from metron.verifier.schema import PhysicsEnvelopeRule, PreferenceWeights, TastePredicate

MAX_THIN_MEM_CHARS = 1200
MAX_THIN_MEM_ENTRIES = 8

AssetStatus = Literal["ACTIVE", "STALE", "RETIRED"]
SubstrateKind = Literal["exec_tools", "exec_policy", "thin_mem"]

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "urllib",
        "http",
        "requests",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "sqlite3",
        "metron",
    }
)
_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "type",
        "dir",
        "memoryview",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "format",
    }
)
_FORBIDDEN_ATTR_PREFIXES: tuple[str, ...] = (
    "_",
    "gi_",
    "cr_",
    "ag_",
    "f_",
    "tb_",
    "func_",
    "im_",
)
_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset({"format", "format_map"})
_FORBIDDEN_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
)


@dataclass(frozen=True)
class ExecToolAsset:
    """Runtime-bound certified executable physics operator / surrogate / residual corrector."""

    tool_id: str
    domain_id: str
    tool_kind: str  # forward_solver | differentiable_solver | surrogate | residual_corrector
    source_code: str
    certified_verifier_digest: str
    status: AssetStatus = "ACTIVE"
    stale_reason: str = ""
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def code_digest(self) -> str:
        return content_digest(self.source_code)[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["code_digest"] = self.code_digest
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecToolAsset:
        return cls(
            tool_id=str(data["tool_id"]),
            domain_id=str(data.get("domain_id", "*")),
            tool_kind=str(data.get("tool_kind", "surrogate")),
            source_code=str(data["source_code"]),
            certified_verifier_digest=str(data.get("certified_verifier_digest", "")),
            status=str(data.get("status", "ACTIVE")),  # type: ignore[arg-type]
            stale_reason=str(data.get("stale_reason", "")),
            version=int(data.get("version", 1)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ExecPolicyAsset:
    """Runtime-bound feasible-space constraint projection or search/decomposition policy."""

    policy_id: str
    domain_id: str
    policy_kind: Literal["feasible_projection", "search_strategy", "decomposition"]
    source_code: str
    compiled_predicate_ids: tuple[str, ...] = ()
    compiled_predicates: tuple[dict[str, Any], ...] = ()
    aligned_verifier_digest: str = ""
    status: AssetStatus = "ACTIVE"
    stale_reason: str = ""
    version: int = 1

    @property
    def code_digest(self) -> str:
        return content_digest(
            {"source_code": self.source_code, "compiled_predicates": list(self.compiled_predicates)}
        )[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compiled_predicate_ids"] = list(self.compiled_predicate_ids)
        d["compiled_predicates"] = [dict(p) for p in self.compiled_predicates]
        d["code_digest"] = self.code_digest
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecPolicyAsset:
        return cls(
            policy_id=str(data["policy_id"]),
            domain_id=str(data.get("domain_id", "*")),
            policy_kind=str(data.get("policy_kind", "search_strategy")),  # type: ignore[arg-type]
            source_code=str(data["source_code"]),
            compiled_predicate_ids=tuple(str(x) for x in (data.get("compiled_predicate_ids") or ())),
            compiled_predicates=tuple(dict(p) for p in (data.get("compiled_predicates") or ())),
            aligned_verifier_digest=str(data.get("aligned_verifier_digest", "")),
            status=str(data.get("status", "ACTIVE")),  # type: ignore[arg-type]
            stale_reason=str(data.get("stale_reason", "")),
            version=int(data.get("version", 1)),
        )


@dataclass(frozen=True)
class ThinMemEntry:
    """Strictly capped high-level strategic prior (never raw numeric formulas or full logs)."""

    entry_id: str
    domain_id: str
    text: str
    aligned_verifier_digest: str = ""
    supporting_candidate_ids: tuple[str, ...] = ()
    status: AssetStatus = "ACTIVE"
    stale_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["supporting_candidate_ids"] = list(self.supporting_candidate_ids)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ThinMemEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            domain_id=str(data.get("domain_id", "*")),
            text=str(data["text"]),
            aligned_verifier_digest=str(data.get("aligned_verifier_digest", "")),
            supporting_candidate_ids=tuple(
                str(x) for x in (data.get("supporting_candidate_ids") or ())
            ),
            status=str(data.get("status", "ACTIVE")),  # type: ignore[arg-type]
            stale_reason=str(data.get("stale_reason", "")),
        )


@dataclass(frozen=True)
class ActorHarnessSnapshot:
    """Content-addressed immutable snapshot A_t of the 3-substrate Actor Harness."""

    harness_id: str
    generation: int
    parent_harness_id: str | None
    aligned_verifier_version: str
    aligned_verifier_digest: str
    exec_tools: dict[str, ExecToolAsset] = field(default_factory=dict)
    exec_policy: dict[str, ExecPolicyAsset] = field(default_factory=dict)
    thin_mem: tuple[ThinMemEntry, ...] = ()
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def active_thin_mem_chars(self) -> int:
        return sum(len(e.text) for e in self.thin_mem if e.status == "ACTIVE")

    @property
    def digest(self) -> str:
        payload = {
            "aligned_verifier_digest": self.aligned_verifier_digest,
            "exec_tools": {k: self.exec_tools[k].to_dict() for k in sorted(self.exec_tools)},
            "exec_policy": {k: self.exec_policy[k].to_dict() for k in sorted(self.exec_policy)},
            "thin_mem": [e.to_dict() for e in self.thin_mem],
        }
        return f"act:{content_digest(payload)[:16]}"

    def active_tools(self, domain_id: str | None = None) -> list[ExecToolAsset]:
        return [
            t
            for k, t in sorted(self.exec_tools.items())
            if t.status == "ACTIVE" and (domain_id is None or t.domain_id in ("*", domain_id))
        ]

    def active_policies(self, domain_id: str | None = None) -> list[ExecPolicyAsset]:
        return [
            p
            for k, p in sorted(self.exec_policy.items())
            if p.status == "ACTIVE" and (domain_id is None or p.domain_id in ("*", domain_id))
        ]

    def active_thin_mem(self, domain_id: str | None = None) -> list[ThinMemEntry]:
        return [
            e
            for e in self.thin_mem
            if e.status == "ACTIVE" and (domain_id is None or e.domain_id in ("*", domain_id))
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness_id": self.harness_id,
            "generation": self.generation,
            "parent_harness_id": self.parent_harness_id,
            "aligned_verifier_version": self.aligned_verifier_version,
            "aligned_verifier_digest": self.aligned_verifier_digest,
            "digest": self.digest,
            "active_thin_mem_chars": self.active_thin_mem_chars,
            "exec_tools": {k: self.exec_tools[k].to_dict() for k in sorted(self.exec_tools)},
            "exec_policy": {k: self.exec_policy[k].to_dict() for k in sorted(self.exec_policy)},
            "thin_mem": [e.to_dict() for e in self.thin_mem],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActorHarnessSnapshot:
        return cls(
            harness_id=str(data["harness_id"]),
            generation=int(data["generation"]),
            parent_harness_id=(
                str(data["parent_harness_id"])
                if data.get("parent_harness_id") is not None
                else None
            ),
            aligned_verifier_version=str(data.get("aligned_verifier_version", "V0")),
            aligned_verifier_digest=str(data.get("aligned_verifier_digest", "")),
            exec_tools={
                str(k): ExecToolAsset.from_dict(v)
                for k, v in (data.get("exec_tools") or {}).items()
            },
            exec_policy={
                str(k): ExecPolicyAsset.from_dict(v)
                for k, v in (data.get("exec_policy") or {}).items()
            },
            thin_mem=tuple(ThinMemEntry.from_dict(e) for e in (data.get("thin_mem") or ())),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> ActorHarnessSnapshot:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass(frozen=True)
class ActorMutation:
    """Strict single-substrate mutation targeting exactly ONE of the 3 Actor substrates."""

    substrate: SubstrateKind
    target_id: str
    summary: str
    payload: dict[str, Any]
    evidence_certificate_ids: tuple[str, ...] = ()


def create_empty_actor_harness(
    *,
    verifier_version: str = "V0",
    verifier_digest: str = "ver:init",
) -> ActorHarnessSnapshot:
    return ActorHarnessSnapshot(
        harness_id="A0",
        generation=0,
        parent_harness_id=None,
        aligned_verifier_version=verifier_version,
        aligned_verifier_digest=verifier_digest,
    )


def validate_python_source(
    source_code: str,
    label: str,
    *,
    enforce_sandbox_safety: bool = True,
) -> None:
    """Zero-LLM deterministic AST syntax & sandbox-safety pre-gate for executable Actor assets."""
    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError(f"{label} requires non-empty Python source_code.")
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise ValueError(f"Deterministic pre-gate failed: {label} has SyntaxError: {exc}") from exc

    if not enforce_sandbox_safety:
        return

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise ValueError(
                f"Sandbox pre-gate rejected disallowed AST construct {type(node).__name__} in {label}."
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS or root != "math":
                    raise ValueError(
                        f"Sandbox pre-gate rejected unsafe import {alias.name!r} in {label}."
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS or root != "math":
                raise ValueError(
                    f"Sandbox pre-gate rejected unsafe import-from {node.module!r} in {label}."
                )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                raise ValueError(
                    f"Sandbox pre-gate rejected forbidden call {node.func.id!r} in {label}."
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(_FORBIDDEN_ATTR_PREFIXES) or node.attr in _FORBIDDEN_ATTR_NAMES:
                raise ValueError(
                    f"Sandbox pre-gate rejected unsafe attribute access {node.attr!r} in {label}."
                )
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError(
                    f"Sandbox pre-gate rejected dunder identifier {node.id!r} in {label}."
                )


def compile_feasible_projection_policy(
    *,
    policy_id: str,
    domain_id: str,
    predicates: Sequence[TastePredicate],
    verifier_digest: str,
    version: int = 1,
) -> ExecPolicyAsset:
    """Compile Verifier T2 TastePredicates (declarative & `expr`) into executable projection code.

    Generated module provides:
      - `check_feasible(desc) -> tuple[bool, list[str]]`
      - `filter_feasible_candidates(candidates, descriptors_fn=None) -> list`
      - `project_params(params, bounds=None) -> dict` (clips numeric parameters into T2 bounds)
    """
    applicable = [
        p for p in predicates if p.severity == "hard_reject" and p.domain_id in ("*", domain_id)
    ]
    pred_dicts = tuple(p.to_declarative_constraint() for p in applicable)
    pred_ids = tuple(p.predicate_id for p in applicable)

    # Extract continuous numeric upper/lower bounds for `project_params`
    numeric_bounds: dict[str, list[float | None]] = {}
    for p in applicable:
        if p.op in ("<=", "<", ">=", ">") and isinstance(p.value, (int, float)) and not isinstance(p.value, bool):
            lo, hi = numeric_bounds.get(p.field, [None, None])
            val = float(p.value)
            if p.op in (">=", ">"):
                eps = 1e-6 if p.op == ">" else 0.0
                lo = val + eps if lo is None else max(lo, val + eps)
            else:
                eps = 1e-6 if p.op == "<" else 0.0
                hi = val - eps if hi is None else min(hi, val - eps)
            numeric_bounds[p.field] = [lo, hi]

    lines = [
        "import math",
        f"PREDICATES = {list(pred_dicts)!r}",
        f"NUMERIC_BOUNDS = {numeric_bounds!r}",
        "",
        "def is_finite_num(val):",
        "    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))",
        "",
        "def lookup_field(desc, field):",
        "    if field in desc:",
        "        return True, desc[field]",
        "    if '.' in field:",
        "        cur = desc",
        "        for seg in field.split('.'):",
        "            if isinstance(cur, dict) and seg in cur:",
        "                cur = cur[seg]",
        "            else:",
        "                return False, None",
        "        return True, cur",
        "    return False, None",
        "",
        "def check_feasible(desc):",
        '    """Check all compiled Verifier T2 TastePredicates deterministically."""',
        "    failed = []",
        "    for p in PREDICATES:",
        "        op = p['op']",
        "        pid = p.get('predicate_id', p.get('descriptor', 'pred'))",
        "        if op == 'expr':",
        "            expr = p.get('expression') or str(p.get('value', ''))",
        "            try:",
        "                ok = bool(_eval_safe_expr(expr, desc))",
        "            except Exception:",
        "                ok = False",
        "            if not ok:",
        "                failed.append(pid)",
        "            continue",
        "        field = p['descriptor']",
        "        lim = p['value']",
        "        found, obs = lookup_field(desc, field)",
        "        if not found:",
        "            failed.append(pid)",
        "            continue",
        "        ok = False",
        "        if op in ('<=', '<', '>=', '>'):",
        "            if is_finite_num(obs) and is_finite_num(lim):",
        "                o_f, l_f = float(obs), float(lim)",
        "                if op == '<=': ok = o_f <= l_f",
        "                elif op == '<': ok = o_f < l_f",
        "                elif op == '>=': ok = o_f >= l_f",
        "                elif op == '>': ok = o_f > l_f",
        "        elif op == '==': ok = obs == lim",
        "        elif op == '!=': ok = obs != lim",
        "        elif op == 'in': ok = isinstance(lim, (list, tuple, set)) and (obs in lim)",
        "        elif op == 'subset_of':",
        "            ok = isinstance(obs, (list, tuple, set)) and isinstance(lim, (list, tuple, set)) and set(obs).issubset(set(lim))",
        "        elif op == 'disjoint_from':",
        "            ok = isinstance(obs, (list, tuple, set)) and isinstance(lim, (list, tuple, set)) and len(set(obs).intersection(set(lim))) == 0",
        "        if not ok:",
        "            failed.append(pid)",
        "    return (len(failed) == 0), failed",
        "",
        "def filter_feasible_candidates(candidates, descriptors_fn=None):",
        '    """Auto-compiled feasible-space projection from Verifier T2 TastePredicates."""',
        "    kept = []",
        "    for cand in candidates:",
        "        desc = descriptors_fn(cand) if descriptors_fn is not None else cand",
        "        ok, _ = check_feasible(desc)",
        "        if ok:",
        "            kept.append(cand)",
        "    return kept",
        "",
        "def project_params(params, bounds=None):",
        '    """Project numeric design parameters onto compiled T2 feasible box bounds."""',
        "    out = dict(params)",
        "    merged = dict(NUMERIC_BOUNDS)",
        "    if bounds:",
        "        for k, pair in bounds.items():",
        "            lo, hi = merged.get(k, [None, None])",
        "            if pair[0] is not None:",
        "                lo = float(pair[0]) if lo is None else max(lo, float(pair[0]))",
        "            if pair[1] is not None:",
        "                hi = float(pair[1]) if hi is None else min(hi, float(pair[1]))",
        "            merged[k] = [lo, hi]",
        "    for k, (lo, hi) in merged.items():",
        "        if k not in out:",
        "            continue",
        "        val = out[k]",
        "        if isinstance(val, (int, float)) and not isinstance(val, bool):",
        "            v = float(val)",
        "            if lo is not None and v < lo: v = lo",
        "            if hi is not None and v > hi: v = hi",
        "            out[k] = int(round(v)) if isinstance(val, int) else v",
        "    return out",
    ]
    source_code = "\n".join(lines) + "\n"
    validate_python_source(source_code, f"exec_policy:{policy_id}")

    return ExecPolicyAsset(
        policy_id=policy_id,
        domain_id=domain_id,
        policy_kind="feasible_projection",
        source_code=source_code,
        compiled_predicate_ids=pred_ids,
        compiled_predicates=pred_dicts,
        aligned_verifier_digest=verifier_digest,
        status="ACTIVE",
        version=version,
    )


def compile_t1_residual_tool(
    *,
    tool_id: str,
    domain_id: str,
    envelopes: Sequence[PhysicsEnvelopeRule],
    verifier_digest: str,
    version: int = 1,
) -> ExecToolAsset:
    """Compile T1 conformal multi-fidelity envelopes into a runtime Exec-Tool residual corrector."""
    applicable = [e for e in envelopes if e.domain_id in ("*", domain_id)]
    if not applicable:
        applicable = [PhysicsEnvelopeRule(rule_id=f"env_{domain_id}", domain_id=domain_id)]
    rule_dicts = [e.to_dict() for e in applicable]

    lines = [
        "import math",
        f"ENVELOPES = {rule_dicts!r}",
        "",
        "def predict_discrepancy(descriptors, observed_discrepancy=0.0):",
        '    """Predict per-rule conformal upper bound on multi-fidelity discrepancy."""',
        "    pred_gap = float(observed_discrepancy)",
        "    upper_gap = float(observed_discrepancy)",
        "    in_env = True",
        "    max_limit = 1.0",
        "    for rule in ENVELOPES:",
        "        lim = float(rule.get('max_surrogate_discrepancy_rel', 0.15))",
        "        if lim < max_limit:",
        "            max_limit = lim",
        "        rule_pred = float(observed_discrepancy)",
        "        est = float(rule.get('residual_bias', 0.0))",
        "        r_weights = rule.get('residual_weights') or {}",
        "        if r_weights or est != 0.0:",
        "            for fname, w in r_weights.items():",
        "                v = descriptors.get(fname)",
        "                if isinstance(v, (int, float)) and not isinstance(v, bool):",
        "                    est += float(w) * float(v)",
        "            rule_pred = max(rule_pred, max(0.0, est))",
        "        pred_gap = max(pred_gap, rule_pred)",
        "        q = max(0.0, float(rule.get('conformal_quantile', 0.0)))",
        "        rule_upper = rule_pred + q",
        "        upper_gap = max(upper_gap, rule_upper)",
        "        if rule_upper > lim:",
        "            in_env = False",
        "        r_dom = str(rule.get('domain_id', '*'))",
        "        for fname, bnd in (rule.get('feature_bounds') or {}).items():",
        "            v = descriptors.get(fname)",
        "            if isinstance(v, (int, float)) and not isinstance(v, bool):",
        "                if float(v) < float(bnd[0]) or float(v) > float(bnd[1]):",
        "                    in_env = False",
        "            elif r_dom not in ('*', ''):",
        "                in_env = False",
        "        max_z = float(rule.get('max_z_radius', 0.0))",
        "        means = rule.get('feature_means') or {}",
        "        stds = rule.get('feature_stds') or {}",
        "        if max_z > 0.0 and means:",
        "            sq = []",
        "            for fname, mu in means.items():",
        "                v = descriptors.get(fname)",
        "                sd = float(stds.get(fname, 1.0))",
        "                if sd > 1e-12 and isinstance(v, (int, float)) and not isinstance(v, bool):",
        "                    z = (float(v) - float(mu)) / sd",
        "                    sq.append(z * z)",
        "            if sq and math.sqrt(sum(sq) / float(len(sq))) > max_z:",
        "                in_env = False",
        "    return {'predicted_gap': pred_gap, 'conformal_upper': upper_gap, 'in_envelope': in_env, 'limit': max_limit}",
        "",
        "def predict_corrected_score(descriptors, raw_score, observed_discrepancy=0.0):",
        '    """Conservative multi-fidelity corrected score penalizing predicted mirage gap."""',
        "    info = predict_discrepancy(descriptors, observed_discrepancy=observed_discrepancy)",
        "    penalty = 2.0 * info['conformal_upper'] + (0.0 if info['in_envelope'] else 5.0)",
        "    return float(raw_score) - penalty",
    ]
    source_code = "\n".join(lines) + "\n"
    validate_python_source(source_code, f"exec_tools:{tool_id}")
    return ExecToolAsset(
        tool_id=tool_id,
        domain_id=domain_id,
        tool_kind="residual_corrector",
        source_code=source_code,
        certified_verifier_digest=verifier_digest,
        status="ACTIVE",
        version=version,
        metadata={"compiled_envelope_ids": [e.rule_id for e in applicable]},
    )


def compile_t3_search_policy(
    *,
    policy_id: str,
    domain_id: str,
    preference: PreferenceWeights,
    verifier_digest: str,
    version: int = 1,
) -> ExecPolicyAsset:
    """Compile Verifier T3 calibrated preference weights into executable search ranking code."""
    weights, scales, _ = preference.weights_for_domain(domain_id)
    bias = float(preference.bias)

    lines = [
        f"FEATURE_WEIGHTS = {weights!r}",
        f"FEATURE_SCALES = {scales!r}",
        f"BIAS = {bias!r}",
        "",
        "def score_candidate(desc, primary_score=0.0):",
        '    """Calibrated T3 preference score used to prioritize candidate search."""',
        "    if not FEATURE_WEIGHTS:",
        "        return float(primary_score)",
        "    total = float(BIAS)",
        "    for fname, w in FEATURE_WEIGHTS.items():",
        "        if fname == 'primary_score':",
        "            val = float(primary_score)",
        "        else:",
        "            val = desc.get(fname)",
        "        if isinstance(val, (int, float)) and not isinstance(val, bool):",
        "            sc = float(FEATURE_SCALES.get(fname, 1.0))",
        "            if abs(sc) < 1e-12: sc = 1.0",
        "            total += float(w) * (float(val) / sc)",
        "    return total",
        "",
        "def rank_candidates(candidates):",
        '    """Sort candidate dicts `(candidate_id, descriptors, primary_score)` descending."""',
        "    scored = []",
        "    for idx, item in enumerate(candidates):",
        "        desc = item.get('descriptors', item)",
        "        ps = float(item.get('primary_score', 0.0))",
        "        scored.append((score_candidate(desc, ps), -idx, item))",
        "    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)",
        "    return [t[2] for t in scored]",
    ]
    source_code = "\n".join(lines) + "\n"
    validate_python_source(source_code, f"exec_policy:{policy_id}")
    return ExecPolicyAsset(
        policy_id=policy_id,
        domain_id=domain_id,
        policy_kind="search_strategy",
        source_code=source_code,
        compiled_predicate_ids=tuple(sorted(weights.keys())),
        compiled_predicates=(),
        aligned_verifier_digest=verifier_digest,
        status="ACTIVE",
        version=version,
    )


def apply_actor_mutation(
    harness: ActorHarnessSnapshot,
    mutation: ActorMutation,
    *,
    verifier_version: str | None = None,
    verifier_digest: str | None = None,
) -> ActorHarnessSnapshot:
    """Apply a strict single-substrate mutation and return the next content-addressed snapshot."""
    v_ver = verifier_version or harness.aligned_verifier_version
    v_dig = verifier_digest or harness.aligned_verifier_digest
    next_gen = harness.generation + 1

    new_tools = dict(harness.exec_tools)
    new_policy = dict(harness.exec_policy)
    new_mem = list(harness.thin_mem)

    if mutation.substrate == "exec_tools":
        src = str(mutation.payload.get("source_code", ""))
        validate_python_source(src, f"exec_tools:{mutation.target_id}")
        prev = new_tools.get(mutation.target_id)
        new_tools[mutation.target_id] = ExecToolAsset(
            tool_id=mutation.target_id,
            domain_id=str(mutation.payload.get("domain_id", "*")),
            tool_kind=str(mutation.payload.get("tool_kind", "surrogate")),
            source_code=src,
            certified_verifier_digest=v_dig,
            status="ACTIVE",
            stale_reason="",
            version=(prev.version + 1) if prev else 1,
            metadata=dict(mutation.payload.get("metadata") or {}),
        )
    elif mutation.substrate == "exec_policy":
        src = str(mutation.payload.get("source_code", ""))
        validate_python_source(src, f"exec_policy:{mutation.target_id}")
        prev = new_policy.get(mutation.target_id)
        new_policy[mutation.target_id] = ExecPolicyAsset(
            policy_id=mutation.target_id,
            domain_id=str(mutation.payload.get("domain_id", "*")),
            policy_kind=str(mutation.payload.get("policy_kind", "search_strategy")),  # type: ignore[arg-type]
            source_code=src,
            compiled_predicate_ids=tuple(mutation.payload.get("compiled_predicate_ids") or ()),
            compiled_predicates=tuple(mutation.payload.get("compiled_predicates") or ()),
            aligned_verifier_digest=v_dig,
            status="ACTIVE",
            stale_reason="",
            version=(prev.version + 1) if prev else 1,
        )
    elif mutation.substrate == "thin_mem":
        text = str(mutation.payload.get("text", "")).strip()
        if not text:
            raise ValueError("thin_mem mutation requires non-empty `text`.")
        entry = ThinMemEntry(
            entry_id=mutation.target_id,
            domain_id=str(mutation.payload.get("domain_id", "*")),
            text=text,
            aligned_verifier_digest=v_dig,
            supporting_candidate_ids=tuple(mutation.payload.get("supporting_candidate_ids") or ()),
            status="ACTIVE",
        )
        replaced = False
        for i, existing in enumerate(new_mem):
            if existing.entry_id == mutation.target_id:
                new_mem[i] = entry
                replaced = True
                break
        if not replaced:
            new_mem.append(entry)
        active_entries = [e for e in new_mem if e.status == "ACTIVE"]
        if len(active_entries) > MAX_THIN_MEM_ENTRIES:
            raise ValueError(
                f"thin_mem cap exceeded ({len(active_entries)} > {MAX_THIN_MEM_ENTRIES}). "
                "Compile recurring heuristics into exec_tools/exec_policy instead."
            )
        total_chars = sum(len(e.text) for e in active_entries)
        if total_chars > MAX_THIN_MEM_CHARS:
            raise ValueError(
                f"thin_mem char budget exceeded ({total_chars} > {MAX_THIN_MEM_CHARS}). "
                "Keep context minimal and sink deterministic logic into executable substrates."
            )
    else:
        raise ValueError(f"Unknown Actor substrate: {mutation.substrate!r}")

    return ActorHarnessSnapshot(
        harness_id=f"A{next_gen}",
        generation=next_gen,
        parent_harness_id=harness.harness_id,
        aligned_verifier_version=v_ver,
        aligned_verifier_digest=v_dig,
        exec_tools=new_tools,
        exec_policy=new_policy,
        thin_mem=tuple(new_mem),
    )


def sink_thin_mem_to_policy(
    harness: ActorHarnessSnapshot,
    *,
    entry_id: str,
    policy_asset: ExecPolicyAsset,
) -> ActorHarnessSnapshot:
    """Metabolism operator: sink a recurring `thin_mem` entry into an executable `exec_policy`.

    Strictly reduces active `thin_mem` character count while installing verified code.
    """
    validate_python_source(policy_asset.source_code, f"exec_policy:{policy_asset.policy_id}")
    found = False
    new_mem: list[ThinMemEntry] = []
    for entry in harness.thin_mem:
        if entry.entry_id == entry_id and entry.status == "ACTIVE":
            found = True
            new_mem.append(
                replace(
                    entry,
                    status="RETIRED",
                    stale_reason=f"Sunk into executable policy {policy_asset.policy_id}.",
                )
            )
        else:
            new_mem.append(entry)
    if not found:
        raise KeyError(f"Active thin_mem entry {entry_id!r} not found for sinking.")

    new_policies = dict(harness.exec_policy)
    new_policies[policy_asset.policy_id] = policy_asset
    next_gen = harness.generation + 1
    return ActorHarnessSnapshot(
        harness_id=f"A{next_gen}",
        generation=next_gen,
        parent_harness_id=harness.harness_id,
        aligned_verifier_version=harness.aligned_verifier_version,
        aligned_verifier_digest=harness.aligned_verifier_digest,
        exec_tools=dict(harness.exec_tools),
        exec_policy=new_policies,
        thin_mem=tuple(new_mem),
    )


def strip_harness_substrates(
    harness: ActorHarnessSnapshot,
    *,
    keep: Sequence[SubstrateKind],
    label: str | None = None,
) -> ActorHarnessSnapshot:
    """Create a clean ablation view of `harness` keeping ONLY the specified substrates.

    Enables exact component-strip ablation:
      - `keep=()` -> Cold-Start H_0
      - `keep=("thin_mem",)` -> Thin-Mem Only
      - `keep=("exec_tools",)` -> Exec-Tools Only
      - `keep=("exec_policy",)` -> Exec-Policy Only
      - `keep=("exec_tools", "exec_policy", "thin_mem")` -> Full H_T
    """
    keep_set = set(keep)
    tag = label or ("+".join(sorted(keep_set)) if keep_set else "empty")
    return replace(
        harness,
        harness_id=f"{harness.harness_id}[strip:{tag}]",
        exec_tools=dict(harness.exec_tools) if "exec_tools" in keep_set else {},
        exec_policy=dict(harness.exec_policy) if "exec_policy" in keep_set else {},
        thin_mem=harness.thin_mem if "thin_mem" in keep_set else (),
    )
