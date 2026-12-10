"""Domain-Agnostic Universal Meta-Coordinates (`metron.actor.meta_coords`).

Projects ANY task specification (continuous physics, PDE, algorithmic code optimization,
molecular graphs, or external Harbor streams) into a compact set of domain-neutral
structural meta-features so Tier-2 Meta-Skills (`base_v0/skills/`) trigger Zero-Shot
across completely unseen out-of-distribution (OOD) domains.
"""
from __future__ import annotations

import ast
import math
from typing import Any, Mapping, Sequence

UNIVERSAL_META_COORD_KEYS: frozenset[str] = frozenset(
    {
        "schema_dim",
        "has_continuous",
        "has_discrete",
        "has_array",
        "has_code_artifact",
        "has_surrogate",
        "budget_pressure",
        "constraint_count",
        "landscape_roughness",
    }
)

_CODE_PROP_TOKENS: tuple[str, ...] = (
    "code",
    "source_code",
    "solution_code",
    "python_code",
    "script",
    "patch",
    "diff",
    "files",
    "program",
    "smiles",
)


def _walk_schema_types(schema: Any) -> tuple[bool, bool, bool, bool]:
    has_cont = has_disc = has_arr = has_code = False
    if not isinstance(schema, Mapping):
        return (False, False, False, False)
    stype = str(schema.get("type") or "").lower()
    if stype == "number":
        has_cont = True
    elif stype in ("integer", "boolean") or "enum" in schema:
        has_disc = True
    elif stype == "array":
        has_arr = True
    elif stype == "string":
        has_disc = True

    props = schema.get("properties")
    if isinstance(props, Mapping):
        for k, sub in props.items():
            kl = str(k).lower()
            if any(tok == kl or tok in kl for tok in _CODE_PROP_TOKENS):
                has_code = True
            c, d, a, cd = _walk_schema_types(sub)
            has_cont, has_disc, has_arr, has_code = (
                has_cont or c,
                has_disc or d,
                has_arr or a,
                has_code or cd,
            )
    items = schema.get("items")
    if isinstance(items, Mapping):
        c, d, a, cd = _walk_schema_types(items)
        has_cont, has_disc, has_arr, has_code = (
            has_cont or c,
            has_disc or d,
            has_arr or a,
            has_code or cd,
        )
    return (has_cont, has_disc, has_arr, has_code)


def compute_landscape_roughness(margins: Sequence[float]) -> float:
    """Estimate normalized non-smoothness from observed margin sequence (`0.0` if `< 2` probes)."""
    vals = [float(x) for x in margins if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
    if len(vals) < 2:
        return 0.0
    diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    mean_abs_diff = sum(diffs) / len(diffs)
    mean_v = sum(vals) / len(vals)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
    if mean_abs_diff <= 1e-12:
        return 0.0
    return round(min(10.0, mean_abs_diff / max(std_v, 1e-3)), 4)


def extract_universal_meta_coords(
    task_spec: Any,
    *,
    max_calls: int = 10,
    history_margins: Sequence[float] = (),
) -> dict[str, Any]:
    """Compute domain-agnostic structural meta-coordinates available on EVERY Harbor task."""
    schema = getattr(task_spec, "candidate_schema", None)
    schema_map = schema if isinstance(schema, Mapping) else {}
    props = schema_map.get("properties") if isinstance(schema_map.get("properties"), Mapping) else {}
    schema_dim = len(props) if props else (1 if schema_map.get("type") else 0)
    has_cont, has_disc, has_arr, has_code = _walk_schema_types(schema_map)

    meta = getattr(task_spec, "metadata", None)
    meta_map = meta if isinstance(meta, Mapping) else {}
    tags_low = " ".join(str(x).lower() for x in (meta_map.get("tags") or ()))
    if any(tok in tags_low for tok in ("code", "kernel", "patch", "algorithm", "software", "swe", "smiles")):
        has_code = True

    lf_script = getattr(task_spec, "low_fidelity_script", None)
    pack_dir = getattr(task_spec, "domain_pack_dir", None)
    has_surrogate = bool(
        (lf_script is not None and getattr(lf_script, "is_file", lambda: False)())
        or (pack_dir is not None and getattr(pack_dir, "is_dir", lambda: False)())
        or str(getattr(task_spec, "track", "")).lower() == "whitebox_multifidelity"
    )

    t3_axes = meta_map.get("t3_axes")
    req = schema_map.get("required")
    spec_sub = meta_map.get("spec") if isinstance(meta_map.get("spec"), Mapping) else {}
    if isinstance(t3_axes, (list, tuple)) and t3_axes:
        constraint_count = len(t3_axes)
    elif spec_sub:
        constraint_count = len(spec_sub)
    elif isinstance(req, (list, tuple)) and req:
        constraint_count = len(req)
    else:
        constraint_count = 1

    eff_calls = max(1, int(max_calls or 10))
    return {
        "schema_dim": int(schema_dim),
        "has_continuous": bool(has_cont),
        "has_discrete": bool(has_disc),
        "has_array": bool(has_arr),
        "has_code_artifact": bool(has_code),
        "has_surrogate": bool(has_surrogate),
        "budget_pressure": round(float(schema_dim) / float(eff_calls), 4),
        "constraint_count": int(constraint_count),
        "landscape_roughness": compute_landscape_roughness(history_margins),
    }


def is_universal_meta_when_predicate(when_expr: str) -> tuple[bool, list[str]]:
    """Return `(True, [])` iff `when_expr` references ONLY universal meta-coordinates (Zero-Shot OOD safe)."""
    text = str(when_expr or "").strip()
    if not text:
        return (False, ["empty_when_expr"])
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        return (False, [f"syntax_error:{exc}"])
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - {"True", "False", "None", "abs", "min", "max", "len"}
    if not used:
        return (False, ["no_universal_meta_coords_referenced"])
    foreign = sorted(used - UNIVERSAL_META_COORD_KEYS)
    if foreign:
        return (False, [f"domain_specific_coords:{','.join(foreign)}"])
    return (True, [])


__all__ = [
    "UNIVERSAL_META_COORD_KEYS",
    "compute_landscape_roughness",
    "extract_universal_meta_coords",
    "is_universal_meta_when_predicate",
]
