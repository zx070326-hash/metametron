"""Domain-agnostic Codex CLI helpers, OOB telemetry parser, and valid-physics ranking (`metron.core.codex_utils`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

DEFAULT_CODEX_BIN = shutil.which("codex") or "codex"

_OOB_COMMAND_TOKENS: tuple[str, ...] = (
    "sealed_witness",
    "blackbox_mcp",
    "benchmark.json",
    "ow_sealed_",
    "generator/engines",
    "verify_candidate.py",
    "tests/test.sh",
    "private/seeds",
    "private/rubric",
    "private/oracles",
)

_SCHEMA_ONLY_MARGIN_KEYS: frozenset[str] = frozenset(
    {"bounds", "schema", "validation", "invalid", "type", "error"}
)
_SCHEMA_REJECTION_PHRASES: tuple[str, ...] = (
    "out of bounds",
    "schema",
    "missing required",
    "unexpected key",
    "must be a json object",
    "must be a finite number",
    "cannot be converted to float",
    "invalid candidate",
)


def _has_broken_code_mode_host(codex_path: Path) -> bool:
    host = codex_path.parent / "codex-code-mode-host"
    return host.is_symlink() and not host.exists()


def default_codex_env() -> dict[str, str]:
    """Return environment with `CODEX_HOME=~/.codex2` when present."""
    env = dict(os.environ)
    if not env.get("CODEX_HOME"):
        codex2_home = Path.home() / ".codex2"
        if codex2_home.is_dir():
            env["CODEX_HOME"] = str(codex2_home)
    return env


def resolve_codex_bin(explicit: str | None = None) -> str:
    """Resolve an intact Codex CLI executable."""
    if explicit and Path(explicit).is_file():
        return explicit
    env_bin = os.environ.get("CODEX_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    candidates: list[Path] = []
    for raw in (
        shutil.which("codex") or "",
        str(Path.home() / ".local" / "bin" / "codex"),
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex",
        DEFAULT_CODEX_BIN,
    ):
        if raw:
            p = Path(raw)
            if p.is_file() and p not in candidates:
                candidates.append(p)
    for p in candidates:
        if not _has_broken_code_mode_host(p):
            return str(p)
    return str(candidates[0]) if candidates else "codex"


def parse_codex_jsonl_events(jsonl_text: str) -> dict[str, Any]:
    """Extract shell command count and OOB telemetry from `codex exec --json` output."""
    shell_commands: list[str] = []
    oob_commands: list[str] = []
    for raw in jsonl_text.splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "command_execution":
                cmd_str = str(item.get("command", ""))
                shell_commands.append(cmd_str)
                low = cmd_str.lower()
                if any(tok in low for tok in _OOB_COMMAND_TOKENS):
                    oob_commands.append(cmd_str)
    return {
        "shell_command_count": len(shell_commands),
        "oob_count": len(oob_commands),
        "oob_commands": oob_commands,
    }


def _finite_rank_float(val: Any, default: float = -1e18) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return default


def _eval_validity_tier(result: Mapping[str, Any]) -> int:
    if not isinstance(result, Mapping) or bool(result.get("error")):
        return 0
    passed = bool(result.get("passed", False))
    metrics = result.get("metrics")
    descriptors = result.get("descriptors")
    margins = result.get("margins")
    has_metrics = isinstance(metrics, Mapping) and len(metrics) > 0
    has_descriptors = isinstance(descriptors, Mapping) and len(descriptors) > 0
    schema_only_margins = (
        isinstance(margins, Mapping)
        and len(margins) > 0
        and all(str(k).strip().lower() in _SCHEMA_ONLY_MARGIN_KEYS for k in margins.keys())
    )
    if passed:
        return 2 if (has_metrics or has_descriptors) else 1
    if schema_only_margins and not has_metrics:
        return 0
    if has_metrics or has_descriptors:
        return 2
    if "metrics" in result or "descriptors" in result:
        return 0
    violations = result.get("violations") or result.get("reasons") or ()
    if isinstance(violations, (list, tuple)):
        vblob = " ".join(str(v).lower() for v in violations)
        if any(phrase in vblob for phrase in _SCHEMA_REJECTION_PHRASES):
            return 0
    if result.get("min_margin") is None and result.get("primary_score") is None:
        return 0
    return 1


def is_valid_physics_eval(result: Mapping[str, Any]) -> bool:
    """Return True iff `result` is a valid physical evaluation rather than a schema/crash rejection."""
    return _eval_validity_tier(result) > 0


def eval_rank_key(result: Mapping[str, Any]) -> tuple[int, int, float, float]:
    """Total ordering key where valid physics evaluations ALWAYS outrank schema/crash rejections."""
    tier = _eval_validity_tier(result)
    passed = 1 if (bool(result.get("passed", False)) and tier > 0) else 0
    p = _finite_rank_float(result.get("primary_score"))
    m = _finite_rank_float(result.get("min_margin"))
    return (1, tier, p, m) if passed else (0, tier, m, p)


# Underscore aliases for internal callers
_default_codex_env = default_codex_env
_resolve_codex_bin = resolve_codex_bin
_parse_codex_jsonl_events = parse_codex_jsonl_events

__all__ = [
    "DEFAULT_CODEX_BIN",
    "_default_codex_env",
    "_parse_codex_jsonl_events",
    "_resolve_codex_bin",
    "default_codex_env",
    "eval_rank_key",
    "is_valid_physics_eval",
    "parse_codex_jsonl_events",
    "resolve_codex_bin",
]
