"""Deterministic canonical JSON hashing and source-tree digesting."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


def _normalize(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize(asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return {"__bytes_sha256__": hashlib.sha256(obj).hexdigest()}
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float not allowed in canonical digest: {obj}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_normalize(v) for v in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return obj


def canonical_json(obj: Any) -> str:
    """Serialize arbitrary supported structures to deterministic canonical JSON."""
    return json.dumps(
        _normalize(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_digest(obj: Any, prefix: str = "") -> str:
    """Compute a deterministic SHA-256 content digest for any serializable payload."""
    h = sha256_bytes(canonical_json(obj).encode("utf-8"))
    return f"{prefix}:{h}" if prefix else h


def files_digest(paths: Iterable[Path], prefix: str = "tree") -> str:
    """Hash a set of source files by sorted basename + exact file bytes."""
    entries: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for p in paths:
        rp = Path(p).resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if not rp.is_file():
            raise FileNotFoundError(f"Source file missing: {rp}")
        entries.append((rp.name, sha256_bytes(rp.read_bytes())))
    entries.sort(key=lambda item: (item[0], item[1]))
    return content_digest(entries, prefix=prefix)
