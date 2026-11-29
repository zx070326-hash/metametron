"""Content-Addressed Two-Substrate (Code + Context) Inner-Harness Bundle.

Each inner-harness generation H_k is stored as an immutable, content-addressed
snapshot with strictly separated substrates:
  - code/    : solve.py (orchestration), tools_index.json (Zone B tools), lib/ (*.py)
  - context/ : always.md (hard-capped), triggers/ (selective cards), episodic.jsonl
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, TypeVar

from metron.core.digest import canonical_json, content_digest, sha256_bytes
from metron.core.types import utc_now_iso

if TYPE_CHECKING:
    from metron.outer.protocol import OuterTask

_T = TypeVar("_T")

MutationAxis = Literal[
    "code_tool",
    "code_lib",
    "code_orchestra",
    "context_episodic",
    "context_trigger",
    "context_always",
    "metabolism_prune",
    "metabolism_sink",
]

CODE_AXES: frozenset[str] = frozenset({"code_tool", "code_lib", "code_orchestra"})
CONTEXT_AXES: frozenset[str] = frozenset({"context_episodic", "context_trigger", "context_always"})
METABOLISM_AXES: frozenset[str] = frozenset({"metabolism_prune", "metabolism_sink"})
ALL_MUTATION_AXES: frozenset[str] = CODE_AXES | CONTEXT_AXES | METABOLISM_AXES

DEFAULT_MAX_ALWAYS_CHARS = 2000
DEFAULT_MAX_EPISODIC_ENTRIES = 64

DEFAULT_SOLVE_PY = '''"""Default minimal single-step orchestration entrypoint for an Inner-Harness bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def solve(task: Any, compiled_context: Any, bundle: Any, workdir: Path) -> dict[str, Any]:
    """Minimal single-step runner. Evolve via code_orchestra for multi-stage control flow."""
    lib_modules = bundle.list_lib_modules()
    tools = [t.name for t in bundle.load_tools_index()]
    loaded = list(getattr(compiled_context, "loaded_artifact_ids", ()))
    return {
        "task_id": getattr(task, "task_id", ""),
        "domain": getattr(task, "domain", ""),
        "answer": None,
        "compiled_prompt": getattr(compiled_context, "rendered_prompt", ""),
        "available_lib_modules": lib_modules,
        "tools_available": tools,
        "artifacts_used": loaded,
    }
'''

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your",
    "have", "will", "are", "was", "were", "not", "but", "use", "using",
    "all", "any", "can", "has", "had", "per", "via",
})
_SAFE_IDENT_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SAFE_MODULE_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]{0,63}\Z")

# Allowed payload keys per axis to structurally prevent cross-substrate smuggling
_AXIS_ALLOWED_PAYLOAD_KEYS: dict[str, frozenset[str]] = {
    "code_tool": frozenset({
        "action", "tool_entry", "tool_digest", "name", "domain",
        "envelope", "source_path_or_store", "hits", "cumulative_oracle_saved",
    }),
    "code_lib": frozenset({"action", "source", "code"}),
    "code_orchestra": frozenset({"source", "code"}),
    "context_episodic": frozenset({
        "entry", "entry_id", "task_id", "domain", "fault_codes",
        "signature", "lesson", "evidence_ref", "created_at", "metadata",
    }),
    "context_trigger": frozenset({
        "action", "trigger", "trigger_id", "match_domains",
        "match_faults", "match_keywords", "body", "evidence_refs", "hits",
    }),
    "context_always": frozenset({"content", "text", "mode"}),
    "metabolism_prune": frozenset({
        "prune_trigger_ids", "trigger_id", "prune_tool_digests",
        "prune_tool_names", "new_always_text", "prune_episodic_ids",
    }),
    "metabolism_sink": frozenset({
        "lib_name", "source", "code", "remove_trigger_ids", "new_always_text",
        "remove_always_substrings", "remove_episodic_ids", "remove_episodic_signatures",
    }),
}


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 2 and t not in _STOPWORDS}


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _str_tuple(values: Sequence[Any]) -> tuple[str, ...]:
    return tuple(str(x) for x in values)


def _to_json_dict(obj: Any) -> dict[str, Any]:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(obj).items()}


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_module_from_path(unique_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip_affixes(value: str, prefixes: tuple[str, ...], suffixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    for suffix in suffixes:
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value


def _validate_gen_id(gen_id: str) -> str:
    if not isinstance(gen_id, str) or _has_control_chars(gen_id):
        raise ValueError(f"Unsafe gen_id (must be a clean printable identifier): {gen_id!r}")
    if ".." in gen_id or "/" in gen_id or "\\" in gen_id or not _SAFE_IDENT_RE.fullmatch(gen_id):
        raise ValueError(
            f"Unsafe gen_id {gen_id!r}: must match {_SAFE_IDENT_RE.pattern} without path separators or '..'."
        )
    return gen_id


def _sanitize_target(target: str) -> str:
    if not isinstance(target, str) or _has_control_chars(target):
        raise ValueError(f"Unsafe or control-character mutation_target: {target!r}")
    cleaned = target.strip()
    if not cleaned or cleaned.startswith((".", "/")) or ".." in cleaned or "\\" in cleaned:
        raise ValueError(f"Unsafe or empty mutation_target: {target!r}")
    return cleaned


def _normalize_lib_module_name(target: str) -> str:
    cleaned = _strip_affixes(_sanitize_target(target), ("code/lib/", "lib/"), (".py",))
    if "/" in cleaned or not _SAFE_MODULE_RE.fullmatch(cleaned):
        raise ValueError(
            f"code_lib target must be a single valid Python module name, got {target!r}"
        )
    return cleaned


def _normalize_trigger_id(target: str) -> str:
    cleaned = _strip_affixes(
        _sanitize_target(target), ("context/triggers/", "triggers/"), (".json", ".md")
    )
    if "/" in cleaned or not _SAFE_IDENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid trigger_id target: {target!r}")
    return cleaned


def _normalized_trigger_predicates(card: TriggerCard) -> tuple[list[str], list[str], list[str]]:
    return (
        [d.strip().lower() for d in card.match_domains if d.strip()],
        [f.strip().upper() for f in card.match_faults if f.strip()],
        [k.strip().lower() for k in card.match_keywords if k.strip()],
    )


def _has_selective_trigger_condition(card: TriggerCard) -> bool:
    """Return True iff card has at least one non-empty, non-wildcard match predicate.

    Prevents bypassing context/always.md max_always_chars via match_domains=['*']
    or whitespace-only predicates.
    """
    domains, faults, keywords = _normalized_trigger_predicates(card)
    return bool(any(d != "*" for d in domains) or faults or keywords)


@dataclass(frozen=True)
class ToolIndexEntry:
    tool_digest: str
    name: str
    domain: str
    envelope: dict[str, Any] = field(default_factory=dict)
    source_path_or_store: str = ""
    hits: int = 0
    cumulative_oracle_saved: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "hits", int(self.hits))
        object.__setattr__(self, "cumulative_oracle_saved", float(self.cumulative_oracle_saved))

    def to_dict(self) -> dict[str, Any]:
        return _to_json_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolIndexEntry:
        return cls(
            tool_digest=str(data["tool_digest"]),
            name=str(data["name"]),
            domain=str(data.get("domain", "")),
            envelope=dict(data.get("envelope", {})),
            source_path_or_store=str(data.get("source_path_or_store", "")),
            hits=int(data.get("hits", 0)),
            cumulative_oracle_saved=float(data.get("cumulative_oracle_saved", 0.0)),
        )


@dataclass(frozen=True)
class TriggerCard:
    trigger_id: str
    match_domains: tuple[str, ...] = ()
    match_faults: tuple[str, ...] = ()
    match_keywords: tuple[str, ...] = ()
    body: str = ""
    evidence_refs: tuple[str, ...] = ()
    hits: int = 0

    def __post_init__(self) -> None:
        for attr in ("match_domains", "match_faults", "match_keywords", "evidence_refs"):
            object.__setattr__(self, attr, _str_tuple(getattr(self, attr)))
        object.__setattr__(self, "hits", int(self.hits))

    def to_dict(self) -> dict[str, Any]:
        return _to_json_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TriggerCard:
        return cls(
            trigger_id=str(data["trigger_id"]),
            match_domains=_str_tuple(data.get("match_domains", ())),
            match_faults=_str_tuple(data.get("match_faults", ())),
            match_keywords=_str_tuple(data.get("match_keywords", ())),
            body=str(data.get("body", "")),
            evidence_refs=_str_tuple(data.get("evidence_refs", ())),
            hits=int(data.get("hits", 0)),
        )


@dataclass(frozen=True)
class EpisodicEntry:
    entry_id: str
    task_id: str
    domain: str
    fault_codes: tuple[str, ...] = ()
    signature: str = ""
    lesson: str = ""
    evidence_ref: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fault_codes", _str_tuple(self.fault_codes))

    def to_dict(self) -> dict[str, Any]:
        out = _to_json_dict(self)
        if not out["metadata"]:
            out.pop("metadata")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodicEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            task_id=str(data.get("task_id", "")),
            domain=str(data.get("domain", "")),
            fault_codes=_str_tuple(data.get("fault_codes", ())),
            signature=str(data.get("signature", "")),
            lesson=str(data.get("lesson", "")),
            evidence_ref=str(data.get("evidence_ref", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class BundleManifest:
    gen_id: str
    bundle_digest: str
    parent_bundle_digest: str | None
    mutation_axis: str | None
    mutation_target: str | None
    mutation_summary: str
    ratchet_revision_id: str | None
    created_at: str = field(default_factory=utc_now_iso)
    max_always_chars: int = DEFAULT_MAX_ALWAYS_CHARS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BundleManifest:
        opt = lambda k: str(data[k]) if data.get(k) is not None else None  # noqa: E731
        return cls(
            gen_id=str(data["gen_id"]),
            bundle_digest=str(data["bundle_digest"]),
            parent_bundle_digest=opt("parent_bundle_digest"),
            mutation_axis=opt("mutation_axis"),
            mutation_target=opt("mutation_target"),
            mutation_summary=str(data.get("mutation_summary", "")),
            ratchet_revision_id=opt("ratchet_revision_id"),
            created_at=str(data.get("created_at", utc_now_iso())),
            max_always_chars=int(data.get("max_always_chars", DEFAULT_MAX_ALWAYS_CHARS)),
        )


@dataclass(frozen=True)
class CompiledContext:
    always_text: str
    active_triggers: tuple[TriggerCard, ...]
    retrieved_episodic: tuple[EpisodicEntry, ...]
    rendered_prompt: str
    total_chars: int
    loaded_artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class HarnessMutation:
    """Atomic single-factor mutation targeting one substrate unit (or atomic metabolism)."""

    mutation_axis: MutationAxis
    mutation_target: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    ratchet_revision_id: str | None = None
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mutation_axis not in ALL_MUTATION_AXES:
            raise ValueError(
                f"Invalid mutation_axis {self.mutation_axis!r}. "
                f"Allowed axes: {sorted(ALL_MUTATION_AXES)}"
            )
        object.__setattr__(self, "evidence_refs", _str_tuple(self.evidence_refs))


def _iter_substrate_files(bundle_dir: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for sub in ("code", "context"):
        sub_dir = bundle_dir / sub
        if not sub_dir.exists():
            continue
        for p in sub_dir.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                items.append((p.relative_to(bundle_dir).as_posix(), p))
    items.sort(key=lambda item: item[0])
    return items


def _snapshot_hashes(bundle_dir: Path) -> dict[str, str]:
    return {rel: sha256_bytes(path.read_bytes()) for rel, path in _iter_substrate_files(bundle_dir)}


def compute_bundle_digest(bundle_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over canonicalized contents of code/ + context/."""
    return content_digest(sorted(_snapshot_hashes(bundle_dir).items()))


def _load_trigger_file(path: Path) -> TriggerCard:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return TriggerCard.from_dict(json.loads(raw))
    # Markdown-with-JSON-header support: JSON object on top, followed by body text
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        meta, end_idx = json.JSONDecoder().raw_decode(stripped)
        if isinstance(meta, dict):
            merged = dict(meta)
            body_rest = stripped[end_idx:].strip()
            if not merged.get("body") and body_rest:
                merged["body"] = body_rest
            merged.setdefault("trigger_id", path.stem)
            return TriggerCard.from_dict(merged)
    raise ValueError(f"Unsupported trigger card format in {path}")


def _write_tools_index(path: Path, entries: list[ToolIndexEntry]) -> None:
    entries_sorted = sorted(entries, key=lambda e: (e.domain, e.name, e.tool_digest))
    _write_json(path, [e.to_dict() for e in entries_sorted])


def _write_episodic(path: Path, entries: list[EpisodicEntry]) -> None:
    lines = [canonical_json(e.to_dict()) for e in entries]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _unlink_trigger_files(triggers_dir: Path, tid: str) -> bool:
    removed = False
    for ext in (".json", ".md"):
        p = triggers_dir / f"{tid}{ext}"
        if p.is_file():
            p.unlink()
            removed = True
    return removed


def _write_trigger(triggers_dir: Path, card: TriggerCard) -> None:
    tid = _normalize_trigger_id(card.trigger_id)
    if card.trigger_id != tid:
        card = replace(card, trigger_id=tid)
    triggers_dir.mkdir(parents=True, exist_ok=True)
    # Remove any legacy .md card with same trigger_id to keep one canonical file
    md_path = triggers_dir / f"{tid}.md"
    if md_path.exists():
        md_path.unlink()
    _write_json(triggers_dir / f"{tid}.json", card.to_dict())


def _finalize_staged_bundle(stage: Path, bundles_root: Path, manifest: BundleManifest) -> HarnessBundle:
    _write_json(stage / "manifest.json", manifest.to_dict())
    final_dir = (bundles_root / f"{manifest.gen_id}_{manifest.bundle_digest[:12]}").resolve()
    if final_dir.parent != bundles_root.resolve():
        raise ValueError(f"Bundle directory escaped bundles_root: {final_dir}")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(stage, final_dir)
    return HarnessBundle(final_dir, manifest)


class HarnessBundle:
    """Immutable view over one content-addressed Two-Substrate Inner-Harness H_k."""

    def __init__(self, root_dir: Path, manifest: BundleManifest) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.manifest = manifest

    @classmethod
    def load(cls, bundle_dir: Path | str) -> HarnessBundle:
        bdir = Path(bundle_dir).resolve()
        manifest_path = bdir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in bundle directory: {bdir}")
        return cls(bdir, BundleManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8"))))

    @property
    def gen_id(self) -> str:
        return self.manifest.gen_id

    @property
    def bundle_digest(self) -> str:
        return self.manifest.bundle_digest

    @property
    def max_always_chars(self) -> int:
        return self.manifest.max_always_chars

    @property
    def code_dir(self) -> Path:
        return self.root_dir / "code"

    @property
    def lib_dir(self) -> Path:
        return self.code_dir / "lib"

    @property
    def solve_path(self) -> Path:
        return self.code_dir / "solve.py"

    @property
    def tools_index_path(self) -> Path:
        return self.code_dir / "tools_index.json"

    @property
    def context_dir(self) -> Path:
        return self.root_dir / "context"

    @property
    def always_path(self) -> Path:
        return self.context_dir / "always.md"

    @property
    def triggers_dir(self) -> Path:
        return self.context_dir / "triggers"

    @property
    def episodic_path(self) -> Path:
        return self.context_dir / "episodic.jsonl"

    def verify_integrity(self) -> bool:
        return compute_bundle_digest(self.root_dir) == self.manifest.bundle_digest

    def read_always(self) -> str:
        return self.always_path.read_text(encoding="utf-8") if self.always_path.is_file() else ""

    def read_solve(self) -> str:
        return self.solve_path.read_text(encoding="utf-8") if self.solve_path.is_file() else ""

    def load_tools_index(self) -> list[ToolIndexEntry]:
        if not self.tools_index_path.is_file():
            return []
        raw = json.loads(self.tools_index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("tools_index.json must contain a JSON list.")
        return [ToolIndexEntry.from_dict(item) for item in raw]

    def load_triggers(self) -> list[TriggerCard]:
        if not self.triggers_dir.is_dir():
            return []
        cards = [
            _load_trigger_file(p)
            for p in sorted(self.triggers_dir.iterdir())
            if p.is_file() and p.suffix in (".json", ".md")
        ]
        cards.sort(key=lambda c: c.trigger_id)
        return cards

    def load_episodic(self) -> list[EpisodicEntry]:
        if not self.episodic_path.is_file():
            return []
        return [
            EpisodicEntry.from_dict(json.loads(s))
            for line in self.episodic_path.read_text(encoding="utf-8").splitlines()
            if (s := line.strip())
        ]

    def list_lib_modules(self) -> list[str]:
        if not self.lib_dir.is_dir():
            return []
        return sorted(p.stem for p in self.lib_dir.glob("*.py") if p.is_file() and not p.name.startswith("_"))

    def load_lib_module(self, module_name: str) -> ModuleType:
        mod_stem = _normalize_lib_module_name(module_name)
        mod_path = self.lib_dir / f"{mod_stem}.py"
        if not mod_path.is_file():
            raise FileNotFoundError(f"Module '{mod_stem}' not found in bundle lib dir: {self.lib_dir}")
        return _load_module_from_path(f"_metron_outer_lib_{self.bundle_digest[:12]}_{mod_stem}", mod_path)

    def load_solve_callable(self) -> Callable[..., Any]:
        if not self.solve_path.is_file():
            raise FileNotFoundError(f"Missing solve.py in bundle: {self.solve_path}")
        module = _load_module_from_path(f"_metron_outer_solve_{self.bundle_digest[:12]}", self.solve_path)
        fn = getattr(module, "solve", None)
        if not callable(fn):
            raise AttributeError(f"{self.solve_path} must define a callable 'solve(...)'.")
        return fn

    def context_total_chars(self) -> int:
        return (
            len(self.read_always())
            + sum(len(c.body) for c in self.load_triggers())
            + sum(len(e.lesson) for e in self.load_episodic())
        )

    def compile_context(
        self,
        task: OuterTask | Mapping[str, Any],
        active_faults: Sequence[str] = (),
        max_triggers: int = 3,
        max_episodic: int = 5,
    ) -> CompiledContext:
        """Selectively compile context for one task without dumping full memory."""
        get = task.get if isinstance(task, Mapping) else (lambda k, d=None: getattr(task, k, d))
        task_domain = str(get("domain", "")).strip().lower()
        task_prompt = str(get("prompt", ""))
        task_deps = _str_tuple(get("dependencies", ()) or ())
        task_meta = dict(get("metadata", {}) or {})

        fault_set = {str(f).strip().upper() for f in active_faults if str(f).strip()}
        if isinstance(meta_faults := task_meta.get("active_faults", ()), (list, tuple, set)):
            fault_set.update(str(f).strip().upper() for f in meta_faults if str(f).strip())

        prompt_lower = task_prompt.lower()
        task_tokens = _tokenize(task_prompt)
        if isinstance(meta_tags := task_meta.get("keywords", ()), (list, tuple, set)):
            for tag in meta_tags:
                tag_s = str(tag)
                task_tokens.update(_tokenize(tag_s))
                prompt_lower += " " + tag_s.lower()

        # 1. Selective trigger matching
        scored_triggers: list[tuple[int, str, TriggerCard]] = []
        for card in self.load_triggers():
            if not _has_selective_trigger_condition(card):
                continue
            clean_domains, clean_faults, clean_keywords = _normalized_trigger_predicates(card)
            if clean_domains and "*" not in clean_domains and task_domain not in clean_domains:
                continue
            fault_matches = len(fault_set & set(clean_faults)) if clean_faults else 0
            if clean_faults and fault_matches == 0:
                continue
            kw_matches = sum(
                1 for kw in clean_keywords
                if kw in prompt_lower or ((toks := _tokenize(kw)) and toks <= task_tokens)
            )
            if clean_keywords and kw_matches == 0:
                continue
            score = 4 * fault_matches + 2 * kw_matches + (1 if clean_domains else 0)
            scored_triggers.append((score, card.trigger_id, card))

        scored_triggers.sort(key=lambda item: (-item[0], item[1]))
        active_triggers = tuple(c for _, _, c in scored_triggers[: max(0, int(max_triggers))])

        # 2. Selective episodic memory retrieval
        scored_episodic: list[tuple[int, int, EpisodicEntry]] = []
        for idx, entry in enumerate(self.load_episodic()):
            entry_domain = entry.domain.strip().lower()
            entry_faults = {f.strip().upper() for f in entry.fault_codes if f.strip()}
            fault_overlap = len(fault_set & entry_faults)
            dep_match = 1 if (entry.task_id and entry.task_id in task_deps) else 0
            domain_match = 1 if (entry_domain and task_domain and entry_domain == task_domain) else 0
            if entry_domain and task_domain and entry_domain != task_domain and not (fault_overlap or dep_match):
                continue
            token_overlap = len(task_tokens & _tokenize(f"{entry.signature} {entry.lesson}"))
            if not (fault_overlap or dep_match or token_overlap):
                continue
            score = 5 * fault_overlap + 4 * dep_match + 2 * token_overlap + domain_match
            scored_episodic.append((score, idx, entry))

        scored_episodic.sort(key=lambda item: (-item[0], -item[1]))
        retrieved_episodic = tuple(e for _, _, e in scored_episodic[: max(0, int(max_episodic))])

        # 3. Assemble rendered context prompt and loaded artifact IDs
        always_text = self.read_always()
        sections: list[str] = []
        loaded_ids: list[str] = []
        if always_text.strip():
            sections.append(f"[ALWAYS]\n{always_text.strip()}")
            loaded_ids.append("context:always")
        if active_triggers:
            sections.append("\n\n".join(f"[TRIGGER:{c.trigger_id}]\n{c.body.strip()}" for c in active_triggers))
            loaded_ids.extend(f"trigger:{c.trigger_id}" for c in active_triggers)
        if retrieved_episodic:
            sections.append(
                "\n\n".join(f"[EPISODIC:{e.entry_id}|sig={e.signature}]\n{e.lesson.strip()}" for e in retrieved_episodic)
            )
            loaded_ids.extend(f"episodic:{e.entry_id}" for e in retrieved_episodic)

        rendered_prompt = "\n\n".join(sections)
        return CompiledContext(
            always_text=always_text,
            active_triggers=active_triggers,
            retrieved_episodic=retrieved_episodic,
            rendered_prompt=rendered_prompt,
            total_chars=len(rendered_prompt),
            loaded_artifact_ids=tuple(loaded_ids),
        )


def create_empty_bundle(
    out_root: Path | str,
    gen_id: str = "gen_0000",
    max_always_chars: int = DEFAULT_MAX_ALWAYS_CHARS,
) -> HarnessBundle:
    """Materialize a clean, empty H_0 Two-Substrate bundle snapshot."""
    gen_id = _validate_gen_id(gen_id)
    if max_always_chars <= 0:
        raise ValueError(f"max_always_chars must be positive, got {max_always_chars}")
    bundles_root = Path(out_root).resolve() / "bundles"
    bundles_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(bundles_root)) as tmp:
        stage = Path(tmp)
        (stage / "code" / "lib").mkdir(parents=True, exist_ok=True)
        (stage / "context" / "triggers").mkdir(parents=True, exist_ok=True)
        (stage / "code" / "solve.py").write_text(DEFAULT_SOLVE_PY, encoding="utf-8")
        (stage / "code" / "tools_index.json").write_text("[]\n", encoding="utf-8")
        (stage / "context" / "always.md").write_text("", encoding="utf-8")
        (stage / "context" / "episodic.jsonl").write_text("", encoding="utf-8")

        manifest = BundleManifest(
            gen_id=gen_id,
            bundle_digest=compute_bundle_digest(stage),
            parent_bundle_digest=None,
            mutation_axis=None,
            mutation_target=None,
            mutation_summary="Initial empty Two-Substrate Inner-Harness (H_0)",
            ratchet_revision_id=None,
            max_always_chars=max_always_chars,
        )
        return _finalize_staged_bundle(stage, bundles_root, manifest)


def _validate_payload_keys(mutation: HarnessMutation) -> None:
    if not isinstance(mutation.payload, Mapping):
        raise ValueError("HarnessMutation.payload must be a mapping.")
    allowed = _AXIS_ALLOWED_PAYLOAD_KEYS[mutation.mutation_axis]
    unknown = sorted(set(mutation.payload.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Single-factor violation for axis '{mutation.mutation_axis}': "
            f"disallowed/cross-substrate payload keys {unknown}. Allowed keys: {sorted(allowed)}."
        )


def _validate_python_source(source: str, label: str, *, require_solve_fn: bool = False) -> None:
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{label} must be non-empty Python source code.")
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        raise ValueError(f"{label} failed Python AST syntax check: {exc}") from exc
    if require_solve_fn and not any(
        isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body
    ):
        raise ValueError("code/solve.py must define a top-level 'def solve(...)' function.")


def _extract_source(payload: Mapping[str, Any], err_msg: str) -> str:
    source = payload.get("source", payload.get("code"))
    if not isinstance(source, str):
        raise ValueError(err_msg)
    return source


def _coerce_record(
    payload: Mapping[str, Any], nested_key: str, cls: type[_T], defaults: Mapping[str, Any]
) -> _T:
    raw = payload.get(nested_key)
    if isinstance(raw, cls):
        return raw
    src = raw if isinstance(raw, Mapping) else payload
    return cls.from_dict({**defaults, **src})  # type: ignore[attr-defined]


def _check_always_cap(length: int, max_always_chars: int) -> None:
    if length > max_always_chars:
        raise ValueError(
            f"context/always.md length ({length}) exceeds hard cap max_always_chars={max_always_chars}."
        )


def _diff_substrates(
    base_hashes: dict[str, str], cand_hashes: dict[str, str]
) -> tuple[list[str], list[str]]:
    changed_code: list[str] = []
    changed_context: list[str] = []
    for k in sorted(set(base_hashes) | set(cand_hashes)):
        if base_hashes.get(k) != cand_hashes.get(k):
            if k.startswith("code/"):
                changed_code.append(k)
            elif k.startswith("context/"):
                changed_context.append(k)
    return changed_code, changed_context


def extract_episodic_entry(mutation: HarnessMutation) -> EpisodicEntry:
    """Extract an EpisodicEntry from a `context_episodic` HarnessMutation."""
    if mutation.mutation_axis != "context_episodic":
        raise ValueError(
            f"extract_episodic_entry expects axis 'context_episodic', got {mutation.mutation_axis!r}."
        )
    target = _sanitize_target(mutation.mutation_target)
    return _coerce_record(mutation.payload, "entry", EpisodicEntry, {"entry_id": target})


def validate_lightweight_episodic(
    base_bundle: HarnessBundle,
    mutation: HarnessMutation,
    *,
    max_episodic_entries: int = DEFAULT_MAX_EPISODIC_ENTRIES,
) -> tuple[bool, str]:
    """Validate lightweight episodic admission: schema, evidence_ref, (domain, signature) dedup, and cap."""
    if mutation.mutation_axis != "context_episodic":
        return False, f"expected axis 'context_episodic', got '{mutation.mutation_axis}'"
    if int(max_episodic_entries) <= 0:
        return False, f"max_episodic_entries must be positive, got {max_episodic_entries}"
    try:
        _validate_payload_keys(mutation)
        _sanitize_target(mutation.mutation_target)
        raw_entry = mutation.payload.get("entry")
        src_map = raw_entry if isinstance(raw_entry, Mapping) else mutation.payload
        if "fault_codes" in src_map and isinstance(src_map["fault_codes"], (str, bytes)):
            return False, "invalid_episodic_schema: 'fault_codes' must be a sequence of strings, not a bare string"
        if "metadata" in src_map and not isinstance(src_map["metadata"], Mapping):
            return False, "invalid_episodic_schema: 'metadata' must be a mapping"
        entry = extract_episodic_entry(mutation)
    except (ValueError, TypeError, KeyError) as exc:
        return False, f"invalid_episodic_schema: {exc}"

    for field_name, code, msg in (
        ("entry_id", "missing_entry_id", "episodic entry requires non-empty 'entry_id'"),
        ("lesson", "missing_lesson", "episodic entry requires non-empty 'lesson'"),
        ("signature", "missing_signature", "lightweight episodic requires non-empty 'signature'"),
        ("evidence_ref", "missing_evidence_ref", "lightweight episodic requires non-empty 'evidence_ref'"),
    ):
        if not getattr(entry, field_name).strip():
            return False, f"{code}: {msg}"

    existing = base_bundle.load_episodic()
    if len(existing) >= int(max_episodic_entries):
        return False, f"episodic_cap_exceeded: {len(existing)} >= max_episodic_entries={max_episodic_entries}"
    if any(e.entry_id == entry.entry_id for e in existing):
        return False, f"duplicate_entry_id: '{entry.entry_id}' already exists"

    cand_key = (entry.domain.strip().lower(), entry.signature.strip().lower())
    for e in existing:
        if (e.domain.strip().lower(), e.signature.strip().lower()) == cand_key:
            return (
                False,
                f"duplicate_domain_signature: ({cand_key[0]!r}, {cand_key[1]!r}) already logged in '{e.entry_id}'",
            )
    return True, "ok"


def _mutate_code_tool(stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any]) -> None:
    action = str(payload.get("action", "upsert")).lower()
    tools = stage_bundle.load_tools_index()
    if action == "remove":
        new_tools = [t for t in tools if t.tool_digest != target and t.name != target]
        removed_count = len(tools) - len(new_tools)
        if removed_count == 0:
            raise ValueError(f"code_tool remove target not found: {target!r}")
        if removed_count != 1:
            raise ValueError(f"code_tool must touch exactly ONE tool entry, matched {removed_count}")
    elif action == "upsert":
        entry = _coerce_record(payload, "tool_entry", ToolIndexEntry, {"tool_digest": target, "name": target})
        if target not in (entry.tool_digest, entry.name):
            raise ValueError(
                f"code_tool mutation_target {target!r} does not match tool entry ({entry.tool_digest!r}, {entry.name!r})"
            )
        new_tools = [entry if t.tool_digest == entry.tool_digest else t for t in tools]
        if not any(t.tool_digest == entry.tool_digest for t in tools):
            new_tools.append(entry)
    else:
        raise ValueError(f"Unsupported code_tool action: {action!r}")
    _write_tools_index(stage_bundle.tools_index_path, new_tools)


def _mutate_code_lib(stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any]) -> None:
    mod_name = _normalize_lib_module_name(target)
    mod_path = stage_bundle.lib_dir / f"{mod_name}.py"
    action = str(payload.get("action", "write")).lower()
    if action == "delete":
        if not mod_path.is_file():
            raise ValueError(f"code_lib delete target does not exist: {mod_name}.py")
        mod_path.unlink()
    elif action == "write":
        source = _extract_source(payload, "code_lib write requires string 'source' (or 'code').")
        _validate_python_source(source, f"code/lib/{mod_name}.py")
        mod_path.write_text(source, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported code_lib action: {action!r}")


def _mutate_code_orchestra(stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any]) -> None:
    if target not in ("solve", "solve.py", "code/solve.py"):
        raise ValueError(f"code_orchestra may only edit code/solve.py, got target {target!r}")
    source = _extract_source(payload, "code_orchestra requires string 'source' (or 'code').")
    _validate_python_source(source, "code/solve.py", require_solve_fn=True)
    stage_bundle.solve_path.write_text(source, encoding="utf-8")


def _mutate_context_episodic(
    stage_bundle: HarnessBundle, mutation: HarnessMutation, max_episodic_entries: int | None
) -> None:
    existing_entries = stage_bundle.load_episodic()
    if max_episodic_entries is not None and len(existing_entries) >= int(max_episodic_entries):
        raise ValueError(
            f"context/episodic.jsonl reached max_episodic_entries={max_episodic_entries}; "
            "prune or sink before adding new episodic entries."
        )
    entry = extract_episodic_entry(mutation)
    if not entry.lesson.strip():
        raise ValueError("context_episodic entry must include a non-empty 'lesson'.")
    if any(e.entry_id == entry.entry_id for e in existing_entries):
        raise ValueError(f"context_episodic is append-only; duplicate entry_id {entry.entry_id!r}")
    existing_entries.append(entry)
    _write_episodic(stage_bundle.episodic_path, existing_entries)


def _mutate_context_trigger(stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any]) -> None:
    tid = _normalize_trigger_id(target)
    action = str(payload.get("action", "upsert")).lower()
    if action == "delete":
        if not _unlink_trigger_files(stage_bundle.triggers_dir, tid):
            raise ValueError(f"context_trigger delete target not found: {tid!r}")
    elif action == "upsert":
        card = _coerce_record(payload, "trigger", TriggerCard, {"trigger_id": tid})
        if _normalize_trigger_id(card.trigger_id) != tid:
            raise ValueError(f"context_trigger target {tid!r} mismatches trigger_id {card.trigger_id!r}")
        card = replace(
            card,
            trigger_id=tid,
            match_domains=tuple(d.strip() for d in card.match_domains if d.strip()),
            match_faults=tuple(f.strip() for f in card.match_faults if f.strip()),
            match_keywords=tuple(k.strip() for k in card.match_keywords if k.strip()),
        )
        if not card.body.strip():
            raise ValueError("context_trigger card must have non-empty 'body'.")
        if not _has_selective_trigger_condition(card):
            raise ValueError(
                "context_trigger card must specify at least one selective non-wildcard "
                "match condition (specific match_domains, match_faults, or match_keywords)."
            )
        _write_trigger(stage_bundle.triggers_dir, card)
    else:
        raise ValueError(f"Unsupported context_trigger action: {action!r}")


def _mutate_context_always(
    stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any], max_always_chars: int
) -> None:
    if target not in ("always", "always.md", "context/always.md"):
        raise ValueError(f"context_always may only edit context/always.md, got target {target!r}")
    text = payload.get("content", payload.get("text"))
    if not isinstance(text, str):
        raise ValueError("context_always requires string 'content' (or 'text').")
    mode = str(payload.get("mode", "replace")).lower()
    if mode == "append":
        cur = stage_bundle.read_always()
        new_text = (cur.rstrip() + "\n\n" + text.strip()).strip() if cur.strip() else text
    elif mode == "replace":
        new_text = text
    else:
        raise ValueError(f"Unsupported context_always mode: {mode!r}")
    _check_always_cap(len(new_text), max_always_chars)
    stage_bundle.always_path.write_text(new_text, encoding="utf-8")


def _mutate_metabolism_prune(stage_bundle: HarnessBundle, payload: Mapping[str, Any]) -> None:
    prune_triggers = list(payload.get("prune_trigger_ids", ()))
    if payload.get("trigger_id"):
        prune_triggers.append(str(payload["trigger_id"]))
    prune_tool_digests = {str(x) for x in payload.get("prune_tool_digests", ())}
    prune_tool_names = {str(x) for x in payload.get("prune_tool_names", ())}
    prune_episodic_ids = {str(x) for x in payload.get("prune_episodic_ids", ())}
    new_always_text = payload.get("new_always_text")

    touches_code = bool(prune_tool_digests or prune_tool_names)
    touches_context = bool(prune_triggers or prune_episodic_ids or new_always_text is not None)
    if touches_code and touches_context:
        raise ValueError("metabolism_prune cannot mix code tool deletions and context deletions in one step.")
    if not touches_code and not touches_context:
        raise ValueError("metabolism_prune requires at least one prune target.")

    if touches_code:
        tools = stage_bundle.load_tools_index()
        kept = [t for t in tools if t.tool_digest not in prune_tool_digests and t.name not in prune_tool_names]
        if len(kept) >= len(tools):
            raise ValueError("metabolism_prune did not remove any existing tool.")
        _write_tools_index(stage_bundle.tools_index_path, kept)
        return

    for raw_tid in prune_triggers:
        tid = _normalize_trigger_id(str(raw_tid))
        if not _unlink_trigger_files(stage_bundle.triggers_dir, tid):
            raise ValueError(f"metabolism_prune trigger not found: {tid!r}")

    if prune_episodic_ids:
        entries = stage_bundle.load_episodic()
        kept_entries = [e for e in entries if e.entry_id not in prune_episodic_ids]
        if len(kept_entries) >= len(entries):
            raise ValueError("metabolism_prune did not remove any episodic entry.")
        _write_episodic(stage_bundle.episodic_path, kept_entries)

    if new_always_text is not None:
        if not isinstance(new_always_text, str):
            raise ValueError("new_always_text must be a string.")
        old_always = stage_bundle.read_always()
        if len(new_always_text) >= len(old_always):
            raise ValueError(
                f"metabolism_prune must strictly shrink always.md ({len(new_always_text)} >= {len(old_always)})."
            )
        stage_bundle.always_path.write_text(new_always_text, encoding="utf-8")


def _mutate_metabolism_sink(
    stage_bundle: HarnessBundle, target: str, payload: Mapping[str, Any], old_always_len: int, max_always_chars: int
) -> None:
    mod_name = _normalize_lib_module_name(str(payload.get("lib_name", target)))
    source = _extract_source(payload, "metabolism_sink requires Python 'source' (or 'code') for code/lib/.")
    _validate_python_source(source, f"code/lib/{mod_name}.py")
    (stage_bundle.lib_dir / f"{mod_name}.py").write_text(source, encoding="utf-8")

    for raw_tid in payload.get("remove_trigger_ids", ()):
        _unlink_trigger_files(stage_bundle.triggers_dir, _normalize_trigger_id(str(raw_tid)))

    if payload.get("new_always_text") is not None:
        raw_new_always = payload["new_always_text"]
        if not isinstance(raw_new_always, str):
            raise ValueError("metabolism_sink new_always_text must be a string.")
        if len(raw_new_always) > old_always_len:
            raise ValueError(
                f"metabolism_sink cannot expand context/always.md ({old_always_len} -> {len(raw_new_always)} chars)."
            )
        _check_always_cap(len(raw_new_always), max_always_chars)
        stage_bundle.always_path.write_text(raw_new_always, encoding="utf-8")
    elif "remove_always_substrings" in payload:
        cur_always = stage_bundle.read_always()
        for sub in payload["remove_always_substrings"]:
            if not isinstance(sub, str):
                raise ValueError("remove_always_substrings items must be strings.")
            cur_always = cur_always.replace(sub, "")
        stage_bundle.always_path.write_text(cur_always.strip(), encoding="utf-8")

    remove_epi_ids = {str(x) for x in payload.get("remove_episodic_ids", ())}
    remove_epi_sigs = {str(x) for x in payload.get("remove_episodic_signatures", ())}
    if remove_epi_ids or remove_epi_sigs:
        kept_entries = [
            e for e in stage_bundle.load_episodic()
            if e.entry_id not in remove_epi_ids and e.signature not in remove_epi_sigs
        ]
        _write_episodic(stage_bundle.episodic_path, kept_entries)


def _verify_mutation_diff(
    axis: str,
    stage_bundle: HarnessBundle,
    base_hashes: dict[str, str],
    *,
    old_always_len: int,
    old_context_chars: int,
    old_tool_count: int,
    old_trigger_count: int,
    max_always_chars: int,
) -> None:
    """Defense-in-depth filesystem diff verification enforcing single-factor & metabolism invariants."""
    changed_code, changed_context = _diff_substrates(base_hashes, _snapshot_hashes(stage_bundle.root_dir))
    new_context_chars = stage_bundle.context_total_chars()
    final_always_len = len(stage_bundle.read_always())
    _check_always_cap(final_always_len, max_always_chars)

    if axis in CODE_AXES:
        if changed_context:
            raise ValueError(f"Single-factor violation: code mutation '{axis}' modified context files: {changed_context}")
        if len(changed_code) != 1:
            raise ValueError(f"Single-factor violation: '{axis}' must modify exactly 1 code unit, modified {len(changed_code)}: {changed_code}")
    elif axis in CONTEXT_AXES:
        if changed_code:
            raise ValueError(f"Single-factor violation: context mutation '{axis}' modified code files: {changed_code}")
        if axis == "context_trigger":
            # Updating a legacy <tid>.md trigger canonically replaces it with <tid>.json (1 logical unit)
            logical_units = {
                _strip_affixes(rel, (), (".json", ".md")) if rel.startswith("context/triggers/") else rel
                for rel in changed_context
            }
            if len(logical_units) != 1:
                raise ValueError(f"Single-factor violation: '{axis}' must modify exactly 1 context unit, modified {len(logical_units)}: {sorted(logical_units)}")
        elif len(changed_context) != 1:
            raise ValueError(f"Single-factor violation: '{axis}' must modify exactly 1 context unit, modified {len(changed_context)}: {changed_context}")
    elif axis == "metabolism_sink":
        if len(changed_code) != 1 or not changed_code[0].startswith("code/lib/"):
            raise ValueError(f"metabolism_sink must add/update exactly 1 code/lib/*.py module, got {changed_code}")
        if final_always_len > old_always_len:
            raise ValueError(f"metabolism_sink cannot expand context/always.md ({old_always_len} -> {final_always_len} chars).")
        if not changed_context or new_context_chars >= old_context_chars:
            raise ValueError(f"metabolism_sink MUST strictly reduce context size (old={old_context_chars}, new={new_context_chars}).")
    elif axis == "metabolism_prune":
        if changed_code and changed_context:
            raise ValueError("metabolism_prune cannot modify both code and context.")
        if new_context_chars > old_context_chars:
            raise ValueError("metabolism_prune cannot increase context size.")
        if not (
            new_context_chars < old_context_chars
            or len(stage_bundle.load_tools_index()) < old_tool_count
            or len(stage_bundle.load_triggers()) < old_trigger_count
        ):
            raise ValueError("metabolism_prune must strictly remove tools or shrink context.")


def apply_mutation(
    base_bundle: HarnessBundle,
    mutation: HarnessMutation,
    out_root: Path | str,
    gen_id: str,
    *,
    max_episodic_entries: int | None = None,
) -> HarnessBundle:
    """Apply ONE strictly-validated single-factor mutation and materialize an immutable snapshot.

    Enforces:
      - Non-metabolism mutations touch EXACTLY ONE atomic unit in ONE substrate.
      - context/always.md never exceeds base_bundle.max_always_chars.
      - metabolism_sink is the ONLY cross-substrate op and MUST strictly shrink context chars.
      - metabolism_prune is strictly subtractive and never mixes code + context deletions.
    """
    _validate_payload_keys(mutation)
    gen_id = _validate_gen_id(gen_id)
    target = _sanitize_target(mutation.mutation_target)
    axis = mutation.mutation_axis
    payload = mutation.payload

    bundles_root = Path(out_root).resolve() / "bundles"
    bundles_root.mkdir(parents=True, exist_ok=True)

    base_hashes = _snapshot_hashes(base_bundle.root_dir)
    old_always_len = len(base_bundle.read_always())
    old_context_chars = base_bundle.context_total_chars()
    old_tool_count = len(base_bundle.load_tools_index()) if axis == "metabolism_prune" else 0
    old_trigger_count = len(base_bundle.load_triggers()) if axis == "metabolism_prune" else 0

    with tempfile.TemporaryDirectory(dir=str(bundles_root)) as tmp:
        stage = Path(tmp) / "staged"
        shutil.copytree(base_bundle.root_dir, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (stage / "code" / "lib").mkdir(parents=True, exist_ok=True)
        (stage / "context" / "triggers").mkdir(parents=True, exist_ok=True)
        stage_bundle = HarnessBundle(stage, base_bundle.manifest)

        dispatch: dict[str, Callable[[], None]] = {
            "code_tool": lambda: _mutate_code_tool(stage_bundle, target, payload),
            "code_lib": lambda: _mutate_code_lib(stage_bundle, target, payload),
            "code_orchestra": lambda: _mutate_code_orchestra(stage_bundle, target, payload),
            "context_episodic": lambda: _mutate_context_episodic(stage_bundle, mutation, max_episodic_entries),
            "context_trigger": lambda: _mutate_context_trigger(stage_bundle, target, payload),
            "context_always": lambda: _mutate_context_always(stage_bundle, target, payload, base_bundle.max_always_chars),
            "metabolism_prune": lambda: _mutate_metabolism_prune(stage_bundle, payload),
            "metabolism_sink": lambda: _mutate_metabolism_sink(stage_bundle, target, payload, old_always_len, base_bundle.max_always_chars),
        }
        dispatch[axis]()

        _verify_mutation_diff(
            axis,
            stage_bundle,
            base_hashes,
            old_always_len=old_always_len,
            old_context_chars=old_context_chars,
            old_tool_count=old_tool_count,
            old_trigger_count=old_trigger_count,
            max_always_chars=base_bundle.max_always_chars,
        )

        manifest = BundleManifest(
            gen_id=gen_id,
            bundle_digest=compute_bundle_digest(stage),
            parent_bundle_digest=base_bundle.bundle_digest,
            mutation_axis=axis,
            mutation_target=target,
            mutation_summary=mutation.summary,
            ratchet_revision_id=mutation.ratchet_revision_id,
            max_always_chars=base_bundle.max_always_chars,
        )
        return _finalize_staged_bundle(stage, bundles_root, manifest)
