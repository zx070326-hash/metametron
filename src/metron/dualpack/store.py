"""Layered domain-pack store, identical schema for the generator pack and the solver pack.

Layout under a pack root:
  DOMAIN.md                 entry (<= ~1k tokens), written by humans/agents
  INDEX.json                registry of every item (auto-maintained; machine state)
  meta/capability.json      self-model (CapabilityMap)
  meta/playbook.md          strategy bullets [pb-NNNN] (delta-appended, never rewritten)
  meta/playbook_stats.json  helpful/harmful counters per bullet
  skills/<id>/SKILL.md      procedures (+ optional scripts/*.py, tests/)
  tools/<id>.py             executable capabilities (must define self_test)
  knowledge/<id>.md         facts/cards with provenance;  knowledge/*.jsonl  atlases
  episodes/episodes.jsonl   raw trajectories (append-only, never loaded into prompts)
  episodes/cases.jsonl      one distilled record per episode (success AND failure)
  stale/                    demoted/expired items (kept for audit, never retrieved)

Format rule: .py = executable/checkable; .md = goes into an LLM context, must cite ids;
.json/.jsonl = machine state, never hand-edited, never pasted raw into prompts.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from metron.dualpack.ontology import Ontology

LAYERS = ("meta", "skills", "tools", "knowledge", "episodes")
STATUSES = ("provisional", "established", "stale")


@dataclass
class Item:
    id: str
    layer: str
    kind: str
    title: str
    coords: dict[str, Any]
    cell: str
    status: str = "provisional"
    applicability: dict[str, Any] = field(default_factory=dict)  # {"assumptions": [...], "mechanisms": [...]}
    provenance: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=lambda: {"shown_s": 0, "shown_f": 0, "hidden_s": 0, "hidden_f": 0, "support": 1})
    path: str = ""

    @property
    def uses(self) -> int:
        return int(self.stats["shown_s"] + self.stats["shown_f"])


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "item"


class LayeredStore:
    def __init__(self, root: str | Path, ontology: Ontology, role: str):
        self.root, self.ontology, self.role = Path(root), ontology, role
        self._index: dict[str, Any] | None = None

    # ---------- skeleton & registry ----------
    def init(self, domain_md: str = "") -> "LayeredStore":
        for d in (*LAYERS, "stale"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        if domain_md and not (self.root / "DOMAIN.md").exists():
            (self.root / "DOMAIN.md").write_text(domain_md, encoding="utf-8")
        for f, default in (("meta/playbook.md", "# Playbook\n"), ("meta/playbook_stats.json", "{}")):
            if not (self.root / f).exists():
                (self.root / f).write_text(default + "\n", encoding="utf-8")
        if not (self.root / "INDEX.json").exists():
            self._save_index({"role": self.role, "items": {}, "compile_queue": []})
        return self

    def index(self) -> dict[str, Any]:
        if self._index is None:
            p = self.root / "INDEX.json"
            self._index = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"role": self.role, "items": {}, "compile_queue": []}
        return self._index

    def _save_index(self, idx: dict[str, Any] | None = None) -> None:
        self._index = idx if idx is not None else self.index()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "INDEX.json").write_text(json.dumps(self._index, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")

    def items(self, status: tuple[str, ...] = ("provisional", "established")) -> list[Item]:
        return [Item(**v) for v in self.index()["items"].values() if v["status"] in status]

    def get(self, item_id: str) -> Item:
        return Item(**self.index()["items"][item_id])

    def put(self, item: Item) -> None:
        self.index()["items"][item.id] = asdict(item)
        self._save_index()

    # ---------- writes ----------
    def add(self, layer: str, kind: str, title: str, coords: dict[str, Any], body: str, *,
            status: str = "provisional", applicability: dict | None = None, provenance: dict | None = None,
            scripts: dict[str, str] | None = None) -> Item:
        if layer not in LAYERS or status not in STATUSES:
            raise ValueError(f"bad layer/status {layer}/{status}")
        errs = self.ontology.validate(coords)
        if errs:
            raise ValueError(f"coords off-vocabulary: {errs}")
        iid = self._new_id(layer, title)
        if layer == "skills":
            rel = f"skills/{iid}/SKILL.md"
            for name, code in (scripts or {}).items():
                (self.root / f"skills/{iid}/scripts").mkdir(parents=True, exist_ok=True)
                (self.root / f"skills/{iid}/scripts/{name}").write_text(code, encoding="utf-8")
        elif layer == "tools":
            rel = f"tools/{iid}.py"
        else:
            rel = f"{layer}/{iid}.md"
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.root / rel).write_text(body, encoding="utf-8")
        item = Item(iid, layer, kind, title, dict(coords), self.ontology.cell(coords), status,
                    dict(applicability or {}), {"ts": time.time(), **(provenance or {})}, path=rel)
        self.put(item)
        return item

    def register_existing(self, layer: str, kind: str, title: str, coords: dict[str, Any], rel_path: str, *,
                          status: str = "established", applicability: dict | None = None, provenance: dict | None = None) -> Item:
        """Index a file that already lives in the pack (e.g. a curated tool) without rewriting it."""
        if not (self.root / rel_path).exists():
            raise FileNotFoundError(rel_path)
        if self.ontology.validate(coords):
            raise ValueError(self.ontology.validate(coords))
        iid = self._new_id(layer, title)
        item = Item(iid, layer, kind, title, dict(coords), self.ontology.cell(coords), status, dict(applicability or {}),
                    {"ts": time.time(), **(provenance or {})}, path=rel_path)
        self.put(item)
        return item

    def _new_id(self, layer: str, title: str) -> str:
        """Next free id. v4.1 used len(index)+1 only, so a file written by hand into the pack (not via INDEX.json) could
        collide with the next auto id (kn-0012 / kn-0013 twice in run 4). v4.2 skips numbers already used by an indexed
        item or by a file on disk; when nothing was hand-written the ids are exactly the v4.1 ones."""
        n = len(self.index()["items"]) + 1
        while True:
            prefix = f"{layer[:2]}-{n:04d}-"
            taken = any(k.startswith(prefix) for k in self.index()["items"]) or                 any(p.name.startswith(prefix) for d in (self.root / layer, self.root / "stale" / layer) if d.is_dir() for p in d.iterdir())
            if not taken:
                return f"{prefix}{_slug(title, 24)}"
            n += 1

    def set_status(self, item_id: str, status: str, reason: str) -> None:
        it = self.get(item_id)
        it.status = status
        it.provenance.setdefault("history", []).append({"ts": time.time(), "to": status, "why": reason})
        if status == "stale":
            src = self.root / it.path
            if src.exists():
                dst = self.root / "stale" / it.path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src.parent if it.layer == "skills" else src), str(dst.parent if it.layer == "skills" else dst))
        self.put(it)

    def append_jsonl(self, rel: str, rec: dict[str, Any]) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def read_jsonl(self, rel: str) -> list[dict[str, Any]]:
        p = self.root / rel
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

    # ---------- playbook (ACE-style delta bullets) ----------
    def add_bullet(self, text: str, tags: list[str]) -> str:
        stats = json.loads((self.root / "meta/playbook_stats.json").read_text(encoding="utf-8") or "{}")
        bid = f"pb-{len(stats) + 1:04d}"
        with (self.root / "meta/playbook.md").open("a", encoding="utf-8") as fh:
            fh.write(f"- [{bid}] {text}  `tags: {', '.join(tags)}`\n")
        stats[bid] = {"helpful": 0, "harmful": 0, "tags": tags}
        (self.root / "meta/playbook_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        return bid

    # ---------- retrieval with built-in A/B for provisional items ----------
    def retrieve(self, coords: dict[str, Any], *, k: int = 3, layer: str = "skills", max_dist: float = 1.0,
                 explore_p: float = 0.5, rng: np.random.Generator | None = None,
                 admit: Any = None, ablate_p: float = 0.0) -> list[dict[str, Any]]:
        """Return eligible items nearest to `coords`. Established items are always shown; each
        provisional item is shown with prob `explore_p` and otherwise hidden-but-logged, so later
        outcomes give a matched with/without comparison (online paired evaluation).
        v4.2: `admit(item) -> bool` is an executable precondition checked before ranking (an item it rejects is
        neither shown nor logged for this task); `ablate_p` hides an established item with that probability
        ("remove it"). Defaults reproduce A1-A4 exactly (no extra rng draws)."""
        rng = rng or np.random.default_rng()
        cell = self.ontology.cell(coords)
        cands = [(0.0 if self.ontology.covers(it.cell, cell) else self.ontology.cell_distance(cell, it.cell), it)
                 for it in self.items() if it.layer == layer]  # an item scoped to an ancestor cell covers the task
        cands = sorted([c for c in cands if c[0] <= max_dist and (admit is None or admit(c[1]))],
                       key=lambda x: (x[0], x[1].status != "established", -x[1].uses))[:k]
        out = []
        for _, it in cands:
            if it.status == "established":
                shown = not (ablate_p > 0 and bool(rng.random() < ablate_p))
            else:
                shown = bool(rng.random() < explore_p)
            out.append({"id": it.id, "shown": shown, "title": it.title, "path": it.path, "status": it.status,
                        "applicability": it.applicability})
        return out

    def record_use(self, item_id: str, shown: bool, success: bool) -> None:
        it = self.get(item_id)
        it.stats[f"{'shown' if shown else 'hidden'}_{'s' if success else 'f'}"] += 1
        self.put(it)

    def read_body(self, item_id: str) -> str:
        return (self.root / self.get(item_id).path).read_text(encoding="utf-8")
