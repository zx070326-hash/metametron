"""Law layer (v4.2): verified, executable facts between episodes and skills. Same schema in both packs.

Episodes are raw; skills are routing decisions. A law card is neither: it is a fact that a physics evaluator in commons
can re-check, written only after it was checked (write-time verification), and bound to the exact commons it was
checked against (deterministic validity: when the commons hash changes, every card checked against the old commons is
retired, not guessed stale by similarity; retired cards stay on disk for audit).

Kinds
  witness          a design that met a public task spec (spec, design, family, measured worst dB / thickness). Physical
                   dominance makes it reusable: the same design meets every task with a sub-band, a looser target and at
                   least its thickness; a solver re-verifies it on a new spec (exact) or rescales it (a probe).
  red_line         "assumption set S + bound B  =>  region R is impossible" (e.g. nonmagnetic + Rozanov => eta_nonmag > 1
                   cannot be met). Deductive: a method that declares S is pruned in R, with zero episodes.
  failure_region   where a method/optimizer failed, with the verdict's margin and counterexample (soft evidence).
  counterexample   a design that falsified a claimed bound or contract.

Storage: <pack>/knowledge/laws.jsonl (machine state, append-only; retirement is a new record).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

KINDS = ("witness", "red_line", "failure_region", "counterexample")


def commons_hash(commons_dir: str | Path, files: Iterable[str] = ("scripts/tmm_whitebox.py", "scripts/bounds.py",
                                                                   "scripts/invariants.py", "assets/rf_absorber_materials.json")) -> str:
    h = hashlib.sha256()
    for f in files:
        p = Path(commons_dir) / f
        h.update(f.encode()); h.update(p.read_bytes() if p.is_file() else b"<missing>")
    return h.hexdigest()[:16]


class LawBook:
    def __init__(self, root: str | Path | None, commons_dir: str | Path):
        """root=None keeps the book in memory (scripted experiments); otherwise <root>/knowledge/laws.jsonl."""
        self.path = None if root is None else Path(root) / "knowledge" / "laws.jsonl"
        self.commons = commons_hash(commons_dir)
        self._cards: list[dict[str, Any]] = []
        if self.path is not None and self.path.is_file():
            self._cards = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.retire_stale()

    def _write(self, card: dict[str, Any]) -> None:
        self._cards.append(card)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(card, ensure_ascii=False, sort_keys=True) + "\n")

    def add(self, kind: str, payload: dict[str, Any], *, check: Callable[[dict[str, Any]], bool] | None = None,
            provenance: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Write-time verification: `check(payload)` must be True (e.g. commons re-verifies a witness), else nothing is
        written. Returns the card or None."""
        if kind not in KINDS:
            raise ValueError(kind)
        if check is not None and not check(payload):
            return None
        card = {"id": f"law-{len(self._cards) + 1:05d}", "kind": kind, "status": "active", "commons": self.commons,
                "ts": time.time(), **payload, "provenance": provenance or {}}
        self._write(card)
        return card

    def retire_stale(self) -> int:
        """Deterministic validity: cards checked against another commons version are retired (a new record each)."""
        live = {c["id"]: c for c in self._cards if c.get("kind") != "retirement"}
        gone = {c["retires"] for c in self._cards if c.get("kind") == "retirement"}
        n = 0
        for cid, c in live.items():
            if cid not in gone and c.get("commons") != self.commons:
                self._write({"id": f"law-{len(self._cards) + 1:05d}", "kind": "retirement", "retires": cid,
                             "why": f"commons {c.get('commons')} -> {self.commons}", "ts": time.time()})
                n += 1
        return n

    def active(self, kind: str | None = None, **match: Any) -> list[dict[str, Any]]:
        gone = {c["retires"] for c in self._cards if c.get("kind") == "retirement"}
        return [c for c in self._cards if c.get("kind") != "retirement" and c["id"] not in gone
                and (kind is None or c["kind"] == kind) and all(c.get(k) == v for k, v in match.items())]

    def __len__(self) -> int:
        return len(self.active())
