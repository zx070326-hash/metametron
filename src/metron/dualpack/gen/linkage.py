"""Generator reads the solver VIEW and turns it into task intents.

Three link channels (all from the qualitative VIEW only):
  gap        cells the solver has barely visited or still fails in
  assumption method-assumption attack: an assumption declared by the solver's skills that a
             physical bound also relies on -> a bound-breaking intent where that assumption
             must be dropped. Essentiality is certified by the bound itself (eta > 1 means
             the task is impossible while the assumption holds), not by the solver's score.
  meta       a strategy tag that dominates the solver playbook -> intent the domain pack
             realizes as a task where that habit predictably fails
Link-driven intents are capped at `max_link_share` of each batch (pre-registered); the rest
come from the generator's own frontier proposals, so the curriculum never collapses onto the
current solver's quirks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LinkPolicy:
    max_link_share: float = 1 / 3
    gap_min_n: int = 3
    gap_max_p: float = 0.35
    meta_dominance: float = 0.6


def _coords_from_cell(cell: str) -> dict[str, str]:
    return dict(p.split("=", 1) for p in cell.split("|"))


def plan_next(view: dict[str, Any], own_intents: list[dict[str, Any]], n_total: int,
              breakable: dict[str, str], policy: LinkPolicy = LinkPolicy()) -> list[dict[str, Any]]:
    """Return `n_total` intents; at most floor(max_link_share * n_total) come from the VIEW.

    `breakable` maps assumption -> bound for the assumptions the domain pack can actually realize
    as bound-breaking tasks; assumptions outside it are never targeted (no unrealizable intents)."""
    link: list[dict[str, Any]] = []
    cells = view.get("cells", {})
    for cell, rec in sorted(cells.items(), key=lambda kv: -kv[1].get("n", 0)):
        for a in rec.get("assumptions", []):
            if a in breakable and rec.get("skills", {}).get("established", 0) + rec.get("skills", {}).get("provisional", 0) > 0:
                link.append({"source": "assumption", "break": a, "bound": breakable[a], "from_cell": cell,
                             "base": _coords_from_cell(cell), "task_type": "bound_breaking"})
    for cell, rec in sorted(cells.items(), key=lambda kv: (kv[1].get("n", 0), kv[1].get("p_success", 1.0))):
        if rec.get("n", 0) < policy.gap_min_n or (rec.get("p_success", 1.0) <= policy.gap_max_p and not rec.get("converged")):
            link.append({"source": "gap", "from_cell": cell, "base": _coords_from_cell(cell)})
    tags = view.get("strategy_tags", {})
    tot = sum(tags.values())
    for tag, c in tags.items():
        if tot and c / tot >= policy.meta_dominance:
            link.append({"source": "meta", "against_tag": tag})
    seen, uniq = set(), []
    for it in link:  # de-duplicate same (source, break/from_cell)
        key = (it["source"], it.get("break"), it.get("from_cell"), it.get("against_tag"))
        if key not in seen:
            seen.add(key); uniq.append(it)
    n_link = min(len(uniq), math.floor(policy.max_link_share * n_total))
    order = {"assumption": 0, "gap": 1, "meta": 2}
    chosen = sorted(uniq, key=lambda x: order[x["source"]])[:n_link]
    own = [dict(x, source=x.get("source", "own")) for x in own_intents][: n_total - n_link]
    return chosen + own
