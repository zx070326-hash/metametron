"""How a pack converges: episode -> case -> (surprise-gated) provisional item -> online paired
evaluation -> established | stale. Thresholds live in `Policy` and are pre-registered in
docs/METRON_V4_PREREG.md; change them only by a new, sealed prereg.

Why provisional items: one episode rarely yields a skill that survives a paired test, but
requiring the test up front means almost nothing is ever learned. So a single surprising
episode may create a narrowly-scoped provisional skill (text, no code); retrieval shows it
to half of the matching later tasks and hides it from the other half; the matched outcomes
decide promotion or demotion. Code (tools) is only compiled from established skills that
are reused often — the store does not grow a .py per episode.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from metron.dualpack.capability import CapabilityMap
from metron.dualpack.store import LayeredStore


@dataclass(frozen=True)
class Policy:
    surprise_bits_min: float = 1.0      # distil only when the self-model was wrong enough (p_outcome <= 0.5)
    max_provisional_per_cell: int = 3   # bloat cap
    dedupe_jaccard: float = 0.6         # same-cell near-duplicate titles merge into one item (support += 1)
    explore_p: float = 0.5              # share of eligible tasks that see a provisional item
    promote_p_gain: float = 0.9         # P(p_shown > p_hidden) needed to establish
    promote_min_shown: int = 3
    demote_p_gain: float = 0.3          # below this, with enough evidence, demote
    demote_min_obs: int = 6
    provisional_ttl_shown: int = 8      # expire undecided provisional items after this many showings
    compile_min_uses: int = 5           # established skills reused this often enter the compile queue
    converge_k: int = 5                 # consecutive no-change episodes for a cell to count as converged
    # v4.1 (prereg A4) evidence back-off; the defaults reproduce A1-A3 behaviour exactly.
    pool_siblings: bool = False         # a same-title candidate from a sibling cell is pooled into the PROVISIONAL item,
                                        # whose scope widens to the joint parent cell (one claim, one evidence pool)
    pool_max_wildcards: int = 2         # how far a pooled item may widen (axes wildcarded beyond the episode cell)
    # v4.2 (prereg A5) "search permissive, adopt strict"; the defaults reproduce A1-A4 behaviour exactly.
    confirm_window: int = 0             # >0: an item that meets the online promotion rule is a candidate only; it is established
                                        # iff a paired counterfactual test on this many FRESH in-domain tasks (same task, same rng,
                                        # item forced shown vs hidden) passes a one-sided sign test at confirm_alpha
    confirm_alpha: float = 0.05
    confirm_min_pairs: int = 8          # fewer in-domain tasks available -> stay provisional (no decision)
    confirm_max_tries: int = 2          # an inconclusive window (b > c, p > alpha) may be extended once, evidence cumulative
    ablate_p: float = 0.0               # "remove it": an established item is hidden with this probability at retrieval
    reconfirm_every: int = 0            # >0: after this many further showings an established item is re-tested on fresh tasks;
                                        # demoted unless the shown arm still wins strictly more pairs (b > c)


Distiller = Callable[[dict[str, Any]], "dict[str, Any] | None"]
Confirmer = Callable[[Any, int], "dict[str, int]"]  # (item, n_tasks) -> {"n": pairs, "b": shown-only wins, "c": hidden-only wins}


def sign_test_p(b: int, c: int) -> float:
    """One-sided exact sign test on discordant pairs: P(X >= b | X ~ Bin(b + c, 1/2))."""
    from math import comb
    n = b + c
    return 1.0 if n == 0 else sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def p_gain(stats: dict[str, int], n_mc: int = 4000, seed: int = 0) -> float:
    """Posterior P(success | shown) > P(success | hidden) under independent Beta(1,1) priors."""
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + stats["shown_s"], 1 + stats["shown_f"], n_mc)
    b = rng.beta(1 + stats["hidden_s"], 1 + stats["hidden_f"], n_mc)
    return float(np.mean(a > b))


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def _confirm(store: LayeredStore, it, policy: Policy, confirmer: "Confirmer | None") -> str:
    """v4.2 adoption test for a promotion candidate: 'established' | 'stale' | 'wait'."""
    rec = it.provenance.setdefault("confirm", {"b": 0, "c": 0, "n": 0, "tries": 0, "last_shown": -1})
    shown = it.stats["shown_s"] + it.stats["shown_f"]
    if confirmer is None or rec["tries"] >= policy.confirm_max_tries or rec["last_shown"] == shown:
        return "wait"
    r = confirmer(it, policy.confirm_window)
    rec.update(b=rec["b"] + r["b"], c=rec["c"] + r["c"], n=rec["n"] + r["n"], tries=rec["tries"] + 1, last_shown=shown)
    store.put(it)
    if rec["n"] < policy.confirm_min_pairs:
        return "wait"
    p = sign_test_p(rec["b"], rec["c"])
    rec["p"] = round(p, 4)
    store.put(it)
    if rec["b"] > rec["c"] and p <= policy.confirm_alpha:
        return "established"
    if rec["b"] <= rec["c"] or rec["tries"] >= policy.confirm_max_tries:
        return "stale"
    return "wait"


def review(store: LayeredStore, policy: Policy, confirmer: "Confirmer | None" = None) -> list[dict[str, Any]]:
    """Promote / demote / expire by matched with-without evidence; queue heavy-use skills for compilation."""
    changes: list[dict[str, Any]] = []
    for it in store.items():
        st = it.stats
        shown, hidden = st["shown_s"] + st["shown_f"], st["hidden_s"] + st["hidden_f"]
        pg = p_gain(st)
        if it.status == "provisional":
            if shown >= policy.promote_min_shown and hidden >= 1 and pg >= policy.promote_p_gain:
                if policy.confirm_window > 0:  # v4.2: the online rule only nominates; a fresh paired window decides
                    verdict = _confirm(store, it, policy, confirmer)
                    it = store.get(it.id)
                    c = it.provenance.get("confirm", {})
                    if verdict == "established":
                        store.set_status(it.id, "established", f"confirmed b={c['b']} c={c['c']} p={c.get('p')} (online p_gain={pg:.2f})")
                        changes.append({"id": it.id, "to": "established", "p_gain": pg, "confirm": dict(c)})
                    elif verdict == "stale":
                        store.set_status(it.id, "stale", f"failed confirmation b={c['b']} c={c['c']} p={c.get('p')}")
                        changes.append({"id": it.id, "to": "stale", "p_gain": pg, "confirm": dict(c)})
                    continue
                store.set_status(it.id, "established", f"p_gain={pg:.2f} shown={shown} hidden={hidden}")
                changes.append({"id": it.id, "to": "established", "p_gain": pg})
            elif (shown + hidden >= policy.demote_min_obs and pg <= policy.demote_p_gain) or shown >= policy.provisional_ttl_shown:
                store.set_status(it.id, "stale", f"p_gain={pg:.2f} shown={shown} hidden={hidden}")
                changes.append({"id": it.id, "to": "stale", "p_gain": pg})
        elif it.status == "established" and shown + hidden >= 2 * policy.demote_min_obs and pg <= policy.demote_p_gain:
            store.set_status(it.id, "stale", f"regressed p_gain={pg:.2f}")
            changes.append({"id": it.id, "to": "stale", "p_gain": pg})
        elif it.status == "established" and policy.reconfirm_every > 0 and confirmer is not None:
            last = it.provenance.get("reconfirm_at", it.provenance.get("confirm", {}).get("last_shown", shown))
            if shown - last >= policy.reconfirm_every:  # v4.2 periodic "remove it" test on fresh in-domain tasks
                r = confirmer(it, policy.confirm_window or 8)
                it.provenance["reconfirm_at"] = shown
                it.provenance.setdefault("reconfirm", []).append(r)
                store.put(it)
                if r["b"] <= r["c"]:
                    store.set_status(it.id, "stale", f"removal test: b={r['b']} c={r['c']} (no longer wins)")
                    changes.append({"id": it.id, "to": "stale", "p_gain": pg, "reconfirm": r})
        it = store.get(it.id)
        if it.status == "established" and it.layer == "skills" and it.uses >= policy.compile_min_uses:
            q = store.index()["compile_queue"]
            if it.id not in q:
                q.append(it.id); store._save_index()
    return changes


def ingest_episode(store: LayeredStore, cap: CapabilityMap, episode: dict[str, Any],
                   distiller: Distiller, policy: Policy = Policy(), confirmer: "Confirmer | None" = None) -> dict[str, Any]:
    """Write path for one finished episode. `episode` needs: task_id, coords, success (bool);
    optional: used_items [{id, shown}], approach, failure_mode, score, transcript_ref,
    item_coords (v4.2: the scope a NEW item is filed under; default = coords, as in A1-A4)."""
    cell = store.ontology.cell(episode["coords"])
    icoords = episode.get("item_coords", episode["coords"])
    icell = store.ontology.cell(icoords)
    success = bool(episode["success"])
    surprise = cap.surprise_bits(cell, success)
    p_before = cap.predict(cell)
    store.append_jsonl("episodes/episodes.jsonl", {"ts": time.time(), **episode})
    store.append_jsonl("episodes/cases.jsonl", {"task_id": episode["task_id"], "cell": cell, "success": success,
                                                "approach": episode.get("approach"), "failure_mode": episode.get("failure_mode"),
                                                "p_before": round(p_before, 3), "surprise_bits": round(surprise, 3)})
    for u in episode.get("used_items", []):
        store.record_use(u["id"], bool(u["shown"]), success)
    cap.update(cell, success)

    admitted: dict[str, Any] | None = None
    if surprise >= policy.surprise_bits_min or episode.get("force_distill"):
        cand = distiller(episode)
        if cand:
            ont = store.ontology
            same_cell = [it for it in store.items(("provisional", "established")) if it.layer == cand["layer"]
                         and (it.cell == icell or (policy.pool_siblings and ont.covers(it.cell, icell)))]
            ident = (cand.get("applicability") or {}).get("family")  # v4.2: explicit identity beats fuzzy titles when present
            same = (lambda it: it.applicability.get("family") == ident) if ident else (lambda it: _jaccard(it.title, cand["title"]) >= policy.dedupe_jaccard)
            dup = next((it for it in same_cell if same(it)), None)
            sib = None
            if dup is None and policy.pool_siblings:  # evidence back-off: pool into a provisional sibling's parent cell
                sib = next((it for it in store.items(("provisional",)) if it.layer == cand["layer"]
                            and _jaccard(it.title, cand["title"]) >= policy.dedupe_jaccard
                            and ont.join(it.cell, icell, policy.pool_max_wildcards)), None)
            if dup is not None:
                dup.stats["support"] += 1; store.put(dup)
                admitted = {"merged_into": dup.id}
            elif sib is not None:
                sib.cell = ont.join(sib.cell, icell, policy.pool_max_wildcards)  # type: ignore[assignment]
                sib.stats["support"] += 1
                sib.provenance.setdefault("pooled_from", []).append({"cell": cell, "episode": episode["task_id"]})
                store.put(sib)
                admitted = {"pooled_into": sib.id, "cell": sib.cell}
            else:
                prov = sorted([it for it in same_cell if it.status == "provisional"], key=lambda it: (p_gain(it.stats), -it.provenance["ts"]))
                if len(prov) >= policy.max_provisional_per_cell:
                    store.set_status(prov[0].id, "stale", "evicted by capacity cap")
                it = store.add(cand["layer"], cand.get("kind", "procedure"), cand["title"], icoords, cand["body"],
                               applicability=cand.get("applicability"),
                               provenance={"from_episode": episode["task_id"], "surprise_bits": round(surprise, 3), "distiller": cand.get("distiller", "?")})
                admitted = {"new": it.id}
    changes = review(store, policy, confirmer)
    cap.mark_change(cell, changed=bool(admitted and "new" in admitted) or bool(changes))
    cap.save(store.root / "meta" / "capability.json")
    return {"cell": cell, "p_before": p_before, "surprise_bits": surprise, "admitted": admitted,
            "status_changes": changes, "converged": cap.converged(cell, policy.converge_k)}


def policy_dict(policy: Policy = Policy()) -> dict[str, Any]:
    return asdict(policy)
