"""Metrological Offline Consolidation, Code-Sinking, and Pruning (Metabolism).

Prevents monotonic skill/prompt bloat by:
  - Pruning zero-hit triggers and negative-CPG zombie tools (`propose_prune_mutation`).
  - Clustering recurring episodic signatures across distinct tasks so they can be
    promoted into selective trigger cards or sunk into deterministic `code/lib/*.py`
    modules (`find_promotion_or_sink_candidates`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from metron.outer.bundle import EpisodicEntry, HarnessBundle, HarnessMutation
from metron.outer.diagnose import BottleneckDiagnosis, is_code_sinkable_pattern


def propose_prune_mutation(
    bundle: HarnessBundle,
    diagnosis: BottleneckDiagnosis,
    min_unused_episodes: int = 3,
) -> HarnessMutation | None:
    """Propose a strictly subtractive `metabolism_prune` mutation if justified by evidence.

    Never mixes code tool deletions and context deletions in the same mutation step.
    """
    # 1. Prune zombie tools with negative cumulative oracle saved / CPG
    existing_tools = {t.tool_digest: t for t in bundle.load_tools_index()}
    zombie_digests = [
        td
        for td in diagnosis.zombie_tools
        if td in existing_tools and existing_tools[td].cumulative_oracle_saved < 0.0
    ]
    if not zombie_digests:
        zombie_digests = [
            t.tool_digest
            for t in existing_tools.values()
            if t.cumulative_oracle_saved < 0.0
        ]
    if zombie_digests:
        zombie_digests = sorted(dict.fromkeys(zombie_digests))
        return HarnessMutation(
            mutation_axis="metabolism_prune",
            mutation_target=f"zombie_tools:{zombie_digests[0]}",
            summary=(
                f"Prune {len(zombie_digests)} zombie tool(s) with negative cumulative CPG: "
                f"{', '.join(zombie_digests)}"
            ),
            payload={"prune_tool_digests": zombie_digests},
            evidence_refs=diagnosis.evidence_task_ids,
        )

    # 2. Prune zero-hit unused triggers once observed across >= min_unused_episodes
    observed_window = max(int(diagnosis.episode_window_size), len(diagnosis.evidence_task_ids))
    existing_triggers = {c.trigger_id: c for c in bundle.load_triggers()}
    unused_ids = [
        tid
        for tid in diagnosis.unused_triggers
        if tid in existing_triggers and existing_triggers[tid].hits == 0
    ]
    # Also include triggers that had 0 hits over a window >= min_unused_episodes even if historical hits > 0
    if not unused_ids and observed_window >= int(min_unused_episodes):
        unused_ids = [tid for tid in diagnosis.unused_triggers if tid in existing_triggers]

    if unused_ids and observed_window >= int(min_unused_episodes):
        unused_ids = sorted(dict.fromkeys(unused_ids))
        return HarnessMutation(
            mutation_axis="metabolism_prune",
            mutation_target=f"unused_triggers:{unused_ids[0]}",
            summary=(
                f"Prune {len(unused_ids)} unused trigger(s) with zero hits across "
                f"{observed_window} episodes: {', '.join(unused_ids)}"
            ),
            payload={"prune_trigger_ids": unused_ids},
            evidence_refs=diagnosis.evidence_task_ids,
        )

    # 3. Compact bloated always.md if above 85% cap (deduplicate lines or trim trailing boilerplate)
    if diagnosis.always_utilization_ratio > 0.85:
        always_text = bundle.read_always()
        lines = always_text.splitlines()
        deduped: list[str] = []
        seen: set[str] = set()
        for line in lines:
            norm = line.strip()
            if norm and norm in seen:
                continue
            if norm:
                seen.add(norm)
            deduped.append(line)
        compacted = "\n".join(deduped).strip()
        if len(compacted) < len(always_text):
            return HarnessMutation(
                mutation_axis="metabolism_prune",
                mutation_target="context/always.md",
                summary=(
                    f"Compact bloated always.md ({len(always_text)} -> {len(compacted)} chars)"
                ),
                payload={"new_always_text": compacted},
                evidence_refs=diagnosis.evidence_task_ids,
            )

    return None


def find_promotion_or_sink_candidates(
    bundle: HarnessBundle,
    min_recurrence: int = 2,
) -> list[dict[str, Any]]:
    """Cluster episodic.jsonl by signature, returning patterns recurring across >= min_recurrence tasks."""
    entries = bundle.load_episodic()
    if not entries:
        return []

    by_sig: dict[str, list[EpisodicEntry]] = defaultdict(list)
    for e in entries:
        sig = e.signature.strip()
        if sig:
            by_sig[sig].append(e)

    existing_libs = set(bundle.list_lib_modules())
    candidates: list[dict[str, Any]] = []
    for sig, group in by_sig.items():
        distinct_tasks = sorted({e.task_id for e in group if e.task_id})
        if len(distinct_tasks) < int(min_recurrence):
            continue
        domains = sorted({e.domain.strip().lower() for e in group if e.domain.strip()})
        fault_codes = sorted({fc for e in group for fc in e.fault_codes if fc})
        lessons = [e.lesson for e in group if e.lesson.strip()]
        evidence_refs = list(dict.fromkeys(e.evidence_ref for e in group if e.evidence_ref))
        entry_ids = [e.entry_id for e in group]
        metas = [e.metadata for e in group if e.metadata]

        already_sunk = any(
            (mod in sig.lower()) or (sig.lower() in mod) for mod in existing_libs
        )
        sinkable = (not already_sunk) and is_code_sinkable_pattern(
            signature=sig,
            fault_codes=fault_codes,
            lessons=lessons,
            metadata_list=metas,
        )

        if sinkable:
            recommended = "metabolism_sink"
        elif len(domains) >= 2:
            recommended = "context_always"
        else:
            recommended = "context_trigger"

        candidates.append(
            {
                "signature": sig,
                "count": len(group),
                "distinct_task_ids": distinct_tasks,
                "domains": domains,
                "fault_codes": fault_codes,
                "entry_ids": entry_ids,
                "lessons": lessons,
                "evidence_refs": evidence_refs,
                "code_sinkable": sinkable,
                "already_sunk": already_sunk,
                "recommended_action": recommended,
            }
        )

    candidates.sort(key=lambda c: (-len(c["distinct_task_ids"]), -c["count"], c["signature"]))
    return candidates


def build_sink_mutation(
    *,
    lib_name: str,
    source: str,
    summary: str,
    remove_trigger_ids: Sequence[str] = (),
    remove_episodic_ids: Sequence[str] = (),
    remove_episodic_signatures: Sequence[str] = (),
    new_always_text: str | None = None,
    remove_always_substrings: Sequence[str] = (),
    evidence_refs: Sequence[str] = (),
) -> HarnessMutation:
    """Construct a canonical atomic `metabolism_sink` mutation adding code/lib/<lib_name>.py and shrinking context."""
    payload: dict[str, Any] = {
        "lib_name": lib_name,
        "source": source,
    }
    if remove_trigger_ids:
        payload["remove_trigger_ids"] = list(remove_trigger_ids)
    if remove_episodic_ids:
        payload["remove_episodic_ids"] = list(remove_episodic_ids)
    if remove_episodic_signatures:
        payload["remove_episodic_signatures"] = list(remove_episodic_signatures)
    if new_always_text is not None:
        payload["new_always_text"] = new_always_text
    if remove_always_substrings:
        payload["remove_always_substrings"] = list(remove_always_substrings)

    return HarnessMutation(
        mutation_axis="metabolism_sink",
        mutation_target=lib_name,
        summary=summary,
        payload=payload,
        evidence_refs=tuple(evidence_refs),
    )
