"""Artifact 2: Streamlined 3-Substrate Actor Harness (`Exec-Tools / Exec-Policy / Thin-Mem`).

Replaces the sprawling 8-axis context-heavy bundle with 3 strictly orthogonal,
runtime-bound, individually ablatable substrates:
  1. `exec_tools`  : Certified executable physics operators / residual correctors
                     bound directly into the runtime tool registry.
  2. `exec_policy` : Deterministic feasible-space projections (compiled from
                     Verifier T2 taste predicates) & search/decomposition code.
  3. `thin_mem`    : Strictly capped (`<= 1200` chars) high-level strategic index.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Mapping, Sequence

from metron.core.digest import content_digest
from metron.core.types import utc_now_iso
from metron.verifier.schema import TastePredicate

MAX_THIN_MEM_CHARS = 1200
MAX_THIN_MEM_ENTRIES = 8

AssetStatus = Literal["ACTIVE", "STALE", "RETIRED"]
SubstrateKind = Literal["exec_tools", "exec_policy", "thin_mem"]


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
        d["code_digest"] = self.code_digest
        return d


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
        return asdict(self)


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


def validate_python_source(source_code: str, label: str) -> None:
    """Zero-LLM deterministic AST syntax pre-gate for executable Actor assets."""
    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError(f"{label} requires non-empty Python source_code.")
    try:
        ast.parse(source_code)
    except SyntaxError as exc:
        raise ValueError(f"Deterministic pre-gate failed: {label} has SyntaxError: {exc}") from exc


def compile_feasible_projection_policy(
    *,
    policy_id: str,
    domain_id: str,
    predicates: Sequence[TastePredicate],
    verifier_digest: str,
    version: int = 1,
) -> ExecPolicyAsset:
    """Compile Verifier T2 TastePredicates directly into a runtime feasible-space filter/projector."""
    applicable = [
        p for p in predicates if p.severity == "hard_reject" and p.domain_id in ("*", domain_id)
    ]
    pred_dicts = tuple(p.to_declarative_constraint() for p in applicable)
    pred_ids = tuple(p.predicate_id for p in applicable)

    lines = [
        "def filter_feasible_candidates(candidates, descriptors_fn=None):",
        '    """Auto-compiled feasible-space projection from Verifier T2 TastePredicates."""',
        f"    predicates = {list(pred_dicts)!r}",
        "    kept = []",
        "    for cand in candidates:",
        "        desc = descriptors_fn(cand) if descriptors_fn is not None else cand",
        "        ok = True",
        "        for p in predicates:",
        "            field = p['descriptor']",
        "            op = p['op']",
        "            lim = p['value']",
        "            if field not in desc:",
        "                ok = False; break",
        "            obs = desc[field]",
        "            if op == '<=' and not (obs <= lim): ok = False; break",
        "            if op == '<' and not (obs < lim): ok = False; break",
        "            if op == '>=' and not (obs >= lim): ok = False; break",
        "            if op == '>' and not (obs > lim): ok = False; break",
        "            if op == '==' and not (obs == lim): ok = False; break",
        "            if op == '!=' and not (obs != lim): ok = False; break",
        "            if op == 'in' and not (obs in lim): ok = False; break",
        "            if op == 'subset_of' and not set(obs).issubset(set(lim)): ok = False; break",
        "            if op == 'disjoint_from' and set(obs).intersection(set(lim)): ok = False; break",
        "        if ok:",
        "            kept.append(cand)",
        "    return kept",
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
