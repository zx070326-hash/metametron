"""Thin, domain-agnostic MCP server exposing Metron primitives (v0.3).

Field-tested upgrades from live blind Subagent-over-MCP experiment:
- Explicit `Literal[...]` JSON Schema enums on tool_kind, assessment_role, disposition, action, mode.
- Structured actionable JSON error envelopes (`ok: false, error_type, error, hint`) returned in
  the MCP tool result so clients NEVER see opaque `"Error executing tool <name>"` without details.
- Accepts native JSON dicts/lists OR JSON-encoded strings.
- `skill_list` exposes logical skill names (never leaks absolute host source paths).
- Zero domain-specific code lives here; any DomainPack plugs in via SPI.
"""

from __future__ import annotations

import functools
import json
import stat
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import StrictInt

from metron.core.authority import HUMAN_ONLY_ACTIONS
from metron.core.harness import MetronHarness
from metron.core.rsi import PairedOutcome
from metron.core.scientist import PaperBaselineAnchor
from metron.core.spi import DomainPack
from metron.core.types import (
    AssessmentRole,
    AuthorityAction,
    CostVector,
    Edge,
    EdgeKind,
    EvidenceSource,
    ToolKind,
)

try:
    from mcp.server.mcpserver import MCPServer as _MCPBase
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPBase  # type: ignore[no-redef]


SKILLS_ROOT = Path(__file__).resolve().parent.parent / "skills"
MAX_CANDIDATE_JSON_BYTES = 10 * 1024 * 1024  # 10 MB


def _json_out(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _as_data(val: Any) -> Any:
    if isinstance(val, str):
        return json.loads(val)
    return val


def _is_numeric_descriptor_map(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and bool(obj)
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in obj.values()
        )
    )


def _load_candidate_arg(
    raw_candidate: dict[str, Any] | str | None,
    candidate_path: str | None,
    candidate_root: str | Path | None,
    workspace_dir: str | Path,
    *,
    max_bytes: int = MAX_CANDIDATE_JSON_BYTES,
    inline_arg_name: str = "raw_candidate",
) -> dict[str, Any]:
    """Load a candidate dict from EITHER inline JSON/dict OR a sandbox-scoped .json file.

    Security boundary for `candidate_path`:
    - Relative paths resolve against `candidate_root` when configured.
    - When `candidate_root` is set, strictly requires `resolved.is_relative_to(candidate_root)`
      (blocking `../` traversal, absolute escapes, and symlink escapes with PermissionError).
    - Always blocks reading inside `workspace_dir` (Zone C oracle store), `.tool_cache`, or
      any `.sqlite*` file; requires `.json` suffix, regular file, size <= `max_bytes`, and dict root.
    """
    raw_provided = raw_candidate is not None and (
        not isinstance(raw_candidate, str) or bool(raw_candidate.strip())
    )
    path_provided = candidate_path is not None and (
        not isinstance(candidate_path, str) or bool(candidate_path.strip())
    )

    if raw_provided and path_provided:
        raise ValueError(
            f"Provide either '{inline_arg_name}' or 'candidate_path', not both."
        )
    if not raw_provided and not path_provided:
        raise ValueError(
            f"Must provide either '{inline_arg_name}' or 'candidate_path'."
        )

    if raw_provided:
        data = _as_data(raw_candidate)
        if not isinstance(data, dict):
            raise ValueError(
                f"'{inline_arg_name}' must be a JSON object (dict), got {type(data).__name__}."
            )
        return data

    if not isinstance(candidate_path, str):
        raise ValueError(
            f"'candidate_path' must be a string path to a .json file, got {type(candidate_path).__name__}."
        )
    path_str = candidate_path.strip()
    if "\x00" in path_str:
        raise ValueError("Invalid 'candidate_path': contains NUL byte.")

    raw_p = Path(path_str)
    resolved_ws = Path(workspace_dir).resolve()
    resolved_root = Path(candidate_root).resolve() if candidate_root is not None else None

    if ".." in raw_p.parts:
        raise PermissionError(
            f"Path traversal ('..') is forbidden in candidate_path: '{candidate_path}'."
        )

    if not raw_p.is_absolute() and resolved_root is not None:
        joined = resolved_root / raw_p
    else:
        joined = raw_p
    resolved = joined.resolve()

    if resolved_root is not None and not resolved.is_relative_to(resolved_root):
        raise PermissionError(
            f"candidate_path '{candidate_path}' escapes configured candidate_root."
        )

    if resolved.is_relative_to(resolved_ws) or joined.parent.resolve().is_relative_to(resolved_ws):
        raise PermissionError(
            "Reading files inside Metron Zone C workspace_dir is forbidden."
        )

    if ".tool_cache" in resolved.parts or ".tool_cache" in raw_p.parts:
        raise PermissionError(
            "Reading files inside '.tool_cache' is forbidden."
        )

    if (
        any(s.lower().startswith(".sqlite") for s in resolved.suffixes)
        or any(s.lower().startswith(".sqlite") for s in raw_p.suffixes)
        or ".sqlite" in resolved.name.lower()
        or ".sqlite" in raw_p.name.lower()
    ):
        raise PermissionError(
            f"Reading SQLite files via candidate_path is forbidden: '{candidate_path}'."
        )

    if resolved.suffix.lower() != ".json" or raw_p.suffix.lower() != ".json":
        raise ValueError(
            f"candidate_path must refer to a .json file, got '{resolved.name}'."
        )

    if not resolved.exists():
        raise FileNotFoundError(f"candidate_path does not exist: '{candidate_path}'.")

    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"candidate_path must be a regular file: '{candidate_path}'.")
    if st.st_size > max_bytes:
        raise ValueError(
            f"candidate_path size ({st.st_size} bytes) exceeds maximum allowed ({max_bytes} bytes)."
        )

    raw_bytes = resolved.read_bytes()
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"candidate_path size ({len(raw_bytes)} bytes) exceeds maximum allowed ({max_bytes} bytes)."
        )
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"candidate_path JSON root must be an object (dict), got {type(data).__name__}."
        )
    return data


def _safe_mcp_tool(hint: str = "") -> Callable[[Callable[..., str]], Callable[..., str]]:
    """Wrap MCP tool handlers to return structured actionable JSON errors instead of opaque crashes."""

    def decorator(fn: Callable[..., str]) -> Callable[..., str]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> str:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                payload: dict[str, Any] = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                if hint:
                    payload["hint"] = hint
                return _json_out(payload)

        return wrapper

    return decorator


def build_mcp_server(
    *,
    workspace: str | Path,
    domain_pack: DomainPack,
    session_id: str = "mcp-session",
    role: Literal["agent", "scientist"] = "agent",
    candidate_root: str | Path | None = None,
    tool_library: str | Path | None = None,
) -> tuple[Any, MetronHarness]:
    """Build a domain-agnostic MCP server bound to a workspace, DomainPack, and authority role.

    role="agent" (default): untrusted AI scientist session — `spec_amend`, `authority_approve`,
    `anchor_register`, and `tool_promote_to_library` are NOT exposed; human-only `authority_request`
    queues PENDING requests; `tool_qualify` uses Zone-C-owned calibration seeds and minimum
    calibration point floors (2 for `incremental=True` delta-envelope expansion, else 6);
    `check_beat_the_paper` requires a sealed `anchor_id` registered in SQLite.
    role="scientist": out-of-band human scientist session exposing `spec_amend`, `authority_approve`,
    `anchor_register`, and `tool_promote_to_library`.
    candidate_root: optional sandbox directory scoping `candidate_path` JSON file reads.
    tool_library: optional shared Zone B tool library SQLite path for cross-task qualified tool sync.
    """
    if role not in ("agent", "scientist"):
        raise ValueError(f"Invalid MCP server role: '{role}'. Must be 'agent' or 'scientist'.")
    resolved_candidate_root: Path | None = None
    if candidate_root is not None:
        if isinstance(candidate_root, str) and not candidate_root.strip():
            raise ValueError("candidate_root cannot be an empty string.")
        resolved_candidate_root = Path(candidate_root).resolve()
    if tool_library is not None and isinstance(tool_library, str) and not tool_library.strip():
        raise ValueError("tool_library cannot be an empty string.")
    harness = MetronHarness(
        workspace=workspace,
        domain_pack=domain_pack,
        session_id=session_id,
        tool_library=tool_library,
    )
    server = _MCPBase(
        name="metron",
        instructions=(
            "Metron is a domain-agnostic, pipeline-less scientific metrology & RSI harness. "
            "Read available skills via `skill_list` and `skill_read` first. You may freely forge "
            "custom solvers, surrogates, and optimizers in your workspace, but every tool must pass "
            "Zone C qualification (Tier 0/1) before its outputs can be relied on, and every final "
            "design must pass Tier 2 Reference Oracle + Robustness checks."
        ),
    )

    # --- Skills Discovery (2) ---
    @server.tool(name="skill_list")
    @_safe_mcp_tool()
    def skill_list() -> str:
        """List available domain-agnostic core skills and active DomainPack skills (logical names)."""
        entries: list[dict[str, str]] = []
        for root_tag, root_dir in [
            ("core", SKILLS_ROOT),
            (f"domain:{domain_pack.pack_id}", domain_pack.initial_skills_dir()),
        ]:
            if root_dir and root_dir.is_dir():
                for sk in sorted(root_dir.glob("*/SKILL.md")):
                    entries.append({"scope": root_tag, "name": sk.parent.name})
        return _json_out({"ok": True, "skills": entries, "domain_pack_id": domain_pack.pack_id})

    @server.tool(name="skill_read")
    @_safe_mcp_tool("Call `skill_list` first to see exact available skill names.")
    def skill_read(skill_name: str) -> str:
        """Read a skill's SKILL.md by logical name."""
        for root_dir in [SKILLS_ROOT, domain_pack.initial_skills_dir()]:
            if root_dir:
                cand = root_dir / skill_name / "SKILL.md"
                if cand.is_file():
                    return cand.read_text(encoding="utf-8")
        raise FileNotFoundError(f"Skill '{skill_name}' not found.")

    # --- Group A: Spec, Budget & Trace (3 agent / 4 scientist) ---
    @server.tool(name="spec_get")
    @_safe_mcp_tool()
    def spec_get(spec_digest: str | None = None) -> str:
        """Read the current or specified frozen task Spec and constraint provenance."""
        sp, tid = harness.spec_get(spec_digest)
        return _json_out({"ok": True, "trace_id": tid, "spec": asdict(sp)})

    if role == "scientist":
        @server.tool(name="spec_amend")
        @_safe_mcp_tool("Each constraint in new_constraints must carry {'value': ..., 'source': '<EvidenceSource>'}.")
        def spec_amend(
            base_spec_digest: str,
            scientist_id: str,
            new_constraints: dict[str, Any] | str,
            new_robustness_spec: dict[str, Any] | str | None = None,
            rationale: str = "",
        ) -> str:
            """Record a scientist-signed Spec Amendment (Track A), creating a new spec_digest."""
            rob = _as_data(new_robustness_spec) if new_robustness_spec else None
            sp, tid = harness.spec_amend(
                base_spec_digest=base_spec_digest,
                scientist_id=scientist_id,
                new_constraints=_as_data(new_constraints),
                new_robustness_spec=rob,
                rationale=rationale,
            )
            return _json_out({"ok": True, "trace_id": tid, "spec": asdict(sp)})

        @server.tool(name="anchor_register")
        @_safe_mcp_tool("Register an immutable Zone-C-sealed PaperBaselineAnchor in SQLite.")
        def anchor_register(
            anchor: dict[str, Any] | str,
            spec_digest: str | None = None,
        ) -> str:
            """Register an immutable sealed PaperBaselineAnchor in SQLite (scientist-only)."""
            anc_obj = PaperBaselineAnchor(**_as_data(anchor))
            anchor_id = harness.anchor_register(anc_obj, spec_digest=spec_digest)
            return _json_out({"ok": True, "anchor_id": anchor_id, "anchor": asdict(anc_obj)})

        @server.tool(name="authority_approve")
        @_safe_mcp_tool("Approve a pending out-of-band authority request as scientist/human_maintainer.")
        def authority_approve(
            request_id: str,
            signer_id: str,
            signer_role: Literal["scientist", "human_maintainer"] = "scientist",
            decision_reason: str = "",
        ) -> str:
            """Approve a PENDING authority request and mint a signed AuthorityGrant (scientist-only)."""
            grant, tid = harness.authority_approve(
                request_id=request_id,
                signer_role=signer_role,
                signer_id=signer_id,
                decision_reason=decision_reason,
            )
            return _json_out({"ok": True, "trace_id": tid, "grant": asdict(grant)})

    @server.tool(name="budget_status")
    @_safe_mcp_tool()
    def budget_status() -> str:
        """Inspect cumulative cost vector, max_reference_oracle_calls, remaining allowance, and Zone C digest."""
        st, tid = harness.budget_status()
        return _json_out({"ok": True, "trace_id": tid, "budget": st})

    @server.tool(name="trace_inspect")
    @_safe_mcp_tool()
    def trace_inspect(limit: int = 50, only_errors: bool = False) -> str:
        """Inspect recent external Episodic Trace events and problem_event_ids for RSI grounding."""
        events, tid = harness.trace_inspect(limit=limit, only_errors=only_errors)
        return _json_out({"ok": True, "latest_trace_id": tid, "count": len(events), "events": events})

    # --- Group B: Self-Forged Tool Metrology (4) ---
    @server.tool(name="tool_register")
    @_safe_mcp_tool(
        "Use kind='differentiable_solver' if you want Tier 0 finite-difference gradient verification. "
        "Allowed kinds: forward_solver, differentiable_solver, surrogate, optimizer, compiler."
    )
    def tool_register(
        name: str,
        version: str,
        kind: Literal[
            "forward_solver",
            "differentiable_solver",
            "surrogate",
            "optimizer",
            "compiler",
        ],
        entrypoint_path: str,
        callable_name: str,
        validity_envelope: dict[str, Any] | str,
        description: str = "",
        parent_tool_digest: str | None = None,
    ) -> str:
        """Register an AI-forged executable tool snapshot for Zone C qualification."""
        rec, tid = harness.tool_register(
            name=name,
            version=version,
            kind=ToolKind(kind),
            entrypoint_path=entrypoint_path,
            callable_name=callable_name,
            validity_envelope=_as_data(validity_envelope),
            description=description,
            parent_tool_digest=parent_tool_digest,
        )
        return _json_out({"ok": True, "trace_id": tid, "tool": asdict(rec)})

    if role == "agent":
        @server.tool(name="tool_qualify")
        @_safe_mcp_tool(
            "Pass grad_callable_name ONLY for kind='differentiable_solver'. "
            "Calibration seed is owned by Zone C; n_cal must meet the minimum calibration floor "
            "(2 for incremental=True delta-envelope expansion, else 6 or spec min_calibration_points)."
        )
        def tool_qualify(
            tool_digest: str,
            spec_digest: str,
            run_tier1: bool = True,
            n_cal: int = 8,
            max_allowed_error: float = 0.05,
            grad_callable_name: str | None = None,
            incremental: bool = False,
        ) -> str:
            """Qualify a registered tool via Zone C Tier 0 (axioms/limits/grad) and Tier 1 (Zone-C-seeded calibration or incremental delta-envelope expansion)."""
            if incremental:
                min_floor = 2
                try:
                    sp = harness.journal.get_spec(spec_digest)
                    min_floor = max(2, int(sp.budget_limits.get("min_delta_calibration_points", 2)))
                except KeyError:
                    pass
            else:
                min_floor = 6
                try:
                    sp = harness.journal.get_spec(spec_digest)
                    min_floor = int(sp.budget_limits.get("min_calibration_points", 6))
                except KeyError:
                    pass
            cert, tid = harness.tool_qualify(
                tool_digest=tool_digest,
                spec_digest=spec_digest,
                run_tier1=run_tier1,
                n_cal=n_cal,
                max_allowed_error=max_allowed_error,
                grad_callable_name=grad_callable_name,
                allow_custom_seed=False,
                min_n_cal_floor=min_floor,
                incremental=incremental,
            )
            return _json_out({"ok": True, "trace_id": tid, "certificate": asdict(cert)})
    else:
        @server.tool(name="tool_qualify")
        @_safe_mcp_tool(
            "Pass grad_callable_name ONLY for kind='differentiable_solver'. "
            "Check the active DomainPack skill for exact callable input/return dict contract."
        )
        def tool_qualify(
            tool_digest: str,
            spec_digest: str,
            run_tier1: bool = True,
            n_cal: int = 8,
            max_allowed_error: float = 0.05,
            seed: int | None = None,
            grad_callable_name: str | None = None,
            incremental: bool = False,
        ) -> str:
            """Qualify a registered tool via Zone C Tier 0 (axioms/limits/grad) and Tier 1 (cached reference calibration or incremental delta-envelope expansion)."""
            cert, tid = harness.tool_qualify(
                tool_digest=tool_digest,
                spec_digest=spec_digest,
                run_tier1=run_tier1,
                n_cal=n_cal,
                max_allowed_error=max_allowed_error,
                seed=seed if seed is not None else 20261126,
                grad_callable_name=grad_callable_name,
                allow_custom_seed=(seed is not None),
                min_n_cal_floor=2 if incremental else 4,
                incremental=incremental,
            )
            return _json_out({"ok": True, "trace_id": tid, "certificate": asdict(cert)})

        @server.tool(name="tool_promote_to_library")
        @_safe_mcp_tool(
            "Requires --tool-library to be configured and the tool to hold a verified TIER1_CALIBRATED certificate."
        )
        def tool_promote_to_library(
            tool_digest: str,
            task_id: str = "",
        ) -> str:
            """Promote a verified TIER1_CALIBRATED tool into the shared Zone B tool library (scientist-only)."""
            summary, tid = harness.tool_promote_to_library(
                tool_digest=tool_digest,
                task_id=task_id,
            )
            return _json_out({"ok": True, "trace_id": tid, "promotion": summary})

    @server.tool(name="tool_list")
    @_safe_mcp_tool()
    def tool_list() -> str:
        """List registered tools for the active DomainPack and their current qualification certificates."""
        items, tid = harness.tool_list()
        return _json_out({"ok": True, "trace_id": tid, "tools": items})

    @server.tool(name="tool_check_envelope")
    @_safe_mcp_tool(
        "Pass either descriptors (dict/JSON string) or candidate_path (path to a .json candidate or descriptors file inside candidate_root)."
    )
    def tool_check_envelope(
        tool_digest: str,
        descriptors: dict[str, float] | str | None = None,
        candidate_path: str | None = None,
        spec_digest: str | None = None,
    ) -> str:
        """Check whether candidate descriptors stay inside a qualified tool's validity envelope."""
        loaded = _load_candidate_arg(
            descriptors,
            candidate_path,
            resolved_candidate_root,
            harness.workspace,
            inline_arg_name="descriptors",
        )
        if candidate_path is not None and str(candidate_path).strip():
            if isinstance(loaded.get("descriptors"), dict) and _is_numeric_descriptor_map(
                loaded["descriptors"]
            ):
                desc_map = {str(k): float(v) for k, v in loaded["descriptors"].items()}
            else:
                try:
                    sp = (
                        harness.journal.get_spec(spec_digest)
                        if spec_digest
                        else harness.journal.get_latest_spec()
                    )
                except KeyError:
                    sp = None
                if sp is not None:
                    try:
                        cand = domain_pack.canonicalize(loaded, sp)
                        desc_map = cand.descriptors
                    except Exception:
                        if _is_numeric_descriptor_map(loaded):
                            desc_map = {str(k): float(v) for k, v in loaded.items()}
                        else:
                            raise
                elif _is_numeric_descriptor_map(loaded):
                    desc_map = {str(k): float(v) for k, v in loaded.items()}
                else:
                    raise ValueError(
                        "Cannot extract descriptors from candidate_path without an initialized Spec."
                    )
        else:
            desc_map = loaded
        res, tid = harness.tool_check_envelope(
            tool_digest=tool_digest, descriptors=desc_map
        )
        return _json_out({"ok": True, "trace_id": tid, "envelope_check": res})

    # --- Group C: Candidate, On-Demand Evaluation, Authority, Scientist (5) ---
    @server.tool(name="candidate_canonicalize")
    @_safe_mcp_tool(
        "Pass either raw_candidate (dict/JSON string) or candidate_path (path to a .json file inside candidate_root). "
        "Check the active DomainPack skill for the full raw_candidate schema."
    )
    def candidate_canonicalize(
        spec_digest: str,
        raw_candidate: dict[str, Any] | str | None = None,
        candidate_path: str | None = None,
    ) -> str:
        """Normalize a raw candidate via DomainPack, returning candidate_digest and EXACT feasibility faults."""
        cand_data = _load_candidate_arg(
            raw_candidate,
            candidate_path,
            resolved_candidate_root,
            harness.workspace,
        )
        cand, tid = harness.candidate_canonicalize(
            raw_candidate=cand_data, spec_digest=spec_digest
        )
        return _json_out({"ok": True, "trace_id": tid, "candidate": asdict(cand)})

    @server.tool(name="oracle_evaluate")
    @_safe_mcp_tool(
        "Pass either raw_candidate (dict/JSON string) or candidate_path (path to a .json file inside candidate_root). "
        "assessment_role must be 'diagnostic' or 'independent_validation'. "
        "Set run_robustness=True for Tier 2 final delivery verification. "
        "For stochastic DomainPacks, pass n_replicates > 1 to average fresh draws and report metric_stderr."
    )
    def oracle_evaluate(
        spec_digest: str,
        assessment_role: Literal["diagnostic", "independent_validation"],
        raw_candidate: dict[str, Any] | str | None = None,
        candidate_path: str | None = None,
        fidelity_tier: Literal[
            "surrogate",
            "low_fidelity",
            "reference",
            "high_fidelity",
            "independent_external",
            "experimental",
        ] = "reference",
        tool_digest: str | None = None,
        run_robustness: bool = False,
        authority_grant_id: str | None = None,
        waiver_grant_id: str | None = None,
        n_replicates: StrictInt = 1,
    ) -> str:
        """On-demand evaluation via Reference Oracle (cached) or Qualified AI-Forged Tool + Dispatch Ruling."""
        cand_data = _load_candidate_arg(
            raw_candidate,
            candidate_path,
            resolved_candidate_root,
            harness.workspace,
        )
        cand, _ = harness.candidate_canonicalize(
            raw_candidate=cand_data, spec_digest=spec_digest
        )
        out, tid = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=spec_digest,
            assessment_role=AssessmentRole(assessment_role),
            fidelity_tier=fidelity_tier,
            tool_digest=tool_digest,
            run_robustness=run_robustness,
            authority_grant_id=authority_grant_id,
            waiver_grant_id=waiver_grant_id,
            n_replicates=n_replicates,
        )
        return _json_out({"ok": True, "trace_id": tid, "evaluation": out})

    @server.tool(name="oracle_evaluate_batch")
    @_safe_mcp_tool()
    def oracle_evaluate_batch(
        raw_candidates: list[dict[str, Any]] | str,
        spec_digest: str,
        assessment_role: Literal["diagnostic", "independent_validation"],
        fidelity_tier: Literal[
            "surrogate",
            "low_fidelity",
            "reference",
            "high_fidelity",
            "independent_external",
            "experimental",
        ] = "reference",
        tool_digest: str | None = None,
        run_robustness: bool = False,
        n_replicates: StrictInt = 1,
    ) -> str:
        """Batch-evaluate multiple candidates in one MCP round-trip with content-addressed caching."""
        results, tid = harness.oracle_evaluate_batch(
            raw_candidates=_as_data(raw_candidates),
            spec_digest=spec_digest,
            assessment_role=AssessmentRole(assessment_role),
            fidelity_tier=fidelity_tier,
            tool_digest=tool_digest,
            run_robustness=run_robustness,
            n_replicates=n_replicates,
        )
        return _json_out({"ok": True, "trace_id": tid, "count": len(results), "evaluations": results})

    @server.tool(name="authority_request")
    @_safe_mcp_tool(
        "In agent mode, human-only actions (waiver, real_world_action, zone_c_promotion) always "
        "queue a PENDING request requiring out-of-band approval via `metron authority approve`."
    )
    def authority_request(
        action: Literal["high_fidelity_oracle", "waiver", "real_world_action", "zone_c_promotion"],
        subject_digest: str,
        signer_role: str,
        signer_id: str,
        reason: str,
    ) -> str:
        """Request a digest-bound AuthorityGrant (queues PENDING human approval for human-only actions in agent mode)."""
        act = AuthorityAction(action)
        if role == "agent":
            require_human_hf = False
            try:
                sp = harness.journal.get_latest_spec()
                require_human_hf = bool(
                    sp.budget_limits.get("require_human_high_fidelity_approval", False)
                )
            except KeyError:
                pass
            if act in HUMAN_ONLY_ACTIONS or (
                act == AuthorityAction.HIGH_FIDELITY_ORACLE
                and (require_human_hf or signer_role in ("scientist", "human_maintainer"))
            ):
                req, tid = harness.authority_request_pending(
                    action=act,
                    subject_digest=subject_digest,
                    requested_by=signer_id,
                    requested_role="agent",
                    reason=reason,
                )
                return _json_out(
                    {
                        "ok": True,
                        "trace_id": tid,
                        "status": "pending_human_approval",
                        "request_id": req["request_id"],
                        "pending_request": req,
                        "grant": None,
                    }
                )
            # Non-human-only action permitted for agent: never allow spoofed human signer_role
            grant, tid = harness.authority_request(
                action=act,
                subject_digest=subject_digest,
                signer_role="agent",
                signer_id=signer_id,
                reason=reason,
            )
            return _json_out({"ok": True, "trace_id": tid, "status": "approved", "grant": asdict(grant)})

        grant, tid = harness.authority_request(
            action=act,
            subject_digest=subject_digest,
            signer_role=signer_role,
            signer_id=signer_id,
            reason=reason,
        )
        return _json_out({"ok": True, "trace_id": tid, "status": "approved", "grant": asdict(grant)})

    @server.tool(name="scientist_checkpoint")
    @_safe_mcp_tool(
        "For mode='check_beat_the_paper' in agent mode, pass payload={'candidate_record_id', 'anchor_id', "
        "'track': 'Track_S'|'Track_E', 'higher_is_better', 'secondary_directions'} using a Zone-C-sealed anchor_id."
    )
    def scientist_checkpoint(
        mode: Literal[
            "diagnostic_critique",
            "create_blind_packet",
            "record_blind_judgment",
            "check_beat_the_paper",
        ],
        payload: dict[str, Any] | str,
    ) -> str:
        """Execute Track B diagnostic critique, Track C blind review, or Beat-the-Paper 5-rule verification."""
        kw = dict(_as_data(payload))
        if mode == "check_beat_the_paper":
            if isinstance(kw.get("anchor"), dict):
                kw["anchor"] = PaperBaselineAnchor(**kw["anchor"])
            if role == "agent":
                aid = kw.get("anchor_id")
                if not isinstance(aid, str) or not aid.strip():
                    raise ValueError(
                        "Agent MCP requires a sealed 'anchor_id' registered in SQLite; "
                        "caller-supplied raw 'anchor' dicts are forbidden under P1."
                    )
                kw["require_sealed_anchor"] = True
        res, tid = harness.scientist_checkpoint(mode=mode, **kw)
        return _json_out({"ok": True, "trace_id": tid, "result": res})

    # --- Group D: Evidence Journal & Bounded RSI (4) ---
    @server.tool(name="journal_record")
    @_safe_mcp_tool(
        "Under P1, kind='evaluation' and evidence_source in ('reference_oracle', 'qualified_tool') "
        "are forbidden here; only oracle_evaluate may mint evaluation records."
    )
    def journal_record(
        kind: str,
        assessment_role: Literal["diagnostic", "independent_validation"],
        subject_digest: str,
        evidence_source: Literal[
            "measured_empirical",
            "reference_oracle",
            "qualified_tool",
            "literature",
            "domain_hard_rule",
            "scientist_pref",
            "convention",
        ],
        edges: list[dict[str, Any]] | str,
        payload: dict[str, Any] | str,
        supersedes_id: str | None = None,
    ) -> str:
        """Append an immutable evidence record with explicit relied_on / used edges."""
        edge_objs = [
            Edge(
                kind=EdgeKind(e["kind"]),
                target_id=e["target_id"],
                rationale=e.get("rationale", ""),
            )
            for e in _as_data(edges)
        ]
        rec_id, tid = harness.journal_record(
            kind=kind,
            assessment_role=AssessmentRole(assessment_role),
            subject_digest=subject_digest,
            evidence_source=EvidenceSource(evidence_source),
            edges=edge_objs,
            payload=_as_data(payload),
            supersedes_id=supersedes_id,
        )
        return _json_out({"ok": True, "trace_id": tid, "record_id": rec_id})

    @server.tool(name="journal_admission")
    @_safe_mcp_tool()
    def journal_admission(node_id: str) -> str:
        """Compute the read-only propagated admission view along relied_on edges."""
        view, tid = harness.journal_admission(node_id)
        return _json_out({"ok": True, "trace_id": tid, "admission": asdict(view)})

    @server.tool(name="rsi_propose_revision")
    @_safe_mcp_tool(
        "min_oracle_cost_reduction is a FRACTION in [0.0, 1.0] (e.g., 0.5 means >=50% marginal oracle call reduction). "
        "problem_event_id must be a real trace_id from `trace_inspect`."
    )
    def rsi_propose_revision(
        problem_event_id: str,
        base_ref: str,
        candidate_ref: str,
        candidate_is_tool_digest: bool,
        declared_scope: dict[str, Any] | str,
        task_ids: list[str] | str,
        min_oracle_cost_reduction: float = 0.0,
        require_non_degraded_quality: bool = True,
        rationale: str = "",
    ) -> str:
        """Freeze a bounded RSI revision protocol grounded in a real Episodic Trace event.

        Note: `min_oracle_cost_reduction` is a fraction in [0.0, 1.0] (e.g. 0.5 = 50% reduction).
        """
        prop, tid = harness.rsi_propose_revision(
            problem_event_id=problem_event_id,
            base_ref=base_ref,
            candidate_ref=candidate_ref,
            candidate_is_tool_digest=candidate_is_tool_digest,
            declared_scope=_as_data(declared_scope),
            task_ids=_as_data(task_ids),
            min_oracle_cost_reduction=min_oracle_cost_reduction,
            require_non_degraded_quality=require_non_degraded_quality,
            rationale=rationale,
        )
        return _json_out({"ok": True, "trace_id": tid, "proposal": prop})

    @server.tool(name="rsi_resolve_revision")
    @_safe_mcp_tool(
        "Each item in paired_outcomes requires: {trial_id, task_id, base_record_id, candidate_record_id, "
        "base_cost: {oracle_calls, compute_sec}, candidate_cost: {oracle_calls, compute_sec}, "
        "base_primary, candidate_primary, higher_is_better}."
    )
    def rsi_resolve_revision(
        revision_id: str,
        disposition: Literal["adopt", "retain", "rollback"],
        paired_outcomes: list[dict[str, Any]] | str,
        counterevidence_ref: str | None = None,
        notes: str = "",
    ) -> str:
        """Resolve a bounded RSI revision (adopt/retain/rollback) with full cost & exact-admission audit."""
        raw_outcomes = _as_data(paired_outcomes)
        outcomes = [
            PairedOutcome(
                trial_id=o["trial_id"],
                task_id=o["task_id"],
                base_record_id=o["base_record_id"],
                candidate_record_id=o["candidate_record_id"],
                base_cost=CostVector(**o["base_cost"]),
                candidate_cost=CostVector(**o["candidate_cost"]),
                base_primary=float(o["base_primary"]),
                candidate_primary=float(o["candidate_primary"]),
                higher_is_better=bool(o.get("higher_is_better", True)),
                failed=bool(o.get("failed", False)),
                failure_reason=o.get("failure_reason", ""),
            )
            for o in raw_outcomes
        ]
        res, tid = harness.rsi_resolve_revision(
            revision_id=revision_id,
            disposition=disposition,
            paired_outcomes=outcomes,
            counterevidence_ref=counterevidence_ref,
            notes=notes,
        )
        return _json_out({"ok": True, "trace_id": tid, "resolution": res})

    return server, harness


create_mcp_server = build_mcp_server
