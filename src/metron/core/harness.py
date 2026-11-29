"""MetronHarness: Unified domain-agnostic facade exposing ~15 orthogonal primitives.

Every single verb is automatically wrapped by the Day-1 External Runner Episodic Trace
logger so tool-call history, traceback signatures, oracle calls, and compute cost are
structurally impossible to drop or self-report dishonestly.
"""

from __future__ import annotations

import inspect
import math
import time
import traceback
from pathlib import Path
from typing import Any

from metron.core.admission import AdmissionView, compute_admission_view
from metron.core.authority import AuthorityGate
from metron.core.digest import content_digest
from metron.core.journal import JournalStore
from metron.core.qualify import QualificationEngine
from metron.core.rsi import PairedOutcome, RSIEngine
from metron.core.scientist import PaperBaselineAnchor, ScientistBridge
from metron.core.spi import DomainPack
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AssessmentRole,
    AuthorityAction,
    AuthorityGrant,
    BudgetExhaustedError,
    CanonicalCandidate,
    Consequence,
    CostVector,
    Edge,
    EvidenceSource,
    Exactness,
    Fault,
    GenerationStamp,
    OracleEvaluation,
    QualificationCertificate,
    QualificationStatus,
    Ruling,
    Spec,
    ToolKind,
    ToolRecord,
    fidelity_tier_rank,
)

_NON_PHYSICAL_METRIC_SUFFIXES = ("_residual", "_rel_diff", "_sec", "_iters", "_calls")
_NON_PHYSICAL_METRIC_KEYS = frozenset({"compute_sec", "wall_sec", "oracle_calls"})
MAX_ORACLE_REPLICATES = 64
_DECLARATIVE_CONSTRAINT_OPS = frozenset(
    {"<=", "<", ">=", ">", "==", "!=", "in", "subset_of", "disjoint_from"}
)


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _has_non_finite_float(val: Any) -> bool:
    if isinstance(val, float):
        return not math.isfinite(val)
    if isinstance(val, (list, tuple, set, frozenset)):
        return any(_has_non_finite_float(x) for x in val)
    if isinstance(val, dict):
        return any(_has_non_finite_float(v) for v in val.values())
    return False


def _sanitize_evidence_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else repr(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_evidence_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_evidence_value(v) for v in val]
    if isinstance(val, (set, frozenset)):
        return sorted((_sanitize_evidence_value(v) for v in val), key=str)
    return val


def _lookup_declarative_field(candidate: CanonicalCandidate, field: str) -> tuple[bool, Any]:
    if field in candidate.descriptors:
        return True, candidate.descriptors[field]
    if field in candidate.canonical_payload:
        return True, candidate.canonical_payload[field]
    if "." in field:
        cur: Any = candidate.canonical_payload
        for seg in field.split("."):
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            else:
                return False, None
        return True, cur
    return False, None


def _check_declarative_constraints(candidate: CanonicalCandidate, spec: Spec) -> list[Fault]:
    """Domain-agnostic enforcement of declarative `spec.constraints` on candidate descriptors/payload.

    Activates ONLY when a constraint dict declares `"op"`:
      - When `"descriptor"` is explicitly provided, enforcement is unconditional (missing field
        or unknown operator emits `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL`).
      - When `"descriptor"` is omitted, activates if `"op"` is a supported declarative operator
        AND the constraint name exists in `candidate.descriptors` or `candidate.canonical_payload`
        (leaving legacy postflight/domain-custom constraints untouched).
    """
    faults: list[Fault] = []
    for cname, cbody in spec.constraints.items():
        if not isinstance(cbody, dict) or "op" not in cbody:
            continue

        raw_op = cbody["op"]
        op = str(raw_op).strip() if isinstance(raw_op, str) else str(raw_op)
        raw_desc = cbody.get("descriptor")
        explicit_descriptor = isinstance(raw_desc, str) and bool(raw_desc.strip())
        field = raw_desc.strip() if explicit_descriptor else str(cname)

        found, val = _lookup_declarative_field(candidate, field)

        if not explicit_descriptor:
            if op not in _DECLARATIVE_CONSTRAINT_OPS or not found:
                continue

        if op not in _DECLARATIVE_CONSTRAINT_OPS:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Declarative constraint '{cname}' declares unsupported operator '{op}'. "
                        f"Supported operators: {sorted(_DECLARATIVE_CONSTRAINT_OPS)}."
                    ),
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "reason": "unsupported_declarative_op",
                    },
                )
            )
            continue

        if not found or val is None:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Declarative constraint '{cname}' requires descriptor/field '{field}', "
                        "which is missing on candidate."
                    ),
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "reason": "missing_declarative_descriptor",
                    },
                )
            )
            continue

        if "value" not in cbody:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Declarative constraint '{cname}' is missing target 'value'.",
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "reason": "missing_declarative_value",
                    },
                )
            )
            continue

        rhs = cbody["value"]
        raw_tol = cbody.get("tol", 1e-9)
        if not _is_finite_real(raw_tol) or float(raw_tol) < 0.0:
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Declarative constraint '{cname}' has invalid numeric tolerance {raw_tol!r}."
                    ),
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "reason": "invalid_declarative_tol",
                    },
                )
            )
            continue
        tol = float(raw_tol)

        if _has_non_finite_float(val):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Declarative constraint '{cname}' rejected non-finite value {val!r} "
                        f"for '{field}'."
                    ),
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "observed": _sanitize_evidence_value(val),
                        "expected": _sanitize_evidence_value(rhs),
                        "reason": "non_finite_declarative_value",
                    },
                )
            )
            continue

        if _has_non_finite_float(rhs):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="declarative_spec_constraint",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Declarative constraint '{cname}' has non-finite target value {rhs!r}."
                    ),
                    evidence={
                        "constraint": cname,
                        "descriptor": field,
                        "op": op,
                        "expected": _sanitize_evidence_value(rhs),
                        "reason": "non_finite_declarative_target",
                    },
                )
            )
            continue

        if op in ("<=", "<", ">=", ">"):
            if not _is_finite_real(val) or not _is_finite_real(rhs):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' ({field} {op} {rhs!r}) requires "
                            f"finite numeric operands; got observed={val!r}."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "observed": _sanitize_evidence_value(val),
                            "expected": _sanitize_evidence_value(rhs),
                            "reason": "non_numeric_declarative_operand",
                        },
                    )
                )
                continue
            fv = float(val)
            tv = float(rhs)
            if op == "<=":
                ok = fv <= tv + tol
            elif op == "<":
                ok = fv < tv - tol
            elif op == ">=":
                ok = fv >= tv - tol
            else:
                ok = fv > tv + tol
            if not ok:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' violated: "
                            f"{field}={fv:.6g} failed '{op} {tv:.6g}' (tol={tol:.2g})."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "observed": fv,
                            "expected": tv,
                            "tol": tol,
                        },
                    )
                )
        elif op in ("==", "!="):
            if _is_finite_real(val) and _is_finite_real(rhs):
                eq = abs(float(val) - float(rhs)) <= tol
            else:
                eq = (type(val) is type(rhs) or not (isinstance(val, bool) or isinstance(rhs, bool))) and (val == rhs)
            ok = eq if op == "==" else (not eq)
            if not ok:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' violated: "
                            f"{field}={val!r} failed '{op} {rhs!r}'."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "observed": _sanitize_evidence_value(val),
                            "expected": _sanitize_evidence_value(rhs),
                            "tol": tol,
                        },
                    )
                )
        elif op == "in":
            if not isinstance(rhs, (list, tuple, set, frozenset)):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' ('in') requires list/set target, "
                            f"got {type(rhs).__name__}."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "reason": "invalid_declarative_collection",
                        },
                    )
                )
                continue
            if _is_finite_real(val):
                fv = float(val)
                ok = any(_is_finite_real(item) and abs(fv - float(item)) <= tol for item in rhs)
            else:
                ok = any(
                    not (isinstance(val, bool) ^ isinstance(item, bool)) and val == item
                    for item in rhs
                )
            if not ok:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' violated: "
                            f"{field}={val!r} not in {list(rhs)!r}."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "observed": _sanitize_evidence_value(val),
                            "expected": _sanitize_evidence_value(list(rhs)),
                        },
                    )
                )
        elif op in ("subset_of", "disjoint_from"):
            if not isinstance(val, (list, tuple, set, frozenset)) or not isinstance(
                rhs, (list, tuple, set, frozenset)
            ):
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' ('{op}') requires list/set operands "
                            f"for '{field}', got {type(val).__name__} and {type(rhs).__name__}."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "observed": _sanitize_evidence_value(val),
                            "expected": _sanitize_evidence_value(rhs),
                            "reason": "invalid_declarative_collection",
                        },
                    )
                )
                continue
            try:
                val_set = set(val)
                rhs_set = set(rhs)
            except TypeError:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="declarative_spec_constraint",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=(
                            f"Declarative constraint '{cname}' ('{op}') received unhashable elements."
                        ),
                        evidence={
                            "constraint": cname,
                            "descriptor": field,
                            "op": op,
                            "reason": "unhashable_declarative_elements",
                        },
                    )
                )
                continue
            if op == "subset_of":
                disallowed = sorted((x for x in val_set - rhs_set), key=str)
                if disallowed:
                    faults.append(
                        Fault(
                            code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                            stage="declarative_spec_constraint",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SUBJECT,
                            message=(
                                f"Declarative constraint '{cname}' violated: "
                                f"{field} contains disallowed elements {disallowed} "
                                f"outside {sorted(rhs_set, key=str)}."
                            ),
                            evidence={
                                "constraint": cname,
                                "descriptor": field,
                                "op": op,
                                "disallowed": _sanitize_evidence_value(disallowed),
                                "observed": _sanitize_evidence_value(sorted(val_set, key=str)),
                                "expected": _sanitize_evidence_value(sorted(rhs_set, key=str)),
                            },
                        )
                    )
            else:
                overlap = sorted((x for x in val_set & rhs_set), key=str)
                if overlap:
                    faults.append(
                        Fault(
                            code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                            stage="declarative_spec_constraint",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SUBJECT,
                            message=(
                                f"Declarative constraint '{cname}' violated: "
                                f"{field} overlaps forbidden elements {overlap}."
                            ),
                            evidence={
                                "constraint": cname,
                                "descriptor": field,
                                "op": op,
                                "overlap": _sanitize_evidence_value(overlap),
                                "observed": _sanitize_evidence_value(sorted(val_set, key=str)),
                                "forbidden": _sanitize_evidence_value(sorted(rhs_set, key=str)),
                            },
                        )
                    )

    return faults


def _validate_n_replicates(n_replicates: Any) -> int:
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int):
        raise ValueError(
            f"n_replicates must be an integer in [1, {MAX_ORACLE_REPLICATES}], "
            f"got {n_replicates!r}."
        )
    if n_replicates < 1 or n_replicates > MAX_ORACLE_REPLICATES:
        raise ValueError(
            f"n_replicates must be in [1, {MAX_ORACLE_REPLICATES}], got {n_replicates}."
        )
    return int(n_replicates)


def _tb_signature(exc: BaseException) -> str:
    tb = traceback.extract_tb(exc.__traceback__)
    tail = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "unknown"
    return f"{type(exc).__name__}@{tail}"


class MetronHarness:
    """Thin, pipeline-less, domain-agnostic metrology & RSI harness."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        domain_pack: DomainPack,
        session_id: str = "session-001",
        tool_library: str | Path | Any | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.pack = domain_pack
        self.session_id = session_id
        self.zone_c_digest = domain_pack.compute_zone_c_digest()
        self.journal = JournalStore(self.workspace / "metron_journal.sqlite")
        self.authority = AuthorityGate(self.journal)
        self.qualify_engine = QualificationEngine(self.journal, domain_pack)
        self.rsi_engine = RSIEngine(self.journal, self.zone_c_digest)
        self.scientist = ScientistBridge(self.journal, self.zone_c_digest)
        self._gen_counter = 0
        self._inflight_oracle_calls = 0

        self.tool_library: Any = None
        self._owns_tool_library = False
        self.synced_library_tools: list[str] = []
        self._synced_library_tool_set: set[str] = set()
        if tool_library is not None:
            if isinstance(tool_library, (str, Path)):
                if isinstance(tool_library, str) and not tool_library.strip():
                    raise ValueError("tool_library cannot be an empty string.")
                from metron.core.tool_library import ZoneBToolLibrary

                self.tool_library = ZoneBToolLibrary(tool_library)
                self._owns_tool_library = True
            else:
                self.tool_library = tool_library
                self._owns_tool_library = False
            self.synced_library_tools = list(
                self.tool_library.sync_into_journal(
                    self.journal,
                    domain_pack_id=self.pack.pack_id,
                    zone_c_digest=self.zone_c_digest,
                )
            )
            known_active = {
                str(item["tool_digest"])
                for item in self.tool_library.list_tools(
                    domain_pack_id=self.pack.pack_id,
                    zone_c_digest=self.zone_c_digest,
                    active_only=True,
                )
                if "tool_digest" in item
            }
            self._synced_library_tool_set = set(self.synced_library_tools) | known_active

    def close(self) -> None:
        try:
            self.qualify_engine.close()
        finally:
            try:
                if self._owns_tool_library and self.tool_library is not None:
                    self.tool_library.close()
            finally:
                self.journal.close()

    def _is_library_revoked(self, tool_digest: str) -> bool:
        """Check live revocation status against the attached shared Zone B tool library."""
        if self.tool_library is None or not tool_digest:
            return False
        is_rev_fn = getattr(self.tool_library, "is_revoked", None)
        if callable(is_rev_fn):
            try:
                return bool(is_rev_fn(tool_digest, zone_c_digest=self.zone_c_digest))
            except TypeError:
                return bool(is_rev_fn(tool_digest))
        list_fn = getattr(self.tool_library, "list_tools", None)
        if callable(list_fn):
            for item in list_fn(
                domain_pack_id=self.pack.pack_id,
                zone_c_digest=self.zone_c_digest,
                active_only=False,
            ):
                if item.get("tool_digest") == tool_digest and bool(item.get("revoked", False)):
                    return True
        return False

    def next_generation(self, parent_digest: str | None = None) -> GenerationStamp:
        self._gen_counter += 1
        return GenerationStamp(
            generation_id=f"gen-{self._gen_counter:04d}",
            session_id=self.session_id,
            parent_digest=parent_digest,
        )

    def _require_oracle_budget(
        self,
        planned_calls: int,
        spec: Spec | None = None,
        *,
        extra_spent: int = 0,
    ) -> None:
        """Hard Zone C Reference Oracle budget gate enforced before every uncached call."""
        if planned_calls <= 0:
            return
        sp = spec
        if sp is None:
            try:
                sp = self.journal.get_latest_spec()
            except KeyError:
                return
        max_raw = sp.budget_limits.get("max_reference_oracle_calls")
        if max_raw is None:
            return
        max_calls = int(max_raw)
        used = (
            self.journal.total_cost().oracle_calls
            + self._inflight_oracle_calls
            + int(extra_spent)
        )
        if used + planned_calls > max_calls:
            raise BudgetExhaustedError(
                f"Reference Oracle budget exhausted: used={used} + planned={planned_calls} "
                f"> max_reference_oracle_calls={max_calls}."
            )

    def _traced(self, verb: str, args: dict[str, Any], fn: Any) -> tuple[Any, str]:
        t0 = time.perf_counter()
        try:
            result, cost, meta = fn()
            wall = time.perf_counter() - t0
            trace_id = self.journal.log_trace(
                verb=verb,
                args=args,
                status="ok",
                wall_sec=wall,
                cost=cost,
                meta=meta,
            )
            return result, trace_id
        except BudgetExhaustedError as exc:
            wall = time.perf_counter() - t0
            partial = exc.partial_cost if exc.partial_cost is not None else CostVector()
            self.journal.log_trace(
                verb=verb,
                args=args,
                status="budget_exhausted",
                wall_sec=wall,
                cost=partial,
                traceback_signature=_tb_signature(exc),
                meta={"error": str(exc)},
            )
            raise
        except Exception as exc:
            wall = time.perf_counter() - t0
            self.journal.log_trace(
                verb=verb,
                args=args,
                status="error",
                wall_sec=wall,
                traceback_signature=_tb_signature(exc),
                meta={"error": str(exc)},
            )
            raise

    # =========================================================================
    # Group A: Spec & Budget (3 verbs)
    # =========================================================================
    def spec_init(self, spec: Spec) -> tuple[Spec, str]:
        def _run() -> tuple[Spec, CostVector, dict[str, Any]]:
            payload = {
                "spec_id": spec.spec_id,
                "domain_pack_id": spec.domain_pack_id,
                "title": spec.title,
                "objectives": spec.objectives,
                "constraints": spec.constraints,
                "robustness_spec": spec.robustness_spec,
                "budget_limits": spec.budget_limits,
                "parent_spec_digest": spec.parent_spec_digest,
            }
            digest = spec.spec_digest or content_digest(payload, prefix="spec")
            sealed = Spec(
                spec_id=spec.spec_id,
                domain_pack_id=spec.domain_pack_id,
                title=spec.title,
                objectives=spec.objectives,
                constraints=spec.constraints,
                robustness_spec=spec.robustness_spec,
                budget_limits=spec.budget_limits,
                parent_spec_digest=spec.parent_spec_digest,
                spec_digest=digest,
                created_at=spec.created_at,
            )
            self.journal.put_spec(sealed)
            return sealed, CostVector(), {"spec_digest": digest}

        return self._traced("spec.init", {"spec_id": spec.spec_id}, _run)

    def spec_get(self, spec_digest: str | None = None) -> tuple[Spec, str]:
        def _run() -> tuple[Spec, CostVector, dict[str, Any]]:
            sp = (
                self.journal.get_spec(spec_digest)
                if spec_digest
                else self.journal.get_latest_spec()
            )
            return sp, CostVector(), {"spec_digest": sp.spec_digest}

        return self._traced("spec.get", {"spec_digest": spec_digest}, _run)

    def spec_amend(
        self,
        *,
        base_spec_digest: str,
        scientist_id: str,
        new_constraints: dict[str, dict[str, Any]],
        new_robustness_spec: dict[str, Any] | None = None,
        rationale: str = "",
    ) -> tuple[Spec, str]:
        def _run() -> tuple[Spec, CostVector, dict[str, Any]]:
            sp = self.scientist.amend_spec(
                base_spec_digest=base_spec_digest,
                scientist_id=scientist_id,
                new_constraints=new_constraints,
                new_robustness_spec=new_robustness_spec,
                rationale=rationale,
            )
            return sp, CostVector(), {"new_spec_digest": sp.spec_digest}

        return self._traced(
            "spec.amend",
            {"base_spec_digest": base_spec_digest, "scientist_id": scientist_id},
            _run,
        )

    def budget_status(self) -> tuple[dict[str, Any], str]:
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            tot = self.journal.total_cost()
            max_calls: int | None = None
            remaining: int | None = None
            try:
                sp = self.journal.get_latest_spec()
                if "max_reference_oracle_calls" in sp.budget_limits:
                    max_calls = int(sp.budget_limits["max_reference_oracle_calls"])
                    remaining = max(0, max_calls - tot.oracle_calls)
            except KeyError:
                pass
            out = {
                "zone_c_digest": self.zone_c_digest,
                "domain_pack_id": self.pack.pack_id,
                "total_oracle_calls": tot.oracle_calls,
                "max_reference_oracle_calls": max_calls,
                "remaining_oracle_calls": remaining,
                "total_compute_sec": tot.compute_sec,
                "total_wall_sec": tot.wall_sec,
                "forge_and_qual_oracle_calls": tot.forge_and_qual_oracle_calls,
                "forge_and_qual_compute_sec": tot.forge_and_qual_compute_sec,
            }
            return out, CostVector(), out

        return self._traced("budget.status", {}, _run)

    # =========================================================================
    # Group B: Self-Forged Tool Metrology & Registry (4 verbs)
    # =========================================================================
    def tool_register(
        self,
        *,
        name: str,
        version: str,
        kind: ToolKind,
        entrypoint_path: str | Path,
        callable_name: str,
        validity_envelope: dict[str, Any],
        description: str = "",
        parent_tool_digest: str | None = None,
    ) -> tuple[ToolRecord, str]:
        def _run() -> tuple[ToolRecord, CostVector, dict[str, Any]]:
            rec = self.qualify_engine.register_tool(
                name=name,
                version=version,
                kind=kind,
                entrypoint_path=entrypoint_path,
                callable_name=callable_name,
                validity_envelope=validity_envelope,
                generation=self.next_generation(parent_digest=parent_tool_digest),
                description=description,
                parent_tool_digest=parent_tool_digest,
            )
            return rec, CostVector(), {"tool_digest": rec.tool_digest}

        return self._traced(
            "tool.register", {"name": name, "version": version, "kind": kind.value}, _run
        )

    def tool_qualify(
        self,
        *,
        tool_digest: str,
        spec_digest: str,
        run_tier1: bool = True,
        n_cal: int = 8,
        max_allowed_error: float = 0.05,
        seed: int = 20261126,
        grad_callable_name: str | None = None,
        allow_custom_seed: bool = False,
        min_n_cal_floor: int | None = None,
        max_error_ceiling: float = 0.25,
        incremental: bool = False,
    ) -> tuple[QualificationCertificate, str]:
        eff_min_floor = (
            int(min_n_cal_floor)
            if min_n_cal_floor is not None
            else (2 if incremental else 4)
        )

        def _run() -> tuple[QualificationCertificate, CostVector, dict[str, Any]]:
            spec = self.journal.get_spec(spec_digest)
            if self._is_library_revoked(tool_digest):
                self._synced_library_tool_set.discard(tool_digest)
                raise ValueError(
                    f"Tool '{tool_digest}' has been revoked in the shared Zone B tool library "
                    "and cannot be qualified."
                )
            if incremental:
                tool_rec, _ = self.journal.get_tool(tool_digest)
                if tool_rec.parent_tool_digest and self._is_library_revoked(
                    tool_rec.parent_tool_digest
                ):
                    self._synced_library_tool_set.discard(tool_rec.parent_tool_digest)
                    raise ValueError(
                        f"Parent tool '{tool_rec.parent_tool_digest}' has been revoked in the "
                        "shared Zone B tool library and cannot be incrementally expanded."
                    )
            qual_spent = [0]

            def _budget_guard(planned: int) -> None:
                try:
                    self._require_oracle_budget(planned, spec=spec, extra_spent=qual_spent[0])
                except BudgetExhaustedError as exc:
                    if qual_spent[0] > 0:
                        exc.partial_cost = CostVector(
                            oracle_calls=qual_spent[0],
                            forge_and_qual_oracle_calls=qual_spent[0],
                        )
                    raise
                qual_spent[0] += int(planned)

            kwargs: dict[str, Any] = {
                "tool_digest": tool_digest,
                "spec": spec,
                "run_tier1": run_tier1,
                "n_cal": n_cal,
                "max_allowed_error": max_allowed_error,
                "seed": seed,
                "grad_callable_name": grad_callable_name,
            }
            sig_params = inspect.signature(self.qualify_engine.qualify_tool).parameters
            if "budget_guard" in sig_params:
                kwargs["budget_guard"] = _budget_guard
            elif run_tier1:
                self._require_oracle_budget(1, spec=spec)
            if "allow_custom_seed" in sig_params:
                kwargs["allow_custom_seed"] = allow_custom_seed
            if "min_n_cal_floor" in sig_params:
                kwargs["min_n_cal_floor"] = eff_min_floor
            if "max_error_ceiling" in sig_params:
                kwargs["max_error_ceiling"] = max_error_ceiling
            if "incremental" in sig_params:
                kwargs["incremental"] = bool(incremental)

            cert = self.qualify_engine.qualify_tool(**kwargs)
            return (
                cert,
                cert.calibration_cost,
                {
                    "certificate_id": cert.certificate_id,
                    "status": cert.status.value,
                    "max_error": cert.max_error,
                    "speedup": cert.speedup,
                    "incremental": bool(incremental),
                },
            )

        return self._traced(
            "tool.qualify",
            {
                "tool_digest": tool_digest,
                "run_tier1": run_tier1,
                "n_cal": n_cal,
                "incremental": bool(incremental),
            },
            _run,
        )

    def tool_expand_envelope(
        self,
        *,
        parent_tool_digest: str,
        new_validity_envelope: dict[str, Any],
        spec_digest: str,
        n_delta: int = 3,
        max_allowed_error: float = 0.05,
        grad_callable_name: str | None = None,
        allow_custom_seed: bool = False,
        seed: int = 20261126,
        version: str | None = None,
    ) -> tuple[tuple[ToolRecord, QualificationCertificate], str]:
        """Incrementally expand a qualified parent tool's validity_envelope via delta-strip calibration."""
        def _run() -> tuple[tuple[ToolRecord, QualificationCertificate], CostVector, dict[str, Any]]:
            spec = self.journal.get_spec(spec_digest)
            if self._is_library_revoked(parent_tool_digest):
                self._synced_library_tool_set.discard(parent_tool_digest)
                raise ValueError(
                    f"Parent tool '{parent_tool_digest}' has been revoked in the shared Zone B "
                    "tool library and cannot have its validity envelope expanded."
                )
            qual_spent = [0]

            def _budget_guard(planned: int) -> None:
                try:
                    self._require_oracle_budget(planned, spec=spec, extra_spent=qual_spent[0])
                except BudgetExhaustedError as exc:
                    if qual_spent[0] > 0:
                        exc.partial_cost = CostVector(
                            oracle_calls=qual_spent[0],
                            forge_and_qual_oracle_calls=qual_spent[0],
                        )
                    raise
                qual_spent[0] += int(planned)

            child_tool, cert = self.qualify_engine.expand_envelope(
                parent_tool_digest=parent_tool_digest,
                new_validity_envelope=new_validity_envelope,
                spec=spec,
                n_delta=n_delta,
                max_allowed_error=max_allowed_error,
                grad_callable_name=grad_callable_name,
                budget_guard=_budget_guard,
                allow_custom_seed=allow_custom_seed,
                seed=seed,
                generation=self.next_generation(parent_digest=parent_tool_digest),
                version=version,
            )
            cal_cost = getattr(cert, "calibration_cost", None)
            if not isinstance(cal_cost, CostVector):
                cal_cost = getattr(cert, "forge_and_qual_cost", CostVector())
            return (
                (child_tool, cert),
                cal_cost,
                {
                    "parent_tool_digest": parent_tool_digest,
                    "tool_digest": child_tool.tool_digest,
                    "certificate_id": cert.certificate_id,
                    "status": cert.status.value,
                    "max_error": cert.max_error,
                    "speedup": cert.speedup,
                },
            )

        return self._traced(
            "tool.expand_envelope",
            {
                "parent_tool_digest": parent_tool_digest,
                "spec_digest": spec_digest,
                "n_delta": n_delta,
            },
            _run,
        )

    def tool_promote_to_library(
        self,
        *,
        tool_digest: str,
        task_id: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Promote a verified TIER1_CALIBRATED non-rolled-back tool to the shared Zone B tool library."""
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            if self.tool_library is None:
                raise ValueError(
                    "No shared Zone B tool_library is configured on this MetronHarness."
                )
            self.journal.get_tool(tool_digest)
            if self.journal.is_tool_rolled_back(tool_digest):
                raise ValueError(
                    f"Cannot promote rolled-back tool '{tool_digest}' to shared Zone B tool library."
                )
            if self._is_library_revoked(tool_digest):
                self._synced_library_tool_set.discard(tool_digest)
                raise ValueError(
                    f"Cannot promote tool '{tool_digest}': revoked in shared Zone B tool library."
                )
            cert = self.journal.get_latest_certificate(
                tool_digest, zone_c_digest=self.zone_c_digest
            )
            if cert is None or cert.status != QualificationStatus.TIER1_CALIBRATED:
                status_str = cert.status.value if cert is not None else "UNQUALIFIED"
                raise ValueError(
                    f"Cannot promote tool '{tool_digest}': requires TIER1_CALIBRATED certificate "
                    f"under current zone_c_digest '{self.zone_c_digest}' (got {status_str})."
                )
            summary = self.tool_library.promote_from_journal(
                self.journal,
                tool_digest,
                source_session_id=self.session_id,
                task_id=task_id,
            )
            return (
                summary,
                CostVector(),
                {
                    "tool_digest": tool_digest,
                    "task_id": task_id,
                    "promoted": bool(summary.get("promoted", True)),
                },
            )

        return self._traced(
            "tool.promote_to_library",
            {"tool_digest": tool_digest, "task_id": task_id},
            _run,
        )

    def tool_list(self) -> tuple[list[dict[str, Any]], str]:
        def _run() -> tuple[list[dict[str, Any]], CostVector, dict[str, Any]]:
            out = []
            for t in self.journal.list_tools(domain_pack_id=self.pack.pack_id):
                cert = self.journal.get_latest_certificate(
                    t.tool_digest, zone_c_digest=self.zone_c_digest
                )
                rolled_back = self.journal.is_tool_rolled_back(t.tool_digest)
                lib_revoked = self._is_library_revoked(t.tool_digest)
                if lib_revoked:
                    self._synced_library_tool_set.discard(t.tool_digest)
                out.append(
                    {
                        "tool_digest": t.tool_digest,
                        "name": t.name,
                        "version": t.version,
                        "kind": t.kind.value,
                        "validity_envelope": t.validity_envelope,
                        "qualification_status": cert.status.value if cert else "UNQUALIFIED",
                        "rolled_back": rolled_back or lib_revoked,
                        "library_revoked": lib_revoked,
                        "max_error": cert.max_error if cert else None,
                        "speedup": cert.speedup if cert else None,
                        "from_tool_library": t.tool_digest in self._synced_library_tool_set,
                    }
                )
            return out, CostVector(), {"count": len(out)}

        return self._traced("tool.list", {}, _run)

    def tool_check_envelope(
        self, *, tool_digest: str, descriptors: dict[str, float]
    ) -> tuple[dict[str, Any], str]:
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            cert = self.journal.get_latest_certificate(
                tool_digest, zone_c_digest=self.zone_c_digest
            )
            if cert is None:
                res = {"in_envelope": False, "violations": ["no_valid_certificate_for_zone_c"]}
            else:
                strict_violations: list[str] = []
                for key, bounds in cert.validity_envelope.items():
                    if (
                        isinstance(bounds, (list, tuple))
                        and len(bounds) == 2
                        and isinstance(bounds[0], (int, float))
                        and not isinstance(bounds[0], bool)
                        and isinstance(bounds[1], (int, float))
                        and not isinstance(bounds[1], bool)
                    ):
                        if key not in descriptors or descriptors[key] is None:
                            strict_violations.append(f"missing_descriptor:{key}")
                            continue
                        val = descriptors[key]
                        if (
                            isinstance(val, bool)
                            or not isinstance(val, (int, float))
                            or not math.isfinite(float(val))
                        ):
                            strict_violations.append(f"non_finite_descriptor:{key}={val}")
                chk = self.pack.check_envelope(descriptors, cert.validity_envelope)
                all_violations = list(dict.fromkeys([*strict_violations, *chk.violations]))
                res = {
                    "in_envelope": bool(chk.in_envelope) and len(all_violations) == 0,
                    "violations": all_violations,
                }
            return res, CostVector(), res

        return self._traced("tool.check_envelope", {"tool_digest": tool_digest}, _run)

    # =========================================================================
    # Group C: Candidate, On-Demand Oracle / Tool Eval, Authority, Scientist (4 verbs)
    # =========================================================================
    def candidate_canonicalize(
        self, *, raw_candidate: dict[str, Any], spec_digest: str
    ) -> tuple[CanonicalCandidate, str]:
        def _run() -> tuple[CanonicalCandidate, CostVector, dict[str, Any]]:
            spec = self.journal.get_spec(spec_digest)
            cand = self.pack.canonicalize(raw_candidate, spec)
            decl_faults = _check_declarative_constraints(cand, spec)
            if decl_faults:
                merged_faults = list(cand.feasibility_faults)
                seen_fm = {(f.code, f.message) for f in merged_faults}
                for df in decl_faults:
                    if (df.code, df.message) not in seen_fm:
                        merged_faults.append(df)
                        seen_fm.add((df.code, df.message))
                cand = CanonicalCandidate(
                    candidate_digest=cand.candidate_digest,
                    domain_pack_id=cand.domain_pack_id,
                    canonical_payload=cand.canonical_payload,
                    descriptors=cand.descriptors,
                    feasibility_faults=tuple(merged_faults),
                )
            return (
                cand,
                CostVector(),
                {
                    "candidate_digest": cand.candidate_digest,
                    "n_feasibility_faults": len(cand.feasibility_faults),
                },
            )

        return self._traced("candidate.canonicalize", {"spec_digest": spec_digest}, _run)

    def _eval_reference_cached(
        self,
        *,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str,
        spent_cost_ref: list[CostVector],
        replicate_id: int | None = None,
    ) -> tuple[OracleEvaluation, bool]:
        """Evaluate via Reference Oracle with content-addressed cache + hard budget gate."""
        cache_key_payload: dict[str, Any] = {
            "candidate_digest": candidate.candidate_digest,
            "spec_digest": spec.spec_digest,
            "fidelity_tier": fidelity_tier,
            "zone_c_digest": self.zone_c_digest,
        }
        if replicate_id is not None:
            cache_key_payload["replicate_id"] = int(replicate_id)
        cache_key = content_digest(cache_key_payload, prefix="cache")
        cached = self.journal.get_cached_eval(cache_key)
        if cached is not None:
            cached_stderr = {
                str(k): float(v) for k, v in (cached.get("metric_stderr") or {}).items()
            }
            cached_n_rep = int(cached.get("n_replicates", 1))
            ev = OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={k: float(v) for k, v in cached["metrics"].items()},
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(
                    Fault(
                        code=f["code"],
                        stage=f["stage"],
                        exactness=Exactness(f["exactness"]),
                        consequence=Consequence(f["consequence"]),
                        message=f["message"],
                        evidence=f.get("evidence", {}),
                    )
                    for f in cached["postflight_faults"]
                ),
                cost=CostVector(oracle_calls=0, compute_sec=0.0, wall_sec=0.0),
                metric_stderr=cached_stderr,
                n_replicates=cached_n_rep,
            )
            return ev, True

        try:
            self._require_oracle_budget(1, spec=spec)
        except BudgetExhaustedError as exc:
            if spent_cost_ref[0].oracle_calls > 0:
                exc.partial_cost = spent_cost_ref[0]
            raise

        ev = self.pack.evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)
        calls = max(1, int(ev.cost.oracle_calls))
        billed_cost = CostVector(
            oracle_calls=calls,
            compute_sec=float(ev.cost.compute_sec),
            wall_sec=float(ev.cost.wall_sec),
            tokens=int(ev.cost.tokens),
            forge_and_qual_oracle_calls=int(ev.cost.forge_and_qual_oracle_calls),
            forge_and_qual_compute_sec=float(ev.cost.forge_and_qual_compute_sec),
        )
        self._inflight_oracle_calls += calls
        spent_cost_ref[0] = spent_cost_ref[0] + billed_cost
        cache_entry: dict[str, Any] = {
            "metrics": ev.metrics,
            "compute_sec": float(ev.cost.compute_sec),
            "postflight_faults": [
                {
                    "code": f.code,
                    "stage": f.stage,
                    "exactness": f.exactness.value,
                    "consequence": f.consequence.value,
                    "message": f.message,
                    "evidence": f.evidence,
                }
                for f in ev.postflight_faults
            ],
        }
        if ev.metric_stderr:
            cache_entry["metric_stderr"] = dict(ev.metric_stderr)
        if int(ev.n_replicates) != 1:
            cache_entry["n_replicates"] = int(ev.n_replicates)
        self.journal.put_cached_eval(cache_key, cache_entry)
        if billed_cost != ev.cost:
            ev = OracleEvaluation(
                candidate_digest=ev.candidate_digest,
                spec_digest=ev.spec_digest,
                fidelity_tier=ev.fidelity_tier,
                metrics=dict(ev.metrics),
                evidence_source=ev.evidence_source,
                postflight_faults=ev.postflight_faults,
                cost=billed_cost,
                tool_digest=ev.tool_digest,
                error_band=ev.error_band,
                metric_stderr=dict(ev.metric_stderr),
                n_replicates=int(ev.n_replicates),
            )
        return ev, False

    def _eval_reference_with_replicates(
        self,
        *,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str,
        spent_cost_ref: list[CostVector],
        n_replicates: int = 1,
        replicate_id: int | None = None,
    ) -> tuple[OracleEvaluation, bool]:
        """Evaluate Reference Oracle with replicate-aware caching and unbiased standard error."""
        is_stochastic = bool(getattr(self.pack, "is_stochastic", False))
        if not is_stochastic:
            return self._eval_reference_cached(
                candidate=candidate,
                spec=spec,
                fidelity_tier=fidelity_tier,
                spent_cost_ref=spent_cost_ref,
            )

        # Stochastic DomainPack: never reuse a frozen first-draw cache across fresh draws.
        # Only consult/populate eval_cache when an explicit replicate_id is given with n_replicates == 1.
        if n_replicates == 1 and replicate_id is not None:
            return self._eval_reference_cached(
                candidate=candidate,
                spec=spec,
                fidelity_tier=fidelity_tier,
                spent_cost_ref=spent_cost_ref,
                replicate_id=replicate_id,
            )

        try:
            self._require_oracle_budget(n_replicates, spec=spec)
        except BudgetExhaustedError as exc:
            if spent_cost_ref[0].oracle_calls > 0:
                exc.partial_cost = spent_cost_ref[0]
            raise

        draws: list[OracleEvaluation] = []
        agg_cost = CostVector()
        for draw_idx in range(n_replicates):
            if draw_idx > 0:
                try:
                    self._require_oracle_budget(n_replicates - draw_idx, spec=spec)
                except BudgetExhaustedError as exc:
                    if spent_cost_ref[0].oracle_calls > 0:
                        exc.partial_cost = spent_cost_ref[0]
                    raise
            ev_i = self.pack.evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)
            calls_i = max(1, int(ev_i.cost.oracle_calls))
            cost_i = CostVector(
                oracle_calls=calls_i,
                compute_sec=float(ev_i.cost.compute_sec),
                wall_sec=float(ev_i.cost.wall_sec),
                tokens=int(ev_i.cost.tokens),
                forge_and_qual_oracle_calls=int(ev_i.cost.forge_and_qual_oracle_calls),
                forge_and_qual_compute_sec=float(ev_i.cost.forge_and_qual_compute_sec),
            )
            self._inflight_oracle_calls += calls_i
            spent_cost_ref[0] = spent_cost_ref[0] + cost_i
            agg_cost = agg_cost + cost_i
            draws.append(ev_i)

        if n_replicates == 1:
            ev0 = draws[0]
            return (
                OracleEvaluation(
                    candidate_digest=candidate.candidate_digest,
                    spec_digest=spec.spec_digest,
                    fidelity_tier=ev0.fidelity_tier,
                    metrics=dict(ev0.metrics),
                    evidence_source=ev0.evidence_source,
                    postflight_faults=ev0.postflight_faults,
                    cost=agg_cost,
                    tool_digest=ev0.tool_digest,
                    error_band=ev0.error_band,
                    metric_stderr=dict(ev0.metric_stderr),
                    n_replicates=int(ev0.n_replicates),
                ),
                False,
            )

        common_keys = sorted(set.intersection(*(set(d.metrics.keys()) for d in draws)))
        agg_metrics: dict[str, float] = {}
        agg_stderr: dict[str, float] = {}
        for k in common_keys:
            raw_vals = [d.metrics[k] for d in draws]
            if not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_vals
            ):
                continue
            vals = [float(v) for v in raw_vals]
            mean_v = sum(vals) / n_replicates
            if all(math.isfinite(v) for v in vals):
                sample_var = sum((v - mean_v) ** 2 for v in vals) / (n_replicates - 1)
                stderr_v = math.sqrt(max(0.0, sample_var) / n_replicates)
            else:
                stderr_v = float("nan")
            agg_metrics[k] = mean_v
            agg_stderr[k] = stderr_v

        merged_faults: list[Fault] = []
        seen_faults: set[tuple[str, str, str]] = set()
        for d in draws:
            for f in d.postflight_faults:
                fk = (f.code, f.stage, f.message)
                if fk not in seen_faults:
                    merged_faults.append(f)
                    seen_faults.add(fk)

        return (
            OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=draws[0].fidelity_tier,
                metrics=agg_metrics,
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(merged_faults),
                cost=agg_cost,
                metric_stderr=agg_stderr,
                n_replicates=n_replicates,
            ),
            False,
        )

    def _detect_cross_fidelity_discrepancies(
        self,
        *,
        candidate: CanonicalCandidate,
        spec: Spec,
        curr_tier: str,
        curr_metrics: dict[str, float],
        curr_faults: list[Fault],
    ) -> list[Fault]:
        """Compare a REFERENCE_ORACLE evaluation against prior evaluations at other fidelity tiers."""
        prior_evals = self.journal.list_evals_for_candidate(
            candidate.candidate_digest, spec.spec_digest, self.zone_c_digest
        )
        if not prior_evals:
            return []

        tol = float(
            spec.objectives.get(
                "fidelity_agreement_tol",
                spec.budget_limits.get("fidelity_agreement_tol", 0.15),
            )
        )
        primary_key = spec.objectives.get("primary", {}).get("name")
        curr_rank = fidelity_tier_rank(curr_tier)
        curr_has_exact = any(f.exactness == Exactness.EXACT for f in curr_faults)

        discrepancy_faults: list[Fault] = []
        checked_tiers: set[str] = set()
        # Compare against the latest evaluation per distinct fidelity_tier
        for prev in reversed(prior_evals):
            if prev.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                continue
            prev_payload = prev.get("payload", {})
            prev_tier = str(prev_payload.get("fidelity_tier", "reference"))
            if prev_tier == curr_tier or prev_tier in checked_tiers:
                continue
            checked_tiers.add(prev_tier)

            prev_rank = fidelity_tier_rank(prev_tier)
            prev_metrics = prev_payload.get("metrics", {})
            prev_ruling = self.journal.get_ruling(prev["record_id"])
            prev_has_exact = bool(prev_ruling and prev_ruling.exact_faults)

            higher_tier = curr_tier if curr_rank >= prev_rank else prev_tier
            lower_tier = prev_tier if curr_rank >= prev_rank else curr_tier
            hi_metrics = curr_metrics if curr_rank >= prev_rank else prev_metrics
            lo_metrics = prev_metrics if curr_rank >= prev_rank else curr_metrics

            metric_diffs: list[dict[str, Any]] = []
            shared_keys = sorted(set(curr_metrics.keys()) & set(prev_metrics.keys()))
            for mk in shared_keys:
                if mk != primary_key and (
                    mk in _NON_PHYSICAL_METRIC_KEYS
                    or any(mk.endswith(suf) for suf in _NON_PHYSICAL_METRIC_SUFFIXES)
                ):
                    continue
                if not isinstance(hi_metrics.get(mk), (int, float)) or not isinstance(
                    lo_metrics.get(mk), (int, float)
                ):
                    continue
                v_hi = float(hi_metrics[mk])
                v_lo = float(lo_metrics[mk])
                if abs(v_hi) < 1e-9 and abs(v_lo) < 1e-9:
                    continue
                rel_diff = abs(v_lo - v_hi) / max(abs(v_hi), 1e-12)
                if rel_diff > tol:
                    metric_diffs.append(
                        {
                            "metric": mk,
                            "lower_tier": lower_tier,
                            "higher_tier": higher_tier,
                            "lower_value": v_lo,
                            "higher_value": v_hi,
                            "rel_diff": rel_diff,
                            "tol": tol,
                        }
                    )

            higher_failed_lower_passed = (
                (curr_rank > prev_rank and curr_has_exact and not prev_has_exact)
                or (prev_rank > curr_rank and prev_has_exact and not curr_has_exact)
            )
            if metric_diffs or higher_failed_lower_passed:
                reasons_parts: list[str] = []
                if metric_diffs:
                    worst = max(metric_diffs, key=lambda d: d["rel_diff"])
                    reasons_parts.append(
                        f"metric '{worst['metric']}' rel_diff={worst['rel_diff']:.4g} > tol={tol:.4g} "
                        f"({lower_tier}={worst['lower_value']:.5g} vs {higher_tier}={worst['higher_value']:.5g})"
                    )
                if higher_failed_lower_passed:
                    reasons_parts.append(
                        f"higher-fidelity tier '{higher_tier}' emitted EXACT faults while '{lower_tier}' passed"
                    )
                discrepancy_faults.append(
                    Fault(
                        code=CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                        stage="cross_fidelity_audit",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.UNVERIFIABLE,
                        message=(
                            f"Cross-fidelity oracle disagreement ({lower_tier} vs {higher_tier}): "
                            + "; ".join(reasons_parts)
                        ),
                        evidence={
                            "lower_tier": lower_tier,
                            "higher_tier": higher_tier,
                            "compared_record_id": prev["record_id"],
                            "tolerance": tol,
                            "metric_discrepancies": metric_diffs,
                            "higher_failed_lower_passed": higher_failed_lower_passed,
                        },
                    )
                )
        return discrepancy_faults

    def oracle_evaluate(
        self,
        *,
        candidate: CanonicalCandidate,
        spec_digest: str,
        assessment_role: AssessmentRole,
        fidelity_tier: str = "reference",
        tool_digest: str | None = None,
        run_robustness: bool = False,
        authority_grant_id: str | None = None,
        waiver_grant_id: str | None = None,
        edges: list[Edge] | None = None,
        n_replicates: int = 1,
        replicate_id: int | None = None,
    ) -> tuple[dict[str, Any], str]:
        """On-demand evaluation via Reference Oracle OR Qualified AI-Forged Tool + Dispatch Ruling."""
        if not isinstance(assessment_role, AssessmentRole):
            raise TypeError("assessment_role must be explicitly provided as AssessmentRole.")
        n_replicates = _validate_n_replicates(n_replicates)
        if replicate_id is not None and (
            isinstance(replicate_id, bool) or not isinstance(replicate_id, int)
        ):
            raise ValueError(
                f"replicate_id must be an integer or None, got {replicate_id!r}."
            )

        is_stochastic = bool(getattr(self.pack, "is_stochastic", False))
        eff_replicates = n_replicates if (is_stochastic and tool_digest is None) else 1
        eff_replicate_id = replicate_id if (is_stochastic and tool_digest is None) else None

        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            spec = self.journal.get_spec(spec_digest)

            # High-fidelity / external / experimental oracle runs require an explicit authority grant.
            if tool_digest is None and fidelity_tier_rank(fidelity_tier) >= 3:
                self.authority.verify_grant(
                    grant_id=authority_grant_id,
                    expected_action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                    expected_subject_digest=candidate.candidate_digest,
                )
            if waiver_grant_id is not None:
                self.authority.verify_grant(
                    grant_id=waiver_grant_id,
                    expected_action=AuthorityAction.WAIVER,
                    expected_subject_digest=candidate.candidate_digest,
                )

            inflight_before = self._inflight_oracle_calls
            spent_cost_ref = [CostVector()]
            try:
                variants: list[CanonicalCandidate] | None = None
                if run_robustness:
                    variants = self.pack.perturb(candidate, spec)
                    if is_stochastic and tool_digest is None:
                        if eff_replicates == 1 and eff_replicate_id is not None:
                            seen_keys: set[str] = set()
                            planned_total = 0
                            for cand_item in [candidate, *variants]:
                                ck = content_digest(
                                    {
                                        "candidate_digest": cand_item.candidate_digest,
                                        "spec_digest": spec.spec_digest,
                                        "fidelity_tier": fidelity_tier,
                                        "zone_c_digest": self.zone_c_digest,
                                        "replicate_id": int(eff_replicate_id),
                                    },
                                    prefix="cache",
                                )
                                if ck in seen_keys:
                                    continue
                                seen_keys.add(ck)
                                if self.journal.get_cached_eval(ck) is None:
                                    planned_total += 1
                        else:
                            planned_total = (1 + len(variants)) * eff_replicates
                        if planned_total > 0:
                            self._require_oracle_budget(planned_total, spec=spec)

                if tool_digest is not None:
                    if self.journal.is_tool_rolled_back(tool_digest):
                        raise ValueError(
                            f"Tool '{tool_digest}' has been rolled back via RSI and cannot be invoked."
                        )
                    if self._is_library_revoked(tool_digest):
                        self._synced_library_tool_set.discard(tool_digest)
                        raise ValueError(
                            f"Tool '{tool_digest}' has been revoked in the shared Zone B tool "
                            "library and cannot be invoked."
                        )
                    ev = self.qualify_engine.invoke_tool(
                        tool_digest=tool_digest,
                        candidate=candidate,
                        spec=spec,
                        assessment_role=assessment_role,
                    )
                    cache_hit = False
                    if (
                        self.tool_library is not None
                        and tool_digest in self._synced_library_tool_set
                        and not self._is_library_revoked(tool_digest)
                        and not any(f.exactness == Exactness.EXACT for f in ev.postflight_faults)
                    ):
                        self.tool_library.record_reuse(
                            tool_digest,
                            oracle_saved=1,
                            task_id=spec.spec_digest,
                        )
                else:
                    ev, cache_hit = self._eval_reference_with_replicates(
                        candidate=candidate,
                        spec=spec,
                        fidelity_tier=fidelity_tier,
                        spent_cost_ref=spent_cost_ref,
                        n_replicates=eff_replicates,
                        replicate_id=eff_replicate_id,
                    )

                all_faults: list[Fault] = list(candidate.feasibility_faults)
                seen_codes = {(f.code, f.message) for f in all_faults}
                for df in _check_declarative_constraints(candidate, spec):
                    if (df.code, df.message) not in seen_codes:
                        all_faults.append(df)
                        seen_codes.add((df.code, df.message))
                for f in ev.postflight_faults:
                    if (f.code, f.message) not in seen_codes:
                        all_faults.append(f)
                        seen_codes.add((f.code, f.message))

                total_cost = ev.cost
                worst_case_metrics: dict[str, float] = {}
                worst_case_stderr: dict[str, float] = {}
                perturbed_faults: list[dict[str, Any]] = []
                perturbed_exact_faults: list[dict[str, Any]] = []
                perturbed_constraint_violations: list[dict[str, Any]] = []
                failed_variant_indices: list[int] = []
                worst_case_feasible: bool | None = None

                if run_robustness:
                    assert variants is not None
                    primary_key = spec.objectives["primary"]["name"]
                    higher = spec.objectives["primary"].get("direction", "higher") == "higher"
                    min_ratio = float(spec.robustness_spec.get("min_retention_ratio", 0.0))
                    require_perturbed_feasibility = bool(
                        spec.robustness_spec.get("require_perturbed_feasibility", True)
                    )
                    require_perturbed_preflight = bool(
                        spec.robustness_spec.get("require_perturbed_preflight", False)
                    )

                    variant_entries: list[tuple[int, float, float]] = []
                    for v_idx, v in enumerate(variants):
                        if tool_digest is not None:
                            # Apples-to-apples: evaluate perturbations with the SAME qualified tool!
                            vev = self.qualify_engine.invoke_tool(
                                tool_digest=tool_digest,
                                candidate=v,
                                spec=spec,
                                assessment_role=assessment_role,
                            )
                            for vf in vev.postflight_faults:
                                if (vf.code, vf.message) not in seen_codes:
                                    all_faults.append(vf)
                                    seen_codes.add((vf.code, vf.message))
                        else:
                            vev, _ = self._eval_reference_with_replicates(
                                candidate=v,
                                spec=spec,
                                fidelity_tier=fidelity_tier,
                                spent_cost_ref=spent_cost_ref,
                                n_replicates=eff_replicates,
                                replicate_id=eff_replicate_id,
                            )
                        total_cost = total_cost + vev.cost
                        if primary_key in vev.metrics:
                            variant_entries.append(
                                (
                                    v_idx,
                                    float(vev.metrics[primary_key]),
                                    float(vev.metric_stderr.get(primary_key, 0.0)),
                                )
                            )

                        # Collect blocking perturbed faults: declarative spec constraints,
                        # optional pack preflight hard checks, and blocking postflight faults
                        # (both EXACT and THRESHOLD, plus any UNVERIFIABLE consequence).
                        var_blocking: list[Fault] = []
                        var_seen: set[tuple[str, str, str]] = set()

                        def _add_var_fault(flt: Fault) -> None:
                            fk = (flt.code, flt.stage, flt.message)
                            if fk not in var_seen:
                                var_seen.add(fk)
                                var_blocking.append(flt)

                        for df in _check_declarative_constraints(v, spec):
                            _add_var_fault(df)
                        if require_perturbed_preflight:
                            for pf in v.feasibility_faults:
                                if (
                                    pf.exactness in (Exactness.EXACT, Exactness.THRESHOLD)
                                    or pf.consequence == Consequence.UNVERIFIABLE
                                ):
                                    _add_var_fault(pf)
                            for pf in self.pack.check_hard_feasibility(v, spec):
                                if (
                                    pf.exactness in (Exactness.EXACT, Exactness.THRESHOLD)
                                    or pf.consequence == Consequence.UNVERIFIABLE
                                ):
                                    _add_var_fault(pf)
                        for vf in vev.postflight_faults:
                            if (
                                vf.exactness in (Exactness.EXACT, Exactness.THRESHOLD)
                                or vf.consequence == Consequence.UNVERIFIABLE
                            ):
                                _add_var_fault(vf)

                        if var_blocking:
                            failed_variant_indices.append(v_idx)
                            for bf in var_blocking:
                                rec_bf = {
                                    "variant_index": v_idx,
                                    "candidate_digest": v.candidate_digest,
                                    "code": bf.code,
                                    "stage": bf.stage,
                                    "exactness": bf.exactness.value,
                                    "consequence": bf.consequence.value,
                                    "message": bf.message,
                                    "evidence": _sanitize_evidence_value(dict(bf.evidence)),
                                }
                                perturbed_faults.append(rec_bf)
                                perturbed_constraint_violations.append(rec_bf)
                                if bf.exactness == Exactness.EXACT:
                                    perturbed_exact_faults.append(rec_bf)

                    worst_case_feasible = len(perturbed_faults) == 0

                    wc_var_idx: int | None = None
                    if variant_entries:
                        if higher:
                            wc_var_idx, wc_val, wc_stderr = min(
                                variant_entries, key=lambda item: item[1]
                            )
                        else:
                            wc_var_idx, wc_val, wc_stderr = max(
                                variant_entries, key=lambda item: item[1]
                            )
                        worst_case_metrics[primary_key] = wc_val
                        if is_stochastic and tool_digest is None and wc_stderr >= 0.0:
                            worst_case_stderr[primary_key] = wc_stderr
                        nom = ev.metrics[primary_key]
                        if min_ratio > 0.0:
                            ok = (
                                wc_val >= nom * min_ratio
                                if higher
                                else wc_val <= nom / max(min_ratio, 1e-9)
                            )
                            if not ok:
                                all_faults.append(
                                    Fault(
                                        code=CORE_F05_ROBUSTNESS_COLLAPSE,
                                        stage="tier2_robustness",
                                        exactness=Exactness.THRESHOLD,
                                        consequence=Consequence.WRONG_SIZE,
                                        message=(
                                            f"Worst-case perturbed '{primary_key}' ({wc_val:.5g}) "
                                            f"collapsed relative to nominal ({nom:.5g}) under retention {min_ratio}."
                                        ),
                                        evidence={
                                            "nominal": nom,
                                            "worst_case": wc_val,
                                            "n_variants": len(variants),
                                            "worst_case_variant_index": wc_var_idx,
                                        },
                                    )
                                )

                    if require_perturbed_feasibility and perturbed_faults:
                        f05_exactness = (
                            Exactness.EXACT if perturbed_exact_faults else Exactness.THRESHOLD
                        )
                        if any(
                            f["consequence"] == Consequence.UNVERIFIABLE.value
                            for f in perturbed_faults
                        ):
                            f05_consequence = Consequence.UNVERIFIABLE
                        elif any(
                            f["consequence"] == Consequence.WRONG_SUBJECT.value
                            for f in perturbed_faults
                        ):
                            f05_consequence = Consequence.WRONG_SUBJECT
                        else:
                            f05_consequence = Consequence.WRONG_SIZE
                        violating_codes = sorted({f["code"] for f in perturbed_faults})
                        f05_fault = Fault(
                            code=CORE_F05_ROBUSTNESS_COLLAPSE,
                            stage="tier2_robustness",
                            exactness=f05_exactness,
                            consequence=f05_consequence,
                            message=(
                                f"Perturbed hard/spec constraint violation on "
                                f"{len(failed_variant_indices)}/{len(variants)} robustness variants "
                                f"(codes={violating_codes})."
                            ),
                            evidence={
                                "n_variants": len(variants),
                                "n_failed_variants": len(failed_variant_indices),
                                "failed_variant_indices": failed_variant_indices,
                                "worst_case_variant_index": (
                                    wc_var_idx
                                    if wc_var_idx is not None
                                    else failed_variant_indices[0]
                                ),
                                "violating_fault_codes": violating_codes,
                                "perturbed_exact_faults": perturbed_exact_faults,
                                "perturbed_faults": perturbed_faults,
                                "perturbed_constraint_violations": perturbed_constraint_violations,
                                "perturbed_exact_fault_count": len(perturbed_exact_faults),
                                "worst_case_feasible": False,
                            },
                        )
                        if (f05_fault.code, f05_fault.message) not in seen_codes:
                            all_faults.append(f05_fault)
                            seen_codes.add((f05_fault.code, f05_fault.message))

                # Upgrade #3: Cross-Fidelity Discrepancy Detection (CORE_F06)
                xfid_faults: list[Fault] = []
                if ev.evidence_source == EvidenceSource.REFERENCE_ORACLE:
                    xfid_faults = self._detect_cross_fidelity_discrepancies(
                        candidate=candidate,
                        spec=spec,
                        curr_tier=ev.fidelity_tier,
                        curr_metrics=ev.metrics,
                        curr_faults=all_faults,
                    )
                    for xf in xfid_faults:
                        if (xf.code, xf.message) not in seen_codes:
                            all_faults.append(xf)
                            seen_codes.add((xf.code, xf.message))
            finally:
                self._inflight_oracle_calls = inflight_before

            safe_descriptors = {
                str(k): float(v)
                for k, v in (candidate.descriptors or {}).items()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            }
            rec_payload: dict[str, Any] = {
                "candidate_digest": candidate.candidate_digest,
                "spec_digest": spec.spec_digest,
                "fidelity_tier": ev.fidelity_tier,
                "metrics": ev.metrics,
                "metric_stderr": dict(ev.metric_stderr),
                "n_replicates": int(ev.n_replicates),
                "worst_case_metrics": worst_case_metrics,
                "worst_case_stderr": worst_case_stderr,
                "worst_case_feasible": worst_case_feasible,
                "perturbed_faults": perturbed_faults,
                "perturbed_exact_fault_count": len(perturbed_exact_faults),
                "perturbed_constraint_violations": perturbed_constraint_violations,
                "descriptors": safe_descriptors,
                "raw_candidate": candidate.canonical_payload,
                "tool_digest": ev.tool_digest,
                "error_band": ev.error_band,
            }
            if is_stochastic and tool_digest is None:
                rec_payload["is_stochastic"] = True
            if eff_replicate_id is not None and eff_replicates == 1:
                rec_payload["replicate_id"] = int(eff_replicate_id)

            record_id_input: dict[str, Any] = {
                "kind": "evaluation",
                "assessment_role": assessment_role.value,
                "zone_c_digest": self.zone_c_digest,
                "waiver_grant_id": waiver_grant_id,
                **rec_payload,
            }
            if is_stochastic and tool_digest is None:
                if eff_replicate_id is not None and eff_replicates == 1:
                    record_id_input["replicate_id"] = int(eff_replicate_id)
                else:
                    record_id_input["draw_seq"] = self.journal.current_seq() + 1

            record_id = content_digest(record_id_input, prefix="eval")
            ruling_id = content_digest(
                {"subject_id": record_id, "zone_c_digest": self.zone_c_digest},
                prefix="rule",
            )
            if self.journal.get_record(record_id) is None:
                ruling = Ruling(
                    ruling_id=ruling_id,
                    subject_id=record_id,
                    subject_digest=candidate.candidate_digest,
                    zone_c_digest=self.zone_c_digest,
                    assessment_role=assessment_role,
                    faults=tuple(all_faults),
                    waiver_grant_id=waiver_grant_id,
                    bounded_error_band=ev.error_band,
                )
                self.journal.put_record(
                    record_id=record_id,
                    kind="evaluation",
                    assessment_role=assessment_role,
                    zone_c_digest=self.zone_c_digest,
                    subject_digest=candidate.candidate_digest,
                    evidence_source=ev.evidence_source,
                    edges=list(edges or []),
                    payload=rec_payload,
                    generation=self.next_generation(),
                )
                self.journal.put_ruling(ruling)

            if xfid_faults:
                xfid_subject_id = f"xfid:{candidate.candidate_digest}:{spec.spec_digest}"
                xfid_ruling_id = content_digest(
                    {
                        "subject_id": xfid_subject_id,
                        "record_id": record_id,
                        "zone_c_digest": self.zone_c_digest,
                    },
                    prefix="rule",
                )
                self.journal.put_ruling(
                    Ruling(
                        ruling_id=xfid_ruling_id,
                        subject_id=xfid_subject_id,
                        subject_digest=candidate.candidate_digest,
                        zone_c_digest=self.zone_c_digest,
                        assessment_role=assessment_role,
                        faults=tuple(xfid_faults),
                    )
                )

            adm = compute_admission_view(
                self.journal, record_id, expected_zone_c_digest=self.zone_c_digest
            )

            out = {
                "record_id": record_id,
                "ruling_id": ruling_id,
                "candidate_digest": candidate.candidate_digest,
                "fidelity_tier": ev.fidelity_tier,
                "is_stochastic": bool(is_stochastic),
                "metrics": ev.metrics,
                "metric_stderr": dict(ev.metric_stderr),
                "n_replicates": int(ev.n_replicates),
                "worst_case_metrics": worst_case_metrics,
                "worst_case_stderr": worst_case_stderr,
                "worst_case_feasible": worst_case_feasible,
                "perturbed_faults": perturbed_faults,
                "perturbed_exact_fault_count": len(perturbed_exact_faults),
                "perturbed_constraint_violations": perturbed_constraint_violations,
                "error_band": ev.error_band,
                "admission_status": adm.status.value,
                "exact_rsi_admitted": adm.exact_rsi_admitted,
                "faults": [f.code for f in all_faults],
                "cross_fidelity_discrepancies": [f.evidence for f in xfid_faults],
                "cache_hit": cache_hit,
                "cost": {
                    "oracle_calls": total_cost.oracle_calls,
                    "compute_sec": total_cost.compute_sec,
                },
            }
            return out, total_cost, {
                "record_id": record_id,
                "admission_status": adm.status.value,
                "cache_hit": cache_hit,
                "n_replicates": int(ev.n_replicates),
                "faults": [f.code for f in all_faults],
                "cross_fidelity_discrepancies": len(xfid_faults),
            }

        return self._traced(
            "oracle.evaluate",
            {
                "candidate_digest": candidate.candidate_digest,
                "fidelity_tier": fidelity_tier,
                "tool_digest": tool_digest,
                "assessment_role": assessment_role.value,
                "run_robustness": run_robustness,
                "n_replicates": eff_replicates,
            },
            _run,
        )

    def export_multifidelity_residuals(
        self,
        spec_digest: str,
        *,
        low_tier: str = "reference",
        high_tier: str = "high_fidelity",
    ) -> list[dict[str, Any]]:
        """Extract paired (low_tier, high_tier) Reference Oracle residuals from the immutable Zone C journal."""
        if high_tier != "*" and low_tier == high_tier:
            return []

        primary_key: str | None = None
        try:
            sp = self.journal.get_spec(spec_digest)
            p_name = sp.objectives.get("primary", {}).get("name")
            if isinstance(p_name, str) and p_name:
                primary_key = p_name
        except KeyError:
            pass

        # list_records returns records in monotonic event_seq ASC order, so assigning in order
        # retains the latest evaluation per (candidate_digest, fidelity_tier).
        latest_by_cand: dict[str, dict[str, dict[str, Any]]] = {}
        for rec in self.journal.list_records(kind="evaluation"):
            if rec.get("zone_c_digest") != self.zone_c_digest:
                continue
            if rec.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                continue
            payload = rec.get("payload") or {}
            if payload.get("spec_digest") != spec_digest:
                continue
            cand_digest = rec.get("subject_digest") or payload.get("candidate_digest")
            if not isinstance(cand_digest, str) or not cand_digest:
                continue
            tier = str(payload.get("fidelity_tier", "reference"))
            latest_by_cand.setdefault(cand_digest, {})[tier] = rec

        def _ruling_has_f06_for_pair(ruling: Ruling | None, lt: str, ht: str) -> bool:
            if ruling is None:
                return False
            for f in ruling.faults:
                if f.code != CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT:
                    continue
                ev_lo = f.evidence.get("lower_tier")
                ev_hi = f.evidence.get("higher_tier")
                if ev_lo in (None, lt) and ev_hi in (None, ht):
                    return True
            return False

        rows: list[dict[str, Any]] = []
        for cand_digest, tiers_map in latest_by_cand.items():
            pairs: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
            if high_tier == "*":
                if low_tier == "*":
                    for lt, lrec in tiers_map.items():
                        lrank = fidelity_tier_rank(lt)
                        for ht, hrec in tiers_map.items():
                            if ht != lt and fidelity_tier_rank(ht) > lrank:
                                pairs.append((lt, lrec, ht, hrec))
                elif low_tier in tiers_map:
                    lrec = tiers_map[low_tier]
                    lrank = fidelity_tier_rank(low_tier)
                    for ht, hrec in tiers_map.items():
                        if ht != low_tier and fidelity_tier_rank(ht) > lrank:
                            pairs.append((low_tier, lrec, ht, hrec))
            else:
                if low_tier != high_tier and low_tier in tiers_map and high_tier in tiers_map:
                    pairs.append((low_tier, tiers_map[low_tier], high_tier, tiers_map[high_tier]))

            if not pairs:
                continue

            xfid_subject_id = f"xfid:{cand_digest}:{spec_digest}"
            xfid_rulings = [
                r
                for r in self.journal.list_rulings_for_subject_digest(
                    cand_digest, zone_c_digest=self.zone_c_digest
                )
                if r.subject_id == xfid_subject_id
            ]

            for lt, lrec, ht, hrec in pairs:
                lpayload = lrec.get("payload") or {}
                hpayload = hrec.get("payload") or {}
                lmetrics = dict(lpayload.get("metrics") or {})
                hmetrics = dict(hpayload.get("metrics") or {})

                eff_primary = primary_key
                if eff_primary is None:
                    shared = sorted(set(lmetrics.keys()) & set(hmetrics.keys()))
                    for mk in shared:
                        if mk not in _NON_PHYSICAL_METRIC_KEYS and not any(
                            mk.endswith(suf) for suf in _NON_PHYSICAL_METRIC_SUFFIXES
                        ):
                            eff_primary = mk
                            break
                    if eff_primary is None and shared:
                        eff_primary = shared[0]

                if not eff_primary or eff_primary not in lmetrics or eff_primary not in hmetrics:
                    continue
                raw_lo = lmetrics[eff_primary]
                raw_hi = hmetrics[eff_primary]
                if (
                    isinstance(raw_lo, bool)
                    or isinstance(raw_hi, bool)
                    or not isinstance(raw_lo, (int, float))
                    or not isinstance(raw_hi, (int, float))
                ):
                    continue
                low_primary = float(raw_lo)
                high_primary = float(raw_hi)
                if not (math.isfinite(low_primary) and math.isfinite(high_primary)):
                    continue

                primary_residual = high_primary - low_primary
                primary_rel_diff = abs(primary_residual) / max(abs(high_primary), 1e-12)

                low_ruling = self.journal.get_ruling(lrec["record_id"])
                high_ruling = self.journal.get_ruling(hrec["record_id"])
                high_exact_faults = (
                    list(dict.fromkeys(f.code for f in high_ruling.exact_faults))
                    if high_ruling is not None
                    else []
                )
                has_core_f06 = (
                    _ruling_has_f06_for_pair(high_ruling, lt, ht)
                    or _ruling_has_f06_for_pair(low_ruling, lt, ht)
                    or any(_ruling_has_f06_for_pair(xr, lt, ht) for xr in xfid_rulings)
                )

                descriptors = dict(
                    hpayload.get("descriptors") or lpayload.get("descriptors") or {}
                )
                raw_cand = hpayload.get("raw_candidate")
                if raw_cand is None:
                    raw_cand = lpayload.get("raw_candidate")
                raw_candidate = dict(raw_cand) if isinstance(raw_cand, dict) else {}

                rows.append(
                    {
                        "candidate_digest": cand_digest,
                        "descriptors": descriptors,
                        "raw_candidate": raw_candidate,
                        "low_tier": lt,
                        "high_tier": ht,
                        "low_record_id": str(lrec["record_id"]),
                        "high_record_id": str(hrec["record_id"]),
                        "primary_metric": eff_primary,
                        "low_primary": low_primary,
                        "high_primary": high_primary,
                        "primary_residual": primary_residual,
                        "primary_rel_diff": primary_rel_diff,
                        "low_metrics": lmetrics,
                        "high_metrics": hmetrics,
                        "has_core_f06": bool(has_core_f06),
                        "high_exact_faults": high_exact_faults,
                    }
                )

        rows.sort(
            key=lambda r: (
                r["candidate_digest"],
                fidelity_tier_rank(r["low_tier"]),
                fidelity_tier_rank(r["high_tier"]),
                r["low_tier"],
                r["high_tier"],
            )
        )
        return rows

    def anchor_register(
        self, anchor: PaperBaselineAnchor, spec_digest: str | None = None
    ) -> str:
        """Register an immutable Zone-C-sealed PaperBaselineAnchor in SQLite (setup/scientist only)."""
        def _run() -> tuple[str, CostVector, dict[str, Any]]:
            anchor_id = self.journal.put_anchor(anchor, spec_digest=spec_digest)
            return anchor_id, CostVector(), {"anchor_id": anchor_id, "paper_id": anchor.paper_id}

        anchor_id, _ = self._traced(
            "anchor.register",
            {"paper_id": anchor.paper_id, "task_kind": anchor.task_kind},
            _run,
        )
        return anchor_id

    def authority_request(
        self,
        *,
        action: AuthorityAction,
        subject_digest: str,
        signer_role: str,
        signer_id: str,
        reason: str,
    ) -> tuple[AuthorityGrant, str]:
        def _run() -> tuple[AuthorityGrant, CostVector, dict[str, Any]]:
            grant = self.authority.issue_grant(
                action=action,
                subject_digest=subject_digest,
                signer_role=signer_role,
                signer_id=signer_id,
                reason=reason,
            )
            return grant, CostVector(), {"grant_id": grant.grant_id, "action": action.value}

        return self._traced(
            "authority.request",
            {"action": action.value, "subject_digest": subject_digest, "signer_role": signer_role},
            _run,
        )

    def authority_request_pending(
        self,
        *,
        action: AuthorityAction,
        subject_digest: str,
        requested_by: str,
        reason: str,
        requested_role: str = "agent",
    ) -> tuple[dict[str, Any], str]:
        """Record a PENDING human authority request without minting a signed AuthorityGrant."""
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            req = self.authority.request_pending(
                action=action,
                subject_digest=subject_digest,
                requested_by=requested_by,
                reason=reason,
                requested_role=requested_role,
            )
            return req, CostVector(), {
                "request_id": req["request_id"],
                "action": action.value,
                "status": req["status"],
            }

        return self._traced(
            "authority.request_pending",
            {
                "action": action.value,
                "subject_digest": subject_digest,
                "requested_role": requested_role,
            },
            _run,
        )

    def authority_approve(
        self,
        *,
        request_id: str,
        signer_role: str,
        signer_id: str,
        decision_reason: str = "",
    ) -> tuple[AuthorityGrant, str]:
        """Approve a pending authority request out-of-band as a human scientist/maintainer."""
        def _run() -> tuple[AuthorityGrant, CostVector, dict[str, Any]]:
            grant, resolved = self.authority.approve_pending(
                request_id=request_id,
                signer_role=signer_role,
                signer_id=signer_id,
                decision_reason=decision_reason,
            )
            return grant, CostVector(), {
                "request_id": request_id,
                "grant_id": grant.grant_id,
                "status": resolved["status"],
            }

        return self._traced(
            "authority.approve",
            {"request_id": request_id, "signer_role": signer_role, "signer_id": signer_id},
            _run,
        )

    def authority_list_pending(
        self, *, status: str | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        def _run() -> tuple[list[dict[str, Any]], CostVector, dict[str, Any]]:
            items = self.journal.list_pending_authorities(status=status)
            return items, CostVector(), {"count": len(items), "status": status}

        return self._traced("authority.list_pending", {"status": status}, _run)

    def scientist_checkpoint(
        self,
        *,
        mode: str,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], str]:
        """Dispatch Track B critique, Track C blind review/judgment, or Beat-the-Paper check."""
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            if mode == "diagnostic_critique":
                res = self.scientist.record_diagnostic_critique(
                    generation=self.next_generation(), **kwargs
                )
            elif mode == "create_blind_packet":
                res = self.scientist.create_blind_review_packet(**kwargs)
            elif mode == "record_blind_judgment":
                res = self.scientist.record_blind_judgment(**kwargs)
            elif mode == "check_beat_the_paper":
                res = self.scientist.check_beat_the_paper(**kwargs)
            else:
                raise ValueError(f"Unsupported scientist.checkpoint mode: '{mode}'")
            return res, CostVector(), {"mode": mode}

        return self._traced("scientist.checkpoint", {"mode": mode}, _run)

    # =========================================================================
    # Group D: Evidence Journal & Bounded RSI (4 verbs)
    # =========================================================================
    def journal_record(
        self,
        *,
        kind: str,
        assessment_role: AssessmentRole,
        subject_digest: str,
        evidence_source: EvidenceSource,
        edges: list[Edge],
        payload: dict[str, Any],
        supersedes_id: str | None = None,
    ) -> tuple[str, str]:
        def _run() -> tuple[str, CostVector, dict[str, Any]]:
            if kind == "evaluation":
                raise ValueError(
                    "Direct journal_record(kind='evaluation') is forbidden under P1. "
                    "Only Zone C oracle_evaluate may mint evaluation records."
                )
            if evidence_source in (EvidenceSource.REFERENCE_ORACLE, EvidenceSource.QUALIFIED_TOOL):
                raise ValueError(
                    f"Direct journal_record(evidence_source='{evidence_source.value}') is forbidden under P1. "
                    "Only Zone C oracle_evaluate may mint reference_oracle or qualified_tool records."
                )
            rec_id = content_digest(
                {
                    "kind": kind,
                    "assessment_role": assessment_role.value,
                    "subject_digest": subject_digest,
                    "edges": [(e.kind.value, e.target_id) for e in edges],
                    "payload": payload,
                    "supersedes_id": supersedes_id,
                },
                prefix="rec",
            )
            self.journal.put_record(
                record_id=rec_id,
                kind=kind,
                assessment_role=assessment_role,
                zone_c_digest=self.zone_c_digest,
                subject_digest=subject_digest,
                evidence_source=evidence_source,
                edges=edges,
                payload=payload,
                generation=self.next_generation(parent_digest=supersedes_id),
                supersedes_id=supersedes_id,
            )
            return rec_id, CostVector(), {"record_id": rec_id, "kind": kind}

        return self._traced(
            "journal.record", {"kind": kind, "assessment_role": assessment_role.value}, _run
        )

    def journal_admission(self, node_id: str) -> tuple[AdmissionView, str]:
        def _run() -> tuple[AdmissionView, CostVector, dict[str, Any]]:
            view = compute_admission_view(
                self.journal, node_id, expected_zone_c_digest=self.zone_c_digest
            )
            return (
                view,
                CostVector(),
                {"node_id": node_id, "status": view.status.value, "exact": view.exact_rsi_admitted},
            )

        return self._traced("journal.admission", {"node_id": node_id}, _run)

    def rsi_propose_revision(self, **kwargs: Any) -> tuple[dict[str, Any], str]:
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            prop = self.rsi_engine.propose_revision(**kwargs)
            return prop, CostVector(), {"revision_id": prop["revision_id"]}

        return self._traced(
            "rsi.propose_revision",
            {"problem_event_id": kwargs.get("problem_event_id")},
            _run,
        )

    def trace_inspect(
        self, *, limit: int = 50, only_errors: bool = False
    ) -> tuple[list[dict[str, Any]], str]:
        """Inspect recent external Episodic Trace events (for grounding RSI proposals)."""
        events = self.journal.list_trace_events(limit=limit, only_errors=only_errors)
        return events, (events[-1]["trace_id"] if events else "trace-000000")

    def oracle_evaluate_batch(
        self,
        *,
        raw_candidates: list[dict[str, Any]],
        spec_digest: str,
        assessment_role: AssessmentRole,
        fidelity_tier: str = "reference",
        tool_digest: str | None = None,
        run_robustness: bool = False,
        n_replicates: int = 1,
    ) -> tuple[list[dict[str, Any]], str]:
        """Evaluate multiple candidates in one batch call (cuts MCP round-trips & latency)."""
        n_replicates = _validate_n_replicates(n_replicates)
        results: list[dict[str, Any]] = []
        last_tid = "trace-000000"
        for raw in raw_candidates:
            cand, _ = self.candidate_canonicalize(raw_candidate=raw, spec_digest=spec_digest)
            ev, last_tid = self.oracle_evaluate(
                candidate=cand,
                spec_digest=spec_digest,
                assessment_role=assessment_role,
                fidelity_tier=fidelity_tier,
                tool_digest=tool_digest,
                run_robustness=run_robustness,
                n_replicates=n_replicates,
            )
            results.append(ev)
        return results, last_tid

    def rsi_resolve_revision(
        self,
        *,
        revision_id: str,
        disposition: str,
        paired_outcomes: list[PairedOutcome],
        counterevidence_ref: str | None = None,
        notes: str = "",
    ) -> tuple[dict[str, Any], str]:
        def _run() -> tuple[dict[str, Any], CostVector, dict[str, Any]]:
            res = self.rsi_engine.resolve_revision(
                revision_id=revision_id,
                disposition=disposition,
                paired_outcomes=paired_outcomes,
                generation=self.next_generation(),
                counterevidence_ref=counterevidence_ref,
                notes=notes,
            )
            if disposition == "rollback" and self.tool_library is not None:
                cand_ref = res.get("candidate_ref")
                proposal = self.journal.get_revision_event(revision_id, "proposal")
                is_tool_ref = bool(
                    (proposal is not None and proposal.get("candidate_is_tool_digest"))
                    or (isinstance(cand_ref, str) and cand_ref.startswith("tool:"))
                )
                if is_tool_ref and isinstance(cand_ref, str) and cand_ref:
                    self.tool_library.mark_revoked(cand_ref, reason="rsi_rollback")
                    self._synced_library_tool_set.discard(cand_ref)
            return res, CostVector(), {"revision_id": revision_id, "disposition": disposition}

        return self._traced(
            "rsi.resolve_revision",
            {"revision_id": revision_id, "disposition": disposition},
            _run,
        )
