"""Read-only admission propagation view.

Hard constraints enforced structurally:
1. Never mutates or writes back to leaf records or rulings.
2. Admission propagates ONLY along `relied_on` edges; `used` edges never propagate.
3. The `diagnostic` / `independent_validation` membrane is absolute: relying on any
   `diagnostic` premise prevents an `independent_validation` node from being `ADMITTED`.
4. Any cycle or node with neither ruling nor premises resolves to `NOT_RECORDED`.
5. Zone C digest mismatch across premises degrades to `UNVERIFIABLE` (tamper-evident).
6. Exact-only RSI reward facet counts strictly `ADMITTED` / `ADMITTED_BOUNDED` without waiver.
"""

from __future__ import annotations

from dataclasses import dataclass

from metron.core.journal import JournalStore
from metron.core.types import (
    AdmissionStatus,
    AssessmentRole,
    EdgeKind,
    Fault,
)


@dataclass(frozen=True)
class AdmissionView:
    node_id: str
    status: AdmissionStatus
    exact_rsi_admitted: bool
    zone_c_digest: str | None
    blocking_faults: tuple[Fault, ...]
    degradation_reasons: tuple[str, ...]
    relied_on_chain: tuple[str, ...]


_STATUS_SEVERITY = {
    AdmissionStatus.ADMITTED: 0,
    AdmissionStatus.ADMITTED_BOUNDED: 1,
    AdmissionStatus.ADMITTED_UNDER_WAIVER: 2,
    AdmissionStatus.DIAGNOSTIC_ONLY: 3,
    AdmissionStatus.NOT_RECORDED: 4,
    AdmissionStatus.UNVERIFIABLE: 5,
    AdmissionStatus.BLOCKED: 6,
}


def _worst(a: AdmissionStatus, b: AdmissionStatus) -> AdmissionStatus:
    return a if _STATUS_SEVERITY[a] >= _STATUS_SEVERITY[b] else b


def compute_admission_view(
    journal: JournalStore,
    node_id: str,
    expected_zone_c_digest: str | None = None,
) -> AdmissionView:
    """Pure, read-only recomputation of admission status over the `relied_on` graph."""
    visited_stack: list[str] = []
    memo: dict[str, AdmissionView] = {}

    def _eval(curr_id: str) -> AdmissionView:
        if curr_id in memo:
            return memo[curr_id]
        if curr_id in visited_stack:
            return AdmissionView(
                node_id=curr_id,
                status=AdmissionStatus.NOT_RECORDED,
                exact_rsi_admitted=False,
                zone_c_digest=None,
                blocking_faults=(),
                degradation_reasons=(f"cycle_detected_at:{curr_id}",),
                relied_on_chain=(),
            )

        rec = journal.get_record(curr_id)
        if rec is None:
            return AdmissionView(
                node_id=curr_id,
                status=AdmissionStatus.NOT_RECORDED,
                exact_rsi_admitted=False,
                zone_c_digest=None,
                blocking_faults=(),
                degradation_reasons=(f"missing_record:{curr_id}",),
                relied_on_chain=(),
            )

        visited_stack.append(curr_id)
        try:
            role = AssessmentRole(rec["assessment_role"])
            rec_zone_c = rec["zone_c_digest"]
            ruling = journal.get_ruling_for_subject(curr_id)

            relied_edges = [
                e["target_id"]
                for e in rec.get("edges", [])
                if e.get("kind") == EdgeKind.RELIED_ON.value
            ]

            reasons: list[str] = []
            faults: list[Fault] = []
            chain: list[str] = []

            if expected_zone_c_digest and rec_zone_c != expected_zone_c_digest:
                reasons.append(
                    f"zone_c_digest_mismatch:{curr_id}({rec_zone_c}!={expected_zone_c_digest})"
                )

            if role == AssessmentRole.DIAGNOSTIC:
                local_status = AdmissionStatus.DIAGNOSTIC_ONLY
                local_exact = False
                reasons.append(f"diagnostic_regime:{curr_id}")
                if ruling is not None:
                    faults.extend(ruling.faults)
            elif ruling is not None:
                local_status = ruling.local_admission
                local_exact = ruling.exact_admitted_without_waiver
                faults.extend(ruling.faults)
                if ruling.waiver_grant_id is not None:
                    reasons.append(f"waiver_used:{ruling.waiver_grant_id}")
            elif relied_edges:
                # Node with no direct ruling inherits strictly from relied_on premises.
                local_status = AdmissionStatus.ADMITTED
                local_exact = True
            else:
                # Neither ruling nor relied_on premises -> NOT_RECORDED (never assume admitted!).
                local_status = AdmissionStatus.NOT_RECORDED
                local_exact = False
                reasons.append(f"no_ruling_and_no_premises:{curr_id}")

            status = local_status
            exact_ok = local_exact

            if expected_zone_c_digest and rec_zone_c != expected_zone_c_digest:
                status = _worst(status, AdmissionStatus.UNVERIFIABLE)
                exact_ok = False

            for target_id in relied_edges:
                prem = _eval(target_id)
                chain.append(target_id)
                chain.extend(prem.relied_on_chain)
                faults.extend(prem.blocking_faults)
                if prem.zone_c_digest and prem.zone_c_digest != rec_zone_c:
                    reasons.append(
                        f"premise_zone_c_drift:{curr_id}->{target_id}"
                    )
                    status = _worst(status, AdmissionStatus.UNVERIFIABLE)
                    exact_ok = False
                if prem.status == AdmissionStatus.DIAGNOSTIC_ONLY:
                    reasons.append(f"relied_on_diagnostic_premise:{target_id}")
                elif prem.status not in (
                    AdmissionStatus.ADMITTED,
                    AdmissionStatus.ADMITTED_BOUNDED,
                ):
                    reasons.append(f"degraded_premise:{target_id}={prem.status.value}")
                status = _worst(status, prem.status)
                exact_ok = exact_ok and prem.exact_rsi_admitted

            view = AdmissionView(
                node_id=curr_id,
                status=status,
                exact_rsi_admitted=exact_ok,
                zone_c_digest=rec_zone_c,
                blocking_faults=tuple(faults),
                degradation_reasons=tuple(dict.fromkeys(reasons)),
                relied_on_chain=tuple(dict.fromkeys(chain)),
            )
            memo[curr_id] = view
            return view
        finally:
            visited_stack.pop()

    return _eval(node_id)
