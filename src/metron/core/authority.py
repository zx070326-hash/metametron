"""Unbypassable authority gate for high-spend, waiver, and irreversible actions.

Closes the gap noted in etalon's RSI_ARCHITECTURE.md §2.3 from Day 1:
- Every gated action requires a digest-bound AuthorityGrant.
- Waivers and Zone C promotions can ONLY be signed by a human scientist/maintainer.
- No bypass path exists in any MCP tool or harness helper.
"""

from __future__ import annotations

from typing import Any

from metron.core.digest import content_digest
from metron.core.journal import JournalStore
from metron.core.types import AuthorityAction, AuthorityGrant, utc_now_iso


class AuthorityError(PermissionError):
    """Raised when an irreversible or gated action lacks a valid digest-bound grant."""


HUMAN_ONLY_ACTIONS = frozenset(
    {
        AuthorityAction.WAIVER,
        AuthorityAction.REAL_WORLD_ACTION,
        AuthorityAction.ZONE_C_PROMOTION,
    }
)


class AuthorityGate:
    def __init__(self, journal: JournalStore) -> None:
        self.journal = journal

    def issue_grant(
        self,
        *,
        action: AuthorityAction,
        subject_digest: str,
        signer_role: str,
        signer_id: str,
        reason: str,
    ) -> AuthorityGrant:
        """Issue and persist a digest-bound grant. Enforces human-only rule for irreversible acts."""
        if action in HUMAN_ONLY_ACTIONS and signer_role not in ("scientist", "human_maintainer"):
            raise AuthorityError(
                f"Action '{action.value}' cannot be self-approved by signer_role='{signer_role}'. "
                "Human scientist/maintainer signature is required."
            )
        if not reason.strip():
            raise AuthorityError("AuthorityGrant requires an explicit non-empty reason.")

        grant_id = content_digest(
            {
                "action": action.value,
                "subject_digest": subject_digest,
                "signer_role": signer_role,
                "signer_id": signer_id,
                "reason": reason,
            },
            prefix="grant",
        )
        grant = AuthorityGrant(
            grant_id=grant_id,
            action=action,
            subject_digest=subject_digest,
            signer_role=signer_role,
            signer_id=signer_id,
            reason=reason,
            created_at=utc_now_iso(),
        )
        self.journal.put_grant(grant)
        return grant

    def verify_grant(
        self,
        *,
        grant_id: str | None,
        expected_action: AuthorityAction,
        expected_subject_digest: str,
    ) -> AuthorityGrant:
        """Verify that a recorded grant matches the exact action and subject digest."""
        if not grant_id:
            raise AuthorityError(
                f"Action '{expected_action.value}' on '{expected_subject_digest}' requires an authority_grant. "
                "Call authority.request first to obtain a digest-bound grant."
            )
        grant = self.journal.get_grant(grant_id)
        if grant is None:
            raise AuthorityError(f"Unknown authority grant: '{grant_id}'.")
        if grant.action != expected_action:
            raise AuthorityError(
                f"Grant '{grant_id}' is for action '{grant.action.value}', "
                f"not '{expected_action.value}'."
            )
        if grant.subject_digest != expected_subject_digest:
            raise AuthorityError(
                f"Grant '{grant_id}' is bound to subject '{grant.subject_digest}', "
                f"not '{expected_subject_digest}'."
            )
        if expected_action in HUMAN_ONLY_ACTIONS and grant.signer_role not in (
            "scientist",
            "human_maintainer",
        ):
            raise AuthorityError(
                f"Grant '{grant_id}' lacks human signature for '{expected_action.value}'."
            )
        return grant

    def request_pending(
        self,
        *,
        action: AuthorityAction,
        subject_digest: str,
        requested_by: str,
        reason: str,
        requested_role: str = "agent",
    ) -> dict[str, Any]:
        """Queue a PENDING out-of-band human approval request without minting an AuthorityGrant."""
        if not reason.strip():
            raise AuthorityError("Authority request requires an explicit non-empty reason.")
        return self.journal.put_pending_authority(
            action=action,
            subject_digest=subject_digest,
            requested_by=requested_by,
            requested_role=requested_role,
            reason=reason,
        )

    def approve_pending(
        self,
        *,
        request_id: str,
        signer_role: str,
        signer_id: str,
        decision_reason: str = "",
    ) -> tuple[AuthorityGrant, dict[str, Any]]:
        """Out-of-band human approval: mint a signed AuthorityGrant and resolve the pending request."""
        if signer_role not in ("scientist", "human_maintainer"):
            raise AuthorityError(
                f"Pending authority approval requires signer_role='scientist' or 'human_maintainer', "
                f"got '{signer_role}'."
            )
        req = self.journal.get_pending_authority(request_id)
        if req is None:
            raise KeyError(f"Unknown pending authority request: '{request_id}'.")
        if req["status"] != "pending_human_approval":
            raise AuthorityError(
                f"Pending authority request '{request_id}' cannot be approved (status='{req['status']}')."
            )
        eff_reason = (
            f"{req['reason']} [approved: {decision_reason.strip()}]"
            if decision_reason.strip()
            else str(req["reason"])
        )
        grant = self.issue_grant(
            action=AuthorityAction(req["action"]),
            subject_digest=str(req["subject_digest"]),
            signer_role=signer_role,
            signer_id=signer_id,
            reason=eff_reason,
        )
        resolved = self.journal.resolve_pending_authority(
            request_id=request_id, status="approved", grant_id=grant.grant_id
        )
        return grant, resolved

    def reject_pending(
        self,
        *,
        request_id: str,
        signer_role: str,
        signer_id: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Out-of-band human rejection of a pending authority request."""
        if signer_role not in ("scientist", "human_maintainer"):
            raise AuthorityError(
                f"Pending authority rejection requires signer_role='scientist' or 'human_maintainer', "
                f"got '{signer_role}'."
            )
        _ = (signer_id, reason)
        return self.journal.resolve_pending_authority(
            request_id=request_id, status="rejected", grant_id=None
        )
