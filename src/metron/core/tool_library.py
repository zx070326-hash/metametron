"""Cross-Task Shared Zone B Tool Library (Metron v0.6.0).

Append-only SQLite store holding cross-task qualified AI-forged tools, their immutable
`source_code`, Zone-C-bound `QualificationCertificate`s, and reuse amortization telemetry.

Security invariants:
- Only `TIER1_CALIBRATED`, non-rolled-back tools may be promoted from a workspace journal.
- Both `promote_from_journal(...)` and `sync_into_journal(...)` recompute the canonical
  content-addressed `tool_digest` from `(name, version, domain_pack_id, kind, callable_name,
  validity_envelope, sha256(source_code))` and require exact equality with stored
  `tool_digest` and `cert.tool_digest` (blocking SQLite row tampering).
- `sync_into_journal(...)` strictly filters by BOTH `domain_pack_id` AND exact
  `zone_c_digest`, and propagates any library revocations (`revoked == 1`) into existing
  workspace journals via idempotent rollback revision events.
- Imported tools carry verified immutable `source_code` and certificates directly into
  the target journal's `tools`/`certificates` tables with zero local `trace_events`
  oracle cost on the receiving task.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from metron.core.digest import canonical_json, content_digest, sha256_bytes
from metron.core.journal import JournalStore
from metron.core.types import (
    Consequence,
    CostVector,
    Exactness,
    Fault,
    GenerationStamp,
    QualificationCertificate,
    QualificationStatus,
    ToolKind,
    ToolRecord,
    utc_now_iso,
)


def _canonical_tool_identity(tool: ToolRecord, source_sha256: str) -> dict[str, Any]:
    return {
        "name": tool.name,
        "version": tool.version,
        "domain_pack_id": tool.domain_pack_id,
        "kind": tool.kind.value,
        "callable_name": tool.callable_name,
        "validity_envelope": tool.validity_envelope,
        "source_sha256": source_sha256,
    }


def _expected_tool_digest(tool: ToolRecord, source_sha256: str) -> str:
    return content_digest(_canonical_tool_identity(tool, source_sha256), prefix="tool")


def _serialize_tool(tool: ToolRecord) -> str:
    payload = {
        "tool_digest": tool.tool_digest,
        "name": tool.name,
        "version": tool.version,
        "domain_pack_id": tool.domain_pack_id,
        "kind": tool.kind.value,
        "entrypoint_path": tool.entrypoint_path,
        "callable_name": tool.callable_name,
        "validity_envelope": tool.validity_envelope,
        "generation": {
            "generation_id": tool.generation.generation_id,
            "session_id": tool.generation.session_id,
            "parent_digest": tool.generation.parent_digest,
            "created_at": tool.generation.created_at,
        },
        "description": tool.description,
        "parent_tool_digest": tool.parent_tool_digest,
    }
    return canonical_json(payload)


def _deserialize_tool(body_json: str) -> ToolRecord:
    d = json.loads(body_json)
    g = d["generation"]
    return ToolRecord(
        tool_digest=d["tool_digest"],
        name=d["name"],
        version=d["version"],
        domain_pack_id=d["domain_pack_id"],
        kind=ToolKind(d["kind"]),
        entrypoint_path=d["entrypoint_path"],
        callable_name=d["callable_name"],
        validity_envelope=d["validity_envelope"],
        generation=GenerationStamp(
            generation_id=g["generation_id"],
            session_id=g["session_id"],
            parent_digest=g.get("parent_digest"),
            created_at=g["created_at"],
        ),
        description=d.get("description", ""),
        parent_tool_digest=d.get("parent_tool_digest"),
    )


def _serialize_certificate(cert: QualificationCertificate) -> str:
    payload = {
        "certificate_id": cert.certificate_id,
        "tool_digest": cert.tool_digest,
        "zone_c_digest": cert.zone_c_digest,
        "domain_pack_id": cert.domain_pack_id,
        "status": cert.status.value,
        "validity_envelope": cert.validity_envelope,
        "tier0_checks": cert.tier0_checks,
        "n_calibration_points": cert.n_calibration_points,
        "max_error": cert.max_error,
        "q95_error": cert.q95_error,
        "signed_bias": cert.signed_bias,
        "speedup": cert.speedup,
        "calibration_cost": {
            "oracle_calls": cert.calibration_cost.oracle_calls,
            "compute_sec": cert.calibration_cost.compute_sec,
            "wall_sec": cert.calibration_cost.wall_sec,
            "tokens": cert.calibration_cost.tokens,
            "forge_and_qual_oracle_calls": cert.calibration_cost.forge_and_qual_oracle_calls,
            "forge_and_qual_compute_sec": cert.calibration_cost.forge_and_qual_compute_sec,
        },
        "faults": [
            {
                "code": f.code,
                "stage": f.stage,
                "exactness": f.exactness.value,
                "consequence": f.consequence.value,
                "message": f.message,
                "evidence": f.evidence,
            }
            for f in cert.faults
        ],
    }
    return canonical_json(payload)


def _deserialize_certificate(body_json: str, issued_at: str) -> QualificationCertificate:
    d = json.loads(body_json)
    c = d["calibration_cost"]
    return QualificationCertificate(
        certificate_id=d["certificate_id"],
        tool_digest=d["tool_digest"],
        zone_c_digest=d["zone_c_digest"],
        domain_pack_id=d["domain_pack_id"],
        status=QualificationStatus(d["status"]),
        validity_envelope=d["validity_envelope"],
        tier0_checks=d["tier0_checks"],
        n_calibration_points=d["n_calibration_points"],
        max_error=d["max_error"],
        q95_error=d["q95_error"],
        signed_bias=d["signed_bias"],
        speedup=d["speedup"],
        calibration_cost=CostVector(**c),
        faults=tuple(
            Fault(
                code=f["code"],
                stage=f["stage"],
                exactness=Exactness(f["exactness"]),
                consequence=Consequence(f["consequence"]),
                message=f["message"],
                evidence=f.get("evidence", {}),
            )
            for f in d.get("faults", [])
        ),
        issued_at=issued_at,
    )


class ZoneBToolLibrary:
    """Standalone SQLite store for cross-task qualified Zone B tools and certificates."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        is_memory = str(db_path) == ":memory:"
        if not is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if not is_memory:
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ZoneBToolLibrary:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS library_tools (
                tool_digest TEXT NOT NULL,
                zone_c_digest TEXT NOT NULL,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                domain_pack_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                callable_name TEXT NOT NULL,
                body_json TEXT NOT NULL,
                source_code TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                source_session_id TEXT NOT NULL DEFAULT '',
                source_task_id TEXT NOT NULL DEFAULT '',
                n_reuses INTEGER NOT NULL DEFAULT 0,
                cumulative_oracle_saved INTEGER NOT NULL DEFAULT 0,
                revoked INTEGER NOT NULL DEFAULT 0,
                revoked_reason TEXT NOT NULL DEFAULT '',
                promoted_at TEXT NOT NULL,
                PRIMARY KEY (tool_digest, zone_c_digest)
            );

            CREATE TABLE IF NOT EXISTS library_certificates (
                certificate_id TEXT PRIMARY KEY,
                tool_digest TEXT NOT NULL,
                zone_c_digest TEXT NOT NULL,
                domain_pack_id TEXT NOT NULL,
                status TEXT NOT NULL,
                max_error REAL,
                body_json TEXT NOT NULL,
                issued_at TEXT NOT NULL,
                promoted_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS library_reuse_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_digest TEXT NOT NULL,
                oracle_saved INTEGER NOT NULL,
                task_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def is_revoked(
        self,
        tool_digest: str,
        *,
        zone_c_digest: str | None = None,
    ) -> bool:
        """Return True iff `tool_digest` is marked revoked in the shared library."""
        if zone_c_digest is not None:
            row = self._conn.execute(
                "SELECT 1 FROM library_tools "
                "WHERE tool_digest = ? AND zone_c_digest = ? AND revoked = 1 LIMIT 1;",
                (tool_digest, zone_c_digest),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT 1 FROM library_tools "
                "WHERE tool_digest = ? AND revoked = 1 LIMIT 1;",
                (tool_digest,),
            ).fetchone()
        return row is not None

    def promote_from_journal(
        self,
        journal: JournalStore,
        tool_digest: str,
        *,
        source_session_id: str = "",
        task_id: str = "",
    ) -> dict[str, Any]:
        """Promote a verified TIER1_CALIBRATED, non-rolled-back tool into the shared library."""
        tool, source_code = journal.get_tool(tool_digest)

        if getattr(journal, "is_tool_rolled_back", lambda _d: False)(tool_digest):
            raise ValueError(
                f"Cannot promote tool '{tool.name}:{tool.version}' ({tool_digest}): "
                "tool has been rolled back in its source journal."
            )

        cert = journal.get_latest_certificate(tool_digest)
        if cert is None:
            raise ValueError(
                f"Cannot promote tool '{tool.name}:{tool.version}' ({tool_digest}): "
                "no qualification certificate exists."
            )
        if cert.status != QualificationStatus.TIER1_CALIBRATED:
            raise ValueError(
                f"Cannot promote tool '{tool.name}:{tool.version}' ({tool_digest}): "
                f"latest certificate status is '{cert.status.value}', "
                f"expected '{QualificationStatus.TIER1_CALIBRATED.value}'."
            )
        if cert.tool_digest != tool.tool_digest or cert.domain_pack_id != tool.domain_pack_id:
            raise ValueError(
                f"Certificate '{cert.certificate_id}' does not match tool '{tool.tool_digest}' "
                f"and domain pack '{tool.domain_pack_id}'."
            )

        source_sha256 = sha256_bytes(source_code.encode("utf-8"))
        expected_digest = _expected_tool_digest(tool, source_sha256)
        if (
            expected_digest != tool_digest
            or expected_digest != tool.tool_digest
            or expected_digest != cert.tool_digest
        ):
            raise ValueError(
                f"Tool integrity failure during promotion: recomputed tool_digest "
                f"'{expected_digest}' does not match stored digest '{tool_digest}' / "
                f"certificate tool_digest '{cert.tool_digest}'."
            )

        tool_body_json = _serialize_tool(tool)
        cert_body_json = _serialize_certificate(cert)
        promoted_at = utc_now_iso()
        eff_session = source_session_id or tool.generation.session_id

        existing_tool = self._conn.execute(
            "SELECT body_json, source_sha256, revoked, revoked_reason "
            "FROM library_tools WHERE tool_digest = ? AND zone_c_digest = ?;",
            (tool.tool_digest, cert.zone_c_digest),
        ).fetchone()
        if existing_tool is not None:
            # Always check revocation BEFORE identity comparison so revoked tools cannot be masked.
            if int(existing_tool["revoked"]) != 0:
                raise ValueError(
                    f"Tool '{tool.tool_digest}' is revoked in the shared tool library "
                    f"(reason: '{existing_tool['revoked_reason']}') and cannot be re-promoted."
                )
            existing_rec = _deserialize_tool(str(existing_tool["body_json"]))
            existing_id_json = canonical_json(
                _canonical_tool_identity(existing_rec, str(existing_tool["source_sha256"]))
            )
            incoming_id_json = canonical_json(
                _canonical_tool_identity(tool, source_sha256)
            )
            if existing_id_json != incoming_id_json:
                raise ValueError(
                    f"Tool identity mismatch for ({tool.tool_digest}, {cert.zone_c_digest}) "
                    "in shared Zone B tool library."
                )
        else:
            self._conn.execute(
                "INSERT INTO library_tools "
                "(tool_digest, zone_c_digest, name, version, domain_pack_id, kind, callable_name, "
                "body_json, source_code, source_sha256, source_session_id, source_task_id, "
                "n_reuses, cumulative_oracle_saved, revoked, revoked_reason, promoted_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, '', ?);",
                (
                    tool.tool_digest,
                    cert.zone_c_digest,
                    tool.name,
                    tool.version,
                    tool.domain_pack_id,
                    tool.kind.value,
                    tool.callable_name,
                    tool_body_json,
                    source_code,
                    source_sha256,
                    str(eff_session),
                    str(task_id),
                    promoted_at,
                ),
            )

        existing_cert = self._conn.execute(
            "SELECT body_json FROM library_certificates WHERE certificate_id = ?;",
            (cert.certificate_id,),
        ).fetchone()
        if existing_cert is not None:
            if existing_cert["body_json"] != cert_body_json:
                raise ValueError(
                    f"Certificate identity mismatch for '{cert.certificate_id}' "
                    "in shared Zone B tool library."
                )
        else:
            self._conn.execute(
                "INSERT INTO library_certificates "
                "(certificate_id, tool_digest, zone_c_digest, domain_pack_id, status, "
                "max_error, body_json, issued_at, promoted_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                (
                    cert.certificate_id,
                    cert.tool_digest,
                    cert.zone_c_digest,
                    cert.domain_pack_id,
                    cert.status.value,
                    cert.max_error,
                    cert_body_json,
                    cert.issued_at,
                    promoted_at,
                ),
            )

        self._conn.commit()
        return {
            "tool_digest": tool.tool_digest,
            "name": tool.name,
            "version": tool.version,
            "domain_pack_id": tool.domain_pack_id,
            "zone_c_digest": cert.zone_c_digest,
            "validity_envelope": cert.validity_envelope,
            "max_abs_error": cert.max_error,
            "promoted": True,
        }

    def sync_into_journal(
        self,
        journal: JournalStore,
        *,
        domain_pack_id: str,
        zone_c_digest: str,
    ) -> list[str]:
        """Import active TIER1_CALIBRATED tools matching exact (domain_pack_id, zone_c_digest)
        and propagate library revocations to already-present tools in `journal`."""
        # 1. Propagate library revocations into existing workspace journals.
        revoked_rows = self._conn.execute(
            "SELECT tool_digest, revoked_reason FROM library_tools "
            "WHERE domain_pack_id = ? AND zone_c_digest = ? AND revoked = 1 "
            "ORDER BY rowid ASC;",
            (domain_pack_id, zone_c_digest),
        ).fetchall()
        for rrow in revoked_rows:
            rev_digest = str(rrow["tool_digest"])
            try:
                journal.get_tool(rev_digest)
            except KeyError:
                continue
            if getattr(journal, "is_tool_rolled_back", lambda _d: False)(rev_digest):
                continue
            base_rev_id = f"lib_revoke:{rev_digest}"
            rev_id = (
                base_rev_id
                if journal.get_revision_event(base_rev_id, "rollback") is None
                else f"{base_rev_id}:{journal.current_seq()}"
            )
            journal.put_revision_event(
                revision_id=rev_id,
                phase="rollback",
                problem_event_id=f"lib_revoke:{zone_c_digest}",
                payload={
                    "revision_id": rev_id,
                    "candidate_ref": rev_digest,
                    "disposition": "rollback",
                    "reason": str(rrow["revoked_reason"]) or "library_revoked",
                    "source": "zone_b_tool_library",
                },
            )

        # 2. Import active TIER1_CALIBRATED tools with full content-addressed digest verification.
        rows = self._conn.execute(
            "SELECT tool_digest, zone_c_digest, domain_pack_id, body_json, source_code, source_sha256 "
            "FROM library_tools "
            "WHERE domain_pack_id = ? AND zone_c_digest = ? AND revoked = 0 "
            "ORDER BY rowid ASC;",
            (domain_pack_id, zone_c_digest),
        ).fetchall()

        synced: list[str] = []
        for row in rows:
            tool_digest = str(row["tool_digest"])
            if getattr(journal, "is_tool_rolled_back", lambda _d: False)(tool_digest):
                continue

            source_code = str(row["source_code"])
            actual_source_sha256 = sha256_bytes(source_code.encode("utf-8"))
            if actual_source_sha256 != str(row["source_sha256"]):
                raise ValueError(
                    f"Integrity failure in shared Zone B tool library for tool '{tool_digest}': "
                    "stored source_code SHA-256 does not match sealed source_sha256."
                )

            cert_row = self._conn.execute(
                "SELECT body_json, issued_at FROM library_certificates "
                "WHERE tool_digest = ? AND zone_c_digest = ? AND domain_pack_id = ? AND status = ? "
                "ORDER BY rowid DESC LIMIT 1;",
                (
                    tool_digest,
                    zone_c_digest,
                    domain_pack_id,
                    QualificationStatus.TIER1_CALIBRATED.value,
                ),
            ).fetchone()
            if cert_row is None:
                continue

            tool = _deserialize_tool(str(row["body_json"]))
            cert = _deserialize_certificate(str(cert_row["body_json"]), str(cert_row["issued_at"]))

            # Recompute canonical tool_digest from source_code + tool metadata to block SQLite tampering!
            expected_digest = _expected_tool_digest(tool, actual_source_sha256)
            if (
                expected_digest != tool_digest
                or expected_digest != tool.tool_digest
                or expected_digest != cert.tool_digest
            ):
                raise ValueError(
                    f"Integrity failure in shared Zone B tool library for tool '{tool_digest}': "
                    f"recomputed tool_digest '{expected_digest}' does not match stored tool/certificate digest."
                )

            # Defense-in-depth Zone-C tamper-evidence verification before import.
            if (
                cert.zone_c_digest != zone_c_digest
                or cert.domain_pack_id != domain_pack_id
                or cert.status != QualificationStatus.TIER1_CALIBRATED
                or tool.domain_pack_id != domain_pack_id
            ):
                continue

            try:
                journal.get_tool(tool_digest)
                has_tool = True
            except KeyError:
                has_tool = False

            existing_cert = journal.get_latest_certificate(
                tool_digest, zone_c_digest=zone_c_digest
            )

            did_sync = False
            if not has_tool:
                journal.put_tool(tool, source_code=source_code)
                did_sync = True
            if existing_cert is None:
                journal.put_certificate(cert)
                did_sync = True

            if did_sync:
                synced.append(tool_digest)

        return synced

    def record_reuse(
        self,
        tool_digest: str,
        *,
        oracle_saved: int = 0,
        task_id: str = "",
    ) -> None:
        """Append reuse telemetry and update cumulative amortization counters."""
        saved = max(0, int(oracle_saved))
        self._conn.execute(
            "INSERT INTO library_reuse_log (tool_digest, oracle_saved, task_id, recorded_at) "
            "VALUES (?, ?, ?, ?);",
            (tool_digest, saved, str(task_id), utc_now_iso()),
        )
        self._conn.execute(
            "UPDATE library_tools "
            "SET n_reuses = n_reuses + 1, cumulative_oracle_saved = cumulative_oracle_saved + ? "
            "WHERE tool_digest = ?;",
            (saved, tool_digest),
        )
        self._conn.commit()

    def mark_revoked(self, tool_digest: str, *, reason: str = "") -> None:
        """Mark all library entries for `tool_digest` as revoked so future tasks never import it."""
        self._conn.execute(
            "UPDATE library_tools SET revoked = 1, revoked_reason = ? WHERE tool_digest = ?;",
            (str(reason), tool_digest),
        )
        self._conn.commit()

    def list_tools(
        self,
        *,
        domain_pack_id: str | None = None,
        zone_c_digest: str | None = None,
        active_only: bool = True,
    ) -> list[dict[str, Any]]:
        """List promoted tools and amortization telemetry in deterministic insertion order."""
        clauses: list[str] = []
        params: list[Any] = []
        if domain_pack_id is not None:
            clauses.append("domain_pack_id = ?")
            params.append(domain_pack_id)
        if zone_c_digest is not None:
            clauses.append("zone_c_digest = ?")
            params.append(zone_c_digest)
        if active_only:
            clauses.append("revoked = 0")

        sql = "SELECT * FROM library_tools"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY rowid ASC;"

        rows = self._conn.execute(sql, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            tool_body = json.loads(r["body_json"])
            cert_row = self._conn.execute(
                "SELECT body_json, status, max_error, issued_at FROM library_certificates "
                "WHERE tool_digest = ? AND zone_c_digest = ? ORDER BY rowid DESC LIMIT 1;",
                (r["tool_digest"], r["zone_c_digest"]),
            ).fetchone()
            validity_env = tool_body.get("validity_envelope", {})
            cert_status = str(cert_row["status"]) if cert_row is not None else "UNQUALIFIED"
            max_err = (
                float(cert_row["max_error"])
                if cert_row is not None and cert_row["max_error"] is not None
                else None
            )
            if cert_row is not None:
                cert_body = json.loads(cert_row["body_json"])
                validity_env = cert_body.get("validity_envelope", validity_env)
            out.append(
                {
                    "tool_digest": str(r["tool_digest"]),
                    "name": str(r["name"]),
                    "version": str(r["version"]),
                    "domain_pack_id": str(r["domain_pack_id"]),
                    "kind": str(r["kind"]),
                    "callable_name": str(r["callable_name"]),
                    "zone_c_digest": str(r["zone_c_digest"]),
                    "validity_envelope": validity_env,
                    "qualification_status": cert_status,
                    "max_error": max_err,
                    "max_abs_error": max_err,
                    "n_reuses": int(r["n_reuses"]),
                    "cumulative_oracle_saved": int(r["cumulative_oracle_saved"]),
                    "revoked": bool(r["revoked"]),
                    "revoked_reason": str(r["revoked_reason"]),
                    "source_session_id": str(r["source_session_id"]),
                    "source_task_id": str(r["source_task_id"]),
                    "promoted_at": str(r["promoted_at"]),
                }
            )
        return out

    def list_reuse_log(self, tool_digest: str | None = None) -> list[dict[str, Any]]:
        """Read-only inspection of append-only reuse amortization events."""
        if tool_digest is not None:
            rows = self._conn.execute(
                "SELECT * FROM library_reuse_log WHERE tool_digest = ? ORDER BY id ASC;",
                (tool_digest,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM library_reuse_log ORDER BY id ASC;"
            ).fetchall()
        return [dict(r) for r in rows]
