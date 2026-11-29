"""Append-only content-addressed JournalStore with Day-1 External Episodic Trace.

Hard invariants enforced in code:
- No delete method, no update of recorded immutable bodies.
- Re-inserting an existing record_id with a different body raises ResearchIdentityError.
- Namespaces (records, rulings, specs, tools, certificates, grants, revisions, trace_events)
  live in distinct SQLite tables (never mixed key spaces).
- Monotonic event_seq enforces Freeze Chronology for independent_validation.
"""

from __future__ import annotations

import json
import math
import secrets
import sqlite3
from pathlib import Path
from typing import Any

from metron.core.digest import canonical_json, content_digest
from metron.core.types import (
    AssessmentRole,
    AuthorityAction,
    AuthorityGrant,
    Consequence,
    CostVector,
    Edge,
    EdgeKind,
    EvidenceSource,
    Exactness,
    Fault,
    GenerationStamp,
    PaperBaselineAnchor,
    QualificationCertificate,
    QualificationStatus,
    Ruling,
    Spec,
    ToolKind,
    ToolRecord,
    utc_now_iso,
    validate_bindings,
)


class ResearchIdentityError(ValueError):
    """Raised when an attempt is made to rewrite an existing immutable record identity."""


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sanitize_json_obj(obj: Any) -> Any:
    """Convert non-finite floats into explicit string markers so canonical_json never fails."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


class JournalStore:
    """Append-only SQLite evidence store + external runner episodic trace."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS seq_counter (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                seq INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO seq_counter (id, seq) VALUES (1, 0);

            CREATE TABLE IF NOT EXISTS specs (
                spec_digest TEXT PRIMARY KEY,
                spec_id TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tools (
                tool_digest TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                domain_pack_id TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                source_code TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS certificates (
                certificate_id TEXT PRIMARY KEY,
                tool_digest TEXT NOT NULL,
                zone_c_digest TEXT NOT NULL,
                status TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                issued_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS grants (
                grant_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                subject_digest TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rulings (
                ruling_id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                subject_digest TEXT NOT NULL,
                zone_c_digest TEXT NOT NULL,
                assessment_role TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS records (
                record_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                assessment_role TEXT NOT NULL,
                zone_c_digest TEXT NOT NULL,
                subject_digest TEXT NOT NULL,
                supersedes_id TEXT,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS revisions (
                revision_id TEXT PRIMARY KEY,
                phase TEXT NOT NULL,
                problem_event_id TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scientist_events (
                event_id TEXT PRIMARY KEY,
                track TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trace_events (
                trace_id TEXT PRIMARY KEY,
                event_seq INTEGER NOT NULL,
                verb TEXT NOT NULL,
                args_digest TEXT NOT NULL,
                status TEXT NOT NULL,
                traceback_signature TEXT,
                wall_sec REAL NOT NULL,
                oracle_calls INTEGER NOT NULL,
                compute_sec REAL NOT NULL,
                forge_and_qual_oracle_calls INTEGER NOT NULL,
                forge_and_qual_compute_sec REAL NOT NULL,
                meta_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS eval_cache (
                cache_key TEXT PRIMARY KEY,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS zone_c_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS anchors (
                anchor_id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                task_kind TEXT NOT NULL,
                spec_digest TEXT,
                zone_c_digest TEXT NOT NULL,
                event_seq INTEGER NOT NULL,
                body_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pending_authority_requests (
                request_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                subject_digest TEXT NOT NULL,
                requested_by TEXT NOT NULL,
                requested_role TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                grant_id TEXT,
                event_seq INTEGER NOT NULL,
                resolved_seq INTEGER,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS outer_generations (
                event_seq INTEGER PRIMARY KEY,
                entry_id TEXT UNIQUE NOT NULL,
                gen_id TEXT NOT NULL,
                bundle_digest TEXT NOT NULL,
                parent_bundle_digest TEXT,
                mutation_axis TEXT NOT NULL,
                mutation_target TEXT,
                adopted INTEGER NOT NULL,
                regression_budget_passed INTEGER NOT NULL,
                fgt_pass REAL,
                bwt_score REAL,
                cumulative_cpg REAL,
                zone_c_digest TEXT,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS outer_failed_mutations (
                event_seq INTEGER PRIMARY KEY,
                entry_id TEXT UNIQUE NOT NULL,
                parent_bundle_digest TEXT NOT NULL,
                mutation_axis TEXT NOT NULL,
                mutation_target TEXT,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def next_seq(self) -> int:
        cur = self._conn.execute("UPDATE seq_counter SET seq = seq + 1 WHERE id = 1 RETURNING seq;")
        row = cur.fetchone()
        assert row is not None
        return int(row["seq"])

    def current_seq(self) -> int:
        row = self._conn.execute("SELECT seq FROM seq_counter WHERE id = 1;").fetchone()
        return int(row["seq"]) if row else 0

    def _put_immutable(
        self,
        table: str,
        pk_col: str,
        pk_val: str,
        body_json: str,
        insert_sql: str,
        params: tuple[Any, ...],
    ) -> bool:
        """Content-addressed idempotent write: exact match -> no-op; body diff -> raise."""
        existing = self._conn.execute(
            f"SELECT body_json FROM {table} WHERE {pk_col} = ?;", (pk_val,)
        ).fetchone()
        if existing is not None:
            if existing["body_json"] == body_json:
                return False
            raise ResearchIdentityError(
                f"Research identity '{pk_val}' in table '{table}' cannot be rewritten."
            )
        self._conn.execute(insert_sql, params)
        self._conn.commit()
        return True

    # ---- Specs ----
    def put_spec(self, spec: Spec) -> int:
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
        payload["spec_digest"] = digest
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "specs",
            "spec_digest",
            digest,
            body_json,
            "INSERT INTO specs (spec_digest, spec_id, event_seq, body_json, created_at) VALUES (?, ?, ?, ?, ?);",
            (digest, spec.spec_id, seq, body_json, spec.created_at),
        )
        return seq

    def get_spec(self, spec_digest: str) -> Spec:
        row = self._conn.execute(
            "SELECT body_json, created_at FROM specs WHERE spec_digest = ?;", (spec_digest,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Spec not found: {spec_digest}")
        d = json.loads(row["body_json"])
        return Spec(
            spec_id=d["spec_id"],
            domain_pack_id=d["domain_pack_id"],
            title=d["title"],
            objectives=d["objectives"],
            constraints=d["constraints"],
            robustness_spec=d.get("robustness_spec", {}),
            budget_limits=d.get("budget_limits", {}),
            parent_spec_digest=d.get("parent_spec_digest"),
            spec_digest=d["spec_digest"],
            created_at=row["created_at"],
        )

    def get_latest_spec(self, spec_id: str | None = None) -> Spec:
        if spec_id:
            row = self._conn.execute(
                "SELECT body_json, created_at FROM specs WHERE spec_id = ? ORDER BY event_seq DESC LIMIT 1;",
                (spec_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT body_json, created_at FROM specs ORDER BY event_seq DESC LIMIT 1;"
            ).fetchone()
        if row is None:
            raise KeyError("No Spec recorded in journal.")
        d = json.loads(row["body_json"])
        return Spec(
            spec_id=d["spec_id"],
            domain_pack_id=d["domain_pack_id"],
            title=d["title"],
            objectives=d["objectives"],
            constraints=d["constraints"],
            robustness_spec=d.get("robustness_spec", {}),
            budget_limits=d.get("budget_limits", {}),
            parent_spec_digest=d.get("parent_spec_digest"),
            spec_digest=d["spec_digest"],
            created_at=row["created_at"],
        )

    # ---- Tools & Certificates ----
    def put_tool(self, tool: ToolRecord, source_code: str) -> int:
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
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "tools",
            "tool_digest",
            tool.tool_digest,
            body_json,
            "INSERT INTO tools (tool_digest, name, version, domain_pack_id, event_seq, body_json, source_code, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            (
                tool.tool_digest,
                tool.name,
                tool.version,
                tool.domain_pack_id,
                seq,
                body_json,
                source_code,
                utc_now_iso(),
            ),
        )
        return seq

    def get_tool(self, tool_digest: str) -> tuple[ToolRecord, str]:
        row = self._conn.execute(
            "SELECT body_json, source_code FROM tools WHERE tool_digest = ?;", (tool_digest,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Tool not found: {tool_digest}")
        d = json.loads(row["body_json"])
        g = d["generation"]
        rec = ToolRecord(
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
        return rec, row["source_code"]

    def list_tools(self, domain_pack_id: str | None = None) -> list[ToolRecord]:
        if domain_pack_id:
            rows = self._conn.execute(
                "SELECT tool_digest FROM tools WHERE domain_pack_id = ? ORDER BY event_seq ASC;",
                (domain_pack_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT tool_digest FROM tools ORDER BY event_seq ASC;"
            ).fetchall()
        return [self.get_tool(r["tool_digest"])[0] for r in rows]

    def put_certificate(self, cert: QualificationCertificate) -> int:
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
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "certificates",
            "certificate_id",
            cert.certificate_id,
            body_json,
            "INSERT INTO certificates (certificate_id, tool_digest, zone_c_digest, status, event_seq, body_json, issued_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?);",
            (
                cert.certificate_id,
                cert.tool_digest,
                cert.zone_c_digest,
                cert.status.value,
                seq,
                body_json,
                cert.issued_at,
            ),
        )
        return seq

    def get_latest_certificate(
        self, tool_digest: str, zone_c_digest: str | None = None
    ) -> QualificationCertificate | None:
        if zone_c_digest:
            row = self._conn.execute(
                "SELECT body_json, issued_at FROM certificates "
                "WHERE tool_digest = ? AND zone_c_digest = ? ORDER BY event_seq DESC LIMIT 1;",
                (tool_digest, zone_c_digest),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT body_json, issued_at FROM certificates "
                "WHERE tool_digest = ? ORDER BY event_seq DESC LIMIT 1;",
                (tool_digest,),
            ).fetchone()
        if row is None:
            return None
        return self._decode_certificate(json.loads(row["body_json"]), row["issued_at"])

    @staticmethod
    def _decode_certificate(d: dict[str, Any], issued_at: str) -> QualificationCertificate:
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

    # ---- Authority Grants ----
    def put_grant(self, grant: AuthorityGrant) -> int:
        payload = {
            "grant_id": grant.grant_id,
            "action": grant.action.value,
            "subject_digest": grant.subject_digest,
            "signer_role": grant.signer_role,
            "signer_id": grant.signer_id,
            "reason": grant.reason,
        }
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "grants",
            "grant_id",
            grant.grant_id,
            body_json,
            "INSERT INTO grants (grant_id, action, subject_digest, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            (grant.grant_id, grant.action.value, grant.subject_digest, seq, body_json, grant.created_at),
        )
        return seq

    def get_grant(self, grant_id: str) -> AuthorityGrant | None:
        row = self._conn.execute(
            "SELECT body_json, created_at FROM grants WHERE grant_id = ?;", (grant_id,)
        ).fetchone()
        if row is None:
            return None
        d = json.loads(row["body_json"])
        return AuthorityGrant(
            grant_id=d["grant_id"],
            action=AuthorityAction(d["action"]),
            subject_digest=d["subject_digest"],
            signer_role=d["signer_role"],
            signer_id=d["signer_id"],
            reason=d["reason"],
            created_at=row["created_at"],
        )

    # ---- Rulings & Records ----
    def put_ruling(self, ruling: Ruling) -> int:
        payload = {
            "ruling_id": ruling.ruling_id,
            "subject_id": ruling.subject_id,
            "subject_digest": ruling.subject_digest,
            "zone_c_digest": ruling.zone_c_digest,
            "assessment_role": ruling.assessment_role.value,
            "faults": [
                {
                    "code": f.code,
                    "stage": f.stage,
                    "exactness": f.exactness.value,
                    "consequence": f.consequence.value,
                    "message": f.message,
                    "evidence": f.evidence,
                }
                for f in ruling.faults
            ],
            "waiver_grant_id": ruling.waiver_grant_id,
            "bounded_error_band": ruling.bounded_error_band,
        }
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "rulings",
            "ruling_id",
            ruling.ruling_id,
            body_json,
            "INSERT INTO rulings (ruling_id, subject_id, subject_digest, zone_c_digest, assessment_role, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            (
                ruling.ruling_id,
                ruling.subject_id,
                ruling.subject_digest,
                ruling.zone_c_digest,
                ruling.assessment_role.value,
                seq,
                body_json,
                ruling.created_at,
            ),
        )
        return seq

    def get_ruling_for_subject(self, subject_id: str) -> Ruling | None:
        row = self._conn.execute(
            "SELECT body_json, created_at FROM rulings WHERE subject_id = ? ORDER BY event_seq DESC LIMIT 1;",
            (subject_id,),
        ).fetchone()
        if row is None:
            return None
        return self._decode_ruling(json.loads(row["body_json"]), row["created_at"])

    def get_ruling(self, subject_id: str) -> Ruling | None:
        """Alias for get_ruling_for_subject."""
        return self.get_ruling_for_subject(subject_id)

    def list_rulings_for_subject_digest(
        self, subject_digest: str, zone_c_digest: str | None = None
    ) -> list[Ruling]:
        if zone_c_digest is not None:
            rows = self._conn.execute(
                "SELECT body_json, created_at FROM rulings "
                "WHERE subject_digest = ? AND zone_c_digest = ? ORDER BY event_seq ASC;",
                (subject_digest, zone_c_digest),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT body_json, created_at FROM rulings "
                "WHERE subject_digest = ? ORDER BY event_seq ASC;",
                (subject_digest,),
            ).fetchall()
        return [self._decode_ruling(json.loads(r["body_json"]), r["created_at"]) for r in rows]

    @staticmethod
    def _decode_ruling(d: dict[str, Any], created_at: str) -> Ruling:
        return Ruling(
            ruling_id=d["ruling_id"],
            subject_id=d["subject_id"],
            subject_digest=d["subject_digest"],
            zone_c_digest=d["zone_c_digest"],
            assessment_role=AssessmentRole(d["assessment_role"]),
            faults=tuple(
                Fault(
                    code=f["code"],
                    stage=f["stage"],
                    exactness=Exactness(f["exactness"]),
                    consequence=Consequence(f["consequence"]),
                    message=f["message"],
                    evidence=f.get("evidence", {}),
                )
                for f in d["faults"]
            ),
            waiver_grant_id=d.get("waiver_grant_id"),
            bounded_error_band=d.get("bounded_error_band"),
            created_at=created_at,
        )

    def put_record(
        self,
        *,
        record_id: str,
        kind: str,
        assessment_role: AssessmentRole,
        zone_c_digest: str,
        subject_digest: str,
        evidence_source: EvidenceSource,
        edges: list[Edge],
        payload: dict[str, Any],
        generation: GenerationStamp,
        supersedes_id: str | None = None,
    ) -> int:
        # Enforce forbidden binding keys at write time (CLAUDE.md discipline in code).
        validate_bindings(payload)
        if not isinstance(assessment_role, AssessmentRole):
            raise TypeError("assessment_role must be explicitly provided as AssessmentRole.")

        body = {
            "record_id": record_id,
            "kind": kind,
            "assessment_role": assessment_role.value,
            "zone_c_digest": zone_c_digest,
            "subject_digest": subject_digest,
            "evidence_source": evidence_source.value,
            "edges": [
                {"kind": e.kind.value, "target_id": e.target_id, "rationale": e.rationale}
                for e in edges
            ],
            "payload": payload,
            "generation": {
                "generation_id": generation.generation_id,
                "session_id": generation.session_id,
                "parent_digest": generation.parent_digest,
                "created_at": generation.created_at,
            },
            "supersedes_id": supersedes_id,
        }
        body_json = canonical_json(body)
        seq = self.next_seq()
        self._put_immutable(
            "records",
            "record_id",
            record_id,
            body_json,
            "INSERT INTO records (record_id, kind, assessment_role, zone_c_digest, subject_digest, supersedes_id, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                record_id,
                kind,
                assessment_role.value,
                zone_c_digest,
                subject_digest,
                supersedes_id,
                seq,
                body_json,
                utc_now_iso(),
            ),
        )
        return seq

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT event_seq, body_json, created_at FROM records WHERE record_id = ?;",
            (record_id,),
        ).fetchone()
        if row is None:
            return None
        d = json.loads(row["body_json"])
        d["event_seq"] = int(row["event_seq"])
        d["created_at"] = row["created_at"]
        return d

    def list_records(self, kind: str | None = None) -> list[dict[str, Any]]:
        if kind:
            rows = self._conn.execute(
                "SELECT event_seq, body_json, created_at FROM records WHERE kind = ? ORDER BY event_seq ASC;",
                (kind,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT event_seq, body_json, created_at FROM records ORDER BY event_seq ASC;"
            ).fetchall()
        out = []
        for r in rows:
            d = json.loads(r["body_json"])
            d["event_seq"] = int(r["event_seq"])
            d["created_at"] = r["created_at"]
            out.append(d)
        return out

    def has_subject_digest_before(self, subject_digest: str, before_seq: int) -> bool:
        """Anti-laundering check for independent_validation: has this exact digest appeared earlier?"""
        row = self._conn.execute(
            "SELECT 1 FROM records WHERE subject_digest = ? AND event_seq < ? LIMIT 1;",
            (subject_digest, before_seq),
        ).fetchone()
        return row is not None

    def list_evals_for_candidate(
        self, candidate_digest: str, spec_digest: str, zone_c_digest: str
    ) -> list[dict[str, Any]]:
        """Return all kind=='evaluation' records for a candidate under (spec_digest, zone_c_digest), ASC."""
        rows = self._conn.execute(
            "SELECT event_seq, body_json, created_at FROM records "
            "WHERE kind = 'evaluation' AND subject_digest = ? AND zone_c_digest = ? "
            "ORDER BY event_seq ASC;",
            (candidate_digest, zone_c_digest),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["body_json"])
            if d.get("payload", {}).get("spec_digest") != spec_digest:
                continue
            d["event_seq"] = int(r["event_seq"])
            d["created_at"] = r["created_at"]
            out.append(d)
        return out

    # ---- Zone C Meta Secret ----
    def get_or_create_zone_c_salt(self) -> str:
        """Persist and return a workspace-unique 32-byte hex secret on first call."""
        row = self._conn.execute(
            "SELECT value FROM zone_c_meta WHERE key = 'zone_c_salt';"
        ).fetchone()
        if row is not None:
            return str(row["value"])
        salt = secrets.token_hex(32)
        self._conn.execute(
            "INSERT OR IGNORE INTO zone_c_meta (key, value) VALUES ('zone_c_salt', ?);",
            (salt,),
        )
        self._conn.commit()
        row2 = self._conn.execute(
            "SELECT value FROM zone_c_meta WHERE key = 'zone_c_salt';"
        ).fetchone()
        assert row2 is not None
        return str(row2["value"])

    # ---- Sealed Paper Baseline Anchors ----
    def put_anchor(
        self, anchor: PaperBaselineAnchor, spec_digest: str | None = None
    ) -> str:
        """Persist an immutable Zone-C-sealed PaperBaselineAnchor and return its anchor_id."""
        eff_spec_digest = spec_digest if spec_digest is not None else anchor.spec_digest
        raw_stderr = getattr(anchor, "oracle_reproduced_stderr", 0.0)
        if isinstance(raw_stderr, bool):
            raise ValueError(
                "PaperBaselineAnchor.oracle_reproduced_stderr must be a finite float >= 0.0, "
                f"got {raw_stderr!r}."
            )
        stderr_val = float(raw_stderr)
        if not math.isfinite(stderr_val) or stderr_val < 0.0:
            raise ValueError(
                "PaperBaselineAnchor.oracle_reproduced_stderr must be a finite float >= 0.0, "
                f"got {raw_stderr!r}."
            )
        payload = {
            "paper_id": anchor.paper_id,
            "task_kind": anchor.task_kind,
            "reported_primary": float(anchor.reported_primary),
            "oracle_reproduced_primary": float(anchor.oracle_reproduced_primary),
            "reproduction_tol_rel": float(anchor.reproduction_tol_rel),
            "oracle_secondary": {str(k): float(v) for k, v in anchor.oracle_secondary.items()},
            "oracle_worst_case_primary": float(anchor.oracle_worst_case_primary),
            "zone_c_digest": anchor.zone_c_digest,
            "spec_digest": eff_spec_digest,
        }
        if stderr_val > 0.0:
            payload["oracle_reproduced_stderr"] = stderr_val
        anchor_id = content_digest(payload, prefix="anchor")
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "anchors",
            "anchor_id",
            anchor_id,
            body_json,
            "INSERT INTO anchors (anchor_id, paper_id, task_kind, spec_digest, zone_c_digest, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            (
                anchor_id,
                anchor.paper_id,
                anchor.task_kind,
                eff_spec_digest,
                anchor.zone_c_digest,
                seq,
                body_json,
                utc_now_iso(),
            ),
        )
        return anchor_id

    def get_anchor(self, anchor_id: str) -> PaperBaselineAnchor:
        row = self._conn.execute(
            "SELECT body_json FROM anchors WHERE anchor_id = ?;", (anchor_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Sealed PaperBaselineAnchor not found: '{anchor_id}'")
        d = json.loads(row["body_json"])
        return PaperBaselineAnchor(
            paper_id=d["paper_id"],
            task_kind=d["task_kind"],
            reported_primary=float(d["reported_primary"]),
            oracle_reproduced_primary=float(d["oracle_reproduced_primary"]),
            reproduction_tol_rel=float(d["reproduction_tol_rel"]),
            oracle_secondary={str(k): float(v) for k, v in d["oracle_secondary"].items()},
            oracle_worst_case_primary=float(d["oracle_worst_case_primary"]),
            zone_c_digest=d["zone_c_digest"],
            spec_digest=d.get("spec_digest"),
            oracle_reproduced_stderr=float(d.get("oracle_reproduced_stderr", 0.0)),
        )

    def list_anchors(self, spec_digest: str | None = None) -> list[dict[str, Any]]:
        if spec_digest is not None:
            rows = self._conn.execute(
                "SELECT anchor_id, event_seq, body_json, created_at FROM anchors "
                "WHERE spec_digest = ? ORDER BY event_seq ASC;",
                (spec_digest,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT anchor_id, event_seq, body_json, created_at FROM anchors "
                "ORDER BY event_seq ASC;"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["body_json"])
            d["anchor_id"] = r["anchor_id"]
            d["event_seq"] = int(r["event_seq"])
            d["created_at"] = r["created_at"]
            out.append(d)
        return out

    # ---- Pending Out-of-Band Human Authority Requests ----
    def put_pending_authority(
        self,
        *,
        action: AuthorityAction | str,
        subject_digest: str,
        requested_by: str,
        reason: str,
        requested_role: str = "agent",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        action_val = action.value if isinstance(action, AuthorityAction) else str(action)
        seq = self.next_seq()
        created_at = utc_now_iso()
        req_id = request_id or content_digest(
            {
                "action": action_val,
                "subject_digest": subject_digest,
                "requested_by": requested_by,
                "requested_role": requested_role,
                "reason": reason,
                "seq": seq,
            },
            prefix="authreq",
        )
        status = "pending_human_approval"
        self._conn.execute(
            "INSERT INTO pending_authority_requests "
            "(request_id, action, subject_digest, requested_by, requested_role, reason, status, "
            "grant_id, event_seq, resolved_seq, created_at, resolved_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, NULL);",
            (
                req_id,
                action_val,
                subject_digest,
                requested_by,
                requested_role,
                reason,
                status,
                seq,
                created_at,
            ),
        )
        self._conn.commit()
        res = self.get_pending_authority(req_id)
        assert res is not None
        return res

    def get_pending_authority(self, request_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM pending_authority_requests WHERE request_id = ?;",
            (request_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_pending_authorities(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None:
            rows = self._conn.execute(
                "SELECT * FROM pending_authority_requests WHERE status = ? ORDER BY event_seq ASC;",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM pending_authority_requests ORDER BY event_seq ASC;"
            ).fetchall()
        return [dict(r) for r in rows]

    def resolve_pending_authority(
        self, request_id: str, status: str, grant_id: str | None = None
    ) -> dict[str, Any]:
        if status not in ("approved", "rejected"):
            raise ValueError(f"Invalid pending authority resolution status: '{status}'")
        existing = self.get_pending_authority(request_id)
        if existing is None:
            raise KeyError(f"Pending authority request not found: '{request_id}'")
        if existing["status"] != "pending_human_approval":
            raise ValueError(
                f"Authority request '{request_id}' already resolved with status '{existing['status']}'."
            )
        res_seq = self.next_seq()
        res_at = utc_now_iso()
        self._conn.execute(
            "UPDATE pending_authority_requests "
            "SET status = ?, grant_id = ?, resolved_seq = ?, resolved_at = ? "
            "WHERE request_id = ?;",
            (status, grant_id, res_seq, res_at, request_id),
        )
        self._conn.commit()
        updated = self.get_pending_authority(request_id)
        assert updated is not None
        return updated

    # ---- Tool Rollback Status ----
    def is_tool_rolled_back(self, tool_digest: str) -> bool:
        """Return True iff a rollback revision for candidate_ref==tool_digest has higher event_seq than any adopt."""
        rows = self._conn.execute(
            "SELECT revision_id, phase, event_seq, body_json FROM revisions ORDER BY event_seq ASC;"
        ).fetchall()
        proposal_cand: dict[str, str] = {}
        max_adopt_seq = -1
        max_rollback_seq = -1
        for r in rows:
            body = json.loads(r["body_json"])
            phase = str(r["phase"])
            seq = int(r["event_seq"])
            rev_id = str(body.get("revision_id") or str(r["revision_id"]).rsplit(":", 1)[0])
            if phase == "proposal" and "candidate_ref" in body:
                proposal_cand[rev_id] = str(body["candidate_ref"])
                continue
            cand_ref = body.get("candidate_ref") or proposal_cand.get(rev_id)
            if cand_ref != tool_digest:
                continue
            disp = body.get("disposition")
            if phase == "resolution" and disp == "adopt":
                max_adopt_seq = max(max_adopt_seq, seq)
            elif phase == "rollback" or disp == "rollback":
                max_rollback_seq = max(max_rollback_seq, seq)
        return max_rollback_seq > max_adopt_seq

    # ---- Revisions & Scientist Events ----
    def put_revision_event(
        self, revision_id: str, phase: str, problem_event_id: str, payload: dict[str, Any]
    ) -> int:
        key = f"{revision_id}:{phase}"
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "revisions",
            "revision_id",
            key,
            body_json,
            "INSERT INTO revisions (revision_id, phase, problem_event_id, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            (key, phase, problem_event_id, seq, body_json, utc_now_iso()),
        )
        return seq

    def get_revision_event(self, revision_id: str, phase: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT event_seq, body_json, created_at FROM revisions WHERE revision_id = ?;",
            (f"{revision_id}:{phase}",),
        ).fetchone()
        if row is None:
            return None
        d = json.loads(row["body_json"])
        d["event_seq"] = int(row["event_seq"])
        d["created_at"] = row["created_at"]
        return d

    def put_scientist_event(self, event_id: str, track: str, payload: dict[str, Any]) -> int:
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "scientist_events",
            "event_id",
            event_id,
            body_json,
            "INSERT INTO scientist_events (event_id, track, event_seq, body_json, created_at) "
            "VALUES (?, ?, ?, ?, ?);",
            (event_id, track, seq, body_json, utc_now_iso()),
        )
        return seq

    def list_scientist_events(self, track: str | None = None) -> list[dict[str, Any]]:
        if track:
            rows = self._conn.execute(
                "SELECT event_id, track, event_seq, body_json, created_at FROM scientist_events "
                "WHERE track = ? ORDER BY event_seq ASC;",
                (track,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT event_id, track, event_seq, body_json, created_at FROM scientist_events "
                "ORDER BY event_seq ASC;"
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "track": r["track"],
                "event_seq": int(r["event_seq"]),
                "payload": json.loads(r["body_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ---- Day-1 External Runner Episodic Trace ----
    def log_trace(
        self,
        *,
        verb: str,
        args: dict[str, Any],
        status: str,
        wall_sec: float,
        cost: CostVector = CostVector(),
        traceback_signature: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        seq = self.next_seq()
        args_digest = content_digest(args, prefix="args")
        trace_id = f"trace-{seq:06d}"
        self._conn.execute(
            "INSERT INTO trace_events "
            "(trace_id, event_seq, verb, args_digest, status, traceback_signature, wall_sec, "
            "oracle_calls, compute_sec, forge_and_qual_oracle_calls, forge_and_qual_compute_sec, "
            "meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                trace_id,
                seq,
                verb,
                args_digest,
                status,
                traceback_signature,
                float(wall_sec),
                int(cost.oracle_calls),
                float(cost.compute_sec),
                int(cost.forge_and_qual_oracle_calls),
                float(cost.forge_and_qual_compute_sec),
                canonical_json(meta or {}),
                utc_now_iso(),
            ),
        )
        self._conn.commit()
        return trace_id

    def get_trace_event(self, trace_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM trace_events WHERE trace_id = ?;", (trace_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_trace_events(self, limit: int = 200, only_errors: bool = False) -> list[dict[str, Any]]:
        if only_errors:
            rows = self._conn.execute(
                "SELECT * FROM trace_events WHERE status != 'ok' ORDER BY event_seq DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM trace_events ORDER BY event_seq ASC LIMIT ?;", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def find_trace_for_record(self, record_id: str) -> dict[str, Any] | None:
        """Locate the first successful oracle.evaluate trace event that minted record_id."""
        rows = self._conn.execute(
            "SELECT * FROM trace_events WHERE verb = 'oracle.evaluate' AND status = 'ok' "
            "ORDER BY event_seq ASC;"
        ).fetchall()
        for r in rows:
            try:
                meta = json.loads(r["meta_json"])
            except Exception:
                continue
            if meta.get("record_id") == record_id:
                return dict(r)
        return None

    # ---- Content-Addressed Evaluation Cache (separates logical vs physical oracle calls) ----
    def get_cached_eval(self, cache_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT body_json FROM eval_cache WHERE cache_key = ?;", (cache_key,)
        ).fetchone()
        return json.loads(row["body_json"]) if row is not None else None

    def put_cached_eval(self, cache_key: str, payload: dict[str, Any]) -> None:
        body_json = canonical_json(payload)
        seq = self.next_seq()
        self._put_immutable(
            "eval_cache",
            "cache_key",
            cache_key,
            body_json,
            "INSERT INTO eval_cache (cache_key, event_seq, body_json, created_at) VALUES (?, ?, ?, ?);",
            (cache_key, seq, body_json, utc_now_iso()),
        )

    def total_cost(self) -> CostVector:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(oracle_calls), 0) AS oc, "
            "COALESCE(SUM(compute_sec), 0.0) AS cs, "
            "COALESCE(SUM(wall_sec), 0.0) AS ws, "
            "COALESCE(SUM(forge_and_qual_oracle_calls), 0) AS fqoc, "
            "COALESCE(SUM(forge_and_qual_compute_sec), 0.0) AS fqcs "
            "FROM trace_events;"
        ).fetchone()
        assert row is not None
        return CostVector(
            oracle_calls=int(row["oc"]),
            compute_sec=float(row["cs"]),
            wall_sec=float(row["ws"]),
            forge_and_qual_oracle_calls=int(row["fqoc"]),
            forge_and_qual_compute_sec=float(row["fqcs"]),
        )

    # ---- Unified Zone C Provenance Ledger for Outer-Harness ----
    def put_outer_generation(
        self,
        *,
        gen_id: str,
        bundle_digest: str,
        parent_bundle_digest: str | None,
        mutation_axis: str,
        mutation_target: str | None,
        adopted: bool,
        regression_budget_passed: bool,
        fgt_pass: float | None = None,
        bwt_score: float | None = None,
        cumulative_cpg: float | None = None,
        zone_c_digest: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> tuple[str, int]:
        """Append an immutable Outer-Harness generation transition & regression verdict."""
        seq = self.next_seq()
        fgt_val = _finite_or_none(fgt_pass)
        bwt_val = _finite_or_none(bwt_score)
        cpg_val = _finite_or_none(cumulative_cpg)
        clean_payload = _sanitize_json_obj(dict(payload or {}))
        payload_json = canonical_json(clean_payload)
        adopted_int = 1 if bool(adopted) else 0
        reg_passed_int = 1 if bool(regression_budget_passed) else 0
        entry_id = content_digest(
            {
                "event_seq": seq,
                "gen_id": str(gen_id),
                "bundle_digest": str(bundle_digest),
                "parent_bundle_digest": (
                    str(parent_bundle_digest) if parent_bundle_digest is not None else None
                ),
                "mutation_axis": str(mutation_axis),
                "mutation_target": (
                    str(mutation_target) if mutation_target is not None else None
                ),
                "adopted": adopted_int,
                "regression_budget_passed": reg_passed_int,
                "fgt_pass": fgt_val,
                "bwt_score": bwt_val,
                "cumulative_cpg": cpg_val,
                "zone_c_digest": str(zone_c_digest) if zone_c_digest is not None else None,
                "payload": clean_payload,
            },
            prefix="ogen",
        )
        created_at = utc_now_iso()
        self._conn.execute(
            "INSERT INTO outer_generations "
            "(event_seq, entry_id, gen_id, bundle_digest, parent_bundle_digest, mutation_axis, "
            "mutation_target, adopted, regression_budget_passed, fgt_pass, bwt_score, "
            "cumulative_cpg, zone_c_digest, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                seq,
                entry_id,
                str(gen_id),
                str(bundle_digest),
                str(parent_bundle_digest) if parent_bundle_digest is not None else None,
                str(mutation_axis),
                str(mutation_target) if mutation_target is not None else None,
                adopted_int,
                reg_passed_int,
                fgt_val,
                bwt_val,
                cpg_val,
                str(zone_c_digest) if zone_c_digest is not None else None,
                payload_json,
                created_at,
            ),
        )
        self._conn.commit()
        return entry_id, seq

    def list_outer_generations(self, adopted_only: bool = False) -> list[dict[str, Any]]:
        """List immutable Outer-Harness generation records in monotonic event_seq order."""
        if adopted_only:
            rows = self._conn.execute(
                "SELECT * FROM outer_generations WHERE adopted = 1 ORDER BY event_seq ASC;"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM outer_generations ORDER BY event_seq ASC;"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "event_seq": int(r["event_seq"]),
                    "entry_id": str(r["entry_id"]),
                    "gen_id": str(r["gen_id"]),
                    "bundle_digest": str(r["bundle_digest"]),
                    "parent_bundle_digest": r["parent_bundle_digest"],
                    "mutation_axis": str(r["mutation_axis"]),
                    "mutation_target": r["mutation_target"],
                    "adopted": bool(r["adopted"]),
                    "regression_budget_passed": bool(r["regression_budget_passed"]),
                    "fgt_pass": float(r["fgt_pass"]) if r["fgt_pass"] is not None else None,
                    "bwt_score": float(r["bwt_score"]) if r["bwt_score"] is not None else None,
                    "cumulative_cpg": (
                        float(r["cumulative_cpg"]) if r["cumulative_cpg"] is not None else None
                    ),
                    "zone_c_digest": r["zone_c_digest"],
                    "payload": json.loads(r["payload_json"]),
                    "payload_json": str(r["payload_json"]),
                    "created_at": str(r["created_at"]),
                }
            )
        return out

    def put_outer_failed_mutation(
        self,
        *,
        parent_bundle_digest: str,
        mutation_axis: str,
        mutation_target: str | None,
        reason: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[str, int]:
        """Append an immutable rejected/rolled-back Outer-Harness mutation event."""
        seq = self.next_seq()
        clean_payload = _sanitize_json_obj(dict(payload or {}))
        payload_json = canonical_json(clean_payload)
        entry_id = content_digest(
            {
                "event_seq": seq,
                "parent_bundle_digest": str(parent_bundle_digest),
                "mutation_axis": str(mutation_axis),
                "mutation_target": (
                    str(mutation_target) if mutation_target is not None else None
                ),
                "reason": str(reason),
                "payload": clean_payload,
            },
            prefix="ofail",
        )
        created_at = utc_now_iso()
        self._conn.execute(
            "INSERT INTO outer_failed_mutations "
            "(event_seq, entry_id, parent_bundle_digest, mutation_axis, mutation_target, "
            "reason, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            (
                seq,
                entry_id,
                str(parent_bundle_digest),
                str(mutation_axis),
                str(mutation_target) if mutation_target is not None else None,
                str(reason),
                payload_json,
                created_at,
            ),
        )
        self._conn.commit()
        return entry_id, seq

    def list_outer_failed_mutations(self, limit: int = 50) -> list[dict[str, Any]]:
        """List immutable rejected/rolled-back Outer-Harness mutation records (monotonic ASC)."""
        eff_limit = max(0, int(limit))
        rows = self._conn.execute(
            "SELECT * FROM ("
            "  SELECT * FROM outer_failed_mutations ORDER BY event_seq DESC LIMIT ?"
            ") ORDER BY event_seq ASC;",
            (eff_limit,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "event_seq": int(r["event_seq"]),
                    "entry_id": str(r["entry_id"]),
                    "parent_bundle_digest": str(r["parent_bundle_digest"]),
                    "mutation_axis": str(r["mutation_axis"]),
                    "mutation_target": r["mutation_target"],
                    "reason": str(r["reason"]),
                    "payload": json.loads(r["payload_json"]),
                    "payload_json": str(r["payload_json"]),
                    "created_at": str(r["created_at"]),
                }
            )
        return out
