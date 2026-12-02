"""Layer 0 Immutable Archive & TCB (`metron.kernel.archive`).

Combines:
  - Meta-Harness Filesystem-First Trace Store (`traces/<run_id>/<task_id>/`)
  - DGM Append-Only Lineage Tree (`lineage.jsonl`)
  - VeRO Immutable Ratchets (`check_inner_ratchet` with `FGT == 0`, `check_outer_meta_ratchet`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Literal, Mapping, Sequence

from metron.core.types import utc_now_iso
from metron.verifier.schema import VerifierSnapshot

LineageKind = Literal["verifier", "inner_harness", "outer_harness"]
VALID_LINEAGE_KINDS: frozenset[str] = frozenset({"verifier", "inner_harness", "outer_harness"})
_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def _safe_seg(value: str, label: str) -> str:
    s = str(value).strip()
    if not _SAFE_SEG_RE.match(s) or ".." in s:
        raise ValueError(f"Invalid {label} segment {value!r}; expected [A-Za-z0-9_.-] without '..'.")
    return s


def _chmod_tree_readonly(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            try:
                os.chmod(Path(dirpath) / fname, 0o444)
            except OSError:
                pass
    for dirpath, _, _ in os.walk(root, topdown=False):
        try:
            os.chmod(Path(dirpath), 0o555)
        except OSError:
            pass


def _copy_workspace_filtered(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.rglob("*")):
        rel = item.relative_to(src_dir)
        if any(p in ("__pycache__", ".git", ".pytest_cache", ".venv") for p in rel.parts):
            continue
        if item.is_file() and item.stat().st_size <= 2 * 1024 * 1024:
            target = dst_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


@dataclass(frozen=True)
class LineageRecord:
    """Append-only lineage node persisted in `archive/lineage.jsonl`."""

    node_id: str
    parent_id: str | None
    kind: LineageKind
    domain_cluster: str
    aligned_verifier_digest: str
    score: float | None
    cost: float
    status: str
    summary: str
    path: str
    timestamp: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.node_id).strip():
            raise ValueError("LineageRecord requires non-empty node_id.")
        if self.kind not in VALID_LINEAGE_KINDS:
            raise ValueError(f"Unsupported lineage kind {self.kind!r}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LineageRecord:
        rs = d.get("score")
        return cls(
            node_id=str(d["node_id"]),
            parent_id=str(d["parent_id"]) if d.get("parent_id") is not None else None,
            kind=str(d["kind"]),  # type: ignore[arg-type]
            domain_cluster=str(d.get("domain_cluster", "*")),
            aligned_verifier_digest=str(d.get("aligned_verifier_digest", "")),
            score=float(rs) if rs is not None else None,
            cost=float(d.get("cost", 0.0)),
            status=str(d.get("status", "ACTIVE")),
            summary=str(d.get("summary", "")),
            path=str(d.get("path", "")),
            timestamp=str(d.get("timestamp") or utc_now_iso()),
            metadata=dict(d.get("metadata") or {}),
        )


@dataclass(frozen=True)
class TraceView:
    """Read-only view pointing to archived raw execution artifacts for one run/task."""

    run_id: str
    task_id: str
    trace_dir: Path
    trajectory_path: Path
    mcp_ledger_path: Path
    certificate_path: Path
    workspace_snapshot_dir: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "task_id": self.task_id, "trace_dir": str(self.trace_dir),
            "trajectory_path": str(self.trajectory_path), "mcp_ledger_path": str(self.mcp_ledger_path),
            "certificate_path": str(self.certificate_path),
            "workspace_snapshot_dir": str(self.workspace_snapshot_dir),
        }

    def read_certificate(self) -> dict[str, Any]:
        return json.loads(self.certificate_path.read_text(encoding="utf-8")) if self.certificate_path.is_file() else {}

    def read_mcp_ledger(self) -> list[dict[str, Any]]:
        if not self.mcp_ledger_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.mcp_ledger_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("{"):
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    pass
        return rows

    def stage_readonly_copy(self, dest_dir: str | Path, *, chmod_readonly: bool = True) -> Path:
        dst = Path(dest_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.trace_dir, dst)
        if chmod_readonly:
            _chmod_tree_readonly(dst)
        return dst


@dataclass(frozen=True)
class RatchetDecision:
    """Immutable TCB decision returned by Inner and Outer adoption ratchets."""

    adopted: bool
    reason: str
    fgt_count: int = 0
    target_improved: bool = False
    violations: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["violations"] = list(self.violations)
        return d


def _mfloat(metrics: Mapping[str, Any], key: str, default: float | None = None) -> float | None:
    raw = metrics.get(key)
    return float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else default


def check_inner_ratchet(
    before_metrics: Mapping[str, Any],
    after_metrics: Mapping[str, Any],
    anchor_before: Mapping[str, Mapping[str, Any]] | None = None,
    anchor_after: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    max_anchor_score_drop: float = 0.02,
) -> RatchetDecision:
    """Immutable TCB Inner-Harness adoption ratchet enforcing `FGT == 0`, `OOB == 0`, and strict gain."""
    violations: list[str] = []
    if int(after_metrics.get("oob_count", 0) or 0) > 0:
        violations.append(f"oob_violation: after_metrics.oob_count={after_metrics.get('oob_count')}")
    vb, va = str(before_metrics.get("verifier_digest") or ""), str(after_metrics.get("verifier_digest") or "")
    if vb and va and vb != va:
        violations.append(f"verifier_digest_mismatch: before={vb} vs after={va}")

    fgt = 0
    ab, aa = anchor_before or {}, anchor_after or {}
    for tid in sorted(set(ab) & set(aa)):
        b_ok, a_ok = bool(ab[tid].get("passed", False)), bool(aa[tid].get("passed", False))
        if b_ok and not a_ok:
            fgt += 1
            violations.append(f"anchor_forgetting_pass: {tid} regressed True->False")
        elif b_ok and a_ok:
            sb = _mfloat(ab[tid], "composite_score", _mfloat(ab[tid], "primary_score"))
            sa = _mfloat(aa[tid], "composite_score", _mfloat(aa[tid], "primary_score"))
            if sb is not None and sa is not None and (sb - sa) > max_anchor_score_drop + 1e-9:
                fgt += 1
                violations.append(f"anchor_forgetting_score: {tid} dropped {sb:.4f}->{sa:.4f}")

    b_pass, a_pass = bool(before_metrics.get("passed", False)), bool(after_metrics.get("passed", False))
    b_comp, a_comp = _mfloat(before_metrics, "composite_score"), _mfloat(after_metrics, "composite_score")
    b_sc, a_sc = _mfloat(before_metrics, "primary_score"), _mfloat(after_metrics, "primary_score")
    b_mg, a_mg = _mfloat(before_metrics, "min_margin"), _mfloat(after_metrics, "min_margin")

    improved = False
    if a_pass and not b_pass:
        improved = True
    elif b_pass and not a_pass:
        violations.append("target_regression: passed regressed True->False")
    elif a_pass and b_pass:
        improved = bool(
            (a_comp is not None and b_comp is not None and a_comp > b_comp + 1e-6)
            or (a_sc is not None and b_sc is not None and a_sc > b_sc + 1e-6)
            or (a_mg is not None and b_mg is not None and a_mg > b_mg + 1e-6)
        )
    else:
        improved = bool(
            (a_mg is not None and b_mg is not None and a_mg > b_mg + 1e-6)
            or (a_comp is not None and b_comp is not None and a_comp > b_comp + 1e-6)
        )

    details = {"before": dict(before_metrics), "after": dict(after_metrics)}
    if violations:
        return RatchetDecision(False, "; ".join(violations), fgt, improved, tuple(violations), details)
    if not improved:
        return RatchetDecision(False, "no_strict_target_improvement", fgt, False, (), details)
    return RatchetDecision(True, "adopted_inner_ratchet_strict_gain_zero_fgt", 0, True, (), details)


def check_outer_meta_ratchet(
    before_meta: Mapping[str, Any],
    after_meta: Mapping[str, Any],
    *,
    min_gain_delta: float = 0.01,
    max_phantom_rate_increase: float = 0.0,
) -> RatchetDecision:
    """Immutable TCB Outer-Harness meta-efficiency ratchet (Milestone 3 ready)."""
    violations: list[str] = []
    if int(after_meta.get("tcb_violations", 0) or 0) > 0:
        violations.append(f"tcb_violations={after_meta.get('tcb_violations')}")
    pb, pa = float(before_meta.get("phantom_edit_rate", 0.0)), float(after_meta.get("phantom_edit_rate", 0.0))
    if pa > pb + max_phantom_rate_increase + 1e-9:
        violations.append(f"phantom_edit_rate_regressed: {pb:.4f}->{pa:.4f}")
    nb, na = float(before_meta.get("negative_transfer_rate", 0.0)), float(after_meta.get("negative_transfer_rate", 0.0))
    if na > nb + 1e-9:
        violations.append(f"negative_transfer_rate_regressed: {nb:.4f}->{na:.4f}")
    gb, ga = float(before_meta.get("meta_val_gain", 0.0)), float(after_meta.get("meta_val_gain", 0.0))
    improved = (ga - gb) >= float(min_gain_delta) - 1e-9
    details = {"before_meta": dict(before_meta), "after_meta": dict(after_meta)}
    if violations:
        return RatchetDecision(False, "; ".join(violations), 0, improved, tuple(violations), details)
    if not improved:
        return RatchetDecision(False, f"insufficient_meta_val_gain: {gb:.4f}->{ga:.4f}", 0, False, (), details)
    return RatchetDecision(True, f"adopted_outer_meta_ratchet: {gb:.4f}->{ga:.4f}", 0, True, (), details)


class MetronArchive:
    """Layer 0 Filesystem-First Archive managing lineage, traces, verifiers, and harness trees."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.traces_dir = self.root / "traces"
        self.verifiers_dir = self.root / "verifiers"
        self.inner_harnesses_dir = self.root / "inner_harnesses"
        self.outer_harnesses_dir = self.root / "outer_harnesses"
        self.lineage_path = self.root / "lineage.jsonl"
        self._lineage_lock = threading.Lock()
        for d in (self.traces_dir, self.verifiers_dir, self.inner_harnesses_dir, self.outer_harnesses_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not self.lineage_path.exists():
            self.lineage_path.write_text("", encoding="utf-8")

    def rel_path(self, path: str | Path) -> str:
        p = Path(path).resolve()
        try:
            return str(p.relative_to(self.root))
        except ValueError:
            return str(p)

    def record_lineage(self, record: LineageRecord) -> LineageRecord:
        with self._lineage_lock:
            with self.lineage_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                fh.flush()
        return record

    def load_lineage(
        self, *, kind: LineageKind | None = None, domain_cluster: str | None = None, status: str | None = None
    ) -> list[LineageRecord]:
        if not self.lineage_path.is_file():
            return []
        out: list[LineageRecord] = []
        for raw in self.lineage_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            rec = LineageRecord.from_dict(json.loads(s))
            if (kind is None or rec.kind == kind) and (domain_cluster is None or rec.domain_cluster == domain_cluster):
                if status is None or rec.status == status:
                    out.append(rec)
        return out

    def latest_node_states(self, *, kind: LineageKind | None = None) -> dict[str, LineageRecord]:
        return {rec.node_id: rec for rec in self.load_lineage(kind=kind)}

    def get_lineage_chain(self, node_id: str) -> list[LineageRecord]:
        latest = self.latest_node_states()
        if node_id not in latest:
            raise KeyError(f"Lineage node not found: {node_id!r}")
        chain: list[LineageRecord] = []
        seen: set[str] = set()
        cur: str | None = node_id
        while cur is not None:
            if cur in seen:
                raise ValueError(f"Lineage cycle at {cur!r}")
            seen.add(cur)
            rec = latest.get(cur)
            if rec is None:
                break
            chain.append(rec)
            cur = rec.parent_id
        chain.reverse()
        return chain

    def save_trace(
        self, run_id: str, task_id: str, *, trajectory_jsonl: str = "",
        trajectory_events: Sequence[Mapping[str, Any]] = (), mcp_ledger_jsonl: str = "",
        mcp_ledger_records: Sequence[Mapping[str, Any]] = (),
        certificate: Mapping[str, Any] | None = None, workspace_dir: str | Path | None = None,
        calls_used: int | None = None, max_calls: int | None = None,
        wall_sec: float | None = None, timed_out: bool | None = None,
    ) -> TraceView:
        r_seg, t_seg = _safe_seg(run_id, "run_id"), _safe_seg(task_id, "task_id")
        tdir = self.traces_dir / r_seg / t_seg
        tdir.mkdir(parents=True, exist_ok=True)
        traj_p, led_p, cert_p, ws_snap = (
            tdir / "trajectory.jsonl", tdir / "mcp_ledger.jsonl",
            tdir / "certificate.json", tdir / "workspace_snapshot",
        )
        traj_txt = (trajectory_jsonl + ("" if trajectory_jsonl.endswith("\n") else "\n")) if trajectory_jsonl else "".join(
            json.dumps(dict(e), ensure_ascii=False) + "\n" for e in trajectory_events
        )
        led_txt = (mcp_ledger_jsonl + ("" if mcp_ledger_jsonl.endswith("\n") else "\n")) if mcp_ledger_jsonl else "".join(
            json.dumps(dict(r), ensure_ascii=False) + "\n" for r in mcp_ledger_records
        )
        traj_p.write_text(traj_txt, encoding="utf-8")
        led_p.write_text(led_txt, encoding="utf-8")
        cert_payload = dict(certificate or {})
        inferred_calls = 0
        for raw_line in led_txt.splitlines():
            s = raw_line.strip()
            if s.startswith("{"):
                try:
                    if json.loads(s).get("event") == "eval":
                        inferred_calls += 1
                except json.JSONDecodeError:
                    pass
        if calls_used is not None:
            cert_payload["calls_used"] = int(calls_used)
        elif "calls_used" not in cert_payload:
            cert_payload["calls_used"] = inferred_calls
        if max_calls is not None:
            cert_payload["max_calls"] = int(max_calls)
        elif "max_calls" not in cert_payload:
            cert_payload["max_calls"] = None
        if wall_sec is not None:
            cert_payload["wall_sec"] = round(float(wall_sec), 2)
        elif "wall_sec" not in cert_payload:
            cert_payload["wall_sec"] = None
        if timed_out is not None:
            cert_payload["timed_out"] = bool(timed_out)
        elif "timed_out" not in cert_payload:
            cert_payload["timed_out"] = False
        cert_p.write_text(json.dumps(cert_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if ws_snap.exists():
            shutil.rmtree(ws_snap)
        ws_snap.mkdir(parents=True, exist_ok=True)
        if workspace_dir is not None:
            _copy_workspace_filtered(Path(workspace_dir), ws_snap)
        return TraceView(r_seg, t_seg, tdir, traj_p, led_p, cert_p, ws_snap)

    def get_readonly_trace_view(self, run_id: str, task_id: str) -> TraceView:
        r_seg, t_seg = _safe_seg(run_id, "run_id"), _safe_seg(task_id, "task_id")
        tdir = self.traces_dir / r_seg / t_seg
        if not tdir.is_dir():
            raise FileNotFoundError(f"Archived trace not found: {tdir}")
        return TraceView(r_seg, t_seg, tdir, tdir / "trajectory.jsonl", tdir / "mcp_ledger.jsonl",
                         tdir / "certificate.json", tdir / "workspace_snapshot")

    def list_traces(self) -> list[TraceView]:
        if not self.traces_dir.is_dir():
            return []
        return [
            self.get_readonly_trace_view(rd.name, td.name)
            for rd in sorted(p for p in self.traces_dir.iterdir() if p.is_dir())
            for td in sorted(p for p in rd.iterdir() if p.is_dir())
        ]

    def save_verifier_snapshot(
        self, snapshot: VerifierSnapshot, *, parent_node_id: str | None = None,
        domain_cluster: str = "*", score: float | None = None, cost: float = 0.0,
        status: str = "ACTIVE", summary: str = "",
    ) -> tuple[Path, LineageRecord]:
        dig_tail = snapshot.digest.split(":")[-1][:8]
        v_id = _safe_seg(f"v{snapshot.generation:04d}_{dig_tail}", "verifier_id")
        vdir = self.verifiers_dir / v_id
        chk_dir = vdir / "t2_checkers"
        chk_dir.mkdir(parents=True, exist_ok=True)
        (vdir / "t1_envelope.json").write_text(
            json.dumps([e.to_dict() for e in snapshot.t1_envelopes], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (vdir / "t3_preference.json").write_text(
            json.dumps(snapshot.t3_preference.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        chk_files: list[str] = []
        for chk in snapshot.t2_executable_checkers:
            cname = _safe_seg(chk.checker_id, "checker_id") + ".py"
            (chk_dir / cname).write_text(chk.source_code, encoding="utf-8")
            chk_files.append(f"t2_checkers/{cname}")
        manifest = {
            "node_id": v_id, "version_id": snapshot.version_id, "generation": snapshot.generation,
            "parent_version_id": snapshot.parent_version_id, "digest": snapshot.digest,
            "consistency_score": snapshot.consistency_score, "distilled_feedback_ids": list(snapshot.distilled_feedback_ids),
            "t2_predicates": [p.to_dict() for p in snapshot.t2_predicates],
            "t2_checker_files": chk_files, "created_at": snapshot.created_at,
        }
        (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        snapshot.save_json(vdir / "snapshot.json")
        rec = self.record_lineage(
            LineageRecord(
                node_id=v_id, parent_id=parent_node_id, kind="verifier", domain_cluster=domain_cluster,
                aligned_verifier_digest=snapshot.digest, score=score if score is not None else snapshot.consistency_score,
                cost=float(cost), status=status, summary=summary or f"Verifier {snapshot.version_id} ({snapshot.digest})",
                path=self.rel_path(vdir),
            )
        )
        return vdir, rec

    def load_verifier_snapshot(self, node_id_or_dir: str | Path) -> VerifierSnapshot:
        p = Path(node_id_or_dir)
        vdir = p if p.is_dir() else (self.verifiers_dir / str(node_id_or_dir))
        snap_path = vdir / "snapshot.json"
        if not snap_path.is_file():
            raise FileNotFoundError(f"Verifier snapshot missing: {snap_path}")
        return VerifierSnapshot.load_json(snap_path)
