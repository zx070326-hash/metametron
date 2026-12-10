"""Domain-agnostic Harbor v1.0 task loader & budgeted TaskOracle runner (`metron.core.harbor`)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Mapping

from metron.core.codex_utils import eval_rank_key
from metron.core.digest import content_digest
from metron.verifier.schema import CandidateRecord


def _extract_finite(report: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = report.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    return None


@dataclass(frozen=True)
class HarborTaskSpec:
    """Domain-agnostic parsed metadata and paths for any Harbor v1.0 task directory."""

    task_dir: Path
    task_id: str
    domain_id: str
    track: str
    difficulty_tier: str
    instruction_md: str
    candidate_schema: dict[str, Any]
    environment_dir: Path
    verify_script: Path
    test_sh: Path | None
    low_fidelity_script: Path | None
    public_materials_path: Path | None
    verifier_timeout_sec: float = 60.0
    metadata: dict[str, Any] = field(default_factory=dict)
    domain_pack_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_dir": str(self.task_dir),
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "track": self.track,
            "difficulty_tier": self.difficulty_tier,
            "has_low_fidelity_baseline": self.low_fidelity_script is not None,
            "has_public_materials": self.public_materials_path is not None,
            "has_domain_pack": self.domain_pack_dir is not None,
            "verifier_timeout_sec": self.verifier_timeout_sec,
            "metadata": dict(self.metadata),
        }


def load_harbor_task(task_dir: str | Path) -> HarborTaskSpec:
    """Load ANY Harbor v1.0 task directory (`task.toml`, `instruction.md`, `environment/`, `tests/`)."""
    root = Path(task_dir).resolve()
    toml_path = root / "task.toml"
    inst_path = root / "instruction.md"
    env_dir = root / "environment"
    schema_path = env_dir / "candidate_schema.json"
    verify_py = root / "tests" / "verify_candidate.py"
    test_sh = root / "tests" / "test.sh"

    for req in (toml_path, inst_path, schema_path, verify_py):
        if not req.is_file():
            raise FileNotFoundError(f"Harbor task missing required file: {req}")

    toml_data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    meta = dict(toml_data.get("metadata") or {})
    ver_cfg = dict(toml_data.get("verifier") or {})

    task_id = str(meta.get("task_id") or root.name)
    domain_id = str(meta.get("subdomain") or meta.get("domain_id") or meta.get("category") or "general")
    lf_script = env_dir / "low_fidelity_baseline.py"
    pub_mats = env_dir / "public_materials.json"
    if not pub_mats.is_file() and (env_dir / "public_constants.json").is_file():
        pub_mats = env_dir / "public_constants.json"
    pack_dir = env_dir / "domain_pack"
    default_track = "whitebox_multifidelity" if (lf_script.is_file() or pub_mats.is_file()) else "blackbox_discovery"
    track = str(meta.get("track") or default_track)

    return HarborTaskSpec(
        task_dir=root,
        task_id=task_id,
        domain_id=domain_id,
        track=track,
        difficulty_tier=str(meta.get("difficulty_tier") or "unknown"),
        instruction_md=inst_path.read_text(encoding="utf-8"),
        candidate_schema=json.loads(schema_path.read_text(encoding="utf-8")),
        environment_dir=env_dir,
        verify_script=verify_py,
        test_sh=test_sh if test_sh.is_file() else None,
        low_fidelity_script=lf_script if lf_script.is_file() else None,
        public_materials_path=pub_mats if pub_mats.is_file() else None,
        verifier_timeout_sec=float(ver_cfg.get("timeout_sec", 60.0)),
        metadata=meta,
        domain_pack_dir=pack_dir if pack_dir.is_dir() else None,
    )


def extract_harbor_oracle_source(task_spec: HarborTaskSpec) -> str:
    """Extract executable static TaskOracle `verify(candidate)` source from `tests/verify_candidate.py`."""
    raw = task_spec.verify_script.read_text(encoding="utf-8")
    try:
        tree = ast.parse(raw, filename=str(task_spec.verify_script))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in ("ORACLE_SOURCE", "VERIFIER_SOURCE"):
                        val = ast.literal_eval(node.value)
                        if isinstance(val, str) and val.strip():
                            return val
    except Exception:
        pass
    return raw


extract_harbor_verifier_source = extract_harbor_oracle_source


class BudgetedHarborOracle:
    """Strict budget-enforcing Harbor v1.0 static TaskOracle runner (`tests/verify_candidate.py`)."""

    def __init__(
        self, task: HarborTaskSpec, *, max_oracle_calls: int = 10, python_bin: str | None = None
    ) -> None:
        self.task = task
        self.max_oracle_calls = max(1, int(max_oracle_calls))
        self.python_bin = python_bin or sys.executable
        self.calls_used: int = 0
        self.history: list[dict[str, Any]] = []
        self.best_candidate: dict[str, Any] | None = None
        self.best_report: dict[str, Any] | None = None

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_oracle_calls - self.calls_used)

    def evaluate(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate ONE candidate via Harbor's `tests/verify_candidate.py` inside a clean tempdir."""
        if self.calls_used >= self.max_oracle_calls:
            return {
                "error": "BUDGET_EXHAUSTED",
                "task_id": self.task.task_id,
                "passed": False,
                "reward": 0.0,
                "calls_used": self.calls_used,
                "calls_remaining": 0,
                "reasons": [f"Hard oracle call budget ({self.max_oracle_calls}) exhausted."],
            }

        self.calls_used += 1
        cand_dict = dict(candidate)
        with tempfile.TemporaryDirectory(prefix="harbor_eval_") as tmp_s:
            tmp = Path(tmp_s)
            app_dir, log_dir = tmp / "app", tmp / "logs" / "verifier"
            app_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            if self.task.public_materials_path and self.task.public_materials_path.is_file():
                shutil.copy2(self.task.public_materials_path, app_dir / self.task.public_materials_path.name)
            if self.task.domain_pack_dir and self.task.domain_pack_dir.is_dir():
                shutil.copytree(self.task.domain_pack_dir, app_dir / "domain_pack")
            from metron.core.external_tasks import stage_candidate_artifacts

            stage_candidate_artifacts(app_dir, cand_dict)
            env = {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "HARBOR_APP_DIR": str(app_dir),
                "HARBOR_VERIFIER_LOG_DIR": str(log_dir),
            }
            if "PATH" in os.environ:
                env["PATH"] = os.environ["PATH"]
            try:
                proc = subprocess.run(
                    [self.python_bin, str(self.task.verify_script), "--app-dir", str(app_dir), "--log-dir", str(log_dir)],
                    capture_output=True, text=True, cwd=str(app_dir), env=env,
                    timeout=max(1.0, float(self.task.verifier_timeout_sec)), check=False,
                )
            except subprocess.TimeoutExpired:
                rep: dict[str, Any] = {
                    "task_id": self.task.task_id, "passed": False, "reward": 0.0,
                    "primary_score": None, "min_margin": None, "metrics": {}, "margins": {}, "descriptors": {},
                    "reasons": [f"Harbor TaskOracle timed out after {self.task.verifier_timeout_sec:.1f}s"],
                }
            else:
                rjson = log_dir / "reward.json"
                if proc.returncode == 0 and rjson.is_file():
                    rep = json.loads(rjson.read_text(encoding="utf-8"))
                    if "reasons" not in rep and "violations" in rep:
                        rep["reasons"] = list(rep["violations"] or ())
                else:
                    err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:240]
                    rep = {
                        "task_id": self.task.task_id, "passed": False, "reward": 0.0,
                        "primary_score": None, "min_margin": None, "metrics": {}, "margins": {}, "descriptors": {},
                        "reasons": [f"Harbor TaskOracle failed: {err}"],
                    }

        self.history.append({"call_index": self.calls_used, "candidate": cand_dict, "report": rep})
        if self.best_report is None or eval_rank_key(rep) > eval_rank_key(self.best_report):
            self.best_candidate = cand_dict
            self.best_report = dict(rep)
        return rep


def harbor_report_to_candidate_record(
    task: HarborTaskSpec,
    candidate: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    candidate_id: str | None = None,
    fidelity_tier: str = "reference",
    oracle_discrepancy_rel: float = 0.0,
) -> CandidateRecord:
    """Convert any Harbor candidate + TaskOracle telemetry dict into a `CandidateRecord`."""
    cand_dict, rep_dict = dict(candidate), dict(report)
    cid = candidate_id or content_digest({"task_id": task.task_id, "candidate": cand_dict}, prefix="hbcand")[:24]

    clean_metrics: dict[str, float] = {}
    for k, v in (rep_dict.get("metrics") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[str(k)] = float(v)
    for k, v in (rep_dict.get("margins") or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[f"margin_{k}"] = float(v)

    descriptors: dict[str, Any] = {
        str(k): v for k, v in cand_dict.items() if isinstance(v, (int, float, str, bool))
    }
    if isinstance(rep_dict.get("descriptors"), Mapping):
        descriptors.update(dict(rep_dict["descriptors"]))

    passed = bool(rep_dict.get("passed", False))
    ps = _extract_finite(rep_dict, "primary_score", "score")
    mm = _extract_finite(rep_dict, "min_margin")
    if mm is None and isinstance(rep_dict.get("margins"), Mapping) and rep_dict["margins"]:
        vals = [float(v) for v in rep_dict["margins"].values() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
        mm = min(vals) if vals else None
    faults: list[dict[str, Any]] = []
    if not passed:
        raw_reasons = rep_dict.get("reasons") or rep_dict.get("violations") or ([rep_dict["error"]] if rep_dict.get("error") else ())
        for reason in raw_reasons:
            faults.append({"code": "HARBOR_ORACLE_FAIL", "message": str(reason)})
        if not faults:
            faults.append({"code": "HARBOR_ORACLE_FAIL", "message": f"min_margin={mm if mm is not None else 'None'}"})

    return CandidateRecord(
        candidate_id=cid,
        task_id=task.task_id,
        domain_id=task.domain_id,
        descriptors=descriptors,
        metrics=clean_metrics,
        primary_score=float(ps) if ps is not None else 0.0,
        physics_faults=tuple(faults),
        oracle_fidelity_tier=fidelity_tier,
        oracle_discrepancy_rel=float(oracle_discrepancy_rel),
        perturbed_feasible=passed,
        metadata={
            "min_margin": mm,
            "raw_candidate": cand_dict,
            "harbor_report": rep_dict,
            "harbor_track": task.track,
        },
    )


__all__ = [
    "BudgetedHarborOracle",
    "HarborTaskSpec",
    "extract_harbor_oracle_source",
    "extract_harbor_verifier_source",
    "harbor_report_to_candidate_record",
    "load_harbor_task",
]
