"""Domain-Agnostic Real Harbor Multi-Fidelity Tier-1 Router (`metron.verifier.fidelity_router`).

Pairs ANY Harbor task's low-fidelity evaluator (`environment/low_fidelity_baseline.py`
or any callable returning a Harbor report dict) with high-fidelity oracle evaluations:
  1. Fits standardized Ridge residual predictors + finite-sample LOO/split conformal
     upper bounds on real multi-fidelity residuals (`|margin_hf - margin_lf|` and
     `|score_hf - score_lf|`) plus empirical trust-region envelopes.
  2. Safely filters clearly infeasible candidates at ZERO oracle cost (`SAFE_REJECT_LF`)
     and optionally admits deep-interior low-uncertainty candidates (`SAFE_ADMIT_LF`).
  3. Routes boundary, out-of-envelope, and high-mirage candidates to the expensive
     high-fidelity oracle (`ESCALATE_TO_ORACLE`).
  4. Tracks exact `oracle_calls_saved`, `safe_replacement_rate`, and audited
     `false_replacement_rate`, and exports calibrated `PhysicsEnvelopeRule`s for
     `VerifierSnapshot` / `VerifierEvolver`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from metron.core.digest import content_digest
from metron.verifier.schema import PhysicsEnvelopeRule

FidelityAction = Literal["SAFE_REJECT_LF", "SAFE_ADMIT_LF", "ESCALATE_TO_ORACLE"]
EvaluatorFn = Callable[[Mapping[str, Any]], dict[str, Any]]


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if hasattr(val, "item") and callable(val.item):
        try:
            val = val.item()
        except Exception:
            pass
    if isinstance(val, (int, float)):
        vf = float(val)
        if math.isfinite(vf):
            return vf
    return None


def extract_report_margin(report: Mapping[str, Any]) -> float | None:
    """Extract canonical scalar feasibility margin (`>= 0` feasible, `< 0` infeasible)."""
    mm = _finite_float(report.get("min_margin"))
    if mm is not None:
        return mm
    margins = report.get("margins")
    if isinstance(margins, Mapping) and margins:
        vals = [v for v in (_finite_float(x) for x in margins.values()) if v is not None]
        if vals:
            return float(min(vals))
    return None


def extract_report_score(report: Mapping[str, Any]) -> float | None:
    """Extract canonical scalar primary score from a Harbor report dict."""
    for key in ("primary_score", "score", "objective"):
        sv = _finite_float(report.get(key))
        if sv is not None:
            return sv
    return None


def extract_numeric_features(
    candidate: Mapping[str, Any],
    lf_report: Mapping[str, Any],
) -> dict[str, float]:
    """Extract domain-agnostic finite numeric features from candidate params & LF report."""
    feats: dict[str, float] = {}

    def _add_map(prefix: str, mp: Mapping[str, Any]) -> None:
        for k, v in mp.items():
            key = f"{prefix}{k}" if prefix else str(k)
            fv = _finite_float(v)
            if fv is not None:
                feats[key] = fv
            elif isinstance(v, (list, tuple)) and v:
                try:
                    arr = np.asarray(v, dtype=np.float64)
                    if arr.size > 0 and bool(np.all(np.isfinite(arr))):
                        feats[f"{key}__mean"] = float(np.mean(arr))
                        feats[f"{key}__min"] = float(np.min(arr))
                        feats[f"{key}__max"] = float(np.max(arr))
                        feats[f"{key}__std"] = float(np.std(arr))
                        feats[f"{key}__size"] = float(arr.size)
                except (TypeError, ValueError):
                    pass

    if isinstance(lf_report.get("descriptors"), Mapping):
        _add_map("desc.", lf_report["descriptors"])
    if isinstance(lf_report.get("metrics"), Mapping):
        _add_map("met.", lf_report["metrics"])
    _add_map("cand.", candidate)

    lf_m = extract_report_margin(lf_report)
    if lf_m is not None:
        feats["lf.min_margin"] = lf_m
    lf_s = extract_report_score(lf_report)
    if lf_s is not None:
        feats["lf.primary_score"] = lf_s
    return feats


def _conformal_quantile(nonconformity: Sequence[float], alpha: float) -> float:
    if not nonconformity:
        return 0.0
    ordered = sorted(max(0.0, float(v)) for v in nonconformity)
    n = len(ordered)
    a = min(max(float(alpha), 1e-3), 0.5)
    rank = int(math.ceil((n + 1) * (1.0 - a)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(ordered[idx])


def _fit_ridge_conformal(
    xs: list[dict[str, float]],
    ys: list[float],
    *,
    alpha: float,
    ridge_l2: float = 0.05,
    mode: Literal["loo", "split"] = "loo",
) -> tuple[float, dict[str, float], float]:
    """Fit standardized Ridge residual predictor + one-sided upper conformal quantile."""
    n = len(ys)
    if n == 0:
        return 0.0, {}, 0.0
    feat_keys = sorted(k for k in xs[0].keys() if all(k in row for row in xs))
    if not feat_keys:
        mean_y = float(sum(ys) / n)
        errs = [max(0.0, y - mean_y) for y in ys]
        return mean_y, {}, _conformal_quantile(errs, alpha)

    d = len(feat_keys)
    scales = np.array(
        [max(max(abs(row[k]) for row in xs), 1e-6) for k in feat_keys],
        dtype=np.float64,
    )
    X_raw = np.array([[row[k] for k in feat_keys] for row in xs], dtype=np.float64)
    X_norm = X_raw / scales[None, :]
    X = np.hstack([np.ones((n, 1), dtype=np.float64), X_norm])
    y_arr = np.asarray(ys, dtype=np.float64)
    eff_l2 = max(float(ridge_l2), 0.25 * float(d) / float(max(n, 1)))

    def _solve(Xm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        p = Xm.shape[1]
        reg = np.eye(p, dtype=np.float64) * eff_l2
        reg[0, 0] = 0.0
        a_mat = Xm.T @ Xm + reg
        rhs = Xm.T @ ym
        try:
            return np.linalg.solve(a_mat, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(a_mat, rhs, rcond=None)[0]

    beta = _solve(X, y_arr)
    upper_errs: list[float] = []
    if mode == "split" and n >= 8:
        split = n // 2
        beta_tr = _solve(X[:split], y_arr[:split])
        preds = np.maximum(0.0, X[split:] @ beta_tr)
        upper_errs = [max(0.0, float(y_arr[split + i] - preds[i])) for i in range(n - split)]
    elif n >= 4:
        for hold in range(n):
            mask = np.ones(n, dtype=bool)
            mask[hold] = False
            b_sub = _solve(X[mask], y_arr[mask])
            pred_h = max(0.0, float(X[hold] @ b_sub))
            upper_errs.append(max(0.0, float(y_arr[hold] - pred_h)))
    else:
        preds = np.maximum(0.0, X @ beta)
        upper_errs = [max(0.0, float(y_arr[i] - preds[i])) for i in range(n)]

    q_val = _conformal_quantile(upper_errs, alpha)
    bias = float(beta[0])
    unscaled_w = {
        k: round(float(beta[idx + 1] / scales[idx]), 6)
        for idx, k in enumerate(feat_keys)
        if abs(float(beta[idx + 1])) >= 1e-4
    }
    return round(bias, 6), unscaled_w, round(q_val, 6)


@dataclass(frozen=True)
class FidelityPairSample:
    """One paired (low-fidelity, high-fidelity) evaluation observation."""

    candidate_id: str
    lf_passed: bool
    hf_passed: bool
    lf_margin: float | None
    hf_margin: float | None
    lf_score: float | None
    hf_score: float | None
    margin_residual: float
    score_residual: float
    rel_discrepancy: float
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FidelityRoutingDecision:
    """Structured T1 multi-fidelity routing decision for one candidate."""

    candidate_id: str
    action: FidelityAction
    oracle_called: bool
    oracle_replaced: bool
    lf_passed: bool
    lf_min_margin: float | None
    lf_primary_score: float | None
    predicted_margin_residual: float
    conformal_margin_upper_bound: float
    predicted_score_residual: float
    conformal_score_upper_bound: float
    out_of_envelope: bool
    effective_report: dict[str, Any]
    lf_report: dict[str, Any]
    hf_report: dict[str, Any] | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FidelityRouterStats:
    """Exact accounting of oracle calls saved, safe replacement, and audited false replacement."""

    total_routed: int
    oracle_calls_used: int
    oracle_calls_saved: int
    safe_rejections: int
    safe_admissions: int
    escalations: int
    calibration_samples: int
    safe_replacement_rate: float
    audited_replacements: int
    false_replacements: int
    false_replacement_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_HARBOR_LF_DRIVER = r'''
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

try:
    import resource
except ImportError:
    resource = None

_MARKER = "__METRON_LF_RESULT__:"


def _apply_limits(cpu_sec):
    if resource is None:
        return
    for name, val in (("RLIMIT_CPU", max(1, int(math.ceil(cpu_sec)))), ("RLIMIT_FSIZE", 8 * 1024 * 1024)):
        const = getattr(resource, name, None)
        if const is None:
            continue
        try:
            soft, hard = resource.getrlimit(const)
            t_hard = val if hard == resource.RLIM_INFINITY else min(val, hard)
            t_soft = min(val, t_hard)
            resource.setrlimit(const, (t_soft, t_hard))
        except (ValueError, OSError):
            pass


def _clean(obj):
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _clean(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _clean(obj.item())
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return str(obj)


def _emit(payload):
    sys.stdout.write("\n" + _MARKER + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def main():
    req = json.loads(sys.stdin.read())
    _apply_limits(float(req.get("timeout_sec", 15.0)))
    script_path = Path(req["script_path"])
    env_dir = str(script_path.parent)
    if env_dir not in sys.path:
        sys.path.insert(0, env_dir)
    os.environ["HARBOR_APP_DIR"] = env_dir
    try:
        spec = importlib.util.spec_from_file_location("_harbor_lf_baseline", str(script_path))
        if spec is None or spec.loader is None:
            _emit({"ok": False, "error": "failed_to_load_low_fidelity_baseline"})
            return
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_harbor_lf_baseline"] = mod
        spec.loader.exec_module(mod)
    except Exception as exc:
        _emit({"ok": False, "error": f"import_error: {type(exc).__name__}: {exc}"})
        return

    fn = None
    for cand_name in ("evaluate_low_fidelity", "evaluate", "verify", "simulate", "run"):
        maybe = getattr(mod, cand_name, None)
        if callable(maybe):
            fn = maybe
            break
    if fn is None:
        _emit({"ok": False, "error": "no_callable_entrypoint_in_low_fidelity_baseline"})
        return

    try:
        raw = fn(req["candidate"])
    except Exception as exc:
        _emit({"ok": False, "error": f"runtime_error: {type(exc).__name__}: {exc}"})
        return
    if not isinstance(raw, dict):
        _emit({"ok": False, "error": f"low_fidelity_returned_non_dict: {type(raw).__name__}"})
        return
    _emit({"ok": True, "report": _clean(raw)})


if __name__ == "__main__":
    main()
'''


def load_low_fidelity_script_fn(
    script_path: str | Path,
    *,
    timeout_sec: float = 15.0,
) -> EvaluatorFn | None:
    """Wrap any standalone low-fidelity `.py` script in an OS-isolated callable."""
    script = Path(script_path)
    if not script.is_file():
        return None
    script_resolved = script.resolve()

    def _run_lf(candidate: Mapping[str, Any]) -> dict[str, Any]:
        env = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HARBOR_APP_DIR": str(script_resolved.parent),
        }
        if "PATH" in os.environ:
            env["PATH"] = os.environ["PATH"]
        req = {
            "script_path": str(script_resolved),
            "candidate": dict(candidate),
            "timeout_sec": float(timeout_sec),
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _HARBOR_LF_DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(script_resolved.parent),
            env=env,
        )
        try:
            stdout, stderr = proc.communicate(
                input=json.dumps(req, ensure_ascii=False),
                timeout=max(0.5, float(timeout_sec)),
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return {"passed": False, "min_margin": None, "reasons": ["low_fidelity_timeout"]}

        if proc.returncode != 0:
            tail = (stderr or stdout or "").strip().splitlines()[-1:] or [f"rc={proc.returncode}"]
            return {"passed": False, "min_margin": None, "reasons": [f"low_fidelity_crash: {tail[0]}"]}

        marker = "__METRON_LF_RESULT__:"
        for line in reversed((stdout or "").splitlines()):
            if line.startswith(marker):
                parsed = json.loads(line[len(marker):])
                if parsed.get("ok") and isinstance(parsed.get("report"), dict):
                    return parsed["report"]
                return {
                    "passed": False,
                    "min_margin": None,
                    "reasons": [str(parsed.get("error", "low_fidelity_failed"))],
                }
        return {"passed": False, "min_margin": None, "reasons": ["low_fidelity_ipc_missing_marker"]}

    return _run_lf


def load_harbor_low_fidelity_fn(
    task_dir: str | Path,
    *,
    timeout_sec: float = 15.0,
) -> EvaluatorFn | None:
    """Wrap a Harbor task's `environment/low_fidelity_baseline.py` in an OS-isolated callable."""
    return load_low_fidelity_script_fn(
        Path(task_dir) / "environment" / "low_fidelity_baseline.py",
        timeout_sec=timeout_sec,
    )


class HarborFidelityRouter:
    """Domain-agnostic conformal multi-fidelity Tier-1 router for any Harbor task."""

    def __init__(
        self,
        *,
        low_fid_fn: EvaluatorFn,
        high_fid_fn: EvaluatorFn | None = None,
        conformal_alpha: float = 0.10,
        conformal_mode: Literal["loo", "split"] = "loo",
        min_calibration_samples: int = 4,
        safety_buffer: float = 0.01,
        envelope_pad_frac: float = 0.08,
        max_z_radius: float = 3.0,
        allow_safe_admit: bool = True,
        max_margin_conformal_bound: float | None = None,
        max_score_conformal_bound: float = 0.15,
        auto_calibrate_online: bool = True,
    ) -> None:
        self.low_fid_fn = low_fid_fn
        self.high_fid_fn = high_fid_fn
        self.conformal_alpha = float(conformal_alpha)
        self.conformal_mode: Literal["loo", "split"] = conformal_mode
        self.min_calibration_samples = max(2, int(min_calibration_samples))
        self.safety_buffer = max(0.0, float(safety_buffer))
        self.envelope_pad_frac = max(0.0, float(envelope_pad_frac))
        self.max_z_radius = max(0.0, float(max_z_radius))
        self.allow_safe_admit = bool(allow_safe_admit)
        self.max_margin_conformal_bound = max_margin_conformal_bound
        self.max_score_conformal_bound = max(0.0, float(max_score_conformal_bound))
        self.auto_calibrate_online = bool(auto_calibrate_online)

        self._samples: list[FidelityPairSample] = []
        self._margin_bias: float = 0.0
        self._margin_weights: dict[str, float] = {}
        self._margin_q: float = 0.0
        self._score_bias: float = 0.0
        self._score_weights: dict[str, float] = {}
        self._score_q: float = 0.0
        self._feature_bounds: dict[str, tuple[float, float]] = {}
        self._feature_means: dict[str, float] = {}
        self._feature_stds: dict[str, float] = {}

        # Exact telemetry counters
        self._total_routed: int = 0
        self._oracle_calls_used: int = 0
        self._oracle_calls_saved: int = 0
        self._safe_rejections: int = 0
        self._safe_admissions: int = 0
        self._escalations: int = 0
        self._audited_replacements: int = 0
        self._false_replacements: int = 0

    @classmethod
    def from_harbor_task_dir(
        cls,
        task_dir: str | Path,
        *,
        high_fid_fn: EvaluatorFn | None = None,
        lf_timeout_sec: float = 15.0,
        **kwargs: Any,
    ) -> HarborFidelityRouter | None:
        """Instantiate a `HarborFidelityRouter` from a Harbor task dir if `low_fidelity_baseline.py` exists."""
        lf_fn = load_harbor_low_fidelity_fn(task_dir, timeout_sec=lf_timeout_sec)
        if lf_fn is None:
            return None
        return cls(low_fid_fn=lf_fn, high_fid_fn=high_fid_fn, **kwargs)

    @property
    def samples(self) -> tuple[FidelityPairSample, ...]:
        return tuple(self._samples)

    @property
    def is_calibrated(self) -> bool:
        return len(self._samples) >= self.min_calibration_samples

    def observe_pair(
        self,
        candidate: Mapping[str, Any],
        lf_report: Mapping[str, Any],
        hf_report: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
        refit: bool = True,
    ) -> FidelityPairSample:
        """Record one paired LF/HF observation and update conformal residual bounds."""
        cid = candidate_id or content_digest(dict(candidate), prefix="fpair")[:20]
        lf_m = extract_report_margin(lf_report)
        hf_m = extract_report_margin(hf_report)
        lf_s = extract_report_score(lf_report)
        hf_s = extract_report_score(hf_report)
        m_res = abs(hf_m - lf_m) if (lf_m is not None and hf_m is not None) else 0.0
        s_res = abs(hf_s - lf_s) if (lf_s is not None and hf_s is not None) else 0.0
        denom = max(abs(hf_s) if hf_s is not None else 0.0, abs(lf_s) if lf_s is not None else 0.0, 1.0)
        rel_disc = max(s_res / denom, m_res)
        feats = extract_numeric_features(candidate, lf_report)
        sample = FidelityPairSample(
            candidate_id=cid,
            lf_passed=bool(lf_report.get("passed", False)),
            hf_passed=bool(hf_report.get("passed", False)),
            lf_margin=lf_m,
            hf_margin=hf_m,
            lf_score=lf_s,
            hf_score=hf_s,
            margin_residual=round(m_res, 6),
            score_residual=round(s_res, 6),
            rel_discrepancy=round(rel_disc, 6),
            features=feats,
        )
        self._samples.append(sample)
        if refit:
            self.refit()
        return sample

    def calibrate(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        high_fid_fn: EvaluatorFn | None = None,
    ) -> list[FidelityPairSample]:
        """Run paired LF and HF evaluations over calibration candidates and fit conformal bounds."""
        hf_eval = high_fid_fn or self.high_fid_fn
        if hf_eval is None:
            raise ValueError("HarborFidelityRouter.calibrate requires `high_fid_fn`.")
        added: list[FidelityPairSample] = []
        for idx, cand in enumerate(candidates):
            lf_rep = self.low_fid_fn(cand)
            hf_rep = hf_eval(cand)
            added.append(
                self.observe_pair(
                    cand,
                    lf_rep,
                    hf_rep,
                    candidate_id=f"cal_{idx}_{content_digest(dict(cand))[:8]}",
                    refit=False,
                )
            )
        self.refit()
        return added

    def refit(self) -> None:
        """Fit standardized Ridge predictors, LOO/split conformal quantiles, and trust region."""
        if not self._samples:
            return
        xs = [s.features for s in self._samples]
        m_ys = [s.margin_residual for s in self._samples]
        s_ys = [s.score_residual for s in self._samples]

        self._margin_bias, self._margin_weights, self._margin_q = _fit_ridge_conformal(
            xs, m_ys, alpha=self.conformal_alpha, mode=self.conformal_mode
        )
        self._score_bias, self._score_weights, self._score_q = _fit_ridge_conformal(
            xs, s_ys, alpha=self.conformal_alpha, mode=self.conformal_mode
        )

        # Fit empirical trust-region box + standardized ellipsoid over shared features
        shared_keys = sorted(k for k in xs[0].keys() if all(k in row for row in xs))
        bounds: dict[str, tuple[float, float]] = {}
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for k in shared_keys:
            vals = [row[k] for row in xs]
            lo, hi = min(vals), max(vals)
            span = max(hi - lo, abs(lo) * 0.05, 1e-4)
            pad = self.envelope_pad_frac * span
            bounds[k] = (round(lo - pad, 6), round(hi + pad, 6))
            mu = sum(vals) / float(len(vals))
            var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
            means[k] = round(mu, 6)
            stds[k] = round(max(math.sqrt(var), 1e-4), 6)
        self._feature_bounds = bounds
        self._feature_means = means
        self._feature_stds = stds

    def predict_bounds(self, features: Mapping[str, float]) -> tuple[float, float, float, float, bool]:
        """Return `(pred_m, upper_m, pred_s, upper_s, out_of_envelope)` for `features`."""
        if not self.is_calibrated:
            return 0.0, float("inf"), 0.0, float("inf"), True

        pred_m = float(self._margin_bias)
        for k, w in self._margin_weights.items():
            if k in features:
                pred_m += float(w) * float(features[k])
        pred_m = max(0.0, pred_m)
        upper_m = pred_m + max(0.0, float(self._margin_q))

        pred_s = float(self._score_bias)
        for k, w in self._score_weights.items():
            if k in features:
                pred_s += float(w) * float(features[k])
        pred_s = max(0.0, pred_s)
        upper_s = pred_s + max(0.0, float(self._score_q))

        out_of_env = False
        # Exclude derived lf.min_margin/lf.primary_score from box exclusion so deeply infeasible
        # designs (negative lf.min_margin) inside the design-variable envelope can still be filtered!
        for k, (lo, hi) in self._feature_bounds.items():
            if k.startswith("lf.") or k.startswith("met."):
                continue
            if k not in features:
                out_of_env = True
                break
            v = float(features[k])
            if v < lo or v > hi:
                out_of_env = True
                break

        if (not out_of_env) and self.max_z_radius > 0.0 and self._feature_means:
            sq_z: list[float] = []
            for k, mu in self._feature_means.items():
                if k.startswith("lf.") or k.startswith("met."):
                    continue
                sd = float(self._feature_stds.get(k, 1.0))
                if sd > 1e-12 and k in features:
                    z = (float(features[k]) - mu) / sd
                    sq_z.append(z * z)
            if sq_z and math.sqrt(sum(sq_z) / float(len(sq_z))) > self.max_z_radius:
                out_of_env = True

        return pred_m, upper_m, pred_s, upper_s, out_of_env

    def route(
        self,
        candidate: Mapping[str, Any],
        *,
        candidate_id: str | None = None,
        high_fid_fn: EvaluatorFn | None = None,
        invoke_oracle_on_escalate: bool = True,
    ) -> FidelityRoutingDecision:
        """Evaluate candidate on low-fidelity first, then safely filter or escalate to HF oracle."""
        cid = candidate_id or content_digest(dict(candidate), prefix="cand")[:20]
        lf_report = self.low_fid_fn(candidate)
        lf_passed = bool(lf_report.get("passed", False))
        lf_margin = extract_report_margin(lf_report)
        lf_score = extract_report_score(lf_report)
        feats = extract_numeric_features(candidate, lf_report)

        self._total_routed += 1
        pred_m, upper_m, pred_s, upper_s, out_of_env = self.predict_bounds(feats)

        action: FidelityAction = "ESCALATE_TO_ORACLE"
        reason = ""

        if not self.is_calibrated:
            reason = (
                f"Router uncalibrated ({len(self._samples)}/{self.min_calibration_samples} samples); "
                "escalating conservatively to high-fidelity oracle."
            )
        elif out_of_env:
            reason = "Candidate outside calibrated T1 trust envelope; escalating to high-fidelity oracle."
        elif lf_margin is None:
            reason = "Low-fidelity evaluator returned no numeric margin; escalating to high-fidelity oracle."
        elif self.max_margin_conformal_bound is not None and upper_m > float(self.max_margin_conformal_bound):
            reason = (
                f"High-mirage conformal margin bound {upper_m:.4f} > limit "
                f"{float(self.max_margin_conformal_bound):.4f}; escalating to high-fidelity oracle."
            )
        elif (lf_margin + upper_m) < -self.safety_buffer:
            action = "SAFE_REJECT_LF"
            reason = (
                f"Provably infeasible under T1 conformal bound: "
                f"lf_margin={lf_margin:.4f} + U_m={upper_m:.4f} < -{self.safety_buffer:.4f}."
            )
        elif (
            self.allow_safe_admit
            and lf_passed
            and (lf_margin - upper_m) > self.safety_buffer
            and upper_s <= self.max_score_conformal_bound
        ):
            action = "SAFE_ADMIT_LF"
            reason = (
                f"Provably feasible inside T1 conformal envelope: "
                f"lf_margin={lf_margin:.4f} - U_m={upper_m:.4f} > {self.safety_buffer:.4f}, "
                f"U_s={upper_s:.4f} <= {self.max_score_conformal_bound:.4f}."
            )
        else:
            reason = (
                f"Boundary/uncertain candidate (lf_margin={lf_margin:.4f}, U_m={upper_m:.4f}, "
                f"U_s={upper_s:.4f}); escalating to high-fidelity oracle."
            )

        if action in ("SAFE_REJECT_LF", "SAFE_ADMIT_LF"):
            self._oracle_calls_saved += 1
            if action == "SAFE_REJECT_LF":
                self._safe_rejections += 1
            else:
                self._safe_admissions += 1
            eff = dict(lf_report)
            eff["passed"] = action == "SAFE_ADMIT_LF"
            eff["t1_oracle_replaced"] = True
            eff["t1_conformal_margin_upper_bound"] = round(upper_m, 6)
            return FidelityRoutingDecision(
                candidate_id=cid,
                action=action,
                oracle_called=False,
                oracle_replaced=True,
                lf_passed=lf_passed,
                lf_min_margin=lf_margin,
                lf_primary_score=lf_score,
                predicted_margin_residual=round(pred_m, 6),
                conformal_margin_upper_bound=round(upper_m, 6),
                predicted_score_residual=round(pred_s, 6),
                conformal_score_upper_bound=round(upper_s, 6),
                out_of_envelope=out_of_env,
                effective_report=eff,
                lf_report=dict(lf_report),
                hf_report=None,
                reason=reason,
            )

        self._escalations += 1
        hf_eval = high_fid_fn or self.high_fid_fn
        hf_rep: dict[str, Any] | None = None
        oracle_called = False
        if invoke_oracle_on_escalate and hf_eval is not None:
            hf_rep = dict(hf_eval(candidate))
            oracle_called = True
            self._oracle_calls_used += 1
            if self.auto_calibrate_online and not hf_rep.get("error"):
                self.observe_pair(candidate, lf_report, hf_rep, candidate_id=cid, refit=True)

        eff_rep = dict(hf_rep) if hf_rep is not None else dict(lf_report)
        eff_rep["t1_oracle_replaced"] = False
        return FidelityRoutingDecision(
            candidate_id=cid,
            action="ESCALATE_TO_ORACLE",
            oracle_called=oracle_called,
            oracle_replaced=False,
            lf_passed=lf_passed,
            lf_min_margin=lf_margin,
            lf_primary_score=lf_score,
            predicted_margin_residual=round(pred_m, 6) if math.isfinite(pred_m) else 0.0,
            conformal_margin_upper_bound=round(upper_m, 6) if math.isfinite(upper_m) else 999.0,
            predicted_score_residual=round(pred_s, 6) if math.isfinite(pred_s) else 0.0,
            conformal_score_upper_bound=round(upper_s, 6) if math.isfinite(upper_s) else 999.0,
            out_of_envelope=out_of_env,
            effective_report=eff_rep,
            lf_report=dict(lf_report),
            hf_report=hf_rep,
            reason=reason,
        )

    def audit_replacement(
        self,
        decision: FidelityRoutingDecision,
        hf_report: Mapping[str, Any],
    ) -> bool:
        """Audit a safe-replacement decision against exact HF ground truth.

        Returns `True` iff the replacement agreed with exact HF feasibility;
        returns `False` and increments `false_replacements` on any disagreement!
        """
        if not decision.oracle_replaced:
            return True
        self._audited_replacements += 1
        hf_passed = bool(hf_report.get("passed", False))
        pred_passed = decision.action == "SAFE_ADMIT_LF"
        agreed = pred_passed == hf_passed
        if not agreed:
            self._false_replacements += 1
        return agreed

    def stats(self) -> FidelityRouterStats:
        safe_rate = (
            self._oracle_calls_saved / float(self._total_routed) if self._total_routed > 0 else 0.0
        )
        false_rate = (
            self._false_replacements / float(self._audited_replacements)
            if self._audited_replacements > 0
            else 0.0
        )
        return FidelityRouterStats(
            total_routed=self._total_routed,
            oracle_calls_used=self._oracle_calls_used,
            oracle_calls_saved=self._oracle_calls_saved,
            safe_rejections=self._safe_rejections,
            safe_admissions=self._safe_admissions,
            escalations=self._escalations,
            calibration_samples=len(self._samples),
            safe_replacement_rate=round(safe_rate, 4),
            audited_replacements=self._audited_replacements,
            false_replacements=self._false_replacements,
            false_replacement_rate=round(false_rate, 4),
        )

    def to_physics_envelope_rule(
        self,
        *,
        rule_id: str,
        domain_id: str,
        max_surrogate_discrepancy_rel: float = 0.15,
    ) -> PhysicsEnvelopeRule:
        """Export calibrated multi-fidelity conformal envelope as a `VerifierSnapshot` T1 rule."""
        cand_bounds = {
            k.removeprefix("cand."): bnd
            for k, bnd in self._feature_bounds.items()
            if k.startswith("cand.")
        }
        cand_means = {
            k.removeprefix("cand."): v
            for k, v in self._feature_means.items()
            if k.startswith("cand.")
        }
        cand_stds = {
            k.removeprefix("cand."): v
            for k, v in self._feature_stds.items()
            if k.startswith("cand.")
        }
        clean_weights = {
            k.removeprefix("cand.").removeprefix("desc.").removeprefix("met."): w
            for k, w in self._margin_weights.items()
            if not k.startswith("lf.")
        }
        return PhysicsEnvelopeRule(
            rule_id=rule_id,
            domain_id=domain_id,
            max_surrogate_discrepancy_rel=float(max_surrogate_discrepancy_rel),
            require_perturbed_feasibility=True,
            feature_bounds=cand_bounds,
            residual_bias=self._margin_bias,
            residual_weights=clean_weights,
            conformal_quantile=self._margin_q,
            conformal_alpha=self.conformal_alpha,
            calibration_sample_count=len(self._samples),
            feature_means=cand_means,
            feature_stds=cand_stds,
            max_z_radius=self.max_z_radius,
        )

    def export_residual_samples(self, domain_id: str) -> list[dict[str, Any]]:
        """Export observed paired LF/HF residuals in `VerifierEvolver` `physics_residuals` format."""
        out: list[dict[str, Any]] = []
        for s in self._samples:
            clean_feats = {
                k.removeprefix("cand.").removeprefix("desc.").removeprefix("met."): v
                for k, v in s.features.items()
                if not k.startswith("lf.")
            }
            if clean_feats:
                out.append(
                    {
                        "domain_id": domain_id,
                        "candidate_id": s.candidate_id,
                        "features": clean_feats,
                        "rel_discrepancy": s.rel_discrepancy,
                        "margin_residual": s.margin_residual,
                        "score_residual": s.score_residual,
                    }
                )
        return out
