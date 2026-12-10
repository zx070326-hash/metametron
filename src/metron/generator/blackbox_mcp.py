"""Tamper-Proof Black-Box Physics Oracle MCP Server for Metron v5 & Generator v2 Calibration.

Runs strictly as a parent-controlled stdio MCP process:
  - Holds `verifier_source` strictly in memory (NEVER exposes `verify.py` or `witness_solution`).
  - Screens every candidate against deductive `red_line` cards (`--red-lines-json` / `.metron_red_lines.json`)
    BEFORE incrementing `calls_used` (`0` Oracle call cost on red-line block).
  - Enforces a hard `max_calls` oracle evaluation budget (`calls_used < max_calls`).
  - Appends every submitted candidate and exact isolated physics verdict to a
    parent-owned JSONL ledger strictly outside the evaluated agent's workspace.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

# Allow direct script invocation (`python .../blackbox_mcp.py`) without requiring PYTHONPATH
_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from metron.generator.coding_agent_probe import eval_rank_key  # noqa: E402
from metron.generator.verifier_audit import run_verifier_single  # noqa: E402
from metron.verifier.safe_expr import eval_safe_expression  # noqa: E402


def _unwrap_layers(candidate: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    for key in ("layers", "design", "elements"):
        raw = candidate.get(key)
        if isinstance(raw, list) and all(isinstance(e, Mapping) for e in raw):
            return [dict(e) for e in raw]
    return None


def _hf_limit(model_spec: Any) -> float:
    if isinstance(model_spec, (int, float)) and not isinstance(model_spec, bool):
        return float(model_spec)
    if isinstance(model_spec, Mapping):
        for k in ("eps_inf", "x_inf", "value"):
            v = model_spec.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return 1.0


def _infer_candidate_assumptions(
    candidate: Mapping[str, Any],
    env: Mapping[str, Any],
    domain_id: str,
) -> set[str]:
    assumptions: set[str] = set()
    for src in (env.get("assumptions"), env.get("premises"), candidate.get("assumptions")):
        if isinstance(src, (list, tuple, set)):
            assumptions.update(str(x) for x in src)

    theta = float(env.get("incidence_angle_deg", env.get("theta_deg", 0.0)) or 0.0)
    s2 = math.sin(math.radians(theta)) ** 2
    dom_low = domain_id.lower()
    is_acoustics = "acoust" in dom_low
    is_pde = ("pde" in dom_low or "thermal" in dom_low or "cloak" in dom_low)

    layers = _unwrap_layers(candidate)
    if is_pde and not layers:
        assumptions.update({"linear", "passive", "variational_elliptic"})
        if candidate.get("composite_backed") is not False:
            assumptions.add("bounded_constituents")
        if float(env.get("temp_k", candidate.get("temp_k", 300.0)) or 300.0) <= 300.0 + 1e-6:
            assumptions.add("isothermal_viscosity")
    if layers:
        assumptions.update({"linear", "time_invariant", "passive", "causal", "planar_layered"})
        has_mag = False
        hf_ok = True
        for e in layers:
            mat_name = str(e.get("material", "")).lower()
            mu_spec = e.get("mu")
            mu_nonunit = isinstance(mu_spec, Mapping) and (
                str(mu_spec.get("model", "const")) != "const"
                or abs(float(mu_spec.get("value", 1.0) or 1.0) - 1.0) > 1e-9
            )
            if (
                bool(e.get("magnetic"))
                or "ferrite" in mat_name
                or "mag" in mat_name
                or "mu_s" in e
                or mu_nonunit
                or abs(float(e.get("mu_r", 1.0) or 1.0) - 1.0) > 1e-9
            ):
                has_mag = True
            if is_acoustics:
                if ("rho" in e or "kappa" in e) and (_hf_limit(e.get("rho")) * _hf_limit(e.get("kappa")) < s2 - 1e-9):
                    hf_ok = False
            else:
                if ("eps" in e or "mu" in e) and (_hf_limit(e.get("eps")) * _hf_limit(e.get("mu")) < s2 - 1e-9):
                    hf_ok = False
        if not has_mag and not is_acoustics:
            assumptions.add("nonmagnetic")
        if hf_ok:
            assumptions.add("hf_layers_propagating" if is_acoustics else "hf_propagating")

    if abs(theta) < 1e-12:
        assumptions.add("normal_incidence")

    backing = env.get("backing")
    back_str = str(backing).lower() if (backing is not None and not isinstance(backing, Mapping)) else ""
    if is_acoustics or back_str in ("rigid", "rigid_backed"):
        assumptions.add("rigid_backed")
    elif not isinstance(backing, Mapping) and back_str in ("", "pec", "pec_backed") and env.get("pec_backed", True) is not False:
        assumptions.add("pec_backed")
    return assumptions


class BlackboxOracleState:
    """Stateful black-box physics oracle with 0-cost deductive `red_line` pre-gate and JSONL ledger."""

    def __init__(
        self,
        *,
        task: dict[str, Any],
        ledger_path: Path | str,
        max_calls: int = 10,
        verify_timeout_sec: float = 25.0,
        red_lines_path: Path | str | None = None,
        fidelity_router: Any | None = None,
        low_fidelity_py: Path | str | None = None,
        conformal_state_path: Path | str | None = None,
    ) -> None:
        self.task = dict(task)
        self.task_id = str(task["task_id"])
        self.verifier_source = str(task["verifier_source"])
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_calls = int(max_calls)
        self.verify_timeout_sec = float(verify_timeout_sec)
        self.red_lines_path = Path(red_lines_path) if red_lines_path is not None else None
        self.conformal_state_path = Path(conformal_state_path) if conformal_state_path is not None else None
        self._calibrator: Any | None = None
        if self.conformal_state_path is not None:
            from metron.actor.live_probes import PersistentConformalCalibrator

            self._calibrator = PersistentConformalCalibrator(self.conformal_state_path)

        if fidelity_router is not None:
            self.fidelity_router = fidelity_router
        elif low_fidelity_py is not None and Path(low_fidelity_py).is_file():
            from metron.verifier.fidelity_router import HarborFidelityRouter, load_low_fidelity_script_fn

            lf_fn = load_low_fidelity_script_fn(Path(low_fidelity_py), timeout_sec=min(15.0, float(verify_timeout_sec)))
            self.fidelity_router = (
                HarborFidelityRouter(low_fid_fn=lf_fn, allow_safe_admit=False, min_calibration_samples=3)
                if lf_fn is not None
                else None
            )
        else:
            self.fidelity_router = None

        if self.fidelity_router is not None and self._calibrator is not None:
            self._calibrator.hydrate_router(self.fidelity_router)

        self.calls_used: int = 0
        self.red_line_blocks: int = 0
        self.lf_calls_saved: int = 0
        self.best_passed: bool = False
        self.best_primary_score: float | None = None
        self.best_min_margin: float | None = None
        self.best_candidate: dict[str, Any] | None = None
        self.best_rank_key: Any = None
        self.first_pass_call: int | None = None

    def _append_ledger(self, entry: dict[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()

    def _check_red_lines(self, candidate: Mapping[str, Any]) -> dict[str, Any] | None:
        rl_path = self.red_lines_path if self.red_lines_path is not None else (Path.cwd() / ".metron_red_lines.json")
        if not rl_path.is_file():
            return None
        try:
            payload = json.loads(rl_path.read_text(encoding="utf-8"))
        except Exception:
            return None

        if isinstance(payload, list):
            rules = payload
            task_coords: Mapping[str, Any] = {}
            spec_map: Mapping[str, Any] = {}
            domain_id = str(self.task.get("subdomain") or self.task.get("domain_id") or "")
        elif isinstance(payload, Mapping):
            rules = list(payload.get("red_lines") or payload.get("rules") or ())
            tc = payload.get("task_coords") if isinstance(payload.get("task_coords"), Mapping) else payload.get("coords")
            task_coords = tc if isinstance(tc, Mapping) else {}
            spec_map = payload["spec"] if isinstance(payload.get("spec"), Mapping) else {}
            domain_id = str(payload.get("domain_id") or self.task.get("subdomain") or self.task.get("domain_id") or "")
        else:
            return None
        if not rules:
            return None

        env: dict[str, Any] = {}
        for sub in (self.task.get("metadata"), self.task.get("spec"), spec_map, task_coords):
            if isinstance(sub, Mapping):
                env.update(sub)
        if domain_id:
            env.setdefault("domain_id", domain_id)
        for k, v in candidate.items():
            env.setdefault(k, v)
        if layers := _unwrap_layers(candidate):
            env.setdefault("thickness", sum(float(e.get("d", 0.0) or 0.0) for e in layers))

        theta = float(env.get("incidence_angle_deg", env.get("theta_deg", 0.0)) or 0.0)
        env.setdefault("incidence_angle_deg", theta)
        env.setdefault("theta_deg", theta)
        env.setdefault("polarization", str(env.get("polarization", env.get("pol", "TE")) or "TE").upper())
        if "f_lo" in env and "f_hi" in env and float(env["f_lo"] or 0.0) > 0:
            env.setdefault("band_ratio", float(env["f_hi"]) / float(env["f_lo"]))
        eta_val = env.get("eta", env.get("eta_nonmag", env.get("bound_proximity")))
        if eta_val is not None:
            for k in ("eta", "eta_nonmag", "bound_proximity"):
                env.setdefault(k, eta_val)

        assumptions = _infer_candidate_assumptions(candidate, env, domain_id)
        for card in rules:
            if not isinstance(card, Mapping) or card.get("status", "active") != "active":
                continue
            req = {str(p) for p in (card.get("assumptions") or card.get("premises") or ())}
            if req and not (req <= assumptions):
                continue
            expr = str(card.get("predicate") or card.get("region") or card.get("when") or "").strip()
            try:
                violated = (
                    bool(eval_safe_expression(expr, env))
                    if expr
                    else (isinstance(eta_val, (int, float)) and float(eta_val) > 1.0 + 1e-9)
                )
            except Exception:
                violated = False
            if violated:
                lid = str(card.get("law_id") or card.get("id") or "red_line")
                bnd = str(card.get("bound") or expr or "eta > 1.0")
                reason = f"red_line_blocked:{lid}({bnd})"
                cx = card.get("counterexample") or {
                    "law_id": lid,
                    "bound": card.get("bound", "red_line"),
                    "region": expr or "eta > 1.0",
                    "assumptions": sorted(req),
                }
                self.red_line_blocks += 1
                rem = max(0, self.max_calls - self.calls_used)
                self._append_ledger(
                    {
                        "event": "red_line_blocked",
                        "ts": time.time(),
                        "calls_used": self.calls_used,
                        "reason": reason,
                        "counterexample": cx,
                        "candidate": dict(candidate),
                    }
                )
                return {
                    "ok": False,
                    "passed": False,
                    "blocked_by_red_line": True,
                    "calls_used": self.calls_used,
                    "calls_remaining": rem,
                    "remaining_calls": rem,
                    "violations": [reason],
                    "reasons": [reason],
                    "counterexample": cx,
                }
        return None

    def get_task_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "task_id": self.task_id,
            "title": self.task.get("title", ""),
            "subdomain": self.task.get("subdomain", ""),
            "problem_statement": self.task["problem_statement"],
            "candidate_schema": self.task["candidate_schema"],
            "max_oracle_calls": self.max_calls,
            "calls_remaining": max(0, self.max_calls - self.calls_used),
        }
        if self.task.get("track"):
            spec["track"] = str(self.task["track"])
        return spec

    def get_budget_status(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "max_oracle_calls": self.max_calls,
            "calls_used": self.calls_used,
            "calls_remaining": max(0, self.max_calls - self.calls_used),
            "red_line_blocks": self.red_line_blocks,
            "lf_calls_saved": self.lf_calls_saved,
            "best_passed": self.best_passed,
            "best_primary_score": self.best_primary_score,
            "best_min_margin": self.best_min_margin,
            "first_pass_call": self.first_pass_call,
        }

    def oracle_evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(candidate, dict):
            msg = "candidate must be a JSON object matching candidate_schema."
            rem = max(0, self.max_calls - self.calls_used)
            return {
                "error": "INVALID_CANDIDATE_TYPE",
                "message": msg,
                "passed": False,
                "calls_used": self.calls_used,
                "calls_remaining": rem,
                "remaining_calls": rem,
                "violations": [msg],
                "reasons": [msg],
            }

        if blocked := self._check_red_lines(candidate):
            return blocked

        pending_lf_rep: dict[str, Any] | None = None
        if self.fidelity_router is not None:
            lf_dec = self.fidelity_router.route(candidate, invoke_oracle_on_escalate=False)
            if lf_dec.oracle_replaced and lf_dec.action == "SAFE_REJECT_LF":
                self.lf_calls_saved += 1
                rem = max(0, self.max_calls - self.calls_used)
                self._append_ledger({"event": "lf_conformal_blocked", "ts": time.time(), "calls_used": self.calls_used, "reason": lf_dec.reason, "candidate": dict(candidate)})
                return {
                    "ok": False, "passed": False, "blocked_by_low_fidelity": True,
                    "calls_used": self.calls_used, "calls_remaining": rem, "remaining_calls": rem,
                    "min_margin": lf_dec.lf_min_margin, "primary_score": lf_dec.lf_primary_score,
                    "violations": [lf_dec.reason], "reasons": [lf_dec.reason],
                }
            pending_lf_rep = lf_dec.lf_report

        if self.calls_used >= self.max_calls:
            msg = f"Hard oracle call budget ({self.max_calls}) exhausted. Stop and summarize your best evaluated candidate."
            resp = {
                "error": "BUDGET_EXHAUSTED",
                "message": msg,
                "passed": False,
                "calls_used": self.calls_used,
                "calls_remaining": 0,
                "remaining_calls": 0,
                "best_passed": self.best_passed,
                "best_min_margin": self.best_min_margin,
                "violations": [msg],
                "reasons": [msg],
            }
            self._append_ledger({"event": "budget_rejected", "ts": time.time(), "response": resp})
            return resp

        t0 = time.perf_counter()
        self.calls_used += 1
        call_idx = self.calls_used
        res = run_verifier_single(
            self.verifier_source,
            candidate,
            timeout_sec=self.verify_timeout_sec,
            skip_ast_check=True,
        )
        dt = round(time.perf_counter() - t0, 4)
        rem = max(0, self.max_calls - call_idx)

        if not res.get("ok"):
            err = str(res.get("error", "verifier execution failed"))
            out = {
                "call_index": call_idx,
                "calls_used": self.calls_used,
                "calls_remaining": rem,
                "remaining_calls": rem,
                "passed": False,
                "error": err,
                "violations": [err],
                "reasons": [err],
                "eval_sec": dt,
            }
            self._append_ledger({"event": "eval", "call_index": call_idx, "ts": time.time(), "candidate": candidate, "result": out})
            return out

        rep = res.get("report") or {}
        if self.fidelity_router is not None and pending_lf_rep is not None and getattr(self.fidelity_router, "auto_calibrate_online", True):
            self.fidelity_router.observe_pair(candidate, pending_lf_rep, rep)
            if self._calibrator is not None:
                self._calibrator.record_pair(
                    pending_lf_rep,
                    rep,
                    domain_id=str(self.task.get("subdomain") or self.task.get("domain_id") or ""),
                    task_id=self.task_id,
                )
        passed = bool(rep.get("passed", False))
        primary = rep.get("primary_score")
        min_margin = rep.get("min_margin")

        rank_key = eval_rank_key(rep)
        if self.best_rank_key is None or rank_key > self.best_rank_key:
            self.best_rank_key = rank_key
            self.best_passed = passed
            self.best_primary_score = primary
            self.best_min_margin = min_margin
            self.best_candidate = candidate
        if passed and self.first_pass_call is None:
            self.first_pass_call = call_idx

        raw_reasons = rep.get("reasons") if rep.get("reasons") is not None else (rep.get("violations") or [])
        reasons = [str(r) for r in raw_reasons]
        public_eval = {
            "call_index": call_idx,
            "calls_used": self.calls_used,
            "calls_remaining": rem,
            "remaining_calls": rem,
            "passed": passed,
            "primary_score": primary,
            "min_margin": min_margin,
            "metrics": rep.get("metrics", {}),
            "margins": rep.get("margins", {}),
            "descriptors": rep.get("descriptors", {}),
            "violations": list(reasons),
            "reasons": list(reasons),
            "eval_sec": dt,
        }
        self._append_ledger(
            {
                "event": "eval",
                "call_index": call_idx,
                "ts": time.time(),
                "candidate": candidate,
                "result": public_eval,
            }
        )
        return public_eval


def build_blackbox_mcp(
    *,
    task: dict[str, Any],
    ledger_path: Path,
    max_calls: int,
    verify_timeout_sec: float = 25.0,
    red_lines_path: Path | str | None = None,
    low_fidelity_py: Path | str | None = None,
    conformal_state_path: Path | str | None = None,
) -> Any:
    """Create a configured `MCPServer` serving a single sealed open-world task."""
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("open_world_oracle")
    oracle_state = BlackboxOracleState(
        task=task,
        ledger_path=ledger_path,
        max_calls=max_calls,
        verify_timeout_sec=verify_timeout_sec,
        red_lines_path=red_lines_path,
        low_fidelity_py=low_fidelity_py,
        conformal_state_path=conformal_state_path,
    )
    mcp.oracle_state = oracle_state  # type: ignore[attr-defined]

    @mcp.tool()
    def get_task_spec() -> dict[str, Any]:
        """Return the problem statement, candidate JSON schema, and oracle call budget."""
        return oracle_state.get_task_spec()

    @mcp.tool()
    def get_budget_status() -> dict[str, Any]:
        """Return remaining oracle evaluation calls and best verified outcome so far."""
        return oracle_state.get_budget_status()

    @mcp.tool()
    def oracle_evaluate(candidate: dict[str, Any]) -> dict[str, Any]:
        """Evaluate ONE candidate JSON on the exact black-box physics oracle (after 0-cost red-line & LF gates)."""
        return oracle_state.oracle_evaluate(candidate)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Black-box physics oracle stdio MCP server")
    parser.add_argument("--task-json", required=True, help="Path to single sealed task JSON")
    parser.add_argument("--ledger", required=True, help="Path to parent-owned JSONL ledger")
    parser.add_argument("--max-calls", type=int, default=10, help="Hard oracle call budget")
    parser.add_argument("--verify-timeout-sec", type=float, default=60.0, help="Per-call verifier timeout (s)")
    parser.add_argument(
        "--red-lines-json",
        default=None,
        help="Optional path to .metron_red_lines.json (defaults to ./ .metron_red_lines.json if present)",
    )
    parser.add_argument(
        "--low-fidelity-py",
        default=None,
        help="Optional path to task environment/low_fidelity_baseline.py for Stage-2 conformal LF gate",
    )
    parser.add_argument(
        "--conformal-state-json",
        default=None,
        help="Optional path to persistent conformal (LF, HF) calibration JSON state",
    )
    args = parser.parse_args()

    default_rl = Path.cwd() / ".metron_red_lines.json"
    rl_path = Path(args.red_lines_json) if args.red_lines_json else (default_rl if default_rl.is_file() else None)

    task = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    mcp = build_blackbox_mcp(
        task=task,
        ledger_path=Path(args.ledger),
        max_calls=args.max_calls,
        verify_timeout_sec=float(args.verify_timeout_sec),
        red_lines_path=rl_path,
        low_fidelity_py=args.low_fidelity_py,
        conformal_state_path=args.conformal_state_json,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
