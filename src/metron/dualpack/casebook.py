"""Casebook (病历本): the second-order memory of how Metron itself was changed (v4.2).

Every mechanism change is recorded against the recurring problem it targets, with its motivation, the sources it borrows
from (with evidence level), the sealed prediction(s) that will judge it, and its context. Outcomes are appended later as
separate records that point at the change; nothing is edited in place (a falsified change stays in the book, with the
rejected alternatives that looked reasonable and failed). Append-only JSONL, machine state: never hand-edited, never
pasted raw into a prompt; a future evolve/ layer queries it by problem.

Record kinds
  change   {id, kind, date, recurring_problem, symptom, change, motivation, sources[{ref, evidence}], expected{predictions,
            gain}, rejected_alternatives[{what, why, ref}], context{commit, prereg, files}, infra: bool}
  outcome  {id, kind, date, change_id, prediction, verdict, value, run, note}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

PROBLEMS = {
    "promotion_too_loose": "a provisional item is established without real held-out gain",
    "scope_collision": "one item's evidence pools tasks where its effect has opposite signs",
    "gate_not_isolated": "agent-written code runs with the gate's privileges",
    "verdict_too_coarse": "the verifier returns one failure key; margins and counterexamples are lost",
    "experience_to_skill_gap": "a single episode becomes a skill with no intermediate law/fact layer",
    "ruler_lags_agent": "the generator's measuring stick cannot record what the agent has found",
    "learning_signal_starved": "too few informative outcomes for paired evaluation to decide",
    "difficulty_axis_wrong": "the axis used to steer difficulty does not order solver success",
    "zpd_criterion_batch_level": "a batch success rate cannot distinguish per-task uncertainty from a mix of sure wins and losses",
    "calibration_writeoff": "a stochastic search failure was recorded as infeasibility",
    "unrealizable_intent": "the generator emitted intents its tools cannot realize",
    "static_library_no_transfer": "a fixed skill/tool library scores nothing on a new task family",
    "id_collision": "hand-written pack files collide with auto-allocated ids",
    "ontology_gap": "a valid task cannot be located because the commons vocabulary lacks its axis",
    "change_history_lost": "why past mechanism changes were made, and which plausible ones failed, is not machine-readable",
    "learned_what_physics_knows": "the solver spends episodes learning what a commons bound already decides",
    "skill_preempts_default": "a shown skill displaces a default attempt from a fixed budget and can turn a success into a failure",
    "precondition_conflates_quality": "a precondition test pools unproven items with proven ones, so item quality and applicability are confounded",
    "coverage_unmeasured": "what the solver's verified designs already decide is not measured, so skill effects and task placement cannot be referred to it",
    "single_family_law": "a regularity is established on one task family only",
    "stale_state": "state left by an earlier run leaks into a new run with the same identity",
    "ruler_lags_solver": "the solver extends the set of laws difficulty is anchored on, but the ruler does not move",
    "law_hidden_assumption": "a law that independent authors agree on fails in a corner none of their worlds contained",
    "adversary_exploits_numerics": "an attacker that can move the structure exploits the evaluator's numerical error instead of physics",
    "single_domain_architecture": "a mechanism is called architecture after holding in one physical domain only",
    "ipc_deadlock": "a sandboxed worker blocks on an undrained pipe and its calls silently time out",
    "skill_not_triggered": "an applicable skill contract failed to activate because its when predicate missed the task regime",
    "skill_ignored_or_late_falsified": "an activated skill lacked a crisp hypothesis or fast falsify_if exit probe, wasting oracle budget",
    "repeated_scratch_uncompiled": "the solver repeatedly rewrote isomorphic scratch helper code instead of calling a compiled deterministic tool",
    "physics_residual_gap": "local surrogate or search parameterization missed the T1 physics target margin",
    "taste_constraint_violation": "submitted candidates violated T2 scientist taste or manufacturability constraints",
    "multiobjective_preference_gap": "admitted candidates underperformed on T3 multi-objective preference ranking or budget efficiency",
}
EVIDENCE = ("A", "B", "C")
VERDICTS = ("pass", "falsified", "indeterminate", "not_met", "infra_ok", "infra_failed", "withdrawn")


def _req(rec: dict, keys: tuple[str, ...]) -> list[str]:
    return [f"missing {k}" for k in keys if k not in rec]


def validate(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    kind = rec.get("kind")
    if kind == "change":
        errs += _req(rec, ("id", "date", "recurring_problem", "symptom", "change", "motivation", "sources", "expected", "context"))
        if rec.get("recurring_problem") not in PROBLEMS:
            errs.append(f"unknown recurring_problem {rec.get('recurring_problem')!r}")
        for s in rec.get("sources", []):
            if s.get("evidence") not in EVIDENCE:
                errs.append(f"source {s.get('ref')!r} needs evidence A/B/C")
        if not rec.get("infra") and not rec.get("expected", {}).get("predictions"):
            errs.append("a non-infrastructure change must name the sealed prediction(s) that judge it")
    elif kind == "outcome":
        errs += _req(rec, ("id", "date", "change_id", "prediction", "verdict"))
        if rec.get("verdict") not in VERDICTS:
            errs.append(f"unknown verdict {rec.get('verdict')!r}")
    else:
        errs.append(f"unknown kind {kind!r}")
    return errs


class Casebook:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def append(self, rec: dict[str, Any]) -> dict[str, Any]:
        recs = self.records()
        rec = dict(rec)
        rec.setdefault("date", time.strftime("%Y-%m-%d"))
        rec.setdefault("id", f"cb-{len(recs) + 1:04d}")
        if rec["id"] in {r["id"] for r in recs}:
            raise ValueError(f"duplicate id {rec['id']}")
        if rec.get("kind") == "outcome" and rec.get("change_id") not in {r["id"] for r in recs if r["kind"] == "change"}:
            raise ValueError(f"outcome points at unknown change {rec.get('change_id')!r}")
        errs = validate(rec)
        if errs:
            raise ValueError("; ".join(errs))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def by_problem(self, problem: str) -> list[dict[str, Any]]:
        """Every change aimed at `problem`, each with its outcomes: what was tried, why, and what happened."""
        recs = self.records()
        outs = [r for r in recs if r["kind"] == "outcome"]
        return [dict(c, outcomes=[o for o in outs if o["change_id"] == c["id"]]) for c in recs
                if c["kind"] == "change" and c["recurring_problem"] == problem]

    def check(self) -> list[str]:
        errs, seen = [], set()
        for r in self.records():
            errs += [f"{r.get('id')}: {e}" for e in validate(r)]
            if r.get("id") in seen:
                errs.append(f"{r.get('id')}: duplicate")
            seen.add(r.get("id"))
            if r.get("kind") == "outcome" and r.get("change_id") not in seen:
                errs.append(f"{r.get('id')}: outcome before its change")
        return errs
