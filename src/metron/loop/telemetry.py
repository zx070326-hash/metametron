"""Direction 6: Unified Economic Telemetry Ledger, Ablation Matrix Runner & Zero-CDN HTML/SVG Dashboard (`metron.loop.telemetry`).

Provides:
  - Token/USD economic accounting (`MODEL_PRICE_PER_1M_USD`, `GenerationEconomics`, `compute_generation_economics`)
  - Append-only JSONL telemetry persistence (`EvolutionTelemetryLedger`, `aggregate_economics`)
  - Reproducible v5.2 ablation matrix runner (`AblationArmSpec`, `DEFAULT_V52_ABLATION_ARMS`, `run_ablation_matrix`)
  - Self-contained zero-CDN HTML + inline SVG dashboard exporter (`export_evolution_dashboard_html`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields as dataclass_fields, is_dataclass, replace
import html
import json
import math
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    from metron.kernel.archive import MetronArchive

# Default (input_usd_per_1m_tokens, output_usd_per_1m_tokens) pricing table.
MODEL_PRICE_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-6.2-sol": (3.00, 12.00),
    "gpt-5.4": (2.50, 10.00),
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5-mini": (0.25, 2.00),
    "o3": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
    "claude-sonnet": (3.00, 15.00),
    "claude-opus": (15.00, 75.00),
    "gemini-pro": (1.25, 5.00),
    "gemini-flash": (0.15, 0.60),
    "default": (2.50, 10.00),
}


def _resolve_model_price(model: str) -> tuple[float, float]:
    """Resolve `(input_usd_per_1m, output_usd_per_1m)` with exact, substring, and family fallback."""
    key = str(model or "default").strip()
    if key in MODEL_PRICE_PER_1M_USD:
        return MODEL_PRICE_PER_1M_USD[key]
    low = key.lower()
    if low in MODEL_PRICE_PER_1M_USD:
        return MODEL_PRICE_PER_1M_USD[low]
    for known, price in MODEL_PRICE_PER_1M_USD.items():
        if known != "default" and (low.startswith(known) or known in low):
            return price
    for fam, sub, target in (
        ("claude", "sonnet", "claude-sonnet"),
        ("claude", "opus", "claude-opus"),
        ("gemini", "flash", "gemini-flash"),
        ("gemini", "pro", "gemini-pro"),
    ):
        if fam in low and sub in low:
            return MODEL_PRICE_PER_1M_USD[target]
    return MODEL_PRICE_PER_1M_USD["default"]


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _efficiency_ratios(
    *,
    hf_oracle_calls: int,
    lf_calls_saved: int,
    red_line_blocks: int,
    short_circuited_tasks: int,
    witnesses_added: int,
    s_star_advances: int,
    claims_admitted: int,
    est_cost_usd: float,
) -> tuple[float, float, float]:
    saved = lf_calls_saved + red_line_blocks + short_circuited_tasks
    gain = witnesses_added + s_star_advances + claims_admitted
    return (
        saved / max(1, hf_oracle_calls + saved),
        gain / max(1, hf_oracle_calls),
        gain / max(1e-6, est_cost_usd),
    )


@dataclass(frozen=True)
class GenerationEconomics:
    """Normalized per-generation economic and epistemic telemetry record."""

    generation_index: int
    domain_id: str
    hf_oracle_calls: int
    lf_calls_saved: int
    red_line_blocks: int
    short_circuited_tasks: int
    total_tasks: int
    passed_tasks: int
    wall_sec: float
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    s_star_advances: int
    witnesses_added: int
    claims_admitted: int
    branch_outcome: str
    active_trunk_branch: str
    incubating_count: int
    sleep_triggered: bool
    signal_route_verdict: str
    oracle_savings_ratio: float
    frontier_gain_per_hf_call: float
    frontier_gain_per_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenerationEconomics:
        hf = int(data.get("hf_oracle_calls", 0) or 0)
        lf = int(data.get("lf_calls_saved", 0) or 0)
        rl = int(data.get("red_line_blocks", 0) or 0)
        sc = int(data.get("short_circuited_tasks", 0) or 0)
        wit = int(data.get("witnesses_added", 0) or 0)
        s_star = int(data.get("s_star_advances", 0) or 0)
        claims = int(data.get("claims_admitted", 0) or 0)
        cost = float(data.get("est_cost_usd", 0.0) or 0.0)
        d_sav, d_hf, d_usd = _efficiency_ratios(
            hf_oracle_calls=hf, lf_calls_saved=lf, red_line_blocks=rl, short_circuited_tasks=sc,
            witnesses_added=wit, s_star_advances=s_star, claims_admitted=claims, est_cost_usd=cost,
        )
        return cls(
            generation_index=int(data.get("generation_index", 0) or 0),
            domain_id=str(data.get("domain_id", "")),
            hf_oracle_calls=hf,
            lf_calls_saved=lf,
            red_line_blocks=rl,
            short_circuited_tasks=sc,
            total_tasks=int(data.get("total_tasks", 0) or 0),
            passed_tasks=int(data.get("passed_tasks", 0) or 0),
            wall_sec=float(data.get("wall_sec", 0.0) or 0.0),
            est_input_tokens=int(data.get("est_input_tokens", 0) or 0),
            est_output_tokens=int(data.get("est_output_tokens", 0) or 0),
            est_cost_usd=cost,
            s_star_advances=s_star,
            witnesses_added=wit,
            claims_admitted=claims,
            branch_outcome=str(data.get("branch_outcome", "SKIPPED")),
            active_trunk_branch=str(data.get("active_trunk_branch", "base_v0")),
            incubating_count=int(data.get("incubating_count", 0) or 0),
            sleep_triggered=bool(data.get("sleep_triggered", False)),
            signal_route_verdict=str(data.get("signal_route_verdict", "ADMITTED")),
            oracle_savings_ratio=float(data["oracle_savings_ratio"]) if data.get("oracle_savings_ratio") is not None else d_sav,
            frontier_gain_per_hf_call=float(data["frontier_gain_per_hf_call"]) if data.get("frontier_gain_per_hf_call") is not None else d_hf,
            frontier_gain_per_usd=float(data["frontier_gain_per_usd"]) if data.get("frontier_gain_per_usd") is not None else d_usd,
        )


def _count_admitted_claims(raw_claims: Any) -> int:
    if raw_claims is None:
        return 0
    if isinstance(raw_claims, (int, float)) and not isinstance(raw_claims, bool):
        return max(0, int(raw_claims))
    count = 0
    for item in raw_claims:
        if isinstance(item, Mapping):
            if item.get("verdict") is not None:
                count += int(str(item["verdict"]).strip().lower() == "admitted")
            elif "admitted" in item:
                count += int(bool(item["admitted"]))
            else:
                count += 1
        else:
            count += 1
    return count


def compute_generation_economics(
    rec: Any,
    *,
    domain_id: str,
    model: str = "default",
    wall_sec: float = 0.0,
    passed_tasks: int | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> GenerationEconomics:
    """Extract economic & frontier-efficiency telemetry from a `GenerationRecord` or mapping."""
    gen_idx = int(_get(rec, "generation_index", 0) or 0)
    hf_calls = max(0, int(_get(rec, "total_oracle_calls", _get(rec, "hf_oracle_calls", 0)) or 0))
    lf_saved = max(0, int(_get(rec, "lf_calls_saved", 0) or 0))
    rl_blocks = max(0, int(_get(rec, "red_line_blocked_count", _get(rec, "red_line_blocks", 0)) or 0))

    short_ids = _get(rec, "short_circuited_task_ids", None)
    short_count = len(short_ids) if short_ids is not None else max(0, int(_get(rec, "short_circuited_tasks", 0) or 0))

    task_ids = _get(rec, "task_ids", None)
    total_tasks = len(task_ids) if task_ids is not None else max(0, int(_get(rec, "total_tasks", 0) or 0))

    witnesses = max(0, int(_get(rec, "substrate_witnesses_added", _get(rec, "witnesses_added", 0)) or 0))
    raw_s_star = _get(rec, "substrate_s_star_updates", None)
    s_star = len(raw_s_star) if raw_s_star is not None else max(0, int(_get(rec, "s_star_advances", 0) or 0))
    raw_claims = _get(rec, "substrate_claims_heard", None)
    claims = _count_admitted_claims(raw_claims) if raw_claims is not None else max(0, int(_get(rec, "claims_admitted", 0) or 0))

    branch_outcome = str(_get(rec, "branch_outcome", "SKIPPED") or "SKIPPED")
    active_trunk = str(_get(rec, "active_trunk_branch", "base_v0") or "base_v0")
    raw_inc = _get(rec, "incubating_branches", None)
    inc_count = len(raw_inc) if raw_inc is not None else max(0, int(_get(rec, "incubating_count", 0) or 0))

    sleep_rep = _get(rec, "sleep_governance_report", None)
    sleep_triggered = bool(sleep_rep.get("triggered", False)) if isinstance(sleep_rep, Mapping) else bool(_get(rec, "sleep_triggered", False))
    signal_verdict = str(_get(rec, "signal_route_verdict", "ADMITTED") or "ADMITTED")

    if passed_tasks is not None:
        eff_passed = max(0, int(passed_tasks))
    elif (rec_passed := _get(rec, "passed_tasks", None)) is not None:
        eff_passed = max(0, int(rec_passed))
    elif total_tasks > 0:
        est_pass = short_count + witnesses
        eff_passed = min(total_tasks, est_pass if est_pass > 0 else (1 if branch_outcome == "PROMOTED_ACTIVE" else 0))
    else:
        eff_passed = 0

    eff_wall = max(0.0, float(wall_sec if wall_sec else (_get(rec, "wall_sec", 0.0) or 0.0)))
    in_price, out_price = _resolve_model_price(model)

    explicit_in, explicit_out = max(0, int(input_tokens or 0)), max(0, int(output_tokens or 0))
    if explicit_in == 0 and explicit_out == 0:
        explicit_in = max(0, int(_get(rec, "est_input_tokens", _get(rec, "input_tokens", 0)) or 0))
        explicit_out = max(0, int(_get(rec, "est_output_tokens", _get(rec, "output_tokens", 0)) or 0))

    if explicit_in > 0 or explicit_out > 0:
        est_in, est_out = explicit_in, explicit_out
        est_cost = round((est_in * in_price + est_out * out_price) / 1_000_000.0, 8)
    elif eff_wall <= 0.0:
        est_in, est_out = 0, 0
        est_cost = round(max(0.0, float(_get(rec, "est_cost_usd", 0.0) or 0.0)), 8)
    else:
        effort = hf_calls + (2 if _get(rec, "outer_proposal", None) is not None else 0) + int(sleep_triggered)
        est_in = int(effort * 2000 + round(eff_wall * 100.0)) if effort > 0 else int(round(eff_wall * 200.0))
        est_out = int(effort * 500 + round(eff_wall * 30.0)) if effort > 0 else int(round(eff_wall * 50.0))
        est_cost = round((est_in * in_price + est_out * out_price) / 1_000_000.0, 8)

    sav_ratio, gain_per_hf, gain_per_usd = _efficiency_ratios(
        hf_oracle_calls=hf_calls, lf_calls_saved=lf_saved, red_line_blocks=rl_blocks,
        short_circuited_tasks=short_count, witnesses_added=witnesses, s_star_advances=s_star,
        claims_admitted=claims, est_cost_usd=est_cost,
    )
    return GenerationEconomics(
        generation_index=gen_idx, domain_id=str(domain_id), hf_oracle_calls=hf_calls,
        lf_calls_saved=lf_saved, red_line_blocks=rl_blocks, short_circuited_tasks=short_count,
        total_tasks=total_tasks, passed_tasks=eff_passed, wall_sec=round(eff_wall, 4),
        est_input_tokens=est_in, est_output_tokens=est_out, est_cost_usd=est_cost,
        s_star_advances=s_star, witnesses_added=witnesses, claims_admitted=claims,
        branch_outcome=branch_outcome, active_trunk_branch=active_trunk, incubating_count=inc_count,
        sleep_triggered=sleep_triggered, signal_route_verdict=signal_verdict,
        oracle_savings_ratio=sav_ratio, frontier_gain_per_hf_call=gain_per_hf,
        frontier_gain_per_usd=gain_per_usd,
    )


def aggregate_economics(economics: Sequence[GenerationEconomics]) -> dict[str, Any]:
    """Aggregate economic and frontier-gain totals across a sequence of generations."""
    rows = [e if isinstance(e, GenerationEconomics) else GenerationEconomics.from_dict(e) for e in economics]
    total_hf = sum(r.hf_oracle_calls for r in rows)
    total_lf = sum(r.lf_calls_saved for r in rows)
    total_rl = sum(r.red_line_blocks for r in rows)
    total_sc = sum(r.short_circuited_tasks for r in rows)
    total_saved = total_lf + total_rl + total_sc
    total_s_star = sum(r.s_star_advances for r in rows)
    total_wit = sum(r.witnesses_added for r in rows)
    total_claims = sum(r.claims_admitted for r in rows)
    total_gain = total_wit + total_s_star + total_claims
    total_cost = round(sum(r.est_cost_usd for r in rows), 8)
    total_tasks = sum(r.total_tasks for r in rows)
    total_passed = sum(r.passed_tasks for r in rows)

    gen_counts: dict[int, list[int]] = {}
    for r in rows:
        b = gen_counts.setdefault(r.generation_index, [0, 0])
        b[0] += r.passed_tasks
        b[1] += r.total_tasks

    return {
        "generations": len(rows),
        "total_hf_calls": total_hf,
        "total_lf_saved": total_lf,
        "total_red_line_blocks": total_rl,
        "total_short_circuited": total_sc,
        "total_oracle_saved": total_saved,
        "overall_oracle_savings_ratio": total_saved / max(1, total_hf + total_saved),
        "total_s_star_advances": total_s_star,
        "total_witnesses": total_wit,
        "total_claims_admitted": total_claims,
        "total_frontier_gain": total_gain,
        "frontier_gain_per_hf_call": total_gain / max(1, total_hf),
        "total_cost_usd": total_cost,
        "frontier_gain_per_usd": total_gain / max(1e-6, total_cost),
        "total_tasks": total_tasks,
        "total_passed_tasks": total_passed,
        "overall_pass_rate": round(total_passed / total_tasks, 6) if total_tasks > 0 else 0.0,
        "total_wall_sec": round(sum(r.wall_sec for r in rows), 4),
        "sleep_triggers": sum(1 for r in rows if r.sleep_triggered),
        "pass_rate_by_gen": {g: round(p / t, 6) if t > 0 else 0.0 for g, (p, t) in sorted(gen_counts.items())},
    }


class EvolutionTelemetryLedger:
    """Append-only JSONL ledger storing per-generation `GenerationEconomics` records."""

    def __init__(
        self,
        archive_or_path: MetronArchive | str | Path | None = None,
        *,
        path: str | Path | None = None,
    ) -> None:
        if path is not None:
            resolved = Path(path).resolve()
        elif archive_or_path is None:
            raise ValueError("EvolutionTelemetryLedger requires an archive or a ledger path.")
        elif not isinstance(archive_or_path, (str, Path)) and hasattr(archive_or_path, "root"):
            resolved = Path(archive_or_path.root).resolve() / "telemetry.jsonl"
        else:
            p = Path(archive_or_path).resolve()
            resolved = (p / "telemetry.jsonl") if (p.exists() and p.is_dir()) else p
        self.path: Path = resolved
        self._lock = threading.Lock()

    def append(self, econ: GenerationEconomics) -> None:
        """Append one `GenerationEconomics` record atomically to the JSONL ledger."""
        payload = econ.to_dict() if isinstance(econ, GenerationEconomics) else GenerationEconomics.from_dict(econ).to_dict()
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                fh.flush()

    def load(self) -> list[GenerationEconomics]:
        """Load all persisted `GenerationEconomics` records in append order."""
        if not self.path.is_file():
            return []
        return [
            GenerationEconomics.from_dict(json.loads(line))
            for raw in self.path.read_text(encoding="utf-8").splitlines()
            if (line := raw.strip())
        ]

    def aggregate_summary(self) -> dict[str, Any]:
        """Return aggregated economic and frontier-efficiency totals across all stored generations."""
        return aggregate_economics(self.load())


@dataclass(frozen=True)
class AblationArmSpec:
    """Declarative specification for one reproducible Metron v5.2 ablation arm."""

    arm_id: str
    description: str
    config_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"arm_id": self.arm_id, "description": self.description, "config_overrides": dict(self.config_overrides)}

    def apply_to_config(self, base_config: Any) -> Any:
        """Return a copy of `GenerationConfig` (or mapping) with `config_overrides` applied."""
        if isinstance(base_config, Mapping):
            return {**dict(base_config), **self.config_overrides}
        if is_dataclass(base_config):
            valid = {f.name for f in dataclass_fields(base_config)}
            return replace(base_config, **{k: v for k, v in self.config_overrides.items() if k in valid})
        raise TypeError(f"Unsupported base_config type: {type(base_config)!r}")


DEFAULT_V52_ABLATION_ARMS: tuple[AblationArmSpec, ...] = (
    AblationArmSpec(
        arm_id="Full_v52",
        description="Full Metron v5.2: multi-niche QD proposals, conformal LF cascade, and sleep consolidation enabled.",
        config_overrides={"max_outer_proposals_per_gen": 2, "enable_lf_cascade": True, "enable_sleep": True},
    ),
    AblationArmSpec(
        arm_id="Abl_NoLFCascade",
        description="Ablation disabling Stage-2 conformal low-fidelity surrogate cascade (`enable_lf_cascade=False`).",
        config_overrides={"max_outer_proposals_per_gen": 2, "enable_lf_cascade": False, "enable_sleep": True},
    ),
    AblationArmSpec(
        arm_id="Abl_NoMultiNicheQD",
        description="Ablation disabling multi-niche QD breadth (`max_outer_proposals_per_gen=1`, `max_incubating=1`).",
        config_overrides={"max_outer_proposals_per_gen": 1, "max_incubating": 1, "enable_lf_cascade": True, "enable_sleep": True},
    ),
    AblationArmSpec(
        arm_id="Abl_NoSleep",
        description="Ablation disabling offline sleep consolidation & skill/anchor compaction (`enable_sleep=False`).",
        config_overrides={"max_outer_proposals_per_gen": 2, "enable_lf_cascade": True, "enable_sleep": False},
    ),
)


def run_ablation_matrix(
    arms: Sequence[AblationArmSpec],
    run_arm_fn: Callable[[AblationArmSpec], tuple[Sequence[Any], Sequence[GenerationEconomics]]],
) -> dict[str, Any]:
    """Execute each ablation arm via `run_arm_fn` and compute deltas relative to `Full_v52`."""
    raw_entries: dict[str, dict[str, Any]] = {}
    arm_order: list[str] = []

    for arm in arms:
        records, economics = run_arm_fn(arm)
        econ_list = [e if isinstance(e, GenerationEconomics) else GenerationEconomics.from_dict(e) for e in economics]
        arm_order.append(arm.arm_id)
        raw_entries[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "description": arm.description,
            "config_overrides": dict(arm.config_overrides),
            "generations": len(econ_list),
            "record_count": len(list(records)),
            "summary": aggregate_economics(econ_list),
            "economics": [e.to_dict() for e in econ_list],
        }

    if not arm_order:
        return {"baseline_arm_id": None, "arm_order": [], "arms": {}, "deltas_vs_baseline": {}}

    baseline_id = "Full_v52" if "Full_v52" in raw_entries else arm_order[0]
    base_sum = raw_entries[baseline_id]["summary"]
    deltas_vs_baseline: dict[str, dict[str, Any]] = {}
    arms_out: dict[str, dict[str, Any]] = {}

    for aid in arm_order:
        entry = raw_entries[aid]
        s = entry["summary"]
        dmap: dict[str, Any] = {
            "hf_calls_delta": int(s["total_hf_calls"]) - int(base_sum["total_hf_calls"]),
            "lf_saved_delta": int(s["total_lf_saved"]) - int(base_sum["total_lf_saved"]),
            "oracle_savings_delta": round(float(s["overall_oracle_savings_ratio"]) - float(base_sum["overall_oracle_savings_ratio"]), 6),
            "witnesses_delta": int(s["total_witnesses"]) - int(base_sum["total_witnesses"]),
            "s_star_delta": int(s["total_s_star_advances"]) - int(base_sum["total_s_star_advances"]),
            "claims_delta": int(s["total_claims_admitted"]) - int(base_sum["total_claims_admitted"]),
            "frontier_gain_delta": int(s["total_frontier_gain"]) - int(base_sum["total_frontier_gain"]),
            "cost_usd_delta": round(float(s["total_cost_usd"]) - float(base_sum["total_cost_usd"]), 8),
        }
        deltas_vs_baseline[aid] = dmap
        arms_out[aid] = {
            **entry,
            "deltas": dict(dmap),
            "hf_calls_delta": dmap["hf_calls_delta"],
            "lf_saved_delta": dmap["lf_saved_delta"],
            "oracle_savings_delta": dmap["oracle_savings_delta"],
            "witnesses_delta": dmap["witnesses_delta"],
            "s_star_delta": dmap["s_star_delta"],
        }

    return {"baseline_arm_id": baseline_id, "arm_order": arm_order, "arms": arms_out, "deltas_vs_baseline": deltas_vs_baseline}


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _nice_ceiling(max_val: float) -> float:
    if max_val <= 0:
        return 4.0
    base = 10.0 ** math.floor(math.log10(max_val))
    frac = max_val / base
    for step in (1.0, 2.0, 4.0, 5.0, 8.0, 10.0):
        if frac <= step:
            return step * base
    return 10.0 * base


def _svg_grid_and_axes(width: int, height: int, pad_l: int, pad_r: int, pad_t: int, pad_b: int, y_max: float) -> tuple[str, str]:
    plot_h = height - pad_t - pad_b
    grid = "".join(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h - plot_h * i / 4.0:.1f}" x2="{width - pad_r}" '
        f'y2="{pad_t + plot_h - plot_h * i / 4.0:.1f}" stroke="#1e293b" stroke-width="1"/>'
        f'<text x="{pad_l - 8}" y="{pad_t + plot_h - plot_h * i / 4.0 + 4:.1f}" text-anchor="end" '
        f'fill="#94a3b8" font-size="10">{_esc(f"{int(round(y_max * i / 4.0))}" if y_max >= 4 else f"{y_max * i / 4.0:.1f}")}</text>'
        for i in range(5)
    )
    axes = (
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.2"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.2"/>'
    )
    return grid, axes


def _render_oracle_stacked_bar_svg(rows: Sequence[GenerationEconomics]) -> str:
    w, h, pad_l, pad_r, pad_t, pad_b = 640, 270, 52, 20, 40, 42
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
    legend = (
        '<g font-size="11" fill="#cbd5e1">'
        '<rect x="52" y="10" width="11" height="11" rx="2" fill="#38bdf8"/><text x="68" y="19">HF Calls</text>'
        '<rect x="140" y="10" width="11" height="11" rx="2" fill="#10b981"/><text x="156" y="19">LF Saved</text>'
        '<rect x="232" y="10" width="11" height="11" rx="2" fill="#f59e0b"/><text x="248" y="19">Red-Line Blocked</text></g>'
    )
    if not rows:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Oracle Calls vs Savings Stacked Bar Chart">'
            f'{legend}<text x="{w // 2}" y="{h // 2}" text-anchor="middle" fill="#94a3b8" font-size="13">No generations recorded yet</text></svg>'
        )

    y_max = _nice_ceiling(float(max((r.hf_oracle_calls + r.lf_calls_saved + r.red_line_blocks for r in rows), default=0)))
    grid, axes = _svg_grid_and_axes(w, h, pad_l, pad_r, pad_t, pad_b, y_max)
    n = len(rows)
    slot_w = plot_w / max(1, n)
    bar_w = max(8.0, min(46.0, slot_w * 0.62))
    stride = max(1, (n + 11) // 12)
    bars: list[str] = []

    for idx, r in enumerate(rows):
        cx = pad_l + slot_w * (idx + 0.5)
        x, cy = cx - bar_w / 2.0, pad_t + plot_h
        for seg_name, seg_val, color in (
            ("HF Calls", r.hf_oracle_calls, "#38bdf8"),
            ("LF Saved", r.lf_calls_saved, "#10b981"),
            ("Red-Line Blocked", r.red_line_blocks, "#f59e0b"),
        ):
            if seg_val <= 0:
                continue
            seg_h = (seg_val / y_max) * plot_h
            y0 = cy - seg_h
            tip = _esc(f"G{r.generation_index} | {seg_name}: {seg_val} (U(W) Saved: {r.short_circuited_tasks})")
            bars.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" height="{max(1.0, seg_h):.1f}" rx="2" fill="{color}"><title>{tip}</title></rect>')
            cy = y0
        tot = r.hf_oracle_calls + r.lf_calls_saved + r.red_line_blocks
        if tot > 0:
            bars.append(f'<text x="{cx:.1f}" y="{max(pad_t + 10, cy - 4):.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10" font-weight="600">{tot}</text>')
        if idx % stride == 0 or idx == n - 1:
            bars.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">G{r.generation_index}</text>')

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" '
        f'aria-label="Stacked bar chart of HF Calls vs LF Saved vs Red-Line Blocked per generation">'
        f"{legend}{grid}{''.join(bars)}{axes}</svg>"
    )


def _render_frontier_trend_svg(rows: Sequence[GenerationEconomics]) -> str:
    w, h, pad_l, pad_r, pad_t, pad_b = 640, 270, 52, 24, 42, 42
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
    legend = (
        '<g font-size="11" fill="#cbd5e1">'
        '<line x1="52" y1="15" x2="68" y2="15" stroke="#a78bfa" stroke-width="2.5"/><circle cx="60" cy="15" r="3" fill="#a78bfa"/>'
        '<text x="74" y="19">Cumulative Witnesses + s*</text>'
        '<line x1="252" y1="15" x2="268" y2="15" stroke="#10b981" stroke-width="2" stroke-dasharray="4 3"/>'
        '<text x="274" y="19">Cumulative s*</text>'
        '<polygon points="378,10 383,15 378,20 373,15" fill="#f59e0b"/><text x="389" y="19">Active Trunk Transition</text></g>'
    )
    if not rows:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cumulative Witnesses and s* Trend Chart">'
            f'{legend}<text x="{w // 2}" y="{h // 2}" text-anchor="middle" fill="#94a3b8" font-size="13">No generations recorded yet</text></svg>'
        )

    cum_ws: list[int] = []
    cum_s: list[int] = []
    acc_ws = acc_s = 0
    for r in rows:
        acc_ws += r.witnesses_added + r.s_star_advances
        acc_s += r.s_star_advances
        cum_ws.append(acc_ws)
        cum_s.append(acc_s)

    y_max = _nice_ceiling(float(max(cum_ws, default=0)))
    grid, axes = _svg_grid_and_axes(w, h, pad_l, pad_r, pad_t, pad_b, y_max)
    n = len(rows)
    xs = [(pad_l + plot_w / 2.0) if n == 1 else (pad_l + plot_w * i / (n - 1)) for i in range(n)]
    ys_ws = [pad_t + plot_h - (v / y_max) * plot_h for v in cum_ws]
    ys_s = [pad_t + plot_h - (v / y_max) * plot_h for v in cum_s]

    lines: list[str] = []
    if n >= 2:
        pts_ws = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_ws))
        pts_s = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_s))
        area = f"{xs[0]:.1f},{pad_t + plot_h:.1f} {pts_ws} {xs[-1]:.1f},{pad_t + plot_h:.1f}"
        lines.append(f'<polygon points="{area}" fill="#a78bfa" fill-opacity="0.14"/>')
        lines.append(f'<polyline points="{pts_s}" fill="none" stroke="#10b981" stroke-width="2" stroke-dasharray="5 3"/>')
        lines.append(f'<polyline points="{pts_ws}" fill="none" stroke="#a78bfa" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')

    stride = max(1, (n + 11) // 12)
    marks: list[str] = []
    prev_trunk: str | None = None
    for idx, r in enumerate(rows):
        x, y_ws, y_s = xs[idx], ys_ws[idx], ys_s[idx]
        changed = (prev_trunk is not None and r.active_trunk_branch != prev_trunk) or (prev_trunk is None and r.branch_outcome == "PROMOTED_ACTIVE")
        prev_trunk = r.active_trunk_branch
        if changed:
            short_b = r.active_trunk_branch if len(r.active_trunk_branch) <= 16 else r.active_trunk_branch[:14] + ".."
            tip = _esc(f"G{r.generation_index} Active Trunk -> {r.active_trunk_branch} ({r.branch_outcome})")
            anchor = "end" if x > w - 110 else ("start" if x < pad_l + 60 else "middle")
            marks.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="3 3" stroke-opacity="0.75"/>')
            marks.append(f'<polygon points="{x:.1f},{y_ws - 6:.1f} {x + 6:.1f},{y_ws:.1f} {x:.1f},{y_ws + 6:.1f} {x - 6:.1f},{y_ws:.1f}" fill="#f59e0b" stroke="#0f172a" stroke-width="1.2"><title>{tip}</title></polygon>')
            marks.append(f'<text x="{x:.1f}" y="{pad_t - 6:.1f}" text-anchor="{anchor}" fill="#fbbf24" font-size="9.5" font-weight="600"><title>{tip}</title>{_esc(short_b)}</text>')
        else:
            tip = _esc(f"G{r.generation_index} | Cum(W+s*)={cum_ws[idx]} (W+{r.witnesses_added}, s*+{r.s_star_advances}) | Trunk={r.active_trunk_branch}")
            marks.append(f'<circle cx="{x:.1f}" cy="{y_ws:.1f}" r="4" fill="#a78bfa" stroke="#0f172a" stroke-width="1.3"><title>{tip}</title></circle>')
        marks.append(f'<circle cx="{x:.1f}" cy="{y_s:.1f}" r="2.6" fill="#10b981"><title>{_esc(f"G{r.generation_index} | Cum s*={cum_s[idx]}")}</title></circle>')
        if idx % stride == 0 or idx == n - 1:
            marks.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">G{r.generation_index}</text>')

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" '
        f'aria-label="Trend line of cumulative Witnesses plus s* Advances and Active Trunk transitions">'
        f"{legend}{grid}{''.join(lines)}{''.join(marks)}{axes}</svg>"
    )


def _outcome_cls(outcome: str) -> str:
    up = str(outcome).upper()
    return "badge-ok" if "PROMOTED" in up else ("badge-warn" if "INCUBAT" in up else ("badge-bad" if "REJECT" in up else "badge-muted"))


def _fmt_delta(val: int | float, *, pct: bool = False, invert_good: bool = False) -> str:
    if pct:
        pp = float(val) * 100.0
        return '<span class="delta-flat">0.0%</span>' if abs(pp) < 1e-6 else f'<span class="{"delta-good" if pp > 0 else "delta-bad"}">{pp:+.1f}pp</span>'
    iv = int(val)
    if iv == 0:
        return '<span class="delta-flat">0</span>'
    good = (iv < 0) if invert_good else (iv > 0)
    return f'<span class="{"delta-good" if good else "delta-bad"}">{iv:+d}</span>'


def _render_ablation_section(ablation_report: Mapping[str, Any] | None) -> str:
    if not ablation_report or not isinstance(ablation_report.get("arms"), Mapping) or not ablation_report["arms"]:
        return ""
    arms_map = ablation_report["arms"]
    base_id = str(ablation_report.get("baseline_arm_id") or "Full_v52")
    d_root = ablation_report.get("deltas_vs_baseline") if isinstance(ablation_report.get("deltas_vs_baseline"), Mapping) else {}

    rows: list[str] = []
    for aid in list(ablation_report.get("arm_order") or arms_map.keys()):
        entry = arms_map.get(aid)
        if not isinstance(entry, Mapping):
            continue
        s = entry["summary"] if isinstance(entry.get("summary"), Mapping) else entry
        d = entry["deltas"] if isinstance(entry.get("deltas"), Mapping) else (d_root[aid] if isinstance(d_root.get(aid), Mapping) else entry)
        badge = ' <span class="badge badge-info">BASELINE</span>' if str(aid) == base_id else ""
        rows.append(
            f"<tr><td><code>{_esc(aid)}</code>{badge}</td>"
            f'<td class="desc-col">{_esc(entry.get("description", ""))}</td>'
            f'<td class="num">{int(s.get("total_hf_calls", 0) or 0)} ({_fmt_delta(int(d.get("hf_calls_delta", 0) or 0), invert_good=True)})</td>'
            f'<td class="num">{int(s.get("total_lf_saved", 0) or 0)} ({_fmt_delta(int(d.get("lf_saved_delta", 0) or 0))})</td>'
            f'<td class="num">{int(s.get("total_red_line_blocks", 0) or 0)}</td>'
            f'<td class="num">{float(s.get("overall_oracle_savings_ratio", 0.0) or 0.0) * 100.0:.1f}% ({_fmt_delta(float(d.get("oracle_savings_delta", 0.0) or 0.0), pct=True)})</td>'
            f'<td class="num">{int(s.get("total_witnesses", 0) or 0)} ({_fmt_delta(int(d.get("witnesses_delta", 0) or 0))})</td>'
            f'<td class="num">{int(s.get("total_s_star_advances", 0) or 0)} ({_fmt_delta(int(d.get("s_star_delta", 0) or 0))})</td>'
            f'<td class="num">{int(s.get("total_claims_admitted", 0) or 0)}</td>'
            f'<td class="num">{float(s.get("frontier_gain_per_hf_call", 0.0) or 0.0):.3f}</td>'
            f'<td class="num">${float(s.get("total_cost_usd", 0.0) or 0.0):.4f}</td></tr>'
        )
    return (
        '<section class="panel"><div class="panel-head"><h2>Ablation Comparison</h2>'
        f'<span class="sub">Deltas relative to <code>{_esc(base_id)}</code></span></div>'
        '<div class="table-wrap"><table><thead><tr>'
        '<th>Arm ID</th><th>Description</th><th class="num">HF Calls (&Delta;)</th>'
        '<th class="num">LF Saved (&Delta;)</th><th class="num">Red-Line</th>'
        '<th class="num">Oracle Savings % (&Delta;)</th><th class="num">Witnesses (&Delta;)</th>'
        '<th class="num">s* Advances (&Delta;)</th><th class="num">Claims</th>'
        '<th class="num">Gain / HF</th><th class="num">Est. Cost</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )


_DASHBOARD_CSS = (
    ":root{--bg:#0b1120;--panel:#111827;--panel2:#0f172a;--border:#1e293b;--text:#e2e8f0;--muted:#94a3b8;"
    "--cyan:#38bdf8;--emerald:#10b981;--amber:#f59e0b;--violet:#a78bfa;--rose:#fb7185}"
    "*{box-sizing:border-box}"
    "body{margin:0;padding:28px 24px 48px;background:var(--bg);color:var(--text);"
    'font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.45}'
    ".container{max-width:1320px;margin:0 auto;display:flex;flex-direction:column;gap:20px}"
    "header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;padding-bottom:16px;border-bottom:1px solid var(--border)}"
    "h1{margin:0;font-size:1.55rem;font-weight:700;letter-spacing:-.02em;color:#f8fafc}"
    "h2{margin:0;font-size:1.05rem;font-weight:600;color:#f1f5f9}"
    ".meta-pills{display:flex;flex-wrap:wrap;gap:8px}"
    ".pill{font-size:.78rem;padding:4px 10px;border-radius:999px;background:var(--panel);border:1px solid var(--border);color:var(--muted)}"
    ".pill strong{color:var(--text)}"
    ".kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:14px}"
    ".kpi-card{background:var(--panel);border:1px solid var(--border);border-top:3px solid var(--cyan);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:4px}"
    ".kpi-card.accent-emerald{border-top-color:var(--emerald)}.kpi-card.accent-violet{border-top-color:var(--violet)}.kpi-card.accent-amber{border-top-color:var(--amber)}"
    ".kpi-label{font-size:.76rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}"
    ".kpi-value{font-size:1.55rem;font-weight:700;color:#f8fafc;font-variant-numeric:tabular-nums}"
    ".kpi-sub{font-size:.76rem;color:var(--muted)}"
    ".charts-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px}"
    ".panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px 18px}"
    ".panel-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:12px}"
    ".sub{font-size:.8rem;color:var(--muted)}"
    ".chart-svg{width:100%;height:auto;display:block;background:var(--panel2);border-radius:8px}"
    ".table-wrap{overflow-x:auto}"
    "table{width:100%;border-collapse:collapse;font-size:.83rem}"
    "th,td{padding:9px 10px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}"
    "th{font-size:.73rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);background:var(--panel2)}"
    "tbody tr:hover{background:rgba(56,189,248,.05)}"
    ".num{text-align:right;font-variant-numeric:tabular-nums}.desc-col{white-space:normal;max-width:340px;color:var(--muted)}"
    ".empty-cell{text-align:center;color:var(--muted);padding:20px}"
    "code{font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;font-size:.79rem;background:var(--panel2);padding:2px 6px;border-radius:4px;color:#e2e8f0}"
    ".badge{display:inline-block;font-size:.7rem;font-weight:600;padding:2px 7px;border-radius:999px;letter-spacing:.02em}"
    ".badge-ok{background:rgba(16,185,129,.16);color:#34d399;border:1px solid rgba(16,185,129,.35)}"
    ".badge-warn{background:rgba(245,158,11,.16);color:#fbbf24;border:1px solid rgba(245,158,11,.35)}"
    ".badge-bad{background:rgba(251,113,133,.16);color:#fda4af;border:1px solid rgba(251,113,133,.35)}"
    ".badge-info{background:rgba(56,189,248,.16);color:#7dd3fc;border:1px solid rgba(56,189,248,.35)}"
    ".badge-muted{background:rgba(148,163,184,.12);color:#94a3b8;border:1px solid rgba(148,163,184,.25)}"
    ".delta-good{color:#34d399;font-weight:600}.delta-bad{color:#fb7185;font-weight:600}.delta-flat{color:#94a3b8}"
    "footer{font-size:.76rem;color:var(--muted);text-align:right}"
)


def export_evolution_dashboard_html(
    economics: Sequence[GenerationEconomics],
    *,
    out_path: Path,
    domain_id: str,
    title: str = "Metron v5.2 Evolution Telemetry Dashboard",
    ablation_report: Mapping[str, Any] | None = None,
) -> Path:
    """Export a completely self-contained zero-CDN HTML + inline SVG telemetry dashboard."""
    rows = [e if isinstance(e, GenerationEconomics) else GenerationEconomics.from_dict(e) for e in economics]
    s = aggregate_economics(rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cost_sub = f'{s["frontier_gain_per_usd"]:.1f} frontier gain / USD' if s["total_cost_usd"] > 0 else "dry-run / $0 metered tokens"
    kpis = (
        ("HF Oracle Calls", f'{s["total_hf_calls"]}', f'{s["total_passed_tasks"]}/{s["total_tasks"]} tasks passed', "accent-cyan"),
        ("LF + Red-Line + U(W) Saved", f'{s["total_oracle_saved"]}', f'LF {s["total_lf_saved"]} | Red-Line {s["total_red_line_blocks"]} | U(W) {s["total_short_circuited"]}', "accent-emerald"),
        ("Oracle Savings %", f'{s["overall_oracle_savings_ratio"] * 100.0:.1f}%', f'{s["total_oracle_saved"]} saved / {s["total_hf_calls"] + s["total_oracle_saved"]} total evals', "accent-emerald"),
        ("Witnesses + s* + Claims", f'{s["total_frontier_gain"]}', f'W {s["total_witnesses"]} | s* {s["total_s_star_advances"]} | Claims {s["total_claims_admitted"]}', "accent-violet"),
        ("Frontier Gain / HF Call", f'{s["frontier_gain_per_hf_call"]:.3f}', f'{s["sleep_triggers"]} sleep consolidation cycles', "accent-amber"),
        ("Est. Cost USD", f'${s["total_cost_usd"]:.4f}', cost_sub, "accent-cyan"),
    )
    kpi_html = "".join(
        f'<div class="kpi-card {cls}"><div class="kpi-label">{_esc(lbl)}</div>'
        f'<div class="kpi-value">{_esc(val)}</div><div class="kpi-sub">{_esc(sub)}</div></div>'
        for lbl, val, sub, cls in kpis
    )
    ledger_rows = (
        "".join(
            f'<tr><td><strong>G{r.generation_index}</strong></td>'
            f'<td class="num">{r.passed_tasks}/{r.total_tasks}</td>'
            f'<td class="num">{r.hf_oracle_calls}</td><td class="num">{r.lf_calls_saved}</td>'
            f'<td class="num">{r.red_line_blocks}</td><td class="num">{r.short_circuited_tasks}</td>'
            f'<td class="num">{r.oracle_savings_ratio * 100.0:.1f}%</td>'
            f'<td class="num">{r.witnesses_added} / {r.s_star_advances} / {r.claims_admitted}</td>'
            f'<td><code>{_esc(r.active_trunk_branch)}</code></td>'
            f'<td><span class="badge {_outcome_cls(r.branch_outcome)}">{_esc(r.branch_outcome)}</span></td>'
            f'<td class="num">{r.incubating_count}</td>'
            f'<td><span class="badge {"badge-info" if r.sleep_triggered else "badge-muted"}">{"YES" if r.sleep_triggered else "NO"}</span></td>'
            f'<td><code>{_esc(r.signal_route_verdict)}</code></td>'
            f'<td class="num">{r.wall_sec:.2f}s</td><td class="num">${r.est_cost_usd:.4f}</td></tr>'
            for r in rows
        )
        if rows
        else '<tr><td colspan="15" class="empty-cell">No generation economics recorded.</td></tr>'
    )

    doc = (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8"/>\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        f"<title>{_esc(title)}</title>\n<style>{_DASHBOARD_CSS}</style>\n</head>\n<body>\n"
        '<div class="container">\n<header>\n'
        f'<div><h1>{_esc(title)}</h1></div>\n<div class="meta-pills">'
        f'<span class="pill">Domain: <strong>{_esc(domain_id)}</strong></span>'
        f'<span class="pill">Generations: <strong>{s["generations"]}</strong></span>'
        f'<span class="pill">Pass Rate: <strong>{s["overall_pass_rate"] * 100.0:.1f}%</strong></span>'
        f'<span class="pill">Wall Time: <strong>{s["total_wall_sec"]:.2f}s</strong></span>'
        f'</div>\n</header>\n<section class="kpi-grid">{kpi_html}</section>\n'
        '<section class="charts-grid">\n'
        '<div class="panel"><div class="panel-head"><h2>Oracle Cascade Breakdown per Generation</h2>'
        f'<span class="sub">HF Calls vs LF Saved vs Red-Line Blocked</span></div>{_render_oracle_stacked_bar_svg(rows)}</div>\n'
        '<div class="panel"><div class="panel-head"><h2>Frontier Accumulation &amp; Trunk Transitions</h2>'
        f'<span class="sub">Cumulative Witnesses + s* Advances</span></div>{_render_frontier_trend_svg(rows)}</div>\n'
        '</section>\n<section class="panel"><div class="panel-head"><h2>Per-Generation Telemetry Ledger</h2>'
        '<span class="sub">All metered oracle calls, cascade savings, trunk transitions, and governance verdicts</span></div>\n'
        '<div class="table-wrap"><table><thead><tr>'
        '<th>Gen</th><th class="num">Tasks</th><th class="num">HF Calls</th><th class="num">LF Saved</th>'
        '<th class="num">Red-Line</th><th class="num">U(W) Saved</th><th class="num">Savings %</th>'
        '<th class="num">W / s* / Claims</th><th>Active Trunk</th><th>Outcome</th><th class="num">Inc.</th>'
        '<th>Sleep</th><th>Signal Route</th><th class="num">Wall</th><th class="num">Est. Cost</th>'
        f'</tr></thead><tbody>{ledger_rows}</tbody></table></div></section>\n'
        f"{_render_ablation_section(ablation_report)}\n"
        "<footer>Self-contained Metron v5.2 telemetry export &middot; Zero external CDN dependencies</footer>\n"
        "</div>\n</body>\n</html>\n"
    )
    out.write_text(doc, encoding="utf-8")
    return out


__all__ = [
    "MODEL_PRICE_PER_1M_USD",
    "GenerationEconomics",
    "compute_generation_economics",
    "aggregate_economics",
    "EvolutionTelemetryLedger",
    "AblationArmSpec",
    "DEFAULT_V52_ABLATION_ARMS",
    "run_ablation_matrix",
    "export_evolution_dashboard_html",
]
