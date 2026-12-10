"""Declarative Typed Poset & Symmetry-Scaling Protocol (`metron.dualpack.poset`, <= 220 lines)."""
from __future__ import annotations

from dataclasses import dataclass
import json, math, re
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class AxisRule:
    """One partial-order axis rule relating a verified witness card `w` to a target task spec `x`."""
    kind: str  # "slice_eq" | "interval_sub" | "upper_limit" | "budget_lower"
    spec_key: str
    witness_key: str = ""
    hi_spec_key: str = ""
    default: Any = None
    optional: bool = False


@dataclass(frozen=True)
class PosetSpec:
    """Declarative partial-order & similarity-scaling specification for a scientific domain."""
    domain_id: str
    required_keys: tuple[str, ...]
    axes: tuple[AxisRule, ...]
    scaling_mode: str = "electric_length"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PosetSpec:
        return cls(
            domain_id=str(data.get("domain_id") or "generic"),
            required_keys=tuple(str(k) for k in (data.get("required_keys") or ())),
            axes=tuple(AxisRule(**dict(a)) for a in (data.get("axes") or ())),
            scaling_mode=str(data.get("scaling_mode") or "none"),
        )


PLANAR_WAVE_POSET = PosetSpec(
    domain_id="planar_wave",
    required_keys=("f_lo", "f_hi", "r_db_max", "d_allowed"),
    axes=(
        AxisRule("slice_eq", "incidence_angle_deg", default=0.0),
        AxisRule("slice_eq", "polarization", default="TE"),
        AxisRule("slice_eq", "backing", default="", optional=True),
        AxisRule("interval_sub", "f_lo", hi_spec_key="f_hi"),
        AxisRule("upper_limit", "r_db_max", witness_key="worst_db"),
        AxisRule("budget_lower", "d_allowed", witness_key="thickness"),
    ),
    scaling_mode="electric_length",
)

PDE_TOPOLOGY_POSET = PosetSpec(
    domain_id="pde_topology",
    required_keys=("cloak_tol",),
    axes=(
        AxisRule("slice_eq", "pde_family", default="thermal_cloak", optional=True),
        AxisRule("slice_eq", "solid_material", default="", optional=True),
        AxisRule("slice_eq", "coolant_fluid", default="", optional=True),
        AxisRule("upper_limit", "cloak_tol", witness_key="worst_distortion", optional=True),
        AxisRule("upper_limit", "t_peak_max_k", witness_key="measured_t_peak_k", optional=True),
        AxisRule("upper_limit", "r_th_max_k_w", witness_key="measured_r_th_k_w", optional=True),
        AxisRule("budget_lower", "anisotropy_max", witness_key="anisotropy", optional=True),
        AxisRule("budget_lower", "vol_frac_max", witness_key="vol_frac", optional=True),
        AxisRule("budget_lower", "dp_max_kpa", witness_key="measured_dp_kpa", optional=True),
        AxisRule("budget_lower", "d_allowed", witness_key="thickness", optional=True),
    ),
    scaling_mode="pde_similarity",
)

_TOL_RE = re.compile(r"(?:distortion|error|tolerance|TOL)\s*(?:<=|=|<)\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_PDE_NUM_KEYS = ("cloak_tol", "t_peak_max_k", "r_th_max_k_w", "anisotropy_max", "vol_frac_max", "dp_max_kpa")


def resolve_poset_spec(domain_id: str = "", adapter: Any | None = None, spec: Mapping[str, Any] | None = None) -> PosetSpec:
    raw = getattr(adapter, "POSET_SPEC", None)
    if isinstance(raw, PosetSpec): return raw  # noqa: E701
    if isinstance(raw, Mapping): return PosetSpec.from_dict(raw)  # noqa: E701
    if isinstance(spec, Mapping):
        if all(k in spec for k in PLANAR_WAVE_POSET.required_keys): return PLANAR_WAVE_POSET  # noqa: E701
        if any(k in spec for k in _PDE_NUM_KEYS): return PDE_TOPOLOGY_POSET  # noqa: E701
    dom = str(domain_id or "").lower()
    return PDE_TOPOLOGY_POSET if ("pde" in dom or "topology" in dom or "thermal" in dom) else PLANAR_WAVE_POSET


def extract_canonical_spec(task_or_map: Any) -> dict[str, Any] | None:
    """Extract normalized wave OR continuum-PDE spec dictionary from `HarborTaskSpec` or mapping."""
    sources: list[Any] = []
    inst_md = dom_id = ""
    if hasattr(task_or_map, "metadata") and hasattr(task_or_map, "environment_dir"):
        meta = task_or_map.metadata if isinstance(task_or_map.metadata, Mapping) else {}
        inst_md, dom_id = str(getattr(task_or_map, "instruction_md", "") or ""), str(getattr(task_or_map, "domain_id", "") or meta.get("domain_id") or "")
        sources.extend([meta.get("spec"), meta.get("public_spec"), meta.get("task"), meta])
        env_d = getattr(task_or_map, "environment_dir", None)
        if env_d is not None and hasattr(env_d, "is_file"):
            for fn in ("spec.json", "task_spec.json"):
                if (fp := env_d / fn).is_file():
                    try: sources.append(json.loads(fp.read_text(encoding="utf-8")))  # noqa: E701
                    except Exception: pass  # noqa: E701
    elif isinstance(task_or_map, Mapping):
        if hasattr(task_or_map.get("task_spec"), "metadata"): return extract_canonical_spec(task_or_map["task_spec"])  # noqa: E701
        meta = task_or_map.get("metadata") if isinstance(task_or_map.get("metadata"), Mapping) else {}
        inst_md, dom_id = str(task_or_map.get("instruction_md") or meta.get("instruction_md") or ""), str(task_or_map.get("domain_id") or meta.get("domain_id") or "")
        sources.extend([task_or_map.get("spec"), task_or_map.get("public_spec"), meta.get("spec"), meta.get("public_spec"), task_or_map, meta])
    else: return None  # noqa: E701

    for src in sources:
        if not isinstance(src, Mapping): continue  # noqa: E701
        if all(k in src for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")):
            try:
                out: dict[str, Any] = {**{k: float(src[k]) for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "incidence_angle_deg": float(src.get("incidence_angle_deg", src.get("theta_deg", 0.0)) or 0.0), "polarization": str(src.get("polarization", src.get("pol", "TE")) or "TE")}
                for ok in ("backing", "constituents", "out_of_band"):
                    if (v := src.get(ok, meta.get(ok) if isinstance(meta, Mapping) else None)) is not None: out[ok] = v  # noqa: E701
                return out
            except (TypeError, ValueError): continue  # noqa: E701
        found_pde = {k: float(src[k]) for k in _PDE_NUM_KEYS if isinstance(src.get(k), (int, float)) and not isinstance(src.get(k), bool)}
        if found_pde:
            for sk in ("pde_family", "solid_material", "coolant_fluid", "d_allowed"):
                if src.get(sk) is not None: found_pde[sk] = float(src[sk]) if sk == "d_allowed" else str(src[sk])  # type: ignore[assignment]  # noqa: E701
            return found_pde
    if ("pde" in dom_id.lower() or "cloak" in inst_md.lower()) and (m := _TOL_RE.search(inst_md)):
        return {"pde_family": "thermal_cloak", "cloak_tol": float(m.group(1)), "anisotropy_max": 40.0}
    return None


def _w_metric(card: Mapping[str, Any], w_key: str, s_key: str) -> float | None:
    ws = card.get("spec") if isinstance(card.get("spec"), Mapping) else card
    metrics = card.get("metrics") if isinstance(card.get("metrics"), Mapping) else {}
    descriptors = card.get("descriptors") if isinstance(card.get("descriptors"), Mapping) else {}
    for src in (card, metrics, descriptors, ws):
        if isinstance(src, Mapping):
            for k in (w_key, s_key):
                if k and isinstance(src.get(k), (int, float)) and not isinstance(src.get(k), bool):
                    return float(src[k])
    return float(metrics["cloak_distortion"]) if (w_key == "worst_distortion" and isinstance(metrics.get("cloak_distortion"), (int, float))) else None


def poset_dominates(witness_card: Mapping[str, Any], target_spec: Mapping[str, Any], poset: PosetSpec | None = None, *, tol: float = 1e-9) -> bool:
    """Evaluate exact multi-axis partial-order dominance `x in U(w)` without physics simulation."""
    ws = witness_card.get("spec") if isinstance(witness_card.get("spec"), Mapping) else witness_card
    if not isinstance(ws, Mapping): return False  # noqa: E701
    ps, checked = (poset or resolve_poset_spec(spec=target_spec)), False
    for ax in ps.axes:
        if ax.kind == "slice_eq":
            wv, xv = ws.get(ax.spec_key, ax.default), target_spec.get(ax.spec_key, ax.default)
            if ax.optional and (wv in (None, "") and xv in (None, "")): continue  # noqa: E701
            if isinstance(wv, (int, float)) and isinstance(xv, (int, float)):
                if abs(float(wv) - float(xv)) > tol: return False  # noqa: E701
            elif str(wv or ax.default) != str(xv or ax.default): return False  # noqa: E701
        elif ax.kind == "interval_sub":
            if ax.spec_key not in ws or ax.hi_spec_key not in ws or ax.spec_key not in target_spec or ax.hi_spec_key not in target_spec:
                if ax.optional: continue  # noqa: E701
                return False
            if float(ws[ax.spec_key]) > float(target_spec[ax.spec_key]) + tol or float(target_spec[ax.hi_spec_key]) > float(ws[ax.hi_spec_key]) + tol: return False  # noqa: E701
            checked = True
        elif ax.kind in ("upper_limit", "budget_lower"):
            if ax.spec_key not in target_spec:
                if ax.optional: continue  # noqa: E701
                return False
            if (wm := _w_metric(witness_card, ax.witness_key, ax.spec_key)) is None: return False  # noqa: E701
            lim = float(target_spec[ax.spec_key])
            if not ((wm <= lim + tol) if ax.kind == "upper_limit" else (wm <= lim * (1.0 + tol) + tol)): return False  # noqa: E701
            checked = True
    return checked


def _realized_spec(card: Mapping[str, Any], ps: PosetSpec) -> dict[str, Any]:
    ws = dict(card["spec"]) if isinstance(card.get("spec"), Mapping) else dict(card)
    for ax in ps.axes:
        if ax.kind in ("upper_limit", "budget_lower") and (wm := _w_metric(card, ax.witness_key, ax.spec_key)) is not None:
            ws[ax.spec_key] = wm
    return ws


def poset_antichain(cards: Sequence[Mapping[str, Any]], poset: PosetSpec | None = None, *, tol: float = 1e-9) -> list[dict[str, Any]]:
    if not cards: return []  # noqa: E701
    fsp = cards[0].get("spec") if isinstance(cards[0].get("spec"), Mapping) else cards[0]
    ps = poset or resolve_poset_spec(spec=fsp if isinstance(fsp, Mapping) else None)
    realized = [_realized_spec(c, ps) for c in cards]
    return [dict(c) for i, c in enumerate(cards) if not any(j != i and poset_dominates(o, realized[i], ps, tol=tol) and realized[j] != realized[i] for j, o in enumerate(cards))]


def poset_distance(card_or_spec_a: Mapping[str, Any], spec_b: Mapping[str, Any], poset: PosetSpec | None = None) -> float:
    sa = card_or_spec_a.get("spec") if isinstance(card_or_spec_a.get("spec"), Mapping) else card_or_spec_a
    sb = spec_b.get("spec") if isinstance(spec_b.get("spec"), Mapping) else spec_b
    if not isinstance(sa, Mapping) or not isinstance(sb, Mapping): return 1.0  # noqa: E701
    ps, dist = (poset or resolve_poset_spec(spec=sb)), 0.0
    for ax in ps.axes:
        if ax.kind == "slice_eq":
            va, vb = sa.get(ax.spec_key, ax.default), sb.get(ax.spec_key, ax.default)
            dist += (abs(float(va) - float(vb)) / 90.0) if (isinstance(va, (int, float)) and isinstance(vb, (int, float))) else (0.5 if str(va or "") != str(vb or "") else 0.0)
        elif ax.kind == "interval_sub" and ax.spec_key in sa and ax.spec_key in sb and ax.hi_spec_key in sa and ax.hi_spec_key in sb:
            dist += abs(math.log(max(float(sa[ax.spec_key]), 1e-9) / max(float(sb[ax.spec_key]), 1e-9))) + abs(math.log(max(float(sa[ax.hi_spec_key]), 1e-9) / max(float(sb[ax.hi_spec_key]), 1e-9)))
        elif ax.kind in ("upper_limit", "budget_lower") and ax.spec_key in sb and (va := _w_metric(card_or_spec_a, ax.witness_key, ax.spec_key)) is not None:
            vb = float(sb[ax.spec_key]); dist += 0.35 * abs(va - vb) / max(abs(va), abs(vb), 1e-6)  # noqa: E702
    return round(dist, 6)


def poset_rescaled_variants(raw_design: Any, witness_spec: Mapping[str, Any], target_spec: Mapping[str, Any], poset: PosetSpec | None = None) -> list[Any]:
    _ = witness_spec
    ps = poset or resolve_poset_spec(spec=target_spec)
    if ps.scaling_mode == "pde_similarity" and isinstance(raw_design, Mapping):
        if "k_r_ratio" in raw_design and "k_theta_ratio" in raw_design:
            kr, kt = float(raw_design["k_r_ratio"]), float(raw_design["k_theta_ratio"])
            prod = math.sqrt(max(kr * kt, 1e-9))
            return [{**dict(raw_design), "k_r_ratio": round(kr / prod, 6), "k_theta_ratio": round(kt / prod, 6)}, {"k_r_ratio": 0.5, "k_theta_ratio": 2.0, **{k: v for k, v in raw_design.items() if k not in ("k_r_ratio", "k_theta_ratio")}}, dict(raw_design)]
        return [dict(raw_design)]
    return []
