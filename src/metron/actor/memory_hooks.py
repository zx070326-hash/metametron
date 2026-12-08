"""Layer 2 Deterministic 0-Prompt-Tax `LawBook` Lifecycle Hooks (`U(W)` Span, `warm_start.json`, `red_line`)."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, importlib.util, inspect, json, math
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping
from metron.core.harbor import HarborTaskSpec
from metron.dualpack.coverage import antichain, boundary_summary, dominates
from metron.verifier.safe_expr import eval_safe_expression

_WAVE_KEYS = ("f_lo", "f_hi", "r_db_max", "d_allowed")
_COURT_CACHE: dict[tuple[str, str], Any] = {}

@dataclass(frozen=True)
class PreSolveHookResult:
    """Outcome of `pre_solve_hook`: exact/rescaled `U(W)` short-circuit or `warm_start.json` data staging."""
    short_circuited: bool
    via: str  # "span_exact" | "span_rescaled" | "unmatched"
    candidate: Any | None = None
    report: dict[str, Any] | None = None
    warm_start_path: str | None = None
    def to_dict(self) -> dict[str, Any]: return asdict(self)  # noqa: E704

def _slice_key(spec: Mapping[str, Any]) -> tuple[float, str]:
    return float(spec.get("incidence_angle_deg", 0.0) or 0.0), str(spec.get("polarization", "TE") or "TE")

def _extract_wave_spec(task_spec: HarborTaskSpec | Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(task_spec, HarborTaskSpec):
        meta = task_spec.metadata if isinstance(task_spec.metadata, Mapping) else {}
        sources: list[Any] = [meta.get("spec"), meta.get("public_spec"), meta.get("task"), meta]
        for fname in ("spec.json", "task_spec.json"):
            if (fp := task_spec.environment_dir / fname).is_file():
                try: sources.append(json.loads(fp.read_text(encoding="utf-8")))  # noqa: E701
                except Exception: pass  # noqa: E701
    elif isinstance(task_spec, Mapping):
        if isinstance(ts := task_spec.get("task_spec"), HarborTaskSpec): return _extract_wave_spec(ts)  # noqa: E701
        meta = task_spec.get("metadata") if isinstance(task_spec.get("metadata"), Mapping) else {}
        sources = [task_spec.get("spec"), task_spec.get("public_spec"), meta.get("spec"), meta.get("public_spec"), task_spec, meta]
    else: return None  # noqa: E701
    for src in sources:
        if isinstance(src, Mapping) and all(k in src for k in _WAVE_KEYS):
            try:
                out: dict[str, Any] = {**{k: float(src[k]) for k in _WAVE_KEYS}, "incidence_angle_deg": float(src.get("incidence_angle_deg", src.get("theta_deg", 0.0)) or 0.0), "polarization": str(src.get("polarization", src.get("pol", "TE")) or "TE")}
                for opt_k in ("backing", "constituents", "out_of_band"):
                    if (val := src.get(opt_k, meta.get(opt_k) if isinstance(meta, Mapping) else None)) is not None: out[opt_k] = val  # noqa: E701
                return out
            except (TypeError, ValueError): continue  # noqa: E701
    return None

def _resolve_commons_dir(task_spec: Any, lawbook: Any | None, commons_dir: Path | str | None) -> Path | None:
    ts = task_spec.get("task_spec") if isinstance(task_spec, Mapping) and isinstance(task_spec.get("task_spec"), HarborTaskSpec) else task_spec
    dom = str(ts.domain_id if isinstance(ts, HarborTaskSpec) else (task_spec.get("domain_id") or "") if isinstance(task_spec, Mapping) else "").strip()
    lp = getattr(lawbook, "path", None)
    cands = [commons_dir, (lp.parents[2] / "public") if isinstance(lp, Path) and len(lp.parents) >= 3 else None,
             *([ts.domain_pack_dir, ts.environment_dir / "domain_pack"] if isinstance(ts, HarborTaskSpec) else []),
             *([task_spec.get("commons_dir"), task_spec.get("domain_pack_dir")] if isinstance(task_spec, Mapping) else []),
             (Path(__file__).resolve().parents[3] / "packs" / dom / "public") if dom else None]
    return next((Path(c).resolve() for c in cands if c and (Path(c) / "scripts" / "lawcourt.py").is_file()), None)

def _load_law_mod(p: Path, ca_path: Path) -> ModuleType:
    mod = ModuleType(f"_claim_{p.stem.replace('-', '_')}"); mod.__file__ = str(p)  # noqa: E702
    src = p.read_text(encoding="utf-8").replace('p / "public" / "scripts" / "court_adapter.py"', f"Path({str(ca_path)!r})")
    exec(compile(src, str(p), "exec"), mod.__dict__); return mod  # noqa: E702

def _get_court(pub_dir: Path) -> Any | None:
    lc_p, reg_p, ca_p = pub_dir / "scripts" / "lawcourt.py", pub_dir / "laws" / "REGISTRY.json", pub_dir / "scripts" / "court_adapter.py"
    if not lc_p.is_file(): return None  # noqa: E701
    key = (str(pub_dir), hashlib.sha256(reg_p.read_bytes()).hexdigest()[:16] if reg_p.is_file() else "")
    if key not in _COURT_CACHE:
        sp = importlib.util.spec_from_file_location(f"_mh_lc_{abs(hash(key[0]))}", lc_p)
        if sp is None or sp.loader is None: return None  # noqa: E701
        mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)  # noqa: E702
        _COURT_CACHE[key] = mod.Court(pub_dir, loader=lambda p: _load_law_mod(Path(p), ca_p))
    return _COURT_CACHE[key]

def compute_local_task_coordinates(task_spec: HarborTaskSpec | Mapping[str, Any], lawbook: Any | None = None, commons_dir: Path | None = None) -> dict[str, Any]:
    """Solver-safe local coordinates (`k, eta, s_star, eta_frontier, eta_nonmag, bound_proximity, eta_cov, band_ratio`) from public `lawcourt.py` + `LawBook`."""
    if (spec := _extract_wave_spec(task_spec)) is None: return {}  # noqa: E701
    coords: dict[str, Any] = {"band_ratio": round(float(spec["f_hi"]) / max(float(spec["f_lo"]), 1e-9), 6), "eta_cov": 0.0}
    pub_dir = _resolve_commons_dir(task_spec, lawbook, commons_dir)
    court, eta_val = (_get_court(pub_dir) if pub_dir is not None else None), None
    if court is not None:
        anc = court.anchor(spec)
        raw_eta, raw_s = anc.get("eta"), anc.get("s_star")
        eta_val = round(float(raw_eta), 6) if isinstance(raw_eta, (int, float)) and math.isfinite(float(raw_eta)) else None
        s_star = round(float(raw_s), 6) if isinstance(raw_s, (int, float)) and float(raw_s) > 0 else (1.0 if eta_val is not None else None)
        eta_nm = eta_val
        if getattr(court.A, "DOMAIN", "") == "metamaterials" and callable(getattr(court.A, "_nonmagnetic", None)):
            cat_m = list((getattr(court.A, "CATALOG", {}) or {}).get("materials") or ())
            if nm_mats := [m for m in cat_m if court.A._nonmagnetic({"theta_deg": 0.0, "pol": "TE", "exit": "pec"}, [{"material": m, "d": 1.0}])]:
                r_nm = court.anchor({**spec, "constituents": {**dict(spec.get("constituents") or {}), "materials": nm_mats}}).get("eta")
                if isinstance(r_nm, (int, float)) and math.isfinite(float(r_nm)): eta_nm = round(float(r_nm), 6)  # noqa: E701
        coords.update(k=anc.get("k"), eta=eta_val, s_star=s_star, eta_frontier=(round(eta_val / s_star, 6) if (eta_val is not None and s_star) else None), eta_nonmag=eta_nm, bound_proximity=(eta_val if eta_val is not None else eta_nm))
    if lawbook is not None and hasattr(lawbook, "active") and eta_val is not None and eta_val > 0:
        eta_1 = eta_val * float(spec["d_allowed"])
        wits = [w for w in lawbook.active("witness") if isinstance(w.get("spec"), Mapping) and "f_lo" in w["spec"] and "f_hi" in w["spec"] and isinstance(w.get("worst_db"), (int, float)) and isinstance(w.get("thickness"), (int, float))]
        if wits:
            c3, grid = (float(spec["f_lo"]), round(coords["band_ratio"], 4), float(spec["r_db_max"])), [round(0.01 * i, 2) for i in range(1, 100)]
            bs = boundary_summary([c3], grid, lambda _c, e: any(dominates(dict(w["spec"]), float(w["worst_db"]), float(w["thickness"]), {**spec, "d_allowed": eta_1 / e}) for w in wits), patience=12)
            w_cov = max((eta_1 / max(float(w["thickness"]), 1e-6) for w in wits if dominates(dict(w["spec"]), float(w["worst_db"]), float(w["thickness"]), {**spec, "d_allowed": 1e9})), default=0.0)
            coords["eta_cov"] = round(max(float(bs.get(f"{c3[0]}|{c3[1]}|{c3[2]}", 0.0)), w_cov), 6)
    return coords

def _unwrap_layers(obj: Any) -> list[dict[str, Any]] | None:
    if isinstance(obj, list) and all(isinstance(e, Mapping) for e in obj): return [dict(e) for e in obj]  # noqa: E701
    if isinstance(obj, Mapping):
        return next(([dict(e) for e in obj[k]] for k in ("design", "layers", "elements") if isinstance(obj.get(k), list) and all(isinstance(e, Mapping) for e in obj[k])), None)
    return None

def _format_candidate(raw_design: Any, schema: Mapping[str, Any] | None) -> Any:
    stype, props = str((schema or {}).get("type") or ""), ((schema or {}).get("properties") if isinstance((schema or {}).get("properties"), Mapping) else {})
    if stype == "object" and isinstance(raw_design, list): return {next((k for k in ("design", "layers", "elements") if k in props), "design"): raw_design}  # noqa: E701
    return (_unwrap_layers(raw_design) or raw_design) if (stype == "array" and isinstance(raw_design, Mapping)) else raw_design

def _rescaled_variants(raw_design: Any, wspec: Mapping[str, Any], spec: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    layers = _unwrap_layers(raw_design)
    t, d_allow = sum(float(e.get("d", 0.0) or 0.0) for e in (layers or ())), float(spec["d_allowed"])
    if not layers or t <= 0 or d_allow <= 0: return []  # noqa: E701
    scales = [min(float(wspec["f_lo"]) / max(float(spec["f_lo"]), 1e-9), d_allow / t), d_allow / t, *([1.0] if t <= d_allow * (1.0 + 1e-9) else [])]
    return [[({**e, "d": float(e["d"]) * sc} if "d" in e else dict(e)) for e in layers] for sc in dict.fromkeys(round(s, 9) for s in scales if s > 0)]

def _spec_distance(w_card: Mapping[str, Any], spec: Mapping[str, Any]) -> float:
    ws = w_card["spec"]
    return abs(math.log(max(float(ws["f_lo"]), 1e-9) / max(float(spec["f_lo"]), 1e-9))) + abs(math.log(max(float(ws["f_hi"]), 1e-9) / max(float(spec["f_hi"]), 1e-9))) + 0.25 * abs(math.log(max(float(w_card["thickness"]), 1e-9) / max(float(spec["d_allowed"]), 1e-9)))

def _call_rescale_verify(fn: Callable[..., dict[str, Any]], task_spec: HarborTaskSpec, cand: Any) -> dict[str, Any]:
    try: ps = list(inspect.signature(fn).parameters.values()); two_arg = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in ps) or sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in ps) >= 2  # noqa: E701, E702
    except (TypeError, ValueError): two_arg = True  # noqa: E701
    return dict((fn(task_spec, cand) if two_arg else fn(cand)) or {})

def pre_solve_hook(task_spec: HarborTaskSpec, lawbook: Any | None, work_dir: Path, *, allow_short_circuit: bool = True, rescale_verify_fn: Callable[..., dict[str, Any]] | None = None) -> PreSolveHookResult:
    """Check `U(W)` exact/rescaled span before LLM solve (when `allow_short_circuit`); else compile nearest basis witness to `warm_start.json`."""
    if lawbook is None: return PreSolveHookResult(False, "unmatched")  # noqa: E701
    if hasattr(lawbook, "retire_stale"): lawbook.retire_stale()  # noqa: E701
    if (spec := _extract_wave_spec(task_spec)) is None or not hasattr(lawbook, "active"): return PreSolveHookResult(False, "unmatched")  # noqa: E701
    valid_cards = [c for c in lawbook.active("witness") if isinstance(c.get("spec"), Mapping) and "f_lo" in c["spec"] and "f_hi" in c["spec"] and isinstance(c.get("worst_db"), (int, float)) and isinstance(c.get("thickness"), (int, float)) and (c.get("design") is not None or c.get("candidate") is not None)]
    if not valid_cards: return PreSolveHookResult(False, "unmatched")  # noqa: E701
    slice_cards = sorted([c for c in valid_cards if _slice_key(c["spec"]) == _slice_key(spec)], key=lambda c: _spec_distance(c, spec))
    if allow_short_circuit:
        for c in slice_cards:
            w_db, thick = float(c["worst_db"]), float(c["thickness"])
            if dominates(dict(c["spec"]), w_db, thick, spec):
                raw_d = c.get("candidate") if c.get("candidate") is not None else c.get("design")
                rep = {"passed": True, "via": "span_exact", "law_id": c.get("id"), "family": c.get("family"), "worst_db": w_db, "thickness": thick, "oracle_calls": 0, "min_margin": round(min(float(spec["r_db_max"]) - w_db, float(spec["d_allowed"]) - thick), 6), "primary_score": round(float(-w_db), 4)}
                return PreSolveHookResult(True, "span_exact", candidate=_format_candidate(raw_d, task_spec.candidate_schema), report=rep)
        if rescale_verify_fn is not None:
            for c in slice_cards[:16]:
                raw_d = c.get("design") if c.get("design") is not None else c.get("candidate")
                for scaled in _rescaled_variants(raw_d, c["spec"], spec):
                    cand = _format_candidate(scaled, task_spec.candidate_schema)
                    if bool((ver := _call_rescale_verify(rescale_verify_fn, task_spec, cand)).get("passed", False)):
                        return PreSolveHookResult(True, "span_rescaled", candidate=cand, report={**ver, "via": "span_rescaled", "law_id": c.get("id"), "family": c.get("family")})
    if not (basis := antichain(slice_cards or valid_cards)): return PreSolveHookResult(False, "unmatched")  # noqa: E701
    nearest = min(basis, key=lambda c: _spec_distance(c, spec))
    raw_near = nearest.get("design") if nearest.get("design") is not None else nearest.get("candidate")
    variants, warm_path = _rescaled_variants(raw_near, nearest["spec"], spec), Path(work_dir) / "warm_start.json"
    warm_path.parent.mkdir(parents=True, exist_ok=True)
    warm_path.write_text(json.dumps({"source_law_id": nearest.get("id"), "family": nearest.get("family"), "witness_spec": dict(nearest["spec"]), "witness_worst_db": float(nearest["worst_db"]), "witness_thickness": float(nearest["thickness"]), "witness_design": raw_near, "rescaled_candidate": _format_candidate(variants[0] if variants else raw_near, task_spec.candidate_schema)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return PreSolveHookResult(False, "unmatched", warm_start_path=str(warm_path))

def _hf_lim(ms: Any) -> float:
    return float(ms) if (isinstance(ms, (int, float)) and not isinstance(ms, bool)) else ((float(ms.get("value", 1.0)) if ms.get("model", "const") == "const" else float(ms.get("eps_inf", ms.get("x_inf", 1.0)))) if isinstance(ms, Mapping) else 1.0)

def _infer_assumptions(candidate: Any, env: Mapping[str, Any], layers: list[dict[str, Any]] | None, cat_mats: Mapping[str, Any]) -> set[str]:
    out = {str(x) for src in (env.get("assumptions"), env.get("premises"), candidate.get("assumptions") if isinstance(candidate, Mapping) else None) if isinstance(src, (list, tuple, set)) for x in src}
    dom = str(env.get("domain_id") or env.get("subdomain") or "").lower()
    is_ac = ("acoustic" in dom) or any("mpp_r" in e or "rho" in e or "kappa" in e for e in (layers or ()))
    is_pde = ("pde" in dom or "thermal" in dom or "fluid" in dom or "cloak" in dom) and not layers
    raw_back, theta = env.get("backing", env.get("exit")), float(env.get("incidence_angle_deg", env.get("theta_deg", 0.0)) or 0.0)
    if not isinstance(raw_back, Mapping):
        b_str = str(raw_back or "").strip().lower()
        if b_str == "rigid" or (not b_str and is_ac and env.get("rigid_backed") is not False): out.add("rigid_backed")  # noqa: E701
        elif b_str == "pec" or (not b_str and not is_ac and not is_pde and env.get("pec_backed", True) is not False): out.add("pec_backed")  # noqa: E701
    if not is_pde and abs(theta) < 1e-9: out.add("normal_incidence")  # noqa: E701
    if layers:
        out.update(("planar_layered", "linear", "time_invariant", "causal", "reciprocal", "isotropic"))
        if all(float(e.get("d", 0.0) or 0.0) >= 0.0 and float(e.get("sheet_g", 0.0) or 0.0) >= 0.0 and float(e.get("mpp_r", 0.0) or 0.0) >= 0.0 for e in layers): out.add("passive")  # noqa: E701
        if not is_ac and all(("sheet_g" in e) or (not bool(e.get("magnetic")) and abs(float(e.get("mu_s", 1.0) or 1.0) - 1.0) <= 1e-9 and abs(float(e.get("mu_r", 1.0) or 1.0) - 1.0) <= 1e-9 and (
            (abs(float(mu) - 1.0) <= 1e-9) if isinstance(mu := e.get("mu", (cat_mats.get(e.get("material"), {}) or {}).get("mu")), (int, float)) else (
                ((mu.get("model", "const") == "const" and abs(float(mu.get("value", 1.0)) - 1.0) <= 1e-9) or (abs(float(mu.get("x_s", 1.0)) - 1.0) <= 1e-9 and abs(float(mu.get("x_inf", 1.0)) - 1.0) <= 1e-9)) if isinstance(mu, Mapping)
                else ("ferrite" not in str(e.get("material", "")).lower() and not str(e.get("material", "")).lower().startswith("mag"))))) for e in layers):
            out.add("nonmagnetic")
        s2, (k1, k2) = math.sin(math.radians(theta)) ** 2, (("rho", "kappa") if is_ac else ("eps", "mu"))
        if all(("sheet_g" in e or "mpp_r" in e) or ((a := _hf_lim(e.get(k1, (cat_mats.get(e.get("material"), {}) or {}).get(k1, 1.0)))) > 0.0 and (b := _hf_lim(e.get(k2, (cat_mats.get(e.get("material"), {}) or {}).get(k2, 1.0)))) >= 0.0 and a * b >= s2 - 1e-12) for e in layers):
            out.add("hf_layers_propagating" if is_ac else "hf_propagating")
    return out

def pre_oracle_hook(candidate: Any, task_context: Mapping[str, Any], lawbook: Any | None) -> dict[str, Any]:
    """Screen candidate against active deductive `red_line` cards before spending an `oracle_evaluate` call."""
    if lawbook is None or not hasattr(lawbook, "active") or not (red_lines := lawbook.active("red_line")):
        return {"allowed": True, "reason": "ok", "counterexample": None}
    env = compute_local_task_coordinates(task_context, lawbook=lawbook)
    for sub_k in ("metadata", "spec", "public_spec", "coords"):
        if isinstance(task_context.get(sub_k), Mapping): env.update({k: v for k, v in task_context[sub_k].items() if v is not None})  # noqa: E701
    env.update({k: v for k, v in task_context.items() if v is not None})
    if isinstance(candidate, Mapping):
        for k, v in candidate.items(): env.setdefault(k, v)  # noqa: E701
    if layers := _unwrap_layers(candidate): env.setdefault("thickness", sum(float(e.get("d", 0.0) or 0.0) for e in layers))  # noqa: E701
    if (eta_val := env.get("eta", env.get("eta_nonmag", env.get("bound_proximity")))) is not None:
        for k in ("eta", "eta_nonmag", "bound_proximity"): env.setdefault(k, eta_val)  # noqa: E701
    pub_dir = _resolve_commons_dir(task_context, lawbook, None)
    court = _get_court(pub_dir) if pub_dir is not None else None
    assumptions = _infer_assumptions(candidate, env, layers, ((getattr(court.A, "CATALOG", {}) or {}).get("materials") or {}) if court is not None else {})
    for card in red_lines:
        req = {str(p) for p in (card.get("assumptions") or card.get("premises") or ())}
        if req and not (req <= assumptions): continue  # noqa: E701
        expr = str(card.get("predicate") or card.get("region") or card.get("when") or "").strip()
        try: violated = bool(eval_safe_expression(expr, env)) if expr else (isinstance(eta_val, (int, float)) and float(eta_val) > 1.0 + 1e-9)  # noqa: E701
        except Exception: violated = False  # noqa: E701
        if violated:
            ce = card.get("counterexample") or {"law_id": card.get("id"), "bound": card.get("bound", "red_line"), "region": expr or "eta > 1", "assumptions": sorted(req)}
            return {"allowed": False, "reason": f"red_line_blocked:{card.get('id', 'red_line')}({card.get('bound') or expr})", "counterexample": ce}
    return {"allowed": True, "reason": "ok", "counterexample": None}

def post_solve_memory_hook(lawbook: Any | None) -> dict[str, Any]:
    """Deterministically retire stale cards on commons drift and summarize active law counts (0 prompt tax)."""
    if lawbook is None: return {"retired": 0, "active_witnesses": 0, "active_red_lines": 0}  # noqa: E701
    return {"retired": int(lawbook.retire_stale()) if hasattr(lawbook, "retire_stale") else 0, "active_witnesses": len(lawbook.active("witness")) if hasattr(lawbook, "active") else 0, "active_red_lines": len(lawbook.active("red_line")) if hasattr(lawbook, "active") else 0}
