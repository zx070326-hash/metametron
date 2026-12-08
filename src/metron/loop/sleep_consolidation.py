"""Guarded Hysteresis Sleep Consolidation, Two-Tier `Domain -> Meta` Promotion & Real Signal 3 (`<= 275` lines)."""
from __future__ import annotations
import ast, json, math, re, shutil, tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from metron.actor.inner_harness import derive_subclass_branch, init_base_inner_harness, load_inner_harness_instance, run_asset_self_test
from metron.actor.skill_contract import SkillContract, attribute_skill_outcome, parse_and_validate_skill_md, slim_skill_after_tool_compile
from metron.core.harbor import HarborTaskSpec
from metron.dualpack.casebook import Casebook
from metron.dualpack.coverage import antichain, dominates
from metron.evolution.outer_evolver import MetaEpisodeRecord, OuterHarnessEvolver, load_meta_episodes, save_meta_episode
from metron.evolution.outer_templates import FORBIDDEN_TOKENS, init_outer_harness_v0, run_verse_pre_verify
from metron.kernel.archive import LineageRecord, MetronArchive, check_inner_ratchet
from metron.verifier.safe_expr import eval_safe_expression, extract_expression_variables, validate_safe_expression

_NL = chr(10)
_DOMAIN_TOKENS = frozenset({"tmm", "tmm_whitebox", "tmm_acoustic", "rozanov", "ferrite", "foam", "mpp", "sheet_g", "mpp_r", "mpp_m", "pec", "pec_backed", "rigid_backed", "court_adapter", "rf_absorber", "acoustic_materials", "skfem", "salisbury", "jaumann", "layers", "helmholtz", "eps", "mu", "kappa", "rho", "r_db", "f_lo", "f_hi", "ghz", "khz"})
_UNSAFE_IMPORTS, _IDENT_RE = frozenset({"subprocess", "socket", "ctypes", "pty", "multiprocessing"}), re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ALIAS_MAP = {**dict.fromkeys(("lo", "f_lo", "freq_lo", "f0"), "f_lo"), **dict.fromkeys(("hi", "f_hi", "freq_hi", "f1"), "f_hi"), **dict.fromkeys(("budget", "d_budget", "d_allowed", "thick", "thickness", "d_mm", "h"), "d_allowed"), **dict.fromkeys(("r_db", "r_db_max", "target_db"), "r_db_max")}

@dataclass(frozen=True)
class SleepTriggerConfig:
    min_gap: int = 2; max_gap: int = 5; pyrrhic_call_ratio: float = 0.7; zombie_window_gens: int = 2; max_anchors: int = 4; meta_min_families: int = 2  # noqa: E702

@dataclass
class SleepWatermarkState:
    last_sleep_gen: int = 0; last_observed_gen: int = 0; cumulative_gen: int = 0; uncovered_gens_since_sleep: int = 0  # noqa: E702
    pyrrhic_scratch_delta: int = 0; graftable_branches_delta: int = 0; mergeable_skills_delta: int = 0  # noqa: E702
    meta_candidates_delta: int = 0; zombie_skills_delta: int = 0; dead_tools_delta: int = 0  # noqa: E702
    skill_stats: dict[str, dict[str, int]] = field(default_factory=dict); tool_stats: dict[str, dict[str, int]] = field(default_factory=dict)  # noqa: E702
    checked_merge_pairs: list[str] = field(default_factory=list); compacted_anchor_ids: list[str] = field(default_factory=list)  # noqa: E702
    @classmethod
    def load(cls, archive: MetronArchive) -> SleepWatermarkState:
        raw = json.loads(p.read_text("utf-8")) if (p := archive.root / "sleep_state.json").is_file() else {}
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})
    def save(self, archive: MetronArchive) -> Path:
        (p := archive.root / "sleep_state.json").write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + _NL, "utf-8"); return p  # noqa: E702
    def advance_gen(self, gen_index: int, *, is_signal_tick: bool = False) -> int:
        g, b = int(gen_index), max(self.cumulative_gen, self.last_observed_gen)
        eff = g if (self.last_observed_gen == 0 and self.cumulative_gen == 0) else (b + (g - self.last_observed_gen) if g > self.last_observed_gen else (b + (1 if is_signal_tick else max(1, g)) if (g < self.last_observed_gen or is_signal_tick) else max(self.cumulative_gen, g)))
        self.last_observed_gen, self.cumulative_gen = g, eff; return eff  # noqa: E702
    def reset_after_sleep(self, eff_gen: int, *, pruned_skills: Sequence[str] = (), pruned_tools: Sequence[str] = ()) -> None:
        self.last_sleep_gen = self.cumulative_gen = int(eff_gen); self.last_observed_gen = self.last_observed_gen or int(eff_gen)  # noqa: E702
        self.uncovered_gens_since_sleep = self.pyrrhic_scratch_delta = self.graftable_branches_delta = self.mergeable_skills_delta = self.meta_candidates_delta = self.zombie_skills_delta = self.dead_tools_delta = 0
        for sid in pruned_skills: self.skill_stats.pop(sid, None)  # noqa: E701
        for tn in pruned_tools: self.tool_stats.pop(tn, None)  # noqa: E701

def should_trigger_sleep(gen_index: int, state: SleepWatermarkState, cfg: SleepTriggerConfig = SleepTriggerConfig()) -> tuple[bool, str]:
    eff = state.cumulative_gen if (state.cumulative_gen > 0 and int(gen_index) == state.last_observed_gen) else int(gen_index)
    if (gap := eff - int(state.last_sleep_gen)) < int(cfg.min_gap): return False, f"cooldown_min_gap({gap}<{cfg.min_gap})"  # noqa: E701
    if state.pyrrhic_scratch_delta >= 1: return True, f"compounding_delta:pyrrhic_scratch({state.pyrrhic_scratch_delta})"  # noqa: E701
    if (state.graftable_branches_delta + state.mergeable_skills_delta) >= 2: return True, "compounding_delta:graft_or_merge"  # noqa: E701
    if state.meta_candidates_delta >= 1: return True, f"compounding_delta:meta_candidate({state.meta_candidates_delta})"  # noqa: E701
    if (state.zombie_skills_delta + state.dead_tools_delta) >= 2: return True, "debt_delta"  # noqa: E701
    return (True, f"max_gap_heartbeat({gap}>={cfg.max_gap})") if gap >= int(cfg.max_gap) else (False, "no_delta_threshold_met")

def is_domain_agnostic_meta_asset(code_or_md: str) -> tuple[bool, list[str]]:
    if not (s := (code_or_md or "").strip()): return False, ["empty_asset"]  # noqa: E701
    oob = [f"forbidden_token:{tok}" for tok in FORBIDDEN_TOKENS if tok in s.lower()]
    if s.startswith(("---", "#")): chunks, ast_errs = [ln for ln in s.splitlines() if not ln.strip().lower().startswith("provenance:")], []
    else:
        try: tree = ast.parse(s)  # noqa: E701
        except SyntaxError as exc: return False, [f"syntax_error:{exc.msg}"]  # noqa: E701
        ast_errs = [f"unsafe_ast:{n.id if isinstance(n, ast.Name) else getattr(n, 'module', '')}" for n in ast.walk(tree) if (isinstance(n, ast.Import) and any(a.name.split(".")[0] in _UNSAFE_IMPORTS for a in n.names)) or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in _UNSAFE_IMPORTS) or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"eval", "exec", "__import__"})]
        chunks = [s, *(a.name.replace(".", " ") for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names), *(n.module.replace(".", " ") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module), *(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))]
    hits = sorted({*oob, *ast_errs, *(f"domain_token:{tok}" for idn in _IDENT_RE.findall(" ".join(chunks)) for low in (idn.lower(),) for tok in _DOMAIN_TOKENS if low == tok or low.startswith(f"{tok}_") or low.endswith(f"_{tok}") or f"_{tok}_" in low)})
    return len(hits) == 0, hits

_tgen = lambda r, c: int(m.group(1)) if (m := re.match(r"^[gr](\d+)(?:_|$)", str(r))) else int(c.get("generation", 1) or 1)  # noqa: E731
_is_aux_run = lambda r: r.endswith(("_anc_b", "_anc_a", "_inc_p")) or "_sleep_" in r or "_mval_" in r  # noqa: E731
_is_zomb = lambda d, cfg: bool(d and ((d["uncovered_gens"] >= cfg.zombie_window_gens and d["triggers"] == 0) or (d["adopted_and_helped"] == 0 and d["falsified_or_ignored"] >= 2)))  # noqa: E731
_is_pyr = lambda c, cfg: bool(c.get("passed") or (c.get("oracle_report") or {}).get("passed")) and int(c.get("calls_used", 0) or 0) >= math.ceil(cfg.pyrrhic_call_ratio * max(1, int(c.get("max_calls") or 10)))  # noqa: E731
_tstem = lambda sk: "_".join(ws[:2]) if len(ws := [w for w in re.split(r"[^a-z0-9]+", sk.title.lower()) if w and w not in {"te", "tm", "narrow", "slice", "v1", "v2", "a", "b"}]) >= 2 else (ws[0] if ws else sk.skill_id.lower())  # noqa: E731
_trace_used_tool = lambda tn, tv: bool((st := Path(tn).stem) and ((tv.trajectory_path.is_file() and st in tv.trajectory_path.read_text("utf-8")) or (tv.workspace_snapshot_dir.is_dir() and any("tools" not in p.relative_to(tv.workspace_snapshot_dir).parts and st in p.read_text("utf-8") for p in tv.workspace_snapshot_dir.rglob("*.py")))))  # noqa: E731
_tool_ref = lambda tn, sks, pols, trs: any(tn in s.raw_markdown or Path(tn).stem in s.raw_markdown or any(Path(u).name == tn for u in s.tools_used) for s in sks) or any(Path(tn).stem in p for p in pols.values()) or any(_trace_used_tool(tn, tv) for tv in trs)  # noqa: E731
_promoted_gens = lambda a: {pg for bd in (a.inner_harnesses_dir.iterdir() if a.inner_harnesses_dir.is_dir() else ()) if bd.is_dir() and (mp := bd / "meta.json").is_file() and isinstance(pg := json.loads(mp.read_text("utf-8")).get("promoted_at_generation"), int)}  # noqa: E731
_is_accepted_trace = lambda tv, pg: (not _is_aux_run(tv.run_id)) and ((not tv.run_id.endswith("_cand")) or (_tgen(tv.run_id, tv.read_certificate()) in pg))  # noqa: E731
def _ev_ok(ex: str, env: Mapping[str, Any]) -> bool:
    try: return bool(eval_safe_expression(ex, env))  # noqa: E701
    except Exception: return False  # noqa: E701
def _merge_pairs(skills: Sequence[SkillContract], checked: Sequence[str] = ()) -> list[tuple[SkillContract, SkillContract]]:
    nar, pairs, used = [s for s in skills if s.when_expr.strip() != "True"], [], set()
    for i, s1 in enumerate(nar):
        for s2 in nar[i + 1:]:
            if f"{min(s1.skill_id, s2.skill_id)}|{max(s1.skill_id, s2.skill_id)}" not in checked and s1.skill_id not in used and s2.skill_id not in used and ((set(s1.tools_used) & set(s2.tools_used)) or _tstem(s1) == _tstem(s2)):
                pairs.append((s1, s2)); used.update((s1.skill_id, s2.skill_id)); break
    return pairs
def _cf_tools(archive: MetronArchive, b_tools: set[str]) -> dict[str, tuple[str, set[str]]]:
    cands, pg = {tp.name: (tp.read_text("utf-8"), set()) for bd in sorted(p for p in archive.inner_harnesses_dir.iterdir() if p.is_dir() and p.name != "base_v0") if (bd / "tools").is_dir() for tp in sorted((bd / "tools").glob("*.py")) if not tp.name.startswith("_") and tp.name not in b_tools}, _promoted_gens(archive)
    for tv in archive.list_traces():
        c = tv.read_certificate(); fam = str(c.get("domain_id") if c.get("domain_id") not in (None, "", "*") else (c.get("category") or "")).strip()
        if _is_accepted_trace(tv, pg) and fam and bool(c.get("passed") or (c.get("oracle_report") or {}).get("passed")):
            for tn, (_, fams) in cands.items():
                if _trace_used_tool(tn, tv): fams.add(fam)  # noqa: E701
    return cands
def compact_anchor_tasks(anchor_tasks: Sequence[HarborTaskSpec], lawbook: Any | None = None, *, max_anchors: int = 4) -> tuple[list[str], list[HarborTaskSpec]]:
    wits, by_id, anc_c, pass_ids = [w for w in (lawbook.active("witness") if (lawbook is not None and hasattr(lawbook, "active")) else ()) if isinstance(w.get("spec"), Mapping) and "f_lo" in w["spec"]], {t.task_id: t for t in anchor_tasks}, [], []
    for at in anchor_tasks:
        sp = dict(at.metadata.get("spec") or at.metadata); (anc_c.append({"id": at.task_id, "spec": sp, "worst_db": float(sp["r_db_max"]), "thickness": float(sp["d_allowed"])}) if all(k in sp for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")) else pass_ids.append(at.task_id))  # noqa: E702
    b_src = anc_c or [{"id": str(w.get("task_id") or w["id"]), "spec": dict(w["spec"]), "worst_db": float(w["worst_db"]), "thickness": float(w["thickness"])} for w in wits]
    kept = sorted(antichain(b_src), key=lambda c: (float(c["thickness"]), float(c["worst_db"]), -float(c["spec"]["f_hi"]) / max(1e-6, float(c["spec"]["f_lo"])), str(c["id"]))) if b_src else []
    ids = list(dict.fromkeys([*(str(c["id"]) for c in kept), *pass_ids]))[: max(1, int(max_anchors))]; return ids, [by_id[i] for i in ids if i in by_id]  # noqa: E702

def record_generation_sleep_signals(generation_index: int, archive: MetronArchive, *, active_branch_id: str, next_trunk_id: str, uncovered_task_ids: Sequence[str], base_results: Mapping[str, Any], selected_skills: Mapping[str, str | None], skill_attributions: Mapping[str, str], max_calls: int, aligned_verifier_digest: str = "", active_outer_id: str = "outer_v0", evolve_outer: bool = False, cfg: SleepTriggerConfig = SleepTriggerConfig()) -> SleepWatermarkState:
    _ = base_results, max_calls; init_base_inner_harness(archive, aligned_verifier_digest=aligned_verifier_digest or "V0")  # noqa: E702
    st, bi, pi, ni = SleepWatermarkState.load(archive), load_inner_harness_instance(archive, "base_v0"), load_inner_harness_instance(archive, active_branch_id), load_inner_harness_instance(archive, next_trunk_id)
    eff_gen, bt, bs, pg = st.advance_gen(generation_index, is_signal_tick=True), set(bi.collect_active_files("tools")), {s.skill_id for s in bi.collect_active_skills()}, _promoted_gens(archive)
    pre_sk, pre_tl = {s.skill_id for s in pi.collect_active_skills()} - bs, set(pi.collect_active_files("tools")) - bt
    nxt_sk, nxt_tl, nxt_pol = [s for s in ni.collect_active_skills() if s.skill_id not in bs], set(ni.collect_active_files("tools")) - bt, {k: p.read_text("utf-8") for k, p in ni.collect_active_files("policies").items()}
    g_tr = [tv for tv in archive.list_traces() if _is_accepted_trace(tv, pg) and _tgen(tv.run_id, tv.read_certificate()) == int(generation_index)]
    st.pyrrhic_scratch_delta += sum(1 for tv in g_tr if _is_pyr(tv.read_certificate(), cfg) and (tv.workspace_snapshot_dir / "scratch").is_dir() and any("def " in p.read_text("utf-8") for p in (tv.workspace_snapshot_dir / "scratch").rglob("*.py")))
    if uncovered_task_ids:
        st.uncovered_gens_since_sleep += 1
        for sid in pre_sk: st.skill_stats.setdefault(sid, {"uncovered_gens": 0, "triggers": 0, "adopted_and_helped": 0, "falsified_or_ignored": 0})["uncovered_gens"] += 1  # noqa: E701
        for tid in uncovered_task_ids:
            if (sid := selected_skills.get(tid)) and sid in pre_sk:
                e, at = st.skill_stats[sid], skill_attributions.get(tid, ""); e["triggers"] += 1; e["adopted_and_helped"] += int(at == "adopted_and_helped"); e["falsified_or_ignored"] += int(at in ("falsified_cleanly", "ignored"))  # noqa: E702
        for tn in pre_tl: te = st.tool_stats.setdefault(tn, {"uncovered_gens": 0, "refs": 0, "born_gen": max(0, eff_gen - 1)}); te["uncovered_gens"] += 1; te["refs"] += int(_tool_ref(tn, nxt_sk, nxt_pol, g_tr))  # noqa: E701
    for s in nxt_sk: st.skill_stats.setdefault(s.skill_id, {"uncovered_gens": 0, "triggers": 0, "adopted_and_helped": 0, "falsified_or_ignored": 0})  # noqa: E701
    for tn in nxt_tl: st.tool_stats.setdefault(tn, {"uncovered_gens": 0, "refs": 0, "born_gen": eff_gen})  # noqa: E701
    st.zombie_skills_delta, st.dead_tools_delta = sum(1 for s in nxt_sk if _is_zomb(st.skill_stats.get(s.skill_id), cfg)), sum(1 for tn in nxt_tl if (d := st.tool_stats.get(tn)) and (eff_gen - d.get("born_gen", 0)) >= 1 and d["uncovered_gens"] >= cfg.zombie_window_gens and d["refs"] == 0 and not _tool_ref(tn, nxt_sk, nxt_pol, ()))
    st.graftable_branches_delta, st.mergeable_skills_delta = sum(1 for m in archive.list_incubating_branches(aligned_verifier_digest=aligned_verifier_digest or None) if int(m.get("incubated_at_generation", 0)) > st.last_sleep_gen), 2 * len(_merge_pairs(nxt_sk, st.checked_merge_pairs))
    outer_rdy = int(bool(evolve_outer and len(eps := load_meta_episodes(archive, active_outer_id)) >= 2 and any(_tgen(e.episode_id.replace("meta_", ""), {}) > st.last_sleep_gen for e in eps)))
    st.meta_candidates_delta = sum(1 for src, fams in _cf_tools(archive, bt).values() if len(fams) >= cfg.meta_min_families and is_domain_agnostic_meta_asset(src)[0]) + outer_rdy
    st.save(archive); return st  # noqa: E702

def _trace_replay_probes(fn: ast.FunctionDef, tv: Any) -> tuple[tuple[Any, ...], ...]:
    kv: dict[str, Any] = {"f_lo": 1.0, "f_hi": 2.5, "r_db_max": -10.0, "d_allowed": 5.0, "incidence_angle_deg": 0.0}; cand: dict[str, Any] = {}; ws = tv.workspace_snapshot_dir  # noqa: E702
    for fn_j in ("TASK.json", "task.json", "spec.json", "warm_start.json", "candidate.json"):
        if ws.is_dir() and (jp := ws / fn_j).is_file():
            try:
                if isinstance(obj := json.loads(jp.read_text("utf-8")), Mapping):
                    if fn_j == "candidate.json": cand.update(obj)  # noqa: E701
                    for sub in (obj, obj.get("spec"), obj.get("witness_spec"), obj.get("metadata")):
                        if isinstance(sub, Mapping): kv.update({k: v for k, v in sub.items() if isinstance(v, (int, float, str, list, dict))})  # noqa: E701
            except Exception: pass  # noqa: E701
    for row in (r for r in reversed(tv.read_mcp_ledger()) if r.get("event") == "eval"):
        cand = cand or (dict(row["candidate"]) if isinstance(row.get("candidate"), Mapping) else {})
        for sk in ("metrics", "margins", "descriptors"):
            if isinstance(rr := (row.get("result") or {}).get(sk), Mapping): kv.update(rr)  # noqa: E701
        break
    nums, params = (list(dict.fromkeys(float(v) for v in (*kv.values(), *cand.values()) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)))) or [1.0, 2.5, 5.0]), [*fn.args.posonlyargs, *fn.args.args]
    nr, mapped = (max(0, len(params) - len(fn.args.defaults)) or (1 if params else 0)), []
    for i, p in enumerate(params[:nr]):
        nm, ann = p.arg.lower(), (ast.unparse(p.annotation).lower() if p.annotation else "")
        mapped.append(kv[p.arg] if (p.arg in kv and not isinstance(kv[p.arg], bool)) else (float(kv.get(_ALIAS_MAP[nm], kv.get("thickness_mm", nums[0]))) if nm in _ALIAS_MAP else ({k: kv[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed", "incidence_angle_deg") if k in kv} if (nm in ("spec", "task_spec", "cfg", "setting") or "dict" in ann or "mapping" in ann) else ((cand or {"layers": [{"d": 1.0}]}) if nm in ("cand", "candidate", "warm_start") else ((cand.get("layers") if isinstance(cand.get("layers"), list) else [{"d": 1.0}]) if nm in ("layers", "design") else ((nums[:3] if len(nums) >= 2 else [1.0, 2.0, 3.0]) if ("list" in ann or "seq" in ann or nm.endswith("s")) else nums[i % len(nums)]))))))
    return (tuple(mapped), tuple(nums[i % len(nums)] for i in range(nr)), tuple([1.0, 2.0, 3.0] for _ in range(nr)), tuple(dict(kv) for _ in range(nr)))
def _compile_fn(src: str, fn: ast.FunctionDef, tv: Any) -> str:
    tree = ast.parse(src)
    hdr = ["from __future__ import annotations", *(ast.get_source_segment(src, n) or "" for n in tree.body if (isinstance(n, (ast.Import, ast.ImportFrom)) and not (getattr(n, "module", "") or "").startswith("scratch")) or (isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.UnaryOp))) or (isinstance(n, ast.FunctionDef) and n.name not in ("main", fn.name))), ast.get_source_segment(src, fn) or ""]
    if not any(isinstance(n, ast.FunctionDef) and n.name == "self_test" for n in tree.body):
        probes = _trace_replay_probes(fn, tv); nr = len(probes[0])  # noqa: E702
        hdr.append(_NL.join(["def _fin(x) -> bool:", "    import math", "    return True if isinstance(x, bool) else (math.isfinite(float(x)) if isinstance(x, (int, float)) else ((bool(x) and all(_fin(v) for v in x.values())) if isinstance(x, dict) else (all(_fin(v) for v in x) if isinstance(x, (list, tuple)) else x is not None)))", "def self_test() -> dict:", "    ok = False", f"    for a in {probes!r}:", "        try:", f"            if (r := {fn.name}(*a)) is not None and _fin(r): ok = True; break", "        except Exception: pass", "    if not ok: return {'passed': False}", f"    for bad in (tuple([float('nan')] * {nr}), tuple([{{}}] * {nr})):", f"        try: {fn.name}(*bad)", "        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, AttributeError): pass", "        except Exception: return {'passed': False}", "    return {'passed': True, 'trace_replayed': True}"]))
    return (_NL + _NL).join(x for x in hdr if x.strip()) + _NL
def _probe_envs(exprs: Sequence[str], lawbook: Any | None) -> list[dict[str, Any]]:
    nums, strs, vs = [0.2, 0.6, 1.5, 2.0, 2.4, 3.0, -10.0, 15.0, 30.0, 45.0], ["TE", "TM"], set()
    for ex in exprs:
        vs.update(extract_expression_variables(ex))
        for n in ast.walk(ast.parse(ex, mode="eval")):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool): nums.extend([float(n.value) - 0.5, float(n.value), float(n.value) + 0.5])  # noqa: E701
            elif isinstance(n, ast.Constant) and isinstance(n.value, str): strs.append(n.value)  # noqa: E701
    b = {"f_lo": 2.0, "f_hi": 4.5, "r_db_max": -10.0, "d_allowed": 8.0, "incidence_angle_deg": 0.0, "polarization": "TE", "eta": 0.4, "eta_cov": 0.2, "eta_frontier": 0.7, "eta_nonmag": 0.4, "bound_proximity": 0.4, "s_star": 0.85, "band_ratio": 2.25, "k": 0}
    return [{**b, "polarization": p, "incidence_angle_deg": th, "f_lo": fl} for p in dict.fromkeys(strs) for th in (0.0, 15.0, 30.0, 45.0) for fl in (0.6, 1.8, 2.0, 2.4)] + [{**b, v: x} for v in sorted(vs) for x in [*dict.fromkeys(nums[:12]), *dict.fromkeys(strs[:4])]] + ([{**b, **dict(c["spec"])} for c in lawbook.active() if isinstance(c.get("spec"), Mapping)] if (lawbook is not None and hasattr(lawbook, "active")) else [])
def run_sleep_consolidation(generation_index: int, archive: MetronArchive, lawbook: Any | None = None, *, active_branch_id: str | None = None, active_outer_id: str = "outer_v0", anchor_tasks: Sequence[HarborTaskSpec] = (), anchor_eval_fn: Callable[[str, Sequence[HarborTaskSpec]], Mapping[str, Mapping[str, Any]]] | None = None, evolve_outer: bool = False, meta_proposer_fn: Callable[..., str | None] | None = None, meta_val_eval_fn: Callable[[str, Sequence[MetaEpisodeRecord]], Sequence[MetaEpisodeRecord]] | None = None, codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high", codex_bin: str | None = None, cfg: SleepTriggerConfig = SleepTriggerConfig(), force: bool = False) -> dict[str, Any]:
    base_dir, st, latest = init_base_inner_harness(archive), SleepWatermarkState.load(archive), archive.latest_node_states(kind="inner_harness")
    outer_dir = init_outer_harness_v0(archive) if active_outer_id == "outer_v0" else (archive.outer_harnesses_dir / active_outer_id)
    src_id = active_branch_id or next((k for k, r in reversed(list(latest.items())) if k != "base_v0" and r.status == "ACTIVE"), "base_v0")
    si, bi, pg = load_inner_harness_instance(archive, src_id), load_inner_harness_instance(archive, "base_v0"), _promoted_gens(archive)
    bt, bp, bs = set(bi.collect_active_files("tools")), set(bi.collect_active_files("policies")), {s.skill_id for s in bi.collect_active_skills()}
    ct_paths = {k: p for k, p in si.collect_active_files("tools").items() if k not in bt}
    ct, cp, cs = {k: p.read_text("utf-8") for k, p in ct_paths.items()}, {k: p.read_text("utf-8") for k, p in si.collect_active_files("policies").items() if k not in bp}, {s.skill_id: s for s in si.collect_active_skills() if s.skill_id not in bs}
    had_signal = st.last_observed_gen == int(generation_index) and st.cumulative_gen > 0; eff_gen = st.advance_gen(generation_index, is_signal_tick=False)  # noqa: E702
    win_tr = [tv for tv in archive.list_traces() if _is_accepted_trace(tv, pg) and _tgen(tv.run_id, tv.read_certificate()) > st.last_sleep_gen]
    win_gens = {_tgen(tv.run_id, tv.read_certificate()) for tv in win_tr if not tv.run_id.endswith("_cand") and int(tv.read_certificate().get("calls_used", 0) or 0) > 0}
    v_dig, unc_gens, sk_d = str(si.meta.get("aligned_verifier_digest") or ""), len(win_gens), {}
    for sid, sk in cs.items():
        if (d := st.skill_stats.get(sid)) is None:
            atts = [attribute_skill_outcome(sk, triggered=True, trajectory_text=tv.trajectory_path.read_text("utf-8") if tv.trajectory_path.is_file() else "", passed=bool(tv.read_certificate().get("passed"))) for tv in win_tr if (tv.workspace_snapshot_dir / "skills" / sid / "SKILL.md").is_file()]
            d = {"uncovered_gens": max(st.uncovered_gens_since_sleep, unc_gens), "triggers": len(atts), "adopted_and_helped": sum(a == "adopted_and_helped" for a in atts), "falsified_or_ignored": sum(a in ("falsified_cleanly", "ignored") for a in atts)}
        sk_d[sid] = d
    tl_born = {tn: int(json.loads((p.parent.parent / "meta.json").read_text("utf-8")).get("promoted_at_generation", 0) or 0) if (p.parent.parent / "meta.json").is_file() else 0 for tn, p in ct_paths.items()}
    is_dead_tl = lambda tn: bool(((td := st.tool_stats.get(tn)) and (eff_gen - td.get("born_gen", 0)) >= 1 and td["uncovered_gens"] >= cfg.zombie_window_gens and td["refs"] == 0 and not _tool_ref(tn, list(cs.values()), cp, win_tr)) or (td is None and (eff_gen - tl_born.get(tn, 0)) >= 1 and sum(1 for g in win_gens if g >= max(1, tl_born.get(tn, 0))) >= cfg.zombie_window_gens and not _tool_ref(tn, list(cs.values()), cp, win_tr)))  # noqa: E731
    if not had_signal:
        st.pyrrhic_scratch_delta = max(st.pyrrhic_scratch_delta, sum(1 for tv in win_tr if _is_pyr(tv.read_certificate(), cfg) and (tv.workspace_snapshot_dir / "scratch").is_dir() and any("def " in p.read_text("utf-8") for p in (tv.workspace_snapshot_dir / "scratch").rglob("*.py"))))
        st.graftable_branches_delta, st.mergeable_skills_delta = max(st.graftable_branches_delta, len(archive.list_incubating_branches(aligned_verifier_digest=v_dig or None))), max(st.mergeable_skills_delta, 2 * len(_merge_pairs(list(cs.values()), st.checked_merge_pairs)))
        outer_rdy = int(bool(evolve_outer and len(eps := load_meta_episodes(archive, active_outer_id)) >= 2 and any(_tgen(e.episode_id.replace("meta_", ""), {}) > st.last_sleep_gen for e in eps)))
        st.meta_candidates_delta, st.zombie_skills_delta, st.dead_tools_delta = max(st.meta_candidates_delta, sum(1 for src, fams in _cf_tools(archive, bt).values() if len(fams) >= cfg.meta_min_families and is_domain_agnostic_meta_asset(src)[0]) + outer_rdy), max(st.zombie_skills_delta, sum(1 for sid in cs if _is_zomb(sk_d[sid], cfg))), max(st.dead_tools_delta, sum(1 for tn in ct if is_dead_tl(tn)))
    ok_trig, reason = (True, "forced") if force else should_trigger_sleep(eff_gen, st, cfg)
    if not ok_trig: st.save(archive); return {"triggered": False, "reason": reason, "generation_index": int(generation_index), "consolidated_branch_id": src_id, "active_outer_id": active_outer_id}  # noqa: E701,E702
    stale_sk, stale_tl, pr_sk, pr_tl, new_tl, new_sk, dirty = {}, {}, [], [], {}, {}, False
    for sid, sk in list(cs.items()):
        if _is_zomb(sk_d[sid], cfg): stale_sk[sid] = sk.raw_markdown; del cs[sid]; pr_sk.append(sid); dirty = True  # noqa: E701
    for tn, tsrc in list(ct.items()):
        if is_dead_tl(tn): stale_tl[tn] = tsrc; del ct[tn]; pr_tl.append(tn); dirty = True  # noqa: E701
    comp_ids, kept_anchors = compact_anchor_tasks(anchor_tasks, lawbook, max_anchors=cfg.max_anchors)
    dist_tl, slim_sk, hint_dom = [], [], None
    for tv in win_tr:
        cert, sdir = tv.read_certificate(), tv.workspace_snapshot_dir / "scratch"
        if not (_is_pyr(cert, cfg) and sdir.is_dir()): continue  # noqa: E701
        hint_dom, ep_slimmed = hint_dom or (str(cert["domain_id"]) if cert.get("domain_id") not in (None, "", "*") else None), set()
        for sp in sorted(sdir.rglob("*.py")):
            try: psrc, pt = sp.read_text("utf-8"), ast.parse(sp.read_text("utf-8"))  # noqa: E701
            except (OSError, SyntaxError): continue  # noqa: E701
            for fn in (n for n in pt.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_") and n.name not in ("main", "self_test") and sum(1 for _ in ast.walk(n)) >= 6):
                if (tn := f"{fn.name}.py") in ct or tn in bt: continue  # noqa: E701
                msrc = _compile_fn(psrc, fn, tv)
                with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf: tf.write(msrc); tp = Path(tf.name)  # noqa: E701
                ok_st = run_asset_self_test(tp, timeout_sec=4.5).passed; tp.unlink(missing_ok=True)
                if ok_st:
                    ct[tn] = new_tl[tn] = msrc; dirty = True; dist_tl.append(f"tools/{tn}"); sig = ", ".join(a.arg for a in fn.args.args)
                    for sid, sk in list(cs.items()):
                        if sid not in ep_slimmed and (tv.workspace_snapshot_dir / "skills" / sid / "SKILL.md").is_file():
                            nsk, errs = parse_and_validate_skill_md(slim_skill_after_tool_compile(sk.raw_markdown, f"tools/{tn}", f"{fn.name}({sig})"), skill_id=sid)
                            if nsk and not errs: cs[sid] = new_sk[sid] = nsk; slim_sk.append(sid); ep_slimmed.add(sid)  # noqa: E701
    gr_tl, gr_sk = [], []
    for im in archive.list_incubating_branches(aligned_verifier_digest=v_dig or None):
        inc_inst, did_g, skipped = load_inner_harness_instance(archive, str(im["branch_id"])), False, False; hint_dom = hint_dom or (str(im.get("domain_cluster")) if im.get("domain_cluster") not in (None, "", "*") else None)  # noqa: E702
        for tn, tp in ((k, p) for k, p in sorted(inc_inst.collect_active_files("tools").items()) if k not in bt and k not in ct):
            if run_asset_self_test(tp, timeout_sec=4.5).passed: ct[tn] = new_tl[tn] = tp.read_text("utf-8"); gr_tl.append(f"tools/{tn}"); dirty = did_g = True  # noqa: E701
            else: skipped = True  # noqa: E701
        for isk in (s for s in inc_inst.collect_active_skills() if s.skill_id not in cs and s.skill_id not in bs):
            if isk.when_expr.strip() != "True" and all(Path(u).name in (ct.keys() | bt) for u in isk.tools_used) and all(not (_ev_ok(isk.when_expr, e) and _ev_ok(ts.when_expr, e)) for ts in cs.values() for e in _probe_envs([isk.when_expr, *(s.when_expr for s in cs.values())], lawbook)): cs[isk.skill_id] = new_sk[isk.skill_id] = isk; gr_sk.append(isk.skill_id); dirty = did_g = True  # noqa: E701
            else: skipped = True  # noqa: E701
        if did_g and not skipped: archive._set_inner_branch_status(str(im["branch_id"]), "STALE", extra_meta={"stale_reason": "sleep_grafted_to_trunk"})  # noqa: E701
    wits = [w for w in (lawbook.active("witness") if (lawbook is not None and hasattr(lawbook, "active")) else ()) if isinstance(w.get("spec"), Mapping) and "f_lo" in w["spec"]]
    fails = [fc for fc in (lawbook.active("failure_region") if (lawbook is not None and hasattr(lawbook, "active")) else ()) if isinstance(fc.get("spec"), Mapping) and (fc.get("min_margin") is None or float(fc["min_margin"]) <= 0.0) and not any(dominates(w["spec"], float(w["worst_db"]), float(w["thickness"]), dict(fc["spec"])) for w in wits)]
    fail_tr_sk = {tv.task_id: {p.parent.name for p in (tv.workspace_snapshot_dir / "skills").glob("*/SKILL.md")} for tv in archive.list_traces() if not bool(tv.read_certificate().get("passed", True)) and (tv.workspace_snapshot_dir / "skills").is_dir()}
    merged_sk, blocked_m = [], []
    for sk1, sk2 in _merge_pairs(list(cs.values()), st.checked_merge_pairs):
        pk, wid = f"{min(sk1.skill_id, sk2.skill_id)}|{max(sk1.skill_id, sk2.skill_id)}", f"({sk1.when_expr}) or ({sk2.when_expr})"
        try: validate_safe_expression(wid)  # noqa: E701
        except ValueError: st.checked_merge_pairs.append(pk); continue  # noqa: E701
        if (hit := next((fc["id"] for fc in fails if (not (fl := set(fc.get("falsified_skills") or (fc.get("provenance") or {}).get("falsified_skills") or fail_tr_sk.get(str(fc.get("task_id") or ""), ()))) or bool({sk1.skill_id, sk2.skill_id} & fl)) and _ev_ok(wid, {**dict(fc), **dict(fc["spec"])})), None)) is not None:
            blocked_m.append({"skills": [sk1.skill_id, sk2.skill_id], "blocked_by_failure_region": hit}); st.checked_merge_pairs.append(pk); continue
        mid = f"{_tstem(sk1)}_merged" if f"{_tstem(sk1)}_merged" not in cs else f"{sk1.skill_id}_{sk2.skill_id}_merged"
        prov, tls = ", ".join(dict.fromkeys([*sk1.provenance, *sk2.provenance])), ", ".join(dict.fromkeys([*sk1.tools_used, *sk2.tools_used]))
        mfals, mhyp = (sk1.falsify_if if sk1.falsify_if.strip() == sk2.falsify_if.strip() else f"({sk1.falsify_if}) and ({sk2.falsify_if})"), (sk1.hypothesis if sk1.hypothesis.strip() == sk2.hypothesis.strip() else f"{sk1.hypothesis.strip()}{_NL}{sk2.hypothesis.strip()}")
        msk, errs = parse_and_validate_skill_md(_NL.join(["---", f"skill_id: {mid}", f"title: {sk1.title} (Merged)", f"when: {wid}", f"falsify_if: {mfals}", f"provenance: [{prov}]", *([f"tools_used: [{tls}]"] if tls else []), "---", "## Hypothesis", mhyp]) + _NL, skill_id=mid)
        if msk and not errs: stale_sk[sk1.skill_id], stale_sk[sk2.skill_id] = sk1.raw_markdown, sk2.raw_markdown; del cs[sk1.skill_id]; del cs[sk2.skill_id]; new_sk.pop(sk1.skill_id, None); new_sk.pop(sk2.skill_id, None); cs[mid] = new_sk[mid] = msk; merged_sk.append({"merged_skill_id": mid, "from": [sk1.skill_id, sk2.skill_id], "when": wid}); dirty = True  # noqa: E701,E702
    meta_tl, rej_meta = [], {}
    for tn, (tsrc, fams) in ((k, v) for k, v in sorted(_cf_tools(archive, bt).items()) if len(v[1]) >= cfg.meta_min_families):
        ok_m, m_errs = is_domain_agnostic_meta_asset(tsrc)
        if not ok_m: rej_meta[tn] = m_errs; continue  # noqa: E701
        (dp := base_dir / "tools" / tn).write_text(tsrc, encoding="utf-8")
        if run_asset_self_test(dp, timeout_sec=4.5).passed: meta_tl.append(f"tools/{tn}"); bt.add(tn); ct.pop(tn, None); new_tl.pop(tn, None); archive.record_lineage(LineageRecord("base_v0", "base_v0", "inner_harness", "*", v_dig or "*", None, 0.0, "ACTIVE", f"Sleep Step 4 Meta-promoted tools/{tn} across {sorted(fams)}", archive.rel_path(base_dir), metadata={"promoted_meta_tool": f"tools/{tn}", "domains": sorted(fams), "generation": eff_gen}))  # noqa: E701,E702
        else: dp.unlink(missing_ok=True); rej_meta[tn] = ["self_test_failed"]  # noqa: E701
    cons_id, cons_rej = src_id, None
    if dirty:
        dom = str(si.meta.get("domain_cluster") if si.meta.get("domain_cluster") not in (None, "", "*") else (hint_dom or "*")); cand_id = f"sleep_g{eff_gen}_{re.sub(r'[^A-Za-z0-9]+', '_', dom).strip('_')[:14] or 'trunk'}"  # noqa: E702
        cdir = derive_subclass_branch(archive, src_id, cand_id, domain_cluster=dom, aligned_verifier_digest=v_dig or "V0", coverage_tags=list(dict.fromkeys([*(si.meta.get("coverage_tags") or ()), *([dom] if dom != "*" else [])])), schema_keys=list(si.meta.get("schema_keys") or (["layers"] if dom in ("metamaterials", "acoustics") else [])), track=str(si.meta.get("track") or "*"))
        (cdir / "thin_mem.md").write_text(si.read_thin_mem(), encoding="utf-8")
        dis = ({str(x) for x in (si.meta.get("disabled_assets") or ())} | {f"skills/{s}" for s in stale_sk} | set(stale_sk) | {f"tools/{t}" for t in stale_tl} | set(stale_tl)) - ({f"skills/{s}" for s in new_sk} | set(new_sk) | {f"tools/{t}" for t in new_tl} | set(new_tl))
        (cdir / "meta.json").write_text(json.dumps({**json.loads((cdir / "meta.json").read_text("utf-8")), "disabled_assets": sorted(dis)}, indent=2, ensure_ascii=False) + _NL, encoding="utf-8")
        for sub, items in (("tools", new_tl), ("stale/tools", stale_tl), ("skills", {f"{k}/SKILL.md": v.raw_markdown.rstrip() + _NL for k, v in new_sk.items()}), ("stale/skills", {f"{k}/SKILL.md": v for k, v in stale_sk.items()})):
            for rel_p, txt in items.items(): (sp := cdir / sub / rel_p).parent.mkdir(parents=True, exist_ok=True); sp.write_text(txt, encoding="utf-8")  # noqa: E701
        for fn_n in stale_tl: (cdir / "tools" / fn_n).unlink(missing_ok=True)  # noqa: E701
        for sid in stale_sk: shutil.rmtree(cdir / "skills" / sid, ignore_errors=True); (cdir / "skills" / f"{sid}.md").unlink(missing_ok=True)  # noqa: E701,E702
        pv = run_verse_pre_verify(outer_dir, candidate_dir=cdir, parent_dir=archive.inner_harnesses_dir / src_id, inner_root=archive.inner_harnesses_dir); aa = anchor_eval_fn(cand_id, kept_anchors) if (pv.passed and anchor_eval_fn is not None and kept_anchors) else {}  # noqa: E702
        r_dec = check_inner_ratchet({"passed": True, "composite_score": 0.0, "oob_count": 0}, {"passed": all(bool(m.get("passed", True)) for m in aa.values()) or not aa, "composite_score": 1e-3, "oob_count": sum(int(m.get("oob_count", 0) or 0) for m in aa.values())}, anchor_eval_fn(src_id, kept_anchors), aa) if (pv.passed and anchor_eval_fn is not None and kept_anchors) else None
        if pv.passed and (r_dec is None or r_dec.adopted): archive.promote_trunk_branch(cand_id, generation=eff_gen, score=latest[src_id].score if src_id in latest else None, cost=0.0, summary=f"Sleep consolidated trunk ({reason})"); cons_id = cand_id  # noqa: E701,E702
        else: cons_rej = (r_dec.reason if (pv.passed and r_dec) else f"verse_failed:{'; '.join(pv.errors[:2])}"); archive._set_inner_branch_status(cand_id, "REJECTED", summary=f"Sleep consolidation rejected: {cons_rej}")  # noqa: E701,E702
    next_outer, outer_ev = active_outer_id, None
    if evolve_outer and len(all_meps := load_meta_episodes(archive, active_outer_id)) >= 2:
        mv_b, mt_eps = [MetaEpisodeRecord(**{**all_meps[-1].to_dict(), "split": "meta_val"})], [MetaEpisodeRecord(**{**e.to_dict(), "split": "meta_train"}) for e in all_meps[:-1]]; save_meta_episode(archive, mv_b[0]); cur_idx = int(m.group(1)) if (m := re.search(r"(\d+)$", active_outer_id)) else 0; cand_oid = f"outer_v{cur_idx + 1}"  # noqa: E702
        while (archive.outer_harnesses_dir / cand_oid).exists(): cur_idx += 1; cand_oid = f"outer_v{cur_idx + 1}"  # noqa: E701,E702
        oprop = (evolver := OuterHarnessEvolver()).evolve_outer(archive, active_outer_id, cand_oid, mt_eps, proposer_fn=meta_proposer_fn, codex_model=codex_model, reasoning_effort=reasoning_effort, codex_bin=codex_bin, trace_views=win_tr[-6:])
        outer_ev = {"candidate_outer_id": cand_oid, "integrity_passed": oprop.integrity_passed, "adopted": False, "errors": list(oprop.integrity_report.errors)}
        if oprop.integrity_passed and meta_val_eval_fn is not None and (mv_a := list(meta_val_eval_fn(cand_oid, mv_b) or ())): odec, bm, am = evolver.evaluate_and_adopt_outer(archive, active_outer_id, cand_oid, mv_b, mv_a); outer_ev.update({"adopted": odec.adopted, "reason": odec.reason, "before_score": bm.meta_efficiency_score, "after_score": am.meta_efficiency_score}); next_outer = cand_oid if odec.adopted else next_outer  # noqa: E701,E702
    cb_recs = Casebook(archive.casebook_path).records(); cb_outs, probs = {r["change_id"]: r.get("verdict", "") for r in cb_recs if r.get("kind") == "outcome"}, {}
    for c in (r for r in cb_recs if r.get("kind") == "change"): b = probs.setdefault(str(c.get("recurring_problem", "unknown")), {"total": 0, "passed": 0, "falsified": 0}); b["total"] += 1; v = cb_outs.get(c["id"], ""); b["passed"] += int(v == "pass"); b["falsified"] += int(v in ("falsified", "not_met", "infra_failed"))  # noqa: E701,E702
    cb_sum = {"total_changes": sum(v["total"] for v in probs.values()), "recurring_problems": probs, "top_unresolved_problem": max(probs.items(), key=lambda kv: (kv[1]["falsified"] - kv[1]["passed"], kv[1]["total"]))[0] if probs else None}
    st.reset_after_sleep(eff_gen, pruned_skills=(list(stale_sk) if cons_id != src_id else ()), pruned_tools=([*stale_tl, *(Path(x).name for x in meta_tl)] if (cons_id != src_id or meta_tl) else ())); st.compacted_anchor_ids = comp_ids; st.save(archive)
    return {"triggered": True, "reason": reason, "generation_index": int(generation_index), "cumulative_gen": eff_gen, "consolidated_branch_id": cons_id, "consolidation_rejected_reason": cons_rej, "active_outer_id": next_outer, "outer_evolution": outer_ev, "pruned_skills": pr_sk if cons_id != src_id else [], "pruned_tools": pr_tl if cons_id != src_id else [], "compacted_anchor_ids": comp_ids, "distilled_tools": dist_tl if cons_id != src_id else [], "slimmed_skills": slim_sk if cons_id != src_id else [], "grafted_tools": gr_tl if cons_id != src_id else [], "grafted_skills": gr_sk if cons_id != src_id else [], "merged_skills": merged_sk if cons_id != src_id else [], "blocked_merges": blocked_m, "promoted_meta_tools": meta_tl, "rejected_meta_assets": rej_meta, "casebook_meta_summary": cb_sum}
