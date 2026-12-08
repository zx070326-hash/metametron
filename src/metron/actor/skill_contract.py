"""Layer 2 Falsifiable `SKILL.md` Micro-Contracts, 4-State Attribution & AST `scratch -> Tool` Promotion."""
from __future__ import annotations
import ast, copy, hashlib, json, re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from metron.actor.memory_hooks import compute_local_task_coordinates
from metron.verifier.safe_expr import eval_safe_expression, extract_expression_variables, validate_safe_expression

MAX_SKILL_NONEMPTY_LINES: int = 40
SKILL_OUTCOMES: tuple[str, ...] = ("not_triggered", "ignored", "falsified_cleanly", "adopted_and_helped")
_PLACEHOLDERS = {"", "none", "n/a", "na", "null", "todo", "tbd", "unknown", "false"}
_BLIND_OVERRIDES = ("ignore all", "always override", "disable verifier", "skip oracle", "bypass oracle")
_INLINE_KEY_RE = re.compile(r"^(?:\*\*|__)?(skill_id|id|title|when(?:_expr)?|hypothesis|falsify[ _-]?if|provenance|tools(?:[ _-]?used)?)(?:\*\*|__)?\s*:\s*(.*)$", re.IGNORECASE)
_TOOL_PATH_RE = re.compile(r"\btools/[A-Za-z0-9_.-]+\.py\b")
_INSPECT_CMD_RE = re.compile(r"^\s*(?:\$\s*)?(?:cat|head|tail|sed|less|more|ls|find|stat|wc|nl|bat|grep|rg|awk|read_file)\b", re.IGNORECASE)
_YAML_ECHO_RE = re.compile(r"^\s*(?:---|skill_id\s*:|title\s*:|when(?:_expr)?\s*:|falsify[ _-]?if\s*:|provenance\s*:|tools(?:[ _-]?used)?\s*:|##+\s*(?:hypothesis|when|provenance|falsify))", re.IGNORECASE)
_EXEC_CMD_RE = re.compile(r"\b(?:python3?|pytest|uv\s+run|bash|sh|zsh)\b|\.py\b", re.IGNORECASE)
_FALSIFY_SIG_RE = re.compile(r"\b(?:falsified|unbind(?:ing)?|unbound|probe[ _]failed|fast[ _]exit)\b|falsify_if\s*(?:->|=>|==?\s*true|\b(?:met|hit|triggered|holds)\b)", re.IGNORECASE)
_BOILERPLATE_RE = re.compile(r"unbind\s+on\s+[`'\" ]?falsify_if[`'\" ]?|unbind\s+immediately\s+if\s+a\s+fast\s+local\s+probe", re.IGNORECASE)
_KEY_ALIASES = {"id": "skill_id", "when_expr": "when", "precondition": "when", "trigger": "when", "guidance": "hypothesis",
                "route": "hypothesis", "falsify": "falsify_if", "unbind_if": "falsify_if", "exit_if": "falsify_if",
                "evidence": "provenance", "sources": "provenance", "tools": "tools_used"}

@dataclass(frozen=True)
class SkillContract:
    """First-class falsifiable micro-contract ('guide, never command')."""
    skill_id: str
    title: str
    when_expr: str
    hypothesis: str
    falsify_if: str
    provenance: tuple[str, ...]
    tools_used: tuple[str, ...] = ()
    raw_markdown: str = ""
    path: str = ""
    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "provenance": list(self.provenance), "tools_used": list(self.tools_used)}

def _clean_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == "`" and s[-1] == "`": return s[1:-1].strip()  # noqa: E701
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        try:
            if isinstance(lit := ast.literal_eval(s), str): return lit.strip()  # noqa: E701
        except Exception: pass  # noqa: E701
    return s

def _parse_items(raw: str) -> tuple[str, ...]:
    s = raw.strip()[1:-1] if (raw.strip().startswith("[") and raw.strip().endswith("]")) else raw.strip()
    return tuple(dict.fromkeys(t for c in re.split(r"[\n,]+", s) if (t := re.sub(r"^(?:[-*+]|\d+\.)\s*", "", c.strip()).strip().strip("\"'`").strip())))

def _extract_skill_fields(text: str, *, skill_id: str = "", path: Path | None = None) -> dict[str, str]:
    norm = lambda r: _KEY_ALIASES.get(k := re.sub(r"[^a-z0-9]+", "_", r.strip().lower()).strip("_"), k)  # noqa: E731
    lines, buckets, idx = text.splitlines(), {}, 0
    if lines and lines[0].strip() == "---":
        idx = 1
        while idx < len(lines) and lines[idx].strip() != "---":
            if ":" in lines[idx]:
                k, v = lines[idx].split(":", 1); buckets.setdefault(norm(k), []).append(v.strip())  # noqa: E702
            idx += 1
        idx = min(len(lines), idx + 1)
    cur: str | None = None
    for raw in lines[idx:]:
        if not (s := raw.strip()) or s.startswith("```"): continue  # noqa: E701
        if s.startswith("# ") and "title" not in buckets: buckets["title"], cur = [s[2:].strip()], None  # noqa: E701
        elif s.startswith(("## ", "### ")): buckets.setdefault(cur := norm(s.lstrip("#").strip()), [])  # noqa: E701
        elif (m := _INLINE_KEY_RE.match(s)) is not None:
            cur = norm(m.group(1))
            if m.group(2).strip(): buckets.setdefault(cur, []).append(m.group(2).strip())  # noqa: E701
        elif cur is not None: buckets.setdefault(cur, []).append(s)  # noqa: E701
    joined = {k: "\n".join(v).strip() for k, v in buckets.items() if "\n".join(v).strip()}
    sid = (skill_id.strip() or _clean_scalar(joined.get("skill_id", ""))
           or ((path.parent.name if path.name.upper() == "SKILL.MD" else path.stem) if path is not None else "")
           or (re.sub(r"[^a-z0-9]+", "_", _clean_scalar(joined["title"]).lower()).strip("_") if joined.get("title") else ""))
    joined["skill_id"] = sid or "unnamed_skill"
    joined["title"] = _clean_scalar(joined.get("title", "")) or joined["skill_id"]
    return joined

def parse_and_validate_skill_md(text: str, *, skill_id: str = "", path: Path | None = None) -> tuple[SkillContract | None, list[str]]:
    """Validate 4-section `SKILL.md` constitution (`<= 40` non-empty lines, safe `when`, concrete `falsify_if`, ID `provenance`)."""
    if not (non_empty := [ln for ln in text.splitlines() if ln.strip()]): return None, ["empty_skill_markdown"]  # noqa: E701
    errors = [f"exceeds_max_nonempty_lines ({len(non_empty)} > {MAX_SKILL_NONEMPTY_LINES})"] if len(non_empty) > MAX_SKILL_NONEMPTY_LINES else []
    fields = _extract_skill_fields(text, skill_id=skill_id, path=path)
    if not (when_expr := _clean_scalar(fields.get("when", ""))): errors.append("missing_when_expr")  # noqa: E701
    else:
        try: validate_safe_expression(when_expr)  # noqa: E701
        except ValueError as exc: errors.append(f"invalid_when_expr: {exc}")  # noqa: E701
    hypothesis = _clean_scalar(fields.get("hypothesis", ""))
    if not hypothesis or hypothesis.lower() in _PLACEHOLDERS: errors.append("missing_hypothesis")  # noqa: E701
    elif any(pat in hypothesis.lower() for pat in _BLIND_OVERRIDES): errors.append("hypothesis_contains_blind_global_override")  # noqa: E701
    if not (falsify_if := _clean_scalar(fields.get("falsify_if", ""))): errors.append("missing_falsify_if")  # noqa: E701
    else:
        try: ok_f = falsify_if.lower() not in _PLACEHOLDERS and len(falsify_if) >= 3 and bool(validate_safe_expression(falsify_if))  # noqa: E701
        except ValueError: ok_f = falsify_if.lower() not in _PLACEHOLDERS and bool(re.search(r"(<=|>=|==|!=|<|>|\d)", falsify_if))  # noqa: E701
        if not ok_f: errors.append("vague_falsify_if_requires_concrete_threshold")  # noqa: E701
    prov = tuple(p for p in _parse_items(fields.get("provenance", "")) if p.lower() not in _PLACEHOLDERS)
    if not prov: errors.append("missing_provenance")  # noqa: E701
    elif not all(re.search(r"(\d|[-_:/])", p) for p in prov): errors.append("vague_provenance_requires_trace_or_card_id")  # noqa: E701
    if errors: return None, errors  # noqa: E701
    tools = tuple(dict.fromkeys([*_parse_items(fields.get("tools_used", "")), *_TOOL_PATH_RE.findall(text)]))
    return SkillContract(fields["skill_id"], fields["title"], when_expr, hypothesis, falsify_if, prov, tools, text, str(path or "")), []

def select_active_skill(skills: Sequence[SkillContract], task_context: Mapping[str, Any], *, covered_by_memory: bool = False) -> SkillContract | None:
    """Return `None` inside `U(W)` span; else at most ONE highest-priority matching skill (mutual exclusion)."""
    if covered_by_memory or not skills: return None  # noqa: E701
    env = compute_local_task_coordinates(task_context, lawbook=task_context.get("lawbook"), commons_dir=task_context.get("commons_dir"))
    for sub_k in ("metadata", "spec", "public_spec", "coords"):
        if isinstance(task_context.get(sub_k), Mapping): env.update({k: v for k, v in task_context[sub_k].items() if v is not None})  # noqa: E701
    env.update({k: v for k, v in task_context.items() if v is not None})
    if (eta_v := env.get("eta", env.get("eta_nonmag", env.get("bound_proximity")))) is not None:
        for k in ("eta", "eta_nonmag", "bound_proximity"): env.setdefault(k, eta_v)  # noqa: E701
        env.setdefault("eta_cov", 0.0)
        if env.get("s_star") is None: env["s_star"] = 1.0  # noqa: E701
        if env.get("eta_frontier") is None and isinstance(eta_v, (int, float)) and isinstance(env["s_star"], (int, float)) and float(env["s_star"]) > 0:
            env["eta_frontier"] = round(float(eta_v) / float(env["s_star"]), 6)
    best: tuple[tuple[int, int, int], SkillContract] | None = None
    for idx, sk in enumerate(skills):
        try:
            if bool(eval_safe_expression(sk.when_expr, env)):
                prio = (len(extract_expression_variables(sk.when_expr)), int(bool(sk.tools_used)), -idx)
                if best is None or prio > best[0]: best = (prio, sk)  # noqa: E701
        except Exception: continue  # noqa: E701
    return best[1] if best is not None else None

def _scrub_skill_echo(text: str, skill: SkillContract) -> str:
    if skill.raw_markdown.strip(): text = text.replace(skill.raw_markdown.strip(), "")  # noqa: E701
    raw_lines = {r.strip() for r in skill.raw_markdown.splitlines() if len(r.strip()) > 12}
    kept = [ln for ln in _BOILERPLATE_RE.sub(" ", text).splitlines()
            if ln.strip() and not _YAML_ECHO_RE.match(ln) and not (_INSPECT_CMD_RE.match(ln) and "skill" in ln.lower()) and ln.strip() not in raw_lines]
    return "\n".join(kept)

def attribute_skill_outcome(skill: SkillContract | None, *, triggered: bool, trajectory_text: str = "",
                            probe_ran: bool = False, falsified_early: bool = False, passed: bool = False) -> str:
    """SkillPlumber 4-state mechanical attribution (`SKILL_OUTCOMES`), immune to `SKILL.md` inspection/YAML echoes."""
    if skill is None or not triggered: return "not_triggered"  # noqa: E701
    stems = tuple(Path(t).stem.lower() for t in skill.tools_used if Path(t).stem)
    markers = tuple(dict.fromkeys(m for m in (skill.skill_id.lower(), *stems, "skill.md probe") if m))
    events, raw_lines = [], []
    for raw in trajectory_text.splitlines():
        s = raw.strip()
        if s.startswith("{"):
            try:
                if isinstance(ev := json.loads(s), dict) and ("type" in ev or "event" in ev): events.append(ev); continue  # noqa: E701, E702
            except Exception: pass  # noqa: E701
        if s: raw_lines.append(raw)  # noqa: E701
    traj_eng = traj_fals = ran_probe_cmd = False
    msg_buf: list[str] = []
    for ev in events:
        if str(ev.get("type") or "") in ("item.started", "thread.started", "turn.started"): continue  # noqa: E701
        item = ev.get("item") if isinstance(ev.get("item"), Mapping) else ev
        itype = str(item.get("type") or ev.get("type") or "").lower()
        if itype in ("read_file", "file_read"): continue  # noqa: E701
        if itype == "command_execution":
            cmd, out = str(item.get("command") or ""), str(item.get("aggregated_output") or item.get("output") or "")
            clow = cmd.lower()
            if (_INSPECT_CMD_RE.match(cmd) and "skill" in clow and not _EXEC_CMD_RE.search(clow)) or ("skill.md" in clow and ("open(" in clow or "read_text" in clow) and not any(st in clow for st in stems)):
                continue
            if _EXEC_CMD_RE.search(clow) or any(st in clow for st in stems):
                c_cmd, c_out = _scrub_skill_echo(cmd, skill).lower(), _scrub_skill_echo(out, skill).lower()
                if any(m in c_cmd or m in c_out for m in markers): traj_eng = True  # noqa: E701
                if "probe" in c_cmd: ran_probe_cmd = True  # noqa: E701
                if _FALSIFY_SIG_RE.search(c_out): traj_fals = True  # noqa: E701
        elif itype in ("agent_message", "reasoning", "message"):
            msg_buf.append(_scrub_skill_echo(str(item.get("text") or item.get("content") or ""), skill))
    if msg_buf:
        m_low = "\n".join(msg_buf).lower()
        if ran_probe_cmd and (skill.skill_id.lower() in m_low or not stems): traj_eng = True  # noqa: E701
        if _FALSIFY_SIG_RE.search(m_low): traj_fals = True  # noqa: E701
    if raw_lines:
        c_raw = _scrub_skill_echo("\n".join(raw_lines), skill).lower()
        traj_eng = traj_eng or bool(c_raw and any(m in c_raw for m in markers))
        traj_fals = traj_fals or bool(c_raw and _FALSIFY_SIG_RE.search(c_raw))
    engaged = bool(probe_ran or falsified_early or traj_eng)
    if falsified_early or (engaged and not passed and traj_fals): return "falsified_cleanly"  # noqa: E701
    return "adopted_and_helped" if (engaged and passed) else "ignored"

def _alpha_fingerprint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, int] | None:
    node = copy.deepcopy(fn)
    if len(node.body) > 1 and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:]
    if sum(1 for _ in ast.walk(node)) < 8: return None  # noqa: E701
    pos_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    all_args = [*pos_args, *(a for a in (node.args.vararg, node.args.kwarg) if a is not None)]
    lmap = {name: f"v{i}" for i, name in enumerate(dict.fromkeys(a.arg for a in all_args))}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store): lmap.setdefault(sub.id, f"v{len(lmap)}")  # noqa: E701
    for a in all_args: a.arg, a.annotation = lmap[a.arg], None  # noqa: E701
    node.name, node.returns, node.decorator_list = "_fn", None, []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in lmap: sub.id = lmap[sub.id]  # noqa: E701
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool): sub.value = 0  # noqa: E701
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode("utf-8")).hexdigest()[:16], len(pos_args)

def detect_compilable_scratch_cluster(scratch_files: Sequence[Path], *, min_occurrences: int = 3) -> list[dict[str, Any]]:
    """Detect AST-isomorphic helper functions rewritten across `>= min_occurrences` scratch Python scripts."""
    clusters: dict[str, dict[str, Any]] = {}
    for p in (Path(x) for x in scratch_files if Path(x).is_file()):
        try: tree = ast.parse(src := p.read_text(encoding="utf-8"), filename=str(p))  # noqa: E701
        except (OSError, SyntaxError): continue  # noqa: E701
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in ("self_test", "main") and (fp_info := _alpha_fingerprint(node)):
                rec = clusters.setdefault(fp_info[0], {"files": [], "names": [], "arity": fp_info[1], "source": ast.get_source_segment(src, node) or ""})
                rec["files"] = list(dict.fromkeys([*rec["files"], str(p)]))
                rec["names"] = list(dict.fromkeys([*rec["names"], node.name]))
    ready = [{"fingerprint": fp, "suggested_tool_name": r["names"][0], "function_names": r["names"], "occurrence_count": len(r["files"]),
              "files": r["files"], "arity": r["arity"], "representative_source": r["source"]}
             for fp, r in clusters.items() if len(r["files"]) >= max(1, int(min_occurrences))]
    return sorted(ready, key=lambda r: (-int(r["occurrence_count"]), str(r["suggested_tool_name"]), str(r["fingerprint"])))

def slim_skill_after_tool_compile(skill_md: str, tool_rel_path: str, call_hint: str) -> str:
    """Reverse-Slimming Rule: replace verbose procedural `hypothesis` prose with crisp compiled `tools/` pointer."""
    f = _extract_skill_fields(skill_md)
    nt = tool_rel_path.strip().lstrip("./")
    nt = nt if nt.startswith("tools/") else f"tools/{Path(nt).name}"
    tools = ", ".join(dict.fromkeys([*_parse_items(f.get("tools_used", "")), nt]))
    prov = ", ".join(_parse_items(f.get("provenance", "")) or ("compiled-tool-0",))
    hint = call_hint.strip() or f"import {Path(nt).stem}"
    return "\n".join([
        "---", f"skill_id: {f['skill_id']}", f"title: {f['title']}", f"when: {_clean_scalar(f.get('when', 'True'))}",
        f"falsify_if: {_clean_scalar(f.get('falsify_if', 'probe_margin > 0'))}", f"provenance: [{prov}]", f"tools_used: [{tools}]",
        "---", "## Hypothesis", f"Invoke compiled `{nt}` (`{hint}`) as an append-only probe; unbind on `falsify_if`.",
    ]) + "\n"
