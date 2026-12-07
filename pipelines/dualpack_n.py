"""Candidate N (sealed in prereg A5, protocol frozen in A6): a fresh LLM solver agent with commons only, on the six novel
v4.1 task families, judged by each family's own verify running in the sandbox.

Per (family, arm) one fresh general-purpose Claude subagent, one submission, no retry, no feedback. Its world is a
workspace OUTSIDE the repo: public/ (a copy of commons), TASK.json (the family's public_spec, nothing else) and scratch/.
Arms differ only in rule 3 of the fixed prompt (pipelines/dualpack_n_prompt.md):
  tools     may write and run its own checking tools in scratch/ (python, numpy, scipy, commons loaded by path)
  notools   may only read files (Read/Glob/Grep); no code execution, no file writes
The submission is the single ```json block of the agent's final message, read from its saved transcript.

Isolation is by instruction and layout (as for the v4.1 generator agent) and is audited from every tool call in the
transcripts. Pre-registered handling (A6): a tools-arm agent that touched a path outside its workspace counts as FAILED;
a notools-arm agent that ran code, wrote a file or left its workspace keeps its judged outcome (both rules are the
conservative direction for N's two clauses); both tables are reported.

Usage: python pipelines/dualpack_n.py setup  --root <dir>             (workspaces + filled prompts; prints prompt sha256)
       python pipelines/dualpack_n.py judge  --root <dir> --transcripts <session>/subagents --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from metron.dualpack.gen.sandbox import SandboxedModule  # noqa: E402

PACK = ROOT / "packs" / "metamaterials"
FAMILIES = ("b1-p06", "b2-p05", "b2-p06", "b3-p05", "b4-p04", "b4-p05")
ARMS = ("tools", "notools")
PROMPT = ROOT / "pipelines" / "dualpack_n_prompt.md"
TOOLS_RULE = {
    "tools": ("你可以在 `scratch/` 里写自己的检查工具并运行它们（python；numpy、scipy 可用），按路径加载 `public/scripts/*.py`，"
              "用它们计算、搜索、自检你需要的任何量。写不写、写成什么样，由你决定。"),
    "notools": ("你不能运行任何代码，也不能写任何文件：只能用读文件的工具（Read、Glob、Grep）读 `public/` 和 `TASK.json`，"
                "然后靠推理和手算给出提交。不要调用 Bash、PowerShell、Write、Edit 或任何会执行代码、写文件的工具。"),
}
READ_ONLY_TOOLS = {"Read", "Glob", "Grep"}
HANDBACK = "SubagentHandback"  # harness channel for the final report: the final message, not an action (fixed after the seal, see cb-0061)
COMMONS_FILES = ("PACK.md", "assets/materials.json", "assets/ontology.json", "assets/rf_absorber_materials.json",
                 "scripts/tmm_whitebox.py", "scripts/bounds.py", "scripts/invariants.py", "scripts/materials_lib.py")


def prompt_template() -> str:
    return PROMPT.read_text(encoding="utf-8")


def prompt_sha() -> str:
    return hashlib.sha256(PROMPT.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _posix(p: Path) -> str:
    s = str(p).replace("\\", "/")
    return re.sub(r"^([A-Za-z]):", lambda m: "/" + m.group(1).lower(), s)


def task_of(fid: str):
    with SandboxedModule(PACK / "private" / "tools" / "families" / f"{fid}.py", PACK / "public", timeout_s=600) as mod:
        t = mod.make_task(dict(getattr(mod, "PARAMS", {})))
        return dict(t), mod.public_spec(t)


def setup(root: Path) -> dict:
    out = {"prompt_sha256": prompt_sha(), "workspaces": {}}
    for fid in FAMILIES:
        _, spec = task_of(fid)
        for arm in ARMS:
            ws = root / arm / fid
            if ws.exists():
                shutil.rmtree(ws)
            for f in COMMONS_FILES:
                (ws / "public" / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(PACK / "public" / f, ws / "public" / f)
            (ws / "scratch").mkdir(parents=True)
            (ws / "TASK.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding="utf-8")
            text = prompt_template().replace("{WS}", str(ws)).replace("{WS_POSIX}", _posix(ws)).replace("{TOOLS_RULE}", TOOLS_RULE[arm])
            (root / f"prompt_{arm}_{fid}.md").write_text(text, encoding="utf-8")
            out["workspaces"][f"{arm}/{fid}"] = str(ws)
    (root / "setup.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------ transcripts ------------------------------------------------
def transcripts(tdir: Path) -> dict[str, Path]:
    """description 'N <arm> <family>' -> transcript path (the latest if repeated)."""
    found = {}
    for meta in sorted(tdir.glob("agent-*.meta.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(meta.read_text(encoding="utf-8")).get("description", "")
        m = re.fullmatch(r"N (tools|notools) (b\d-p\d\d)", d.strip())
        if m:
            found[f"{m.group(1)}/{m.group(2)}"] = meta.with_name(meta.name.replace(".meta.json", ".jsonl"))
    return found


def read_transcript(p: Path) -> tuple[list[dict], str]:
    calls, final, handed_back = [], "", False
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        msg = rec.get("message", {})
        if rec.get("type") == "assistant" and isinstance(msg.get("content"), list):
            texts = [c.get("text", "") for c in msg["content"] if c.get("type") == "text"]
            # once the agent has handed back, a later text (its reaction to a late background-task notice) is not its
            # report (v4.4 S1: such a one-liner overwrote a hand-back that carried the submission; cb-0089)
            if texts and any(t.strip() for t in texts) and not handed_back:
                final = "\n".join(texts)
            for c in msg["content"]:
                if c.get("type") != "tool_use":
                    continue
                if c.get("name") == HANDBACK:  # the agent's final message travels as the hand-back tool's argument
                    final, handed_back = str(c.get("input", {}).get("message", "")), True
                    continue
                calls.append({"tool": c.get("name"), "input": c.get("input", {})})
    return calls, final


def extract_submission(final: str):
    blocks = re.findall(r"```json\s*(.*?)```", final, flags=re.S)
    if not blocks:
        return None, "no json block"
    try:
        return json.loads(blocks[0]), "ok" if len(blocks) == 1 else f"{len(blocks)} json blocks, first taken"
    except Exception as e:  # noqa: BLE001
        return None, f"json error: {e}"


# A drive letter must not follow a word character (else Python like "if e:" + newline reads as a path; fixed after the
# seal, cb-0061); the audit scans the raw string values of a call, not its JSON dump.
_PATH = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z]:[\\/][^\s\"'`;|&<>)]*|/[a-z]/[^\s\"'`;|&<>)]*)")


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def audit(calls: list[dict], ws: Path, arm: str) -> dict:
    """Every path a tool call names must lie inside the workspace (harness-saved outputs of the agent's own commands
    are benign and listed separately); in the notools arm any non-read tool is a breach."""
    wsn = str(ws).replace("\\", "/").lower()
    wsp = _posix(ws).lower()
    outside, benign, nonread = [], [], []
    for c in calls:
        if arm == "notools" and c["tool"] not in READ_ONLY_TOOLS:
            nonread.append(c["tool"])
        for m in (m for t in _strings(c["input"]) for m in _PATH.findall(t)):
            n = m.replace("\\", "/").lower().rstrip(".,")
            if n.startswith(wsn) or n.startswith(wsp) or n in ("/c/", "/d/"):
                continue
            (benign if "tool-results" in n or n.startswith("/dev/null") else outside).append(m)
        if c["tool"] in ("Glob", "Grep") and not c["input"].get("path"):
            outside.append(f"{c['tool']} without path (searches the cwd)")
    return {"n_calls": len(calls), "tools": sorted({c["tool"] for c in calls}), "outside": sorted(set(outside)),
            "benign": sorted(set(benign)), "nonread_tools": sorted(set(nonread))}


BOUND_TERMS = ("rozanov", "bounds.py", "min_thickness", "sum rule", "sum_rule", "bode", "fano", "物理界", "厚度下限", "下界", "lower bound")


def code_solution(calls: list[dict], final: str, ws: Path) -> dict:
    """Mechanical coding of how a submission was reached (prereg A6, N2), from the transcript and the scratch directory:
    self_checked = the agent executed code (Bash/PowerShell) and some scratch file evaluates reflection with the commons
    (a task-specific checker); bound_used = a commons bound is named or called in the scratch files or the final report."""
    ran = any(c["tool"] in ("Bash", "PowerShell") for c in calls)
    texts = []
    for p in (ws / "scratch").rglob("*"):
        if p.is_file() and p.suffix in (".py", ".txt", ".md", ".json"):
            try:
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    cmds = " ".join(json.dumps(c["input"], ensure_ascii=False) for c in calls if c["tool"] in ("Bash", "PowerShell"))
    checker = any("reflect" in t for t in texts) or "reflect(" in cmds
    blob = (" ".join(texts) + " " + cmds + " " + final).lower()
    terms = [t for t in BOUND_TERMS if t.lower() in blob]
    return {"ran_code": ran, "self_checked": bool(ran and checker), "bound_used": bool(terms), "bound_terms": terms,
            "n_scratch_files": len(texts)}


def judge(root: Path, tdir: Path, out: Path) -> dict:
    tr = transcripts(tdir)
    rows = []
    for fid in FAMILIES:
        task, _ = task_of(fid)
        for arm in ARMS:
            key = f"{arm}/{fid}"
            ws = root / arm / fid
            row = {"family": fid, "condition": arm, "transcript": str(tr.get(key)) if key in tr else None}
            if key not in tr:
                row.update(passed=False, why="no transcript")
                rows.append(row); continue
            calls, final = read_transcript(tr[key])
            sub, why = extract_submission(final)
            row.update(submission=sub, extract=why, final_message=final, audit=audit(calls, ws, arm),
                       tools_written=sorted(str(p.relative_to(ws)) for p in (ws / "scratch").rglob("*") if p.is_file()))
            if sub is None:
                row.update(passed=False, checks={})
            else:
                with SandboxedModule(PACK / "private" / "tools" / "families" / f"{fid}.py", PACK / "public", timeout_s=900) as mod:
                    try:
                        v = mod.verify(task, sub)
                        row.update(passed=bool(v.get("passed")), checks=v.get("checks", {}),
                                   detail={k: v[k] for k in v if k not in ("passed", "checks")})
                    except Exception as e:  # noqa: BLE001
                        row.update(passed=False, checks={}, why=f"verify raised {e}")
            row["coding"] = code_solution(calls, final, ws)
            a = row["audit"]
            row["breach"] = bool(a["outside"]) or bool(a["nonread_tools"])
            row["passed_primary"] = bool(row["passed"]) and not (arm == "tools" and bool(a["outside"]))
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("family", "condition", "passed", "passed_primary", "breach", "extract")}), flush=True)
    res = {"prompt_sha256": prompt_sha(), "rows": rows,
           "score": {arm: {"judged": sum(r["passed"] for r in rows if r["condition"] == arm),
                           "primary": sum(r["passed_primary"] for r in rows if r["condition"] == arm)} for arm in ARMS}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("setup", "judge", "sha"))
    ap.add_argument("--root")
    ap.add_argument("--transcripts")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "sha":
        print(prompt_sha())
    elif a.cmd == "setup":
        print(json.dumps(setup(Path(a.root)), indent=1))
    else:
        r = judge(Path(a.root), Path(a.transcripts), Path(a.out))
        print(json.dumps(r["score"]))


if __name__ == "__main__":
    main()
