"""Zero-Glue General Automated Outer-Harness Driver (Metron v0.7.1).

100% domain-agnostic driver eliminating bespoke per-problem glue scripts:
  - `CLIExecSolverAdapter`   : executes any external agent CLI (Codex / custom command
                               template) inside an isolated scratch sandbox, parses JSONL
                               token/cost telemetry, and returns a dict compatible with
                               both `MetronDomainTaskEnv` and `GenericStreamTaskEnv`.
  - `CLIExecMetaProposer`    : implements `MetaProposer` protocol with strict anti-leakage
                               serialization (NEVER leaks held-out val/test tasks),
                               strict single-factor `HarnessMutation` JSON validation,
                               and honest `meta_evolver_tokens` billing.
  - `run_automated_outer_loop`: turnkey zero-glue entry point wiring `MetronDomainTaskEnv`,
                                `OuterHarnessEngine`, `ParetoArchive`, `ZoneBToolLibrary`,
                                unified Zone C `JournalStore`, and `SDPO` export.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.scientist import PaperBaselineAnchor
from metron.core.spi import DomainPack
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import AdmissionStatus, AssessmentRole, EvidenceSource, Spec
from metron.outer.archive import ParentSelectStrategy
from metron.outer.bundle import (
    ALL_MUTATION_AXES,
    DEFAULT_SOLVE_PY,
    _AXIS_ALLOWED_PAYLOAD_KEYS,
    CompiledContext,
    HarnessBundle,
    HarnessMutation,
    _sanitize_target,
    _validate_payload_keys,
)
from metron.outer.diagnose import BottleneckDiagnosis
from metron.outer.engine import MetaProposer, OuterHarnessEngine
from metron.outer.metrics import RegressionBudget
from metron.outer.protocol import (
    EpisodeCost,
    MetronDomainTaskEnv,
    OuterTask,
)


def _substitute_placeholders(text: str, variables: Mapping[str, str]) -> str:
    """Replace only known `{key}` placeholders so arbitrary JSON/Python braces stay intact."""
    out = text
    for key, val in variables.items():
        token = "{" + key + "}"
        if token in out:
            out = out.replace(token, val)
    return out


def render_command_template(
    cmd_template: str | Sequence[str],
    variables: Mapping[str, str],
) -> list[str]:
    """Tokenize and substitute known placeholders without shell injection or brace errors."""
    if isinstance(cmd_template, str):
        tokens = shlex.split(cmd_template)
    elif isinstance(cmd_template, Sequence) and not isinstance(cmd_template, (bytes, bytearray)):
        tokens = [str(tok) for tok in cmd_template]
    else:
        raise TypeError(f"cmd_template must be str or Sequence[str], got {type(cmd_template).__name__}")
    if not tokens:
        raise ValueError("cmd_template produced an empty command.")
    return [_substitute_placeholders(tok, variables) for tok in tokens]


def build_codex_exec_command(
    *,
    prompt: str,
    agent_work: Path,
    output_file: Path,
    codex_bin: str | Path = "codex",
    codex_profile: str | None = None,
    model: str | None = None,
    mcp_workspace: Path | None = None,
    domain_pack_id: str | None = None,
    session_id: str = "metron-outer-agent",
    python_bin: str | Path | None = None,
    tool_library: str | Path | None = None,
    extra_config: Sequence[str] = (),
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a hermetic external Codex CLI invocation wired to `metron mcp`."""
    cmd: list[str] = [str(codex_bin)]
    if codex_profile:
        cmd.extend(["--profile", str(codex_profile)])
    if model:
        cmd.extend(["-m", str(model)])
    cmd.extend(
        [
            "exec",
            "--approve-for-me",
            "-C",
            str(agent_work.resolve()),
            "--skip-git-repo-check",
            "--ephemeral",
            "--trust",
            "--json",
            "-o",
            str(output_file.resolve()),
        ]
    )
    if mcp_workspace is not None and domain_pack_id:
        # Preserve virtualenv symlink path (do NOT .resolve() out of .venv/bin/python!)
        py_exec = os.path.abspath(str(python_bin if python_bin else sys.executable))
        mcp_args = [
            "-m",
            "metron.cli",
            "mcp",
            "--workspace",
            str(mcp_workspace.resolve()),
            "--domain",
            str(domain_pack_id),
            "--session-id",
            str(session_id),
            "--role",
            "agent",
            "--candidate-root",
            str(agent_work.resolve()),
        ]
        if tool_library is not None:
            mcp_args.extend(["--tool-library", str(Path(tool_library).resolve())])
        cmd.extend(
            [
                "-c",
                f'mcp_servers.metron.command="{py_exec}"',
                "-c",
                f"mcp_servers.metron.args={json.dumps(mcp_args)}",
            ]
        )
    for cfg in extra_config:
        cmd.extend(["-c", str(cfg)])
    cmd.extend(str(a) for a in extra_args)
    cmd.append(prompt)
    return cmd


def _coerce_nonneg_int(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return 0
    return max(0, iv)


def parse_cli_jsonl_telemetry(stdout_text: str) -> dict[str, Any]:
    """Parse JSONL/JSON CLI output for token/cost telemetry, turns, tool calls, and payloads."""
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_output_tokens = 0
    meta_evolver_tokens = 0
    n_turns = 0
    mcp_tool_calls = 0
    shell_commands = 0
    errors: list[str] = []
    agent_messages: list[str] = []
    parsed_payloads: list[dict[str, Any]] = []
    saw_usage = False

    def _consume_usage(u: Mapping[str, Any]) -> None:
        nonlocal input_tokens, cached_input_tokens, output_tokens, reasoning_output_tokens
        nonlocal meta_evolver_tokens, saw_usage
        if any(
            k in u
            for k in (
                "input_tokens",
                "output_tokens",
                "prompt_tokens",
                "completion_tokens",
                "meta_evolver_tokens",
                "total_tokens",
            )
        ):
            saw_usage = True
        in_tok = _coerce_nonneg_int(u.get("input_tokens", u.get("prompt_tokens", 0)))
        out_tok = _coerce_nonneg_int(u.get("output_tokens", u.get("completion_tokens", 0)))
        input_tokens += in_tok
        output_tokens += out_tok
        cached_input_tokens += _coerce_nonneg_int(u.get("cached_input_tokens", 0))
        reasoning_output_tokens += _coerce_nonneg_int(u.get("reasoning_output_tokens", 0))
        meta_evolver_tokens += _coerce_nonneg_int(u.get("meta_evolver_tokens", 0))
        if in_tok == 0 and out_tok == 0 and "total_tokens" in u:
            tot = _coerce_nonneg_int(u.get("total_tokens", 0))
            output_tokens += tot

    # Try full-document JSON object first (e.g. pretty-printed JSON stdout)
    stripped = stdout_text.strip()
    lines_to_parse: list[str]
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            doc = json.loads(stripped)
            if isinstance(doc, dict):
                lines_to_parse = [json.dumps(doc)]
            else:
                lines_to_parse = stdout_text.splitlines()
        except json.JSONDecodeError:
            lines_to_parse = stdout_text.splitlines()
    else:
        lines_to_parse = stdout_text.splitlines()

    for line in lines_to_parse:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        etype = ev.get("type")
        if etype == "error":
            errors.append(str(ev.get("message", ev.get("error", ""))))
            continue
        if etype == "turn.completed":
            n_turns += 1
            if isinstance(ev.get("usage"), Mapping):
                _consume_usage(ev["usage"])
            continue
        if etype == "item.completed":
            item = ev.get("item")
            if isinstance(item, Mapping):
                itype = item.get("type")
                if itype == "agent_message":
                    msg = item.get("text", item.get("content", ""))
                    if isinstance(msg, str) and msg.strip():
                        agent_messages.append(msg)
                elif itype == "mcp_tool_call":
                    mcp_tool_calls += 1
                elif itype == "command_execution":
                    shell_commands += 1
            continue
        if etype in ("result", "response.completed", "usage"):
            if isinstance(ev.get("usage"), Mapping):
                _consume_usage(ev["usage"])
            res_text = ev.get("result", ev.get("text"))
            if isinstance(res_text, str) and res_text.strip():
                agent_messages.append(res_text)
            elif isinstance(res_text, Mapping):
                parsed_payloads.append(dict(res_text))
            continue

        # Generic JSON payload line emitted by a CLI or script
        if isinstance(ev.get("usage"), Mapping):
            _consume_usage(ev["usage"])
        elif any(k in ev for k in ("input_tokens", "output_tokens", "meta_evolver_tokens")):
            _consume_usage(ev)
        parsed_payloads.append(ev)

    total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "total_tokens": total_tokens,
        "meta_evolver_tokens": meta_evolver_tokens,
        "saw_usage": saw_usage,
        "n_turns": n_turns,
        "mcp_tool_calls": mcp_tool_calls,
        "shell_commands": shell_commands,
        "errors": errors,
        "last_agent_message": agent_messages[-1] if agent_messages else "",
        "parsed_payloads": parsed_payloads,
    }


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object dict from raw text or fenced markdown blocks."""
    s = (text or "").strip()
    if not s:
        return None
    try:
        direct = json.loads(s)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    # Check fenced code blocks (prefer last valid JSON dict block)
    fenced_dicts: list[dict[str, Any]] = []
    idx = 0
    while True:
        start = s.find("```", idx)
        if start == -1:
            break
        nl = s.find("\n", start + 3)
        if nl == -1:
            break
        end = s.find("```", nl + 1)
        if end == -1:
            break
        block = s[nl + 1 : end].strip()
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                fenced_dicts.append(obj)
        except json.JSONDecodeError:
            pass
        idx = end + 3
    if fenced_dicts:
        return fenced_dicts[-1]

    # Scan for balanced JSON objects using raw_decode
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    pos = 0
    while True:
        brace = s.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(s, brace)
            if isinstance(obj, dict):
                found.append(obj)
            pos = max(brace + 1, end_idx)
        except json.JSONDecodeError:
            pos = brace + 1
    return found[-1] if found else None


def _bundle_inventory(bundle: HarnessBundle) -> dict[str, Any]:
    """Build a compact, domain-agnostic inventory of Inner-Harness bundle H_k."""
    always_text = bundle.read_always()
    triggers = bundle.load_triggers()
    episodic = bundle.load_episodic()
    tools = bundle.load_tools_index()
    lib_modules = bundle.list_lib_modules()
    lib_sources: dict[str, str] = {}
    for mod in lib_modules[:8]:
        src_path = bundle.lib_dir / f"{mod}.py"
        if src_path.is_file():
            txt = src_path.read_text(encoding="utf-8", errors="replace")
            lib_sources[mod] = txt[:5000] + ("\n# ...[truncated]" if len(txt) > 5000 else "")
    solve_src = ""
    if bundle.solve_path.is_file():
        stxt = bundle.solve_path.read_text(encoding="utf-8", errors="replace")
        solve_src = stxt[:4000] + ("\n# ...[truncated]" if len(stxt) > 4000 else "")
    return {
        "always_chars": len(always_text),
        "max_always_chars": bundle.max_always_chars,
        "always_text": always_text[: bundle.max_always_chars],
        "lib_modules": lib_modules,
        "lib_module_sources": lib_sources,
        "solve_py_source": solve_src,
        "tools_index": [t.to_dict() for t in tools],
        "triggers": [
            {
                "trigger_id": c.trigger_id,
                "match_domains": list(c.match_domains),
                "match_faults": list(c.match_faults),
                "match_keywords": list(c.match_keywords),
                "hits": c.hits,
                "body_chars": len(c.body),
                "body": c.body[:1500],
            }
            for c in triggers
        ],
        "episodic_count": len(episodic),
        "episodic_recent": [e.to_dict() for e in episodic[-10:]],
    }


def serialize_meta_proposer_input(
    bundle: HarnessBundle,
    diagnosis: BottleneckDiagnosis,
    failed_mutations: Sequence[Mapping[str, Any]],
    allowed_axes: Sequence[str],
) -> dict[str, Any]:
    """Serialize ONLY allowed Meta-Proposer inputs (NEVER leaking held-out val/test tasks)."""
    sanitized_failed: list[dict[str, Any]] = []
    for item in list(failed_mutations)[-20:]:
        if not isinstance(item, Mapping):
            continue
        sanitized_failed.append(
            {
                "step_index": item.get("step_index"),
                "base_gen_id": item.get("base_gen_id"),
                "base_bundle_digest": item.get("base_bundle_digest"),
                "mutation_axis": item.get("mutation_axis"),
                "mutation_target": item.get("mutation_target"),
                "summary": item.get("summary"),
                "reason": item.get("reason"),
                "regression_violations": list(item.get("regression_violations") or ()),
            }
        )

    eff_allowed = [str(a) for a in allowed_axes]
    return {
        "bundle_manifest": bundle.manifest.to_dict(),
        "bundle_inventory": _bundle_inventory(bundle),
        "diagnosis": diagnosis.to_dict(),
        "failed_mutations": sanitized_failed,
        "allowed_axes": eff_allowed,
        "multifidelity_residual_summary": (
            dict(diagnosis.multifidelity_residual_summary)
            if diagnosis.multifidelity_residual_summary is not None
            else None
        ),
        "axis_payload_schemas": {
            axis: sorted(_AXIS_ALLOWED_PAYLOAD_KEYS[axis])
            for axis in eff_allowed
            if axis in _AXIS_ALLOWED_PAYLOAD_KEYS
        },
    }


def parse_and_validate_mutation(
    raw_output: str | Mapping[str, Any] | None,
    allowed_axes: Sequence[str],
) -> HarnessMutation | None:
    """Strictly parse and validate ONE single-factor `HarnessMutation` JSON object."""
    if raw_output is None:
        return None
    if isinstance(raw_output, Mapping):
        obj: dict[str, Any] | None = dict(raw_output)
    elif isinstance(raw_output, str):
        obj = extract_json_object(raw_output)
        if obj is None:
            raise ValueError("Meta-proposer output did not contain a valid JSON object.")
    else:
        raise ValueError(f"Unsupported meta-proposer output type: {type(raw_output).__name__}")

    if "mutation" in obj:
        inner = obj["mutation"]
        if inner is None:
            return None
        if not isinstance(inner, Mapping):
            raise ValueError("'mutation' field must be a JSON object or null.")
        obj = dict(inner)

    if obj.get("noop") is True or str(obj.get("action", "")).lower() == "noop":
        return None

    axis = obj.get("mutation_axis")
    if not isinstance(axis, str) or axis not in ALL_MUTATION_AXES:
        raise ValueError(
            f"Invalid or missing 'mutation_axis': {axis!r}. Allowed global axes: {sorted(ALL_MUTATION_AXES)}."
        )
    allowed_set = set(str(a) for a in allowed_axes)
    if axis not in allowed_set:
        raise ValueError(
            f"Disallowed 'mutation_axis' {axis!r}: not in bottleneck-routed allowed_axes {sorted(allowed_set)}."
        )

    target = obj.get("mutation_target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Missing or non-string 'mutation_target'.")
    clean_target = _sanitize_target(target)

    summary = obj.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Missing or non-string 'summary'.")

    payload = obj.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("'payload' must be a JSON object.")

    raw_refs = obj.get("evidence_refs", ())
    if isinstance(raw_refs, (str, bytes)) or not isinstance(raw_refs, Sequence):
        raise ValueError("'evidence_refs' must be a JSON array of strings.")
    evidence_refs = tuple(str(r) for r in raw_refs)

    mutation = HarnessMutation(
        mutation_axis=axis,  # type: ignore[arg-type]
        mutation_target=clean_target,
        summary=summary.strip(),
        payload=dict(payload),
        evidence_refs=evidence_refs,
    )
    _validate_payload_keys(mutation)
    return mutation


class CLIExecSolverAdapter:
    """Domain-agnostic external agent CLI adapter for `MetronDomainTaskEnv` & `GenericStreamTaskEnv`.

    Executes any configured external agent CLI (Codex CLI wired to `metron mcp` with
    `--candidate-root <agent_work>` and `--tool-library <db>`, OR any custom command template)
    inside an isolated `agent_work` scratch sandbox, parses JSONL token/cost telemetry, and
    returns an outcome payload dict compatible with both environment contracts.
    """

    def __init__(
        self,
        cmd_template: str | Sequence[str] | None = None,
        *,
        codex_bin: str | Path = "codex",
        codex_profile: str | None = None,
        model: str | None = None,
        python_bin: str | Path | None = None,
        tool_library: str | Path | None = None,
        timeout_sec: float = 600.0,
        env_overrides: Mapping[str, str] | None = None,
        extra_args: Sequence[str] = (),
        codex_extra_config: Sequence[str] = (),
        candidate_filename: str = "best_candidate.json",
        pass_prompt_via_stdin: bool = False,
    ) -> None:
        if float(timeout_sec) <= 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        self.cmd_template = cmd_template
        self.codex_bin = str(codex_bin)
        self.codex_profile = codex_profile
        self.model = model
        self.python_bin = str(python_bin) if python_bin is not None else sys.executable
        self.tool_library = Path(tool_library).resolve() if tool_library is not None else None
        self.timeout_sec = float(timeout_sec)
        self.env_overrides = dict(env_overrides or {})
        self.extra_args = tuple(str(a) for a in extra_args)
        self.codex_extra_config = tuple(str(c) for c in codex_extra_config)
        self.candidate_filename = str(candidate_filename)
        self.pass_prompt_via_stdin = bool(pass_prompt_via_stdin)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Dispatch automatically for `MetronDomainTaskEnv` (6 args) or `GenericStreamTaskEnv` (4 args)."""
        if len(args) == 6:
            harness, spec, task, compiled, bundle, workdir = args
            return self.solve_metron(harness, spec, task, compiled, bundle, Path(workdir))
        if len(args) == 4:
            task, compiled, bundle, workdir = args
            return self.solve_stream(task, compiled, bundle, Path(workdir))
        if "harness" in kwargs and "spec" in kwargs:
            return self.solve_metron(
                kwargs["harness"],
                kwargs["spec"],
                kwargs["task"],
                kwargs["compiled"],
                kwargs["bundle"],
                Path(kwargs["workdir"]),
            )
        if "task" in kwargs and "bundle" in kwargs:
            return self.solve_stream(
                kwargs["task"],
                kwargs["compiled"],
                kwargs["bundle"],
                Path(kwargs["workdir"]),
            )
        raise TypeError(
            "CLIExecSolverAdapter expects either 6 args (harness, spec, task, compiled, bundle, workdir) "
            f"or 4 args (task, compiled, bundle, workdir); got {len(args)} positional args."
        )

    def solve_metron(
        self,
        harness: MetronHarness,
        spec: Spec,
        task: OuterTask,
        compiled: CompiledContext,
        bundle: HarnessBundle,
        workdir: Path,
    ) -> dict[str, Any]:
        return self._execute_sandboxed(
            task=task,
            compiled=compiled,
            bundle=bundle,
            workdir=workdir,
            harness=harness,
            spec=spec,
        )

    def solve_stream(
        self,
        task: OuterTask,
        compiled: CompiledContext,
        bundle: HarnessBundle,
        workdir: Path,
    ) -> dict[str, Any]:
        return self._execute_sandboxed(
            task=task,
            compiled=compiled,
            bundle=bundle,
            workdir=workdir,
            harness=None,
            spec=None,
        )

    def _stage_sandbox(
        self,
        *,
        agent_work: Path,
        candidate_file: Path,
        task: OuterTask,
        compiled: CompiledContext,
        bundle: HarnessBundle,
        spec: Spec | None,
        harness: MetronHarness | None = None,
    ) -> tuple[str, Path]:
        agent_work.mkdir(parents=True, exist_ok=True)
        (agent_work / "compiled_context.md").write_text(
            compiled.rendered_prompt + ("\n" if compiled.rendered_prompt else ""),
            encoding="utf-8",
        )
        (agent_work / "bundle_snapshot.json").write_text(
            json.dumps(
                {
                    "gen_id": bundle.gen_id,
                    "bundle_digest": bundle.bundle_digest,
                    "lib_modules": bundle.list_lib_modules(),
                    "tools_index": [t.to_dict() for t in bundle.load_tools_index()],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        # Mirror evolved code/lib/*.py helpers and solve.py into sandbox without exposing outer engine files
        lib_modules = bundle.list_lib_modules()
        if lib_modules:
            sandbox_lib = agent_work / "bundle_lib"
            sandbox_lib.mkdir(parents=True, exist_ok=True)
            for mod in lib_modules:
                src_mod = bundle.lib_dir / f"{mod}.py"
                if src_mod.is_file():
                    shutil.copy2(src_mod, sandbox_lib / f"{mod}.py")
        has_custom_solve = False
        if bundle.solve_path.is_file():
            solve_text = bundle.solve_path.read_text(encoding="utf-8", errors="replace")
            if solve_text.strip() and solve_text.strip() != DEFAULT_SOLVE_PY.strip():
                (agent_work / "bundle_solve.py").write_text(solve_text, encoding="utf-8")
                has_custom_solve = True

        seed_design = task.metadata.get("starting_design", task.metadata.get("seed_candidate"))
        if isinstance(seed_design, Mapping):
            (agent_work / "starting_design.json").write_text(
                json.dumps(dict(seed_design), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        sections = [
            f"TASK_ID: {task.task_id}",
            f"DOMAIN: {task.domain}",
            f"BUNDLE_GEN: {bundle.gen_id} ({bundle.bundle_digest})",
            f"PROMPT:\n{task.prompt}",
        ]
        if spec is not None:
            sections.append(
                "SPEC_SUMMARY:\n"
                + json.dumps(
                    {
                        "spec_id": spec.spec_id,
                        "spec_digest": spec.spec_digest,
                        "title": spec.title,
                        "objectives": spec.objectives,
                        "constraints": spec.constraints,
                        "robustness_spec": spec.robustness_spec,
                        "budget_limits": spec.budget_limits,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        if compiled.rendered_prompt.strip():
            sections.append(f"INNER_HARNESS_CONTEXT:\n{compiled.rendered_prompt.strip()}")
        if lib_modules:
            sections.append(
                f"AVAILABLE_BUNDLE_LIB_MODULES (importable from ./bundle_lib/): {lib_modules}"
            )
        if has_custom_solve:
            sections.append(
                "EVOLVED_SOLVE_MODULE: ./bundle_solve.py is available in your working directory."
            )
        if harness is not None and getattr(harness, "synced_library_tools", ()):
            preloaded: list[dict[str, Any]] = []
            synced_set = set(harness.synced_library_tools)
            for t in harness.journal.list_tools(domain_pack_id=harness.pack.pack_id):
                if t.tool_digest not in synced_set:
                    continue
                cert = harness.journal.get_latest_certificate(
                    t.tool_digest, zone_c_digest=harness.zone_c_digest
                )
                preloaded.append(
                    {
                        "tool_digest": t.tool_digest,
                        "name": t.name,
                        "tool_kind": t.kind.value,
                        "status": cert.status.value if cert is not None else "unknown",
                        "validity_envelope": dict(cert.validity_envelope) if cert is not None else {},
                    }
                )
            if preloaded:
                sections.append(
                    "PRELOADED_ZONE_B_TOOLS (already TIER1_CALIBRATED in MCP `tool_list` at 0 calibration cost):\n"
                    + json.dumps(preloaded, indent=2, sort_keys=True)
                )
        sections.append(
            f"DELIVERABLE: Write your final verified candidate JSON to '{candidate_file.name}' "
            "inside your working directory (or emit a JSON object on stdout)."
        )
        prompt_text = "\n\n".join(sections) + "\n"
        prompt_file = agent_work / "task_prompt.txt"
        prompt_file.write_text(prompt_text, encoding="utf-8")
        return prompt_text, prompt_file

    def _execute_sandboxed(
        self,
        *,
        task: OuterTask,
        compiled: CompiledContext,
        bundle: HarnessBundle,
        workdir: Path,
        harness: MetronHarness | None,
        spec: Spec | None,
    ) -> dict[str, Any]:
        ep_root = Path(workdir).resolve()
        ep_root.mkdir(parents=True, exist_ok=True)
        agent_work = ep_root / "agent_work"
        # Physically isolate agent_work OUTSIDE harness.workspace so MCP --candidate-root
        # never triggers Zone C workspace-read rejection and agent cannot browse Zone C SQLite.
        if harness is not None:
            ws_res = Path(harness.workspace).resolve()
            try:
                agent_work.resolve().relative_to(ws_res)
                agent_work = ep_root.parent / f"{ep_root.name}_agent_work"
            except ValueError:
                pass
        candidate_file = agent_work / self.candidate_filename
        output_file = ep_root / "agent_final_output.txt"
        events_file = ep_root / "agent_events.jsonl"
        stderr_file = ep_root / "agent_stderr.log"

        prompt_text, prompt_file = self._stage_sandbox(
            agent_work=agent_work,
            candidate_file=candidate_file,
            task=task,
            compiled=compiled,
            bundle=bundle,
            spec=spec,
            harness=harness,
        )

        eff_tool_lib: Path | None = self.tool_library
        if eff_tool_lib is None and harness is not None and harness.tool_library is not None:
            dbp = getattr(harness.tool_library, "db_path", None)
            if dbp is not None and str(dbp) != ":memory:":
                eff_tool_lib = Path(dbp).resolve()

        variables = {
            "prompt_file": str(prompt_file),
            "output_file": str(output_file),
            "candidate_file": str(candidate_file),
            "agent_work": str(agent_work),
            "workspace": str(harness.workspace) if harness is not None else str(ep_root),
            "spec_digest": spec.spec_digest if spec is not None else "",
            "domain": harness.pack.pack_id if harness is not None else task.domain,
            "tool_library": str(eff_tool_lib) if eff_tool_lib is not None else "",
            "python_bin": self.python_bin,
            "bundle_dir": str(bundle.root_dir),
            "task_id": task.task_id,
            "prompt": prompt_text,
        }

        if self.cmd_template is not None:
            cmd = render_command_template(self.cmd_template, variables)
        else:
            cmd = build_codex_exec_command(
                prompt=prompt_text,
                agent_work=agent_work,
                output_file=output_file,
                codex_bin=self.codex_bin,
                codex_profile=self.codex_profile,
                model=self.model,
                mcp_workspace=harness.workspace if harness is not None else None,
                domain_pack_id=harness.pack.pack_id if harness is not None else None,
                session_id=f"{bundle.gen_id}-{task.task_id}",
                python_bin=self.python_bin,
                tool_library=eff_tool_lib,
                extra_config=self.codex_extra_config,
                extra_args=self.extra_args,
            )

        sub_env = dict(os.environ)
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_env["METRON_AGENT_WORK"] = str(agent_work)
        sub_env["METRON_CANDIDATE_FILE"] = str(candidate_file)
        sub_env["METRON_OUTPUT_FILE"] = str(output_file)
        sub_env["METRON_PROMPT_FILE"] = str(prompt_file)
        sub_env["METRON_TASK_ID"] = task.task_id
        sub_env["METRON_DOMAIN"] = variables["domain"]
        if eff_tool_lib is not None:
            sub_env["METRON_TOOL_LIBRARY"] = str(eff_tool_lib)
        sub_env.update(self.env_overrides)

        eff_timeout_sec = self.timeout_sec
        raw_task_timeout = task.metadata.get("timeout_sec")
        if (
            isinstance(raw_task_timeout, (int, float))
            and not isinstance(raw_task_timeout, bool)
            and float(raw_task_timeout) > 0.0
        ):
            eff_timeout_sec = float(raw_task_timeout)

        t0 = time.perf_counter()
        timed_out = False
        stdout_text = ""
        stderr_text = ""
        returncode = 0
        try:
            run_kwargs: dict[str, Any] = {
                "cwd": str(agent_work),
                "capture_output": True,
                "text": True,
                "timeout": eff_timeout_sec,
                "env": sub_env,
            }
            if self.pass_prompt_via_stdin:
                run_kwargs["input"] = prompt_text
            else:
                run_kwargs["stdin"] = subprocess.DEVNULL
            proc = subprocess.run(cmd, **run_kwargs)
            returncode = int(proc.returncode)
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = -9
            stdout_text = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else str(exc.stdout or "")
            )
            stderr_text = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else str(exc.stderr or "")
            )
        wall_sec = time.perf_counter() - t0

        events_file.write_text(stdout_text, encoding="utf-8")
        stderr_file.write_text(stderr_text, encoding="utf-8")

        telemetry = parse_cli_jsonl_telemetry(stdout_text)
        parsed_result: dict[str, Any] | None = None

        if candidate_file.is_file():
            try:
                loaded = json.loads(candidate_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    parsed_result = loaded
            except json.JSONDecodeError:
                pass

        if parsed_result is None and output_file.is_file():
            parsed_result = extract_json_object(output_file.read_text(encoding="utf-8"))

        if parsed_result is None and telemetry["last_agent_message"]:
            parsed_result = extract_json_object(telemetry["last_agent_message"])

        if parsed_result is None and telemetry["parsed_payloads"]:
            for cand_dict in reversed(telemetry["parsed_payloads"]):
                if any(
                    k in cand_dict
                    for k in ("raw_candidate", "evaluation", "answer", "candidate", "record_id")
                ):
                    parsed_result = cand_dict
                    break
            if parsed_result is None:
                parsed_result = telemetry["parsed_payloads"][-1]

        in_tokens = int(telemetry["input_tokens"])
        out_tokens = int(telemetry["output_tokens"])
        if isinstance(parsed_result, dict):
            if in_tokens == 0 and "input_tokens" in parsed_result:
                in_tokens = _coerce_nonneg_int(parsed_result["input_tokens"])
            if out_tokens == 0 and "output_tokens" in parsed_result:
                out_tokens = _coerce_nonneg_int(parsed_result["output_tokens"])

        result: dict[str, Any] = {
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "cost": EpisodeCost(
                compute_sec=wall_sec,
                wall_sec=wall_sec,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
            ),
            "artifacts_used": tuple(compiled.loaded_artifact_ids),
            "cli_telemetry": {
                "returncode": returncode,
                "timed_out": timed_out,
                "wall_sec": round(wall_sec, 6),
                "n_turns": telemetry["n_turns"],
                "mcp_tool_calls": telemetry["mcp_tool_calls"],
                "shell_commands": telemetry["shell_commands"],
                "errors": telemetry["errors"],
                "agent_work": str(agent_work),
            },
        }

        if isinstance(parsed_result, dict):
            if isinstance(parsed_result.get("evaluation"), Mapping):
                result["evaluation"] = dict(parsed_result["evaluation"])
            elif isinstance(parsed_result.get("raw_candidate"), Mapping):
                result["raw_candidate"] = dict(parsed_result["raw_candidate"])
            elif isinstance(parsed_result.get("candidate"), Mapping):
                result["raw_candidate"] = dict(parsed_result["candidate"])
            elif (
                "record_id" in parsed_result
                and "metrics" in parsed_result
                and "admission_status" in parsed_result
            ):
                result["evaluation"] = dict(parsed_result)
            elif harness is not None and "answer" not in parsed_result:
                # Candidate JSON written directly to candidate_file without wrapper key
                clean_cand = {
                    k: v
                    for k, v in parsed_result.items()
                    if k not in ("input_tokens", "output_tokens", "usage", "artifacts_used")
                }
                if clean_cand:
                    result["raw_candidate"] = clean_cand

            if "answer" in parsed_result:
                result["answer"] = parsed_result["answer"]
            elif "raw_candidate" in result:
                result["answer"] = result["raw_candidate"]
            else:
                result["answer"] = parsed_result

            if isinstance(parsed_result.get("secondary_metrics"), Mapping):
                result["secondary_metrics"] = dict(parsed_result["secondary_metrics"])
            if "tool_digest" in parsed_result:
                result["tool_digest"] = parsed_result["tool_digest"]
            if "fidelity_tier" in parsed_result:
                result["fidelity_tier"] = parsed_result["fidelity_tier"]
            if "run_robustness" in parsed_result:
                result["run_robustness"] = bool(parsed_result["run_robustness"])
        else:
            result["answer"] = telemetry["last_agent_message"] or stdout_text.strip()

        # If running under MetronHarness, avoid redundant oracle re-evaluation when the agent
        # already evaluated this candidate via MCP (prevents double-billing / budget exhaustion),
        # and otherwise recover the BEST admitted REFERENCE_ORACLE evaluation from Zone C.
        if harness is not None and spec is not None and "evaluation" not in result:
            eval_recs = [
                r
                for r in harness.journal.list_records(kind="evaluation")
                if r.get("zone_c_digest") == harness.zone_c_digest
                and (r.get("payload") or {}).get("spec_digest") == spec.spec_digest
            ]

            def _record_to_eval_dict(rec: Mapping[str, Any]) -> dict[str, Any]:
                adm, _ = harness.journal_admission(rec["record_id"])
                ruling = harness.journal.get_ruling(rec["record_id"])
                payload = rec.get("payload") or {}
                return {
                    "record_id": rec["record_id"],
                    "ruling_id": ruling.ruling_id if ruling else None,
                    "candidate_digest": rec.get("subject_digest"),
                    "spec_digest": spec.spec_digest,
                    "fidelity_tier": payload.get("fidelity_tier", "reference"),
                    "metrics": dict(payload.get("metrics") or {}),
                    "worst_case_metrics": dict(payload.get("worst_case_metrics") or {}),
                    "worst_case_feasible": payload.get("worst_case_feasible"),
                    "perturbed_faults": list(payload.get("perturbed_faults") or ()),
                    "error_band": payload.get("error_band"),
                    "admission_status": adm.status.value,
                    "exact_rsi_admitted": adm.exact_rsi_admitted,
                    "faults": [f.code for f in ruling.faults] if ruling else [],
                }

            need_rob = bool(task.metadata.get("run_robustness", False))
            want_tier = str(task.metadata.get("fidelity_tier", "reference"))

            if "raw_candidate" in result and eval_recs:
                try:
                    cand_probe = harness.pack.canonicalize(dict(result["raw_candidate"]), spec)
                    matching = [
                        r
                        for r in eval_recs
                        if r.get("subject_digest") == cand_probe.candidate_digest
                        and r.get("evidence_source") == EvidenceSource.REFERENCE_ORACLE.value
                        and str((r.get("payload") or {}).get("fidelity_tier", "reference")) == want_tier
                        and (not need_rob or (r.get("payload") or {}).get("worst_case_feasible") is not None)
                    ]
                    if matching:
                        result["evaluation"] = _record_to_eval_dict(matching[-1])
                except Exception:
                    pass

            if "raw_candidate" not in result and "evaluation" not in result and eval_recs:
                primary_obj = spec.objectives.get("primary", {})
                pkey = str(primary_obj.get("name", "primary"))
                higher = str(primary_obj.get("direction", "higher")) == "higher"
                ref_recs = [
                    r
                    for r in eval_recs
                    if r.get("evidence_source") == EvidenceSource.REFERENCE_ORACLE.value
                ] or eval_recs
                # Prefer admitted evaluations matching requested tier/robustness, then best primary score
                scored: list[tuple[int, int, float, int, Mapping[str, Any]]] = []
                for idx, rec in enumerate(ref_recs):
                    ev_d = _record_to_eval_dict(rec)
                    admitted_rank = (
                        1
                        if (
                            ev_d.get("admission_status") == AdmissionStatus.ADMITTED.value
                            and ev_d.get("exact_rsi_admitted")
                        )
                        else 0
                    )
                    rob_rank = 1 if (not need_rob or ev_d.get("worst_case_feasible") is not None) else 0
                    pval = float(ev_d["metrics"].get(pkey, -1e18 if higher else 1e18))
                    score_key = pval if higher else -pval
                    scored.append((admitted_rank, rob_rank, score_key, idx, rec))
                scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
                result["evaluation"] = _record_to_eval_dict(scored[-1][4])

        return result


class CLIExecMetaProposer:
    """Domain-agnostic LLM CLI MetaProposer with strict anti-leakage & single-factor validation.

    Implements the `MetaProposer` protocol. Serializes ONLY:
      (H_k manifest/inventory, BottleneckDiagnosis, failed_mutations, allowed_axes,
       multifidelity_residual_summary)
    and NEVER sees held-out validation or test tasks.
    """

    def __init__(
        self,
        cmd_template: str | Sequence[str] | None = None,
        *,
        callable_fn: Callable[[dict[str, Any]], str | Mapping[str, Any] | None] | None = None,
        codex_bin: str | Path = "codex",
        codex_profile: str | None = None,
        model: str | None = None,
        python_bin: str | Path | None = None,
        timeout_sec: float = 300.0,
        env_overrides: Mapping[str, str] | None = None,
        extra_args: Sequence[str] = (),
        codex_extra_config: Sequence[str] = (),
        pass_prompt_via_stdin: bool = False,
        strict: bool = False,
        estimate_tokens_if_missing: bool = True,
        log_dir: str | Path | None = None,
        allowed_axes_filter: Sequence[str] | None = None,
    ) -> None:
        if float(timeout_sec) <= 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        self.cmd_template = cmd_template
        self.callable_fn = callable_fn
        self.codex_bin = str(codex_bin)
        self.codex_profile = codex_profile
        self.model = model
        self.python_bin = str(python_bin) if python_bin is not None else sys.executable
        self.timeout_sec = float(timeout_sec)
        self.env_overrides = dict(env_overrides or {})
        self.extra_args = tuple(str(a) for a in extra_args)
        self.codex_extra_config = tuple(str(c) for c in codex_extra_config)
        self.pass_prompt_via_stdin = bool(pass_prompt_via_stdin)
        self.strict = bool(strict)
        self.estimate_tokens_if_missing = bool(estimate_tokens_if_missing)
        self.log_dir = Path(log_dir).resolve() if log_dir is not None else None
        self.allowed_axes_filter = (
            tuple(str(a) for a in allowed_axes_filter)
            if allowed_axes_filter is not None
            else None
        )
        self.last_proposal_cost: EpisodeCost = EpisodeCost()
        self.last_serialized_input: dict[str, Any] | None = None
        self.last_parse_error: str | None = None
        self._call_counter = 0

    def _build_prompt(self, payload: Mapping[str, Any]) -> str:
        return (
            "You are the Metron Outer-Harness Meta-Proposer.\n"
            "Propose AT MOST ONE atomic single-factor HarnessMutation JSON object addressing the "
            "diagnosed bottleneck.\n"
            "RULES:\n"
            "1. 'mutation_axis' MUST be one of `allowed_axes`.\n"
            "2. 'payload' MUST ONLY use keys listed in `axis_payload_schemas[mutation_axis]`.\n"
            "3. Never repeat a mutation already listed in `failed_mutations` for the same bundle_digest.\n"
            "4. Axis payload contracts (strictly enforced by deterministic pre-gate):\n"
            "   - `code_lib`: mutation_target='<module_name>' (alphanumeric/underscore, no .py); "
            "payload={'code': '<complete standalone Python module defining reusable helpers AND a zero-arg self_test() that runs in <2s and raises on failure>'}. "
            "NOTE: mutation_target MAY match an existing module in `bundle_inventory.lib_modules` to upgrade/fix it in-place — prefer upgrading an existing solver/optimizer module when the bottleneck lies in its objective, constraints, or search loop rather than only adding a disconnected sidecar helper.\n"
            "   - `code_orchestra`: mutation_target='solve.py'; payload={'code': '<complete Python module defining solve(task, compiled, bundle, workdir)>'}.\n"
            "   - `code_tool`: mutation_target='<tool_digest>'; payload={'tool_digest', 'name', 'domain', 'envelope', 'source_path_or_store'}.\n"
            "   - `context_trigger`: mutation_target='<trigger_id>'; payload={'match_domains': [...], 'match_faults': [...], 'match_keywords': [...], 'body': '<concise actionable rule>'} "
            "(MUST include at least one concrete non-wildcard matcher; NEVER use '*').\n"
            "   - `context_episodic`: mutation_target='<entry_id>'; payload={'domain': '<domain>', 'signature': '<short_key>', 'lesson': '<verified takeaway>', 'evidence_ref': '<task_id or record_id>'}.\n"
            "   - `context_always`: mutation_target='always.md'; payload={'content': '<text <= max_always_chars>'}.\n"
            "   - `metabolism_prune`: payload={'prune_trigger_ids': [...]} or {'new_always_text': '...'} or {'prune_tool_digests': [...]}.\n"
            "   - `metabolism_sink`: payload={'lib_name': '<name>', 'code': '<python with self_test()>', 'remove_trigger_ids': [...], 'remove_episodic_signatures': [...]}.\n"
            "5. Output ONLY a single JSON object with keys: "
            "{'mutation_axis', 'mutation_target', 'summary', 'payload', 'evidence_refs'} "
            "(or {'mutation': null} if no beneficial mutation exists).\n\n"
            "DIAGNOSIS_INPUT_JSON:\n"
            + json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n"
        )

    def propose(
        self,
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        self._call_counter += 1
        self.last_parse_error = None
        self.last_proposal_cost = EpisodeCost()

        eff_allowed = list(allowed_axes)
        if self.allowed_axes_filter is not None:
            filt = set(self.allowed_axes_filter)
            eff_allowed = [a for a in eff_allowed if a in filt]
            if not eff_allowed:
                # Allow context fallback inside filter when bottleneck routed to filtered-out axes
                eff_allowed = [a for a in self.allowed_axes_filter if a in ALL_MUTATION_AXES]

        serialized = serialize_meta_proposer_input(
            bundle=bundle,
            diagnosis=diagnosis,
            failed_mutations=failed_mutations,
            allowed_axes=eff_allowed,
        )
        self.last_serialized_input = serialized
        if not eff_allowed:
            return None

        prompt_text = self._build_prompt(serialized)
        t0 = time.perf_counter()

        raw_response: str | Mapping[str, Any] | None = None
        meta_tokens = 0
        saw_explicit_tokens = False

        if self.callable_fn is not None:
            raw_response = self.callable_fn(serialized)
            if isinstance(raw_response, Mapping):
                if isinstance(raw_response.get("usage"), Mapping):
                    u = raw_response["usage"]
                    meta_tokens = _coerce_nonneg_int(u.get("input_tokens", 0)) + _coerce_nonneg_int(
                        u.get("output_tokens", 0)
                    )
                    if meta_tokens == 0:
                        meta_tokens = _coerce_nonneg_int(u.get("total_tokens", 0))
                    saw_explicit_tokens = True
                elif "meta_evolver_tokens" in raw_response:
                    meta_tokens = _coerce_nonneg_int(raw_response["meta_evolver_tokens"])
                    saw_explicit_tokens = True
            wall_sec = time.perf_counter() - t0
            if not saw_explicit_tokens and self.estimate_tokens_if_missing and raw_response is not None:
                resp_len = len(
                    json.dumps(raw_response, default=str)
                    if isinstance(raw_response, Mapping)
                    else str(raw_response)
                )
                meta_tokens = max(1, (len(prompt_text) + resp_len) // 4)
        else:
            wall_sec, raw_response, meta_tokens, saw_explicit_tokens = self._invoke_cli(
                serialized=serialized,
                prompt_text=prompt_text,
                bundle=bundle,
            )
            if not saw_explicit_tokens and self.estimate_tokens_if_missing and raw_response:
                meta_tokens = max(1, (len(prompt_text) + len(str(raw_response))) // 4)

        self.last_proposal_cost = EpisodeCost(
            compute_sec=wall_sec,
            wall_sec=wall_sec,
            meta_evolver_tokens=meta_tokens,
        )

        try:
            return parse_and_validate_mutation(raw_response, eff_allowed)
        except ValueError as exc:
            self.last_parse_error = str(exc)
            if self.strict:
                raise
            return None

    def _invoke_cli(
        self,
        *,
        serialized: Mapping[str, Any],
        prompt_text: str,
        bundle: HarnessBundle,
    ) -> tuple[float, str | Mapping[str, Any] | None, int, bool]:
        if self.log_dir is not None:
            run_dir = self.log_dir / f"meta_call_{self._call_counter:04d}_{bundle.gen_id}"
            run_dir.mkdir(parents=True, exist_ok=True)
            cleanup_ctx = None
        else:
            cleanup_ctx = tempfile.TemporaryDirectory(prefix="metron_meta_proposer_")
            run_dir = Path(cleanup_ctx.name).resolve()

        try:
            input_file = run_dir / "proposer_input.json"
            prompt_file = run_dir / "proposer_prompt.txt"
            output_file = run_dir / "proposer_output.json"
            input_file.write_text(
                json.dumps(serialized, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            prompt_file.write_text(prompt_text, encoding="utf-8")

            variables = {
                "input_file": str(input_file),
                "prompt_file": str(prompt_file),
                "output_file": str(output_file),
                "workdir": str(run_dir),
                "python_bin": self.python_bin,
                "bundle_dir": str(bundle.root_dir),
                "prompt": prompt_text,
            }

            if self.cmd_template is not None:
                cmd = render_command_template(self.cmd_template, variables)
            else:
                # Pass compact instruction pointing to staged files to avoid OS argv size limits.
                compact_prompt = (
                    "Read `proposer_prompt.txt` (and `proposer_input.json`) in your current working directory. "
                    "Follow all rules strictly and output ONLY the single valid JSON HarnessMutation object "
                    "(and also write it to `proposer_output.json`)."
                )
                cmd = build_codex_exec_command(
                    prompt=compact_prompt,
                    agent_work=run_dir,
                    output_file=output_file,
                    codex_bin=self.codex_bin,
                    codex_profile=self.codex_profile,
                    model=self.model,
                    python_bin=self.python_bin,
                    extra_config=self.codex_extra_config,
                    extra_args=self.extra_args,
                )

            sub_env = dict(os.environ)
            sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
            sub_env["METRON_PROPOSER_INPUT"] = str(input_file)
            sub_env["METRON_PROPOSER_PROMPT"] = str(prompt_file)
            sub_env["METRON_PROPOSER_OUTPUT"] = str(output_file)
            sub_env.update(self.env_overrides)

            t0 = time.perf_counter()
            try:
                meta_run_kwargs: dict[str, Any] = {
                    "cwd": str(run_dir),
                    "capture_output": True,
                    "text": True,
                    "timeout": self.timeout_sec,
                    "env": sub_env,
                }
                if self.pass_prompt_via_stdin:
                    meta_run_kwargs["input"] = prompt_text
                else:
                    meta_run_kwargs["stdin"] = subprocess.DEVNULL
                proc = subprocess.run(cmd, **meta_run_kwargs)
                stdout_text = proc.stdout or ""
                stderr_text = proc.stderr or ""
            except subprocess.TimeoutExpired as exc:
                wall_sec = time.perf_counter() - t0
                self.last_parse_error = f"meta_proposer_timeout: exceeded {self.timeout_sec:.1f}s"
                if self.strict:
                    raise TimeoutError(self.last_parse_error) from exc
                return wall_sec, None, 0, False
            wall_sec = time.perf_counter() - t0

            if self.log_dir is not None:
                (run_dir / "stdout.jsonl").write_text(stdout_text, encoding="utf-8")
                (run_dir / "stderr.log").write_text(stderr_text, encoding="utf-8")

            telemetry = parse_cli_jsonl_telemetry(stdout_text)
            tokens = int(telemetry["meta_evolver_tokens"]) or int(telemetry["total_tokens"])
            saw_usage = bool(telemetry["saw_usage"])

            raw_out: str | Mapping[str, Any] | None = None
            if output_file.is_file():
                content = output_file.read_text(encoding="utf-8").strip()
                if content:
                    raw_out = content
            if raw_out is None and telemetry["last_agent_message"]:
                raw_out = telemetry["last_agent_message"]
            if raw_out is None and telemetry["parsed_payloads"]:
                for p in reversed(telemetry["parsed_payloads"]):
                    if "mutation_axis" in p or "mutation" in p or p.get("noop") is True:
                        raw_out = p
                        break
                if raw_out is None:
                    raw_out = telemetry["parsed_payloads"][-1]
            if raw_out is None and stdout_text.strip():
                raw_out = stdout_text

            return wall_sec, raw_out, tokens, saw_usage
        finally:
            if cleanup_ctx is not None:
                cleanup_ctx.cleanup()


def _adapt_solver_for_metron_env(
    solver_fn: Callable[..., Any] | None,
) -> Callable[[MetronHarness, Spec, OuterTask, CompiledContext, HarnessBundle, Path], dict[str, Any]] | None:
    """Allow passing either a 6-arg Metron agent_fn, a 4-arg stream solver_fn, or CLIExecSolverAdapter."""
    if solver_fn is None or isinstance(solver_fn, CLIExecSolverAdapter):
        return solver_fn
    try:
        sig = inspect.signature(solver_fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not has_varargs and len(pos_params) == 4:
            def _wrapped(
                harness: MetronHarness,
                spec: Spec,
                task: OuterTask,
                compiled: CompiledContext,
                bundle: HarnessBundle,
                workdir: Path,
            ) -> dict[str, Any]:
                out = solver_fn(task, compiled, bundle, workdir)
                return out if isinstance(out, dict) else {"raw_candidate": out}

            return _wrapped
    except (TypeError, ValueError):
        pass
    return solver_fn


def _coerce_anchor(anchor: PaperBaselineAnchor | Mapping[str, Any], zone_c_digest: str) -> PaperBaselineAnchor:
    if isinstance(anchor, PaperBaselineAnchor):
        return anchor
    if not isinstance(anchor, Mapping):
        raise TypeError(f"anchor must be PaperBaselineAnchor or Mapping, got {type(anchor).__name__}")
    return PaperBaselineAnchor(
        paper_id=str(anchor["paper_id"]),
        task_kind=str(anchor.get("task_kind", "paper_original")),
        reported_primary=float(anchor["reported_primary"]),
        oracle_reproduced_primary=float(anchor["oracle_reproduced_primary"]),
        reproduction_tol_rel=float(anchor.get("reproduction_tol_rel", 0.05)),
        oracle_secondary={
            str(k): float(v) for k, v in (anchor.get("oracle_secondary") or {}).items()
        },
        oracle_worst_case_primary=float(anchor["oracle_worst_case_primary"]),
        zone_c_digest=str(anchor.get("zone_c_digest") or zone_c_digest),
        spec_digest=(str(anchor["spec_digest"]) if anchor.get("spec_digest") else None),
        oracle_reproduced_stderr=float(anchor.get("oracle_reproduced_stderr", 0.0)),
    )


def run_automated_outer_loop(
    *,
    domain_pack: DomainPack,
    spec: Spec,
    workspace_dir: str | Path,
    proposer: MetaProposer,
    solver_fn: Callable[..., Any] | None = None,
    tool_library: str | Path | Any | None = None,
    max_generations: int = 5,
    anchor: PaperBaselineAnchor | Mapping[str, Any] | None = None,
    regression_budget: RegressionBudget | None = None,
    train_tasks: Sequence[OuterTask] | None = None,
    validation_tasks: Sequence[OuterTask] | None = None,
    regression_anchor_tasks: Sequence[OuterTask] | None = None,
    run_robustness: bool = True,
    fidelity_tier: str = "reference",
    assessment_role: AssessmentRole = AssessmentRole.INDEPENDENT_VALIDATION,
    archive_max_size: int = 5,
    parent_select_strategy: ParentSelectStrategy = "ucb",
    stop_when_healthy: bool = True,
    seed_candidate: Mapping[str, Any] | None = None,
    train_oracle_budget: int | None = None,
    timeout_aware_selection: bool = True,
    max_timeout_retries: int = 0,
    anchor_eval_repeats: int = 1,
) -> dict[str, Any]:
    """Turnkey zero-glue automated Outer-Harness loop for any DomainPack + Spec.

    Wires `MetronDomainTaskEnv`, `OuterHarnessEngine`, `ParetoArchive`, `ZoneBToolLibrary`,
    unified Zone C `JournalStore`, and `SDPO` privileged-feedback export in one call.
    When `train_oracle_budget` is provided, auto-generated train tasks receive the larger
    exploration/tool-qualification budget while validation tasks retain `spec`'s tight
    oracle budget (sharing the exact same `zone_c_digest` for 0-cost `ZoneBToolLibrary` reuse).
    """
    if isinstance(max_generations, bool) or int(max_generations) < 1:
        raise ValueError(f"max_generations must be an integer >= 1, got {max_generations!r}")
    if train_oracle_budget is not None and (
        isinstance(train_oracle_budget, bool) or int(train_oracle_budget) < 1
    ):
        raise ValueError(
            f"train_oracle_budget must be a positive integer, got {train_oracle_budget!r}"
        )
    max_generations = int(max_generations)

    workspace = Path(workspace_dir).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    zone_c_digest = domain_pack.compute_zone_c_digest()

    owns_lib = False
    if tool_library is None:
        lib_path = workspace / "zone_b_tool_library.sqlite"
        eff_tool_lib: Any = ZoneBToolLibrary(lib_path)
        owns_lib = True
    elif isinstance(tool_library, (str, Path)):
        if isinstance(tool_library, str) and not tool_library.strip():
            raise ValueError("tool_library cannot be an empty string.")
        lib_path = Path(tool_library).resolve()
        eff_tool_lib = ZoneBToolLibrary(lib_path)
        owns_lib = True
    else:
        eff_tool_lib = tool_library
        dbp = getattr(tool_library, "db_path", None)
        lib_path = Path(dbp).resolve() if dbp is not None and str(dbp) != ":memory:" else None

    journal_path = workspace / "metron_outer_journal.sqlite"
    sdpo_path = workspace / "sdpo_privileged_feedback.jsonl"
    journal = JournalStore(journal_path)
    try:
        # Seal Spec and optional PaperBaselineAnchor in the unified Zone C journal
        anchor_id: str | None = None
        if anchor is not None:
            anchor_obj = _coerce_anchor(anchor, zone_c_digest)
            anchor_id = journal.put_anchor(anchor_obj, spec_digest=spec.spec_digest or None)

        train_spec = spec
        if train_oracle_budget is not None:
            t_limits = dict(spec.budget_limits)
            t_limits["max_reference_oracle_calls"] = int(train_oracle_budget)
            train_spec = replace(spec, budget_limits=t_limits, spec_digest="")

        base_meta: dict[str, Any] = {
            "domain_pack": domain_pack,
            "spec": spec,
            "run_robustness": bool(run_robustness),
            "fidelity_tier": str(fidelity_tier),
            "assessment_role": assessment_role,
        }
        if seed_candidate is not None:
            base_meta["seed_candidate"] = dict(seed_candidate)

        train_meta = dict(base_meta)
        train_meta["spec"] = train_spec

        eff_train = list(train_tasks) if train_tasks is not None else [
            OuterTask(
                task_id=f"{spec.spec_id}_train",
                domain=domain_pack.pack_id,
                prompt=f"Optimize and verify a design satisfying '{spec.title}' ({spec.spec_id}).",
                metadata=train_meta,
            )
        ]
        eff_val = list(validation_tasks) if validation_tasks is not None else [
            OuterTask(
                task_id=f"{spec.spec_id}_val",
                domain=domain_pack.pack_id,
                prompt=f"Independently validate a design satisfying '{spec.title}' ({spec.spec_id}).",
                metadata=dict(base_meta),
            )
        ]
        eff_anchors = list(regression_anchor_tasks) if regression_anchor_tasks is not None else []

        env = MetronDomainTaskEnv(
            domain_pack=domain_pack,
            spec=spec,
            agent_fn=_adapt_solver_for_metron_env(solver_fn),
            run_robustness=run_robustness,
            assessment_role=assessment_role,
            fidelity_tier=fidelity_tier,
            tool_library=eff_tool_lib,
            auto_promote_tools=True,
        )

        engine = OuterHarnessEngine(
            env=env,
            root_dir=workspace,
            proposer=proposer,
            regression_budget=regression_budget,
            sdpo_export_path=sdpo_path,
            anchor_eval_repeats=int(anchor_eval_repeats),
            journal=journal,
            tool_library=eff_tool_lib,
            use_unified_journal=True,
            archive_max_size=archive_max_size,
            enable_pareto_archive=True,
            timeout_aware_selection=bool(timeout_aware_selection),
            max_timeout_retries=int(max_timeout_retries),
        )

        initial_bundle = engine.initialize_empty_bundle()
        current_bundle = initial_bundle
        total_cost = EpisodeCost()
        total_sdpo = 0
        adopted_count = 0
        rejected_count = 0
        steps_summary: list[dict[str, Any]] = []
        h0_seeded_in_archive = False

        for gen_idx in range(max_generations):
            if (
                gen_idx > 0
                and engine.pareto_archive is not None
                and len(engine.pareto_archive) > 1
                and parent_select_strategy != "ucb"
            ):
                current_bundle = engine.select_parent_bundle(
                    domain=domain_pack.pack_id,
                    strategy=parent_select_strategy,
                )

            step_res = engine.evolve_step(
                current_bundle,
                train_tasks=eff_train,
                validation_tasks=eff_val,
                regression_anchor_tasks=eff_anchors,
            )
            total_cost = total_cost + step_res.step_cost
            total_sdpo += int(step_res.sdpo_records_written)
            if step_res.adopted:
                adopted_count += 1
            elif step_res.mutation is not None:
                rejected_count += 1

            # Ensure initial H_0 baseline is represented on the Pareto frontier on step 1
            if not h0_seeded_in_archive and engine.pareto_archive is not None:
                seed_outcomes = step_res.base_val_outcomes or step_res.train_outcomes
                h0_entry = engine._build_archive_entry(
                    step_res.base_bundle,
                    seed_outcomes,
                    mutation_axis="init",
                )
                if h0_entry is not None:
                    engine.pareto_archive.try_insert(h0_entry)
                h0_seeded_in_archive = True

            current_bundle = step_res.active_bundle

            train_outs = list(step_res.train_outcomes.values())
            val_outs = list(
                (step_res.cand_val_outcomes if step_res.adopted else step_res.base_val_outcomes).values()
            )
            train_pass_rate = (
                sum(1.0 if o.passed else 0.0 for o in train_outs) / len(train_outs)
                if train_outs
                else 0.0
            )
            val_pass_rate = (
                sum(1.0 if o.passed else 0.0 for o in val_outs) / len(val_outs)
                if val_outs
                else None
            )
            val_mean_score = (
                sum(float(o.primary_score) for o in val_outs) / len(val_outs)
                if val_outs
                else None
            )

            steps_summary.append(
                {
                    "step_index": step_res.step_index,
                    "base_gen_id": step_res.base_bundle.gen_id,
                    "candidate_gen_id": (
                        step_res.candidate_bundle.gen_id
                        if step_res.candidate_bundle is not None
                        else None
                    ),
                    "active_gen_id": step_res.active_bundle.gen_id,
                    "active_bundle_digest": step_res.active_bundle.bundle_digest,
                    "dominant_route": step_res.diagnosis.dominant_route,
                    "allowed_axes": list(step_res.diagnosis.allowed_axes),
                    "mutation_axis": (
                        step_res.mutation.mutation_axis if step_res.mutation is not None else None
                    ),
                    "mutation_target": (
                        step_res.mutation.mutation_target if step_res.mutation is not None else None
                    ),
                    "adopted": bool(step_res.adopted),
                    "pareto_inserted": bool(step_res.pareto_inserted),
                    "pareto_evicted": list(step_res.pareto_evicted),
                    "reason": step_res.reason,
                    "regression_violations": list(step_res.regression_violations),
                    "train_pass_rate": train_pass_rate,
                    "val_pass_rate": val_pass_rate,
                    "val_mean_score": val_mean_score,
                    "step_cost": step_res.step_cost.to_dict(),
                }
            )

            if stop_when_healthy and step_res.reason == "healthy_no_bottleneck":
                break

        frontier_dicts = [e.to_dict() for e in engine.archive_frontier()]
        provenance = engine.provenance_history()
        library_tools = eff_tool_lib.list_tools(
            domain_pack_id=domain_pack.pack_id,
            zone_c_digest=zone_c_digest,
            active_only=True,
        )

        summary: dict[str, Any] = {
            "domain_pack_id": domain_pack.pack_id,
            "zone_c_digest": zone_c_digest,
            "spec_id": spec.spec_id,
            "workspace_dir": str(workspace),
            "tool_library_path": str(lib_path) if lib_path is not None else None,
            "journal_path": str(journal_path),
            "sdpo_export_path": str(sdpo_path),
            "pareto_archive_path": str(workspace / "pareto_archive.json"),
            "anchor_id": anchor_id,
            "initial_bundle_digest": initial_bundle.bundle_digest,
            "final_bundle_digest": current_bundle.bundle_digest,
            "final_gen_id": current_bundle.gen_id,
            "final_bundle_dir": str(current_bundle.root_dir),
            "generations_run": len(steps_summary),
            "max_generations": max_generations,
            "adopted_count": adopted_count,
            "rejected_count": rejected_count,
            "pareto_frontier": frontier_dicts,
            "provenance_count": len(provenance),
            "sdpo_records_written": total_sdpo,
            "library_tools_count": len(library_tools),
            "library_tools": library_tools,
            "total_cost": total_cost.to_dict(),
            "steps": steps_summary,
        }
        (workspace / "outer_loop_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        return summary
    finally:
        journal.close()
        if owns_lib:
            eff_tool_lib.close()
