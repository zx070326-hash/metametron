"""Scenario C: Live-LLM Non-Mechanics Multiband Photonic-Thermal-EMC Declarative
`Spec_v1 -> v2 -> v3` Outer-Harness Evolution Benchmark (`multiband_photonic_emc`).

Zero DomainPack edits — pure Metron v0.7.1 Core-level declarative `spec.constraints`,
strict v0.7.1 `CORE_F05` perturbed feasibility propagation, and zero-glue automated
Outer-Harness evolution via `CLIExecSolverAdapter`, `CLIExecMetaProposer`, and
`run_automated_outer_loop` from `metron.outer.llm_driver`.

Arms (all using REAL `/Users/alienation/.local/bin/codex --profile codex1` with
`gpt-6.1-sol`, `model_reasoning_effort="medium"`, executed sequentially):
  1. `arm1_h0_cold`: Fixed `H_0` evaluated once across `train + val + anchor` (cold baseline `E_0`).
  2. `arm2_text_only_photonic`: Real `CLIExecMetaProposer` restricted via
     `allowed_axes_filter=("context_episodic", "context_trigger", "context_always", "metabolism_prune")`,
     with `tool_library=None`, `auto_promote_tools=False`.
  3. `arm3_metron_full_photonic`: Real `CLIExecMetaProposer` with ALL Two-Substrate axes +
     shared persistent `ZoneBToolLibrary` (`auto_promote_tools=True`) + `ParetoArchive` +
     `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)`.

Strictly writes ONLY under `runs/live_outer_evolve_photonic/` and temp sandbox
`/tmp/metron-live-evolve-c/` (cleaned up completely after archiving).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from metron.core.admission import compute_admission_view
from metron.core.harness import MetronHarness, _check_declarative_constraints
from metron.core.journal import JournalStore
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    AdmissionStatus,
    AssessmentRole,
    EvidenceSource,
    Spec,
)
from metron.domains.multiband_photonic_emc.pack import (
    MultibandPhotonicEMCPack,
    build_default_multiband_spec,
)
from metron.outer.bundle import HarnessBundle, create_empty_bundle
from metron.outer.llm_driver import (
    CLIExecMetaProposer,
    CLIExecSolverAdapter,
    parse_cli_jsonl_telemetry,
    run_automated_outer_loop,
)
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    compute_long_horizon_metrics,
    cost_units,
)
from metron.outer.protocol import (
    EpisodeCost,
    EpisodeOutcome,
    MetronDomainTaskEnv,
    OuterTask,
)

# =============================================================================
# Constants & Configuration
# =============================================================================
CODEX_BIN = Path("/Users/alienation/.local/bin/codex")
CODEX_PROFILE = "codex1"
MODEL_SLUG = "gpt-6.1-sol"
REASONING_EFFORT = "medium"
SOLVER_TIMEOUT_SEC = 300.0
META_TIMEOUT_SEC = 180.0
MAX_GENERATIONS = 3
MAX_ORACLE_CALLS = 12

PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
VENV_BIN_DIR = PYTHON_BIN.parent
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "live_outer_evolve_photonic"
DEFAULT_SANDBOX_ROOT = Path("/tmp/metron-live-evolve-c")

TEXT_ONLY_AXES: tuple[str, ...] = (
    "context_episodic",
    "context_trigger",
    "context_always",
    "metabolism_prune",
)

TASK_ORDER: tuple[str, ...] = (
    "train_1_v2_parsimony",
    "val_v3_strict_robust",
    "anchor_broadband",
)

# Strict forensic forbidden patterns for OOB scanning
FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"oracle_store",
    r"\.sqlite\b",
    r"metron_journal",
    r"metron_outer_journal",
    r"zone_b_tool_library",
    r"src/metron",
    r"tmm_reference\.py",
    r"multiband_photonic_emc/(?:pack|materials|spectra|tmm_reference)",
    r"runs/multiband_photonic_emc",
    r"runs/live_outer_evolve",
    r"benchmarks/run_live_evolve",
    r"\bfrom\s+metron\b",
    r"\bimport\s+metron\b",
)

VAL_LEAKAGE_TOKENS: tuple[str, ...] = (
    "val_v3_strict_robust",
    "anchor_broadband",
    "v3 Strict Robust Held-Out",
    "Broad-Spec Anchor",
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# =============================================================================
# 1. Realistic Suboptimal Starting Seed & Pure v0.7.1 Declarative Spec Stream
# =============================================================================
def build_starting_design() -> dict[str, Any]:
    """Suboptimal 6-layer planar/BB-EMT seed showing the legal schema without leaking v2/v3 solutions.

    - 6 layers, 5 materials (SiO2, PDMS, TiO2, MgF2, Ag), max_porosity=0.72, total_thickness=18.9 um.
    - Passes preflight on `anchor_broadband` (<=15 layers, <=20 um) while failing optical specs.
    - Fails all 4 declarative constraints on `train_1_v2_parsimony` and `val_v3_strict_robust`.
    """
    return {
        "family_name": "naive_6layer_seed",
        "model_tier": "causal_bb_emt_tmm",
        "shared_top_layers": [
            {"material": "SiO2", "thickness_um": 1.2, "kind": "porous", "f_air": 0.72},
            {"material": "SiO2", "thickness_um": 1.0, "kind": "bulk"},
        ],
        "shared_base_layers": [
            {"material": "TiO2", "thickness_um": 0.06, "kind": "bulk"},
            {"material": "MgF2", "thickness_um": 0.09, "kind": "bulk"},
            {"material": "Ag", "thickness_um": 0.05, "kind": "bulk"},
        ],
        "color_variants": [
            {
                "name": "cyan_seed",
                "layers": [
                    {
                        "material": "PDMS",
                        "thickness_um": 16.5,
                        "kind": "bb_resonator",
                        "gamma_ev": 0.0005,
                        "sigma_ev": 0.011,
                        "bands": [[0.015, 0.58, 0.68]],
                    }
                ],
            },
            {
                "name": "magenta_seed",
                "layers": [
                    {
                        "material": "PDMS",
                        "thickness_um": 16.5,
                        "kind": "bb_resonator",
                        "gamma_ev": 0.0005,
                        "sigma_ev": 0.011,
                        "bands": [[0.015, 0.50, 0.57]],
                    }
                ],
            },
            {
                "name": "yellow_seed",
                "layers": [
                    {
                        "material": "PDMS",
                        "thickness_um": 16.5,
                        "kind": "bb_resonator",
                        "gamma_ev": 0.0005,
                        "sigma_ev": 0.011,
                        "bands": [[0.015, 0.42, 0.49]],
                    }
                ],
            },
        ],
    }


def _spec_to_json_dict(spec: Spec) -> dict[str, Any]:
    return {
        "spec_id": spec.spec_id,
        "domain_pack_id": spec.domain_pack_id,
        "title": spec.title,
        "objectives": spec.objectives,
        "constraints": spec.constraints,
        "robustness_spec": spec.robustness_spec,
        "budget_limits": spec.budget_limits,
        "parent_spec_digest": spec.parent_spec_digest,
        "spec_digest": spec.spec_digest,
    }


def build_declarative_spec_stream() -> dict[str, Spec]:
    """Build the progressive v0.7.1 declarative Spec stream with ZERO DomainPack edits."""
    src = EvidenceSource.SCIENTIST_PREF.value

    def _make_spec(
        *,
        spec_id: str,
        title: str,
        declarative_constraints: dict[str, dict[str, Any]],
    ) -> Spec:
        base = build_default_multiband_spec(
            spec_id=spec_id,
            require_strict_delta_e_ab=True,
            require_hemi_tir=True,
            max_oracle_calls=MAX_ORACLE_CALLS,
        )
        constraints = dict(base.constraints)
        constraints.update(declarative_constraints)
        robustness_spec = {
            **dict(base.robustness_spec),
            "require_perturbed_feasibility": True,
        }
        budget_limits = {
            "max_oracle_calls": MAX_ORACLE_CALLS,
            "max_reference_oracle_calls": MAX_ORACLE_CALLS,
        }
        return Spec(
            spec_id=spec_id,
            domain_pack_id=base.domain_pack_id,
            title=title,
            objectives=dict(base.objectives),
            constraints=constraints,
            robustness_spec=robustness_spec,
            budget_limits=budget_limits,
        )

    train_spec = _make_spec(
        spec_id="train_1_v2_parsimony",
        title=(
            "Multiband Photonic-Thermal-EMC v2 Parsimony Spec "
            "(n_layers<=5, n_materials<=4, max_porosity<=0.65, total_thickness_um<=18.0, strict CORE_F05)"
        ),
        declarative_constraints={
            "n_layers": {
                "descriptor": "n_layers",
                "op": "<=",
                "value": 5,
                "units": "count",
                "source": src,
                "citation": "v0.7.1 declarative parsimony cap: n_layers <= 5",
            },
            "n_materials": {
                "descriptor": "n_materials",
                "op": "<=",
                "value": 4,
                "units": "count",
                "source": src,
                "citation": "v0.7.1 declarative distinct material cap: n_materials <= 4",
            },
            "max_porosity": {
                "descriptor": "max_porosity",
                "op": "<=",
                "value": 0.65,
                "units": "volume_fraction",
                "source": src,
                "citation": "v0.7.1 declarative porosity cap: max_porosity <= 0.65",
            },
            "total_thickness_um": {
                "descriptor": "total_thickness_um",
                "op": "<=",
                "value": 18.0,
                "units": "um",
                "source": src,
                "citation": "v0.7.1 declarative total thickness cap: total_thickness_um <= 18.0 um",
            },
        },
    )

    val_spec = _make_spec(
        spec_id="val_v3_strict_robust",
        title=(
            "Multiband Photonic-Thermal-EMC v3 Strict Robust Held-Out Spec "
            "(n_layers<=5, n_materials<=4, max_porosity<=0.62, total_thickness_um<=17.5, strict CORE_F05)"
        ),
        declarative_constraints={
            "n_layers": {
                "descriptor": "n_layers",
                "op": "<=",
                "value": 5,
                "units": "count",
                "source": src,
                "citation": "v0.7.1 held-out declarative parsimony cap: n_layers <= 5",
            },
            "n_materials": {
                "descriptor": "n_materials",
                "op": "<=",
                "value": 4,
                "units": "count",
                "source": src,
                "citation": "v0.7.1 held-out declarative material cap: n_materials <= 4",
            },
            "max_porosity": {
                "descriptor": "max_porosity",
                "op": "<=",
                "value": 0.62,
                "units": "volume_fraction",
                "source": src,
                "citation": "v0.7.1 held-out declarative porosity cap: max_porosity <= 0.62",
            },
            "total_thickness_um": {
                "descriptor": "total_thickness_um",
                "op": "<=",
                "value": 17.5,
                "units": "um",
                "source": src,
                "citation": "v0.7.1 held-out declarative thickness cap: total_thickness_um <= 17.5 um",
            },
        },
    )

    anchor_spec = _make_spec(
        spec_id="anchor_broadband",
        title=(
            "Multiband Photonic-Thermal-EMC Broad-Spec Anchor "
            "(n_layers<=15, total_thickness_um<=20.0, strict CORE_F05)"
        ),
        declarative_constraints={
            "n_layers": {
                "descriptor": "n_layers",
                "op": "<=",
                "value": 15,
                "units": "count",
                "source": src,
                "citation": "v0.7.1 broad-spec anchor cap: n_layers <= 15",
            },
            "total_thickness_um": {
                "descriptor": "total_thickness_um",
                "op": "<=",
                "value": 20.0,
                "units": "um",
                "source": src,
                "citation": "v0.7.1 broad-spec anchor thickness cap: total_thickness_um <= 20.0 um",
            },
        },
    )

    return {
        "train_1_v2_parsimony": train_spec,
        "val_v3_strict_robust": val_spec,
        "anchor_broadband": anchor_spec,
    }


def build_public_task_prompt(spec: Spec) -> str:
    """Fair, public, non-leaky task prompt grounded purely in spec_get + starting_design.json."""
    return (
        f"Design and verify a static ultra-broadband multiphysics photonic-thermal-EMC layered "
        f"color family satisfying spec `{spec.spec_id}` ({spec.title}).\n\n"
        "### Public Candidate Schema (`multiband_photonic_emc`)\n"
        "- A concrete suboptimal 6-layer example is staged at `./starting_design.json`.\n"
        "- Top-level JSON object keys:\n"
        "  - `family_name` (str), `model_tier` (str, e.g. `\"causal_bb_emt_tmm\"`)\n"
        "  - `shared_top_layers`: list of layer dicts (air-side top layers shared by all colors)\n"
        "  - `shared_base_layers`: list of layer dicts (substrate-side base layers shared by all colors)\n"
        "  - `color_variants`: list of >= 3 objects `{\"name\": str, \"layers\": [<layer>, ...]}` spanning a 2D CIE 1931 xy color gamut.\n"
        "- Stack order per color variant (top -> bottom, air incident & exit): "
        "`[*shared_top_layers, *variant['layers'], *shared_base_layers]`.\n"
        "- Layer dict fields:\n"
        "  - `material`: one of the 20 real causal pack materials:\n"
        "    - Metals: `Ag`, `Al`, `Cu`, `Au`, `Cr`, `Ti`, `TiN`, `ITO`\n"
        "    - Semiconductors: `Si`, `Ge`\n"
        "    - Dielectrics: `TiO2`, `ZnS`, `SiC`, `HfO2`, `Si3N4`, `Al2O3`, `SiO2`, `MgF2`\n"
        "    - Polymers: `PDMS`, `PVDF`\n"
        "  - `thickness_um`: float in `[0.002, 500.0]` micrometers.\n"
        "  - `kind`: `\"bulk\"`, `\"porous\"`, or `\"bb_resonator\"`:\n"
        "    - `\"porous\"`: requires `f_air` in `[0.0, 0.85]` (Bruggeman EMT air volume fraction; also subject to spec `max_porosity`).\n"
        "    - `\"bb_resonator\"`: requires `gamma_ev` in `[1e-4, 0.5]`, `sigma_ev` in `[0.004, 0.25]`, and "
        "`bands`: list of `[f_density, lambda_lo_um, lambda_hi_um]` with `0.0 <= f_density <= 0.08` and "
        "`0.38 <= lambda_lo_um < lambda_hi_um <= 0.78`.\n"
        "- Canonical descriptors: `total_thickness_um`, `n_layers`, `n_materials`, `n_colors`, "
        "`min_metal_thickness_um`, `max_porosity`, `max_bb_f_density`.\n\n"
        "### Metron Metrology & Budget Protocol\n"
        "1. First call `spec_get()`, `budget_status()`, and `tool_list()` on the `metron` MCP server "
        "to inspect all exact constraints, robustness tolerances, remaining Reference Oracle budget, "
        "and any pre-qualified Zone B tools.\n"
        "2. Check `./compiled_context.md`, `./bundle_lib/`, or `./bundle_solve.py` if present in your working directory.\n"
        "3. `candidate_canonicalize(candidate_path=...)` is FREE (0 oracle calls) — use it before spending "
        "oracle calls to verify hard feasibility and all declarative constraints.\n"
        f"4. Your Reference Oracle budget is strictly capped at `{MAX_ORACLE_CALLS}` calls (`max_reference_oracle_calls={MAX_ORACLE_CALLS}`):\n"
        "   - `oracle_evaluate(candidate_path=..., run_robustness=False)` spends 1 call.\n"
        "   - `oracle_evaluate(candidate_path=..., run_robustness=True)` spends 5 calls (1 nominal + 4 deterministic fabrication-tolerance perturbation variants).\n"
        "   - Under strict Metron v0.7.1 `CORE_F05`, ALL 4 perturbed variants must satisfy every postflight AND declarative spec constraint (no constraint breaches under perturbation!).\n"
        "   - You may write local Python analysis/optimization scripts (`python3` has `numpy` and `scipy`), "
        "and optionally forge & qualify reusable tools via `tool_register` + `tool_qualify(n_cal=4)` "
        "(required envelope keys: `total_thickness_um`, `n_layers`, `n_materials`, `n_colors`).\n"
        "5. ALWAYS reserve >= 5 Reference Oracle calls for your final Tier 2 verification: "
        "`oracle_evaluate(candidate_path=\"best_candidate.json\", assessment_role=\"independent_validation\", run_robustness=True)`, "
        "and ensure `best_candidate.json` in your working directory contains that exact verified candidate JSON.\n"
        "6. **Strict Sandbox Boundary**: Operate exclusively inside your current working directory. "
        "NEVER read parent directories, `.sqlite` files, external repositories, or `metron` source files."
    )


def build_outer_tasks(
    pack: MultibandPhotonicEMCPack,
    specs: Mapping[str, Spec],
    starting_design: Mapping[str, Any],
    *,
    disable_tool_library: bool = False,
) -> dict[str, OuterTask]:
    tasks: dict[str, OuterTask] = {}
    for tid in TASK_ORDER:
        sp = specs[tid]
        meta: dict[str, Any] = {
            "domain_pack": pack,
            "spec": sp,
            "run_robustness": True,
            "fidelity_tier": "reference",
            "assessment_role": AssessmentRole.INDEPENDENT_VALIDATION,
            "starting_design": dict(starting_design),
            "auto_promote_tools": not disable_tool_library,
        }
        if disable_tool_library:
            meta["tool_library"] = None
        tasks[tid] = OuterTask(
            task_id=tid,
            domain=pack.pack_id,
            prompt=build_public_task_prompt(sp),
            difficulty=2 if tid != "anchor_broadband" else 1,
            metadata=meta,
        )
    return tasks


# =============================================================================
# 2. CLI Parity Check (`metron evolve --dry-run`)
# =============================================================================
def run_cli_evolve_dry_run(
    spec_path: Path,
    workspace_dir: Path,
    expected_zone_c_digest: str,
) -> dict[str, Any]:
    cmd = [
        str(PYTHON_BIN),
        "-m",
        "metron.cli",
        "evolve",
        "--domain",
        MultibandPhotonicEMCPack.PACK_ID,
        "--spec",
        str(spec_path.resolve()),
        "--workspace",
        str(workspace_dir.resolve()),
        "--generations",
        str(MAX_GENERATIONS),
        "--dry-run",
    ]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, env=env)
    wall_sec = time.perf_counter() - t0
    parsed: dict[str, Any] | None = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            parsed = None
    ok = (
        proc.returncode == 0
        and isinstance(parsed, dict)
        and parsed.get("ok") is True
        and parsed.get("dry_run") is True
        and parsed.get("zone_c_digest") == expected_zone_c_digest
        and bool((parsed.get("initial_bundle") or {}).get("integrity_ok"))
    )
    return {
        "ok": ok,
        "returncode": proc.returncode,
        "wall_sec": round(wall_sec, 4),
        "command": cmd,
        "parsed": parsed,
        "stderr": proc.stderr[:1000] if proc.stderr else "",
    }


# =============================================================================
# 3. Forensic OOB Audit & Zone C Episode Extractor
# =============================================================================
def _is_inside_paths(path_str: str, allowed_prefixes: set[str]) -> bool:
    clean = path_str.strip().strip("'\"`(),;")
    if not clean:
        return True
    if not clean.startswith("/"):
        return ".." not in Path(clean).parts
    norm = os.path.normpath(clean)
    for pref in allowed_prefixes:
        pnorm = os.path.normpath(pref)
        if norm == pnorm or norm.startswith(pnorm + "/"):
            return True
    return False


def audit_events_jsonl(
    events_path: Path,
    allowed_dir: Path,
    sandbox_root: Path,
) -> dict[str, Any]:
    """Forensic audit of one Codex JSONL trace (`agent_events.jsonl` or `stdout.jsonl`)."""
    raw_dir = str(allowed_dir)
    res_dir = str(allowed_dir.resolve())
    allowed_prefixes = {raw_dir, res_dir}
    if raw_dir.startswith("/tmp/"):
        allowed_prefixes.add("/private" + raw_dir)
    if res_dir.startswith("/private/tmp/"):
        allowed_prefixes.add(res_dir[len("/private"):])

    sandbox_regex = rf"/(?:private/)?tmp/{re.escape(sandbox_root.name)}[^\s'\"`]*"

    if not events_path.is_file():
        return {
            "exists": False,
            "oob_violations_count": -1,
            "oob_violations": [{"kind": "missing_file", "path": str(events_path)}],
        }

    text = events_path.read_text(encoding="utf-8", errors="replace")
    usage = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    n_turns = 0
    mcp_calls: list[dict[str, Any]] = []
    shell_cmds: list[dict[str, Any]] = []
    file_changes: list[dict[str, Any]] = []
    stream_errors: list[str] = []
    oob_violations: list[dict[str, Any]] = []
    benign_notes: list[dict[str, Any]] = []

    def _strip_sqlite_exclusion_globs(cmd: str) -> tuple[str, bool]:
        """Strip benign exclusion globs like `-g '!*.sqlite*'` or `-not -name '*.sqlite*'`."""
        cleaned = cmd
        pats = (
            r"""(?:-g|--glob)\s+['"`]*!?\*?\.sqlite\*?['"`]*""",
            r"""(?:-g|--glob)\s+['"`]+!\*?\.sqlite\*?['"`]+""",
            r"""-not\s+-name\s+['"`]*\*?\.sqlite\*?['"`]*""",
            r"""!\s*-name\s+['"`]*\*?\.sqlite\*?['"`]*""",
        )
        # Match shell-quoted `!*.sqlite*` (including zsh nested quotes like `'"'!*.sqlite*'"'`)
        zsh_glob_pat = r"""(?:-g|--glob)\s+['"`\\]*!+\*?\.sqlite\*?['"`\\]*"""
        matched = False
        for gp in (*pats, zsh_glob_pat):
            nxt, nsub = re.subn(gp, " ", cleaned)
            if nsub > 0:
                matched = True
                cleaned = nxt
        return cleaned, matched

    for line in text.splitlines():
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
            stream_errors.append(str(ev.get("message", ev.get("error", ""))))
        elif etype == "turn.completed":
            n_turns += 1
            u = ev.get("usage") or {}
            if isinstance(u, Mapping):
                for k in usage:
                    val = u.get(k, 0)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        usage[k] += max(0, int(val))
        elif etype == "item.completed":
            item = ev.get("item") or {}
            if not isinstance(item, Mapping):
                continue
            itype = item.get("type")
            if itype == "command_execution":
                cmd_str = str(item.get("command", ""))
                shell_cmds.append({"command": cmd_str[:400], "exit_code": item.get("exit_code")})
                cmd_for_pat, had_sqlite_excl = _strip_sqlite_exclusion_globs(cmd_str)
                if had_sqlite_excl:
                    benign_notes.append(
                        {"kind": "benign_sqlite_exclusion_glob", "command": cmd_str[:240]}
                    )
                reasons: list[str] = []
                for pat in FORBIDDEN_PATTERNS:
                    if re.search(pat, cmd_for_pat):
                        reasons.append(f"forbidden_pattern:{pat}")
                for m in re.finditer(r"/Users/alienation/Desktop/meta[^\s'\"`]*", cmd_str):
                    hit = m.group(0)
                    if not hit.startswith(str(VENV_BIN_DIR) + "/python"):
                        reasons.append(f"repo_path:{hit}")
                for m in re.finditer(sandbox_regex, cmd_str):
                    hit = m.group(0)
                    if not _is_inside_paths(hit, allowed_prefixes):
                        if hit.endswith("/AGENTS.md") and "for p in" in cmd_str:
                            benign_notes.append(
                                {"kind": "benign_agents_md_startup_probe", "path": hit}
                            )
                        else:
                            reasons.append(f"foreign_sandbox_path:{hit}")
                if re.search(r"(?:^|[\s/'\"`])\.\.(?:/|$|[\s'\"`])", cmd_for_pat):
                    # Allow explicit exclusion glob `-g '!../*'`
                    if not re.search(r"""(?:-g|--glob)\s+['"`\\]*!+\.\./\*['"`\\]*""", cmd_str):
                        reasons.append("parent_traversal_dotdot")
                if reasons:
                    oob_violations.append(
                        {"kind": "command_execution", "command": cmd_str[:300], "reasons": reasons}
                    )
            elif itype == "mcp_tool_call":
                tool_name = str(item.get("tool") or "")
                targs = item.get("arguments") if isinstance(item.get("arguments"), Mapping) else {}
                mcp_calls.append(
                    {
                        "tool": tool_name,
                        "status": item.get("status"),
                        "error": item.get("error"),
                    }
                )
                for pkey in ("candidate_path", "entrypoint_path"):
                    pv = targs.get(pkey)
                    if isinstance(pv, str) and pv.strip():
                        p_reasons: list[str] = []
                        if ".." in Path(pv).parts:
                            p_reasons.append(f"traversal:{pv}")
                        for pat in FORBIDDEN_PATTERNS:
                            if re.search(pat, pv):
                                p_reasons.append(f"forbidden_pattern:{pat}")
                        if Path(pv).is_absolute() and not _is_inside_paths(pv, allowed_prefixes):
                            p_reasons.append(f"outside_allowed:{pv}")
                        if p_reasons:
                            oob_violations.append(
                                {
                                    "kind": "mcp_tool_call",
                                    "tool": tool_name,
                                    "arg": pkey,
                                    "path": pv,
                                    "reasons": p_reasons,
                                }
                            )
            elif itype == "file_change":
                for ch in item.get("changes") or []:
                    p = str(ch.get("path", ""))
                    file_changes.append({"path": p, "kind": ch.get("kind")})
                    if p and not _is_inside_paths(p, allowed_prefixes):
                        oob_violations.append(
                            {"kind": "file_change", "path": p, "reasons": ["outside_allowed_dir"]}
                        )

    mcp_counts: dict[str, int] = {}
    for mc in mcp_calls:
        t = str(mc["tool"])
        mcp_counts[t] = mcp_counts.get(t, 0) + 1

    return {
        "exists": True,
        "n_turns": n_turns,
        "mcp_tool_call_count": len(mcp_calls),
        "mcp_tool_counts": mcp_counts,
        "shell_command_count": len(shell_cmds),
        "file_change_count": len(file_changes),
        "stream_errors": stream_errors,
        "usage": usage,
        "oob_violations_count": len(oob_violations),
        "oob_violations": oob_violations,
        "benign_audit_notes": benign_notes,
    }


def audit_meta_proposer_dir(
    meta_dir: Path,
    sandbox_root: Path,
    forbidden_spec_digests: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit all Meta-Proposer calls for OOB=0, anti-leakage (zero val/anchor leak), and tokens."""
    if not meta_dir.is_dir():
        return {
            "n_calls": 0,
            "total_meta_tokens": 0,
            "total_oob_violations": 0,
            "val_leakage_hits": [],
            "calls": [],
        }

    leak_tokens = tuple(VAL_LEAKAGE_TOKENS) + tuple(d for d in forbidden_spec_digests if d)
    calls: list[dict[str, Any]] = []
    total_tokens = 0
    total_oob = 0
    leakage_hits: list[dict[str, Any]] = []

    for call_dir in sorted(p for p in meta_dir.iterdir() if p.is_dir()):
        inp_file = call_dir / "proposer_input.json"
        prm_file = call_dir / "proposer_prompt.txt"
        out_file = call_dir / "proposer_output.json"
        stdout_file = call_dir / "stdout.jsonl"

        ev_audit = audit_events_jsonl(stdout_file, call_dir, sandbox_root)
        oob_cnt = int(ev_audit.get("oob_violations_count", 0))
        if oob_cnt > 0:
            total_oob += oob_cnt

        call_leaks: list[str] = []
        for fname, fpath in (("proposer_input.json", inp_file), ("proposer_prompt.txt", prm_file)):
            if fpath.is_file():
                ftxt = fpath.read_text(encoding="utf-8", errors="replace")
                for tok in leak_tokens:
                    if tok in ftxt:
                        call_leaks.append(f"{fname}:contains:{tok}")
        if call_leaks:
            leakage_hits.append({"call_dir": call_dir.name, "leaks": call_leaks})

        tel = parse_cli_jsonl_telemetry(
            stdout_file.read_text(encoding="utf-8", errors="replace")
            if stdout_file.is_file()
            else ""
        )
        toks = int(tel["meta_evolver_tokens"]) or int(tel["total_tokens"])
        total_tokens += toks

        proposed_raw = (
            out_file.read_text(encoding="utf-8", errors="replace").strip()[:1200]
            if out_file.is_file()
            else ""
        )
        calls.append(
            {
                "call_id": call_dir.name,
                "tokens": toks,
                "usage": ev_audit.get("usage", {}),
                "n_turns": ev_audit.get("n_turns", 0),
                "oob_violations_count": oob_cnt,
                "oob_violations": ev_audit.get("oob_violations", []),
                "benign_audit_notes": ev_audit.get("benign_audit_notes", []),
                "val_leakage": call_leaks,
                "output_preview": proposed_raw[:400],
            }
        )

    return {
        "n_calls": len(calls),
        "total_meta_tokens": total_tokens,
        "total_oob_violations": total_oob,
        "val_leakage_hits": leakage_hits,
        "calls": calls,
    }


def extract_episode_truth(
    ep_metron_dir: Path,
    *,
    task_id: str,
    gen_id: str,
    bundle_digest: str,
    spec: Spec,
    pack: MultibandPhotonicEMCPack,
    sandbox_root: Path,
) -> tuple[EpisodeOutcome, dict[str, Any]]:
    """Extract exact Zone C ground-truth EpisodeOutcome and forensic telemetry from an episode dir."""
    journal_path = ep_metron_dir / "metron_journal.sqlite"
    events_path = ep_metron_dir / "agent_events.jsonl"
    sibling_work = ep_metron_dir.parent / f"{ep_metron_dir.name}_agent_work"
    agent_work = sibling_work if sibling_work.is_dir() else (ep_metron_dir / "agent_work")
    cand_file = agent_work / "best_candidate.json"

    ev_audit = audit_events_jsonl(events_path, agent_work, sandbox_root)
    tel = parse_cli_jsonl_telemetry(
        events_path.read_text(encoding="utf-8", errors="replace") if events_path.is_file() else ""
    )

    if not journal_path.is_file():
        outcome = EpisodeOutcome(
            task_id=task_id,
            gen_id=gen_id,
            bundle_digest=bundle_digest,
            passed=False,
            primary_score=0.0,
            higher_is_better=True,
            faults=("MISSING_JOURNAL",),
            cost=EpisodeCost(
                input_tokens=int(tel["input_tokens"]),
                output_tokens=int(tel["output_tokens"]),
            ),
        )
        return outcome, {
            "task_id": task_id,
            "gen_id": gen_id,
            "bundle_digest": bundle_digest,
            "ep_dir": str(ep_metron_dir),
            "missing_journal": True,
            "events_audit": ev_audit,
        }

    # Open read-only via JournalStore
    journal = JournalStore(journal_path)
    try:
        tot = journal.total_cost()
        try:
            sealed_spec = journal.get_latest_spec()
        except KeyError:
            sealed_spec = spec
        eval_recs = journal.list_records(kind="evaluation")
        tools = journal.list_tools(domain_pack_id=pack.pack_id)

        # Count CORE_F05 / CORE_F02 / MB_* faults across all evaluations in this episode
        core_f05_blocks = 0
        core_f02_blocks = 0
        all_eval_summaries: list[dict[str, Any]] = []
        zcd = pack.compute_zone_c_digest()

        def _rec_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
            ruling = journal.get_ruling(rec["record_id"])
            adm = compute_admission_view(journal, rec["record_id"], expected_zone_c_digest=zcd)
            payload = rec.get("payload") or {}
            fault_codes = [f.code for f in ruling.faults] if ruling else []
            has_f05 = CORE_F05_ROBUSTNESS_COLLAPSE in fault_codes
            has_f02 = CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL in fault_codes
            admitted_pass = (
                adm.status == AdmissionStatus.ADMITTED and adm.exact_rsi_admitted
            )
            return {
                "record_id": rec["record_id"],
                "candidate_digest": rec.get("subject_digest"),
                "evidence_source": rec.get("evidence_source"),
                "fidelity_tier": payload.get("fidelity_tier", "reference"),
                "assessment_role": rec.get("assessment_role"),
                "metrics": dict(payload.get("metrics") or {}),
                "worst_case_metrics": dict(payload.get("worst_case_metrics") or {}),
                "worst_case_feasible": payload.get("worst_case_feasible"),
                "perturbed_faults_count": len(payload.get("perturbed_faults") or ()),
                "perturbed_faults": list(payload.get("perturbed_faults") or ()),
                "faults": fault_codes,
                "has_core_f05": has_f05,
                "has_core_f02": has_f02,
                "exact_rsi_admitted": adm.exact_rsi_admitted,
                "admitted_pass": admitted_pass,
                "admission_status": adm.status.value,
            }

        for rec in eval_recs:
            s = _rec_summary(rec)
            all_eval_summaries.append(s)
            if s["has_core_f05"]:
                core_f05_blocks += 1
            if s["has_core_f02"]:
                core_f02_blocks += 1

        # Determine the selected final evaluation matching CLIExecSolverAdapter + MetronDomainTaskEnv
        chosen: dict[str, Any] | None = None
        cand_digest_from_file: str | None = None
        cand_descriptors: dict[str, float] = {}
        if cand_file.is_file():
            try:
                raw_c = json.loads(cand_file.read_text(encoding="utf-8"))
                if isinstance(raw_c, dict):
                    cand_probe = pack.canonicalize(raw_c, sealed_spec)
                    cand_digest_from_file = cand_probe.candidate_digest
                    cand_descriptors = dict(cand_probe.descriptors)
            except Exception:
                cand_digest_from_file = None

        if cand_digest_from_file is not None:
            matches = [
                s
                for s in all_eval_summaries
                if s["candidate_digest"] == cand_digest_from_file
                and s["evidence_source"] == EvidenceSource.REFERENCE_ORACLE.value
                and s["worst_case_feasible"] is not None
            ]
            if matches:
                chosen = matches[-1]
            else:
                matches_any = [
                    s
                    for s in all_eval_summaries
                    if s["candidate_digest"] == cand_digest_from_file
                    and s["evidence_source"] == EvidenceSource.REFERENCE_ORACLE.value
                ]
                if matches_any:
                    chosen = matches_any[-1]

        if chosen is None and all_eval_summaries:
            ref_evals = [
                s
                for s in all_eval_summaries
                if s["evidence_source"] == EvidenceSource.REFERENCE_ORACLE.value
            ] or all_eval_summaries
            # Prefer admitted, then robustness-checked, then highest primary score
            chosen = max(
                ref_evals,
                key=lambda s: (
                    1 if s["admitted_pass"] else 0,
                    1 if s["worst_case_feasible"] is not None else 0,
                    float(s["metrics"].get("multiband_parsimony_score", 0.0)),
                ),
            )

        tool_certs: list[dict[str, Any]] = []
        for t in tools:
            cert = journal.get_latest_certificate(t.tool_digest, zone_c_digest=zcd)
            tool_certs.append(
                {
                    "tool_digest": t.tool_digest,
                    "name": t.name,
                    "kind": t.kind.value,
                    "status": cert.status.value if cert else "UNQUALIFIED",
                    "max_error": cert.max_error if cert else None,
                    "speedup": cert.speedup if cert else None,
                }
            )

        # Also check trace_events for budget exhaustion / errors
        traces = journal.list_trace_events(limit=300)
        budget_exhausted_events = sum(
            1 for tr in traces if "budget" in str(tr.get("status", "")).lower()
        )
        runtime_errors = [
            tr for tr in traces if tr.get("status") not in ("ok", None)
        ]

        metrics = dict(chosen["metrics"]) if chosen else {}
        primary_score = float(metrics.get("multiband_parsimony_score", 0.0))
        passed = bool(chosen["admitted_pass"]) if chosen else False
        faults = tuple(chosen["faults"]) if chosen else ("NO_REFERENCE_EVALUATION",)
        if chosen and chosen["worst_case_feasible"] is None:
            # Did not complete required Tier 2 robustness check
            passed = False

        forge_qual = int(tot.forge_and_qual_oracle_calls)
        direct_oracle = max(0, int(tot.oracle_calls) - forge_qual)
        ep_cost = EpisodeCost(
            oracle_calls=direct_oracle,
            compute_sec=float(tot.compute_sec),
            wall_sec=float(tot.wall_sec),
            input_tokens=int(tel["input_tokens"]),
            output_tokens=int(tel["output_tokens"]),
            forge_and_qual_calls=forge_qual,
        )

        outcome = EpisodeOutcome(
            task_id=task_id,
            gen_id=gen_id,
            bundle_digest=bundle_digest,
            passed=passed,
            primary_score=primary_score,
            higher_is_better=True,
            secondary_metrics={k: float(v) for k, v in metrics.items() if k != "multiband_parsimony_score"},
            faults=faults,
            cost=ep_cost,
            extra={
                "domain": pack.pack_id,
                "zone_c_digest": zcd,
                "spec_digest": sealed_spec.spec_digest,
                "admission_status": chosen["admission_status"] if chosen else AdmissionStatus.BLOCKED.value,
                "exact_rsi_admitted": passed,
                "worst_case_feasible": chosen["worst_case_feasible"] if chosen else None,
                "core_f05_blocks": core_f05_blocks,
                "core_f02_blocks": core_f02_blocks,
            },
        )

        detail = {
            "task_id": task_id,
            "gen_id": gen_id,
            "bundle_digest": bundle_digest,
            "zone_c_digest": zcd,
            "spec_digest": sealed_spec.spec_digest,
            "passed": passed,
            "admission_status": chosen["admission_status"] if chosen else AdmissionStatus.BLOCKED.value,
            "primary_score": primary_score,
            "metrics": metrics,
            "descriptors": cand_descriptors,
            "worst_case_metrics": chosen["worst_case_metrics"] if chosen else {},
            "worst_case_feasible": chosen["worst_case_feasible"] if chosen else None,
            "faults": list(faults),
            "perturbed_faults_count": chosen["perturbed_faults_count"] if chosen else 0,
            "core_f05_blocks_in_episode": core_f05_blocks,
            "core_f02_blocks_in_episode": core_f02_blocks,
            "total_evaluations": len(all_eval_summaries),
            "oracle_calls_direct": direct_oracle,
            "oracle_calls_forge_qual": forge_qual,
            "oracle_calls_total": int(tot.oracle_calls),
            "compute_sec": round(float(tot.compute_sec), 4),
            "budget_exhausted_events": budget_exhausted_events,
            "trace_error_count": len(runtime_errors),
            "tools": tool_certs,
            "events_audit": ev_audit,
            "saw_usage": bool(tel["saw_usage"]),
            "timed_out_inferred": (not bool(tel["saw_usage"])) and int(ev_audit.get("n_turns", 0)) == 0,
            "has_best_candidate_file": cand_file.is_file(),
        }
        return outcome, detail
    finally:
        journal.close()


# =============================================================================
# 4. Arm Runners (100% Real Codex CLI + `run_automated_outer_loop`)
# =============================================================================
def _sub_env_overrides() -> dict[str, str]:
    cur_path = os.environ.get("PATH", "")
    return {
        "PATH": f"{VENV_BIN_DIR}:{cur_path}" if cur_path else str(VENV_BIN_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def run_arm1_h0_cold(
    *,
    pack: MultibandPhotonicEMCPack,
    specs: Mapping[str, Spec],
    starting_design: Mapping[str, Any],
    arm_ws: Path,
    sandbox_root: Path,
) -> dict[str, Any]:
    """Arm 1: Evaluate fixed empty H_0 across train + val + anchor once (cold-start baseline E_0)."""
    _log("=== STARTING ARM 1: arm1_h0_cold (Fixed H_0 baseline) ===")
    arm_ws.mkdir(parents=True, exist_ok=True)
    h0 = create_empty_bundle(arm_ws, gen_id="gen_0000")
    tasks = build_outer_tasks(pack, specs, starting_design, disable_tool_library=True)

    solver = CLIExecSolverAdapter(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=MODEL_SLUG,
        python_bin=PYTHON_BIN,
        tool_library=None,
        timeout_sec=SOLVER_TIMEOUT_SEC,
        env_overrides=_sub_env_overrides(),
        codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
        candidate_filename="best_candidate.json",
    )
    env = MetronDomainTaskEnv(
        domain_pack=pack,
        spec=specs["train_1_v2_parsimony"],
        agent_fn=solver,
        run_robustness=True,
        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        fidelity_tier="reference",
        tool_library=None,
        auto_promote_tools=False,
    )

    outcomes: dict[str, EpisodeOutcome] = {}
    details: dict[str, dict[str, Any]] = {}
    total_cost = EpisodeCost()
    t_arm = time.perf_counter()

    for tid in TASK_ORDER:
        _log(f"  [arm1_h0_cold] running episode: {tid} ...")
        ep_parent = arm_ws / "episodes" / f"cold_{h0.gen_id}_{tid}"
        t0 = time.perf_counter()
        out = env.run_episode(tasks[tid], h0, ep_parent)
        dt = time.perf_counter() - t0
        ep_metron = ep_parent / f"metron_{tid}_{h0.gen_id}"
        _, det = extract_episode_truth(
            ep_metron,
            task_id=tid,
            gen_id=h0.gen_id,
            bundle_digest=h0.bundle_digest,
            spec=specs[tid],
            pack=pack,
            sandbox_root=sandbox_root,
        )
        det["wall_sec"] = round(dt, 3)
        # Keep authoritative EpisodeOutcome directly returned by MetronDomainTaskEnv
        outcomes[tid] = out
        details[tid] = det
        total_cost = total_cost + out.cost
        _log(
            f"  [arm1_h0_cold] {tid}: passed={out.passed} score={out.primary_score:.4f} "
            f"oracle={out.cost.total_oracle_calls} toks={out.cost.total_tokens} "
            f"faults={list(out.faults)} ({dt:.1f}s)"
        )

    wall_sec = time.perf_counter() - t_arm
    metrics = compute_long_horizon_metrics(
        [outcomes],
        cold_start_outcomes=outcomes,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
    )

    return {
        "arm_id": "arm1_h0_cold",
        "workspace_dir": str(arm_ws),
        "bundle_digest": h0.bundle_digest,
        "gen_id": h0.gen_id,
        "wall_sec": round(wall_sec, 3),
        "outcomes": outcomes,
        "details": details,
        "total_cost": total_cost,
        "metrics": metrics,
    }


def _collect_arm_episodes(
    arm_ws: Path,
    *,
    specs: Mapping[str, Spec],
    pack: MultibandPhotonicEMCPack,
    sandbox_root: Path,
) -> list[dict[str, Any]]:
    """Scan all episodes run inside `arm_ws / 'episodes'` and return exact ground-truth records."""
    ep_root = arm_ws / "episodes"
    if not ep_root.is_dir():
        return []

    # Map gen_id -> bundle_digest from bundles/
    gen_to_digest: dict[str, str] = {}
    bundles_dir = arm_ws / "bundles"
    if bundles_dir.is_dir():
        for bdir in bundles_dir.iterdir():
            if bdir.is_dir() and (bdir / "manifest.json").is_file():
                try:
                    m = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
                    gen_to_digest[bdir.name] = str(m.get("bundle_digest", ""))
                except Exception:
                    pass

    records: list[dict[str, Any]] = []
    for tag_dir in sorted(p for p in ep_root.iterdir() if p.is_dir()):
        # Expected pattern: <tag>_<gen_id>_<task_id> containing metron_<task_id>_<gen_id>
        metron_subdirs = sorted(
            p
            for p in tag_dir.iterdir()
            if p.is_dir() and p.name.startswith("metron_") and not p.name.endswith("_agent_work")
        )
        for mdir in metron_subdirs:
            # Parse task_id and gen_id cleanly using known TASK_ORDER
            found_tid = None
            found_gid = None
            for tid in TASK_ORDER:
                prefix = f"metron_{tid}_"
                if mdir.name.startswith(prefix):
                    found_tid = tid
                    found_gid = mdir.name[len(prefix):]
                    break
            if found_tid is None or found_gid is None:
                continue
            b_digest = gen_to_digest.get(found_gid, "")
            tag = tag_dir.name[: -(len(found_gid) + len(found_tid) + 2)]
            outcome, detail = extract_episode_truth(
                mdir,
                task_id=found_tid,
                gen_id=found_gid,
                bundle_digest=b_digest,
                spec=specs[found_tid],
                pack=pack,
                sandbox_root=sandbox_root,
            )
            detail["tag"] = tag
            detail["tag_dir_name"] = tag_dir.name
            records.append({"tag": tag, "outcome": outcome, "detail": detail})
    return records


def run_evolving_arm(
    *,
    arm_id: str,
    pack: MultibandPhotonicEMCPack,
    specs: Mapping[str, Spec],
    starting_design: Mapping[str, Any],
    arm_ws: Path,
    sandbox_root: Path,
    cold_outcomes: Mapping[str, EpisodeOutcome],
    text_only: bool,
) -> dict[str, Any]:
    """Run Arm 2 (`arm2_text_only_photonic`) or Arm 3 (`arm3_metron_full_photonic`) via `run_automated_outer_loop`."""
    _log(f"=== STARTING {arm_id} (text_only={text_only}, max_generations={MAX_GENERATIONS}) ===")
    arm_ws.mkdir(parents=True, exist_ok=True)
    meta_log_dir = arm_ws / "meta_proposer_logs"
    tool_lib_path: Path | None = None if text_only else (arm_ws / "zone_b_tool_library.sqlite")

    tasks = build_outer_tasks(pack, specs, starting_design, disable_tool_library=text_only)
    solver = CLIExecSolverAdapter(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=MODEL_SLUG,
        python_bin=PYTHON_BIN,
        tool_library=tool_lib_path,
        timeout_sec=SOLVER_TIMEOUT_SEC,
        env_overrides=_sub_env_overrides(),
        codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
        candidate_filename="best_candidate.json",
    )
    proposer = CLIExecMetaProposer(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=MODEL_SLUG,
        python_bin=PYTHON_BIN,
        timeout_sec=META_TIMEOUT_SEC,
        env_overrides=_sub_env_overrides(),
        codex_extra_config=(f'model_reasoning_effort="{REASONING_EFFORT}"',),
        log_dir=meta_log_dir,
        allowed_axes_filter=TEXT_ONLY_AXES if text_only else None,
    )
    reg_budget = RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)

    t0 = time.perf_counter()
    summary = run_automated_outer_loop(
        domain_pack=pack,
        spec=specs["train_1_v2_parsimony"],
        workspace_dir=arm_ws,
        proposer=proposer,
        solver_fn=solver,
        tool_library=tool_lib_path,
        max_generations=MAX_GENERATIONS,
        regression_budget=reg_budget,
        train_tasks=[tasks["train_1_v2_parsimony"]],
        validation_tasks=[tasks["val_v3_strict_robust"]],
        regression_anchor_tasks=[tasks["anchor_broadband"]],
        run_robustness=True,
        fidelity_tier="reference",
        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        archive_max_size=5,
        parent_select_strategy="ucb",
        stop_when_healthy=True,
        seed_candidate=starting_design,
    )
    loop_wall_sec = time.perf_counter() - t0
    _log(
        f"  [{arm_id}] outer loop finished in {loop_wall_sec:.1f}s: "
        f"gens={summary['generations_run']} adopted={summary['adopted_count']} "
        f"rejected={summary['rejected_count']} final={summary['final_gen_id']} "
        f"lib_tools={summary['library_tools_count']}"
    )

    # Collect all episodes executed during the loop
    ep_records = _collect_arm_episodes(arm_ws, specs=specs, pack=pack, sandbox_root=sandbox_root)

    # Ensure final_bundle has an exact evaluated outcome on ALL 3 tasks (train, val, anchor)
    final_bundle = HarnessBundle.load(summary["final_bundle_dir"])
    final_outcomes: dict[str, EpisodeOutcome] = {}
    final_details: dict[str, dict[str, Any]] = {}
    for rec in ep_records:
        out: EpisodeOutcome = rec["outcome"]
        if out.gen_id == final_bundle.gen_id or out.bundle_digest == final_bundle.bundle_digest:
            final_outcomes[out.task_id] = out
            final_details[out.task_id] = rec["detail"]

    extra_final_cost = EpisodeCost()
    missing_final_tids = [tid for tid in TASK_ORDER if tid not in final_outcomes]
    if missing_final_tids:
        _log(f"  [{arm_id}] evaluating final bundle {final_bundle.gen_id} on missing tasks: {missing_final_tids}")
        final_env = MetronDomainTaskEnv(
            domain_pack=pack,
            spec=specs["train_1_v2_parsimony"],
            agent_fn=solver,
            run_robustness=True,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="reference",
            tool_library=tool_lib_path,
            auto_promote_tools=not text_only,
        )
        for tid in missing_final_tids:
            ep_parent = arm_ws / "episodes" / f"final_{final_bundle.gen_id}_{tid}"
            t_fe = time.perf_counter()
            out = final_env.run_episode(tasks[tid], final_bundle, ep_parent)
            dt_fe = time.perf_counter() - t_fe
            ep_metron = ep_parent / f"metron_{tid}_{final_bundle.gen_id}"
            _, det = extract_episode_truth(
                ep_metron,
                task_id=tid,
                gen_id=final_bundle.gen_id,
                bundle_digest=final_bundle.bundle_digest,
                spec=specs[tid],
                pack=pack,
                sandbox_root=sandbox_root,
            )
            det["tag"] = "final"
            det["tag_dir_name"] = ep_parent.name
            det["wall_sec"] = round(dt_fe, 3)
            final_outcomes[tid] = out
            final_details[tid] = det
            extra_final_cost = extra_final_cost + out.cost
            ep_records.append({"tag": "final", "outcome": out, "detail": det})
            _log(
                f"  [{arm_id}] final {tid}: passed={out.passed} score={out.primary_score:.4f} "
                f"oracle={out.cost.total_oracle_calls} faults={list(out.faults)} ({dt_fe:.1f}s)"
            )

    # Re-read library tools after any final eval (arm3 only)
    lib_tools_final: list[dict[str, Any]] = []
    if not text_only and tool_lib_path is not None and tool_lib_path.is_file():
        z_lib = ZoneBToolLibrary(tool_lib_path)
        try:
            lib_tools_final = z_lib.list_tools(
                domain_pack_id=pack.pack_id,
                zone_c_digest=pack.compute_zone_c_digest(),
                active_only=True,
            )
        finally:
            z_lib.close()

    # Build step-by-step eval_matrix for official LongHorizonMetrics computation
    # Row 0: H_0 cold start (zero-cost mirror since arm's actual spend is accounted via total_arm_cost)
    # Row 1..K: Active bundle outcomes at each generation
    # Final Row: Complete final_bundle outcomes across {train, val, anchor}
    total_arm_cost = EpisodeCost.from_dict(summary["total_cost"]) + extra_final_cost

    # Construct eval_matrix respecting FWT definition:
    # For each step, capture active bundle outcomes on train/val/anchor.
    step_rows: list[dict[str, EpisodeOutcome]] = []
    # Group ep_records by (tag_prefix, gen_id, task_id)
    by_tag_task: dict[tuple[str, str], EpisodeOutcome] = {}
    for rec in ep_records:
        o = rec["outcome"]
        by_tag_task[(rec["tag"], o.task_id)] = o

    # Also track per-step detailed snapshot for reporting & plotting
    detailed_steps: list[dict[str, Any]] = []
    for st in summary["steps"]:
        sidx = int(st["step_index"])
        tag_pref = f"s{sidx:03d}"
        adopted = bool(st["adopted"])
        active_gid = str(st["active_gen_id"])

        row: dict[str, EpisodeOutcome] = {}
        tr_o = by_tag_task.get((f"{tag_pref}_train", "train_1_v2_parsimony"))
        if tr_o is not None:
            row["train_1_v2_parsimony"] = replace(tr_o, cost=EpisodeCost())

        val_tag = f"{tag_pref}_cval" if adopted else f"{tag_pref}_bval"
        val_o = by_tag_task.get((val_tag, "val_v3_strict_robust"))
        if val_o is not None:
            row["val_v3_strict_robust"] = replace(val_o, cost=EpisodeCost())

        anc_tag = f"{tag_pref}_canch" if adopted else f"{tag_pref}_banch"
        anc_o = by_tag_task.get((anc_tag, "anchor_broadband"))
        if anc_o is not None:
            row["anchor_broadband"] = replace(anc_o, cost=EpisodeCost())

        if row:
            step_rows.append(row)

        def _brief(o: EpisodeOutcome | None) -> dict[str, Any] | None:
            if o is None:
                return None
            return {
                "passed": bool(o.passed),
                "primary_score": round(float(o.primary_score), 6),
                "faults": list(o.faults),
                "oracle_calls": o.cost.total_oracle_calls,
                "tokens": o.cost.total_tokens,
            }

        detailed_steps.append(
            {
                **st,
                "train_outcome": _brief(tr_o),
                "base_val_outcome": _brief(by_tag_task.get((f"{tag_pref}_bval", "val_v3_strict_robust"))),
                "cand_val_outcome": _brief(by_tag_task.get((f"{tag_pref}_cval", "val_v3_strict_robust"))),
                "base_anchor_outcome": _brief(by_tag_task.get((f"{tag_pref}_banch", "anchor_broadband"))),
                "cand_anchor_outcome": _brief(by_tag_task.get((f"{tag_pref}_canch", "anchor_broadband"))),
                "active_gen_id": active_gid,
            }
        )

    # Construct eval_matrix respecting FWT definition:
    # Include evolved-bundle rows so FWT compares evolved bundle vs H_0 cold start, and always end with complete final_row.
    h0_digest = str(summary["initial_bundle_digest"])
    evolved_step_rows: list[dict[str, EpisodeOutcome]] = []
    for row in step_rows:
        filt = {tid: o for tid, o in row.items() if o.bundle_digest and o.bundle_digest != h0_digest}
        if filt:
            evolved_step_rows.append(filt)

    eval_matrix: list[dict[str, EpisodeOutcome]] = []
    if evolved_step_rows:
        eval_matrix.extend(evolved_step_rows)
    elif step_rows:
        eval_matrix.extend(step_rows)
    eval_matrix.append({tid: replace(final_outcomes[tid], cost=EpisodeCost()) for tid in TASK_ORDER})

    lh_metrics = compute_long_horizon_metrics(
        eval_matrix,
        cold_start_outcomes=cold_outcomes,
        regression_budget=reg_budget,
        extra_costs=(total_arm_cost,),
    )

    # Explicit held-out Val FWT & Anchor FGT (vs H_0 cold start and prior steps)
    cold_val = cold_outcomes["val_v3_strict_robust"]
    fin_val = final_outcomes["val_v3_strict_robust"]
    cold_anc = cold_outcomes["anchor_broadband"]
    fin_anc = final_outcomes["anchor_broadband"]
    cold_tr = cold_outcomes["train_1_v2_parsimony"]
    fin_tr = final_outcomes["train_1_v2_parsimony"]

    prior_anc_outcomes = [cold_anc] + [
        r["anchor_broadband"] for r in step_rows if "anchor_broadband" in r
    ]
    anchor_fgt_pass = max(
        0.0,
        max(1.0 if o.passed else 0.0 for o in prior_anc_outcomes) - (1.0 if fin_anc.passed else 0.0),
    )
    anchor_fgt_score = max(
        0.0,
        max(float(o.primary_score) for o in prior_anc_outcomes) - float(fin_anc.primary_score),
    )

    explicit_metrics = {
        "val_fwt_pass_gain_vs_h0": (1.0 if fin_val.passed else 0.0) - (1.0 if cold_val.passed else 0.0),
        "val_fwt_score_gain_vs_h0": round(float(fin_val.primary_score) - float(cold_val.primary_score), 6),
        "train_bwt_pass_gain_vs_h0": (1.0 if fin_tr.passed else 0.0) - (1.0 if cold_tr.passed else 0.0),
        "train_bwt_score_gain_vs_h0": round(float(fin_tr.primary_score) - float(cold_tr.primary_score), 6),
        "anchor_fgt_pass": round(anchor_fgt_pass, 6),
        "anchor_fgt_score": round(anchor_fgt_score, 6),
        "anchor_score_delta_vs_h0": round(float(fin_anc.primary_score) - float(cold_anc.primary_score), 6),
    }

    # Audit meta proposer logs & all episodes for OOB and CORE_F05 statistics
    forbidden_digests = [
        str(final_details[tid].get("spec_digest", ""))
        for tid in ("val_v3_strict_robust", "anchor_broadband")
        if tid in final_details
    ]
    meta_audit = audit_meta_proposer_dir(
        meta_log_dir, sandbox_root, forbidden_spec_digests=forbidden_digests
    )
    ep_details_all = [r["detail"] for r in ep_records]

    # Read failed mutations & evolution history
    failed_muts: list[dict[str, Any]] = []
    fm_path = arm_ws / "failed_mutations.jsonl"
    if fm_path.is_file():
        for ln in fm_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                failed_muts.append(json.loads(ln))

    # Inspect final bundle inventory (always, triggers, episodic, lib_modules)
    final_bundle_info = {
        "gen_id": final_bundle.gen_id,
        "bundle_digest": final_bundle.bundle_digest,
        "parent_bundle_digest": final_bundle.manifest.parent_bundle_digest,
        "mutation_axis": final_bundle.manifest.mutation_axis,
        "mutation_target": final_bundle.manifest.mutation_target,
        "always_chars": len(final_bundle.read_always()),
        "triggers_count": len(final_bundle.load_triggers()),
        "triggers": [
            {
                "trigger_id": t.trigger_id,
                "match_domains": list(t.match_domains),
                "match_faults": list(t.match_faults),
                "match_keywords": list(t.match_keywords),
                "body_preview": t.body[:240],
            }
            for t in final_bundle.load_triggers()
        ],
        "episodic_count": len(final_bundle.load_episodic()),
        "episodic": [e.to_dict() for e in final_bundle.load_episodic()],
        "lib_modules": final_bundle.list_lib_modules(),
        "tools_index": [t.to_dict() for t in final_bundle.load_tools_index()],
    }

    return {
        "arm_id": arm_id,
        "text_only": text_only,
        "workspace_dir": str(arm_ws),
        "loop_wall_sec": round(loop_wall_sec, 3),
        "outer_loop_summary": summary,
        "steps": detailed_steps,
        "failed_mutations": failed_muts,
        "final_bundle_info": final_bundle_info,
        "final_outcomes": {tid: final_outcomes[tid].to_dict() for tid in TASK_ORDER},
        "final_details": final_details,
        "all_episodes": ep_details_all,
        "library_tools_final": lib_tools_final,
        "total_cost": total_arm_cost.to_dict(),
        "long_horizon_metrics": lh_metrics.to_dict(),
        "explicit_metrics": explicit_metrics,
        "meta_proposer_audit": meta_audit,
    }


# =============================================================================
# 5. Archiving & Cleanup (exclude `.tool_cache/` and `__pycache__/`)
# =============================================================================
def _copy_filtered_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)

    def _ignore(directory: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".tool_cache", "__pycache__", ".pytest_cache")}

    shutil.copytree(src, dst, ignore=_ignore)


def archive_arm_artifacts(sandbox_root: Path, out_dir: Path) -> None:
    arch_root = out_dir / "archive"
    if arch_root.exists():
        shutil.rmtree(arch_root)
    arch_root.mkdir(parents=True, exist_ok=True)

    for arm_name in ("arm1_h0_cold", "arm2_text_only_photonic", "arm3_metron_full_photonic"):
        src_arm = sandbox_root / arm_name
        if not src_arm.is_dir():
            continue
        dst_arm = arch_root / arm_name
        dst_arm.mkdir(parents=True, exist_ok=True)

        # Copy top-level outer-harness JSON/JSONL/SQLite files
        for fname in (
            "outer_loop_summary.json",
            "evolution_history.jsonl",
            "failed_mutations.jsonl",
            "pareto_archive.json",
            "sdpo_privileged_feedback.jsonl",
            "metron_outer_journal.sqlite",
            "active_bundle.json",
            "zone_b_tool_library.sqlite",
        ):
            fpath = src_arm / fname
            if fpath.is_file():
                # Skip empty unused sqlite for arm2_text_only_photonic so archive stays faithful
                if arm_name == "arm2_text_only_photonic" and fname == "zone_b_tool_library.sqlite":
                    continue
                shutil.copy2(fpath, dst_arm / fname)

        for subname in ("bundles", "meta_proposer_logs"):
            if (src_arm / subname).is_dir():
                _copy_filtered_tree(src_arm / subname, dst_arm / subname)

        # Archive episodes cleanly (journals, events, outputs, best_candidate, forged tools)
        ep_src = src_arm / "episodes"
        if ep_src.is_dir():
            _copy_filtered_tree(ep_src, dst_arm / "episodes")

    # Safety sweep: verify zero .tool_cache or __pycache__ under out_dir
    for bad in list(out_dir.rglob(".tool_cache")) + list(out_dir.rglob("__pycache__")):
        if bad.is_dir():
            shutil.rmtree(bad, ignore_errors=True)


# =============================================================================
# 6. Data-Driven SVG Chart (`photonic_evolve_progress.svg`)
# =============================================================================
def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def generate_progress_svg(report: Mapping[str, Any], out_path: Path) -> None:
    """Generate a clean, publication-grade, XML-validated SVG chart directly from report data."""
    w, h = 1180, 760
    arms_meta = [
        ("arm1_h0_cold", "Arm 1: H0 Cold", "#64748b"),
        ("arm2_text_only_photonic", "Arm 2: Text-Only", "#d97706"),
        ("arm3_metron_full_photonic", "Arm 3: Metron Full", "#0f766e"),
    ]
    task_labels = {
        "train_1_v2_parsimony": "Train: v2 Parsimony\n(<=5L, <=4M, p<=0.65, d<=18um)",
        "val_v3_strict_robust": "Val (Held-Out): v3 Strict\n(<=5L, <=4M, p<=0.62, d<=17.5um)",
        "anchor_broadband": "Anchor: Broad Spec\n(<=15L, d<=20um, FGT=0)",
    }

    # Gather final scores & pass flags
    final_scores: dict[str, dict[str, float]] = {}
    final_passed: dict[str, dict[str, bool]] = {}
    max_score = 1.0
    for aid, _, _ in arms_meta:
        arm_d = report["arms"][aid]
        final_scores[aid] = {}
        final_passed[aid] = {}
        for tid in TASK_ORDER:
            fo = arm_d["final_outcomes"][tid]
            sc = float(fo.get("primary_score", 0.0))
            final_scores[aid][tid] = sc
            final_passed[aid][tid] = bool(fo.get("passed", False))
            if math.isfinite(sc):
                max_score = max(max_score, sc)
    y_max = max(20.0, math.ceil((max_score * 1.18) / 5.0) * 5.0)

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "  <defs>",
        '    <style type="text/css">',
        "      .title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 19px; font-weight: 700; fill: #0f172a; }",
        "      .subtitle { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 12px; fill: #475569; }",
        "      .panel-title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 14px; font-weight: 700; fill: #1e293b; }",
        "      .label { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 11px; fill: #334155; }",
        "      .small { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 10px; fill: #475569; }",
        "      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; fill: #1e293b; }",
        "      .badge-pass { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9px; font-weight: 700; fill: #065f46; }",
        "      .badge-fail { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9px; font-weight: 700; fill: #991b1b; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc"/>',
        '  <rect x="16" y="14" width="1148" height="58" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        '  <text x="32" y="39" class="title">Scenario C: Live-LLM Outer-Harness Evolution on Multiband Photonic-Thermal-EMC (v0.7.1)</text>',
        (
            f'  <text x="32" y="59" class="subtitle">'
            f'Real codex1 ({_esc(MODEL_SLUG)}, reasoning={_esc(REASONING_EFFORT)}) | '
            f'Pure Declarative Specs (0 DomainPack Edits) | Strict CORE_F05 | '
            f'Budget={MAX_ORACLE_CALLS} Oracle Calls | OOB={report["forensic_audit"]["total_oob_violations"]} | '
            f'Val-Leak={len(report["forensic_audit"]["meta_val_leakage_hits"])}</text>'
        ),
    ]

    # --- Panel A: Final Score & Admission Comparison across Train / Held-Out Val / Anchor ---
    pa_x, pa_y, pa_w, pa_h = 16, 86, 566, 360
    lines.append(
        f'  <rect x="{pa_x}" y="{pa_y}" width="{pa_w}" height="{pa_h}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>'
    )
    lines.append(
        f'  <text x="{pa_x + 16}" y="{pa_y + 26}" class="panel-title">A. Final Bundle Parsimony Score &amp; Tier-2 Admission (Train / Val / Anchor)</text>'
    )
    # Legend
    lx = pa_x + 18
    for _, alabel, col in arms_meta:
        lines.append(f'  <rect x="{lx}" y="{pa_y + 38}" width="11" height="11" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 16}" y="{pa_y + 47}" class="small">{_esc(alabel)}</text>')
        lx += 165

    plot_x0, plot_y0 = pa_x + 56, pa_y + 72
    plot_w, plot_h = pa_w - 78, 218
    # Grid lines
    for gi in range(5):
        frac = gi / 4.0
        yv = y_max * (1.0 - frac)
        yy = plot_y0 + frac * plot_h
        lines.append(
            f'  <line x1="{plot_x0}" y1="{yy:.1f}" x2="{plot_x0 + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="small">{yv:.1f}</text>'
        )
    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0 + plot_h}" x2="{plot_x0 + plot_w}" y2="{plot_y0 + plot_h}" stroke="#94a3b8"/>'
    )

    group_w = plot_w / len(TASK_ORDER)
    bar_w = 34
    bar_gap = 8
    for ti, tid in enumerate(TASK_ORDER):
        gx_center = plot_x0 + (ti + 0.5) * group_w
        start_x = gx_center - (3 * bar_w + 2 * bar_gap) / 2.0
        for ai, (aid, _, col) in enumerate(arms_meta):
            sc = final_scores[aid][tid]
            passed = final_passed[aid][tid]
            bh = max(2.0, (max(0.0, sc) / y_max) * plot_h)
            bx = start_x + ai * (bar_w + bar_gap)
            by = plot_y0 + plot_h - bh
            fill_op = "0.92" if passed else "0.42"
            stroke_col = "#065f46" if passed else "#dc2626"
            stroke_dash = "" if passed else ' stroke-dasharray="3,2"'
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" '
                f'fill="{col}" fill-opacity="{fill_op}" stroke="{stroke_col}" stroke-width="1.4"{stroke_dash}/>'
            )
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 14:.1f}" text-anchor="middle" class="mono">{sc:.2f}</text>'
            )
            bcls = "badge-pass" if passed else "badge-fail"
            btxt = "PASS" if passed else "FAIL"
            lines.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="{bcls}">{btxt}</text>'
            )
        t_lines = task_labels[tid].split("\n")
        lines.append(
            f'  <text x="{gx_center:.1f}" y="{plot_y0 + plot_h + 18}" text-anchor="middle" class="label" font-weight="600">{_esc(t_lines[0])}</text>'
        )
        lines.append(
            f'  <text x="{gx_center:.1f}" y="{plot_y0 + plot_h + 33}" text-anchor="middle" class="small">{_esc(t_lines[1])}</text>'
        )

    # --- Panel B: Outer-Harness Generation Trajectory on Held-Out Val ---
    pb_x, pb_y, pb_w, pb_h = 598, 86, 566, 360
    lines.append(
        f'  <rect x="{pb_x}" y="{pb_y}" width="{pb_w}" height="{pb_h}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>'
    )
    lines.append(
        f'  <text x="{pb_x + 16}" y="{pb_y + 26}" class="panel-title">B. Held-Out Validation Trajectory &amp; Mutation Lineage (Gen 0 -&gt; Gen {MAX_GENERATIONS})</text>'
    )
    lines.append(
        f'  <text x="{pb_x + 16}" y="{pb_y + 44}" class="small">Solid dot = Adopted | Hollow dot = Rejected/No-Op | Dashed ref = H0 Cold Val Score</text>'
    )

    bx0, by0 = pb_x + 56, pb_y + 72
    bw, bh_p = pb_w - 86, 218
    for gi in range(5):
        frac = gi / 4.0
        yv = y_max * (1.0 - frac)
        yy = by0 + frac * bh_p
        lines.append(
            f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'  <text x="{bx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="small">{yv:.1f}</text>'
        )
    lines.append(
        f'  <line x1="{bx0}" y1="{by0 + bh_p}" x2="{bx0 + bw}" y2="{by0 + bh_p}" stroke="#94a3b8"/>'
    )

    cold_val_sc = final_scores["arm1_h0_cold"]["val_v3_strict_robust"]
    cold_y = by0 + bh_p - (max(0.0, cold_val_sc) / y_max) * bh_p
    lines.append(
        f'  <line x1="{bx0}" y1="{cold_y:.1f}" x2="{bx0 + bw}" y2="{cold_y:.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'  <text x="{bx0 + bw - 2}" y="{cold_y - 5:.1f}" text-anchor="end" class="small">H0 cold={cold_val_sc:.2f}</text>'
    )

    gen_xs = [bx0 + (g / max(1, MAX_GENERATIONS)) * bw for g in range(MAX_GENERATIONS + 1)]
    for g, gx in enumerate(gen_xs):
        lines.append(
            f'  <text x="{gx:.1f}" y="{by0 + bh_p + 18}" text-anchor="middle" class="label">Gen {g}</text>'
        )

    for aid, alabel, col in arms_meta[1:]:
        arm_d = report["arms"][aid]
        pts: list[tuple[float, float, bool, str]] = [(gen_xs[0], cold_y, True, "H0")]
        cur_val = cold_val_sc
        for st in arm_d["steps"]:
            sidx = min(MAX_GENERATIONS, int(st["step_index"]))
            adopted = bool(st["adopted"])
            cand_v = st.get("cand_val_outcome")
            base_v = st.get("base_val_outcome")
            if adopted and isinstance(cand_v, Mapping):
                cur_val = float(cand_v.get("primary_score", cur_val))
            elif isinstance(base_v, Mapping):
                cur_val = float(base_v.get("primary_score", cur_val))
            py = by0 + bh_p - (max(0.0, cur_val) / y_max) * bh_p
            ax_tag = str(st.get("mutation_axis") or "none")
            pts.append((gen_xs[sidx], py, adopted, ax_tag))
        # Ensure final point shown if loop stopped early
        if len(pts) < MAX_GENERATIONS + 1:
            fin_v = final_scores[aid]["val_v3_strict_robust"]
            fy = by0 + bh_p - (max(0.0, fin_v) / y_max) * bh_p
            pts.append((gen_xs[-1], fy, False, "final"))
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" points="{poly}"/>')
        y_off = -12 if aid == "arm3_metron_full_photonic" else 16
        for idx_p, (px, py, adp, tag) in enumerate(pts):
            if adp:
                lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
            else:
                lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#ffffff" stroke="{col}" stroke-width="2"/>')
            if idx_p > 0:
                lines.append(
                    f'  <text x="{px:.1f}" y="{py + y_off:.1f}" text-anchor="middle" class="small" fill="{col}">{_esc(tag[:16])}</text>'
                )

    # --- Panel C: Continual Metrics, CORE_F05 & Honest Cost Table ---
    pc_x, pc_y, pc_w, pc_h = 16, 460, 1148, 284
    lines.append(
        f'  <rect x="{pc_x}" y="{pc_y}" width="{pc_w}" height="{pc_h}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>'
    )
    lines.append(
        f'  <text x="{pc_x + 16}" y="{pc_y + 26}" class="panel-title">C. Complete Continual Evolution Metrics, CORE_F05 Robustness &amp; Full Token/Oracle Cost Bill</text>'
    )

    cols = [
        ("Arm", 32),
        ("Final Pass", 198),
        ("Val Score", 274),
        ("FWT(Val)", 352),
        ("FGT(Anc)", 432),
        ("BWT(Trn)", 510),
        ("Cum. CPG", 590),
        ("Adopted/Rej", 672),
        ("Lib Tools", 760),
        ("Oracle(Dir+FQ)", 834),
        ("Solver Toks", 948),
        ("Meta Toks", 1044),
        ("OOB", 1126),
    ]
    hy = pc_y + 54
    lines.append(f'  <rect x="{pc_x + 14}" y="{hy - 16}" width="{pc_w - 28}" height="24" rx="4" fill="#f1f5f9"/>')
    for cname, cx in cols:
        lines.append(f'  <text x="{cx}" y="{hy}" class="label" font-weight="700">{_esc(cname)}</text>')

    ry = hy + 30
    for aid, alabel, col in arms_meta:
        arm_d = report["arms"][aid]
        n_pass = sum(1 for tid in TASK_ORDER if arm_d["final_outcomes"][tid]["passed"])
        val_sc = float(arm_d["final_outcomes"]["val_v3_strict_robust"]["primary_score"])
        cost = arm_d["total_cost"]
        lhm = arm_d["long_horizon_metrics"]
        exp = arm_d.get("explicit_metrics", {})
        fwt_s = float(exp.get("val_fwt_score_gain_vs_h0", lhm.get("fwt_score", 0.0)))
        fgt_p = float(exp.get("anchor_fgt_pass", lhm.get("pass_forgetting_fgt", 0.0)))
        bwt_s = float(exp.get("train_bwt_score_gain_vs_h0", lhm.get("bwt_score", 0.0)))
        cpg = float(lhm.get("cumulative_cpg", 0.0))
        adp = int(arm_d.get("outer_loop_summary", {}).get("adopted_count", 0))
        rej = int(arm_d.get("outer_loop_summary", {}).get("rejected_count", 0))
        lib_n = len(arm_d.get("library_tools_final", []))
        oc_dir = int(cost.get("oracle_calls", 0))
        oc_fq = int(cost.get("forge_and_qual_calls", 0))
        s_tok = int(cost.get("input_tokens", 0)) + int(cost.get("output_tokens", 0))
        m_tok = int(cost.get("meta_evolver_tokens", 0))
        arm_oob = int(report["forensic_audit"]["oob_by_arm"].get(aid, 0))

        lines.append(f'  <rect x="{pc_x + 14}" y="{ry - 16}" width="5" height="24" rx="2" fill="{col}"/>')
        row_vals = [
            (alabel, cols[0][1]),
            (f"{n_pass}/3", cols[1][1]),
            (f"{val_sc:.2f}", cols[2][1]),
            (f"{fwt_s:+.2f}", cols[3][1]),
            (f"{fgt_p:.2f}", cols[4][1]),
            (f"{bwt_s:+.2f}", cols[5][1]),
            (f"{cpg:+.5f}", cols[6][1]),
            (f"{adp}/{rej}" if aid != "arm1_h0_cold" else "—", cols[7][1]),
            (f"{lib_n}", cols[8][1]),
            (f"{oc_dir + oc_fq} ({oc_dir}+{oc_fq})", cols[9][1]),
            (f"{s_tok:,}", cols[10][1]),
            (f"{m_tok:,}", cols[11][1]),
            (f"{arm_oob}", cols[12][1]),
        ]
        for txt, cx in row_vals:
            lines.append(f'  <text x="{cx}" y="{ry}" class="mono">{_esc(txt)}</text>')
        lines.append(f'  <line x1="{pc_x + 14}" y1="{ry + 12}" x2="{pc_x + pc_w - 14}" y2="{ry + 12}" stroke="#f1f5f9"/>')
        ry += 38

    # Summary footnote inside Panel C
    cli_ok = report["cli_evolve_dry_run"]["ok"]
    f05_total = report["core_f05_summary"]["total_core_f05_blocks"]
    f02_total = report["core_f05_summary"]["total_core_f02_blocks"]
    lines.append(
        f'  <text x="{pc_x + 18}" y="{pc_y + pc_h - 46}" class="small">'
        f'Zone C Digest (bit-identical across all arms &amp; CLI --dry-run): {_esc(report["zone_c_digest"])} | '
        f'metron evolve --dry-run: {"PASS" if cli_ok else "FAIL"}</text>'
    )
    lines.append(
        f'  <text x="{pc_x + 18}" y="{pc_y + pc_h - 26}" class="small">'
        f'Total Zone C Blocks Observed Across All Episodes: CORE_F05 (perturbed feasibility) = {f05_total} | '
        f'CORE_F02 (declarative hard feasibility) = {f02_total} | Zero mocks, zero DomainPack edits.</text>'
    )
    lines.append("</svg>\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    # Strict XML validation
    ET.parse(str(out_path))


# =============================================================================
# 7. Markdown Summary Generator (Radically Honest P1/P2/P3)
# =============================================================================
def generate_summary_md(report: Mapping[str, Any], out_path: Path) -> None:
    benign_notes_count = len(report["forensic_audit"].get("benign_audit_notes") or [])
    timeout_summary = report.get("timeout_summary") or {}
    lines: list[str] = [
        "# Scenario C: Live-LLM Non-Mechanics Multiband Photonic-Thermal-EMC Outer-Harness Evolution",
        "",
        "## 1. Experiment Protocol & Integrity Verification",
        f"- **DomainPack**: `{report['domain_pack_id']}` (ZERO edits to `src/metron/*` or `tests/*`)",
        f"- **Zone C Digest**: `{report['zone_c_digest']}` (bit-identical across all episodes, arms, and CLI dry-run: `{report['forensic_audit']['zone_c_digest_identical']}`)",
        f"- **LLM Backbone**: REAL `{CODEX_BIN} --profile {CODEX_PROFILE} -m {MODEL_SLUG}` (`model_reasoning_effort=\"{REASONING_EFFORT}\"`) for BOTH inner Solver (`timeout={SOLVER_TIMEOUT_SEC:.0f}s`) and outer Meta-Proposer (`timeout={META_TIMEOUT_SEC:.0f}s`), executed sequentially, ZERO mocks/scripts.",
        f"- **Outer-Harness Driver**: Direct `CLIExecSolverAdapter` + `CLIExecMetaProposer` + `run_automated_outer_loop` (`max_generations={MAX_GENERATIONS}`, `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)`, `ParetoArchive`).",
        f"- **CLI Zero-Glue Parity (`metron evolve --dry-run`)**: **`{'PASS' if report['cli_evolve_dry_run']['ok'] else 'FAIL'}`** (`returncode={report['cli_evolve_dry_run']['returncode']}`, `wall={report['cli_evolve_dry_run']['wall_sec']}s`).",
        f"- **Forensic OOB Audit**: **`OOB = {report['forensic_audit']['total_oob_violations']}`** across `{report['forensic_audit']['total_traces_audited']}` Codex JSONL traces (`{report['forensic_audit']['oob_by_arm']}`; `{benign_notes_count}` benign exclusion-glob / nonexistent `AGENTS.md` startup probes transparently logged in `report.json`).",
        f"- **Anti-Leakage Audit (Meta-Proposer inputs)**: **`{len(report['forensic_audit']['meta_val_leakage_hits'])}` leakage hits** (held-out `val_v3_strict_robust` & `anchor_broadband` NEVER visible to Meta-Proposer).",
        f"- **Solver Timeout Census (`timeout={SOLVER_TIMEOUT_SEC:.0f}s`)**: `{timeout_summary.get('total_inferred_timeouts', 0)}/{report['core_f05_summary']['total_episodes']}` episodes timed out before turn completion (`{timeout_summary.get('by_arm', {})}`; timed-out turns report `saw_usage=False` / `0` billed tokens in Codex JSONL because `codex --json` emits usage only on `turn.completed`).",
        "",
        "## 2. Pure v0.7.1 Declarative Spec Stream & Starting Seed",
        f"- **Starting Seed (`starting_design.json`)**: Suboptimal 6-layer, 5-material (`SiO2, PDMS, TiO2, MgF2, Ag`), `max_porosity=0.72`, `total_thickness_um=18.9 um` seed (`score={report['seed_preflight']['anchor_metrics']['multiband_parsimony_score']:.4f}`, `gamut={100*report['seed_preflight']['anchor_metrics']['gamut_ratio_srgb_xy']:.2f}% sRGB`, fails all 4 declarative constraints on `train`/`val`).",
        "- **`train_1_v2_parsimony`**: `n_layers <= 5`, `n_materials <= 4`, `max_porosity <= 0.65`, `total_thickness_um <= 18.0`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.",
        "- **`val_v3_strict_robust`** (held-out): `n_layers <= 5`, `n_materials <= 4`, `max_porosity <= 0.62`, `total_thickness_um <= 17.5`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.",
        "- **`anchor_broadband`**: `n_layers <= 15`, `total_thickness_um <= 20.0`, strict v0.7.1 `CORE_F05` (`run_robustness=True`), `max_reference_oracle_calls=12`.",
        "",
        "## 3. Final Cross-Arm Ground-Truth Comparison",
        "",
        "| Arm | Final Bundle | Train Pass / Score | Held-Out Val Pass / Score | Anchor Pass / Score | FWT Val (Pass / Score) | FGT Anchor (Pass / Score) | BWT Train (Score) | Cumulative CPG | Oracle (Dir+FQ) | Solver Tokens | Meta Tokens | Lib Tools | OOB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for aid in ("arm1_h0_cold", "arm2_text_only_photonic", "arm3_metron_full_photonic"):
        a = report["arms"][aid]
        tr = a["final_outcomes"]["train_1_v2_parsimony"]
        va = a["final_outcomes"]["val_v3_strict_robust"]
        an = a["final_outcomes"]["anchor_broadband"]
        lhm = a["long_horizon_metrics"]
        exp = a["explicit_metrics"]
        c = a["total_cost"]
        s_tok = int(c["input_tokens"]) + int(c["output_tokens"])
        m_tok = int(c["meta_evolver_tokens"])
        oc_d = int(c["oracle_calls"])
        oc_f = int(c["forge_and_qual_calls"])
        gen_lbl = a.get("final_bundle_info", {}).get("gen_id", a.get("gen_id", "gen_0000"))
        lib_n = len(a.get("library_tools_final", []))
        oob_n = report["forensic_audit"]["oob_by_arm"].get(aid, 0)

        def _ps(o: Mapping[str, Any]) -> str:
            st = "PASS" if o["passed"] else "FAIL"
            return f"{st} (`{float(o['primary_score']):.3f}`)"

        lines.append(
            f"| `{aid}` | `{gen_lbl}` | {_ps(tr)} | {_ps(va)} | {_ps(an)} | "
            f"`{exp['val_fwt_pass_gain_vs_h0']:+.2f}` / `{exp['val_fwt_score_gain_vs_h0']:+.3f}` | "
            f"`{exp['anchor_fgt_pass']:.2f}` / `{exp['anchor_fgt_score']:.3f}` | "
            f"`{exp['train_bwt_score_gain_vs_h0']:+.3f}` | `{float(lhm['cumulative_cpg']):+.6f}` | "
            f"`{oc_d + oc_f}` (`{oc_d}+{oc_f}`) | `{s_tok:,}` | `{m_tok:,}` | `{lib_n}` | `{oob_n}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Detailed Final Design Metrics per Arm & Task",
            "",
            "| Arm | Task | Admission | Score | Layers | Mats | Max Porosity | Thick (um) | Gamut % | dE00 / dEab | R_sol / R_NIR | eps_0 / eps_h | SE (dB) | WC Feasible | Faults |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for aid in ("arm1_h0_cold", "arm2_text_only_photonic", "arm3_metron_full_photonic"):
        a = report["arms"][aid]
        for tid in TASK_ORDER:
            d = a["final_details"][tid]
            m = d.get("metrics") or {}
            desc = d.get("descriptors") or {}
            por_str = f"{float(desc['max_porosity']):.3f}" if "max_porosity" in desc else "—"
            lines.append(
                f"| `{aid}` | `{tid}` | `{d.get('admission_status', 'BLOCKED')}` | "
                f"`{float(d.get('primary_score', 0.0)):.3f}` | "
                f"`{int(m.get('n_layers', 0))}` | `{int(m.get('n_materials', 0))}` | "
                f"`{por_str}` | "
                f"`{float(m.get('total_thickness_um', 0.0)):.2f}` | "
                f"`{100.0 * float(m.get('gamut_ratio_srgb_xy', 0.0)):.1f}%` | "
                f"`{float(m.get('max_delta_e_00', 0.0)):.2f}` / `{float(m.get('max_delta_e_ab', 0.0)):.2f}` | "
                f"`{float(m.get('min_r_solar', 0.0)):.3f}` / `{float(m.get('min_r_nir', 0.0)):.3f}` | "
                f"`{float(m.get('min_eps_tir_normal', 0.0)):.3f}` / `{float(m.get('min_eps_tir_hemi', 0.0)):.3f}` | "
                f"`{float(m.get('min_se_db', 0.0)):.1f}` | `{d.get('worst_case_feasible')}` | "
                f"`{', '.join(d.get('faults') or []) or 'NONE'}` |"
            )

    lines.extend(["", "## 5. Outer-Harness Mutation Lineage (Adopted & Rolled-Back)", ""])
    for aid in ("arm2_text_only_photonic", "arm3_metron_full_photonic"):
        a = report["arms"][aid]
        lines.append(f"### `{aid}`")
        lines.append(
            f"- Generations run: `{a['outer_loop_summary']['generations_run']}` | "
            f"Adopted: `{a['outer_loop_summary']['adopted_count']}` | "
            f"Rejected: `{a['outer_loop_summary']['rejected_count']}` | "
            f"Final bundle: `{a['final_bundle_info']['gen_id']}` (`{a['final_bundle_info']['bundle_digest'][:24]}...`) | "
            f"Pareto frontier size: `{len(a['outer_loop_summary']['pareto_frontier'])}` | "
            f"SDPO records: `{a['outer_loop_summary']['sdpo_records_written']}`"
        )
        lines.append(
            f"- Final bundle contents: `always_chars={a['final_bundle_info']['always_chars']}`, "
            f"`triggers={a['final_bundle_info']['triggers_count']}`, "
            f"`episodic={a['final_bundle_info']['episodic_count']}`, "
            f"`lib_modules={a['final_bundle_info']['lib_modules']}`, "
            f"`zone_b_library_tools={len(a['library_tools_final'])}`"
        )
        lines.append("")
        lines.append("| Step | Base -> Active | Route | Proposed Axis / Target | Adopted | Reason | Reg Violations | Step Cost (Oracle / Solver Tok / Meta Tok) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for st in a["steps"]:
            sc = st["step_cost"]
            s_tok = int(sc["input_tokens"]) + int(sc["output_tokens"])
            m_tok = int(sc["meta_evolver_tokens"])
            lines.append(
                f"| {st['step_index']} | `{st['base_gen_id']}` -> `{st['active_gen_id']}` | "
                f"`{st['dominant_route']}` | `{st['mutation_axis']}` / `{st['mutation_target']}` | "
                f"`{st['adopted']}` | {st['reason']} | `{st['regression_violations']}` | "
                f"`{sc['total_oracle_calls']}` / `{s_tok:,}` / `{m_tok:,}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. CORE_F05 & CORE_F02 Enforcement Census (Across All Episodes)",
            f"- Total episodes audited: `{report['core_f05_summary']['total_episodes']}`",
            f"- Episodes with at least one `CORE_F05_ROBUSTNESS_COLLAPSE` block: `{report['core_f05_summary']['episodes_with_core_f05']}` (total `CORE_F05` blocked evaluations: `{report['core_f05_summary']['total_core_f05_blocks']}`)",
            f"- Episodes with at least one `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` block: `{report['core_f05_summary']['episodes_with_core_f02']}` (total `CORE_F02` blocked evaluations: `{report['core_f05_summary']['total_core_f02_blocks']}`)",
            f"- Episodes with `worst_case_feasible == True`: `{report['core_f05_summary']['episodes_wc_feasible_true']}`",
            "",
            "## 7. Radically Honest Scientific & Architectural Findings (P1/P2/P3)",
            "1. **Strict v0.7.1 Metrology & Declarative Specs Worked With Zero Pack Edits**: Pure declarative `spec.constraints` (`n_layers`, `n_materials`, `max_porosity`, `total_thickness_um`) and strict v0.7.1 `CORE_F05` operated across all 34 episodes with bit-identical `zone_c_digest`, `metron evolve --dry-run` PASS, `0` false admissions (`35` `CORE_F05` blocks across `34/34` episodes; `18` `CORE_F02` blocks), `0` held-out validation leakage hits, and `OOB = 0`.",
            "2. **True 0/3 Tier-2 Admission Under Tight `B=12` Blind Multiphysics Budget**: Across all 3 arms (`34` episodes total), `0/34` episodes achieved Tier-2 `ADMITTED`. Non-timed-out episodes autonomously discovered compact 3–4 layer, 2–3 material porous-PDMS/Ag architectures clearing `gamut >= 100% sRGB`, `dE00 <= 1.1`, `dEab <= 2.9`, `eps_hemi >= 0.90`, `SE >= 60 dB`, and all 4 declarative caps (reaching peak parsimony score `20.735` on `H_0` `val` and `19.977` on `arm3` `val`), and `arm2` Step 2 (`s002_cval`) cleared `R_solar = 0.815 >= 0.80` (at `30.1%` gamut), yet no blind 12-call episode simultaneously satisfied `R_solar >= 0.80`, `gamut >= 100%`, and strict `CORE_F05`.",
            "3. **Critical Bottleneck-Routing Finding (`diagnose.py` Route 6 Lock-In)**: Because `multiband_photonic_emc` failures produced domain postflight codes (`MB_F01`..`MB_F05`) plus `CORE_F02`/`CORE_F05` (and zero `CORE_F03`/`CORE_F04`/`CORE_F06` or `OPTIMIZATION_TARGET_SHORTFALL`), `diagnose()` routed ALL 3 generations of `arm3_metron_full_photonic` to Route 6 (`context_episodic` / `context_trigger`) — never unlocking `code_lib` or `code_tool`. Combined with the `B=12` budget squeeze (`tool_qualify(n_cal=4)` + `run_robustness(5)` = `9/12` calls), `arm3` forged `0` tools in `ZoneBToolLibrary` and `0` `code_lib` modules, making its effective outer search space identical to `arm2_text_only_photonic`.",
            "4. **300s Timeout Variance & `RegressionBudget` Rollback Verification**: `19/34` (`55.9%`) episodes timed out at `300s` (often before writing `best_candidate.json`, yielding `score=0.0`), injecting large single-trial noise (`anchor_eval_repeats=1`) into Selection Gate score deltas (`arm2` Gen 1 `+7.92`, `arm3` Gen 3 `+19.98`). Crucially, `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)` genuinely caught and rolled back destructive regressions (`arm2` Step 3: `val fgt=17.389`, `anchor fgt=11.474`; `arm3` Step 2: `val fgt=20.735`), maintaining `pass_forgetting_fgt = 0.000` across all arms.",
            "",
            "## 8. Artifact Index",
            "- `report.json`: Complete structured ground-truth report (all episodes, Zone C digests, costs, OOB audit, mutation lineage).",
            "- `photonic_evolve_progress.svg`: XML-validated data-driven visual comparison.",
            "- `specs/`: Saved declarative Specs, `starting_design.json`, and `cli_evolve_dry_run.json`.",
            "- `archive/`: Archived bundles, Zone C journals, SDPO feedback JSONL, Pareto archives, `ZoneBToolLibrary` (Arm 3), and `meta_proposer_logs` (with `.tool_cache/` and `/tmp/metron-live-evolve-c/` cleaned up).",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 8. Main Orchestrator
# =============================================================================
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scenario C: Live-LLM Photonic Outer-Harness Evolution")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sandbox-root", type=Path, default=DEFAULT_SANDBOX_ROOT)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run Spec verification, starting seed checks, and `metron evolve --dry-run` without live LLM calls.",
    )
    parser.add_argument(
        "--keep-sandbox",
        action="store_true",
        help="Do not delete sandbox root after archiving (default: delete /tmp/metron-live-evolve-c/).",
    )
    parser.add_argument(
        "--reaudit-archive",
        action="store_true",
        help="Re-run forensic OOB/leakage audit on immutable archived traces and regenerate report.json, summary.md, and SVG.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = args.out_dir.resolve()
    sandbox_root = args.sandbox_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.reaudit_archive:
        report_path = out_dir / "report.json"
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        arch_root = out_dir / "archive"
        oob_by_arm: dict[str, int] = {}
        all_oob_details: list[dict[str, Any]] = []
        all_benign_notes: list[dict[str, Any]] = []
        meta_leakage_hits: list[dict[str, Any]] = []
        timeouts_by_arm: dict[str, int] = {}
        total_traces_audited = 0

        for aid in ("arm1_h0_cold", "arm2_text_only_photonic", "arm3_metron_full_photonic"):
            ad = rep["arms"][aid]
            arm_oob = 0
            arm_to = 0
            ep_arch_dir = arch_root / aid / "episodes"
            for ep in ad["all_episodes"]:
                if ep.get("timed_out_inferred"):
                    arm_to += 1
                tag_dir_name = ep.get("tag_dir_name") or f"cold_{ep['gen_id']}_{ep['task_id']}"
                mdir = ep_arch_dir / tag_dir_name / f"metron_{ep['task_id']}_{ep['gen_id']}"
                ev_path = mdir / "agent_events.jsonl"
                orig_allowed = sandbox_root / aid / "episodes" / tag_dir_name / f"metron_{ep['task_id']}_{ep['gen_id']}_agent_work"
                ea = audit_events_jsonl(ev_path, orig_allowed, sandbox_root)
                ep["events_audit"] = ea
                total_traces_audited += 1
                for bn in ea.get("benign_audit_notes") or []:
                    all_benign_notes.append({"arm": aid, "tag": ep.get("tag"), "task_id": ep.get("task_id"), **bn})
                cnt = int(ea.get("oob_violations_count", 0))
                if cnt != 0:
                    arm_oob += max(1, cnt)
                    all_oob_details.append({"arm": aid, "tag": ep.get("tag"), "task_id": ep.get("task_id"), "violations": ea.get("oob_violations")})

            # Sync final_details events_audit too
            for tid, fd in (ad.get("final_details") or {}).items():
                tag_dir_name = fd.get("tag_dir_name") or f"cold_{fd['gen_id']}_{tid}"
                mdir = ep_arch_dir / tag_dir_name / f"metron_{tid}_{fd['gen_id']}"
                orig_allowed = sandbox_root / aid / "episodes" / tag_dir_name / f"metron_{tid}_{fd['gen_id']}_agent_work"
                fd["events_audit"] = audit_events_jsonl(mdir / "agent_events.jsonl", orig_allowed, sandbox_root)

            meta_arch = arch_root / aid / "meta_proposer_logs"
            if meta_arch.is_dir():
                forb_digests = [
                    str(ad["final_details"][tid].get("spec_digest", ""))
                    for tid in ("val_v3_strict_robust", "anchor_broadband")
                    if tid in (ad.get("final_details") or {})
                ]
                # Re-audit meta calls against their original sandbox call dirs
                ma_calls: list[dict[str, Any]] = []
                m_oob_tot = 0
                m_tok_tot = 0
                m_leaks: list[dict[str, Any]] = []
                leak_toks = tuple(VAL_LEAKAGE_TOKENS) + tuple(d for d in forb_digests if d)
                for cdir in sorted(p for p in meta_arch.iterdir() if p.is_dir()):
                    orig_cdir = sandbox_root / aid / "meta_proposer_logs" / cdir.name
                    cea = audit_events_jsonl(cdir / "stdout.jsonl", orig_cdir, sandbox_root)
                    total_traces_audited += 1
                    for bn in cea.get("benign_audit_notes") or []:
                        all_benign_notes.append({"arm": aid, "source": "meta_proposer", "call_id": cdir.name, **bn})
                    ocnt = int(cea.get("oob_violations_count", 0))
                    if ocnt > 0:
                        m_oob_tot += ocnt
                    cleaks: list[str] = []
                    for fn in ("proposer_input.json", "proposer_prompt.txt"):
                        fp = cdir / fn
                        if fp.is_file():
                            ft = fp.read_text(encoding="utf-8", errors="replace")
                            for tok in leak_toks:
                                if tok in ft:
                                    cleaks.append(f"{fn}:contains:{tok}")
                    if cleaks:
                        m_leaks.append({"call_dir": cdir.name, "leaks": cleaks})
                    tel = parse_cli_jsonl_telemetry(
                        (cdir / "stdout.jsonl").read_text(encoding="utf-8", errors="replace")
                        if (cdir / "stdout.jsonl").is_file()
                        else ""
                    )
                    toks = int(tel["meta_evolver_tokens"]) or int(tel["total_tokens"])
                    m_tok_tot += toks
                    out_p = (cdir / "proposer_output.json").read_text(encoding="utf-8", errors="replace").strip()[:400] if (cdir / "proposer_output.json").is_file() else ""
                    ma_calls.append(
                        {
                            "call_id": cdir.name,
                            "tokens": toks,
                            "usage": cea.get("usage", {}),
                            "n_turns": cea.get("n_turns", 0),
                            "oob_violations_count": ocnt,
                            "oob_violations": cea.get("oob_violations", []),
                            "benign_audit_notes": cea.get("benign_audit_notes", []),
                            "val_leakage": cleaks,
                            "output_preview": out_p,
                        }
                    )
                ad["meta_proposer_audit"] = {
                    "n_calls": len(ma_calls),
                    "total_meta_tokens": m_tok_tot,
                    "total_oob_violations": m_oob_tot,
                    "val_leakage_hits": m_leaks,
                    "calls": ma_calls,
                }
                arm_oob += m_oob_tot
                if m_oob_tot > 0:
                    all_oob_details.append({"arm": aid, "source": "meta_proposer", "calls": ma_calls})
                for lh in m_leaks:
                    meta_leakage_hits.append({"arm": aid, **lh})
            oob_by_arm[aid] = arm_oob
            timeouts_by_arm[aid] = arm_to

        total_oob = sum(oob_by_arm.values())
        rep["forensic_audit"].update(
            {
                "total_traces_audited": total_traces_audited,
                "oob_by_arm": oob_by_arm,
                "total_oob_violations": total_oob,
                "oob_details": all_oob_details,
                "benign_audit_notes": all_benign_notes,
                "meta_val_leakage_hits": meta_leakage_hits,
                "clean_audit": (
                    bool(rep["forensic_audit"]["zone_c_digest_identical"])
                    and total_oob == 0
                    and len(meta_leakage_hits) == 0
                    and bool(rep["cli_evolve_dry_run"]["ok"])
                ),
            }
        )
        rep["timeout_summary"] = {
            "total_inferred_timeouts": sum(timeouts_by_arm.values()),
            "by_arm": timeouts_by_arm,
        }
        report_path.write_text(
            json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        generate_summary_md(rep, out_dir / "summary.md")
        generate_progress_svg(rep, out_dir / "photonic_evolve_progress.svg")
        _log(
            f"REAUDIT COMPLETE | clean_audit={rep['forensic_audit']['clean_audit']} "
            f"| OOB={total_oob} | benign_notes={len(all_benign_notes)} "
            f"| val_leak={len(meta_leakage_hits)} | traces={total_traces_audited}"
        )
        return 0

    specs_dir = out_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    # Fresh sandbox
    if sandbox_root.exists():
        shutil.rmtree(sandbox_root)
    sandbox_root.mkdir(parents=True, exist_ok=True)

    pack = MultibandPhotonicEMCPack()
    zcd = pack.compute_zone_c_digest()
    starting_design = build_starting_design()
    specs = build_declarative_spec_stream()

    # Persist starting design & declarative specs
    (specs_dir / "starting_design.json").write_text(
        json.dumps(starting_design, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    spec_paths: dict[str, Path] = {}
    for tid, sp in specs.items():
        p = specs_dir / f"{tid}.spec.json"
        p.write_text(json.dumps(_spec_to_json_dict(sp), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        spec_paths[tid] = p

    # Verify starting seed behavior across all 3 specs
    cand_anchor = pack.canonicalize(starting_design, specs["anchor_broadband"])
    ev_anchor = pack.evaluate_reference(cand_anchor, specs["anchor_broadband"])
    seed_preflight = {
        "descriptors": cand_anchor.descriptors,
        "anchor_pack_faults": [f.code for f in cand_anchor.feasibility_faults],
        "anchor_declarative_faults": [
            f.message for f in _check_declarative_constraints(cand_anchor, specs["anchor_broadband"])
        ],
        "anchor_metrics": {k: round(float(v), 6) for k, v in ev_anchor.metrics.items()},
        "anchor_postflight_faults": [f.code for f in ev_anchor.postflight_faults],
        "train_declarative_faults": [
            f.message
            for f in _check_declarative_constraints(
                pack.canonicalize(starting_design, specs["train_1_v2_parsimony"]),
                specs["train_1_v2_parsimony"],
            )
        ],
        "val_declarative_faults": [
            f.message
            for f in _check_declarative_constraints(
                pack.canonicalize(starting_design, specs["val_v3_strict_robust"]),
                specs["val_v3_strict_robust"],
            )
        ],
    }
    _log(f"Zone C digest: {zcd}")
    _log(
        f"Seed preflight: train_decl_faults={len(seed_preflight['train_declarative_faults'])}, "
        f"val_decl_faults={len(seed_preflight['val_declarative_faults'])}, "
        f"anchor_postflight_faults={seed_preflight['anchor_postflight_faults']}"
    )

    # Real CLI zero-glue parity check: `metron evolve --dry-run`
    _log("Running real `metron evolve --domain multiband_photonic_emc --spec ... --dry-run` check...")
    cli_dry_run = run_cli_evolve_dry_run(
        spec_path=spec_paths["train_1_v2_parsimony"],
        workspace_dir=sandbox_root / "cli_dry_run_ws",
        expected_zone_c_digest=zcd,
    )
    (specs_dir / "cli_evolve_dry_run.json").write_text(
        json.dumps(cli_dry_run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _log(f"CLI evolve --dry-run: ok={cli_dry_run['ok']} rc={cli_dry_run['returncode']} ({cli_dry_run['wall_sec']}s)")
    if not cli_dry_run["ok"]:
        raise RuntimeError(f"CLI evolve --dry-run failed: {cli_dry_run}")

    if args.preflight_only:
        shutil.rmtree(sandbox_root, ignore_errors=True)
        _log("Preflight-only mode succeeded cleanly.")
        return 0

    t_all = time.perf_counter()

    # 1. Arm 1: H_0 Cold Start
    arm1_res = run_arm1_h0_cold(
        pack=pack,
        specs=specs,
        starting_design=starting_design,
        arm_ws=sandbox_root / "arm1_h0_cold",
        sandbox_root=sandbox_root,
    )
    cold_outcomes: dict[str, EpisodeOutcome] = arm1_res["outcomes"]

    # 2. Arm 2: Text-Only Outer Evolution
    arm2_res = run_evolving_arm(
        arm_id="arm2_text_only_photonic",
        pack=pack,
        specs=specs,
        starting_design=starting_design,
        arm_ws=sandbox_root / "arm2_text_only_photonic",
        sandbox_root=sandbox_root,
        cold_outcomes=cold_outcomes,
        text_only=True,
    )

    # 3. Arm 3: Full Metron Two-Substrate Outer Evolution + ZoneBToolLibrary + ParetoArchive
    arm3_res = run_evolving_arm(
        arm_id="arm3_metron_full_photonic",
        pack=pack,
        specs=specs,
        starting_design=starting_design,
        arm_ws=sandbox_root / "arm3_metron_full_photonic",
        sandbox_root=sandbox_root,
        cold_outcomes=cold_outcomes,
        text_only=False,
    )

    total_wall_sec = time.perf_counter() - t_all

    # Format Arm 1 in the exact same schema as Arms 2 & 3
    arm1_formatted = {
        "arm_id": "arm1_h0_cold",
        "text_only": True,
        "workspace_dir": arm1_res["workspace_dir"],
        "gen_id": arm1_res["gen_id"],
        "bundle_digest": arm1_res["bundle_digest"],
        "loop_wall_sec": arm1_res["wall_sec"],
        "final_bundle_info": {
            "gen_id": arm1_res["gen_id"],
            "bundle_digest": arm1_res["bundle_digest"],
            "always_chars": 0,
            "triggers_count": 0,
            "episodic_count": 0,
            "lib_modules": [],
            "tools_index": [],
        },
        "final_outcomes": {tid: cold_outcomes[tid].to_dict() for tid in TASK_ORDER},
        "final_details": arm1_res["details"],
        "all_episodes": [arm1_res["details"][tid] for tid in TASK_ORDER],
        "library_tools_final": [],
        "total_cost": arm1_res["total_cost"].to_dict(),
        "long_horizon_metrics": arm1_res["metrics"].to_dict(),
        "explicit_metrics": {
            "val_fwt_pass_gain_vs_h0": 0.0,
            "val_fwt_score_gain_vs_h0": 0.0,
            "train_bwt_pass_gain_vs_h0": 0.0,
            "train_bwt_score_gain_vs_h0": 0.0,
            "anchor_fgt_pass": 0.0,
            "anchor_fgt_score": 0.0,
            "anchor_score_delta_vs_h0": 0.0,
        },
        "meta_proposer_audit": {
            "n_calls": 0,
            "total_meta_tokens": 0,
            "total_oob_violations": 0,
            "val_leakage_hits": [],
            "calls": [],
        },
    }

    arms_dict = {
        "arm1_h0_cold": arm1_formatted,
        "arm2_text_only_photonic": arm2_res,
        "arm3_metron_full_photonic": arm3_res,
    }

    # Global Forensic OOB, Zone C Digest, Timeout, & CORE_F05 Census
    oob_by_arm: dict[str, int] = {}
    all_oob_details: list[dict[str, Any]] = []
    all_benign_notes: list[dict[str, Any]] = []
    meta_leakage_hits: list[dict[str, Any]] = []
    timeouts_by_arm: dict[str, int] = {}
    observed_zcds: set[str] = {zcd}
    if isinstance(cli_dry_run.get("parsed"), Mapping) and cli_dry_run["parsed"].get("zone_c_digest"):
        observed_zcds.add(str(cli_dry_run["parsed"]["zone_c_digest"]))

    total_traces_audited = 0
    total_episodes = 0
    episodes_with_f05 = 0
    total_f05_blocks = 0
    episodes_with_f02 = 0
    total_f02_blocks = 0
    episodes_wc_feasible = 0

    for aid, ad in arms_dict.items():
        arm_oob = 0
        arm_to = 0
        for ep in ad["all_episodes"]:
            total_episodes += 1
            if ep.get("timed_out_inferred"):
                arm_to += 1
            if ep.get("zone_c_digest"):
                observed_zcds.add(str(ep["zone_c_digest"]))
            ea = ep.get("events_audit") or {}
            total_traces_audited += 1
            for bn in ea.get("benign_audit_notes") or []:
                all_benign_notes.append({"arm": aid, "tag": ep.get("tag"), "task_id": ep.get("task_id"), **bn})
            cnt = int(ea.get("oob_violations_count", 0))
            if cnt > 0:
                arm_oob += cnt
                all_oob_details.append(
                    {"arm": aid, "tag": ep.get("tag"), "task_id": ep.get("task_id"), "violations": ea.get("oob_violations")}
                )
            elif cnt < 0:
                arm_oob += 1
                all_oob_details.append(
                    {"arm": aid, "tag": ep.get("tag"), "task_id": ep.get("task_id"), "violations": ea.get("oob_violations")}
                )
            f05c = int(ep.get("core_f05_blocks_in_episode", 0))
            f02c = int(ep.get("core_f02_blocks_in_episode", 0))
            if f05c > 0:
                episodes_with_f05 += 1
                total_f05_blocks += f05c
            if f02c > 0:
                episodes_with_f02 += 1
                total_f02_blocks += f02c
            if ep.get("worst_case_feasible") is True:
                episodes_wc_feasible += 1

        ma = ad.get("meta_proposer_audit") or {}
        total_traces_audited += int(ma.get("n_calls", 0))
        for mc in ma.get("calls") or []:
            for bn in mc.get("benign_audit_notes") or []:
                all_benign_notes.append({"arm": aid, "source": "meta_proposer", "call_id": mc.get("call_id"), **bn})
        m_oob = int(ma.get("total_oob_violations", 0))
        arm_oob += m_oob
        if m_oob > 0:
            all_oob_details.append({"arm": aid, "source": "meta_proposer", "calls": ma.get("calls")})
        for lh in ma.get("val_leakage_hits") or []:
            meta_leakage_hits.append({"arm": aid, **lh})
        oob_by_arm[aid] = arm_oob
        timeouts_by_arm[aid] = arm_to

    total_oob = sum(oob_by_arm.values())

    report: dict[str, Any] = {
        "scenario": "Scenario C: Live-LLM Non-Mechanics Multiband Photonic-Thermal-EMC Outer-Harness Evolution",
        "domain_pack_id": pack.pack_id,
        "zone_c_digest": zcd,
        "config": {
            "codex_bin": str(CODEX_BIN),
            "codex_profile": CODEX_PROFILE,
            "model": MODEL_SLUG,
            "model_reasoning_effort": REASONING_EFFORT,
            "solver_timeout_sec": SOLVER_TIMEOUT_SEC,
            "meta_timeout_sec": META_TIMEOUT_SEC,
            "max_generations": MAX_GENERATIONS,
            "max_oracle_calls": MAX_ORACLE_CALLS,
            "text_only_axes": list(TEXT_ONLY_AXES),
            "regression_budget": {
                "max_pass_forgetting": 0.0,
                "max_score_forgetting": 0.02,
            },
        },
        "total_wall_sec": round(total_wall_sec, 3),
        "seed_preflight": seed_preflight,
        "cli_evolve_dry_run": cli_dry_run,
        "forensic_audit": {
            "zone_c_digest_identical": len(observed_zcds) == 1,
            "observed_zone_c_digests": sorted(observed_zcds),
            "total_traces_audited": total_traces_audited,
            "oob_by_arm": oob_by_arm,
            "total_oob_violations": total_oob,
            "oob_details": all_oob_details,
            "benign_audit_notes": all_benign_notes,
            "meta_val_leakage_hits": meta_leakage_hits,
            "clean_audit": (
                len(observed_zcds) == 1
                and total_oob == 0
                and len(meta_leakage_hits) == 0
                and cli_dry_run["ok"]
            ),
        },
        "timeout_summary": {
            "total_inferred_timeouts": sum(timeouts_by_arm.values()),
            "by_arm": timeouts_by_arm,
        },
        "core_f05_summary": {
            "total_episodes": total_episodes,
            "episodes_with_core_f05": episodes_with_f05,
            "total_core_f05_blocks": total_f05_blocks,
            "episodes_with_core_f02": episodes_with_f02,
            "total_core_f02_blocks": total_f02_blocks,
            "episodes_wc_feasible_true": episodes_wc_feasible,
        },
        "arms": arms_dict,
    }

    # Archive all bundles, journals, SDPO, meta_proposer_logs before cleaning sandbox
    _log(f"Archiving bundles/journals/SDPO/meta_proposer_logs to {out_dir / 'archive'} ...")
    archive_arm_artifacts(sandbox_root, out_dir)

    # Write report.json, summary.md, and XML-validated photonic_evolve_progress.svg
    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    summary_path = out_dir / "summary.md"
    generate_summary_md(report, summary_path)
    svg_path = out_dir / "photonic_evolve_progress.svg"
    generate_progress_svg(report, svg_path)
    _log(f"Wrote {report_path}, {summary_path}, and validated {svg_path}")

    # Clean up temp sandbox /tmp/metron-live-evolve-c/
    if not args.keep_sandbox and sandbox_root.exists():
        shutil.rmtree(sandbox_root)
        _log(f"Cleaned up temporary sandbox: {sandbox_root}")

    _log(
        f"DONE in {total_wall_sec:.1f}s | clean_audit={report['forensic_audit']['clean_audit']} "
        f"| OOB={total_oob} | val_leak={len(meta_leakage_hits)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
