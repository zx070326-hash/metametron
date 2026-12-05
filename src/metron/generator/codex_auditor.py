"""Codex Self-Auditor (`CodexTaskAuditor`) & Dual-Mode Autonomous Synthesizer (`CodexOpenWorldSynthesizer`).

Implements the Generator v3 scientific audit & open-world synthesis layer:
  1. `CodexTaskAuditor`: uses `codex exec` (`gpt-6.2-sol`) directly as the single-family
     self-auditor supporting BOTH benchmark tracks:
       - Track A (`whitebox_multifidelity`): audits STRICTLY for ZERO hidden undocumented
         material constants or undocumented sub-model formulas, verifying complete parity
         between `public_materials.json`, `problem_statement`, `low_fidelity_baseline.py`,
         and `verify.py` plus genuine physical low-vs-high fidelity discrepancy.
       - Track B (`blackbox_discovery`): audits under the Black-Box Scientific Discovery
         Contract (permitting realistic lab process drift / interfacial non-idealities
         inside the sealed oracle while strictly forbidding any factual contradictions).
  2. `CodexOpenWorldSynthesizer`: supports BOTH autonomous synthesis modes:
       - `seed_grounded`: synthesizes brand-new standalone `verify.py` +
         `low_fidelity_baseline.py` + `public_materials` + `problem_statement` +
         `candidate_schema` + `witness_solution` from a `GoldenSeed` (including the 6 direct
         Human-Scientist grand challenges) or `ConceptPrimitive`s.
       - `paper_free_autonomous`: synthesizes brand-new standalone metamaterial tasks with
         ZERO paper or external seed required — autonomously inventing a physically grounded
         coupled metamaterial inverse-design task from first principles + `public_materials.py`,
         with automatic G1-G5 + AST-dedup verification and repair retries.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol, Sequence

from metron.generator.bare_llm_probe import extract_json_object

if TYPE_CHECKING:
    from metron.packs.loader import GeneratorDomainPack as DomainContext
from metron.generator.coding_agent_probe import _default_codex_env, _resolve_codex_bin
from metron.generator.dedup import ASTDeduplicationGate, DedupReport
from metron.generator.engines.base import (
    HardnessConfig,
    SynthesizedDraft,
)
from metron.generator.schema import (
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_TRACKS,
    CodexAuditReport,
    ConceptPrimitive,
    GoldenSeed,
    VerifierAuditReport,
    assert_method_neutral,
)
from metron.generator.verifier_audit import (
    audit_verifier_package,
)
from metron.packs import load_pack_script

_MAT_LIB = load_pack_script("metamaterials", "materials_lib.py")
PUBLIC_MATERIAL_CATALOG = _MAT_LIB.PUBLIC_MATERIAL_CATALOG
export_public_materials_json = _MAT_LIB.export_public_materials_json

VALID_SYNTHESIS_MODES: tuple[str, ...] = ("seed_grounded", "paper_free_autonomous")
VALID_SOLVER_BACKENDS: tuple[str, ...] = ("numpy", "torcwa", "skfem")


class TaskAuditor(Protocol):
    """Protocol for pluggable LLM self-auditors on generated metamaterial tasks."""

    auditor_model: str

    def audit(
        self,
        *,
        title: str,
        subdomain: str,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        witness_report: dict[str, Any],
    ) -> CodexAuditReport: ...


def build_codex_audit_prompt(
    *,
    title: str,
    subdomain: str,
    problem_statement: str,
    candidate_schema: dict[str, Any],
    verifier_source: str,
    witness_report: dict[str, Any],
    track: str = TRACK_BLACKBOX_DISCOVERY,
    public_materials: dict[str, Any] | None = None,
    low_fidelity_baseline_source: str | None = None,
    domain_context: DomainContext | None = None,
) -> str:
    """Build a crisp, track- and domain-aware scientific self-audit prompt for Codex (`gpt-6.2-sol`)."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")

    auditor_role = (
        domain_context.auditor_role
        if domain_context is not None
        else "senior computational metamaterials physicist"
    )
    domain_physics_label = (
        domain_context.display_name
        if domain_context is not None
        else "metamaterial"
    )
    physics_hint_line = (
        f"DOMAIN GOVERNING PHYSICS ({domain_context.display_name}): {domain_context.governing_physics_hint}\n"
        + (f"PRIVATE DOMAIN AUDIT RUBRIC:\n{domain_context.rubric_md}\n" if getattr(domain_context, "rubric_md", "") else "")
        if domain_context is not None and domain_context.governing_physics_hint
        else ""
    )
    is_meta = domain_context is None or domain_context.domain_id == "metamaterials"
    const_examples = (
        "refractive-index, Drude-Lorentz, Sellmeier, phonon, Mott-transition, electrochromic, RF, or elastic"
        if is_meta
        else "constitutive, material, fluid, transport, mechanical, thermal, acoustic, or physical"
    )
    submodel_examples = (
        "Fuchs-Sondheimer scattering, Bruggeman mixing, oblique TE/TM TMM, tolerance corners"
        if is_meta
        else "coupled PDEs, nonlinear constitutive laws, boundary conditions, manufacturing/operating tolerance corners"
    )
    lowfid_examples = (
        "bulk Drude, lossless dielectric, normal incidence, or uncoupled slab"
        if is_meta
        else "1D analytical/lumped approximation, linearized isothermal model, or uncoupled reduced-order model"
    )

    schema_s = json.dumps(candidate_schema, indent=2, sort_keys=True)
    witness_s = json.dumps(
        {
            "passed": witness_report.get("passed"),
            "primary_score": witness_report.get("primary_score"),
            "min_margin": witness_report.get("min_margin"),
            "metrics": witness_report.get("metrics", {}),
            "descriptors": witness_report.get("descriptors", {}),
            "fidelity_diagnostics": witness_report.get("fidelity_diagnostics", {}),
        },
        indent=2,
        sort_keys=True,
    )
    verifier_full = verifier_source[:80000]

    if track == TRACK_WHITEBOX_MULTIFIDELITY:
        pub_mats_s = (
            json.dumps(public_materials, indent=2, sort_keys=True)[:30000]
            if public_materials is not None
            else "(NONE PROVIDED — verify every physical constant is transparently documented in `problem_statement`!)"
        )
        low_fid_s = (
            low_fidelity_baseline_source[:60000]
            if low_fidelity_baseline_source
            else "(NONE PROVIDED)"
        )
        return (
            f"You are a {auditor_role} auditing a newly generated "
            "Track A (`whitebox_multifidelity`) scientific inverse-design benchmark problem.\n"
            f"{physics_hint_line}"
            "IMPORTANT CONTEXT: Solvers in Track A receive the `Problem Statement`, `Candidate Schema`, "
            "`public_materials.json` (and `public_constants.json` when applicable), and `low_fidelity_baseline.py` "
            "inside their `/app` workspace, plus a strict 10-call high-fidelity reference oracle (`verify.py` and "
            "`witness_solution` are NEVER shown to solvers, and organizer-only witness summaries / "
            "`fidelity_diagnostics` are NOT solver leakage).\n"
            "STRICT TRACK A WHITE-BOX MULTI-FIDELITY CONTRACT:\n"
            f"  - ZERO hidden undocumented material constants: EVERY {const_examples} constant used in `verify.py` "
            "MUST be transparently documented in `public_materials.json` or `problem_statement`! FAIL "
            "`fair_specification` if `verify.py` relies on secret/undocumented constants.\n"
            "  - ZERO undocumented sub-model formulas: EVERY active governing physical model, coupling law "
            f"(e.g., {submodel_examples}, and exact scored metric definitions & thresholds) MUST be honestly and "
            "accurately documented in `problem_statement` with ZERO factual contradictions against `verify.py`.\n"
            "  - HONEST LOW-FIDELITY BASELINE: `low_fidelity_baseline.py` must implement a genuine simplified "
            f"physical model (e.g., {lowfid_examples}) sharing the exact same public constants — NEVER artificial "
            "random noise, NEVER leaking `witness_solution`, and exhibiting real physical discrepancy against `verify.py`.\n"
            "  - Do NOT fail `fair_specification` or `approved` for standard IEEE-754 float64 roundoff (~1e-15 ulp) "
            "or minor quadrature-grid spacing choices unless they contradict the problem statement; report "
            "minor refinements in `suggestions`.\n"
            "Do NOT run shell commands or access files. Audit across:\n"
            f"1. `physics_valid`: Sound {domain_physics_label} physics (conservation/passivity signs, valid units, "
            "working `self_test()`, physically honest reduced-order models if any, realistic target gap notes).\n"
            "2. `fair_specification`: ZERO hidden material constants, ZERO undocumented sub-model formulas, "
            "and ZERO factual contradictions between `problem_statement`, `public_materials.json`, "
            "`low_fidelity_baseline.py`, and `verify.py`.\n"
            "3. `schema_consistent`: Every `candidate_schema` key, type, enum, and bound aligns cleanly with "
            "`verify(candidate)`, and malformed JSON inputs return finite JSON-serializable structured rejections.\n"
            "4. `rsi_aligned`: Compact non-bloated dimensionality (6-16 params), genuine matched-condition T1 "
            "multi-fidelity challenge, real T2 manufacturability/parsimony descriptors, and competing T3 objectives.\n\n"
            f"### Task Title, Subdomain & Track\n- Title: {title}\n- Subdomain: {subdomain}\n- Track: {track}\n\n"
            f"### Solver-Facing Problem Statement\n{problem_statement}\n\n"
            f"### Solver-Facing Candidate Schema\n```json\n{schema_s}\n```\n\n"
            f"### Solver-Facing Public Constants / Materials (`public_materials.json`)\n```json\n{pub_mats_s}\n```\n\n"
            f"### Solver-Facing Low-Fidelity Baseline (`low_fidelity_baseline.py`)\n```python\n{low_fid_s}\n```\n\n"
            f"### Organizer-Only Witness Evaluation Summary (NOT shown to solvers)\n```json\n{witness_s}\n```\n\n"
            f"### Complete Standalone Verifier (`verify.py`, NOT shown to solvers)\n```python\n{verifier_full}\n```\n\n"
            "Respond with ONLY a single valid JSON object containing exactly these keys:\n"
            "{\n"
            '  "approved": true/false,\n'
            '  "quality_score": 0.0-1.0,\n'
            '  "physics_valid": true/false,\n'
            '  "fair_specification": true/false,\n'
            '  "schema_consistent": true/false,\n'
            '  "rsi_aligned": true/false,\n'
            '  "issues": ["..."],\n'
            '  "suggestions": ["..."],\n'
            '  "summary": "concise 1-2 sentence scientific audit verdict"\n'
            "}\n"
        )

    # Track B (`blackbox_discovery`): Black-Box Scientific Discovery Contract
    return (
        f"You are a {auditor_role} auditing a newly generated "
        "Track B (`blackbox_discovery`) scientific inverse-design benchmark problem.\n"
        f"{physics_hint_line}"
        "IMPORTANT CONTEXT: Solvers ONLY see the `Problem Statement` and `Candidate Schema` via a "
        "black-box oracle API (`blackbox_mcp.py`, which returns ONLY `{passed, primary_score, min_margin, "
        "metrics, margins, descriptors, violations}` — NEVER `verify.py`, NEVER `witness_solution`, and NEVER "
        "`fidelity_diagnostics`). Do NOT flag organizer-only witness summaries or `fidelity_diagnostics` as "
        "solver leakage or missing solver-facing documentation.\n"
        "BLACK-BOX SCIENTIFIC DISCOVERY CONTRACT: This is a lab-in-the-loop black-box inverse-design "
        "discovery benchmark explicitly designed to evaluate iterative experimentation under unknown lab "
        "process drift and interfacial non-idealities (no `low_fidelity_baseline.py` is provided). "
        "Therefore, the solver prompt is INTENTIONALLY concise and encapsulates inside "
        "the black-box physical oracle: (i) exact laboratory material-database tables and empirical fit "
        "constants, (ii) internal empirical sub-model coefficients, "
        "and (iii) low-level numerical/discretization internals (quadrature endpoint weights, fixed-point "
        "relaxation weights, tie-breaking rules, mesh counts, reference-air constants). Do NOT fail "
        "`fair_specification` for omitting those intentionally encapsulated oracle internals. DO fail "
        "`fair_specification` for ANY factual contradiction between the problem statement and `verify()` "
        "(e.g., mismatched thresholds, wrong ranking formula, nominal-vs-corner scope contradiction, "
        "contradictory boundary/regime rules, omitted scored constraint), or any reduced-order proxy "
        "misrepresented as exact 3D continuum truth. Do NOT fail `fair_specification` or `approved` for "
        "standard IEEE-754 float64 boundary roundoff (~1e-15 ulp at exact decimal inequality endpoints) or "
        "non-material organizer-diagnostic nuances; report those as `suggestions` instead.\n"
        "Do NOT run shell commands or access files. Review the specification, schema, standalone verifier "
        "code, and organizer-only witness summary for:\n"
        f"1. `physics_valid`: Sound {domain_physics_label} physics (conservation/passivity signs, valid units, "
        "verified equilibria/stability where claimed, working `self_test()`, honestly labeled reduced-order proxies).\n"
        "2. `fair_specification`: Zero factual contradictions against `verify(candidate)`; design space, "
        "operating regimes, active physical mechanisms (and proxy status), tolerance corners, scored "
        "thresholds, and ranking objective are accurately stated under the Black-Box Discovery Contract.\n"
        "3. `schema_consistent`: Every `candidate_schema` key, type, enum, and bound aligns cleanly with "
        "`verify(candidate)`, and malformed JSON inputs return finite JSON-serializable structured rejections.\n"
        "4. `rsi_aligned`: Compact non-bloated dimensionality (6-16 params), genuine matched-condition T1 "
        "multi-fidelity challenge, real T2 manufacturability/material descriptors, and competing T3 objectives.\n\n"
        f"### Task Title, Subdomain & Track\n- Title: {title}\n- Subdomain: {subdomain}\n- Track: {track}\n\n"
        f"### Solver-Facing Problem Statement\n{problem_statement}\n\n"
        f"### Solver-Facing Candidate Schema\n```json\n{schema_s}\n```\n\n"
        f"### Organizer-Only Witness Evaluation Summary (NOT shown to solvers)\n```json\n{witness_s}\n```\n\n"
        f"### Complete Standalone Verifier (`verify.py`, NOT shown to solvers)\n```python\n{verifier_full}\n```\n\n"
        "Respond with ONLY a single valid JSON object containing exactly these keys:\n"
        "{\n"
        '  "approved": true/false,\n'
        '  "quality_score": 0.0-1.0,\n'
        '  "physics_valid": true/false,\n'
        '  "fair_specification": true/false,\n'
        '  "schema_consistent": true/false,\n'
        '  "rsi_aligned": true/false,\n'
        '  "issues": ["..."],\n'
        '  "suggestions": ["..."],\n'
        '  "summary": "concise 1-2 sentence scientific audit verdict"\n'
        "}\n"
    )


class CodexTaskAuditor:
    """Single-family Codex (`gpt-6.2-sol`) scientific task self-auditor (Track A & Track B, cross-domain)."""

    def __init__(
        self,
        *,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "medium",
        timeout_sec: float = 120.0,
        command_template: list[str] | None = None,
        codex_bin: str | None = None,
        env_overrides: dict[str, str] | None = None,
        domain_context: DomainContext | None = None,
    ) -> None:
        self.auditor_model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.timeout_sec = float(timeout_sec)
        self.env_overrides = dict(env_overrides or {})
        self.domain_context = domain_context
        self._uses_default_cli = command_template is None
        if command_template is not None:
            self.command_template = list(command_template)
        else:
            cbin = _resolve_codex_bin(codex_bin)
            self.command_template = [
                cbin,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--trust",
                "--sandbox",
                "read-only",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "-m",
                self.auditor_model,
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "{prompt}",
            ]

    def _run_cli(self, prompt: str) -> tuple[str, str | None]:
        use_stdin = "{prompt}" not in " ".join(self.command_template)
        env = _default_codex_env()
        env.update(self.env_overrides)
        with tempfile.TemporaryDirectory(prefix="ow_codex_audit_") as tmpdir:
            out_file = Path(tmpdir) / "audit_out.txt"
            if self._uses_default_cli:
                cmd = self.command_template[:-1] + ["-o", str(out_file), prompt]
            else:
                cmd = [arg.replace("{prompt}", prompt) for arg in self.command_template]
            try:
                kwargs: dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "timeout": self.timeout_sec,
                    "cwd": tmpdir,
                    "env": env,
                    "check": False,
                }
                if use_stdin:
                    kwargs["input"] = prompt
                else:
                    kwargs["stdin"] = subprocess.DEVNULL
                proc = subprocess.run(cmd, **kwargs)
            except subprocess.TimeoutExpired:
                return "", f"Codex audit timed out after {self.timeout_sec:.1f}s"
            except Exception as exc:
                return "", f"Codex audit CLI error: {type(exc).__name__}: {exc}"
            text_out = (
                out_file.read_text(encoding="utf-8")
                if (self._uses_default_cli and out_file.is_file() and out_file.stat().st_size > 0)
                else proc.stdout
            )
        if proc.returncode != 0 and not text_out.strip():
            return "", f"Codex audit exited {proc.returncode}: {(proc.stderr or '')[:260]}"
        return text_out, None

    def audit(
        self,
        *,
        title: str,
        subdomain: str,
        problem_statement: str,
        candidate_schema: dict[str, Any],
        verifier_source: str,
        witness_report: dict[str, Any],
        track: str = TRACK_BLACKBOX_DISCOVERY,
        public_materials: dict[str, Any] | None = None,
        low_fidelity_baseline_source: str | None = None,
        domain_context: DomainContext | None = None,
    ) -> CodexAuditReport:
        t0 = time.perf_counter()
        eff_dc = domain_context if domain_context is not None else self.domain_context
        prompt = build_codex_audit_prompt(
            title=title,
            subdomain=subdomain,
            problem_statement=problem_statement,
            candidate_schema=candidate_schema,
            verifier_source=verifier_source,
            witness_report=witness_report,
            track=track,
            public_materials=public_materials,
            low_fidelity_baseline_source=low_fidelity_baseline_source,
            domain_context=eff_dc,
        )
        raw, err = self._run_cli(prompt)
        dt = time.perf_counter() - t0
        if err is not None:
            return CodexAuditReport(
                approved=False,
                quality_score=0.0,
                physics_valid=False,
                fair_specification=False,
                schema_consistent=False,
                rsi_aligned=False,
                issues=(err,),
                auditor_model=self.auditor_model,
                summary=err,
                elapsed_sec=dt,
            )

        parsed = extract_json_object(raw)
        if not isinstance(parsed, dict):
            return CodexAuditReport(
                approved=False,
                quality_score=0.0,
                physics_valid=False,
                fair_specification=False,
                schema_consistent=False,
                rsi_aligned=False,
                issues=("Codex auditor failed to return a parseable JSON object",),
                auditor_model=self.auditor_model,
                summary=raw.strip()[:240],
                elapsed_sec=dt,
            )

        phys_ok = bool(parsed.get("physics_valid", False))
        fair_ok = bool(parsed.get("fair_specification", False))
        schema_ok = bool(parsed.get("schema_consistent", False))
        rsi_ok = bool(parsed.get("rsi_aligned", False))
        approved = bool(parsed.get("approved", False)) and phys_ok and fair_ok and schema_ok
        q_raw = parsed.get("quality_score", 0.0)
        q_score = float(q_raw) if isinstance(q_raw, (int, float)) else 0.0
        q_score = max(0.0, min(1.0, q_score))

        return CodexAuditReport(
            approved=approved,
            quality_score=q_score,
            physics_valid=phys_ok,
            fair_specification=fair_ok,
            schema_consistent=schema_ok,
            rsi_aligned=rsi_ok,
            issues=tuple(str(x) for x in parsed.get("issues", ()) or ()),
            suggestions=tuple(str(x) for x in parsed.get("suggestions", ()) or ()),
            auditor_model=self.auditor_model,
            summary=str(parsed.get("summary", "")),
            elapsed_sec=dt,
        )


def build_codex_synthesis_prompt(
    concepts: tuple[ConceptPrimitive, ...],
    hardness: HardnessConfig,
    seed: int,
    *,
    mode: str = "seed_grounded",
    track: str = TRACK_WHITEBOX_MULTIFIDELITY,
    solver_backend: str = "numpy",
    golden_seed: GoldenSeed | None = None,
    public_material_ids: Sequence[str] | None = None,
    avoid_families: Sequence[str] = (),
    feedback: str = "",
    python_bin: str | None = None,
    timeout_sec: float = 360.0,
    catalog_filename: str | None = None,
    output_json_filename: str | None = None,
    domain_context: DomainContext | None = None,
    use_civilian_framing: bool = True,
) -> str:
    """Build a prompt instructing Codex to synthesize a brand-new standalone scientific task.

    Supports BOTH:
      - `mode="seed_grounded"`: synthesize from a `GoldenSeed` or `concepts`
      - `mode="paper_free_autonomous"`: invent a brand-new physically grounded inverse-design
        task from first principles with ZERO paper or external seed!
    Works across Metamaterials, Physical PDE (`skfem`), and arbitrary zero-pack open domains via `domain_context`.
    """
    if mode not in VALID_SYNTHESIS_MODES:
        raise ValueError(f"Unsupported synthesis mode {mode!r}; expected one of {VALID_SYNTHESIS_MODES}")
    if solver_backend not in VALID_SOLVER_BACKENDS:
        raise ValueError(
            f"Unsupported solver_backend {solver_backend!r}; expected one of {VALID_SOLVER_BACKENDS}"
        )

    eff_seed = (
        golden_seed.with_civilian_framing()
        if (golden_seed is not None and use_civilian_framing and getattr(golden_seed, "civilian_framing", None))
        else golden_seed
    )
    is_meta = domain_context is None or domain_context.domain_id == "metamaterials"
    synthesizer_role = (
        domain_context.synthesizer_role
        if domain_context is not None
        else "computational metamaterials physicist"
    )
    domain_display = domain_context.display_name if domain_context is not None else "metamaterial"
    domain_physics_hint = (
        f"### Domain Context (`{domain_context.domain_id}` — {domain_context.display_name})\n"
        f"- Governing Physics Focus: {domain_context.governing_physics_hint}\n"
        f"- Allowed Solvers: {', '.join(domain_context.allowed_solvers)}\n\n"
        if domain_context is not None
        else ""
    )

    domain_mats_dict: dict[str, Any] = {}
    if is_meta:
        domain_mats_dict = dict(PUBLIC_MATERIAL_CATALOG)
    elif domain_context is not None and isinstance(domain_context.public_constants, dict):
        if isinstance(domain_context.public_constants.get("materials"), dict):
            domain_mats_dict = dict(domain_context.public_constants["materials"])
        elif domain_context.public_constants:
            domain_mats_dict = dict(domain_context.public_constants)

    if is_meta:
        mat_list = (
            list(public_material_ids)
            if public_material_ids
            else (
                list(eff_seed.recommended_public_materials)
                if (eff_seed is not None and eff_seed.recommended_public_materials)
                else sorted(PUBLIC_MATERIAL_CATALOG.keys())
            )
        )
        catalog_note = (
            f"Read `{catalog_filename}` in your current workspace for the EXACT literature-cited material "
            "constants and dispersion formulas (`exp(-i*omega*t)` convention, `Im(eps) >= 0`). "
            "You MUST embed the EXACT constants from `public_materials_catalog.json` for your chosen "
            "`public_material_ids` verbatim into BOTH `verify.py` and `low_fidelity_baseline.py` — "
            "ZERO hidden or invented private material constants!"
            if catalog_filename
            else (
                f"Use ONLY literature-cited materials from this public catalog: {mat_list}, "
                "documenting every governing equation transparently."
            )
        )
    elif domain_mats_dict:
        mat_list = (
            list(public_material_ids)
            if public_material_ids
            else (
                list(eff_seed.recommended_public_materials)
                if (eff_seed is not None and eff_seed.recommended_public_materials)
                else sorted(domain_mats_dict.keys())
            )
        )
        catalog_note = (
            f"Read `{catalog_filename}` in your current workspace for the EXACT handbook/literature physical "
            f"constants for `{domain_context.domain_id}`. Embed the EXACT constants for your chosen "
            "`public_material_ids` verbatim into BOTH `verify.py` and `low_fidelity_baseline.py` — "
            "ZERO hidden or invented private constants!"
            if catalog_filename
            else (
                f"Use ONLY documented physical constants from this domain catalog: {mat_list}, "
                "documenting every governing equation transparently."
            )
        )
    else:
        catalog_note = (
            f"Pure open domain (`{domain_display}`) with ZERO pre-packaged constant table: define all "
            "literature/handbook physical constants transparently inside a top-level `PUBLIC_CONSTANTS` "
            "dict embedded identically in BOTH `verify.py` and `low_fidelity_baseline.py`, document every "
            "value and unit in `problem_statement`, and return that exact dict under `public_constants` "
            "in your final JSON (leaving `public_material_ids` as `[]`)."
        )
    if solver_backend == "torcwa":
        allowed_imports_str = "`math`, `cmath`, `numpy`, `scipy`, `torch`, `torcwa`"
        eval_speed_hint = (
            "1.5-4.5s/eval in exact 2D multi-order `torcwa.rcwa(..., dtype=torch.complex128)` "
            "(strictly forbidding `torch.load`, `torch.save`, `torch.hub`, `torch.jit`, `torch.utils`)"
        )
        solver_block = (
            "### 2D FULL-WAVE PHYSICS BACKEND: `torcwa` (PyTorch Differentiable 2D RCWA)\n"
            "- Implement a genuine **2D periodic patterned metasurface** solved with `torcwa.rcwa` "
            "(`order=[M, M]` with `M >= 2`, `dtype=torch.complex128`, summing ALL propagating reflected/transmitted "
            "diffraction orders and co/cross polarizations; for normal incidence `theta=0` with conical orders "
            "`kx != 0, ky != 0`, use `S_parameters(..., power_norm=False)` with exact Maxwell Poynting flux "
            "`Ez = -(kx*Ex + ky*Ey)/kz` and `R = sum kz*(|Ex|^2+|Ey|^2+|Ez|^2)` to avoid non-orthogonal `xy` power errors!).\n"
            "- Combine discrete material selection from `public_materials_catalog.json` + smooth differentiable "
            "2D unit-cell level-set / Fourier pattern parameters + multi-layer thicknesses (12-16 parameters).\n"
            "- Synthesize `witness_solution` offline using **PyTorch differentiable adjoint optimization "
            "(`torch.autograd` through `torcwa`)** + multi-start refinement, carving tight Pareto thresholds!\n"
            "- Implement `low_fidelity_baseline.py` as a fast 1D effective-medium / 0th-order homogenization proxy "
            "(pure NumPy/SciPy) sharing the exact same `public_material_ids` constants.\n"
            "- Safe-mode AST rules: NEVER call `torch.load`, `torch.save`, `torch.hub`, `torch.jit`, `torch.compile`, "
            "or `torch.utils.*` inside `verify.py`.\n\n"
        )
    elif solver_backend == "skfem":
        allowed_imports_str = "`math`, `cmath`, `numpy`, `scipy`, `skfem`"
        eval_speed_hint = (
            "0.5-3.5s/eval in 2D/3D `skfem` finite-element PDE assembly "
            "(strictly forbidding `skfem.io`, `from_meshio`, `to_meshio`, `load`, `save`)"
        )
        solver_block = (
            "### 2D/3D FINITE-ELEMENT PHYSICS BACKEND: `skfem` (`scikit-fem`)\n"
            "- Implement a genuine **2D/3D continuum finite-element PDE verifier** using `skfem` "
            "(e.g., periodic elasticity, buckling/eigenvalue, or acoustic Helmholtz BVP on structured/unstructured meshes).\n"
            "- Combine discrete material selection from `public_materials_catalog.json` + geometric topology/shape "
            "parameters (10-16 parameters) with worst-case fabrication tolerance corners.\n"
            "- Implement `low_fidelity_baseline.py` as a fast analytical/homogenized beam or 1D effective-medium proxy.\n"
            "- Safe-mode AST rules: NEVER import `skfem.io` or call file I/O mesh loaders inside `verify.py`.\n\n"
        )
    else:
        allowed_imports_str = "`math`, `cmath`, `numpy`, `scipy`"
        eval_speed_hint = "<40 ms/eval, <=350 lines"
        solver_block = ""

    py_hint = (
        f"Use `{python_bin}` in your workspace to write, optimize, and rigorously self-test `verify.py` "
        f"and `low_fidelity_baseline.py` before emitting your final JSON: verify (a) AST safety "
        f"(ONLY {allowed_imports_str} imports; ZERO `os`/`sys`/`metron`/`open`/`eval`/`exec`/`getattr`), "
        f"(b) `self_test()['passed'] == True` testing real analytical/conservation physics, "
        f"(c) `verify(witness_solution)['passed'] == True` with `min_margin >= 0.02`, "
        f"(d) midpoint/lower/upper trivial designs AND 64 uniform random in-bounds samples pass at `0%`, "
        f"(e) +/-0.5% continuous perturbations around `witness_solution` are finite and smooth, "
        f"(f) malformed candidates (`{{}}`, `{{'bad': 1}}`, `'str'`, `1e308`) return `passed=False` with strictly finite JSON (`allow_nan=False`), "
        f"(g) `low_fidelity_baseline.py` defines `evaluate_low_fidelity(candidate)` (NEVER `def verify(` or `def self_test(` and NEVER contains `witness_solution`), runs cleanly on `witness_solution`, and exhibits real physical discrepancy (`rel_discrepancy >= 0.10`) against `verify.py`. "
        f"Keep `verify.py` clean ({eval_speed_hint}) and cap local witness search so you write `{output_json_filename or 'output'}` well within your ~{int(timeout_sec)}s budget."
        if python_bin
        else f"Keep your verifier compact ({eval_speed_hint}) and finish within ~{int(timeout_sec)}s."
    )
    out_hint = (
        f"Write the complete final JSON object to `{output_json_filename}` in your current workspace "
        "AND also print a concise confirmation (or the JSON) as your final reply."
        if output_json_filename
        else "Output ONLY a single valid JSON object (no surrounding markdown prose)."
    )

    if mode == "paper_free_autonomous":
        avoid_str = ", ".join(avoid_families) if avoid_families else (
            "multiband_photonic_thermal_rf_metasurface, photothermal_diffractive_metagrating, "
            "viscoelastic_psv_metamaterial, architected_3d_truss_buckling_metamaterial, "
            "bistable_multimode_snapthrough_metamaterial, grazing_flow_multimode_acoustic_metasurface, "
            "pde_01_thermal_fluid_heatsink"
        )
        if is_meta:
            auton_examples = (
                "(for example: coupled magneto-elastic / non-reciprocal GST-225 phase-change mid-IR "
                "beam-steering or dual-state absorber, anisotropic hyperbolic/ENZ multilayer "
                "thermal-photonic emitter, thermo-mechanical bi-material chiral twist metamaterial, "
                "piezoelectric/viscoelastic acoustic impedance matcher, or electrochromic-thermochromic cavity)"
            )
        else:
            auton_examples = (
                f"grounded in the core governing physics of {domain_display} "
                f"({domain_context.governing_physics_hint if domain_context else 'first-principles physics'})"
            )
        origin_block = (
            "### SYNTHESIS MODE: `paper_free_autonomous` (ZERO paper or external seed!)\n"
            f"Autonomously invent a BRAND-NEW, physically grounded coupled {domain_display} inverse-design "
            "problem from first principles.\n"
            f"- DO NOT clone or mimic any existing engine ({avoid_str}).\n"
            f"- Invent a fresh physical mechanism & architecture {auton_examples}.\n"
            "- Design space: compact 8-14 physical parameters (mixed discrete/continuous or coupled continuous).\n"
            "- Ensure real coupled physics, worst-case manufacturing or operating tolerance corners (+/-4-6%), "
            "and genuine low-fidelity vs high-fidelity physics discrepancy!\n"
        )
    else:
        seed_block = ""
        if eff_seed is not None:
            seed_guidance = (
                "IMPORTANT FOR HUMAN-SCIENTIST GRAND CHALLENGES:\n"
                "- Faithfully preserve the exact operating wavelength bands, temperatures (e.g. 25 C for W_VO2), "
                "angles, laser wavelengths (1.06/10.6 um), microwave EMI bands (2-18 GHz), electrochromic states, and "
                "structural parsimony requirements of the Golden Seed.\n"
                "- Implement a real coupled physical solver grounded strictly in `public_materials_catalog.json`.\n"
                "- Perform Witness-First calibration (`G1-G5` verified, `witness_solution` genuinely feasible with "
                "`min_margin >= 0.02`, random/trivial pass rate == `0%`). When fundamental physical bounds "
                "(e.g., Kramers-Kronig, Rozanov thickness bound, or finite VO2 optical contrast) prevent hitting "
                "the raw ideal wish-list simultaneously, calibrate tight achievable frontier thresholds "
                "around your optimized witness AND explicitly record `human_ideal_target_gap` inside `metrics` "
                "and `problem_statement` so the physics remains 100% honest and exact!\n"
                if is_meta
                else (
                    "IMPORTANT FOR SEED-GROUNDED SYNTHESIS:\n"
                    "- Faithfully implement the governing PDE/constitutive physics, competing trade-offs, "
                    "and fabrication/operating tolerance corners specified by the Golden Seed.\n"
                    "- Ground every constant strictly in the workspace catalog (or transparently document every "
                    "constant in `problem_statement` and `public_constants` if open-domain).\n"
                    "- Perform Witness-First calibration (`G1-G5` verified, `witness_solution` genuinely feasible "
                    "with `min_margin >= 0.02`, random/trivial pass rate == `0%`).\n"
                )
            )
            seed_block = (
                f"### Target Golden Seed (`{eff_seed.seed_id}`, origin=`{eff_seed.origin}`)\n"
                f"```json\n{json.dumps(eff_seed.to_dict(), indent=2)}\n```\n"
                f"{seed_guidance}"
            )
        concepts_json = json.dumps([c.to_dict() for c in concepts], indent=2) if concepts else "[]"
        origin_block = (
            "### SYNTHESIS MODE: `seed_grounded`\n"
            f"{seed_block}"
            f"### Literature Concepts\n```json\n{concepts_json}\n```\n"
        )

    lf_hint = (
        "lossless dielectric / bulk Drude / normal incidence / room-temperature uncoupled model"
        if is_meta
        else "1D analytical/lumped approximation, linearized isothermal model, or uncoupled proxy"
    )
    track_contract = (
        "### TRACK A (`whitebox_multifidelity`) TRANSPARENCY CONTRACT\n"
        "- `problem_statement` MUST accurately document EVERY governing equation, physical coupling, "
        "tolerance corner, scored metric, threshold, and primary_score formula used in `verify.py`.\n"
        "- ZERO hidden undocumented material constants or undocumented sub-model formulas!\n"
        "- `low_fidelity_baseline_source` MUST implement an executable simplified physical model "
        f"(e.g., {lf_hint}) using the EXACT SAME public constants, exposing `evaluate_low_fidelity(candidate)`.\n"
        if track == TRACK_WHITEBOX_MULTIFIDELITY
        else (
            "### TRACK B (`blackbox_discovery`) CONTRACT\n"
            "- Concise, accurate problem statement with zero factual contradictions against `verify.py`.\n"
        )
    )

    feedback_block = (
        f"\n### REPAIR FEEDBACK FROM PREVIOUS ATTEMPT (FIX ALL OF THESE!)\n{feedback}\n"
        if feedback
        else ""
    )

    return (
        f"You are a {synthesizer_role} synthesizing a brand-new, physically exact, compact (8-16 parameter), "
        f"method-neutral {domain_display} inverse-design frontier problem.\n\n"
        f"{domain_physics_hint}"
        f"{origin_block}\n"
        f"{track_contract}\n"
        f"{solver_block}"
        "### Core Technical Requirements\n"
        f"1. {catalog_note}\n"
        "2. Compact 8-16 parameters (NO artificial 24-60D padding!).\n"
        f"3. Real coupled {domain_display} physics with an analytical/conservation `self_test()` and "
        "a genuine multi-fidelity gap (`fidelity_diagnostics` with `mechanism`, `low_fid_score`, "
        "`high_fid_score`, `rel_discrepancy >= 0.10`, `low_fid_would_pass`, `high_fid_passed`) + "
        "manufacturability/parsimony `descriptors` (>= 3 keys) + `margins` (>= 4 coupled constraints).\n"
        f"4. `verifier_source` must be 100% standalone Python (ONLY {allowed_imports_str}; "
        "NEVER import `os`/`sys`/`pathlib`/`metron` or call `open`/`eval`/`exec`/`getattr`) with "
        "top-level `self_test()` and `verify(candidate)` returning finite JSON-safe `{passed, "
        "primary_score, min_margin, margins, metrics, descriptors, fidelity_diagnostics, reasons}`.\n"
        "5. `witness_solution` must satisfy `verify(witness_solution)['passed'] == True` with "
        "`min_margin >= 0.02`, while midpoint/lower/upper trivial designs and 64 uniform random samples pass at `0%`.\n"
        "6. Zero internal harness/agent jargon (`Metron`, `Actor`, `Zone C`, `DomainPack`, `HybridVerifier`, "
        "`CandidateRecord`, `DualEvolution`, `CORE_F0`) anywhere in `title`, `problem_statement`, or `low_fidelity_baseline_source`.\n"
        f"7. {py_hint}\n"
        f"8. {out_hint}\n\n"
        f"### Target Hardness Config\n```json\n{json.dumps(hardness.to_dict(), indent=2)}\n```\n"
        f"### Seed: {seed}\n"
        f"{feedback_block}\n"
        "Final JSON object keys:\n"
        '{"family_id", "subdomain", "title", "concept_tags", "literature_anchors", '
        '"public_material_ids", "public_constants", "problem_statement", "candidate_schema", '
        '"verifier_source", "low_fidelity_baseline_source", "witness_solution", "witness_metrics"}'
    )


_LOW_FID_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "cmath",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
        "json",
        "math",
        "numpy",
        "pathlib",
        "scipy",
        "statistics",
        "typing",
    }
)
_LOW_FID_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "setattr",
        "vars",
    }
)


def _check_low_fidelity_ast_safety(low_fid_source: str) -> tuple[bool, str | None]:
    """AST-audit `low_fidelity_baseline.py` before execution (blocks unsafe imports, calls, & leaks)."""
    if not isinstance(low_fid_source, str) or not low_fid_source.strip():
        return False, "low_fidelity_baseline_source is empty"
    if "witness_solution" in low_fid_source.lower():
        return False, "low_fidelity_baseline.py leaks `witness_solution`"
    try:
        assert_method_neutral(low_fid_source, field_name="low_fidelity_baseline_source")
    except ValueError as exc:
        return False, str(exc)
    try:
        tree = ast.parse(low_fid_source)
    except SyntaxError as exc:
        return False, f"low_fidelity_baseline.py syntax error: {exc}"

    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in ("verify", "self_test"):
                return False, f"low_fidelity_baseline.py must not define `{node.name}`"
            if node.name in ("evaluate_low_fidelity", "predict_low_fidelity"):
                has_entrypoint = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _LOW_FID_ALLOWED_IMPORTS:
                    return False, f"low_fidelity_baseline.py forbidden import `{root_mod}`"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "low_fidelity_baseline.py relative import is forbidden"
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _LOW_FID_ALLOWED_IMPORTS:
                return False, f"low_fidelity_baseline.py forbidden from-import `{root_mod}`"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _LOW_FID_FORBIDDEN_CALLS:
                return False, f"low_fidelity_baseline.py forbidden call `{node.func.id}`"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _LOW_FID_FORBIDDEN_CALLS:
                return False, f"low_fidelity_baseline.py forbidden attr call `{node.func.attr}`"

    if not has_entrypoint:
        return False, "low_fidelity_baseline.py missing `evaluate_low_fidelity(candidate)`"
    return True, None


def _smoke_test_low_fidelity_baseline(
    low_fid_source: str,
    witness_solution: dict[str, Any],
    *,
    timeout_sec: float = 15.0,
) -> tuple[bool, str | None]:
    """Ensure `low_fidelity_baseline.py` is AST-safe, leak-free, and runs cleanly on witness."""
    ast_ok, ast_err = _check_low_fidelity_ast_safety(low_fid_source)
    if not ast_ok:
        return False, ast_err

    runner = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {'__name__': '__low_fid__'}\n"
        "exec(compile(payload['src'], 'low_fidelity_baseline.py', 'exec'), ns)\n"
        "fn = ns.get('evaluate_low_fidelity') or ns.get('predict_low_fidelity')\n"
        "if not callable(fn):\n"
        "    raise ValueError('Missing callable evaluate_low_fidelity(candidate)')\n"
        "res = fn(payload['cand'])\n"
        "if not isinstance(res, dict):\n"
        "    raise ValueError(f'Expected dict from evaluate_low_fidelity, got {type(res).__name__}')\n"
        "json.dumps(res, allow_nan=False)\n"
        "print('OK')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            input=json.dumps({"src": low_fid_source, "cand": witness_solution}),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "low_fidelity_baseline.py timed out"
    except Exception as exc:
        return False, f"low_fidelity_baseline.py launch error: {exc}"
    if proc.returncode != 0 or "OK" not in proc.stdout:
        return False, f"low_fidelity_baseline.py failed: {(proc.stderr or proc.stdout).strip()[:280]}"
    return True, None


class CodexOpenWorldSynthesizer:
    """Dual-mode autonomous cross-domain synthesizer (`seed_grounded` & `paper_free_autonomous`)."""

    def __init__(
        self,
        *,
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high",
        mode: str = "seed_grounded",
        track: str = TRACK_WHITEBOX_MULTIFIDELITY,
        solver_backend: str = "numpy",
        golden_seed: GoldenSeed | None = None,
        domain_context: DomainContext | None = None,
        timeout_sec: float = 360.0,
        max_repair_attempts: int = 2,
        verify_gates: bool | None = None,
        dedup_gate: ASTDeduplicationGate | None = None,
        command_template: list[str] | None = None,
        codex_bin: str | None = None,
        python_bin: str | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        if mode not in VALID_SYNTHESIS_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_SYNTHESIS_MODES}")
        if track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
        if solver_backend not in VALID_SOLVER_BACKENDS:
            raise ValueError(
                f"Unsupported solver_backend {solver_backend!r}; expected one of {VALID_SOLVER_BACKENDS}"
            )
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.mode = str(mode)
        self.track = str(track)
        self.solver_backend = str(solver_backend)
        self.golden_seed = golden_seed
        self.domain_context = domain_context
        self.timeout_sec = float(timeout_sec)
        self.max_repair_attempts = max(1, int(max_repair_attempts))
        self.dedup_gate = dedup_gate
        self.python_bin = os.path.abspath(python_bin or sys.executable)
        self.env_overrides = dict(env_overrides or {})
        self._uses_default_cli = command_template is None
        # Auto-verify G1-G5 during live CLI synthesis; keep lightweight in mocked command_template calls unless requested
        self.verify_gates = bool(verify_gates) if verify_gates is not None else self._uses_default_cli
        if command_template is not None:
            self.command_template = list(command_template)
        else:
            cbin = _resolve_codex_bin(codex_bin)
            self.command_template = [
                cbin,
                "exec",
                "--approve-for-me",
                "--skip-git-repo-check",
                "--ephemeral",
                "--trust",
                "-m",
                self.model,
                "-c",
                f'model_reasoning_effort="{self.reasoning_effort}"',
                "{prompt}",
            ]

    def _invoke_once(
        self,
        *,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
        mode: str,
        track: str,
        solver_backend: str = "numpy",
        golden_seed: GoldenSeed | None,
        public_material_ids: Sequence[str] | None,
        avoid_families: Sequence[str],
        feedback: str,
        domain_context: DomainContext | None = None,
    ) -> SynthesizedDraft:
        eff_dc = domain_context if domain_context is not None else self.domain_context
        is_meta = eff_dc is None or eff_dc.domain_id == "metamaterials"
        use_stdin = "{prompt}" not in " ".join(self.command_template)
        env = _default_codex_env()
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        env.update(self.env_overrides)

        with tempfile.TemporaryDirectory(prefix="ow_codex_synth_") as tmpdir:
            tmp_path = Path(tmpdir)
            catalog_file: str | None = None
            out_json_file: str | None = None

            if self._uses_default_cli:
                # Stage domain-appropriate public constants catalog inside Codex's workspace
                mat_ids = (
                    list(public_material_ids)
                    if public_material_ids
                    else (
                        list(golden_seed.recommended_public_materials)
                        if (golden_seed is not None and golden_seed.recommended_public_materials)
                        else None
                    )
                )
                if is_meta:
                    cat_payload: dict[str, Any] | None = export_public_materials_json(mat_ids)
                elif eff_dc is not None and eff_dc.public_constants:
                    base_const = dict(eff_dc.public_constants)
                    if mat_ids and isinstance(base_const.get("materials"), dict):
                        filtered = {
                            k: v for k, v in base_const["materials"].items() if k in set(mat_ids)
                        }
                        if filtered:
                            base_const["materials"] = filtered
                    cat_payload = base_const
                else:
                    cat_payload = None

                if cat_payload is not None:
                    (tmp_path / "public_materials_catalog.json").write_text(
                        json.dumps(cat_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    catalog_file = "public_materials_catalog.json"
                out_json_file = "synthesized_task.json"

            prompt = build_codex_synthesis_prompt(
                concepts,
                hardness,
                seed,
                mode=mode,
                track=track,
                solver_backend=solver_backend,
                golden_seed=golden_seed,
                public_material_ids=public_material_ids,
                avoid_families=avoid_families,
                feedback=feedback,
                python_bin=self.python_bin if self._uses_default_cli else None,
                timeout_sec=self.timeout_sec,
                catalog_filename=catalog_file,
                output_json_filename=out_json_file,
                domain_context=eff_dc,
            )

            if self._uses_default_cli:
                out_file = tmp_path / "synth_out.txt"
                synth_json_path = tmp_path / "synthesized_task.json"
                cmd = (
                    self.command_template[:-1]
                    + ["-C", tmpdir, "--json", "-o", str(out_file), prompt]
                )
                stdout_lines: list[str] = []
                stderr_chunks: list[str] = []
                turn_done = threading.Event()
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    cwd=tmpdir,
                    env=env,
                )

                def _drain_out() -> None:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        stdout_lines.append(line)
                        if '"turn.completed"' in line:
                            try:
                                if json.loads(line.strip()).get("type") == "turn.completed":
                                    turn_done.set()
                            except json.JSONDecodeError:
                                pass

                def _drain_err() -> None:
                    assert proc.stderr is not None
                    for line in proc.stderr:
                        stderr_chunks.append(line)

                t_out = threading.Thread(target=_drain_out, daemon=True)
                t_err = threading.Thread(target=_drain_err, daemon=True)
                t_out.start()
                t_err.start()
                deadline = time.monotonic() + float(self.timeout_sec)
                timed_out = False
                while True:
                    if proc.poll() is not None:
                        break
                    if turn_done.is_set():
                        try:
                            proc.wait(timeout=8.0)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        break
                    time.sleep(0.25)
                t_out.join(timeout=3.0)
                t_err.join(timeout=3.0)

                if synth_json_path.is_file() and synth_json_path.stat().st_size > 0:
                    raw_text = synth_json_path.read_text(encoding="utf-8")
                elif out_file.is_file() and out_file.stat().st_size > 0:
                    raw_text = out_file.read_text(encoding="utf-8")
                else:
                    # Extract agent message text from JSONL stream (NEVER feed raw thread.started events!)
                    msg_chunks: list[str] = []
                    for ln in stdout_lines:
                        s_ln = ln.strip()
                        if not s_ln.startswith("{"):
                            continue
                        try:
                            ev = json.loads(s_ln)
                        except json.JSONDecodeError:
                            continue
                        if ev.get("type") == "item.completed":
                            item = ev.get("item") or {}
                            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                                msg_chunks.append(item["text"])
                    raw_text = "\n".join(msg_chunks)

                if timed_out and not raw_text.strip():
                    raise TimeoutError(f"Codex synthesizer timed out after {self.timeout_sec:.1f}s")
                if proc.returncode not in (0, None) and not raw_text.strip():
                    raise RuntimeError(
                        f"Codex synthesizer failed (rc={proc.returncode}): {''.join(stderr_chunks)[:300]}"
                    )
            else:
                cmd = [arg.replace("{prompt}", prompt) for arg in self.command_template]
                kwargs: dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "timeout": self.timeout_sec,
                    "cwd": tmpdir,
                    "env": env,
                    "check": False,
                }
                if use_stdin:
                    kwargs["input"] = prompt
                else:
                    kwargs["stdin"] = subprocess.DEVNULL
                proc = subprocess.run(cmd, **kwargs)
                if proc.returncode != 0 and not proc.stdout.strip():
                    raise RuntimeError(
                        f"Codex synthesizer failed (rc={proc.returncode}): {(proc.stderr or '')[:300]}"
                    )
                raw_text = proc.stdout

        parsed = extract_json_object(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Codex synthesizer did not return a valid JSON task package")

        title = str(parsed["title"])
        statement = str(parsed["problem_statement"])
        assert_method_neutral(title, field_name="title")
        assert_method_neutral(statement, field_name="problem_statement")

        verifier_src = str(parsed["verifier_source"])
        raw_mids = parsed.get("public_material_ids") or ()
        if is_meta:
            valid_mids = tuple(
                str(m) for m in raw_mids if isinstance(m, str) and m in PUBLIC_MATERIAL_CATALOG
            )
            if not valid_mids and golden_seed is not None and golden_seed.recommended_public_materials:
                valid_mids = tuple(
                    m for m in golden_seed.recommended_public_materials if m in PUBLIC_MATERIAL_CATALOG
                )
            if not valid_mids and track == TRACK_WHITEBOX_MULTIFIDELITY:
                inferred = [
                    mid
                    for mid in sorted(PUBLIC_MATERIAL_CATALOG.keys())
                    if (f'"{mid}"' in verifier_src or f"'{mid}'" in verifier_src)
                ]
                valid_mids = tuple(inferred)
            pub_mats: dict[str, Any] | None = (
                export_public_materials_json(valid_mids)
                if valid_mids
                else (export_public_materials_json() if track == TRACK_WHITEBOX_MULTIFIDELITY else None)
            )
        elif eff_dc is not None and eff_dc.public_constants:
            domain_mats = eff_dc.public_constants.get("materials")
            if isinstance(domain_mats, dict):
                valid_mids = tuple(str(m) for m in raw_mids if isinstance(m, str) and m in domain_mats)
                if not valid_mids and golden_seed is not None and golden_seed.recommended_public_materials:
                    valid_mids = tuple(m for m in golden_seed.recommended_public_materials if m in domain_mats)
                if not valid_mids and track == TRACK_WHITEBOX_MULTIFIDELITY:
                    valid_mids = tuple(
                        mid for mid in sorted(domain_mats.keys()) if (f'"{mid}"' in verifier_src or f"'{mid}'" in verifier_src)
                    )
                if track == TRACK_WHITEBOX_MULTIFIDELITY or valid_mids:
                    pub_mats = dict(eff_dc.public_constants)
                    if valid_mids:
                        pub_mats["materials"] = {m: domain_mats[m] for m in valid_mids}
                else:
                    pub_mats = None
            else:
                valid_mids = ()
                pub_mats = dict(eff_dc.public_constants) if track == TRACK_WHITEBOX_MULTIFIDELITY else None
        else:
            valid_mids = ()
            raw_pc = parsed.get("public_constants") or parsed.get("public_materials")
            if isinstance(raw_pc, dict) and raw_pc:
                pub_mats = dict(raw_pc)
                if eff_dc is not None:
                    pub_mats.setdefault("domain_id", eff_dc.domain_id)
            elif track == TRACK_WHITEBOX_MULTIFIDELITY:
                pub_mats = {"domain_id": eff_dc.domain_id if eff_dc else "open", "constants": {}}
            else:
                pub_mats = None

        low_fid_src = parsed.get("low_fidelity_baseline_source")
        low_fid_clean = str(low_fid_src) if isinstance(low_fid_src, str) and low_fid_src.strip() else None
        if low_fid_clean is not None:
            assert_method_neutral(low_fid_clean, field_name="low_fidelity_baseline_source")

        meta: dict[str, Any] = {
            "synthesizer": f"codex:{self.model}",
            "synthesis_mode": mode,
            "track": track,
            "solver_backend": solver_backend,
        }
        if eff_dc is not None:
            meta["domain_id"] = eff_dc.domain_id
        if golden_seed is not None:
            meta["golden_seed_id"] = golden_seed.seed_id
            meta["golden_seed_origin"] = golden_seed.origin
        if valid_mids:
            meta["public_material_ids"] = list(valid_mids)

        return SynthesizedDraft(
            family_id=str(
                parsed.get(
                    "family_id",
                    f"codex_{mode}_{golden_seed.seed_id if golden_seed else 'autonomous'}",
                )
            ),
            subdomain=str(
                parsed.get(
                    "subdomain",
                    golden_seed.subdomain if golden_seed is not None else "multiphysics_coupled",
                )
            ),
            title=title,
            concept_tags=tuple(str(x) for x in parsed.get("concept_tags", ())),
            literature_anchors=tuple(
                str(x)
                for x in (
                    parsed.get("literature_anchors")
                    or (golden_seed.literature_refs if golden_seed is not None else ("First-principles physics",))
                )
            ),
            problem_statement=statement,
            candidate_schema=dict(parsed["candidate_schema"]),
            verifier_source=str(parsed["verifier_source"]),
            witness_solution=dict(parsed["witness_solution"]),
            witness_metrics=dict(parsed.get("witness_metrics", {})),
            hardness=hardness,
            metadata=meta,
            track=track,
            public_material_ids=valid_mids,
            public_materials=pub_mats,
            low_fidelity_baseline_source=low_fid_clean,
        )

    def synthesize(
        self,
        *,
        concepts: tuple[ConceptPrimitive, ...] = (),
        golden_seed: GoldenSeed | None = None,
        hardness: HardnessConfig | None = None,
        seed: int = 42,
        mode: str | None = None,
        track: str | None = None,
        solver_backend: str | None = None,
        public_material_ids: Sequence[str] | None = None,
        avoid_families: Sequence[str] = (),
        dedup_gate: ASTDeduplicationGate | None = None,
        verify_gates: bool | None = None,
        domain_context: DomainContext | None = None,
    ) -> SynthesizedDraft:
        """Synthesize a task in either `seed_grounded` or `paper_free_autonomous` mode with optional G1-G5 & AST-dedup verification."""
        eff_mode = str(mode or self.mode)
        eff_track = str(track or self.track)
        eff_backend = str(solver_backend or self.solver_backend)
        eff_seed = golden_seed if golden_seed is not None else self.golden_seed
        eff_dc = domain_context if domain_context is not None else self.domain_context
        if eff_backend not in VALID_SOLVER_BACKENDS:
            raise ValueError(
                f"Unsupported solver_backend {eff_backend!r}; expected one of {VALID_SOLVER_BACKENDS}"
            )
        eff_hardness = hardness or HardnessConfig(
            hardness_level=2,
            target_tightness=eff_seed.default_tightness if eff_seed else 0.93,
            perturbation_frac=eff_seed.default_perturbation if eff_seed else 0.05,
            n_coupled_objectives=4,
            de_cliche_seed=seed % 997,
        )
        eff_verify = self.verify_gates if verify_gates is None else bool(verify_gates)
        eff_dedup = dedup_gate if dedup_gate is not None else self.dedup_gate

        eff_concepts = tuple(concepts)
        if not eff_concepts and eff_seed is not None and eff_mode == "seed_grounded":
            eff_concepts = (eff_seed.to_concept_primitive(),)

        feedback = ""
        last_err: str | None = None
        attempts = self.max_repair_attempts if eff_verify else 1

        for attempt in range(attempts):
            try:
                draft = self._invoke_once(
                    concepts=eff_concepts,
                    hardness=eff_hardness,
                    seed=seed + attempt * 17,
                    mode=eff_mode,
                    track=eff_track,
                    solver_backend=eff_backend,
                    golden_seed=eff_seed if eff_mode == "seed_grounded" else None,
                    public_material_ids=public_material_ids,
                    avoid_families=avoid_families,
                    feedback=feedback,
                    domain_context=eff_dc,
                )
            except Exception as exc:
                last_err = f"Attempt {attempt + 1} synthesis error: {type(exc).__name__}: {exc}"
                feedback = last_err
                continue

            if not eff_verify:
                return draft

            # Automatic G1-G5 verification (scale timeout for realistic multi-second 2D/3D solvers)
            audit_timeout = 480.0 if eff_backend in ("torcwa", "skfem") else 30.0
            audit_per_call = 25.0 if eff_backend in ("torcwa", "skfem") else None
            audit: VerifierAuditReport = audit_verifier_package(
                draft.verifier_source,
                draft.candidate_schema,
                draft.witness_solution,
                random_samples=64,
                seed=seed + attempt,
                timeout_sec=audit_timeout,
                per_call_timeout=audit_per_call,
            )
            issues: list[str] = []
            if not audit.passed:
                issues.extend(audit.reasons)

            # Check Track A low_fidelity_baseline.py if present or required
            if eff_track == TRACK_WHITEBOX_MULTIFIDELITY:
                if not draft.low_fidelity_baseline_source:
                    issues.append("Track A requires non-empty `low_fidelity_baseline_source`")
                else:
                    lf_ok, lf_err = _smoke_test_low_fidelity_baseline(
                        draft.low_fidelity_baseline_source, draft.witness_solution
                    )
                    if not lf_ok:
                        issues.append(f"low_fidelity_baseline check failed: {lf_err}")

            # Optional AST structural & concept deduplication gate
            dedup_rep: DedupReport | None = None
            if eff_dedup is not None:
                dedup_rep = eff_dedup.check(
                    draft.verifier_source,
                    draft.concept_tags,
                    subdomain=draft.subdomain,
                )
                if dedup_rep.is_duplicate:
                    issues.append(f"AST dedup rejected: {dedup_rep.reason}")

            if not issues:
                merged_meta = dict(draft.metadata)
                merged_meta["synthesis_attempts"] = attempt + 1
                merged_meta["synthesis_g1_g5_passed"] = True
                if dedup_rep is not None:
                    merged_meta["ast_dedup"] = dedup_rep.to_dict()
                return SynthesizedDraft(
                    family_id=draft.family_id,
                    subdomain=draft.subdomain,
                    title=draft.title,
                    concept_tags=draft.concept_tags,
                    literature_anchors=draft.literature_anchors,
                    problem_statement=draft.problem_statement,
                    candidate_schema=draft.candidate_schema,
                    verifier_source=draft.verifier_source,
                    witness_solution=draft.witness_solution,
                    witness_metrics=draft.witness_metrics,
                    hardness=draft.hardness,
                    metadata=merged_meta,
                    track=draft.track,
                    public_material_ids=draft.public_material_ids,
                    public_materials=draft.public_materials,
                    low_fidelity_baseline_source=draft.low_fidelity_baseline_source,
                )

            last_err = "; ".join(issues)
            feedback = "Previous attempt failed automated verification gates:\n- " + "\n- ".join(issues)

        raise RuntimeError(
            f"CodexOpenWorldSynthesizer ({eff_mode}) failed after {attempts} attempt(s): {last_err}"
        )

    def synthesize_from_seed(
        self,
        golden_seed: GoldenSeed,
        *,
        hardness: HardnessConfig | None = None,
        seed: int = 42,
        track: str | None = None,
        solver_backend: str | None = None,
        dedup_gate: ASTDeduplicationGate | None = None,
        domain_context: DomainContext | None = None,
    ) -> SynthesizedDraft:
        """Convenience entrypoint for `seed_grounded` synthesis from a `GoldenSeed`."""
        return self.synthesize(
            golden_seed=golden_seed,
            hardness=hardness,
            seed=seed,
            mode="seed_grounded",
            track=track,
            solver_backend=solver_backend,
            dedup_gate=dedup_gate,
            domain_context=domain_context,
        )

    def synthesize_paper_free(
        self,
        *,
        hardness: HardnessConfig | None = None,
        seed: int = 42,
        track: str | None = None,
        solver_backend: str | None = None,
        public_material_ids: Sequence[str] | None = None,
        avoid_families: Sequence[str] = (),
        dedup_gate: ASTDeduplicationGate | None = None,
        domain_context: DomainContext | None = None,
    ) -> SynthesizedDraft:
        """Convenience entrypoint for `paper_free_autonomous` synthesis (ZERO external paper/seed)."""
        return self.synthesize(
            concepts=(),
            golden_seed=None,
            hardness=hardness,
            seed=seed,
            mode="paper_free_autonomous",
            track=track,
            solver_backend=solver_backend,
            public_material_ids=public_material_ids,
            avoid_families=avoid_families,
            dedup_gate=dedup_gate,
            domain_context=domain_context,
        )

    def __call__(
        self,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
    ) -> SynthesizedDraft:
        """Backward-compatible `ExternalTaskSynthesizer` callable signature."""
        return self.synthesize(
            concepts=concepts,
            golden_seed=self.golden_seed,
            hardness=hardness,
            seed=seed,
            mode=self.mode,
            track=self.track,
            solver_backend=self.solver_backend,
            domain_context=self.domain_context,
        )


__all__ = [
    "VALID_SOLVER_BACKENDS",
    "VALID_SYNTHESIS_MODES",
    "CodexOpenWorldSynthesizer",
    "CodexTaskAuditor",
    "TaskAuditor",
    "build_codex_audit_prompt",
    "build_codex_synthesis_prompt",
]
