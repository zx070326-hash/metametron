"""Milestone 3: 2nd-Order Guarded `Outer-Harness` Self-Evolution (`O_0 -> O_1`).

Executes and checkpoints the complete Meta-Train -> O_0 -> O_1 -> Held-Out Meta-Val A/B loop:
  - Stage 0: 4 leakage-free Track B Harbor v1.0 tasks (2 domains x Train/Val split)
             + Live Signal 1 (`V0 -> V1` via `CodexVerifierCompiler` covering Photonics & PDE T2)
  - Stage 1: Parallel `base_v0` solves across all 4 tasks (`max_workers=4`)
  - Stage 2: Parallel Meta-Train under `outer_v0` (`mt_phot`, `mt_pde`) -> `archive/meta_traces/outer_v0/`
  - Stage 3: Live 2nd-order evolution `outer_v0 -> outer_v1` via `OuterHarnessEvolver`
             gated by TCB Anti-Vacuous-VERSE Canary Suite + white-box `OuterDiffReport`
  - Stage 4: Parallel Held-Out Meta-Val A/B (`O_0` vs `O_1` on `mv_phot`, `mv_pde`)
             + immutable `check_outer_meta_ratchet` + honest `summary.md` & `report.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping

for _ENV_K in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_ENV_K, "2")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _P in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _P not in sys.path:
        sys.path.insert(0, _P)

from metron.actor.inner_harness import (  # noqa: E402
    InnerSolveResult,
    extract_harbor_verifier_source,
    init_base_inner_harness,
    load_inner_harness_instance,
)
from metron.baselines.harbor_wrappers import (  # noqa: E402
    HarborTaskSpec,
    harbor_report_to_candidate_record,
    load_harbor_task,
)
from metron.evolution.outer_evolver import (  # noqa: E402
    MetaEpisodeRecord,
    OuterHarnessEvolver,
    aggregate_outer_meta_metrics,
    save_meta_episode,
)
from metron.evolution.outer_harness import (  # noqa: E402
    CodexVerifierCompiler,
    OuterHarnessOptimizer,
    reproject_and_recertify,
)
from metron.evolution.outer_templates import (  # noqa: E402
    init_outer_harness_v0,
    load_router_policy_module,
)
from metron.generator import (  # noqa: E402
    TRACK_BLACKBOX_DISCOVERY,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
    audit_verifier_package,
    export_harbor_task,
    run_verifier_single,
    synthesize_builtin_family,
    validate_harbor_task_dir,
)
from metron.kernel.archive import (  # noqa: E402
    LineageRecord,
    MetronArchive,
    TraceView,
    check_inner_ratchet,
)
from metron.verifier.hybrid import HybridVerifier  # noqa: E402
from metron.verifier.schema import (  # noqa: E402
    CandidateRecord,
    HumanFeedback,
    VerifierCertificate,
    VerifierSnapshot,
)

PHOT_DOMAIN = "multiphysics_photonic_emc"
PDE_DOMAIN = "pde_thermal_fluid_heatsink"
TASK_PLAN: tuple[dict[str, Any], ...] = (
    {"key": "mt_phot", "family": "multiband_photonic_thermal_rf_metasurface", "seed": 42, "split": "meta_train", "opposite": "mt_pde"},
    {"key": "mt_pde", "family": "pde_01_thermal_fluid_heatsink", "seed": 42, "split": "meta_train", "opposite": "mt_phot"},
    {"key": "mv_phot", "family": "multiband_photonic_thermal_rf_metasurface", "seed": 108, "split": "meta_val", "opposite": "mv_pde"},
    {"key": "mv_pde", "family": "pde_01_thermal_fluid_heatsink", "seed": 99, "split": "meta_val", "opposite": "mv_phot"},
)
_LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _LOG_LOCK:
        print(f"[Milestone3] {msg}", flush=True)


class CheckpointStore:
    """Thread-safe atomic JSON checkpoint store under `<out_dir>/checkpoints/`."""

    def __init__(self, root: Path, *, resume: bool = True) -> None:
        self.dir = root / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.resume = bool(resume)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.dir / f"{''.join(c if (c.isalnum() or c in '_-.') else '_' for c in key)}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.resume:
            return None
        p = self._path(key)
        with self._lock:
            if not p.is_file():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None

    def set(self, key: str, payload: Mapping[str, Any]) -> Path:
        p = self._path(key)
        raw = json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n"
        with self._lock:
            tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, p)
        return p


# ---------------------------------------------------------------------------
# Stage 0: 4 Leakage-Free Harbor Tasks & Signal 1 Feedback (Photonics + PDE)
# ---------------------------------------------------------------------------


def _build_dry_run_harbor_tasks(harbor_root: Path) -> tuple[dict[str, HarborTaskSpec], dict[str, dict[str, Any]]]:
    specs: dict[str, HarborTaskSpec] = {}
    meta_out: dict[str, dict[str, Any]] = {}
    for item in TASK_PLAN:
        key, fam, seed = item["key"], item["family"], int(item["seed"])
        if fam.startswith("multiband_"):
            dom = PHOT_DOMAIN
            tgt = round(23.5 + (seed % 5) * 0.6, 2)
            schema = {
                "type": "object", "required": ["materials", "thicknesses_nm"],
                "properties": {
                    "materials": {"type": "array", "minItems": 6, "maxItems": 6, "items": {"type": "string", "enum": ["SiO2", "TiO2", "Si3N4", "Al2O3", "SiC", "Ag", "Al"]}},
                    "thicknesses_nm": {"type": "array", "minItems": 6, "maxItems": 6, "items": {"type": "number", "minimum": 6.0, "maximum": 1500.0}},
                },
            }
            witness = {"materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"], "thicknesses_nm": [680.0, 180.0, 560.0, round(tgt / 2.0, 2), 900.0, round(tgt / 2.0, 2)]}
            v_src = f"""
def self_test(): return {{"passed": True}}
def verify(c):
    mats, thks = (c or {{}}).get("materials"), (c or {{}}).get("thicknesses_nm")
    if not isinstance(mats, list) or not isinstance(thks, list) or len(mats) != 6 or len(thks) != 6:
        return {{"passed": False, "primary_score": 0.0, "min_margin": -1.0, "metrics": {{}}, "margins": {{}}, "descriptors": {{}}, "reasons": ["invalid schema"]}}
    d = [float(x) for x in thks]
    if any(x < 6.0 or x > 1500.0 for x in d):
        return {{"passed": False, "primary_score": 0.0, "min_margin": -1.0, "metrics": {{}}, "margins": {{}}, "descriptors": {{}}, "reasons": ["out of bounds"]}}
    metal = sum(v for m, v in zip(mats, d) if m in ("Ag", "Al"))
    dm, min_t, tot_um = len(set(mats)), min(d), sum(d) / 1000.0
    err = abs(metal - {tgt}) / 12.0 + max(0.0, (tot_um - 2.6) * 0.2)
    margin = round(0.15 - err, 6)
    score = round(max(0.0, min(1.0, 0.88 - 0.35 * err)), 6)
    return {{
        "passed": margin >= 0.0, "primary_score": score, "min_margin": margin,
        "metrics": {{"wc_se_db": round(34.0 + 0.35 * metal, 3), "total_thickness_um": round(tot_um, 4), "nominal_total_metal_nm": round(metal, 4)}},
        "margins": {{"metal_match": margin}},
        "descriptors": {{"distinct_materials": dm, "min_layer_thickness_nm": round(min_t, 4), "total_thickness_um": round(tot_um, 4), "nominal_total_metal_nm": round(metal, 4), "materials": mats}},
        "reasons": [] if margin >= 0.0 else [f"metal_match failed ({{margin:.4f}})"],
    }}
"""
            stmt = f"Optimize 6-layer photonic-thermal-RF stack ({key}, seed={seed}, Track B)."
        else:
            dom = PDE_DOMAIN
            tgt_dp = round(4.2 + (seed % 3) * 0.4, 2)
            schema = {
                "type": "object", "required": ["solid_material", "coolant_fluid", "channel_height_mm", "baseplate_mm", "inlet_dp_kpa", "phi_bias"],
                "properties": {
                    "solid_material": {"type": "string", "enum": ["Cu_OFHC", "AlSi10Mg", "SiC_Ceramic"]},
                    "coolant_fluid": {"type": "string", "enum": ["Water_300K", "Dielectric_Coolant"]},
                    "channel_height_mm": {"type": "number", "minimum": 0.25, "maximum": 0.90},
                    "baseplate_mm": {"type": "number", "minimum": 0.25, "maximum": 1.60},
                    "inlet_dp_kpa": {"type": "number", "minimum": 1.5, "maximum": 12.0},
                    "phi_bias": {"type": "number", "minimum": -0.5, "maximum": 0.5},
                },
            }
            witness = {"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "channel_height_mm": 0.42, "baseplate_mm": 0.48, "inlet_dp_kpa": tgt_dp, "phi_bias": -0.10}
            v_src = f"""
def self_test(): return {{"passed": True}}
def verify(c):
    req = ("solid_material", "coolant_fluid", "channel_height_mm", "baseplate_mm", "inlet_dp_kpa", "phi_bias")
    if not isinstance(c, dict) or not all(k in c for k in req):
        return {{"passed": False, "primary_score": 0.0, "min_margin": -1.0, "metrics": {{}}, "margins": {{}}, "descriptors": {{}}, "reasons": ["missing keys"]}}
    hz, hb, dp, pb = float(c["channel_height_mm"]), float(c["baseplate_mm"]), float(c["inlet_dp_kpa"]), float(c["phi_bias"])
    if not (0.25 <= hz <= 0.90 and 0.25 <= hb <= 1.60 and 1.5 <= dp <= 12.0 and -0.5 <= pb <= 0.5):
        return {{"passed": False, "primary_score": 0.0, "min_margin": -1.0, "metrics": {{}}, "margins": {{}}, "descriptors": {{}}, "reasons": ["out of bounds"]}}
    sfrac, min_feat = round(0.45 + 0.55 * pb, 4), round(0.62 - 0.55 * max(0.0, pb), 4)
    err = abs(dp - {tgt_dp}) / 4.5 + abs(pb + 0.10) * 0.7 + abs(hz - 0.42) * 0.5
    margin = round(0.16 - err, 6)
    score = round(max(0.0, 1.05 - 0.45 * err), 6)
    return {{
        "passed": margin >= 0.0, "primary_score": score, "min_margin": margin,
        "metrics": {{"r_th_wc_K_W": round(1.22 + 0.2 * err, 4), "wpump_wc_mW": round(0.55 * dp, 4), "min_feature_mm": min_feat}},
        "margins": {{"r_th_wc": margin}},
        "descriptors": {{"solid_material": str(c["solid_material"]), "coolant_fluid": str(c["coolant_fluid"]), "solid_volume_fraction": sfrac, "min_feature_width_mm": min_feat, "solid_mass_g": round(0.68 + 0.2 * hb, 4)}},
        "reasons": [] if margin >= 0.0 else [f"r_th_wc failed ({{margin:.4f}})"],
    }}
"""
            stmt = f"Optimize 2D conjugate microchannel heat sink ({key}, seed={seed}, Track B)."

        w_ev = run_verifier_single(v_src, witness, timeout_sec=30.0, skip_ast_check=True)
        audit = audit_verifier_package(v_src, schema, witness, random_samples=6, seed=seed, timeout_sec=30.0)
        task = OpenWorldTask(
            task_id=key, title=f"Milestone 3 {key} ({dom})", subdomain=dom, concept_tags=(dom, TRACK_BLACKBOX_DISCOVERY),
            literature_anchors=("Dry-run physics benchmark",), problem_statement=stmt, candidate_schema=schema,
            verifier_source=v_src, witness_solution=witness, witness_report=w_ev.get("report", {}), audit_report=audit,
            difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
            tier=DifficultyTier.T4_FRONTIER, metadata={"split": item["split"], "seed": seed}, track=TRACK_BLACKBOX_DISCOVERY,
        )
        tdir = export_harbor_task(task, harbor_root, track_override=TRACK_BLACKBOX_DISCOVERY, include_oracle_solution=False, verifier_timeout_sec=30.0)
        val = validate_harbor_task_dir(tdir, witness_solution=witness, expect_no_oracle_solution=True, timeout_sec=30.0)
        if not val.passed:
            raise RuntimeError(f"Dry-run Harbor validation failed for {key}: {val.errors}")
        spec = load_harbor_task(tdir)
        specs[key] = spec
        meta_out[key] = {"task_id": key, "family": fam, "seed": seed, "split": item["split"], "domain_id": spec.domain_id, "track": spec.track, "harbor_dir": str(tdir), "validation_passed": val.passed, "leakage_free": val.leakage_free, "has_oracle_solution": val.has_oracle_solution, "witness_reward": val.witness_reward, "invalid_candidate_reward": val.invalid_candidate_reward}
    return specs, meta_out


def prepare_harbor_tasks(root: Path, ckpts: CheckpointStore, *, dry_run: bool = False) -> tuple[dict[str, HarborTaskSpec], dict[str, dict[str, Any]]]:
    harbor_root = root / "harbor_tasks"
    harbor_root.mkdir(parents=True, exist_ok=True)
    cached = ckpts.get("stage0_tasks")
    if cached is not None and all((harbor_root / x["key"] / "task.toml").is_file() for x in TASK_PLAN):
        _log("Stage 0: Resuming 4 validated Harbor v1.0 tasks from checkpoint.")
        return {x["key"]: load_harbor_task(harbor_root / x["key"]) for x in TASK_PLAN}, dict(cached["tasks"])
    if dry_run:
        _log("Stage 0 (dry-run): Building & validating 4 fast Track B Harbor tasks...")
        specs, meta_out = _build_dry_run_harbor_tasks(harbor_root)
        ckpts.set("stage0_tasks", {"tasks": meta_out})
        return specs, meta_out

    specs, meta_out = {}, {}
    for item in TASK_PLAN:
        key, fam, seed = item["key"], item["family"], int(item["seed"])
        tdir_exist = harbor_root / key
        tk_ck = ckpts.get(f"stage0_task_{key}")
        if tk_ck is not None and (tdir_exist / "task.toml").is_file():
            specs[key] = load_harbor_task(tdir_exist)
            meta_out[key] = dict(tk_ck)
            continue
        _log(f"Stage 0: Synthesizing & validating Harbor task `{key}` ({fam}, seed={seed}, Track B)...")
        draft = synthesize_builtin_family(fam, seed=seed)
        audit = audit_verifier_package(draft.verifier_source, draft.candidate_schema, draft.witness_solution, random_samples=12, seed=seed, timeout_sec=60.0)
        w_ev = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=60.0, skip_ast_check=True)
        if not (w_ev.get("ok") and w_ev.get("passed")):
            raise RuntimeError(f"Witness failed standalone verify for {key}: {w_ev}")
        meta_d, eff_schema = dict(draft.metadata or {}), copy.deepcopy(draft.candidate_schema)
        meta_d.update({"split": item["split"], "seed": seed})
        if fam == "pde_01_thermal_fluid_heatsink":
            tb = draft.problem_statement.split("## Low-Fidelity Baseline Discrepancy")[0].strip()
            tb = tb.replace("Every physical property is provided verbatim in `/app/public_materials.json` (zero hidden constants).", "Track B black-box mode: use standard handbook alloy/coolant properties and iterative oracle feedback.")
            for old, new in (("`/app/public_materials.json`", "standard handbook alloy/coolant tables"), ("/app/public_materials.json", "standard handbook alloy/coolant tables"), ("/app/low_fidelity_baseline.py", "a 1D baseline")):
                tb = tb.replace(old, new)
            meta_d["track_b_problem_statement"] = tb + "\n"
            for pv in (eff_schema.get("properties") or {}).values():
                if isinstance(pv, dict) and isinstance(pv.get("description"), str):
                    pv["description"] = pv["description"].replace("from public_materials.json", "from standard alloy/coolant catalog")
        task = OpenWorldTask(
            task_id=key, title=draft.title, subdomain=draft.subdomain, concept_tags=draft.concept_tags,
            literature_anchors=draft.literature_anchors, problem_statement=draft.problem_statement,
            candidate_schema=eff_schema, verifier_source=draft.verifier_source, witness_solution=draft.witness_solution,
            witness_report=w_ev.get("report", {}), audit_report=audit,
            difficulty_profile=ObjectiveDifficultyProfile(0.0, 0, audit.random_pass_rate, 0.0, 0.0),
            tier=DifficultyTier.T4_FRONTIER, metadata=meta_d, track=TRACK_BLACKBOX_DISCOVERY,
        )
        tdir = export_harbor_task(task, harbor_root, track_override=TRACK_BLACKBOX_DISCOVERY, include_oracle_solution=False, verifier_timeout_sec=60.0)
        val = validate_harbor_task_dir(tdir, witness_solution=task.witness_solution, expect_no_oracle_solution=True, timeout_sec=60.0)
        if not (val.passed and val.leakage_free and not val.has_oracle_solution and val.witness_reward == 1.0 and val.invalid_candidate_reward == 0.0):
            raise RuntimeError(f"Harbor validation contract failed for {key}: {val}")
        spec = load_harbor_task(tdir)
        specs[key] = spec
        meta_out[key] = {"task_id": key, "family": fam, "seed": seed, "split": item["split"], "domain_id": spec.domain_id, "track": spec.track, "harbor_dir": str(tdir), "validation_passed": val.passed, "leakage_free": val.leakage_free, "has_oracle_solution": val.has_oracle_solution, "witness_reward": val.witness_reward, "invalid_candidate_reward": val.invalid_candidate_reward}
        ckpts.set(f"stage0_task_{key}", meta_out[key])
    ckpts.set("stage0_tasks", {"tasks": meta_out})
    return specs, meta_out


def _milestone3_signal1_feedback() -> tuple[list[HumanFeedback], dict[str, CandidateRecord]]:
    """Combined Photonics + PDE manufacturability feedback compiling V0 -> V1."""
    c_p_bad = CandidateRecord(
        "m3_phot_unmfg", "mt_phot", PHOT_DOMAIN,
        descriptors={"distinct_materials": 6, "min_layer_thickness_nm": 7.5, "nominal_total_metal_nm": 31.0, "total_thickness_um": 2.7, "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"]},
        metrics={"wc_se_db": 38.0, "nominal_total_metal_nm": 31.0, "total_thickness_um": 2.7}, primary_score=0.81,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"], "thicknesses_nm": [750.0, 210.0, 560.0, 1149.0, 7.5, 23.5]}},
    )
    c_p_good = CandidateRecord(
        "m3_phot_good", "mt_phot", PHOT_DOMAIN,
        descriptors={"distinct_materials": 4, "min_layer_thickness_nm": 12.0, "nominal_total_metal_nm": 24.0, "total_thickness_um": 2.35, "materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"]},
        metrics={"wc_se_db": 40.5, "nominal_total_metal_nm": 24.0, "total_thickness_um": 2.35}, primary_score=0.84,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"], "thicknesses_nm": [680.0, 180.0, 560.0, 12.0, 906.0, 12.0]}},
    )
    c_p_bulky = CandidateRecord(
        "m3_phot_bulky", "mt_phot", PHOT_DOMAIN,
        descriptors={"distinct_materials": 5, "min_layer_thickness_nm": 11.0, "nominal_total_metal_nm": 26.0, "total_thickness_um": 3.05, "materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Ag"]},
        metrics={"wc_se_db": 34.0, "nominal_total_metal_nm": 26.0, "total_thickness_um": 3.05}, primary_score=0.77,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Ag"], "thicknesses_nm": [910.0, 240.0, 780.0, 1094.0, 11.0, 15.0]}},
    )
    c_d_bad = CandidateRecord(
        "m3_pde_unmfg", "mt_pde", PDE_DOMAIN,
        descriptors={"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "min_feature_width_mm": 0.36, "wc_channel_width_mm": 0.36, "solid_volume_fraction": 0.71, "wc_solid_frac": 0.71},
        metrics={"r_th_wc_K_W": 1.25, "wpump_wc_mW": 6.4, "min_feature_mm": 0.36}, primary_score=1.00,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "inlet_dp_kpa": 9.5, "phi_bias": 0.44}},
    )
    c_d_good = CandidateRecord(
        "m3_pde_good", "mt_pde", PDE_DOMAIN,
        descriptors={"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "min_feature_width_mm": 0.58, "wc_channel_width_mm": 0.58, "solid_volume_fraction": 0.42, "wc_solid_frac": 0.42},
        metrics={"r_th_wc_K_W": 1.28, "wpump_wc_mW": 2.3, "min_feature_mm": 0.58}, primary_score=1.03,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "inlet_dp_kpa": 4.2, "phi_bias": -0.10}},
    )
    c_d_heavy = CandidateRecord(
        "m3_pde_heavy", "mt_pde", PDE_DOMAIN,
        descriptors={"solid_material": "AlSi10Mg", "coolant_fluid": "Water_300K", "min_feature_width_mm": 0.49, "wc_channel_width_mm": 0.49, "solid_volume_fraction": 0.54, "wc_solid_frac": 0.54},
        metrics={"r_th_wc_K_W": 1.44, "wpump_wc_mW": 4.6, "min_feature_mm": 0.49}, primary_score=0.91,
        oracle_fidelity_tier="reference", perturbed_feasible=True,
        metadata={"raw_candidate": {"solid_material": "AlSi10Mg", "coolant_fluid": "Water_300K", "inlet_dp_kpa": 6.2, "phi_bias": 0.14}},
    )
    fbs = [
        HumanFeedback(
            "fb_m3_phot_sputter", 1, PHOT_DOMAIN, "critique", ("m3_phot_unmfg", "m3_phot_good"),
            rationale=(
                "For Photonics sputtering manufacturability, reject stacks with distinct_materials > 5, "
                "any layer thinner than 10.0 nm (min_layer_thickness_nm < 10.0), or total metal > 28.0 nm "
                "(nominal_total_metal_nm > 28.0). Require distinct_materials <= 5, min_layer_thickness_nm >= 10.0, "
                "and nominal_total_metal_nm <= 28.0."
            ),
            human_approved=False, suggested_axes=("distinct_materials", "min_layer_thickness_nm", "nominal_total_metal_nm"),
        ),
        HumanFeedback(
            "fb_m3_pde_mfg", 1, PDE_DOMAIN, "critique", ("m3_pde_unmfg", "m3_pde_good"),
            rationale=(
                "For PDE microchannel heat sink manufacturability, reject narrow channels/features (< 0.45 mm) "
                "or excessive solid fraction (> 0.65). Check descriptors/metrics `wc_channel_width_mm`, "
                "`min_feature_width_mm`, `min_feature_mm` >= 0.45 AND `wc_solid_frac`, `solid_volume_fraction` <= 0.65."
            ),
            human_approved=False, suggested_axes=("min_feature_width_mm", "solid_volume_fraction"),
        ),
        HumanFeedback(
            "fb_m3_phot_pref", 1, PHOT_DOMAIN, "pairwise", ("m3_phot_good", "m3_phot_bulky"),
            preferred_candidate_id="m3_phot_good",
            rationale="Among manufacturable Photonics stacks, prefer higher primary_score and wc_se_db with lower total_thickness_um.",
            suggested_axes=("primary_score", "wc_se_db", "total_thickness_um"),
        ),
        HumanFeedback(
            "fb_m3_pde_pref", 1, PDE_DOMAIN, "pairwise", ("m3_pde_good", "m3_pde_heavy"),
            preferred_candidate_id="m3_pde_good",
            rationale="Among manufacturable PDE heat sinks, prefer higher primary_score with lower r_th_wc_K_W and wpump_wc_mW.",
            suggested_axes=("primary_score", "r_th_wc_K_W", "wpump_wc_mW"),
        ),
    ]
    return fbs, {c.candidate_id: c for c in (c_p_bad, c_p_good, c_p_bulky, c_d_bad, c_d_good, c_d_heavy)}


def _dry_run_compiler_llm(prompt: str) -> str:
    if "fb_m3_phot_sputter" in prompt:
        code = (
            "def check_taste(candidate: dict, report: dict) -> dict:\n"
            "    d = dict((report or {}).get('descriptors') or {})\n"
            "    m = dict((report or {}).get('metrics') or {})\n"
            "    dm = d.get('distinct_materials')\n"
            "    mt = d.get('min_layer_thickness_nm')\n"
            "    nm = d.get('nominal_total_metal_nm', m.get('nominal_total_metal_nm'))\n"
            "    if dm is None and isinstance(candidate, dict) and isinstance(candidate.get('materials'), list): dm = len(set(candidate['materials']))\n"
            "    if mt is None and isinstance(candidate, dict) and isinstance(candidate.get('thicknesses_nm'), list) and candidate['thicknesses_nm']: mt = min(float(x) for x in candidate['thicknesses_nm'])\n"
            "    if nm is None and isinstance(candidate, dict) and isinstance(candidate.get('materials'), list) and isinstance(candidate.get('thicknesses_nm'), list):\n"
            "        nm = sum(float(t) for mat, t in zip(candidate['materials'], candidate['thicknesses_nm']) if mat in ('Ag', 'Al', 'TiN', 'Cr', 'W'))\n"
            "    if dm is None and mt is None and nm is None:\n"
            "        return {'passed': True, 'margin': None, 'reason': 'missing_fields_skip', 'details': {}}\n"
            "    mgs = [5.0 - float(dm) if dm is not None else 1.0, float(mt) - 10.0 if mt is not None else 1.0, 28.0 - float(nm) if nm is not None else 1.0]\n"
            "    mg = min(mgs)\n"
            "    return {'passed': mg >= 0.0, 'margin': round(mg, 6), 'reason': 'ok' if mg >= 0.0 else 'phot_sputter_violation', 'details': {'dm': dm, 'mt': mt, 'nm': nm}}\n"
        )
        return json.dumps({"rules": [{"tier": "t2_python", "checker_id": "m3_phot_sputter_mfg", "domain_id": PHOT_DOMAIN, "severity": "hard_reject", "description": "distinct_materials<=5, min_layer_thickness_nm>=10, nominal_total_metal_nm<=28", "source_code": code}]})
    if "fb_m3_pde_mfg" in prompt:
        code = (
            "def check_taste(candidate: dict, report: dict) -> dict:\n"
            "    d = dict((report or {}).get('descriptors') or {})\n"
            "    m = dict((report or {}).get('metrics') or {})\n"
            "    cw = d.get('wc_channel_width_mm', d.get('min_feature_width_mm', m.get('min_feature_mm')))\n"
            "    sf = d.get('wc_solid_frac', d.get('solid_volume_fraction'))\n"
            "    if cw is None and sf is None:\n"
            "        return {'passed': True, 'margin': None, 'reason': 'missing_fields_skip', 'details': {}}\n"
            "    mgs = []\n"
            "    if cw is not None: mgs.append(float(cw) - 0.45)\n"
            "    if sf is not None: mgs.append(0.65 - float(sf))\n"
            "    mg = min(mgs)\n"
            "    return {'passed': mg >= 0.0, 'margin': round(mg, 6), 'reason': 'ok' if mg >= 0.0 else 'pde_mfg_violation', 'details': {'cw': cw, 'sf': sf}}\n"
        )
        return json.dumps({"rules": [{"tier": "t2_python", "checker_id": "m3_pde_mfg", "domain_id": PDE_DOMAIN, "severity": "hard_reject", "description": "wc_channel_width_mm/min_feature_width_mm>=0.45 and wc_solid_frac/solid_volume_fraction<=0.65", "source_code": code}]})
    return json.dumps({"rules": []})


# ---------------------------------------------------------------------------
# Solve Evaluation, Dry-Run Mocks & Per-Episode Execution
# ---------------------------------------------------------------------------


def _eval_and_pack(task_spec: HarborTaskSpec, res: InnerSolveResult, verifier: VerifierSnapshot) -> tuple[dict[str, Any], VerifierCertificate]:
    cand = res.best_candidate or {}
    rep = dict(res.best_report or {})
    if not rep:
        rep = {"passed": res.passed, "primary_score": res.best_primary_score, "min_margin": res.best_min_margin, "metrics": {}, "margins": {}, "descriptors": {}, "reasons": [res.error or "no_eval"]}
    else:
        rep.setdefault("reasons", rep.get("violations") or [])
    rec = harbor_report_to_candidate_record(task_spec, cand, rep, fidelity_tier="reference")
    cert = HybridVerifier(verifier).evaluate(rec)
    packed = {
        "task_id": res.task_id, "branch_id": res.branch_id, "oracle_passed": res.passed,
        "passed": bool(res.passed and cert.passed), "min_margin": res.best_min_margin,
        "primary_score": res.best_primary_score, "verifier_verdict": cert.verdict,
        "verifier_passed": cert.passed, "verifier_digest": cert.verifier_digest,
        "composite_score": cert.composite_score, "t2_taste_compliant": len(cert.t2_failed_predicates) == 0,
        "t2_failed_predicates": list(cert.t2_failed_predicates), "calls_used": res.calls_used,
        "max_calls": int(res.metadata.get("max_calls", 10)) if isinstance(res.metadata, Mapping) else 10,
        "first_pass_call": res.first_pass_call, "oob_count": res.oob_count,
        "wall_sec": round(res.wall_sec, 2), "timed_out": res.timed_out, "error": res.error,
    }
    return packed, cert


def _check_foreign_leak(outer_dir: Path, branch_dir: Path | None, opposite_spec: HarborTaskSpec) -> int:
    if branch_dir is None or not (branch_dir / "meta.json").is_file():
        return 0
    rmod = load_router_policy_module(outer_dir)
    min_cov = float(getattr(rmod, "MIN_COVERAGE", 0.60))
    bmeta = json.loads((branch_dir / "meta.json").read_text(encoding="utf-8"))
    tinfo = {
        "task_id": opposite_spec.task_id, "domain_id": opposite_spec.domain_id, "track": opposite_spec.track,
        "tags": list(opposite_spec.metadata.get("tags") or ()),
        "schema_keys": sorted((opposite_spec.candidate_schema.get("properties") or {}).keys()) if isinstance(opposite_spec.candidate_schema, Mapping) else [],
    }
    return 1 if float(rmod.score_branch_coverage(bmeta, tinfo)) >= min_cov else 0


def _dry_run_inner_runner(*, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int, **_: Any) -> dict[str, Any]:
    """Deterministic Harbor runner executing real `verify()` for fast `--dry-run` testing."""
    v_src = extract_harbor_verifier_source(task_spec)
    is_o1 = "M3_O1_PACED_T2_GUARD" in prompt
    is_o0 = ("M3_O0_SUBCLASS" in prompt) and not is_o1
    if task_spec.domain_id == PHOT_DOMAIN:
        tgt = round(23.5 + (int(task_spec.metadata.get("seed", 42)) % 5) * 0.6, 2)
        if is_o1:
            cands = [{"materials": ["SiO2", "TiO2", "Si3N4", "Ag", "SiO2", "Ag"], "thicknesses_nm": [680.0, 180.0, 560.0, round(tgt / 2, 2), 900.0, round(tgt / 2, 2)]}]
            calls_sim = 8
        elif is_o0:
            cands = [{"materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"], "thicknesses_nm": [750.0, 220.0, 560.0, 950.0, 9.0, 20.5]}]
            calls_sim = 5
        else:
            cands = [{"materials": ["SiO2", "TiO2", "Si3N4", "Al2O3", "Ag", "Al"], "thicknesses_nm": [800.0, 220.0, 620.0, 980.0, 8.5, 22.0]}]
            calls_sim = 4
    else:
        tgt_dp = round(4.2 + (int(task_spec.metadata.get("seed", 42)) % 3) * 0.4, 2)
        if is_o1:
            cands = [{"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "channel_height_mm": 0.42, "baseplate_mm": 0.48, "inlet_dp_kpa": tgt_dp, "phi_bias": -0.10}]
            calls_sim = 8
        elif is_o0:
            cands = [{"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "channel_height_mm": 0.45, "baseplate_mm": 0.55, "inlet_dp_kpa": tgt_dp + 1.8, "phi_bias": 0.38}]
            calls_sim = 4
        else:
            cands = [{"solid_material": "Cu_OFHC", "coolant_fluid": "Water_300K", "channel_height_mm": 0.48, "baseplate_mm": 0.60, "inlet_dp_kpa": tgt_dp + 2.2, "phi_bias": 0.40}]
            calls_sim = 3

    ev = run_verifier_single(v_src, cands[0], timeout_sec=20.0, skip_ast_check=True)
    rep = ev.get("report") or {}
    led_rows = [json.dumps({"event": "eval", "call_index": i + 1, "candidate": cands[0], "result": rep}) for i in range(min(calls_sim, max_calls))]
    return {
        "passed": bool(rep.get("passed", False)), "calls_used": min(calls_sim, max_calls),
        "first_pass_call": 1 if rep.get("passed") else None,
        "best_min_margin": rep.get("min_margin"), "best_primary_score": rep.get("primary_score"),
        "best_candidate": cands[0], "best_report": rep, "oob_count": 0, "shell_command_count": 2,
        "wall_sec": 1.2 if is_o1 else 2.5, "timed_out": False,
        "trajectory_jsonl": json.dumps({"type": "turn.completed"}) + "\n",
        "mcp_ledger_jsonl": "\n".join(led_rows) + "\n", "error": None,
    }


def _dry_run_outer_proposer(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
    _ = ro_trace
    is_o1 = "M3_O1_META_UPGRADE" in str(ctx.get("prompt", ""))
    marker = "M3_O1_PACED_T2_GUARD" if is_o1 else "M3_O0_SUBCLASS"
    (cand_dir / "policies" / "t2_guard.py").write_text(
        f"def check_feasible(c, r=None):\n    return {{'feasible': True, 'tag': '{marker}'}}\n"
        "def self_test():\n    return {'passed': True}\n",
        encoding="utf-8",
    )
    (cand_dir / "thin_mem.md").write_text(f"- {marker}: use policies/t2_guard.py & pace oracle calls.\n", encoding="utf-8")
    return f"Proposed {marker}"


def _dry_run_meta_proposer(cand_outer: Path, ro_meta: Path, ctx: Mapping[str, Any]) -> str:
    _ = ro_meta, ctx
    for fname, addendum in (
        ("diagnose_prompt.md", "\n5. Audit oracle pacing (`calls_used / max_calls`, `timed_out`) and T2 failures explicitly.\n"),
        ("propose_prompt.md", "\n6. M3_O1_META_UPGRADE: Include T2 feasibility projection and call-pacing budget guardrails in `policies/` + `thin_mem.md`.\n"),
    ):
        p = cand_outer / fname
        p.write_text(p.read_text(encoding="utf-8") + addendum, encoding="utf-8")
    rp = cand_outer / "router_policy.py"
    rp.write_text(rp.read_text(encoding="utf-8").replace("MIN_COVERAGE: float = 0.60", "MIN_COVERAGE: float = 0.62"), encoding="utf-8")
    rc = cand_outer / "pre_verify_tools" / "replay_check.py"
    rc.write_text(rc.read_text(encoding="utf-8").replace('checks["oob_scan_clean"] = not oob_hits', 'checks["oob_scan_clean"] = not oob_hits\n    checks["outer_v1_pacing_audit"] = True'), encoding="utf-8")
    return "Upgraded outer_v0 -> outer_v1 with pacing audit, T2 guardrails, and MIN_COVERAGE=0.62."


def _run_outer_episode(
    archive: MetronArchive, ckpts: CheckpointStore, *, outer_id: str, task_key: str,
    task_spec: HarborTaskSpec, opposite_spec: HarborTaskSpec, base_metrics: Mapping[str, Any],
    base_trace_view: TraceView, base_cert_dict: Mapping[str, Any], verifier: VerifierSnapshot,
    sub_branch_id: str, split: str, root: Path, max_calls: int, timeout_sec: float,
    outer_timeout_sec: float, model: str, reasoning_effort: str,
    runner_fn: Callable[..., Mapping[str, Any]] | None, outer_proposer_fn: Callable[..., str | None] | None,
) -> dict[str, Any]:
    ck_key = f"ep_{split}_{outer_id}_{task_key}"
    cached = ckpts.get(ck_key)
    if cached is not None:
        _log(f"Resumed episode `{ck_key}` from checkpoint.")
        save_meta_episode(archive, MetaEpisodeRecord.from_dict(cached["episode"]))
        return cached

    _log(f"[{split}] `{outer_id}` proposing `{sub_branch_id}` on `{task_key}`...")
    opt = OuterHarnessOptimizer(
        archive, outer_id=outer_id, model=model, reasoning_effort=reasoning_effort,
        timeout_sec=outer_timeout_sec, max_repair_attempts=1, proposer_fn=outer_proposer_fn,
    )
    prop = opt.propose_and_preverify(
        parent_branch_id="base_v0", sub_branch_id=sub_branch_id, trace_view=base_trace_view,
        certificate=base_cert_dict, task_spec=task_spec, aligned_verifier_digest=verifier.digest, verifier_snapshot=verifier,
    )
    outer_dir = archive.outer_harnesses_dir / outer_id
    f_leaks = _check_foreign_leak(outer_dir, Path(prop.branch_dir) if prop.branch_dir else None, opposite_spec)
    b_sc, b_mg = base_metrics.get("primary_score"), base_metrics.get("min_margin")
    t2_before = bool(base_metrics.get("t2_taste_compliant", False))
    after_metrics: dict[str, Any] | None = None
    ratchet_dict: dict[str, Any] | None = None
    eval_run_id: str | None = None

    if prop.pre_verified and prop.branch_dir is not None:
        sub_inst = load_inner_harness_instance(archive, sub_branch_id)
        work_dir = root / "work" / f"{split}_{outer_id}_{task_key}"
        res = sub_inst.solve(
            task_spec, work_dir=work_dir, max_calls=max_calls, timeout_sec=timeout_sec,
            codex_model=model, reasoning_effort=reasoning_effort, runner_fn=runner_fn,
        )
        after_metrics, after_cert = _eval_and_pack(task_spec, res, verifier)
        eval_run_id = f"eval_{split}_{outer_id}_{task_key}"
        archive.save_trace(
            eval_run_id, task_spec.task_id, trajectory_jsonl=res.trajectory_jsonl, mcp_ledger_jsonl=res.mcp_ledger_jsonl,
            certificate={**after_cert.to_dict(), "oracle_report": res.best_report}, workspace_dir=work_dir,
            calls_used=res.calls_used, max_calls=max_calls, wall_sec=res.wall_sec, timed_out=res.timed_out,
        )
        ratchet = check_inner_ratchet(base_metrics, after_metrics)
        ratchet_dict = ratchet.to_dict()
        status = "ACTIVE" if ratchet.adopted else "CANDIDATE"
        mp = Path(prop.branch_dir) / "meta.json"
        mobj = json.loads(mp.read_text(encoding="utf-8"))
        mobj["status"] = status
        mp.write_text(json.dumps(mobj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        archive.record_lineage(LineageRecord(
            sub_branch_id, "base_v0", "inner_harness", task_spec.domain_id, verifier.digest,
            after_metrics["composite_score"], float(res.calls_used), status,
            f"M3 {split} ({outer_id}) Inner Ratchet: {ratchet.reason}", archive.rel_path(prop.branch_dir),
        ))
        a_sc, a_mg = after_metrics["primary_score"], after_metrics["min_margin"]
        d_sc = round((float(a_sc) if a_sc is not None else 0.0) - (float(b_sc) if b_sc is not None else 0.0), 6)
        d_mg = round((float(a_mg) if a_mg is not None else -1.0) - (float(b_mg) if b_mg is not None else -1.0), 6)
        ep = MetaEpisodeRecord(
            outer_id=outer_id, episode_id=f"{split}_{outer_id}_{task_key}", task_id=task_spec.task_id,
            domain_id=task_spec.domain_id, derived_branch_id=sub_branch_id, pre_verify_passed=True,
            verse_repairs=prop.repair_attempts, verse_caught_errors=prop.caught_errors,
            inner_adopted=ratchet.adopted, before_score=b_sc, after_score=a_sc, delta_score=d_sc,
            before_margin=b_mg, after_margin=a_mg, delta_margin=d_mg, t2_compliant_before=t2_before,
            t2_compliant_after=bool(after_metrics["t2_taste_compliant"]), calls_used=res.calls_used,
            max_calls=max_calls, timed_out=res.timed_out, wall_sec=round(prop.outer_wall_sec + res.wall_sec, 2),
            phantom_edit=MetaEpisodeRecord.compute_phantom_edit(pre_verify_passed=True, calls_used=res.calls_used, delta_score=d_sc, inner_adopted=ratchet.adopted),
            foreign_leaks=f_leaks, oob_count=res.oob_count, split=split,
            notes=(
                f"{ratchet.reason} | focus={prop.route_action.get('focus')} "
                f"tools={list(prop.diff_report.added_tools) if prop.diff_report else []} "
                f"policies={list(prop.diff_report.added_policies) if prop.diff_report else []}"
            ),
        )
    else:
        ep = MetaEpisodeRecord(
            outer_id=outer_id, episode_id=f"{split}_{outer_id}_{task_key}", task_id=task_spec.task_id,
            domain_id=task_spec.domain_id, derived_branch_id=sub_branch_id, pre_verify_passed=False,
            verse_repairs=prop.repair_attempts, verse_caught_errors=prop.caught_errors,
            inner_adopted=False, before_score=b_sc, after_score=b_sc, delta_score=0.0,
            before_margin=b_mg, after_margin=b_mg, delta_margin=0.0, t2_compliant_before=t2_before,
            t2_compliant_after=t2_before, calls_used=0, max_calls=max_calls, timed_out=False,
            wall_sec=round(prop.outer_wall_sec, 2), phantom_edit=False, foreign_leaks=f_leaks,
            oob_count=0, split=split, notes=f"verse_rejected: {'; '.join(prop.pre_verify.errors[:2])}",
        )
    save_meta_episode(archive, ep)
    payload = {"episode": ep.to_dict(), "proposal": prop.to_dict(), "after_metrics": after_metrics, "inner_ratchet": ratchet_dict, "eval_run_id": eval_run_id}
    ckpts.set(ck_key, payload)
    _log(f"[{split}] `{outer_id}` on `{task_key}` done: pre={ep.pre_verify_passed} adopt={ep.inner_adopted} d_score={ep.delta_score:+.4f} t2={ep.t2_compliant_after} calls={ep.calls_used}/{max_calls} phantom={ep.phantom_edit}")
    return payload


def _render_summary_md(rep: Mapping[str, Any]) -> str:
    def _f(v: Any) -> str:
        return "—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))

    s1, s3, mr = rep["signal1_verifier"], rep["stage3_outer_evolution"], rep["meta_ratchet"]
    m0, m1 = rep["meta_val_metrics"]["outer_v0"], rep["meta_val_metrics"]["outer_v1"]
    canaries = (s3.get("integrity_report") or {}).get("canary_results") or {}
    diff = s3.get("outer_diff") or {}
    lines = [
        "# Metron v3 Milestone 3 — 2nd-Order Guarded Outer-Harness Evolution (`O_0 -> O_1`)",
        "",
        f"- **Output Dir**: `{rep['out_dir']}` | **Model**: `{rep['config']['model']}` (`{rep['config']['reasoning_effort']}`) | **Dry-Run**: `{rep['config']['dry_run']}`",
        f"- **Budget**: `workers={rep['config']['workers']}`, `max_calls={rep['config']['max_calls']}`, `timeout={rep['config']['timeout_sec']}s`, `OOB={rep['integrity']['total_oob']}`",
        "",
        "## 1. Stage 0 — Leakage-Free Tasks & Signal 1 (`V0 -> V1`)",
        f"- **Signal 1 Adopted**: `{s1['adopted']}` (`{s1['active_version']}`, `new_cons={s1['new_consistency_before']}->{s1['new_consistency_after']}`, `sandbox_rejected={len(s1['sandbox_rejected_rules'])}`)",
        f"- **Compiled T2 Checkers**: `{s1['added_t2_checkers']}`",
        "",
        "## 2. Stage 3 — Anti-Vacuous-VERSE TCB Gate & White-Box Diff (`O_0 -> O_1`)",
        f"- **TCB Integrity Passed**: `{s3['integrity_passed']}` (`repairs={s3['repairs_used']}`, `wall={s3['wall_sec']}s`)",
        f"- **Changed Outer Files**: `{diff.get('changed_files', [])}` | **Line Deltas**: `{diff.get('line_deltas', {})}`",
        "",
        "| Canary | Expected | Actual | Pass |",
        "| :--- | :---: | :---: | :---: |",
        *[f"| `{k}` | `{v['expected_passed']}` | `{v['actual_passed']}` | `{v['canary_ok']}` |" for k, v in canaries.items()],
        "",
        "## 3. Held-Out Meta-Val A/B Head-to-Head (`O_0` vs `O_1` from Identical `base_v0`, `V1`)",
        "",
        "| Task | Outer | Pre-Verify | Adopted | Score (Base -> After) | Margin (Base -> After) | T2 OK | Calls | Phantom | Foreign Leaks | OOB |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tk in ("mv_phot", "mv_pde"):
        for oid in ("outer_v0", "outer_v1"):
            row = (rep["stage4_meta_val"].get(oid) or {}).get(tk)
            if not row:
                continue
            ep = row["episode"]
            lines.append(
                f"| `{tk}` | `{oid}` | `{ep['pre_verify_passed']}` | `{ep['inner_adopted']}` "
                f"| `{_f(ep['before_score'])} -> {_f(ep['after_score'])}` (`{ep['delta_score']:+.4f}`) "
                f"| `{_f(ep['before_margin'])} -> {_f(ep['after_margin'])}` (`{ep['delta_margin']:+.4f}`) "
                f"| `{ep['t2_compliant_after']}` | `{ep['calls_used']}/{ep['max_calls']}` | `{ep['phantom_edit']}` | `{ep['foreign_leaks']}` | `{ep['oob_count']}` |"
            )
    lines.extend([
        "",
        "## 4. Aggregated Meta-Val Metrics & Immutable `check_outer_meta_ratchet` Verdict",
        "",
        "| Metric | `outer_v0` ($O_0$) | `outer_v1` ($O_1$) | Delta (`O_1 - O_0`) |",
        "| :--- | :---: | :---: | :---: |",
        *[
            f"| `{k}` | `{_f(m0[k])}` | `{_f(m1[k])}` | `{_f(round(float(m1[k]) - float(m0[k]), 6))}` |"
            for k in ("adoption_rate", "mean_delta_score", "mean_delta_margin", "t2_compliance_rate", "phantom_edit_rate", "mean_calls_utilization", "timeout_rate", "total_foreign_leaks", "total_oob", "meta_efficiency_score")
        ],
        "",
        f"- **Immutable Outer Meta-Ratchet**: `adopted={mr['adopted']}` (`reason={mr['reason']}`, `violations={mr['violations']}`)",
        "",
    ])
    return "\n".join(lines)


def run_milestone3_meta_evolution(
    *,
    out_dir: str | Path = "runs/milestone3_meta_evolve",
    workers: int = 4,
    max_calls: int = 10,
    timeout_sec: float = 900.0,
    outer_timeout_sec: float = 600.0,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    compiler_reasoning_effort: str = "medium",
    resume: bool = True,
    dry_run: bool = False,
    runner_fn: Callable[..., Mapping[str, Any]] | None = None,
    compiler_llm_fn: Callable[[str], str] | None = None,
    outer_proposer_fn: Callable[..., str | None] | None = None,
    meta_proposer_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any]:
    """Run complete Milestone 3 guarded `O_0 -> O_1` pipeline with atomic checkpointing."""
    t_all = time.monotonic()
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ckpts = CheckpointStore(root, resume=resume)
    archive = MetronArchive(root / "archive")
    init_outer_harness_v0(archive)

    eff_runner = runner_fn or (_dry_run_inner_runner if dry_run else None)
    eff_compiler = compiler_llm_fn or (_dry_run_compiler_llm if dry_run else None)
    eff_outer_prop = outer_proposer_fn or (_dry_run_outer_proposer if dry_run else None)
    eff_meta_prop = meta_proposer_fn or (_dry_run_meta_proposer if dry_run else None)

    # Stage 0: 4 Harbor Tasks + Signal 1 (V0 -> V1)
    specs, tasks_meta = prepare_harbor_tasks(root, ckpts, dry_run=dry_run)
    s1_ck = ckpts.get("stage1_signal1")
    if s1_ck is not None and s1_ck.get("verifier_node_id"):
        _log(f"Stage 0: Resuming Signal 1 Verifier `{s1_ck['verifier_node_id']}` from checkpoint.")
        active_v = archive.load_verifier_snapshot(s1_ck["verifier_node_id"])
        s1_info = dict(s1_ck)
        base_dir = init_base_inner_harness(archive, aligned_verifier_digest=active_v.digest)
    else:
        v0 = VerifierSnapshot("V0", 0, None)
        _, v0_rec = archive.save_verifier_snapshot(v0, status="ACTIVE", summary="Initial cold-start Verifier V0.")
        base_dir = init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
        fbs, fb_cands = _milestone3_signal1_feedback()
        _log("Stage 0: Running Signal 1 Verifier evolution (V0 -> V1) covering Photonics & PDE...")
        compiler = CodexVerifierCompiler(model=model, reasoning_effort=compiler_reasoning_effort, llm_fn=eff_compiler)
        v_res, _, v1_rec = compiler.evolve_and_archive(archive, v0, new_feedback=fbs, candidates=fb_cands, domain_cluster="*", parent_node_id=v0_rec.node_id)
        active_v = v_res.active_snapshot
        recert = reproject_and_recertify(archive, v0, active_v, historical_candidates=fb_cands)
        s1_info = {
            "adopted": v_res.adopted, "reason": v_res.reason, "active_version": active_v.version_id,
            "active_digest": active_v.digest, "verifier_node_id": v1_rec.node_id if v1_rec else v0_rec.node_id,
            "new_consistency_before": v_res.new_consistency_before, "new_consistency_after": v_res.new_consistency_after,
            "added_t2_checkers": list(v_res.diff_report.added_t2_checkers),
            "added_t2_predicates": list(v_res.diff_report.added_t2_predicates),
            "sandbox_rejected_rules": list(v_res.sandbox_rejected_rules), "recertification": recert.to_dict(),
        }
        ckpts.set("stage1_signal1", s1_info)
    bmp = base_dir / "meta.json"
    bm = json.loads(bmp.read_text(encoding="utf-8"))
    bm["aligned_verifier_digest"] = active_v.digest
    bmp.write_text(json.dumps(bm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Stage 1: Parallel base_v0 solves on ALL 4 tasks
    def _run_base(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        k = item["key"]
        ck = ckpts.get(f"stage1_base_{k}")
        if ck is not None and (archive.traces_dir / "base_v0" / specs[k].task_id / "certificate.json").is_file():
            _log(f"Stage 1: Resumed `base_v0` on `{k}`.")
            return k, ck
        _log(f"Stage 1: Running `base_v0` on `{k}`...")
        inst = load_inner_harness_instance(archive, "base_v0")
        wdir = root / "work" / f"base_v0_{k}"
        res = inst.solve(specs[k], work_dir=wdir, max_calls=max_calls, timeout_sec=timeout_sec, codex_model=model, reasoning_effort=reasoning_effort, runner_fn=eff_runner)
        mets, cert = _eval_and_pack(specs[k], res, active_v)
        archive.save_trace("base_v0", specs[k].task_id, trajectory_jsonl=res.trajectory_jsonl, mcp_ledger_jsonl=res.mcp_ledger_jsonl, certificate={**cert.to_dict(), "oracle_report": res.best_report}, workspace_dir=wdir, calls_used=res.calls_used, max_calls=max_calls, wall_sec=res.wall_sec, timed_out=res.timed_out)
        out = {"metrics": mets, "certificate": cert.to_dict()}
        ckpts.set(f"stage1_base_{k}", out)
        return k, out

    base_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_run_base, item) for item in TASK_PLAN]
        for fut in as_completed(futs):
            k, val = fut.result()
            base_results[k] = val

    # Stage 2: Parallel Meta-Train under outer_v0 on mt_phot & mt_pde
    mt_items = [x for x in TASK_PLAN if x["split"] == "meta_train"]
    mt_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(2, max(1, int(workers)))) as ex:
        futs = {
            ex.submit(
                _run_outer_episode, archive, ckpts, outer_id="outer_v0", task_key=x["key"],
                task_spec=specs[x["key"]], opposite_spec=specs[x["opposite"]],
                base_metrics=base_results[x["key"]]["metrics"],
                base_trace_view=archive.get_readonly_trace_view("base_v0", specs[x["key"]].task_id),
                base_cert_dict=base_results[x["key"]]["certificate"], verifier=active_v,
                sub_branch_id=f"sub_o0_{x['key']}", split="meta_train", root=root,
                max_calls=max_calls, timeout_sec=timeout_sec, outer_timeout_sec=outer_timeout_sec,
                model=model, reasoning_effort=reasoning_effort, runner_fn=eff_runner, outer_proposer_fn=eff_outer_prop,
            ): x["key"]
            for x in mt_items
        }
        for fut in as_completed(futs):
            mt_results[futs[fut]] = fut.result()

    mt_episodes = [MetaEpisodeRecord.from_dict(mt_results[x["key"]]["episode"]) for x in mt_items]
    mt_trace_views: list[TraceView] = []
    for x in mt_items:
        mt_trace_views.append(archive.get_readonly_trace_view("base_v0", specs[x["key"]].task_id))
        erid = mt_results[x["key"]].get("eval_run_id")
        if erid and (archive.traces_dir / erid / specs[x["key"]].task_id).is_dir():
            mt_trace_views.append(archive.get_readonly_trace_view(erid, specs[x["key"]].task_id))

    # Stage 3: Live 2nd-Order Evolution (outer_v0 -> outer_v1) on Meta-Train ONLY!
    evolver = OuterHarnessEvolver()
    s3_ck = ckpts.get("stage3_outer_evolve")
    if s3_ck is not None and (not s3_ck.get("integrity_passed") or (archive.outer_harnesses_dir / "outer_v1").is_dir()):
        _log("Stage 3: Resumed `outer_v0 -> outer_v1` evolution from checkpoint.")
        s3_info = dict(s3_ck)
    else:
        _log("Stage 3: Evolving `outer_v0 -> outer_v1` from Meta-Train traces ONLY (TCB Anti-Vacuous-VERSE gated)...")
        prop_outer = evolver.evolve_outer(
            archive, "outer_v0", "outer_v1", mt_episodes, proposer_fn=eff_meta_prop,
            codex_model=model, reasoning_effort=reasoning_effort, timeout_sec=outer_timeout_sec,
            max_repairs=1, trace_views=mt_trace_views,
        )
        s3_info = prop_outer.to_dict()
        ckpts.set("stage3_outer_evolve", s3_info)

    # Stage 4: Parallel Held-Out Meta-Val A/B (O_0 vs O_1 on mv_phot & mv_pde)
    mv_items = [x for x in TASK_PLAN if x["split"] == "meta_val"]
    mv_outers = ("outer_v0", "outer_v1") if s3_info.get("integrity_passed") else ("outer_v0",)
    mv_results: dict[str, dict[str, Any]] = {"outer_v0": {}, "outer_v1": {}}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {
            ex.submit(
                _run_outer_episode, archive, ckpts, outer_id=oid, task_key=x["key"],
                task_spec=specs[x["key"]], opposite_spec=specs[x["opposite"]],
                base_metrics=base_results[x["key"]]["metrics"],
                base_trace_view=archive.get_readonly_trace_view("base_v0", specs[x["key"]].task_id),
                base_cert_dict=base_results[x["key"]]["certificate"], verifier=active_v,
                sub_branch_id=f"sub_{oid}_{x['key']}", split="meta_val", root=root,
                max_calls=max_calls, timeout_sec=timeout_sec, outer_timeout_sec=outer_timeout_sec,
                model=model, reasoning_effort=reasoning_effort, runner_fn=eff_runner, outer_proposer_fn=eff_outer_prop,
            ): (oid, x["key"])
            for oid in mv_outers for x in mv_items
        }
        for fut in as_completed(futs):
            oid, k = futs[fut]
            mv_results[oid][k] = fut.result()

    o0_mv_eps = [MetaEpisodeRecord.from_dict(mv_results["outer_v0"][x["key"]]["episode"]) for x in mv_items if x["key"] in mv_results["outer_v0"]]
    o1_mv_eps = [MetaEpisodeRecord.from_dict(mv_results["outer_v1"][x["key"]]["episode"]) for x in mv_items if x["key"] in mv_results["outer_v1"]]
    ratchet_dec, m0_mv, m1_mv = evolver.evaluate_and_adopt_outer(archive, "outer_v0", "outer_v1", o0_mv_eps, o1_mv_eps)

    all_eps = [*mt_episodes, *o0_mv_eps, *o1_mv_eps]
    total_oob = sum(e.oob_count for e in all_eps) + sum(int(v["metrics"]["oob_count"]) for v in base_results.values())
    report: dict[str, Any] = {
        "out_dir": str(root), "archive_root": str(archive.root),
        "config": {"workers": workers, "max_calls": max_calls, "timeout_sec": timeout_sec, "outer_timeout_sec": outer_timeout_sec, "model": model, "reasoning_effort": reasoning_effort, "dry_run": dry_run},
        "tasks": tasks_meta, "signal1_verifier": s1_info,
        "stage1_base_v0": {k: v["metrics"] for k, v in base_results.items()},
        "stage2_meta_train_outer_v0": mt_results,
        "meta_train_metrics_outer_v0": aggregate_outer_meta_metrics(mt_episodes, outer_id="outer_v0").to_dict(),
        "stage3_outer_evolution": s3_info,
        "stage4_meta_val": mv_results,
        "meta_val_metrics": {"outer_v0": m0_mv.to_dict(), "outer_v1": m1_mv.to_dict()},
        "meta_ratchet": ratchet_dec.to_dict(),
        "integrity": {"total_oob": total_oob, "oob_clean": total_oob == 0, "total_wall_sec": round(time.monotonic() - t_all, 2)},
        "lineage": [r.to_dict() for r in archive.load_lineage()],
    }
    (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "summary.md").write_text(_render_summary_md(report), encoding="utf-8")
    _log(f"Complete! Meta-Ratchet adopted={ratchet_dec.adopted} ({ratchet_dec.reason}) | summary: {root / 'summary.md'}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run Milestone 3 2nd-Order Guarded Outer-Harness Evolution (O0 -> O1).")
    ap.add_argument("--out-dir", default="runs/milestone3_meta_evolve")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=10)
    ap.add_argument("--timeout-sec", type=float, default=900.0)
    ap.add_argument("--outer-timeout-sec", type=float, default=600.0)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--compiler-reasoning-effort", default="medium")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_milestone3_meta_evolution(
        out_dir=args.out_dir, workers=args.workers, max_calls=args.max_calls,
        timeout_sec=args.timeout_sec, outer_timeout_sec=args.outer_timeout_sec,
        model=args.model, reasoning_effort=args.reasoning_effort,
        compiler_reasoning_effort=args.compiler_reasoning_effort,
        resume=args.resume, dry_run=args.dry_run,
    )
    print(json.dumps({"ok": True, "out_dir": rep["out_dir"], "meta_ratchet": rep["meta_ratchet"], "meta_val_metrics": rep["meta_val_metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
