"""Cross-Domain Generator v3 Generalization Test Suite (`test_generator_generalization.py`).

Covers:
  1. Minimal `DomainContext` protocol, registry (`metamaterials`, `pde_topology`),
     and `generic_domain_context` zero-pack open-domain synthesis.
  2. Neutral civilian-scientific framing helpers on `human_mil_01..03` preserving
     raw human specs verbatim while eliminating LLM safety false positives.
  3. `PDE_TOPOLOGY_PACK` engineering alloy/fluid tables (7 handbook materials,
     exact JSON-vs-Python-literal parity, G1 AST safety) and 3 `skfem` GoldenSeeds.
  4. De-hardcoded `CodexTaskAuditor` & `CodexOpenWorldSynthesizer` prompt injection
     and open-domain (`public_constants={}`) task synthesis (mocked CLI).
  5. Live 2D `skfem` Track A White-Box engine (`pde_01_thermal_fluid_heatsink`):
     G1-G5, exact Poiseuille/mass/First-Law conservation, `low_fidelity_baseline.py`
     parity & T1 discrepancy, AST dedup, live `external_solvers` `skfem` cross-validation,
     strict Harbor Track A/B export (`public_materials.json`, `public_constants.json`,
     `scikit-fem` in Dockerfile), and `pipelines/run_generator.py --pack` CLI integration.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tomllib
from typing import Any

import pytest

from metron.generator import (
    ALL_BUILTIN_FAMILIES,
    PDE_SKFEM_PHYSICS_FAMILIES,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    ASTDeduplicationGate,
    CodexOpenWorldSynthesizer,
    DifficultyTier,
    HardnessConfig,
    HeuristicBareProber,
    ObjectiveDifficultyProfile,
    OpenWorldMetamaterialFactory,
    OpenWorldTask,
    apply_civilian_framing,
    audit_verifier_package,
    build_codex_audit_prompt,
    build_codex_synthesis_prompt,
    check_ast_safety,
    cross_validate_task_physics,
    export_harbor_task,
    get_golden_seed_by_id,
    run_verifier_single,
    synthesize_builtin_family,
    synthesize_pde_01_thermal_fluid_heatsink,
    validate_harbor_task_dir,
)
from metron.packs import (
    METAMATERIALS_PACK,
    PDE_PUBLIC_CONSTANTS_CATALOG,
    PDE_TOPOLOGY_GOLDEN_SEEDS,
    PDE_TOPOLOGY_PACK,
    DomainContext,
    export_pde_public_constants_json,
    generic_domain_context,
    get_domain_pack,
    list_domain_packs,
    render_pde_constants_python_literal,
)


def test_domain_context_registry_packs_and_generic_open_domain() -> None:
    packs = list_domain_packs()
    assert packs == ("metamaterials", "pde_topology")
    assert get_domain_pack("metamaterials") is METAMATERIALS_PACK
    assert get_domain_pack("pde_topology") is PDE_TOPOLOGY_PACK
    with pytest.raises(KeyError, match="Unknown domain pack"):
        get_domain_pack("nonexistent_domain_pack")

    # Metamaterials pack wraps all 8 flagship engines + 12 golden seeds + public materials
    assert METAMATERIALS_PACK.domain_id == "metamaterials"
    assert len(METAMATERIALS_PACK.engine_ids) == 8
    assert len(METAMATERIALS_PACK.seeds) == 12
    assert "materials" in METAMATERIALS_PACK.public_constants

    # PDE Topology pack exposes all 7 engineering solids/fluids + 3 skfem seeds + 1 live skfem engine
    assert PDE_TOPOLOGY_PACK.domain_id == "pde_topology"
    assert PDE_TOPOLOGY_PACK.engine_ids == ("pde_01_thermal_fluid_heatsink",)
    assert len(PDE_TOPOLOGY_PACK.seeds) == 3
    assert set(gs.seed_id for gs in PDE_TOPOLOGY_GOLDEN_SEEDS) == {
        "pde_thermal_fluid_heatsink",
        "pde_compliant_buckling_topology",
        "pde_acoustic_helmholtz_cavity",
    }
    expected_pde_mats = {
        "AlSi10Mg",
        "Cu_OFHC",
        "Ti6Al4V",
        "SiC_Ceramic",
        "Water_300K",
        "Air_300K",
        "Dielectric_Coolant",
    }
    assert set(PDE_PUBLIC_CONSTANTS_CATALOG.keys()) == expected_pde_mats
    for mid, rec in PDE_PUBLIC_CONSTANTS_CATALOG.items():
        assert rec["citation"].strip(), f"PDE material {mid} missing citation"

    # Bit-for-bit JSON vs pure-Python literal parity + G1 AST safety
    js_pde = export_pde_public_constants_json()
    py_lit = render_pde_constants_python_literal(var_name="PUBLIC_MATERIALS")
    safe, issues = check_ast_safety(
        py_lit
        + "\ndef self_test():\n    return {'passed': True}\n"
        + "def verify(c):\n    return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n"
    )
    assert safe is True, issues
    ns: dict[str, Any] = {}
    exec(compile(py_lit, "pde_const.py", "exec"), ns)
    assert ns["PUBLIC_MATERIALS"] == js_pde["materials"]

    # Zero-pack arbitrary open domain via generic_domain_context
    open_ctx = generic_domain_context(
        "solid_state_battery_electrochemistry",
        description="Coupled Butler-Volmer / Newman porous electrode Li-ion intercalation and dendrite suppression.",
    )
    assert isinstance(open_ctx, DomainContext)
    assert open_ctx.domain_id == "solid_state_battery_electrochemistry"
    assert open_ctx.public_constants == {}
    assert open_ctx.seeds == ()
    assert open_ctx.engine_ids == ()
    assert "solid state battery" in open_ctx.auditor_role.lower()
    assert "Butler-Volmer" in open_ctx.governing_physics_hint
    assert "metamaterial" not in open_ctx.auditor_role.lower()


def test_civilian_framing_helpers_preserve_raw_specs_and_neutralize_llm_prompts() -> None:
    banned_tokens = ("military", "camouflage", "stealth", "radar")
    for sid in ("human_mil_01", "human_mil_02", "human_mil_03"):
        raw = get_golden_seed_by_id(sid)
        assert raw is not None
        # Raw fields remain preserved verbatim!
        assert "Camouflage" in raw.title
        assert raw.civilian_framing

        civ = apply_civilian_framing(raw)
        assert civ.seed_id == raw.seed_id
        assert civ.recommended_public_materials == raw.recommended_public_materials
        civ_blob = json.dumps(civ.to_dict()).lower()
        for tok in banned_tokens:
            assert tok not in civ_blob, f"Civilian framing for {sid} still contains `{tok}`"

        # Exact physical numbers preserved
        if sid in ("human_mil_01", "human_mil_02"):
            assert civ.human_ideal_spec["laser_wavelengths_um"] == [1.06, 10.6]
            assert civ.human_ideal_spec["microwave_emc_band_ghz"] == [2.0, 18.0]
        else:
            assert civ.human_ideal_spec["ht_zenith_angle_deg"] == [-20.0, 20.0]
            assert civ.human_ideal_spec["ht_oblique_emissivity_max"] == 0.50

        # Synthesis prompt automatically applies civilian framing (zero military/camouflage/stealth/radar!)
        prompt = build_codex_synthesis_prompt(
            (),
            HardnessConfig(),
            seed=42,
            mode="seed_grounded",
            golden_seed=raw,
        )
        prompt_low = prompt.lower()
        for tok in banned_tokens:
            assert tok not in prompt_low, f"Synthesis prompt for {sid} leaked `{tok}`"


def test_dehardcoded_auditor_and_open_domain_synthesizer_prompts_and_mock_cli(tmp_path: Path) -> None:
    open_ctx = generic_domain_context(
        "catalytic_microreactor_kinetics",
        description="Non-isothermal fixed-bed packed microreactor ODE/PDE with Arrhenius selectivity trade-off.",
    )
    schema = {
        "type": "object",
        "required": ["x", "y"],
        "properties": {
            "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    verifier_src = (
        "import math\n"
        "PUBLIC_CONSTANTS = {'E_a_J_mol': 65000.0, 'R_gas': 8.314462618}\n"
        "def self_test():\n"
        "    return {'passed': abs(PUBLIC_CONSTANTS['R_gas'] - 8.314462618) < 1e-12}\n"
        "def verify(c):\n"
        "    if not isinstance(c, dict):\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['bad']}\n"
        "    try:\n"
        "        x, y = float(c['x']), float(c['y'])\n"
        "    except Exception:\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['bad']}\n"
        "    if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['oob']}\n"
        "    d2 = (x - 0.68)**2 + (y - 0.31)**2\n"
        "    m1 = (0.04**2 - d2) / (0.04**2)\n"
        "    m2 = x - 0.55\n"
        "    m3 = 0.45 - y\n"
        "    m4 = 1.10 - (x + y)\n"
        "    margins = {'selectivity': float(m1), 'conversion': float(m2), 'hot_spot': float(m3), 'dp': float(m4)}\n"
        "    mm = min(margins.values())\n"
        "    sc = float(1.0 - math.sqrt(d2))\n"
        "    return {'passed': bool(mm >= 0.0), 'primary_score': sc, 'min_margin': float(mm), 'margins': margins, 'metrics': {'selectivity': float(max(0.0, 0.95 - d2))}, 'descriptors': {'bed_len': 0.05, 'cat_mass': 1.2, 'dp_bar': 0.4}, 'fidelity_diagnostics': {'mechanism': 'isothermal_vs_nonisothermal', 'low_fid_score': float(sc + 0.18), 'high_fid_score': sc, 'rel_discrepancy': 0.18, 'low_fid_would_pass': True, 'high_fid_passed': bool(mm >= 0.0)}, 'reasons': [] if mm >= 0.0 else ['fail']}\n"
    )
    low_fid_src = (
        "import math\n"
        "PUBLIC_CONSTANTS = {'E_a_J_mol': 65000.0, 'R_gas': 8.314462618}\n"
        "def evaluate_low_fidelity(c):\n"
        "    return {'primary_score': float(1.18 - math.hypot(float(c['x']) - 0.68, float(c['y']) - 0.31))}\n"
    )

    # 1. Audit prompt injects custom DomainContext role (NOT metamaterials!)
    ap_open = build_codex_audit_prompt(
        title="Non-Isothermal Catalytic Microreactor",
        subdomain="catalytic_microreactor",
        problem_statement="Optimize microreactor x and y.",
        candidate_schema=schema,
        verifier_source=verifier_src,
        witness_report={"passed": True, "primary_score": 1.0, "min_margin": 0.1},
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials={"domain_id": open_ctx.domain_id, "constants": {"E_a_J_mol": 65000.0}},
        low_fidelity_baseline_source=low_fid_src,
        domain_context=open_ctx,
    )
    assert open_ctx.auditor_role in ap_open
    assert "Arrhenius selectivity" in ap_open
    assert "metamaterials physicist" not in ap_open.lower()

    # Default domain_context=None stays 100% backward-compatible!
    ap_default = build_codex_audit_prompt(
        title="Optical Stack",
        subdomain="optics",
        problem_statement="Optimize optical stack.",
        candidate_schema=schema,
        verifier_source=verifier_src,
        witness_report={"passed": True},
        track=TRACK_BLACKBOX_DISCOVERY,
    )
    assert "senior computational metamaterials physicist" in ap_default

    # 2. Zero-pack open-domain synthesis prompt & mocked synthesizer
    sp_open = build_codex_synthesis_prompt(
        (),
        HardnessConfig(),
        seed=42,
        mode="paper_free_autonomous",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        domain_context=open_ctx,
    )
    assert "Pure open domain" in sp_open
    assert "catalytic_microreactor_kinetics" in sp_open
    assert "Arrhenius selectivity" in sp_open
    assert "metamaterial inverse-design" not in sp_open.lower()

    payload = json.dumps(
        {
            "family_id": "open_catalytic_microreactor_01",
            "subdomain": "catalytic_microreactor",
            "title": "Non-Isothermal Catalytic Microreactor Selectivity Optimization",
            "concept_tags": ["catalytic_microreactor", "arrhenius_kinetics"],
            "literature_anchors": ["Fogler, Elements of Chemical Reaction Engineering (2016)"],
            "public_material_ids": [],
            "public_constants": {"E_a_J_mol": 65000.0, "R_gas": 8.314462618},
            "problem_statement": "Optimize microreactor x and y using PUBLIC_CONSTANTS.",
            "candidate_schema": schema,
            "verifier_source": verifier_src,
            "low_fidelity_baseline_source": low_fid_src,
            "witness_solution": {"x": 0.68, "y": 0.31},
            "witness_metrics": {"selectivity": 0.95},
        }
    )
    mock_cmd = [sys.executable, "-c", f"import sys; _ = sys.stdin.read(); print({payload!r})"]
    synth = CodexOpenWorldSynthesizer(
        model="mock-gpt-6.2-sol",
        mode="paper_free_autonomous",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        domain_context=open_ctx,
        verify_gates=True,
        command_template=mock_cmd,
    )
    draft = synth.synthesize_paper_free(seed=42)
    assert draft.metadata["domain_id"] == "catalytic_microreactor_kinetics"
    assert draft.public_materials is not None
    assert draft.public_materials["E_a_J_mol"] == 65000.0
    assert "Ag" not in draft.public_materials.get("materials", {})

    # Harbor export of open-domain task writes both public_materials.json and public_constants.json
    audit = audit_verifier_package(draft.verifier_source, draft.candidate_schema, draft.witness_solution, random_samples=24, seed=7)
    wrep = run_verifier_single(draft.verifier_source, draft.witness_solution)["report"]
    open_task = OpenWorldTask(
        task_id="open_cat_01",
        title=draft.title,
        subdomain=draft.subdomain,
        concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors,
        problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema,
        verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution,
        witness_report=wrep,
        audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 4, 0.0, 0.3, 0.05),
        tier=DifficultyTier.T4_FRONTIER,
        metadata=draft.metadata,
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=draft.public_materials,
        low_fidelity_baseline_source=draft.low_fidelity_baseline_source,
    )
    hdir = export_harbor_task(open_task, tmp_path / "open_harbor")
    assert (hdir / "environment" / "public_constants.json").is_file()
    assert (hdir / "environment" / "public_materials.json").is_file()
    hval = validate_harbor_task_dir(hdir, witness_solution=open_task.witness_solution, expect_no_oracle_solution=True)
    assert hval.passed is True, hval.errors


def test_pde_skfem_heatsink_live_fem_harbor_xval_dedup_and_cli(tmp_path: Path) -> None:
    assert PDE_SKFEM_PHYSICS_FAMILIES == ("pde_01_thermal_fluid_heatsink",)
    assert "pde_01_thermal_fluid_heatsink" in ALL_BUILTIN_FAMILIES

    # Fast deterministic synthesis for test speed (same exact skfem PDE solver!)
    draft = synthesize_pde_01_thermal_fluid_heatsink(
        seed=42,
        n_random_init=4,
        powell_maxfev=25,
    )
    assert draft.track == TRACK_WHITEBOX_MULTIFIDELITY
    assert draft.metadata["domain_id"] == "pde_topology"
    assert draft.metadata["solver_backend"] == "skfem"
    assert draft.public_materials is not None
    assert "AlSi10Mg" in draft.public_materials["materials"]
    assert "Water_300K" in draft.public_materials["materials"]
    assert draft.low_fidelity_baseline_source is not None

    # 1. Full G1-G5 audit (AST safety, Poiseuille/Darcy/First-Law self_test, witness, 0% trivial/random, smooth G5)
    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=32,
        seed=42,
        timeout_sec=60.0,
    )
    assert audit.passed is True, f"pde_01 G1-G5 failed: {audit.reasons}"
    assert audit.random_pass_rate == 0.0
    assert audit.self_test_details["poiseuille_analytical_rel_err"] < 1e-10
    assert audit.self_test_details["darcy_mass_conservation_rel_err"] < 1e-10
    assert audit.self_test_details["first_law_energy_balance_rel_err"] < 1e-10

    # 2. Exact low_fidelity_baseline.py parity & genuine T1 physical discrepancy
    w_ev = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=30.0)
    assert w_ev["ok"] is True and w_ev["passed"] is True
    w_rep = w_ev["report"]
    fdiag = w_rep["fidelity_diagnostics"]
    assert fdiag["rel_discrepancy"] >= 0.30
    ns_lf: dict[str, Any] = {}
    exec(compile(draft.low_fidelity_baseline_source, "low_fidelity_baseline.py", "exec"), ns_lf)
    lf_out = ns_lf["evaluate_low_fidelity"](draft.witness_solution)
    assert abs(float(lf_out["primary_score"]) - float(fdiag["low_fid_score"])) < 1e-10

    # 3. Malformed, OOB, and huge-integer rejection
    for bad in ({}, {"solid_material": "Cu_OFHC"}, {**draft.witness_solution, "inlet_dp_kpa": 999.0}, {**draft.witness_solution, "inlet_dp_kpa": 10**400}):
        ev_b = run_verifier_single(draft.verifier_source, bad, timeout_sec=20.0)
        assert ev_b["ok"] is True and ev_b["passed"] is False and ev_b["min_margin"] == -1.0

    # 4. AST dedup: distinct from all 8 metamaterials built-in engines, matches its own builtin template
    gate = ASTDeduplicationGate(ast_threshold=0.82, include_builtin_engines=True)
    assert gate.registry_size == 9
    rep_other = gate.check(
        draft.verifier_source,
        draft.concept_tags,
        subdomain=draft.subdomain,
        exclude_ids=("builtin:pde_01_thermal_fluid_heatsink",),
    )
    assert rep_other.passed is True, rep_other.to_dict()
    rep_self = gate.check(draft.verifier_source, draft.concept_tags, subdomain=draft.subdomain)
    assert rep_self.is_duplicate is True
    assert rep_self.closest_ast_match_id == "builtin:pde_01_thermal_fluid_heatsink"

    # 5. Live external_solvers cross-validation: matches live skfem (NOT torcwa!) and passes Darcy/energy patch tests
    xval = cross_validate_task_physics(draft, draft.witness_solution, timeout_sec=60.0)
    assert xval["passed"] is True, xval
    assert "skfem" in xval["matched_solvers"]
    assert "torcwa" not in xval["matched_solvers"]
    sk_res = [c for c in xval["checks"]["community_solvers"] if c.get("solver") == "skfem"]
    assert len(sk_res) == 1 and sk_res[0]["passed"] is True
    assert sk_res[0]["darcy_linear_patch_rel_err"] < 1e-10
    assert sk_res[0]["darcy_flux_conservation_rel_err"] < 1e-10
    assert sk_res[0]["conjugate_energy_balance_rel_err"] < 1e-10
    assert sk_res[0]["verifier_uses_skfem"] is True

    # 6. Harbor Track A export + validation (`scikit-fem` in Dockerfile, public_constants.json & public_materials.json!)
    task = OpenWorldTask(
        task_id=draft.family_id,
        title=draft.title,
        subdomain=draft.subdomain,
        concept_tags=draft.concept_tags,
        literature_anchors=draft.literature_anchors,
        problem_statement=draft.problem_statement,
        candidate_schema=draft.candidate_schema,
        verifier_source=draft.verifier_source,
        witness_solution=draft.witness_solution,
        witness_report=w_rep,
        audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 4, 0.0, 0.35, 0.05),
        tier=DifficultyTier.T4_FRONTIER,
        metadata=draft.metadata,
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=draft.public_materials,
        low_fidelity_baseline_source=draft.low_fidelity_baseline_source,
    )
    hdir_a = export_harbor_task(task, tmp_path / "harbor_pde_a")
    df_text = (hdir_a / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "scikit-fem" in df_text
    assert "COPY public_materials.json /app/public_materials.json" in df_text
    assert "COPY public_constants.json /app/public_constants.json" in df_text
    assert "COPY low_fidelity_baseline.py /app/low_fidelity_baseline.py" in df_text
    toml_meta = tomllib.loads((hdir_a / "task.toml").read_text(encoding="utf-8"))["metadata"]
    assert toml_meta["category"] == "pde-topology-inverse-design"
    val_a = validate_harbor_task_dir(hdir_a, witness_solution=task.witness_solution, expect_no_oracle_solution=True)
    assert val_a.passed is True, val_a.errors
    assert val_a.witness_reward == 1.0 and val_a.invalid_candidate_reward == 0.0

    # Track B re-export strips public_constants.json, public_materials.json, low_fidelity_baseline.py cleanly
    hdir_b = export_harbor_task(task, tmp_path / "harbor_pde_b", track_override=TRACK_BLACKBOX_DISCOVERY)
    assert not (hdir_b / "environment" / "public_constants.json").exists()
    assert not (hdir_b / "environment" / "public_materials.json").exists()
    assert not (hdir_b / "environment" / "low_fidelity_baseline.py").exists()

    # 7. Factory with PDE_TOPOLOGY_PACK & pipelines/run_generator.py CLI flags
    factory = OpenWorldMetamaterialFactory(
        domain_context=PDE_TOPOLOGY_PACK,
        bare_probe=HeuristicBareProber(),
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        max_rounds=0,
        bare_shots=2,
        audit_random_samples=16,
        local_opt_budget=8,
        blackbox_budget_full=10,
        timeout_sec=45.0,
    )
    assert factory._default_families() == ["pde_01_thermal_fluid_heatsink"]
    # Verify synthesize_builtin_family dispatch works cleanly
    d_fast = synthesize_builtin_family("pde_01_thermal_fluid_heatsink", seed=7)
    assert d_fast.family_id == "pde_01_thermal_fluid_heatsink"

    # Verify pipelines/run_generator.py CLI parser exposes --pack and --domain
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_generator_mod",
        Path(__file__).resolve().parents[1] / "pipelines" / "run_generator.py",
    )
    assert spec is not None and spec.loader is not None
    rg_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg_mod)
    parsed_pde = rg_mod.build_parser().parse_args(["--pack", "pde_topology", "--mode", "engines", "--export-harbor"])
    assert parsed_pde.pack == "pde_topology"
    parsed_open = rg_mod.build_parser().parse_args(["--pack", "open", "--domain", "photovoltaic_perovskite"])
    assert parsed_open.pack == "open" and parsed_open.domain == "photovoltaic_perovskite"
    ctx_open = rg_mod._resolve_domain_context(pack="open", domain="photovoltaic_perovskite")
    assert ctx_open.domain_id == "photovoltaic_perovskite"
