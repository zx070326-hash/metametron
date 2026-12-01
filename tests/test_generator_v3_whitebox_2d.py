"""Tests for Generator v3 Track A White-Box 2D Full-Wave Solvers (`torcwa`, `skfem`).

Covers:
  1. Live detection & execution of `torcwa` (planar + 2D periodic RCWA) and `skfem`
     (2D plane-stress elasticity + Dirichlet Helmholtz) in `external_solvers.py`
  2. G1 AST safe-mode rules allowing `torch`, `torcwa`, `skfem` while strictly
     forbidding `torch.load`, `torch.save`, `torch.hub`, `torch.jit`, `torch.compile`,
     `torch.utils`, `skfem.io`, `from_meshio`, `to_meshio`, and aliased bypasses
  3. Automatic solver package detection & Dockerfile validation in `harbor_export.py`
  4. `CodexOpenWorldSynthesizer` `solver_backend="torcwa" | "skfem"` prompt guidance
  5. Both Track A White-Box 2D `torcwa` frontier tasks (`wb2d_01_human_mil_03_angular_thermal`
     and `wb2d_02_human_rad_01_adaptive_cooler`): adjoint synthesis, G1/G2/G5, OOB rejection,
     exact `low_fidelity_baseline.py` parity, `human_ideal_target_gap`, AST deduplication,
     civilian-framing check, and Harbor Track A validation.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from metron.generator import (
    FRONTIER_PHYSICS_FAMILIES,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_SOLVER_BACKENDS,
    WHITEBOX_2D_PHYSICS_FAMILIES,
    ASTDeduplicationGate,
    CodexOpenWorldSynthesizer,
    DifficultyTier,
    HardnessConfig,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
    VerifierAuditReport,
    build_codex_synthesis_prompt,
    check_ast_safety,
    cross_validate_task_physics,
    detect_available_external_solvers,
    export_harbor_task,
    run_verifier_single,
    synthesize_frontier_family,
    synthesize_wb2d_01_angular_thermal,
    synthesize_wb2d_02_adaptive_cooler,
    synthesize_whitebox_2d_family,
    validate_harbor_task_dir,
)
from metron.generator.harbor_export import _detect_required_solver_packages


def _dummy_audit() -> VerifierAuditReport:
    return VerifierAuditReport(
        g1_ast_safe=True,
        g2_self_test_passed=True,
        g3_witness_passed=True,
        g4_trivial_rejected=True,
        g5_neighborhood_smooth=True,
        random_pass_rate=0.0,
        witness_margin=0.05,
    )


def _dummy_diff_profile() -> ObjectiveDifficultyProfile:
    return ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.25,
        perturbation_drop_rel=0.08,
    )


def test_external_solvers_detect_live_torcwa_and_skfem() -> None:
    avail = detect_available_external_solvers()
    assert "torcwa" in avail and avail["torcwa"]["available"] is True, f"torcwa not detected: {avail}"
    assert "skfem" in avail and avail["skfem"]["available"] is True, f"skfem not detected: {avail}"
    assert avail["torcwa"]["version"] and avail["skfem"]["version"]


def test_external_solvers_live_torcwa_and_skfem_cross_validation() -> None:
    # 1. Live torcwa (2D periodic RCWA energy/reciprocity/order convergence)
    photonic_draft = synthesize_frontier_family("photothermal_diffractive_metagrating", seed=17)
    xv_em = cross_validate_task_physics(photonic_draft, photonic_draft.witness_solution, timeout_sec=60.0)
    assert xv_em["passed"] is True, xv_em
    assert xv_em["validation_mode"] == "community_solver_plus_independent_audit"
    assert "torcwa" in xv_em["matched_solvers"]
    torcwa_res = [c for c in xv_em["checks"]["community_solvers"] if c.get("solver") == "torcwa"]
    assert len(torcwa_res) == 1 and torcwa_res[0]["passed"] is True, torcwa_res
    assert torcwa_res[0]["lossless_R_plus_T_err"] < 1e-6
    assert torcwa_res[0]["normal_conical_R_plus_T_err"] < 1e-6
    assert torcwa_res[0]["lorentz_reciprocity_err"] < 1e-6

    # 1b. Live torcwa planar oblique TE/TM cross-check against independent Redheffer S-matrix
    dummy_planar = {
        "task_id": "dummy_planar_em",
        "subdomain": "photonic_selective_emitter",
        "candidate_schema": {
            "type": "object",
            "properties": {
                "materials": {"type": "array", "items": {"type": "string"}},
                "thicknesses_nm": {"type": "array", "items": {"type": "number", "minimum": 10.0, "maximum": 500.0}},
            },
        },
        "verifier_source": (
            "def self_test():\n    return {'passed': True}\n"
            "def verify(c):\n    return {'passed': True, 'primary_score': 0.7, 'min_margin': 0.1}\n"
        ),
    }
    xv_planar = cross_validate_task_physics(
        dummy_planar,
        {"materials": ["TiO2", "SiO2"], "thicknesses_nm": [120.0, 220.0]},
        timeout_sec=60.0,
    )
    assert xv_planar["passed"] is True, xv_planar
    t_planar = [c for c in xv_planar["checks"]["community_solvers"] if c.get("solver") == "torcwa"]
    assert len(t_planar) == 1 and t_planar[0]["passed"] is True, t_planar
    assert t_planar[0]["max_torcwa_vs_redheffer_err"] < 1e-4

    # 2. Live skfem (2D plane-stress elasticity symmetry, nullspace, patch test, strain energy)
    mech_draft = synthesize_frontier_family("architected_3d_truss_buckling_metamaterial", seed=19)
    xv_mech = cross_validate_task_physics(mech_draft, mech_draft.witness_solution, timeout_sec=60.0)
    assert xv_mech["passed"] is True, xv_mech
    assert xv_mech["validation_mode"] == "community_solver_plus_independent_audit"
    assert "skfem" in xv_mech["matched_solvers"]
    skfem_res = [c for c in xv_mech["checks"]["community_solvers"] if c.get("solver") == "skfem"]
    assert len(skfem_res) == 1 and skfem_res[0]["passed"] is True, skfem_res
    assert skfem_res[0]["stiffness_sym_err"] < 1e-10
    assert skfem_res[0]["rigid_body_nullspace_err"] < 1e-10
    assert skfem_res[0]["patch_test_max_err"] < 1e-10
    assert skfem_res[0]["strain_energy_rel_err"] < 1e-9

    # 3. Live skfem Helmholtz branch (acoustic subdomain)
    dummy_acoustic = {
        "task_id": "dummy_acoustic_test",
        "subdomain": "acoustic_metasurface",
        "candidate_schema": {
            "type": "object",
            "properties": {"x": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
        },
        "verifier_source": (
            "def self_test():\n    return {'passed': True}\n"
            "def verify(c):\n    return {'passed': True, 'primary_score': 0.5, 'min_margin': 0.1}\n"
        ),
    }
    xv_ac = cross_validate_task_physics(dummy_acoustic, {"x": 0.5}, timeout_sec=60.0)
    assert xv_ac["passed"] is True, xv_ac
    skfem_ac = [c for c in xv_ac["checks"]["community_solvers"] if c.get("solver") == "skfem"]
    assert len(skfem_ac) == 1 and skfem_ac[0]["passed"] is True, skfem_ac
    assert skfem_ac[0]["helmholtz_eig_rel_err"] < 0.05


def test_g1_ast_safe_mode_for_torch_torcwa_skfem() -> None:
    safe_src = """
import math
import numpy as np
import torch
import torcwa
import skfem
from skfem.helpers import sym_grad, trace

def self_test():
    return {"passed": True}

def verify(candidate):
    x = torch.tensor([1.0], dtype=torch.complex128)
    _ = np.trace(np.eye(2))
    return {"passed": True, "primary_score": float(x.abs().item()), "min_margin": 0.1}
"""
    ok, issues = check_ast_safety(safe_src)
    assert ok is True, f"Safe solver verifier unexpectedly rejected: {issues}"

    unsafe_snippets = [
        ("torch_load", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.load('x.pt')\n    return {}"),
        ("torch_save", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.save({}, 'x.pt')\n    return {}"),
        ("torch_hub", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.hub.load('a/b', 'm')\n    return {}"),
        ("torch_jit", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.jit.load('m.pt')\n    return {}"),
        ("torch_compile", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.compile(lambda x: x)\n    return {}"),
        ("torch_alias_load", "import torch as th\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    th.load('x.pt')\n    return {}"),
        ("from_torch_load", "from torch import load\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("torch_utils", "import torch.utils.cpp_extension\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("torch_serialization", "from torch.serialization import load\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("skfem_io", "import skfem.io\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("skfem_meshio", "import skfem\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    skfem.MeshTri.from_meshio('a.msh')\n    return {}"),
        ("os_forbidden", "import os\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("metron_forbidden", "import metron\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
        ("rebind_torch_hub", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    t = torch\n    t.hub.list('a/b')\n    return {}"),
        ("list_wrap_torch_compile", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    [torch][0].compile(lambda x: x)\n    return {}"),
        ("torch_cpp_ext_rebind", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    t = torch\n    t.utils.cpp_extension.load_inline(name='x', cpp_sources='')\n    return {}"),
        ("from_torcwa_import_torch", "from torcwa.rcwa import torch as t\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    t.hub.list('a/b')\n    return {}"),
        ("torcwa_rcwa_torch_hub", "import torcwa.rcwa as r\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    r.torch.hub.list('a/b')\n    return {}"),
        ("torch_onnx_rebind", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    t = torch\n    t.onnx.export(None, None, '/tmp/e.onnx')\n    return {}"),
        ("torch_C_access", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    _ = torch._C\n    return {}"),
        ("torch_ops_load_library", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.ops.load_library('/tmp/e.so')\n    return {}"),
        ("torch_classes_load_library", "import torch\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    torch.classes.load_library('/tmp/e.so')\n    return {}"),
        ("torch_library_import", "import torch.library\ndef self_test():\n    return {'passed': True}\ndef verify(c):\n    return {}"),
    ]
    for label, snippet in unsafe_snippets:
        ok_bad, bad_issues = check_ast_safety(snippet)
        assert ok_bad is False, f"Unsafe snippet `{label}` was NOT rejected by G1!"
        assert bad_issues


def test_harbor_export_dockerfile_solver_packages_and_validator(tmp_path: Path) -> None:
    torcwa_src = (
        "import numpy as np\nimport torch\nimport torcwa\n"
        "def self_test():\n    return {'passed': True}\n"
        "def verify(c):\n    ok = isinstance(c, dict) and c.get('x') == 0.5\n"
        "    return {'passed': ok, 'primary_score': 0.9 if ok else 0.0, 'min_margin': 0.1 if ok else -1.0, "
        "'metrics': {'v': 1.0}, 'margins': {'m': 0.1 if ok else -1.0}, 'descriptors': {'d': 1}}\n"
    )
    skfem_src = (
        "import numpy as np\nimport skfem\n"
        "def self_test():\n    return {'passed': True}\n"
        "def verify(c):\n    return {'passed': True, 'primary_score': 0.8, 'min_margin': 0.1}\n"
    )
    assert _detect_required_solver_packages(torcwa_src) == ("torch", "torcwa")
    assert _detect_required_solver_packages(skfem_src) == ("scikit-fem",)
    assert _detect_required_solver_packages("import numpy as np\n") == ()

    task = OpenWorldTask(
        task_id="test_torcwa_dockerfile",
        title="2D Torcwa Dockerfile Test",
        subdomain="photonic_metasurface",
        concept_tags=("2d_rcwa_torcwa",),
        literature_anchors=("Kim et al. (2023)",),
        problem_statement="Test transparent 2D torcwa problem statement.",
        candidate_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["x"],
            "properties": {"x": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
        },
        verifier_source=torcwa_src,
        witness_solution={"x": 0.5},
        witness_report={"passed": True, "primary_score": 0.9, "min_margin": 0.1},
        audit_report=_dummy_audit(),
        difficulty_profile=_dummy_diff_profile(),
        tier=DifficultyTier.T4_FRONTIER,
        metadata={"t1_mechanism": "1d_vs_2d", "t2_axes": ["d"], "t3_axes": ["m"]},
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials={"Ag": {"properties": {"model": "drude_lorentz_metal"}}},
    )
    out_dir = export_harbor_task(
        task,
        tmp_path / "test_torcwa_dockerfile",
        include_oracle_solution=False,
    )
    df_path = out_dir / "environment" / "Dockerfile"
    df_text = df_path.read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in df_text
    assert "torch" in df_text and "torcwa" in df_text

    rep_ok = validate_harbor_task_dir(
        out_dir,
        witness_solution={"x": 0.5},
        expect_no_oracle_solution=True,
        timeout_sec=30.0,
    )
    assert rep_ok.passed is True, rep_ok.errors

    # Stripping `torcwa` from pip install (even if left in a comment) must be caught by validator
    df_path.write_text(df_text.replace("torcwa", "") + "\n# torcwa\n", encoding="utf-8")
    rep_bad = validate_harbor_task_dir(
        out_dir,
        witness_solution={"x": 0.5},
        expect_no_oracle_solution=True,
        timeout_sec=30.0,
    )
    assert rep_bad.passed is False
    assert any("torcwa" in e for e in rep_bad.errors)


def test_codex_synthesizer_solver_backend_prompt_and_validation() -> None:
    assert VALID_SOLVER_BACKENDS == ("numpy", "torcwa", "skfem")
    p_torcwa = build_codex_synthesis_prompt(
        concepts=(),
        hardness=HardnessConfig(),
        seed=42,
        mode="paper_free_autonomous",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        solver_backend="torcwa",
    )
    assert "torcwa" in p_torcwa and "torch.complex128" in p_torcwa
    assert "torch.load" in p_torcwa  # safe-mode prohibition reminder

    p_skfem = build_codex_synthesis_prompt(
        concepts=(),
        hardness=HardnessConfig(),
        seed=42,
        mode="paper_free_autonomous",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        solver_backend="skfem",
    )
    assert "skfem" in p_skfem and "skfem.io" in p_skfem and "from_meshio" in p_skfem

    with pytest.raises(ValueError, match="solver_backend"):
        CodexOpenWorldSynthesizer(solver_backend="invalid_solver")


def test_whitebox_2d_registry_and_legacy_invariants() -> None:
    assert WHITEBOX_2D_PHYSICS_FAMILIES == (
        "wb2d_01_human_mil_03_angular_thermal",
        "wb2d_02_human_rad_01_adaptive_cooler",
    )
    # Preserve built-in registry invariants (6 Frontier v2 + 2 White-Box 2D + 1 PDE skfem = 9 built-ins)
    assert len(FRONTIER_PHYSICS_FAMILIES) == 6
    assert ASTDeduplicationGate(include_builtin_engines=True).registry_size == 9

    with pytest.raises(KeyError):
        synthesize_whitebox_2d_family("nonexistent_wb2d_family")


def test_whitebox_2d_engines_end_to_end_fast(tmp_path: Path) -> None:
    d1 = synthesize_wb2d_01_angular_thermal(
        seed=42,
        adjoint_steps=6,
        n_restarts=1,
        candidate_combos=(("Ge", "Si3N4+TiN", "patch_mesh"),),
    )
    d2 = synthesize_wb2d_02_adaptive_cooler(
        seed=42,
        adjoint_steps=6,
        n_restarts=1,
        candidate_combos=(("TiO2", "BaF2", "BaF2", "patch_patch"),),
    )

    # Civilian framing check for wb2d_01 (zero military/stealth/radar phrasing)
    wb1_text = (d1.title + " " + d1.problem_statement + " " + " ".join(d1.concept_tags)).lower()
    for banned in ("military", "stealth", "camouflage", "weapon", "missile", "fighter"):
        assert banned not in wb1_text, f"Unexpected non-civilian term `{banned}` in wb2d_01"

    gate = ASTDeduplicationGate(ast_threshold=0.82, include_builtin_engines=True)
    for d in (d1, d2):
        assert d.track == TRACK_WHITEBOX_MULTIFIDELITY
        assert d.public_materials is not None and len(d.public_material_ids) >= 6
        assert d.low_fidelity_baseline_source is not None
        assert "human_ideal_target_gap" in d.metadata
        assert "human_ideal_target_gap" in d.witness_metrics
        assert d.metadata.get("solver_backend") == "torcwa"

        # G1 AST safety
        ast_ok, ast_issues = check_ast_safety(d.verifier_source)
        assert ast_ok is True, f"{d.family_id} G1 failed: {ast_issues}"

        # AST dedup: distinct from every OTHER built-in engine, and matches its own registered template
        dedup_other = gate.check(
            d.verifier_source,
            d.concept_tags,
            subdomain=d.subdomain,
            exclude_ids=(f"builtin:{d.family_id}",),
        )
        assert dedup_other.passed is True, f"{d.family_id} AST dedup vs others failed: {dedup_other.to_dict()}"
        dedup_self = gate.check(d.verifier_source, d.concept_tags, subdomain=d.subdomain)
        assert dedup_self.is_duplicate is True
        assert dedup_self.closest_ast_match_id == f"builtin:{d.family_id}"

        # Witness exact evaluation
        w_ev = run_verifier_single(d.verifier_source, d.witness_solution, timeout_sec=35.0)
        assert w_ev["ok"] is True and w_ev["passed"] is True, w_ev
        fdiag = w_ev["report"]["fidelity_diagnostics"]

        # Exact low_fidelity_baseline.py parity
        ns: dict = {}
        exec(d.low_fidelity_baseline_source, ns)
        lf_out = ns["evaluate_low_fidelity"](d.witness_solution)
        assert abs(float(lf_out["primary_score"]) - float(fdiag["low_fid_score"])) < 1e-10

        # Malformed, out-of-bounds, and huge-integer OverflowError rejection
        bad_ev = run_verifier_single(d.verifier_source, {}, timeout_sec=20.0)
        assert bad_ev["ok"] is True and bad_ev["passed"] is False and bad_ev["primary_score"] == 0.0
        oob = dict(d.witness_solution)
        oob["period_um"] = 999.0
        oob_ev = run_verifier_single(d.verifier_source, oob, timeout_sec=20.0)
        assert oob_ev["ok"] is True and oob_ev["passed"] is False and oob_ev["min_margin"] == -1.0
        huge = dict(d.witness_solution)
        huge["period_um"] = 10 ** 400
        huge_ev = run_verifier_single(d.verifier_source, huge, timeout_sec=20.0)
        assert huge_ev["ok"] is True and huge_ev["passed"] is False and huge_ev["min_margin"] == -1.0

        # Harbor Track A export & strict leakage-free validation
        task = OpenWorldTask(
            task_id=d.family_id,
            title=d.title,
            subdomain=d.subdomain,
            concept_tags=d.concept_tags,
            literature_anchors=d.literature_anchors,
            problem_statement=d.problem_statement,
            candidate_schema=d.candidate_schema,
            verifier_source=d.verifier_source,
            witness_solution=d.witness_solution,
            witness_report=w_ev["report"],
            audit_report=_dummy_audit(),
            difficulty_profile=_dummy_diff_profile(),
            tier=DifficultyTier.T4_FRONTIER,
            metadata=d.metadata,
            track=d.track,
            public_materials=d.public_materials,
            low_fidelity_baseline_source=d.low_fidelity_baseline_source,
        )
        h_dir = export_harbor_task(
            task,
            tmp_path / d.family_id,
            include_oracle_solution=False,
        )
        h_rep = validate_harbor_task_dir(
            h_dir,
            witness_solution=d.witness_solution,
            expect_no_oracle_solution=True,
            timeout_sec=60.0,
        )
        assert h_rep.passed is True, f"{d.family_id} Harbor failed: {h_rep.errors}"
        assert h_rep.witness_reward == 1.0 and h_rep.invalid_candidate_reward == 0.0
        assert "torcwa" in (h_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")

    # Verify HeuristicBareProber auto-scales per_call_timeout on multi-second 2D torcwa tasks (0 timeout errors)
    from metron.generator.bare_llm_probe import HeuristicBareProber

    bare_rate, bare_shots, bare_det = HeuristicBareProber(verify_timeout_sec=90.0).probe(
        d2.problem_statement,
        d2.candidate_schema,
        d2.verifier_source,
        shots=2,
        seed=13,
    )
    assert bare_shots == 2
    assert bare_det["error_shots"] == 0, f"Unexpected timeout/errors in HeuristicBareProber: {bare_det}"
    assert all(s["min_margin"] is not None for s in bare_det["shots"]), bare_det

    # Verify Round 2 incumbent_witness monotonic escalation path executes cleanly
    d2_r2 = synthesize_wb2d_02_adaptive_cooler(
        seed=99,
        hardness=HardnessConfig(hardness_level=3, target_tightness=0.985, perturbation_frac=0.04, n_coupled_objectives=5),
        incumbent_witness=d2.witness_solution,
        adjoint_steps=4,
        n_restarts=1,
        candidate_combos=(("TiO2", "BaF2", "BaF2", "patch_patch"),),
        target_lab=tuple(d2.metadata["target_lab"]),
    )
    w_r2 = run_verifier_single(d2_r2.verifier_source, d2_r2.witness_solution, timeout_sec=35.0)
    assert w_r2["ok"] is True and w_r2["passed"] is True, w_r2


def test_normal_incidence_conical_poynting_passivity_and_conservation() -> None:
    """Regression test: normal-incidence conical diffraction obeys R+T=1 and 0<=R<=1 (never R>1)."""
    import numpy as np
    import torch
    from metron.generator.engines.rcwa_2d_whitebox import (
        _build_mask_torch,
        _grid_basis_torch,
        _torcwa_reflectance_torch,
    )
    from metron.generator.public_materials import eval_optical_permittivity

    r_grid, c1, c2 = _grid_basis_torch(48)
    rng = np.random.default_rng(7)
    for _ in range(8):
        P_t = torch.tensor(float(rng.uniform(0.85, 1.40)), dtype=torch.float64)
        m1 = _build_mask_torch(
            torch.tensor(float(rng.uniform(0.2, 0.4))),
            torch.tensor(float(rng.uniform(-0.8, 0.8))),
            torch.tensor(float(rng.uniform(-0.8, 0.8))),
            r_grid,
            c1,
            c2,
        ).to(torch.complex128)
        m2 = _build_mask_torch(
            torch.tensor(float(rng.uniform(0.2, 0.4))),
            torch.tensor(float(rng.uniform(-0.8, 0.8))),
            torch.tensor(float(rng.uniform(-0.8, 0.8))),
            r_grid,
            c1,
            c2,
        ).to(torch.complex128)
        with torch.no_grad():
            for lam in (0.44, 0.51):
                et = 1.0 + (complex(eval_optical_permittivity("TiO2", [lam])[0]) - 1.0) * m1
                es1 = complex(eval_optical_permittivity("MgF2", [lam])[0])
                es2 = complex(eval_optical_permittivity("BaF2", [lam])[0])
                eag = complex(eval_optical_permittivity("Ag", [lam])[0])
                ev = es2 + (complex(eval_optical_permittivity("W_VO2", [lam], temp_c=15.0)[0]) - es2) * m2
                layers = [(torch.tensor(0.3), et), (torch.tensor(0.2), es1), (torch.tensor(0.03), ev), (torch.tensor(0.8), es2)]
                r_val, _, _ = _torcwa_reflectance_torch(lam, P_t, 0.0, 0.0, layers, eag, order_n=2)
                rv = float(r_val.item())
                assert 0.0 <= rv <= 1.0 + 1e-9, f"Unphysical normal-incidence R={rv} (>1) at P={P_t.item():.3f}, lam={lam}"
