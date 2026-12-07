"""Suite 1: Hard Asymmetric Pack Isolation, Progressive Disclosure & Line-Budget Invariants."""

from __future__ import annotations

import ast
from pathlib import Path

from metron.actor.inner_harness import init_base_inner_harness, load_inner_harness_instance
from metron.core.harbor import HarborTaskSpec
from metron.kernel.archive import MetronArchive
from metron.packs import discover_packs, load_public_pack

ROOT = Path(__file__).resolve().parent.parent

SOLVER_SIDE_DIRS = [
    ROOT / "src" / "metron" / "core",
    ROOT / "src" / "metron" / "kernel",
    ROOT / "src" / "metron" / "verifier",
    ROOT / "src" / "metron" / "actor",
    ROOT / "src" / "metron" / "evolution",
    ROOT / "src" / "metron" / "baselines",
    ROOT / "src" / "metron" / "loop",
]

FORBIDDEN_DELETED_OR_PRIVATE_MODULES = (
    "metron.actor.harness",
    "metron.actor.runtime",
    "metron.actor.evolver",
    "metron.actor.recertify",
    "metron.actor.protocol",
    "metron.actor.workspace_harness",
    "metron.loop.benchmark_protocol",
    "metron.loop.harbor_rsi",
    "metron.baselines.harbor_wrappers",
    "metron.baselines.common",
    "metron.baselines.families",
    "metron.baselines.memory_baseline",
    "metron.baselines.skill_baseline",
    "metron.baselines.tool_baseline",
    "metron.baselines.decomp_baseline",
    "metron.baselines.orchestrate_baseline",
    "metron.packs.base",
    "metron.packs.metamaterials",
    "metron.packs.pde_topology",
    "metron.generator.golden_seeds",
    "metron.generator.public_materials",
    "metron.domains",
    "metron.outer",
)

FORBIDDEN_SOLVER_IMPORT_NAMES = {
    "load_generator_pack",
    "generic_generator_pack",
    "GeneratorDomainPack",
    "ALL_GOLDEN_SEEDS",
    "HUMAN_SCIENTIST_GOLDEN_SEEDS",
}


def test_hard_asymmetric_isolation_ast_audit() -> None:
    """AST-scan all solver/RSI packages: ZERO imports of `private/`, `load_generator_pack`, or deleted legacy modules."""
    violations: list[str] = []
    for directory in SOLVER_SIDE_DIRS:
        pyfiles = sorted(directory.rglob("*.py"))
        assert pyfiles, f"Expected Python files in {directory}"
        for pyfile in pyfiles:
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(FORBIDDEN_DELETED_OR_PRIVATE_MODULES) or alias.name.startswith("metron.generator"):
                            violations.append(f"{pyfile.relative_to(ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod.startswith(FORBIDDEN_DELETED_OR_PRIVATE_MODULES) or mod.startswith("metron.generator"):
                        violations.append(f"{pyfile.relative_to(ROOT)}: from {mod} import ...")
                    for alias in node.names:
                        if alias.name in FORBIDDEN_SOLVER_IMPORT_NAMES:
                            violations.append(f"{pyfile.relative_to(ROOT)}: imported forbidden symbol {alias.name}")
            if "packs/" in src and "private" in src:
                violations.append(f"{pyfile.relative_to(ROOT)}: references packs/*/private")
    assert not violations, f"Asymmetric isolation violations detected: {violations}"


def test_entire_repo_has_zero_deleted_legacy_module_imports() -> None:
    """Confirm no remaining source/pipeline file imports deleted legacy modules."""
    violations: list[str] = []
    for base in (ROOT / "src" / "metron", ROOT / "pipelines"):
        for pyfile in sorted(base.rglob("*.py")):
            tree = ast.parse(pyfile.read_text(encoding="utf-8"), filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(FORBIDDEN_DELETED_OR_PRIVATE_MODULES):
                            violations.append(f"{pyfile.relative_to(ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(FORBIDDEN_DELETED_OR_PRIVATE_MODULES):
                        violations.append(f"{pyfile.relative_to(ROOT)}: from {node.module} import ...")
    assert not violations, f"Deleted legacy imports remain: {violations}"


def test_progressive_disclosure_tiers_and_public_pack_asymmetry(tmp_path: Path) -> None:
    """Verify Tier 1 discovery, Tier 2/3 public view (zero private refs), and safe mounting."""
    discovered = discover_packs()
    ids = [m.domain_id for m in discovered]
    assert ids == ["acoustics", "metamaterials", "pde_topology"]  # v4.4 adds the second planar-wave domain
    for meta in discovered:
        assert meta.name and meta.summary
        assert len(meta.summary) < 350  # Tier 1 compact frontmatter budget

    for dom_id in ids:
        pub = load_public_pack(dom_id)
        assert not hasattr(pub, "seeds")
        assert not hasattr(pub, "rubric_md")
        assert not hasattr(pub, "private_dir")
        assert pub.public_dir is not None and pub.public_dir.name == "public"
        assert pub.asset_files and pub.script_files
        mounted = pub.mount_into(tmp_path / f"mount_{dom_id}")
        assert "PACK.md" in mounted
        assert all("private" not in rel and "seeds.yaml" not in rel and "rubric.md" not in rel for rel in mounted)


def test_base_inner_harness_progressive_disclosure_prompt_budget(tmp_path: Path) -> None:
    """Verify `BaseInnerHarness.build_prompt()` keeps thin_mem <= 1200 and NEVER dumps assets/*.json into prompt."""
    arch = MetronArchive(tmp_path / "archive")
    base_dir = init_base_inner_harness(arch, aligned_verifier_digest="ver:test")
    (base_dir / "thin_mem.md").write_text("X" * 2000, encoding="utf-8")

    # Stage a Track A task with public metamaterials domain_pack mounted
    tdir = tmp_path / "task_a"
    env_dir = tdir / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "candidate_schema.json").write_text('{"type": "object", "properties": {"x": {"type": "number"}}}\n', encoding="utf-8")
    pub = load_public_pack("metamaterials")
    pub.mount_into(env_dir / "domain_pack")
    (env_dir / "public_materials.json").write_text((pub.assets_dir / "materials.json").read_text(encoding="utf-8"), encoding="utf-8")
    ver_py = tdir / "tests" / "verify_candidate.py"
    ver_py.parent.mkdir(parents=True)
    ver_py.write_text("def verify(c): return {'passed': False}\n", encoding="utf-8")

    spec = HarborTaskSpec(
        task_dir=tdir, task_id="t_pd", domain_id="multiphysics_photonic_emc",
        track="whitebox_multifidelity", difficulty_tier="T4_FRONTIER",
        instruction_md="# Test Task\nDesign an optical stack.\n",
        candidate_schema={"type": "object", "properties": {"x": {"type": "number"}}},
        environment_dir=env_dir, verify_script=ver_py, test_sh=None,
        low_fidelity_script=None, public_materials_path=env_dir / "public_materials.json",
        domain_pack_dir=env_dir / "domain_pack",
    )
    inst = load_inner_harness_instance(arch, "base_v0")
    work = tmp_path / "work"
    mf = inst.prepare_workspace(spec, work)
    assert "domain_pack/PACK.md" in mf["domain_pack"]
    assert "domain_pack/assets/materials.json" in mf["domain_pack"]
    assert len(inst.read_thin_mem()) == 1200  # Strictly bounded RAM core memory

    prompt = inst.build_prompt(spec, work, max_calls=10, manifest=mf)
    assert "domain_pack/PACK.md" in prompt
    assert "Johnson & Christy" not in prompt  # Tier 3 materials.json NEVER dumped into prompt!
    assert "lorentz_oscillators" not in prompt
    assert len(prompt) < 6000


def test_architectural_line_budgets() -> None:
    """Enforce hard first-principles LOC limits on loader, RSI loop, and CLI."""
    loader_lines = len((ROOT / "src" / "metron" / "packs" / "loader.py").read_text(encoding="utf-8").splitlines())
    loop_lines = len((ROOT / "src" / "metron" / "loop" / "rsi_loop.py").read_text(encoding="utf-8").splitlines())
    cli_lines = len((ROOT / "src" / "metron" / "cli.py").read_text(encoding="utf-8").splitlines())
    assert loader_lines <= 180, f"packs/loader.py exceeded 180 lines: {loader_lines}"
    assert loop_lines <= 250, f"loop/rsi_loop.py exceeded 250 lines: {loop_lines}"
    assert cli_lines <= 280, f"cli.py exceeded 280 lines: {cli_lines}"
