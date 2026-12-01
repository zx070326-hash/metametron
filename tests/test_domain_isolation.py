"""Structural AST tests guaranteeing Metron v2 core/RSI domain isolation & zero legacy package leakage."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOMAIN_ISOLATED_DIRS = [
    ROOT / "src" / "metron" / "core",
    ROOT / "src" / "metron" / "verifier",
    ROOT / "src" / "metron" / "actor",
    ROOT / "src" / "metron" / "baselines",
    ROOT / "src" / "metron" / "loop",
]

DELETED_LEGACY_IMPORT_PREFIXES = (
    "metron.domains",
    "metron.outer",
    "metron.mcp",
    "metron.metrology",
    "metron.host",
    "metron.generator.open_world",
)

FORBIDDEN_DOMAIN_TOKENS = (
    "structural_truss",
    "fem_reference",
    "sponge_lattice",
    "truss_3d",
    "scale_rich",
    "difflex",
    "calculix",
    "gdstk",
    "meep",
    "smiles",
    "rdkit",
)


def test_core_and_rsi_modules_have_zero_domain_coupling() -> None:
    violations: list[str] = []
    for directory in DOMAIN_ISOLATED_DIRS:
        pyfiles = sorted(directory.rglob("*.py"))
        assert pyfiles, f"Expected Python modules in {directory}"
        for pyfile in pyfiles:
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(DELETED_LEGACY_IMPORT_PREFIXES):
                            violations.append(f"{pyfile.relative_to(ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(DELETED_LEGACY_IMPORT_PREFIXES):
                        violations.append(f"{pyfile.relative_to(ROOT)}: from {node.module} import ...")
            lower = src.lower()
            for tok in FORBIDDEN_DOMAIN_TOKENS:
                if tok in lower:
                    violations.append(f"{pyfile.relative_to(ROOT)}: contains domain token '{tok}'")
    assert not violations, f"Domain coupling leaked into core/RSI modules: {violations}"


def test_entire_package_has_zero_legacy_imports() -> None:
    violations: list[str] = []
    for pyfile in sorted((ROOT / "src" / "metron").rglob("*.py")):
        tree = ast.parse(pyfile.read_text(encoding="utf-8"), filename=str(pyfile))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(DELETED_LEGACY_IMPORT_PREFIXES):
                        violations.append(f"{pyfile.relative_to(ROOT)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(DELETED_LEGACY_IMPORT_PREFIXES):
                    violations.append(f"{pyfile.relative_to(ROOT)}: from {node.module} import ...")
    assert not violations, f"Legacy package imports remain in src/metron/: {violations}"
