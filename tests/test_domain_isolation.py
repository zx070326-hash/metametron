"""Structural AST test guaranteeing Layer 1 Core, MCP, and Layer 2 Outer have ZERO domain coupling."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE_DIRS = [
    ROOT / "src" / "metron" / "core",
    ROOT / "src" / "metron" / "mcp",
    ROOT / "src" / "metron" / "outer",
]

FORBIDDEN_IMPORT_PREFIXES = ("metron.domains",)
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


def test_core_and_mcp_never_import_domains() -> None:
    violations: list[str] = []
    for directory in CORE_DIRS:
        pyfiles = sorted(directory.rglob("*.py"))
        assert pyfiles, f"Expected Python modules in {directory}"
        for pyfile in pyfiles:
            src = pyfile.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(FORBIDDEN_IMPORT_PREFIXES):
                            violations.append(f"{pyfile.relative_to(ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(FORBIDDEN_IMPORT_PREFIXES):
                        violations.append(
                            f"{pyfile.relative_to(ROOT)}: from {node.module} import ..."
                        )
            lower = src.lower()
            for tok in FORBIDDEN_DOMAIN_TOKENS:
                if tok in lower:
                    violations.append(f"{pyfile.relative_to(ROOT)}: contains domain token '{tok}'")
    assert not violations, f"Domain coupling leaked into Core/MCP/Outer: {violations}"
