"""AST Structural & Concept Deduplication Gate (`dedup.py`).

Prevents open-world & autonomous LLM task synthesizers from emitting near-duplicate
verifier clones (including variable-renamed, reformatted, or constant-tweaked copies
of existing built-in engines or previously accepted tasks):
  - `extract_normalized_ast_tokens(source)`: alpha-renamed, docstring-stripped,
    constant-normalized AST token stream preserving algorithmic & mathematical structure.
  - `compute_ast_similarity(source_a, source_b)`: combined normalized AST 4-gram/5-gram
    Dice similarity + structural transition cosine similarity in `[0.0, 1.0]`.
  - `compute_concept_overlap(tags_a, tags_b)`: normalized concept-tag Jaccard overlap.
  - `ASTDeduplicationGate`: registry & gate pre-loaded with all existing built-in
    metamaterial verifier templates and dynamically updated as new tasks are accepted.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

_PRESERVED_SCIENTIFIC_ATTRS: frozenset[str] = frozenset(
    {
        "abs",
        "acos",
        "all",
        "any",
        "arange",
        "arctan2",
        "argmax",
        "argmin",
        "array",
        "asarray",
        "asin",
        "atan",
        "atan2",
        "clip",
        "conj",
        "cos",
        "cosh",
        "cross",
        "det",
        "diag",
        "dot",
        "eig",
        "eigh",
        "eigvals",
        "eigvalsh",
        "exp",
        "eye",
        "fft",
        "imag",
        "inv",
        "isfinite",
        "jv",
        "linalg",
        "linspace",
        "log",
        "log10",
        "matmul",
        "max",
        "mean",
        "min",
        "norm",
        "ones",
        "outer",
        "pi",
        "prod",
        "real",
        "reshape",
        "sin",
        "sinh",
        "solve",
        "sqrt",
        "std",
        "sum",
        "tan",
        "tanh",
        "trace",
        "trapezoid",
        "trapz",
        "where",
        "zeros",
    }
)


def _is_docstring_stmt(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _strip_docstrings(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and _is_docstring_stmt(body[0]):
        return body[1:]
    return body


def extract_normalized_ast_tokens(source: str) -> list[str]:
    """Parse `source` and emit a normalized, alpha-renamed AST structural token stream."""
    if not isinstance(source, str) or not source.strip():
        return []
    # Replace template placeholder tokens if inspecting raw verifier templates
    clean_src = source.replace("__CONFIG_JSON__", "{}")
    try:
        tree = ast.parse(clean_src)
    except SyntaxError:
        # Fallback to coarse lexical tokenization if unparseable
        return [tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", clean_src)]

    tokens: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.Module):
            tokens.append("MOD")
            for stmt in _strip_docstrings(node.body):
                _visit(stmt)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Preserve required top-level entrypoints only as structural anchors
            tag = f"DEF:{node.name}" if node.name in ("verify", "self_test") else "DEF:FN"
            tokens.append(f"{tag}:A{len(node.args.args)}")
            for stmt in _strip_docstrings(node.body):
                _visit(stmt)
            tokens.append("ENDDEF")
            return

        if isinstance(node, ast.ClassDef):
            tokens.append("CLASS")
            for stmt in _strip_docstrings(node.body):
                _visit(stmt)
            tokens.append("ENDCLASS")
            return

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Ignore import ordering/aliases; focus on algorithmic physics body
            return

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                tokens.append("BOOL")
            elif isinstance(node.value, (int, float, complex)):
                tokens.append("NUM")
            elif isinstance(node.value, str):
                tokens.append("STR")
            else:
                tokens.append("NONE")
            return

        if isinstance(node, ast.Name):
            if node.id in _PRESERVED_SCIENTIFIC_ATTRS:
                tokens.append(f"SCI:{node.id}")
            else:
                tokens.append("VAR")
            return

        if isinstance(node, ast.Attribute):
            _visit(node.value)
            if node.attr in _PRESERVED_SCIENTIFIC_ATTRS:
                tokens.append(f"ATTR:{node.attr}")
            else:
                tokens.append("ATTR")
            return

        if isinstance(node, ast.BinOp):
            tokens.append(f"BIN:{type(node.op).__name__}")
            _visit(node.left)
            _visit(node.right)
            return

        if isinstance(node, ast.UnaryOp):
            tokens.append(f"UN:{type(node.op).__name__}")
            _visit(node.operand)
            return

        if isinstance(node, ast.BoolOp):
            tokens.append(f"BOOLOP:{type(node.op).__name__}")
            for val in node.values:
                _visit(val)
            return

        if isinstance(node, ast.Compare):
            ops = ",".join(type(op).__name__ for op in node.ops)
            tokens.append(f"CMP:{ops}")
            _visit(node.left)
            for comp in node.comparators:
                _visit(comp)
            return

        if isinstance(node, ast.Call):
            tokens.append(f"CALL:N{len(node.args)}")
            _visit(node.func)
            for arg in node.args:
                _visit(arg)
            for kw in node.keywords:
                _visit(kw.value)
            return

        if isinstance(node, ast.Assign):
            # Collapse huge constant material table literals at module top-level so they
            # don't dominate algorithmic similarity across distinct solvers using the same catalog!
            if isinstance(node.value, (ast.Dict, ast.List, ast.Tuple)) and _subtree_size(node.value) > 60:
                tokens.append("ASSIGN:DATA_TABLE")
                return
            tokens.append("ASSIGN")
            for t in node.targets:
                _visit(t)
            _visit(node.value)
            return

        if isinstance(node, ast.AnnAssign):
            if node.value is not None and isinstance(node.value, (ast.Dict, ast.List, ast.Tuple)) and _subtree_size(node.value) > 60:
                tokens.append("ASSIGN:DATA_TABLE")
                return
            tokens.append("ASSIGN")
            _visit(node.target)
            if node.value is not None:
                _visit(node.value)
            return

        if isinstance(node, ast.Dict) and _subtree_size(node) > 60:
            tokens.append("DATA_TABLE")
            return

        tokens.append(type(node).__name__.upper())
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return tokens


def _subtree_size(node: ast.AST, limit: int = 65) -> int:
    count = 0
    for _ in ast.walk(node):
        count += 1
        if count > limit:
            return count
    return count


def compute_ast_ngrams(tokens: Sequence[str], n: int = 4) -> Counter[tuple[str, ...]]:
    """Build a multiset Counter of contiguous `n`-grams from normalized AST tokens."""
    if len(tokens) < n:
        return Counter({tuple(tokens): 1}) if tokens else Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _multiset_dice(c1: Counter[Any], c2: Counter[Any]) -> float:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 and n2 == 0:
        return 1.0
    if n1 == 0 or n2 == 0:
        return 0.0
    inter = sum((c1 & c2).values())
    return (2.0 * inter) / float(n1 + n2)


def _counter_cosine(c1: Counter[Any], c2: Counter[Any]) -> float:
    if not c1 or not c2:
        return 0.0
    dot = sum(v * c2.get(k, 0) for k, v in c1.items())
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    if norm1 <= 0.0 or norm2 <= 0.0:
        return 0.0
    return float(dot / (norm1 * norm2))


def compute_ast_similarity(source_a: str, source_b: str) -> float:
    """Compute structural AST similarity in `[0.0, 1.0]` robust to renaming & constant tweaks."""
    tok_a = extract_normalized_ast_tokens(source_a)
    tok_b = extract_normalized_ast_tokens(source_b)
    if not tok_a or not tok_b:
        return 0.0

    g4_a = compute_ast_ngrams(tok_a, n=4)
    g4_b = compute_ast_ngrams(tok_b, n=4)
    g5_a = compute_ast_ngrams(tok_a, n=5)
    g5_b = compute_ast_ngrams(tok_b, n=5)
    g2_a = compute_ast_ngrams(tok_a, n=2)
    g2_b = compute_ast_ngrams(tok_b, n=2)

    s4 = _multiset_dice(g4_a, g4_b)
    s5 = _multiset_dice(g5_a, g5_b)
    s2_cos = _counter_cosine(g2_a, g2_b)

    # Weight higher-order n-grams most strongly to avoid false positives on generic boilerplate
    score = 0.45 * s4 + 0.35 * s5 + 0.20 * s2_cos
    return round(max(0.0, min(1.0, float(score))), 6)


def _normalize_tag_set(tags: Sequence[str], subdomain: str = "") -> set[str]:
    out: set[str] = set()
    items = list(tags) + ([subdomain] if subdomain else [])
    stop = {"metamaterial", "metasurface", "design", "inverse", "coupled", "multi", "high", "low"}
    for raw in items:
        s = str(raw).strip().lower()
        if not s:
            continue
        out.add(s)
        for part in re.split(r"[^a-z0-9]+", s):
            if len(part) >= 3 and part not in stop:
                out.add(part)
    return out


def compute_concept_overlap(
    tags_a: Sequence[str],
    tags_b: Sequence[str],
    *,
    subdomain_a: str = "",
    subdomain_b: str = "",
) -> float:
    """Compute normalized concept-tag Jaccard overlap in `[0.0, 1.0]`."""
    sa = _normalize_tag_set(tags_a, subdomain_a)
    sb = _normalize_tag_set(tags_b, subdomain_b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return round(inter / float(union), 6) if union else 0.0


@dataclass(frozen=True)
class DedupReport:
    """Structured result from `ASTDeduplicationGate.check(...)`."""

    passed: bool
    is_duplicate: bool
    max_ast_similarity: float
    max_concept_overlap: float
    closest_ast_match_id: str | None
    closest_concept_match_id: str | None
    ast_threshold: float
    concept_threshold: float
    top_matches: tuple[dict[str, Any], ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "is_duplicate": self.is_duplicate,
            "max_ast_similarity": round(float(self.max_ast_similarity), 6),
            "max_concept_overlap": round(float(self.max_concept_overlap), 6),
            "closest_ast_match_id": self.closest_ast_match_id,
            "closest_concept_match_id": self.closest_concept_match_id,
            "ast_threshold": round(float(self.ast_threshold), 4),
            "concept_threshold": round(float(self.concept_threshold), 4),
            "top_matches": list(self.top_matches),
            "reason": self.reason,
        }


@dataclass
class _RegisteredEntry:
    entry_id: str
    subdomain: str
    concept_tags: tuple[str, ...]
    tokens: list[str]
    g2: Counter[tuple[str, ...]]
    g4: Counter[tuple[str, ...]]
    g5: Counter[tuple[str, ...]]
    tag_set: set[str]


class ASTDeduplicationGate:
    """Structural AST + concept-tag deduplication gate rejecting near-duplicate task clones."""

    def __init__(
        self,
        *,
        ast_threshold: float = 0.82,
        combined_ast_floor: float = 0.65,
        concept_threshold: float = 0.78,
        include_builtin_engines: bool = True,
    ) -> None:
        self.ast_threshold = float(ast_threshold)
        self.combined_ast_floor = float(combined_ast_floor)
        self.concept_threshold = float(concept_threshold)
        self._entries: dict[str, _RegisteredEntry] = {}
        if include_builtin_engines:
            self.register_builtin_engines()

    @property
    def registry_size(self) -> int:
        return len(self._entries)

    def register(
        self,
        entry_id: str,
        verifier_source: str,
        concept_tags: Sequence[str] = (),
        *,
        subdomain: str = "",
    ) -> None:
        tokens = extract_normalized_ast_tokens(verifier_source)
        self._entries[str(entry_id)] = _RegisteredEntry(
            entry_id=str(entry_id),
            subdomain=str(subdomain),
            concept_tags=tuple(str(t) for t in concept_tags),
            tokens=tokens,
            g2=compute_ast_ngrams(tokens, n=2),
            g4=compute_ast_ngrams(tokens, n=4),
            g5=compute_ast_ngrams(tokens, n=5),
            tag_set=_normalize_tag_set(concept_tags, subdomain),
        )

    def register_builtin_engines(self) -> int:
        """Load all 9 retained built-in verifier templates (6 Frontier v2 + 2 White-Box 2D RCWA + 1 PDE skfem)."""
        added = 0
        # 1. Six Frontier v2 engines + two Track A White-Box 2D RCWA engines + one Track A PDE skfem engine
        try:
            from metron.generator.engines import (
                architected_3d_truss,
                bistable_multimode,
                grazing_flow_acoustic,
                multiband_emc,
                pde_skfem_whitebox,
                photothermal_rcwa,
                rcwa_2d_whitebox,
                viscoelastic_psv,
            )

            builtin_specs = [
                ("builtin:multiband_photonic_thermal_rf_metasurface", multiband_emc, "_VERIFY_TEMPLATE", "multiphysics_photonic_emc", ("fuchs_sondheimer_thin_metal", "multiband_photonic_rf", "radiative_cooling", "structural_color_ciede")),
                ("builtin:photothermal_diffractive_metagrating", photothermal_rcwa, "_VERIFY_TEMPLATE", "photonic_diffractive", ("rcwa_fourier_modal", "photothermal_fixed_point", "debye_waller_roughness", "guided_mode_resonance")),
                ("builtin:viscoelastic_psv_metamaterial", viscoelastic_psv, "_VERIFY_TEMPLATE", "elastodynamic_phononic", ("coupled_psv_elastodynamics", "viscoelastic_bondline_shear_lag", "supercritical_oblique_incidence")),
                ("builtin:architected_3d_truss_buckling_metamaterial", architected_3d_truss, "_VERIFY_TEMPLATE", "mechanical_architected_3d", ("3d_periodic_homogenization", "timoshenko_3d_frame", "multiaxial_buckling_eigenvalue")),
                ("builtin:bistable_multimode_snapthrough_metamaterial", bistable_multimode, "_VERIFY_TEMPLATE", "mechanical_nonlinear", ("corotational_nonlinear_fem", "dual_mode_bifurcation_audit", "bistable_snap_through")),
                ("builtin:grazing_flow_multimode_acoustic_metasurface", grazing_flow_acoustic, "_VERIFY_TEMPLATE", "acoustic_aero_metasurface", ("grazing_flow_aeroacoustics", "multimode_evanescent_coupling", "ventilated_subwavelength_metasurface")),
                ("builtin:wb2d_01_human_mil_03_angular_thermal", rcwa_2d_whitebox, "_WB2D_01_VERIFY_TEMPLATE", "photonic_thermal_2d_rcwa", ("2d_fullwave_rcwa", "torcwa", "thermochromic_vo2", "angular_selective_emissivity")),
                ("builtin:wb2d_02_human_rad_01_adaptive_cooler", rcwa_2d_whitebox, "_WB2D_02_VERIFY_TEMPLATE", "photonic_radiative_2d_rcwa", ("2d_fullwave_rcwa", "torcwa", "w_vo2_thermochromic", "structural_color_radiative_cooling")),
                ("builtin:pde_01_thermal_fluid_heatsink", pde_skfem_whitebox, "_VERIFY_TEMPLATE", "pde_thermal_fluid_heatsink", ("skfem_2d_fem", "darcy_forchheimer_flow", "conjugate_heat_transfer", "microchannel_heatsink_topology")),
            ]
            for eid, mod, attr, sub, tags in builtin_specs:
                src = getattr(mod, attr, None)
                if isinstance(src, str) and src.strip():
                    self.register(eid, src, tags, subdomain=sub)
                    added += 1
        except Exception:
            pass

        return added

    def check(
        self,
        verifier_source: str,
        concept_tags: Sequence[str] = (),
        *,
        subdomain: str = "",
        exclude_ids: Sequence[str] = (),
    ) -> DedupReport:
        """Compare candidate verifier AST & concept tags against all registered entries."""
        tokens = extract_normalized_ast_tokens(verifier_source)
        g2 = compute_ast_ngrams(tokens, n=2)
        g4 = compute_ast_ngrams(tokens, n=4)
        g5 = compute_ast_ngrams(tokens, n=5)
        tag_set = _normalize_tag_set(concept_tags, subdomain)
        excluded = set(exclude_ids)

        matches: list[dict[str, Any]] = []
        max_ast = 0.0
        max_concept = 0.0
        best_ast_id: str | None = None
        best_concept_id: str | None = None

        for eid, entry in self._entries.items():
            if eid in excluded:
                continue
            s4 = _multiset_dice(g4, entry.g4)
            s5 = _multiset_dice(g5, entry.g5)
            s2 = _counter_cosine(g2, entry.g2)
            ast_sim = round(max(0.0, min(1.0, 0.45 * s4 + 0.35 * s5 + 0.20 * s2)), 6)

            if tag_set and entry.tag_set:
                c_ov = round(len(tag_set & entry.tag_set) / float(len(tag_set | entry.tag_set)), 6)
            else:
                c_ov = 0.0

            if ast_sim > max_ast:
                max_ast = ast_sim
                best_ast_id = eid
            if c_ov > max_concept:
                max_concept = c_ov
                best_concept_id = eid

            matches.append(
                {
                    "entry_id": eid,
                    "ast_similarity": ast_sim,
                    "concept_overlap": c_ov,
                }
            )

        matches.sort(key=lambda m: (m["ast_similarity"], m["concept_overlap"]), reverse=True)
        top_k = tuple(matches[:5])

        is_dup = False
        reason = "unique_structural_and_conceptual_task"
        if max_ast >= self.ast_threshold:
            is_dup = True
            reason = (
                f"AST structural clone detected: max_ast_similarity={max_ast:.3f} >= "
                f"{self.ast_threshold:.2f} (closest={best_ast_id})"
            )
        else:
            # Also check combined pair where SAME entry is both structurally close AND concept-overlapping
            for m in matches:
                if (
                    m["ast_similarity"] >= self.combined_ast_floor
                    and m["concept_overlap"] >= self.concept_threshold
                ):
                    is_dup = True
                    reason = (
                        f"Combined AST + concept near-duplicate against `{m['entry_id']}`: "
                        f"ast_sim={m['ast_similarity']:.3f} >= {self.combined_ast_floor:.2f} and "
                        f"concept_overlap={m['concept_overlap']:.3f} >= {self.concept_threshold:.2f}"
                    )
                    break

        return DedupReport(
            passed=not is_dup,
            is_duplicate=is_dup,
            max_ast_similarity=max_ast,
            max_concept_overlap=max_concept,
            closest_ast_match_id=best_ast_id,
            closest_concept_match_id=best_concept_id,
            ast_threshold=self.ast_threshold,
            concept_threshold=self.concept_threshold,
            top_matches=top_k,
            reason=reason,
        )

    def check_and_register(
        self,
        entry_id: str,
        verifier_source: str,
        concept_tags: Sequence[str] = (),
        *,
        subdomain: str = "",
    ) -> DedupReport:
        """Check uniqueness and register `entry_id` iff it passes deduplication."""
        rep = self.check(verifier_source, concept_tags, subdomain=subdomain, exclude_ids=(entry_id,))
        if rep.passed:
            self.register(entry_id, verifier_source, concept_tags, subdomain=subdomain)
        return rep


__all__ = [
    "ASTDeduplicationGate",
    "DedupReport",
    "compute_ast_ngrams",
    "compute_ast_similarity",
    "compute_concept_overlap",
    "extract_normalized_ast_tokens",
]
