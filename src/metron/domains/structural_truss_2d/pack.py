"""StructuralTruss2DPack: First pluggable DomainPack implementing the 5-method Core SPI.

Provides:
1. Canonicalizer & EXACT Hard Feasibility Checker (connectivity, mechanism/SPD, volume, min area)
2. Independent Tier 0 Axiom Suite (exact 2-bar analytical solution, scale invariance, rotation
   invariance, load-scaling linearity, and finite-difference adjoint gradient check)
3. Frozen Reference FEM Oracle (2D Direct Stiffness Method)
4. Deterministic Perturbation Operator (area thinning, nodal imperfections, load angle tilt)
5. Domain Skills directory
"""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from metron.core.digest import content_digest
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.domains.structural_truss_2d.fem_reference import solve_truss_2d

# Domain-specific fault extensions (registered in Zone C)
STRUCT_F01_DISCONNECTED_OR_MECHANISM = "STRUCT_F01_DISCONNECTED_OR_MECHANISM"
STRUCT_F03_EQUILIBRIUM_OR_SPD_FAIL = "STRUCT_F03_EQUILIBRIUM_OR_SPD_FAIL"


def _is_connected_to_supports(payload: dict[str, Any]) -> bool:
    nodes = payload["nodes"]
    bars = payload["bars"]
    n_nodes = len(nodes)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, j in bars:
        adj[i].append(j)
        adj[j].append(i)

    supported_nodes = {int(d) // 2 for d in payload["fixed_dofs"]}
    if not supported_nodes:
        return False

    visited: set[int] = set(supported_nodes)
    q: deque[int] = deque(supported_nodes)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)

    # Every node referenced by a bar or a load must be connected to the supported component.
    active_nodes = {int(n) for i, j in bars for n in (i, j)} | {
        int(ld[0]) for ld in payload["loads"]
    }
    return active_nodes.issubset(visited)


class StructuralTruss2DPack(DomainPack):
    PACK_ID = "structural_truss_2d"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        here = Path(__file__).resolve().parent
        return [here / "fem_reference.py", here / "pack.py"]

    def initial_skills_dir(self) -> Path | None:
        return Path(__file__).resolve().parent / "skills"

    # ---- 1. Canonicalizer & Hard Feasibility Checker ----
    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        nodes = [[round(float(x), 9), round(float(y), 9)] for x, y in raw_candidate["nodes"]]
        bars_raw = raw_candidate["bars"]
        areas_raw = [float(a) for a in raw_candidate["areas"]]
        if len(bars_raw) != len(areas_raw):
            raise ValueError("len(bars) must equal len(areas).")

        # Canonicalize bar ordering (i < j), preserve paired area
        paired = []
        for (i, j), a in zip(bars_raw, areas_raw):
            u, v = (int(i), int(j)) if int(i) <= int(j) else (int(j), int(i))
            paired.append(((u, v), round(a, 12)))
        paired.sort(key=lambda item: item[0])

        bars = [[u, v] for (u, v), _ in paired]
        areas = [a for _, a in paired]
        fixed_dofs = sorted({int(d) for d in raw_candidate["fixed_dofs"]})
        loads = sorted(
            [
                [int(ld[0]), round(float(ld[1]), 9), round(float(ld[2]), 9)]
                for ld in raw_candidate["loads"]
            ],
            key=lambda x: x[0],
        )

        payload = {
            "nodes": nodes,
            "bars": bars,
            "areas": areas,
            "fixed_dofs": fixed_dofs,
            "loads": loads,
            "youngs_modulus": float(raw_candidate.get("youngs_modulus", 200e9)),
            "yield_stress": float(raw_candidate.get("yield_stress", 250e6)),
            "density": float(raw_candidate.get("density", 7850.0)),
        }

        xs = [p[0] for p in nodes]
        ys = [p[1] for p in nodes]
        lengths = [
            math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]) for i, j in bars
        ]
        total_vol = sum(a * L for a, L in zip(areas, lengths))
        min_a = min(areas) if areas else 0.0
        max_a = max(areas) if areas else 0.0
        max_slenderness = (
            max(L / max(math.sqrt(a / math.pi), 1e-12) for a, L in zip(areas, lengths))
            if areas
            else 0.0
        )

        descriptors = {
            "n_nodes": float(len(nodes)),
            "n_bars": float(len(bars)),
            "total_volume": float(total_vol),
            "total_mass": float(total_vol * payload["density"]),
            "min_area": float(min_a),
            "max_area": float(max_a),
            "area_ratio": float(max_a / max(min_a, 1e-15)),
            "max_slenderness": float(max_slenderness),
            "span_x": float(max(xs) - min(xs)) if xs else 0.0,
            "span_y": float(max(ys) - min(ys)) if ys else 0.0,
        }
        cand_digest = content_digest(payload, prefix="cand")
        cand = CanonicalCandidate(
            candidate_digest=cand_digest,
            domain_pack_id=self.PACK_ID,
            canonical_payload=payload,
            descriptors=descriptors,
        )
        faults = tuple(self.check_hard_feasibility(cand, spec))
        return CanonicalCandidate(
            candidate_digest=cand.candidate_digest,
            domain_pack_id=cand.domain_pack_id,
            canonical_payload=cand.canonical_payload,
            descriptors=cand.descriptors,
            feasibility_faults=faults,
        )

    def check_hard_feasibility(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> list[Fault]:
        p = candidate.canonical_payload
        faults: list[Fault] = []
        nodes = p["nodes"]
        bars = p["bars"]
        areas = p["areas"]

        # Duplicate or degenerate zero-length bars
        seen_edges: set[tuple[int, int]] = set()
        for e, (i, j) in enumerate(bars):
            if i == j or (i, j) in seen_edges:
                faults.append(
                    Fault(
                        code=STRUCT_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Duplicate or self-loop bar at index {e}: ({i}, {j}).",
                    )
                )
            seen_edges.add((i, j))
            L = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if L <= 1e-9:
                faults.append(
                    Fault(
                        code=STRUCT_F01_DISCONNECTED_OR_MECHANISM,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Zero-length bar at index {e}.",
                    )
                )
            if areas[e] <= 0.0:
                faults.append(
                    Fault(
                        code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                        stage="preflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SUBJECT,
                        message=f"Non-positive bar area at index {e}: {areas[e]}.",
                    )
                )

        if not _is_connected_to_supports(p):
            faults.append(
                Fault(
                    code=STRUCT_F01_DISCONNECTED_OR_MECHANISM,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message="Truss has floating/disconnected nodes not tied to supports.",
                )
            )

        # Spec hard constraints
        c = spec.constraints
        if "max_volume" in c and candidate.descriptors["total_volume"] > float(c["max_volume"]["value"]) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Total volume {candidate.descriptors['total_volume']:.6g} exceeds "
                        f"hard limit {c['max_volume']['value']}."
                    ),
                )
            )
        if "min_area" in c and candidate.descriptors["min_area"] < float(c["min_area"]["value"]) * (1.0 - 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Minimum bar area {candidate.descriptors['min_area']:.6g} below "
                        f"hard limit {c['min_area']['value']}."
                    ),
                )
            )
        if "max_area" in c and candidate.descriptors["max_area"] > float(c["max_area"]["value"]) * (1.0 + 1e-9):
            faults.append(
                Fault(
                    code=CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
                    stage="preflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=(
                        f"Maximum bar area {candidate.descriptors['max_area']:.6g} exceeds "
                        f"hard limit {c['max_area']['value']}."
                    ),
                )
            )

        return faults

    # ---- 2. Independent Tier 0 Axiom, Analytical Limit & Gradient Suite ----
    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []
        rng = np.random.default_rng(seed) if seed is not None else None

        # (a) Exact analytical 2-bar 45-degree symmetric truss
        E = 200e9
        A = float(rng.uniform(0.6e-4, 2.5e-4)) if rng is not None else 1e-4
        P = float(rng.uniform(600.0, 2200.0)) if rng is not None else 1000.0
        two_bar = {
            "nodes": [[0.0, 0.0], [0.0, 2.0], [1.0, 1.0]],
            "bars": [[0, 2], [1, 2]],
            "areas": [A, A],
            "fixed_dofs": [0, 1, 2, 3],
            "loads": [[2, 0.0, -P]],
            "youngs_modulus": E,
            "yield_stress": 250e6,
            "density": 7850.0,
        }
        exact_compliance = math.sqrt(2.0) * (P ** 2) / (E * A)
        out_2bar = tool_callable(two_bar, {})
        c_tool = float(out_2bar["compliance"])
        rel_err_2bar = abs(c_tool - exact_compliance) / exact_compliance
        ok_2bar = rel_err_2bar <= 1e-3
        checks["analytical_2bar_truss"] = {
            "passed": ok_2bar,
            "exact": exact_compliance,
            "got": c_tool,
            "rel_error": rel_err_2bar,
        }
        if not ok_2bar:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed exact 2-bar analytical limit: rel_err={rel_err_2bar:.3e}",
                    evidence=checks["analytical_2bar_truss"],
                )
            )

        # (b) Exact scale invariance: L -> alpha*L, A -> alpha^2*A, F -> alpha^2*F => C -> alpha^3*C
        alpha = float(rng.uniform(1.5, 3.0)) if rng is not None else 2.5
        scaled = {
            **two_bar,
            "nodes": [[x * alpha, y * alpha] for x, y in two_bar["nodes"]],
            "areas": [a * (alpha ** 2) for a in two_bar["areas"]],
            "loads": [[n, fx * (alpha ** 2), fy * (alpha ** 2)] for n, fx, fy in two_bar["loads"]],
        }
        c_scaled = float(tool_callable(scaled, {})["compliance"])
        expected_scaled = c_tool * (alpha ** 3)
        rel_err_scale = abs(c_scaled - expected_scaled) / max(abs(expected_scaled), 1e-18)
        ok_scale = rel_err_scale <= 1e-3
        checks["scale_invariance"] = {
            "passed": ok_scale,
            "expected": expected_scaled,
            "got": c_scaled,
            "rel_error": rel_err_scale,
        }
        if not ok_scale:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed dimensional scale invariance: rel_err={rel_err_scale:.3e}",
                    evidence=checks["scale_invariance"],
                )
            )

        # (c) Exact rotation invariance
        theta_deg = float(rng.uniform(15.0, 75.0)) if rng is not None else 37.0
        theta = math.radians(theta_deg)
        ct, st = math.cos(theta), math.sin(theta)
        rot_nodes = [[ct * x - st * y, st * x + ct * y] for x, y in two_bar["nodes"]]
        rot_loads = [
            [n, ct * fx - st * fy, st * fx + ct * fy] for n, fx, fy in two_bar["loads"]
        ]
        rotated = {**two_bar, "nodes": rot_nodes, "loads": rot_loads}
        c_rot = float(tool_callable(rotated, {})["compliance"])
        rel_err_rot = abs(c_rot - c_tool) / max(abs(c_tool), 1e-18)
        ok_rot = rel_err_rot <= 1e-3
        checks["rotation_invariance"] = {
            "passed": ok_rot,
            "base": c_tool,
            "rotated": c_rot,
            "rel_error": rel_err_rot,
        }
        if not ok_rot:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed 2D rotation invariance: rel_err={rel_err_rot:.3e}",
                    evidence=checks["rotation_invariance"],
                )
            )

        # (d) Load-scaling linearity (Betti / quadratic compliance C(lam*f) == lam^2 * C(f))
        load_mult = float(rng.uniform(1.5, 3.0)) if rng is not None else 2.0
        doubled = {
            **two_bar,
            "loads": [[n, load_mult * fx, load_mult * fy] for n, fx, fy in two_bar["loads"]],
        }
        c_2f = float(tool_callable(doubled, {})["compliance"])
        expected_lin = (load_mult ** 2) * c_tool
        rel_err_lin = abs(c_2f - expected_lin) / max(abs(expected_lin), 1e-18)
        ok_lin = rel_err_lin <= 1e-3
        checks["quadratic_compliance_linearity"] = {
            "passed": ok_lin,
            "expected": expected_lin,
            "got": c_2f,
            "rel_error": rel_err_lin,
        }
        if not ok_lin:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=(
                        f"Failed linear-elastic load scaling C({load_mult:.3g}f)="
                        f"{load_mult**2:.3g}C(f): rel_err={rel_err_lin:.3e}"
                    ),
                    evidence=checks["quadratic_compliance_linearity"],
                )
            )

        # (e) Adjoint gradient finite-difference check (required for DIFFERENTIABLE_SOLVER)
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["adjoint_gradient_fd"] = {"passed": False, "error": "missing_grad_callable"}
                faults.append(
                    Fault(
                        code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                        stage="tier0",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="ToolKind.DIFFERENTIABLE_SOLVER requires a gradient callable.",
                    )
                )
            else:
                # 5-bar statically indeterminate truss test for non-trivial adjoint gradient
                fd_areas = (
                    rng.uniform(0.6e-4, 2.5e-4, size=5).tolist()
                    if rng is not None
                    else [1.2e-4, 0.9e-4, 1.5e-4, 0.8e-4, 1.1e-4]
                )
                indet = {
                    "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
                    "bars": [[0, 2], [1, 3], [0, 3], [1, 2], [2, 3]],
                    "areas": fd_areas,
                    "fixed_dofs": [0, 1, 2, 3],
                    "loads": [[2, 0.0, -5000.0], [3, 1000.0, -2000.0]],
                    "youngs_modulus": E,
                    "yield_stress": 250e6,
                    "density": 7850.0,
                }
                g_tool = np.asarray(tool_grad_callable(indet, {}), dtype=np.float64)
                eps = 1e-7
                g_fd = np.zeros_like(g_tool)
                for idx in range(len(indet["areas"])):
                    a_plus = list(indet["areas"])
                    a_minus = list(indet["areas"])
                    a_plus[idx] += eps
                    a_minus[idx] -= eps
                    cp = float(tool_callable({**indet, "areas": a_plus}, {})["compliance"])
                    cm = float(tool_callable({**indet, "areas": a_minus}, {})["compliance"])
                    g_fd[idx] = (cp - cm) / (2.0 * eps)

                grad_rel_err = float(
                    np.linalg.norm(g_tool - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)
                )
                ok_grad = grad_rel_err <= 1e-4
                checks["adjoint_gradient_fd"] = {
                    "passed": ok_grad,
                    "rel_error": grad_rel_err,
                }
                if not ok_grad:
                    faults.append(
                        Fault(
                            code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                            stage="tier0",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SIZE,
                            message=f"Adjoint gradient failed finite-difference check: rel_err={grad_rel_err:.3e}",
                            evidence=checks["adjoint_gradient_fd"],
                        )
                    )

        elapsed = time.perf_counter() - t0
        return Tier0Result(
            passed=len(faults) == 0,
            checks=checks,
            faults=tuple(faults),
            compute_sec=elapsed,
        )

    # ---- 3. Frozen Reference Oracle + Calibration Sampling + Envelope Check ----
    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        t0 = time.perf_counter()
        post_faults: list[Fault] = []
        try:
            sol = solve_truss_2d(candidate.canonical_payload)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=STRUCT_F03_EQUILIBRIUM_OR_SPD_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Reference FEM failed (singular/mechanism): {exc}",
                )
            )
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={
                    "compliance": float("1e12"),
                    "specific_stiffness": 0.0,
                    "max_stress_ratio": float("1e12"),
                    "min_buckling_sf": 0.0,
                    "total_volume": candidate.descriptors["total_volume"],
                    "total_mass": candidate.descriptors["total_mass"],
                },
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=tuple(post_faults),
                cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
            )

        if sol.equilibrium_residual > 1e-8:
            post_faults.append(
                Fault(
                    code=STRUCT_F03_EQUILIBRIUM_OR_SPD_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Equilibrium residual {sol.equilibrium_residual:.3e} > 1e-8.",
                )
            )
        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "compliance": sol.compliance,
                "specific_stiffness": sol.specific_stiffness,
                "max_stress_ratio": sol.max_stress_ratio,
                "min_buckling_sf": sol.min_buckling_sf,
                "total_volume": sol.total_volume,
                "total_mass": sol.total_mass,
                "equilibrium_residual": sol.equilibrium_residual,
            },
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
        )

    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        """Sample independent statically indeterminate truss topologies inside validity_envelope."""
        rng = np.random.default_rng(seed)
        min_a_lo = float(validity_envelope.get("min_area", [2e-5, 1e-3])[0])
        max_a_hi = float(validity_envelope.get("max_area", [2e-5, 1e-3])[1])
        template = spec.objectives.get("template_topology")

        out: list[CanonicalCandidate] = []
        for k in range(n_points):
            if template is not None:
                n_bars = len(template["bars"])
                # Mix interior uniform samples + boundary extremes for honest calibration
                if k == 0:
                    areas = [min_a_lo * 1.05] * n_bars
                elif k == 1:
                    areas = [min(max_a_hi * 0.95, min_a_lo * 4.0)] * n_bars
                else:
                    areas = rng.uniform(min_a_lo * 1.05, max_a_hi * 0.95, size=n_bars).tolist()
                raw = {**template, "areas": areas}
            else:
                # Generic 2-bay 6-node 10-bar cantilever truss
                nodes = [
                    [0.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [1.0, 1.0],
                    [2.0, 0.0],
                    [2.0, 1.0],
                ]
                bars = [
                    [0, 2], [1, 3], [0, 3], [1, 2], [2, 3],
                    [2, 4], [3, 5], [2, 5], [3, 4], [4, 5],
                ]
                areas = rng.uniform(min_a_lo * 1.05, max_a_hi * 0.95, size=len(bars)).tolist()
                raw = {
                    "nodes": nodes,
                    "bars": bars,
                    "areas": areas,
                    "fixed_dofs": [0, 1, 2, 3],
                    "loads": [[4, 0.0, -10000.0]],
                    "youngs_modulus": 200e9,
                    "yield_stress": 250e6,
                    "density": 7850.0,
                }
            out.append(self.canonicalize(raw, spec))
        return out

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("min_area", "max_area")

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        violations: list[str] = []
        for key, bounds in validity_envelope.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            lo, hi = float(bounds[0]), float(bounds[1])
            val = descriptors.get(key)
            if val is None:
                violations.append(f"missing_descriptor:{key}")
            elif val < lo - 1e-12 or val > hi + 1e-12:
                violations.append(f"{key}={val:.6g}_outside_[{lo:.6g},{hi:.6g}]")
        return EnvelopeCheckResult(in_envelope=len(violations) == 0, violations=tuple(violations))

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        primary = spec.objectives.get("primary", {}).get("name", "compliance")
        ref_v = float(reference_output[primary])
        tool_v = float(tool_output[primary])
        denom = max(abs(ref_v), 1e-12)
        signed = (tool_v - ref_v) / denom
        return abs(signed), signed

    # ---- 4. Deterministic Perturbation / Robustness Operator ----
    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        area_thin = float(rob.get("area_thinning_frac", 0.05))
        load_tilt_deg = float(rob.get("load_tilt_deg", 5.0))
        node_imp = float(rob.get("nodal_imperfection_m", 0.01))

        variants: list[dict[str, Any]] = []

        # Variant 1: Uniform manufacturing cross-section thinning
        variants.append({**p, "areas": [a * (1.0 - area_thin) for a in p["areas"]]})

        # Variants 2 & 3: Load direction tilt (+theta / -theta) — kills single-load-path knife-edges
        for sign in (+1.0, -1.0):
            rad = math.radians(sign * load_tilt_deg)
            ct, st = math.cos(rad), math.sin(rad)
            tilted = [
                [n, ct * fx - st * fy, st * fx + ct * fy] for n, fx, fy in p["loads"]
            ]
            variants.append({**p, "loads": tilted})

        # Variant 4: Deterministic alternating nodal geometric imperfection on free nodes
        fixed_nodes = {int(d) // 2 for d in p["fixed_dofs"]}
        imp_nodes = []
        for idx, (x, y) in enumerate(p["nodes"]):
            if idx in fixed_nodes:
                imp_nodes.append([x, y])
            else:
                sign = 1.0 if idx % 2 == 0 else -1.0
                imp_nodes.append([x + sign * node_imp, y - sign * node_imp])
        variants.append({**p, "nodes": imp_nodes})

        return [self.canonicalize(v, spec) for v in variants]
