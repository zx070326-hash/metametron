"""Multi-domain + domain-agnostic Spec mutators for Metron v2 Frontier Generation.

Implements the 4 scientific challenge mutation axes from `docs/DUAL_EVOLUTION_CONTRACT.md`:
  1. `HumanTasteConstraintMutator`  (`L2_TASTE`):
     Tightens manufacturability, material simplicity, printability, and parsimony via
     Metron's declarative `spec.constraints` (`<=`, `>=`, `in`, `subset_of`, `disjoint_from`).
  2. `PhysicsFidelityTrapMutator`   (`L3_FIDELITY`):
     Tightens fabrication perturbation tolerances (`CORE_F05` + `require_perturbed_feasibility`)
     and cross-fidelity convergence thresholds (`CORE_F06` `fidelity_agreement_tol`).
  3. `EnvelopeExtrapolationMutator` (`L4_EXTRAPOLATION`):
     Escalates structural/optical scale, tightens mass/thickness envelopes, and raises
     `objectives["target_primary"]` beyond seed baselines.
  4. `AdversarialCounterSpecMutator` (`L4_EXTRAPOLATION`):
     Synthesizes counter-specs that block shortcut descriptors/traits observed in prior
     Actor candidates or Verifier blind spots while preserving a verified feasible region.

Supports both mechanics (`sponge_lattice_nm2021`, `difflex_nm2024`, `truss_3d_pnas2022`)
and photonics (`multiband_photonic_emc`), plus a domain-agnostic fallback for any
custom `DomainPack`.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from metron.core.digest import content_digest
from metron.core.spi import DomainPack
from metron.core.types import EvidenceSource, Spec
from metron.generator.schema import (
    AXIS_DEFAULT_TIER,
    ChallengeAxis,
    DifficultyTier,
    TaskProposal,
    seal_spec,
)

# =============================================================================
# Built-in Physics-Grounded Seed Baselines & Compact Feasibility Probes
# =============================================================================

_COMMODITY_PHOTONIC_MATERIALS: list[str] = [
    "Ag",
    "Al",
    "Cu",
    "SiO2",
    "Al2O3",
    "MgF2",
    "TiO2",
    "PDMS",
    "PVDF",
]

# Compact 16-color convex-hull 4L-3M bimetal witness (Ag/Al/PDMS) verified against the
# frozen Zone C 2x2 Redheffer S-matrix + Maxwell RF oracle under strict CORE_F05.
_PHOTONIC_ROBUST_16_COLOR_BANDS: tuple[tuple[str, list[list[float]]], ...] = (
    ("Red-Orange", [[0.079, 0.41923, 0.52597]]),
    ("Green", [[0.07, 0.42323, 0.47477], [0.0681, 0.5841, 0.6315]]),
    ("Blue", [[0.07596, 0.51849, 0.62511]]),
    ("Magenta", [[0.06793, 0.47812, 0.58188]]),
    ("Yellow", [[0.0551, 0.41113, 0.49587], [0.079, 0.60564, 0.61686]]),
    ("Cyan", [[0.01296, 0.40863, 0.41663], [0.079, 0.54987, 0.64673]]),
    ("Emerald", [[0.0577, 0.43339, 0.46611], [0.05947, 0.57312, 0.64058]]),
    ("Yellow-Grn", [[0.05187, 0.41936, 0.48164], [0.0788, 0.59138, 0.62722]]),
    ("Crimson", [[0.06507, 0.45571, 0.55769]]),
    ("Teal", [[0.07084, 0.43159, 0.44641], [0.079, 0.55957, 0.64643]]),
    ("Amber", [[0.05496, 0.41487, 0.51113]]),
    ("Cobalt", [[0.0728, 0.51144, 0.61656]]),
    ("Deep-Red", [[0.0669, 0.43397, 0.53653]]),
    ("Azure", [[0.0711, 0.52673, 0.63257]]),
    ("Sky-Blue", [[0.004, 0.386, 0.394], [0.07056, 0.54031, 0.64209]]),
    ("Violet", [[0.07896, 0.49547, 0.59803]]),
)


def build_photonic_naive_baseline() -> dict[str, Any]:
    """Suboptimal 6-layer, 5-material photonic seed baseline that fails strict specs."""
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


def build_photonic_compact_probe(
    *,
    f_air: float = 0.60,
    top_thickness_um: float = 2.2,
    bb_thickness_um: float = 13.8,
    ag_thickness_um: float = 0.06,
    al_thickness_um: float = 0.10,
    sigma_ev: float = 0.008,
    add_al2o3_cap_um: float | None = None,
    family_name: str = "compact_4l_bimetal_probe",
) -> dict[str, Any]:
    """Construct a compact 4L-3M (or 5L-4M) Ag/Al/PDMS witness candidate for solvability probing."""
    top_layers: list[dict[str, Any]] = []
    if add_al2o3_cap_um is not None and add_al2o3_cap_um >= 0.002:
        top_layers.append(
            {"material": "Al2O3", "thickness_um": float(add_al2o3_cap_um), "kind": "bulk"}
        )
    top_layers.append(
        {
            "material": "PDMS",
            "thickness_um": float(top_thickness_um),
            "kind": "porous",
            "f_air": float(f_air),
        }
    )
    variants = [
        {
            "name": name,
            "layers": [
                {
                    "material": "PDMS",
                    "thickness_um": float(bb_thickness_um),
                    "kind": "bb_resonator",
                    "gamma_ev": 0.00015,
                    "sigma_ev": float(sigma_ev),
                    "bands": copy.deepcopy(bands),
                }
            ],
        }
        for name, bands in _PHOTONIC_ROBUST_16_COLOR_BANDS
    ]
    return {
        "family_name": family_name,
        "model_tier": "causal_bb_emt_tmm",
        "shared_top_layers": top_layers,
        "shared_base_layers": [
            {"material": "Ag", "thickness_um": float(ag_thickness_um), "kind": "bulk"},
            {"material": "Al", "thickness_um": float(al_thickness_um), "kind": "bulk"},
        ],
        "color_variants": variants,
    }


def _sponge_strut_lengths(template: dict[str, Any]) -> list[float]:
    nodes = template["nodes"]
    return [
        math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
        for i, j in template["struts"]
    ]


def _sponge_volume(template: dict[str, Any], widths: Sequence[float]) -> float:
    depth = float(template.get("depth", 10.0))
    return sum(L * float(w) * depth for L, w in zip(_sponge_strut_lengths(template), widths))


def _sponge_projected_probe(
    template: dict[str, Any],
    *,
    role_weights: dict[str, float],
    min_width: float,
    max_width: float,
    max_volume: float,
    max_width_ratio: float | None = None,
    max_slenderness: float | None = None,
    design_name: str = "projected_sponge_probe",
) -> dict[str, Any]:
    """Project role-structured widths onto sponge hard/declarative constraints."""
    roles = list(template.get("roles", ["strut"] * len(template["struts"])))
    lengths = _sponge_strut_lengths(template)
    depth = float(template.get("depth", 10.0))
    eff_min_w = max(1e-4, float(min_width))
    eff_max_w = max(eff_min_w, float(max_width))
    if max_width_ratio is not None and max_width_ratio >= 1.0:
        eff_max_w = min(eff_max_w, eff_min_w * float(max_width_ratio) * 0.995)

    # Enforce per-strut slenderness lower bound: L / (w / sqrt(12)) <= max_slenderness
    per_strut_lo = [eff_min_w for _ in lengths]
    if max_slenderness is not None and max_slenderness > 0.0:
        s_lim = float(max_slenderness) * 0.99
        for idx, L in enumerate(lengths):
            req_w = L * math.sqrt(12.0) / s_lim
            per_strut_lo[idx] = max(per_strut_lo[idx], req_w)

    widths = [
        min(eff_max_w, max(per_strut_lo[idx], float(role_weights.get(role, eff_min_w))))
        for idx, role in enumerate(roles)
    ]

    # Enforce width_ratio cap against actual minimum width
    if max_width_ratio is not None and max_width_ratio >= 1.0 and widths:
        actual_min = min(widths)
        cap = min(eff_max_w, actual_min * float(max_width_ratio) * 0.99)
        widths = [min(w, cap) for w in widths]

    # Project excess volume downward while keeping every strut >= per_strut_lo
    vol = sum(L * w * depth for L, w in zip(lengths, widths))
    target_vol = float(max_volume) * 0.995
    if vol > target_vol and target_vol > 0.0:
        lo_vol = sum(L * lo * depth for L, lo in zip(lengths, per_strut_lo))
        if lo_vol <= target_vol:
            excess_avail = vol - lo_vol
            if excess_avail > 1e-12:
                alpha = max(0.0, (target_vol - lo_vol) / excess_avail)
                widths = [
                    per_strut_lo[idx] + alpha * (widths[idx] - per_strut_lo[idx])
                    for idx in range(len(widths))
                ]
        else:
            scale = target_vol / max(vol, 1e-12)
            widths = [w * scale for w in widths]

    return {
        **copy.deepcopy(template),
        "design_name": design_name,
        "widths": [round(float(w), 9) for w in widths],
    }


def build_default_baseline_for_domain(domain_id: str, spec: Spec) -> dict[str, Any] | None:
    """Construct a standard seed baseline candidate for known Metron domains."""
    if domain_id == "sponge_lattice_nm2021":
        tmpl = spec.objectives.get("template_topology")
        if isinstance(tmpl, dict) and "nodes" in tmpl and "struts" in tmpl:
            return copy.deepcopy(tmpl)
        from metron.domains.sponge_lattice_nm2021.geometry import build_paper_design

        span_x = float(spec.constraints.get("max_span_x", {}).get("value", 4.0))
        n_cells = max(2, int(round(span_x / 2.0)))
        return build_paper_design("A", n_cells=n_cells, n_subdiv=2)

    if domain_id == "multiband_photonic_emc":
        return build_photonic_naive_baseline()

    if domain_id == "difflex_nm2024":
        tmpl = spec.objectives.get("template_candidate")
        if isinstance(tmpl, dict) and "horizontal_shifts" in tmpl:
            return copy.deepcopy(tmpl)
        from metron.domains.difflex_nm2024.geometry import build_quad_candidate

        return build_quad_candidate(
            n1_blocks=4,
            n2_blocks=3,
            initial_angle_deg=25.0,
            n_excited_blocks=1,
            n_blocks_clamped_corner=1,
            target_size=(1, 1),
            target_shift=(1, 0),
            simulation_time=0.010,
            dt=2.5e-5,
        )

    if domain_id == "truss_3d_pnas2022":
        tmpl = spec.objectives.get("template_topology")
        if isinstance(tmpl, dict) and "struts" in tmpl and "radii" in tmpl:
            return copy.deepcopy(tmpl)
        from metron.domains.truss_3d_pnas2022.topologies import make_sc_bcc_octet_compound

        return make_sc_bcc_octet_compound(radii=0.02, L=1.0, E_s=114.0, nu_s=0.3)

    return None


# =============================================================================
# Mutation Context & Abstract Mutator Protocol
# =============================================================================


@dataclass(frozen=True)
class MutationContext:
    """Structured context passed to `SpecMutator.mutate`."""

    seed_spec: Spec
    domain_pack: DomainPack | None = None
    baseline_candidate: dict[str, Any] | None = None
    baseline_descriptors: dict[str, Any] = field(default_factory=dict)
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    shortcut_candidates: tuple[dict[str, Any], ...] = ()
    verifier_blindspots: tuple[dict[str, Any], ...] = ()
    round_index: int = 0
    seed: int = 20261129

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed_spec", seal_spec(self.seed_spec))

    @property
    def domain_id(self) -> str:
        return self.seed_spec.domain_pack_id


def _clone_spec_with_updates(
    seed_spec: Spec,
    *,
    suffix: str,
    title: str,
    constraint_updates: dict[str, dict[str, Any]] | None = None,
    objective_updates: dict[str, Any] | None = None,
    robustness_updates: dict[str, Any] | None = None,
    budget_updates: dict[str, Any] | None = None,
) -> Spec:
    sealed_parent = seal_spec(seed_spec)
    objectives = copy.deepcopy(sealed_parent.objectives)
    constraints = copy.deepcopy(sealed_parent.constraints)
    robustness = copy.deepcopy(sealed_parent.robustness_spec)
    budgets = copy.deepcopy(sealed_parent.budget_limits)

    if objective_updates:
        for k, v in objective_updates.items():
            objectives[k] = copy.deepcopy(v)
    if constraint_updates:
        for k, v in constraint_updates.items():
            constraints[k] = copy.deepcopy(v)
    if robustness_updates:
        for k, v in robustness_updates.items():
            robustness[k] = copy.deepcopy(v)
    if budget_updates:
        for k, v in budget_updates.items():
            budgets[k] = copy.deepcopy(v)

    mutated = Spec(
        spec_id=f"{sealed_parent.spec_id}__{suffix}",
        domain_pack_id=sealed_parent.domain_pack_id,
        title=title,
        objectives=objectives,
        constraints=constraints,
        robustness_spec=robustness,
        budget_limits=budgets,
        parent_spec_digest=sealed_parent.spec_digest,
    )
    return seal_spec(mutated, recompute=True)


def _make_proposal(
    *,
    seed_spec: Spec,
    mutated_spec: Spec,
    axis: ChallengeAxis,
    rationale: str,
    mutator_name: str,
    mutation_metadata: dict[str, Any],
    tier: DifficultyTier | None = None,
    baseline_candidate: dict[str, Any] | None = None,
    probe_candidates: Sequence[dict[str, Any]] = (),
) -> TaskProposal:
    sealed_parent = seal_spec(seed_spec)
    sealed_spec = seal_spec(mutated_spec)
    eff_tier = tier or AXIS_DEFAULT_TIER[axis]
    short_dom = sealed_spec.domain_pack_id.split("_")[0]
    short_axis = axis.value.split("_")[0]
    short_hash = content_digest(
        {
            "spec_digest": sealed_spec.spec_digest,
            "axis": axis.value,
            "tier": eff_tier.value,
            "mutator": mutator_name,
        }
    )[:10]
    task_id = f"{short_dom}_{short_axis}_{eff_tier.value.lower()}_{short_hash}"
    return TaskProposal(
        task_id=task_id,
        domain_id=sealed_spec.domain_pack_id,
        parent_spec_digest=sealed_parent.spec_digest,
        spec=sealed_spec,
        axis=axis,
        tier=eff_tier,
        rationale=rationale,
        mutation_metadata=dict(mutation_metadata),
        mutator_name=mutator_name,
        baseline_candidate=copy.deepcopy(baseline_candidate) if baseline_candidate is not None else None,
        probe_candidates=tuple(copy.deepcopy(c) for c in probe_candidates),
    )


class SpecMutator(ABC):
    """Base contract for deterministic frontier `Spec` mutators."""

    name: str
    axis: ChallengeAxis
    default_tier: DifficultyTier
    supported_domains: tuple[str, ...] = ("*",)

    def applies_to(self, domain_id: str) -> bool:
        return "*" in self.supported_domains or domain_id in self.supported_domains

    @abstractmethod
    def mutate(self, ctx: MutationContext) -> list[TaskProposal]:
        """Generate one or more candidate `TaskProposal` mutations from `ctx`."""


# =============================================================================
# Axis 1: Human Taste / Manufacturability Constraint Mutator (L2_TASTE)
# =============================================================================


class HumanTasteConstraintMutator(SpecMutator):
    """Synthesizes `L2_TASTE` tasks enforcing human manufacturability & parsimony taste."""

    name = "human_taste_constraint_mutator"
    axis = ChallengeAxis.HUMAN_TASTE_CONSTRAINT
    default_tier = DifficultyTier.L2_TASTE
    supported_domains = ("*",)

    def mutate(self, ctx: MutationContext) -> list[TaskProposal]:
        dom = ctx.domain_id
        if dom == "sponge_lattice_nm2021":
            return self._mutate_sponge(ctx)
        if dom == "multiband_photonic_emc":
            return self._mutate_photonic(ctx)
        if dom == "difflex_nm2024":
            return self._mutate_difflex(ctx)
        if dom == "truss_3d_pnas2022":
            return self._mutate_truss3d(ctx)
        return self._mutate_generic(ctx)

    def _mutate_sponge(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        base_vol = float(
            seed.constraints.get("max_volume", {}).get("value", _sponge_volume(base, base["widths"]))
        )
        base_min_w = float(ctx.baseline_descriptors.get("min_width", min(base["widths"])))
        base_max_w = float(ctx.baseline_descriptors.get("max_width", max(base["widths"])))
        base_wr = float(ctx.baseline_descriptors.get("width_ratio", base_max_w / max(base_min_w, 1e-12)))
        src = EvidenceSource.SCIENTIST_PREF.value
        proposals: list[TaskProposal] = []

        # Variant A: Printability width uniformity & max-width cap + allowed role subset
        target_wr = round(max(2.6, min(3.1, base_wr * 0.75)), 3)
        target_max_w = round(max(0.155, min(0.175, base_max_w * 0.875)), 4)
        allowed_roles = ["perimeter_v", "perimeter_h", "grid_v", "grid_h", "diagonal"]
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="taste_width_uniformity",
            title=f"{seed.title} [Taste: Width-Ratio<={target_wr}, Max-Width<={target_max_w}]",
            constraint_updates={
                "max_width": {"value": target_max_w, "source": src},
                "decl_width_ratio": {
                    "descriptor": "width_ratio",
                    "op": "<=",
                    "value": target_wr,
                    "units": "ratio",
                    "source": src,
                    "citation": "Human fabrication taste: avoid extreme strut-width contrast (nozzle uniformity).",
                },
                "decl_max_width": {
                    "descriptor": "max_width",
                    "op": "<=",
                    "value": target_max_w,
                    "units": "length",
                    "source": src,
                    "citation": "Human fabrication taste: cap maximum perimeter beam width.",
                },
                "decl_allowed_roles": {
                    "descriptor": "roles",
                    "op": "subset_of",
                    "value": allowed_roles,
                    "source": src,
                    "citation": "Only standard frame/diagonal lattice roles permitted.",
                },
            },
        )
        probe_a = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": min(target_max_w * 0.94, 0.16),
                "perimeter_h": 0.11,
                "grid_v": 0.125,
                "grid_h": 0.078,
                "diagonal": 0.062,
            },
            min_width=max(base_min_w, 0.055),
            max_width=target_max_w,
            max_volume=base_vol,
            max_width_ratio=target_wr,
            design_name="probe_sponge_taste_uniformity",
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Tightens strut aspect uniformity (width_ratio <= {target_wr}) and caps "
                    f"max_width <= {target_max_w} to reflect additive-manufacturing extrusion "
                    "uniformity preferences while maintaining buckling load under fixed mass."
                ),
                mutation_metadata={
                    "operator": "sponge_taste_width_uniformity",
                    "added_constraints": ["decl_width_ratio", "decl_max_width", "decl_allowed_roles"],
                    "target_width_ratio": target_wr,
                    "target_max_width": target_max_w,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        )

        # Variant B: Minimum nozzle feature gauge + slenderness cap
        target_min_w = round(max(0.056, base_min_w * 1.14), 4)
        target_slend = 26.0
        spec_b = _clone_spec_with_updates(
            seed,
            suffix="taste_min_gauge_slenderness",
            title=f"{seed.title} [Taste: Min-Width>={target_min_w}, Slenderness<={target_slend}]",
            constraint_updates={
                "min_width": {"value": target_min_w, "source": src},
                "decl_min_width": {
                    "descriptor": "min_width",
                    "op": ">=",
                    "value": target_min_w,
                    "units": "length",
                    "source": src,
                    "citation": "Minimum laser/FDM feature gauge for damage-tolerant diagonal struts.",
                },
                "decl_max_slenderness": {
                    "descriptor": "max_slenderness",
                    "op": "<=",
                    "value": target_slend,
                    "units": "dimensionless",
                    "source": src,
                    "citation": "Suppress fragile high-slenderness local-buckling members.",
                },
            },
            robustness_updates={"require_perturbed_feasibility": False},
        )
        probe_b = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": 0.162,
                "perimeter_h": 0.105,
                "grid_v": 0.12,
                "grid_h": 0.075,
                "diagonal": max(target_min_w * 1.08, 0.064),
            },
            min_width=target_min_w * 1.04,
            max_width=float(seed.constraints.get("max_width", {}).get("value", 0.25)),
            max_volume=base_vol,
            max_slenderness=target_slend,
            design_name="probe_sponge_taste_min_gauge",
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_b,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Enforces additive-printability minimum strut gauge (min_width >= {target_min_w}) "
                    f"and caps local strut slenderness (max_slenderness <= {target_slend}), eliminating "
                    "fragile thin diagonals in the seed glass-sponge lattice."
                ),
                mutation_metadata={
                    "operator": "sponge_taste_min_gauge_slenderness",
                    "added_constraints": ["decl_min_width", "decl_max_slenderness"],
                    "target_min_width": target_min_w,
                    "target_max_slenderness": target_slend,
                },
                baseline_candidate=base,
                probe_candidates=[probe_b],
            )
        )
        return proposals

    def _mutate_photonic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_photonic_naive_baseline()
        src = EvidenceSource.SCIENTIST_PREF.value
        proposals: list[TaskProposal] = []

        # Variant A: Industrial commodity manufacturability (<=5 layers, <=3 materials, f_air<=0.65)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="taste_commodity_parsimony",
            title=(
                f"{seed.title} [Taste: <=5 Layers, <=3 Commodity Materials, f_air<=0.65, sigma>=8meV]"
            ),
            constraint_updates={
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 5,
                    "units": "layers",
                    "source": src,
                    "citation": "Human fabrication taste: zero multi-layer DBR, <= 5 total layers.",
                },
                "max_materials": {
                    "descriptor": "n_materials",
                    "op": "<=",
                    "value": 3,
                    "units": "materials",
                    "source": src,
                    "citation": "Human fabrication taste: <= 3 distinct commodity material species.",
                },
                "max_porosity": {
                    "descriptor": "max_porosity",
                    "op": "<=",
                    "value": 0.65,
                    "units": "volume_fraction",
                    "source": src,
                    "citation": "Avoid fragile ultra-porous aerogels (f_air <= 0.65).",
                },
                "allowed_materials": {
                    "op": "subset_of",
                    "value": list(_COMMODITY_PHOTONIC_MATERIALS),
                    "units": "material_set",
                    "source": src,
                    "citation": "Commodity industrial/lab materials only (no ZnS/HfO2/Ge).",
                },
                "min_sigma_ev": {
                    "op": ">=",
                    "value": 0.008,
                    "units": "eV",
                    "source": src,
                    "citation": "Broaden resonator linewidth for realistic chromophore synthesis.",
                },
            },
            robustness_updates={"require_perturbed_feasibility": True},
        )
        probe_4l = build_photonic_compact_probe(family_name="probe_photonic_4l_commodity")
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Distills human optical fabrication taste into declarative constraints: "
                    "<=5 layers (eliminating multi-layer DBRs), <=3 commodity materials, "
                    "porosity <= 0.65, and linewidth sigma_ev >= 8 meV."
                ),
                mutation_metadata={
                    "operator": "photonic_taste_commodity_parsimony",
                    "added_constraints": [
                        "max_layers",
                        "max_materials",
                        "max_porosity",
                        "allowed_materials",
                        "min_sigma_ev",
                    ],
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )

        # Variant B: Ultra-minimal 4-layer thin-film taste with model_tier check
        spec_b = _clone_spec_with_updates(
            seed,
            suffix="taste_ultra_compact_4l",
            title=f"{seed.title} [Taste: <=4 Layers, <=16.8 um, f_air<=0.62, Commodity Only]",
            constraint_updates={
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 4,
                    "units": "layers",
                    "source": src,
                },
                "max_materials": {
                    "descriptor": "n_materials",
                    "op": "<=",
                    "value": 3,
                    "units": "materials",
                    "source": src,
                },
                "max_total_thickness_um": {
                    "descriptor": "total_thickness_um",
                    "op": "<=",
                    "value": 16.8,
                    "units": "um",
                    "source": src,
                },
                "max_porosity": {
                    "descriptor": "max_porosity",
                    "op": "<=",
                    "value": 0.62,
                    "units": "volume_fraction",
                    "source": src,
                },
                "decl_model_tier": {
                    "descriptor": "model_tier",
                    "op": "in",
                    "value": ["causal_bb_emt_tmm", "1d_planar_tmm"],
                    "source": src,
                },
                "allowed_materials": {
                    "op": "subset_of",
                    "value": ["Ag", "Al", "PDMS", "SiO2", "Al2O3"],
                    "source": src,
                },
            },
            robustness_updates={"require_perturbed_feasibility": True},
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_b,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Pushes human parsimony taste to a minimal <=4-layer, <=16.5 um, <=3-material "
                    "coating stack with f_air <= 0.62 and explicit causal TMM model-tier enforcement."
                ),
                mutation_metadata={
                    "operator": "photonic_taste_ultra_compact_4l",
                    "added_constraints": [
                        "max_layers",
                        "max_materials",
                        "max_total_thickness_um",
                        "max_porosity",
                        "decl_model_tier",
                        "allowed_materials",
                    ],
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )
        return proposals

    def _mutate_difflex(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.SCIENTIST_PREF.value
        from metron.domains.difflex_nm2024.geometry import build_quad_candidate

        spec_a = _clone_spec_with_updates(
            seed,
            suffix="taste_hinge_manufacturability",
            title=f"{seed.title} [Taste: Void-Angle>=50deg, Shift-Ratio<=0.16]",
            constraint_updates={
                "min_void_angle_deg": {
                    "descriptor": "min_void_angle_deg",
                    "op": ">=",
                    "value": 50.0,
                    "units": "deg",
                    "source": src,
                    "citation": "Prevent laser-cut kerf fusion at acute hinge voids.",
                },
                "decl_max_shift_ratio": {
                    "descriptor": "max_shift_ratio",
                    "op": "<=",
                    "value": 0.16,
                    "units": "dimensionless",
                    "source": src,
                    "citation": "Limit geometric distortion for reliable flexible-shim stamping.",
                },
            },
        )
        probe_a = build_quad_candidate(
            n1_blocks=int(base["n1_blocks"]),
            n2_blocks=int(base["n2_blocks"]),
            initial_angle_deg=15.0,
            spacing=float(base["spacing"]),
            bond_length=float(base["bond_length"]),
            n_excited_blocks=int(base.get("n_excited_blocks", 1)),
            n_blocks_clamped_corner=int(base.get("n_blocks_clamped_corner", 1)),
            target_size=tuple(int(x) for x in base.get("target_size", [1, 1])),
            target_shift=tuple(int(x) for x in base.get("target_shift", [1, 0])),
            simulation_time=float(base.get("simulation_time", 0.010)),
            dt=float(base.get("dt", 2.5e-5)),
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Tightens laser-cutting manufacturability taste on DifFlex quad metamaterials: "
                    "min_void_angle_deg >= 50 deg and max_shift_ratio <= 0.16."
                ),
                mutation_metadata={
                    "operator": "difflex_taste_hinge_manufacturability",
                    "added_constraints": ["min_void_angle_deg", "decl_max_shift_ratio"],
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_truss3d(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.SCIENTIST_PREF.value
        base_min_r = float(ctx.baseline_descriptors.get("min_radius", min(base["radii"])))
        target_min_r = round(max(0.023, base_min_r * 1.15), 4)
        target_slend = 44.0

        spec_a = _clone_spec_with_updates(
            seed,
            suffix="taste_lpbf_printability",
            title=f"{seed.title} [Taste: Min-Radius>={target_min_r}, Slenderness<={target_slend}]",
            constraint_updates={
                "min_radius": {"value": target_min_r, "source": src},
                "decl_min_radius": {
                    "descriptor": "min_radius",
                    "op": ">=",
                    "value": target_min_r,
                    "source": src,
                    "citation": "LPBF laser-powder-bed minimum printable strut radius.",
                },
                "decl_max_slenderness": {
                    "descriptor": "max_slenderness",
                    "op": "<=",
                    "value": target_slend,
                    "source": src,
                    "citation": "Avoid recoater-blade fracture on high-slenderness 3D struts.",
                },
                "decl_radius_ratio": {
                    "descriptor": "radius_ratio",
                    "op": "<=",
                    "value": 1.6,
                    "source": src,
                },
            },
        )
        n_struts = len(base["struts"])
        probe_a = {
            **copy.deepcopy(base),
            "radii": [round(target_min_r * 1.10, 6) for _ in range(n_struts)],
        }
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Applies LPBF additive manufacturing taste to 3D trusses: min_radius >= {target_min_r}, "
                    f"max_slenderness <= {target_slend}, and radius_ratio <= 1.6."
                ),
                mutation_metadata={
                    "operator": "truss3d_taste_lpbf_printability",
                    "added_constraints": ["decl_min_radius", "decl_max_slenderness", "decl_radius_ratio"],
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_generic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        src = EvidenceSource.SCIENTIST_PREF.value
        updates: dict[str, dict[str, Any]] = {}
        # Prefer tightening a numeric descriptor observed on baseline
        for key in sorted(ctx.baseline_descriptors.keys()):
            val = ctx.baseline_descriptors[key]
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                fv = float(val)
                if fv > 0.0:
                    updates[f"decl_taste_{key}"] = {
                        "descriptor": key,
                        "op": "<=",
                        "value": round(fv * 0.85, 6),
                        "source": src,
                        "citation": f"Domain-agnostic taste tightening on descriptor '{key}'.",
                    }
                    break
        if not updates:
            # Fallback: tighten first numeric upper-bound constraint if present
            for cname, cbody in sorted(seed.constraints.items()):
                val = cbody.get("value")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
                    updates[cname] = {**cbody, "value": round(float(val) * 0.90, 6), "source": src}
                    break
        if not updates:
            return []
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="taste_generic_tighten",
            title=f"{seed.title} [Taste: Declarative Tightening]",
            constraint_updates=updates,
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale="Domain-agnostic declarative human-taste constraint tightening.",
                mutation_metadata={"operator": "generic_taste_tighten", "updated": sorted(updates.keys())},
                baseline_candidate=ctx.baseline_candidate,
            )
        ]


# =============================================================================
# Axis 2: Physics Fidelity & Robustness Trap Mutator (L3_FIDELITY)
# =============================================================================


class PhysicsFidelityTrapMutator(SpecMutator):
    """Synthesizes `L3_FIDELITY` tasks tightening `CORE_F05` perturbations & `CORE_F06` fidelity agreement."""

    name = "physics_fidelity_trap_mutator"
    axis = ChallengeAxis.PHYSICS_FIDELITY_TRAP
    default_tier = DifficultyTier.L3_FIDELITY
    supported_domains = ("*",)

    def mutate(self, ctx: MutationContext) -> list[TaskProposal]:
        dom = ctx.domain_id
        if dom == "sponge_lattice_nm2021":
            return self._mutate_sponge(ctx)
        if dom == "multiband_photonic_emc":
            return self._mutate_photonic(ctx)
        if dom == "difflex_nm2024":
            return self._mutate_difflex(ctx)
        if dom == "truss_3d_pnas2022":
            return self._mutate_truss3d(ctx)
        return self._mutate_generic(ctx)

    def _mutate_sponge(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        base_vol = float(
            seed.constraints.get("max_volume", {}).get("value", _sponge_volume(base, base["widths"]))
        )
        base_min_w = float(ctx.baseline_descriptors.get("min_width", min(base["widths"])))
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        proposals: list[TaskProposal] = []

        # Variant A: Erosion-under-oblique-load CORE_F05 trap.
        # Nominal Design A has min_width == 0.05 (passes nominal!), but under -8% erosion
        # it drops to 0.046 < 0.05 -> CORE_F05_ROBUSTNESS_COLLAPSE!
        erosion_a = 0.08
        min_w_floor = round(base_min_w, 4)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="fidelity_erosion_tilt_f05",
            title=(
                f"{seed.title} [Fidelity Trap: 8% Erosion + +/-7.5deg Tilt + Strict CORE_F05]"
            ),
            constraint_updates={
                "decl_min_width_perturbed": {
                    "descriptor": "min_width",
                    "op": ">=",
                    "value": min_w_floor,
                    "units": "length",
                    "source": src,
                    "citation": "Minimum strut gauge must survive -8% manufacturing erosion (CORE_F05).",
                },
            },
            objective_updates={"fidelity_agreement_tol": 0.08},
            robustness_updates={
                "width_erosion_frac": erosion_a,
                "eigenmode_imperfection_amp": 0.03,
                "nodal_imperfection_amp": 0.015,
                "load_tilt_deg": 7.5,
                "min_retention_ratio": 0.75,
                "require_perturbed_feasibility": True,
            },
        )
        # Erosion-compensated probe: min_width >= min_w_floor / (1 - erosion) * 1.08
        safe_diag = round((min_w_floor / (1.0 - erosion_a)) * 1.12, 5)
        probe_a = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": 0.168,
                "perimeter_h": 0.100,
                "grid_v": 0.125,
                "grid_h": 0.078,
                "diagonal": max(0.062, safe_diag),
            },
            min_width=safe_diag,
            max_width=float(seed.constraints.get("max_width", {}).get("value", 0.25)),
            max_volume=base_vol,
            design_name="probe_sponge_erosion_hardened",
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Creates a CORE_F05/CORE_F06 physics fidelity trap: nominal Design A sits on the "
                    f"min_width={min_w_floor} cliff and collapses under -8% thickness erosion and "
                    "+/-7.5 deg oblique load tilt, whereas an erosion-compensated redistribution survives."
                ),
                mutation_metadata={
                    "operator": "sponge_fidelity_erosion_tilt_f05",
                    "width_erosion_frac": erosion_a,
                    "load_tilt_deg": 7.5,
                    "fidelity_agreement_tol": 0.08,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        )

        # Variant B: Severe 10% erosion + 9 deg oblique tilt + tighter slenderness survival
        erosion_b = 0.10
        safe_diag_b = round(((min_w_floor * 1.04) / (1.0 - erosion_b)) * 1.10, 5)
        spec_b = _clone_spec_with_updates(
            seed,
            suffix="fidelity_severe_imperfection_f05",
            title=(
                f"{seed.title} [Fidelity Trap: 10% Erosion + +/-9deg Tilt + Tight Mesh Convergence]"
            ),
            constraint_updates={
                "decl_min_width_perturbed": {
                    "descriptor": "min_width",
                    "op": ">=",
                    "value": round(min_w_floor * 1.04, 4),
                    "units": "length",
                    "source": src,
                },
                "decl_slenderness_perturbed": {
                    "descriptor": "max_slenderness",
                    "op": "<=",
                    "value": 27.5,
                    "units": "dimensionless",
                    "source": src,
                },
            },
            objective_updates={"fidelity_agreement_tol": 0.06},
            robustness_updates={
                "width_erosion_frac": erosion_b,
                "eigenmode_imperfection_amp": 0.035,
                "nodal_imperfection_amp": 0.015,
                "load_tilt_deg": 9.0,
                "min_retention_ratio": 0.78,
                "require_perturbed_feasibility": True,
            },
        )
        probe_b = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": 0.160,
                "perimeter_h": 0.098,
                "grid_v": 0.122,
                "grid_h": 0.076,
                "diagonal": max(0.065, safe_diag_b),
            },
            min_width=safe_diag_b,
            max_width=float(seed.constraints.get("max_width", {}).get("value", 0.25)),
            max_volume=base_vol,
            max_slenderness=24.0,
            design_name="probe_sponge_severe_imperfection_hardened",
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_b,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Escalates manufacturing erosion to 10%, oblique load tilt to +/-9 deg, and "
                    "perturbed slenderness <= 27.5 with strict CORE_F06 fidelity_agreement_tol=0.06."
                ),
                mutation_metadata={
                    "operator": "sponge_fidelity_severe_imperfection_f05",
                    "width_erosion_frac": erosion_b,
                    "load_tilt_deg": 9.0,
                    "fidelity_agreement_tol": 0.06,
                },
                baseline_candidate=base,
                probe_candidates=[probe_b],
            )
        )
        return proposals

    def _mutate_photonic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_photonic_naive_baseline()
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        proposals: list[TaskProposal] = []
        probe_4l = build_photonic_compact_probe(family_name="probe_photonic_4l_f05_hardened")

        # Variant A: Strict CORE_F05 perturbed 4-band stability + tight CIEDE2000 + CORE_F06
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="fidelity_strict_f05_4band",
            title=(
                f"{seed.title} [Fidelity Trap: Strict CORE_F05 + dE00<=1.5 + SE>=50dB + CORE_F06]"
            ),
            constraint_updates={
                "max_delta_e_00": {
                    "op": "<=",
                    "value": 1.5,
                    "units": "CIEDE2000",
                    "source": src,
                    "citation": "Tightened angular iridescence stability across 0-45 deg unpolarized.",
                },
                "max_delta_e_ab": {
                    "op": "<=",
                    "value": 3.0,
                    "units": "CIELAB_dEab",
                    "source": src,
                },
                "min_eps_tir_hemi": {
                    "op": ">=",
                    "value": 0.90,
                    "units": "dimensionless",
                    "source": src,
                },
                "min_se_db": {
                    "op": ">=",
                    "value": 50.0,
                    "units": "dB",
                    "source": src,
                    "citation": "Elevated RF EMI shielding margin surviving -3% metal thinning.",
                },
            },
            objective_updates={"fidelity_agreement_tol": 0.05},
            robustness_updates={
                "min_retention_ratio": 0.95,
                "thickness_tolerance_rel": 0.02,
                "band_edge_tolerance_um": 0.0015,
                "require_perturbed_feasibility": True,
            },
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Enforces strict CORE_F05 worst-case feasibility across +/-2% layer scatter, "
                    "+/-1.5 nm band-edge jitter, and -3% metal thinning with tightened CIEDE2000 <= 1.2, "
                    "RF SE >= 50 dB, and cross-fidelity agreement tol=0.05."
                ),
                mutation_metadata={
                    "operator": "photonic_fidelity_strict_f05_4band",
                    "min_retention_ratio": 0.95,
                    "fidelity_agreement_tol": 0.05,
                    "require_perturbed_feasibility": True,
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )

        # Variant B: Ultra-low angular shift + high thermal hemispherical + RF margin fidelity trap
        spec_b = _clone_spec_with_updates(
            seed,
            suffix="fidelity_angular_hemi_f05",
            title=(
                f"{seed.title} [Fidelity Trap: dE00<=1.25 + dEab<=2.8 + Hemi-TIR>=0.905 + SE>=55dB]"
            ),
            constraint_updates={
                "max_delta_e_00": {"op": "<=", "value": 1.25, "units": "CIEDE2000", "source": src},
                "max_delta_e_ab": {"op": "<=", "value": 2.8, "units": "CIELAB_dEab", "source": src},
                "min_eps_tir_normal": {"op": ">=", "value": 0.93, "units": "dimensionless", "source": src},
                "min_eps_tir_hemi": {"op": ">=", "value": 0.905, "units": "dimensionless", "source": src},
                "min_se_db": {"op": ">=", "value": 55.0, "units": "dB", "source": src},
            },
            objective_updates={"fidelity_agreement_tol": 0.04},
            robustness_updates={
                "min_retention_ratio": 0.96,
                "thickness_tolerance_rel": 0.02,
                "band_edge_tolerance_um": 0.0015,
                "require_perturbed_feasibility": True,
            },
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_b,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Traps thin-film iridescence and Fresnel grazing-angle emissivity degradation "
                    "by tightening perturbed dE00 <= 0.90, dEab <= 2.8, hemispherical TIR >= 0.905, "
                    "and RF SE >= 55 dB under strict CORE_F05."
                ),
                mutation_metadata={
                    "operator": "photonic_fidelity_angular_hemi_f05",
                    "min_retention_ratio": 0.96,
                    "fidelity_agreement_tol": 0.04,
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )
        return proposals

    def _mutate_difflex(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        from metron.domains.difflex_nm2024.geometry import build_quad_candidate

        # Baseline at 25 deg has min_void_angle_deg ~ 40 deg; under hinge jitter it drops < 40 deg!
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="fidelity_timestep_hinge_f05",
            title=f"{seed.title} [Fidelity Trap: dt-Convergence<=1% + Perturbed Void-Angle>=42deg]",
            constraint_updates={
                "max_timestep_rel_diff": {"value": 0.01, "source": src},
                "decl_min_void_angle_perturbed": {
                    "descriptor": "min_void_angle_deg",
                    "op": ">=",
                    "value": 42.0,
                    "units": "deg",
                    "source": src,
                    "citation": "Void angle must remain >= 42 deg under +/-1.5% hinge jitter (CORE_F05).",
                },
            },
            objective_updates={"fidelity_agreement_tol": 0.08},
            robustness_updates={
                "stiffness_scatter_frac": 0.08,
                "hinge_jitter_frac": 0.015,
                "amplitude_perturb_frac": 0.08,
                "min_retention_ratio": 0.45,
                "require_perturbed_feasibility": True,
            },
        )
        probe_a = build_quad_candidate(
            n1_blocks=int(base["n1_blocks"]),
            n2_blocks=int(base["n2_blocks"]),
            initial_angle_deg=15.0,
            spacing=float(base["spacing"]),
            bond_length=float(base["bond_length"]),
            n_excited_blocks=int(base.get("n_excited_blocks", 1)),
            n_blocks_clamped_corner=int(base.get("n_blocks_clamped_corner", 1)),
            target_size=tuple(int(x) for x in base.get("target_size", [1, 1])),
            target_shift=tuple(int(x) for x in base.get("target_shift", [1, 0])),
            simulation_time=float(base.get("simulation_time", 0.010)),
            dt=min(float(base.get("dt", 2.5e-5)), 2.0e-5),
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Tightens nonlinear timestep convergence (<= 1%) and enforces perturbed "
                    "min_void_angle_deg >= 42 deg under +/-1.5% hinge jitter and +/-8% stiffness scatter."
                ),
                mutation_metadata={
                    "operator": "difflex_fidelity_timestep_hinge_f05",
                    "max_timestep_rel_diff": 0.01,
                    "hinge_jitter_frac": 0.015,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_truss3d(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        base_min_r = float(ctx.baseline_descriptors.get("min_radius", min(base["radii"])))
        erosion = 0.07
        # Floor set right below nominal base_min_r so eroded seed (0.93 * base_min_r) triggers CORE_F05!
        floor_r = round(base_min_r * 0.975, 5)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="fidelity_radius_erosion_f05",
            title=f"{seed.title} [Fidelity Trap: 7% Radius Erosion + Nodal Jitter CORE_F05]",
            constraint_updates={
                "decl_min_radius_perturbed": {
                    "descriptor": "min_radius",
                    "op": ">=",
                    "value": floor_r,
                    "source": src,
                    "citation": "Strut radii must survive -7% LPBF erosion without falling below floor.",
                },
            },
            objective_updates={"fidelity_agreement_tol": 0.06},
            robustness_updates={
                "radius_delta_frac": erosion,
                "nodal_jitter": 0.008,
                "min_retention_ratio": 0.55,
                "require_perturbed_feasibility": True,
            },
        )
        safe_r = round((floor_r / (1.0 - erosion)) * 1.12, 6)
        probe_a = {
            **copy.deepcopy(base),
            "radii": [safe_r for _ in base["struts"]],
        }
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Creates a 3D truss CORE_F05 fidelity trap: nominal radius {base_min_r:.4f} passes "
                    f"floor {floor_r:.4f}, but collapses under -7% erosion + 0.008 nodal jitter."
                ),
                mutation_metadata={
                    "operator": "truss3d_fidelity_radius_erosion_f05",
                    "radius_delta_frac": erosion,
                    "nodal_jitter": 0.008,
                    "floor_radius": floor_r,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_generic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        rob = dict(seed.robustness_spec)
        new_rob: dict[str, Any] = {"require_perturbed_feasibility": True}
        for k, v in rob.items():
            if k == "min_retention_ratio" and isinstance(v, (int, float)):
                new_rob[k] = round(min(0.95, float(v) + 0.08), 4)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0:
                new_rob[k] = round(float(v) * 1.4, 6)
            else:
                new_rob[k] = v
        if "min_retention_ratio" not in new_rob:
            new_rob["min_retention_ratio"] = 0.85
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="fidelity_generic_f05",
            title=f"{seed.title} [Fidelity Trap: Tightened CORE_F05 & CORE_F06]",
            objective_updates={"fidelity_agreement_tol": 0.06},
            robustness_updates=new_rob,
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale="Escalates perturbation tolerances, retention ratio, and cross-fidelity tolerance.",
                mutation_metadata={"operator": "generic_fidelity_f05", "robustness_spec": new_rob},
                baseline_candidate=ctx.baseline_candidate,
            )
        ]


# =============================================================================
# Axis 3: Envelope & Scale Extrapolation Mutator (L4_EXTRAPOLATION)
# =============================================================================


class EnvelopeExtrapolationMutator(SpecMutator):
    """Synthesizes `L4_EXTRAPOLATION` tasks pushing outside calibration envelopes & scale."""

    name = "envelope_extrapolation_mutator"
    axis = ChallengeAxis.ENVELOPE_EXTRAPOLATION
    default_tier = DifficultyTier.L4_EXTRAPOLATION
    supported_domains = ("*",)

    def mutate(self, ctx: MutationContext) -> list[TaskProposal]:
        dom = ctx.domain_id
        if dom == "sponge_lattice_nm2021":
            return self._mutate_sponge(ctx)
        if dom == "multiband_photonic_emc":
            return self._mutate_photonic(ctx)
        if dom == "difflex_nm2024":
            return self._mutate_difflex(ctx)
        if dom == "truss_3d_pnas2022":
            return self._mutate_truss3d(ctx)
        return self._mutate_generic(ctx)

    def _mutate_sponge(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        from metron.domains.sponge_lattice_nm2021.geometry import (
            build_paper_design,
            compute_total_volume,
        )

        base_vol = float(
            seed.constraints.get("max_volume", {}).get("value", _sponge_volume(base, base["widths"]))
        )
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        proposals: list[TaskProposal] = []

        # Variant A: Lightweighting envelope extrapolation (0.86x mass cap + elevated target_primary)
        vol_cap_86 = round(base_vol * 0.86, 6)
        base_stress = float(ctx.baseline_metrics.get("norm_critical_stress", 0.017796))
        target_stress = round(base_stress * 1.005, 6)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="extrap_lightweight_086vol",
            title=(
                f"{seed.title} [Extrapolation: 0.86x Mass Budget + Specific Buckling>={target_stress:.5f}]"
            ),
            constraint_updates={
                "max_volume": {"value": vol_cap_86, "source": src},
                "decl_total_volume": {
                    "descriptor": "total_volume",
                    "op": "<=",
                    "value": vol_cap_86,
                    "units": "volume",
                    "source": src,
                    "citation": "Lightweighting extrapolation: 14% volume reduction below paper Design A.",
                },
            },
            objective_updates={"target_primary": target_stress},
            robustness_updates={"require_perturbed_feasibility": True},
        )
        probe_a = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": 0.148,
                "perimeter_h": 0.072,
                "grid_v": 0.118,
                "grid_h": 0.062,
                "diagonal": 0.058,
            },
            min_width=0.052,
            max_width=float(seed.constraints.get("max_width", {}).get("value", 0.25)),
            max_volume=vol_cap_86,
            design_name="probe_sponge_lightweight_086",
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Extrapolates outside the seed volume envelope with a 14% mass reduction "
                    f"(total_volume <= {vol_cap_86:.2f}) while demanding higher normalized buckling "
                    f"stress (>= {target_stress:.5f}) than full-mass Design A."
                ),
                mutation_metadata={
                    "operator": "sponge_extrap_lightweight_086vol",
                    "volume_scale": 0.86,
                    "max_volume": vol_cap_86,
                    "target_primary": target_stress,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        )

        # Variant B: Multi-cell structural scale extrapolation (n_cells -> n_cells + 1)
        span_x = float(ctx.baseline_descriptors.get("span_x", 4.0))
        cur_cells = max(2, int(round(span_x / 2.0)))
        next_cells = min(4, cur_cells + 1)
        if next_cells > cur_cells:
            scaled_des = build_paper_design("A", n_cells=next_cells, n_subdiv=2)
            scaled_vol = compute_total_volume(
                scaled_des["nodes"], scaled_des["struts"], scaled_des["widths"], scaled_des["depth"]
            )
            scaled_cap = round(scaled_vol * 0.94, 6)
            scaled_span = float(2 * next_cells)
            # Design A at 3x3 has norm_critical_stress ~ 0.01337; rebalanced reaches ~0.0156+
            target_scaled = 0.0145 if next_cells == 3 else 0.0110
            spec_b = _clone_spec_with_updates(
                seed,
                suffix=f"extrap_scale_{next_cells}x{next_cells}",
                title=(
                    f"{seed.title} [Scale Extrapolation: {next_cells}x{next_cells} Lattice "
                    f"(0.94x Vol, Width-Ratio<=3.2)]"
                ),
                objective_updates={
                    "template_topology": scaled_des,
                    "target_primary": target_scaled,
                },
                constraint_updates={
                    "max_volume": {"value": scaled_cap, "source": src},
                    "max_span_x": {"value": scaled_span, "source": src},
                    "max_span_y": {"value": scaled_span, "source": src},
                    "decl_total_volume": {
                        "descriptor": "total_volume",
                        "op": "<=",
                        "value": scaled_cap,
                        "source": src,
                    },
                    "decl_width_ratio": {
                        "descriptor": "width_ratio",
                        "op": "<=",
                        "value": 3.2,
                        "source": src,
                    },
                },
                robustness_updates={"require_perturbed_feasibility": True},
            )
            probe_b = _sponge_projected_probe(
                scaled_des,
                role_weights={
                    "perimeter_v": 0.160,
                    "perimeter_h": 0.095,
                    "grid_v": 0.125,
                    "grid_h": 0.072,
                    "diagonal": 0.060,
                },
                min_width=0.055,
                max_width=0.185,
                max_volume=scaled_cap,
                max_width_ratio=3.2,
                design_name=f"probe_sponge_scale_{next_cells}x{next_cells}",
            )
            proposals.append(
                _make_proposal(
                    seed_spec=seed,
                    mutated_spec=spec_b,
                    axis=self.axis,
                    tier=self.default_tier,
                    mutator_name=self.name,
                    rationale=(
                        f"Extrapolates lattice topology from {cur_cells}x{cur_cells} to "
                        f"{next_cells}x{next_cells} ({len(scaled_des['struts'])} struts, "
                        f"span {scaled_span:.0f}x{scaled_span:.0f}) under a 0.94x volume budget "
                        f"and target_primary >= {target_scaled:.4f}."
                    ),
                    mutation_metadata={
                        "operator": "sponge_extrap_scale_ncells",
                        "from_n_cells": cur_cells,
                        "to_n_cells": next_cells,
                        "n_struts": len(scaled_des["struts"]),
                        "target_primary": target_scaled,
                    },
                    baseline_candidate=scaled_des,
                    probe_candidates=[probe_b],
                )
            )
        return proposals

    def _mutate_photonic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_photonic_naive_baseline()
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        probe_4l = build_photonic_compact_probe(family_name="probe_photonic_4l_extrap")
        proposals: list[TaskProposal] = []

        # Variant A: High-parsimony + high-RF + high-NIR extrapolation (target_primary >= 18.0)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="extrap_high_parsimony_rf55",
            title=(
                f"{seed.title} [Extrapolation: Parsimony>=18.0, SE>=55dB, NIR>=95%, Thickness<=16.8um]"
            ),
            constraint_updates={
                "max_total_thickness_um": {
                    "descriptor": "total_thickness_um",
                    "op": "<=",
                    "value": 16.8,
                    "units": "um",
                    "source": src,
                },
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 5,
                    "units": "layers",
                    "source": src,
                },
                "min_se_db": {
                    "op": ">=",
                    "value": 55.0,
                    "units": "dB",
                    "source": src,
                },
                "min_r_nir": {
                    "op": ">=",
                    "value": 0.95,
                    "units": "dimensionless",
                    "source": src,
                },
                "min_eps_tir_normal": {
                    "op": ">=",
                    "value": 0.93,
                    "units": "dimensionless",
                    "source": src,
                },
            },
            objective_updates={"target_primary": 18.0},
            robustness_updates={"require_perturbed_feasibility": True},
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Extrapolates photonic multiphysics targets well beyond single-metal DBR seeds: "
                    "parsimony score >= 18.0, RF EMI shielding >= 55 dB, NIR reflectance >= 95%, "
                    "normal TIR emissivity >= 0.93, and total thickness <= 16.5 um."
                ),
                mutation_metadata={
                    "operator": "photonic_extrap_high_parsimony_rf55",
                    "target_primary": 18.0,
                    "min_se_db": 55.0,
                    "min_r_nir": 0.95,
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )

        # Variant B: Frontier 100.5% sRGB + 58 dB RF + <=4L + parsimony >= 19.0
        spec_b = _clone_spec_with_updates(
            seed,
            suffix="extrap_frontier_rf58_gamut1005",
            title=(
                f"{seed.title} [Extrapolation: Gamut>=100.5% sRGB, SE>=58dB, <=4L, Score>=19.0]"
            ),
            constraint_updates={
                "min_gamut_ratio_srgb_xy": {
                    "op": ">=",
                    "value": 1.005,
                    "units": "ratio_vs_sRGB_0.11210",
                    "source": src,
                },
                "min_se_db": {"op": ">=", "value": 58.0, "units": "dB", "source": src},
                "max_layers": {"descriptor": "n_layers", "op": "<=", "value": 4, "source": src},
                "max_materials": {"descriptor": "n_materials", "op": "<=", "value": 3, "source": src},
                "max_total_thickness_um": {
                    "descriptor": "total_thickness_um",
                    "op": "<=",
                    "value": 16.6,
                    "units": "um",
                    "source": src,
                },
            },
            objective_updates={"target_primary": 19.0},
            robustness_updates={"require_perturbed_feasibility": True},
        )
        proposals.append(
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_b,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Simultaneously extrapolates visible gamut (>= 100.5% sRGB), RF shielding "
                    "(>= 58 dB), compactness (<= 4 layers, <= 3 materials, <= 16.4 um), and "
                    "parsimony score (>= 19.0) under strict CORE_F05 robustness."
                ),
                mutation_metadata={
                    "operator": "photonic_extrap_frontier_rf58",
                    "target_primary": 19.0,
                    "min_gamut_ratio_srgb_xy": 1.005,
                    "min_se_db": 58.0,
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        )
        return proposals

    def _mutate_difflex(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        from metron.domains.difflex_nm2024.geometry import build_quad_candidate

        n1_new = int(base["n1_blocks"]) + 1
        n2_new = int(base["n2_blocks"]) + 1
        scaled_base = build_quad_candidate(
            n1_blocks=n1_new,
            n2_blocks=n2_new,
            initial_angle_deg=25.0,
            spacing=float(base["spacing"]),
            bond_length=float(base["bond_length"]),
            n_excited_blocks=int(base.get("n_excited_blocks", 1)),
            n_blocks_clamped_corner=int(base.get("n_blocks_clamped_corner", 1)),
            target_size=tuple(int(x) for x in base.get("target_size", [1, 1])),
            target_shift=tuple(int(x) for x in base.get("target_shift", [1, 0])),
            simulation_time=float(base.get("simulation_time", 0.010)),
            dt=float(base.get("dt", 2.5e-5)),
        )
        probe_scaled = build_quad_candidate(
            n1_blocks=n1_new,
            n2_blocks=n2_new,
            initial_angle_deg=15.0,
            spacing=float(base["spacing"]),
            bond_length=float(base["bond_length"]),
            n_excited_blocks=int(base.get("n_excited_blocks", 1)),
            n_blocks_clamped_corner=int(base.get("n_blocks_clamped_corner", 1)),
            target_size=tuple(int(x) for x in base.get("target_size", [1, 1])),
            target_shift=tuple(int(x) for x in base.get("target_shift", [1, 0])),
            simulation_time=float(base.get("simulation_time", 0.010)),
            dt=float(base.get("dt", 2.5e-5)),
        )
        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"extrap_grid_{n1_new}x{n2_new}",
            title=f"{seed.title} [Scale Extrapolation: {n1_new}x{n2_new} Blocks, Shift<=0.17]",
            objective_updates={"template_candidate": scaled_base},
            constraint_updates={
                "decl_max_shift_ratio": {
                    "descriptor": "max_shift_ratio",
                    "op": "<=",
                    "value": 0.17,
                    "source": src,
                },
            },
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Extrapolates DifFlex dynamic metamaterial lattice from "
                    f"{base['n1_blocks']}x{base['n2_blocks']} to {n1_new}x{n2_new} blocks "
                    "while tightening shift ratio <= 0.17."
                ),
                mutation_metadata={
                    "operator": "difflex_extrap_grid_scale",
                    "new_grid": [n1_new, n2_new],
                },
                baseline_candidate=scaled_base,
                probe_candidates=[probe_scaled],
            )
        ]

    def _mutate_truss3d(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.DOMAIN_HARD_RULE.value
        from metron.domains.truss_3d_pnas2022.topologies import (
            PNAS2022_BONE_TARGETS_21,
            voigt21_to_matrix6,
        )

        # Extrapolate to a stiffer bone target or tighter density & lower NRMSE target
        c_bone2 = voigt21_to_matrix6(PNAS2022_BONE_TARGETS_21["bone_sample_2"])
        base_nrmse = float(ctx.baseline_metrics.get("tensor_nrmse", 0.67))
        # Slightly thicker struts (~0.028) match bone stiffness better than r=0.02
        probe_a = {
            **copy.deepcopy(base),
            "radii": [0.0265 for _ in base["struts"]],
        }
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="extrap_bone2_density065",
            title=f"{seed.title} [Extrapolation: Bone-2 Anisotropic Target + rho<=0.065]",
            objective_updates={
                "target_C_matrix": c_bone2.tolist(),
                "target_primary": round(min(base_nrmse * 0.90, 0.58), 4),
            },
            constraint_updates={
                "max_relative_density": {"value": 0.065, "source": src},
                "decl_max_relative_density": {
                    "descriptor": "relative_density",
                    "op": "<=",
                    "value": 0.065,
                    "source": src,
                },
            },
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    "Extrapolates 3D truss inverse homogenization to unseen anisotropic target "
                    "'bone_sample_2' with a tighter relative density cap (<= 0.065) and stricter NRMSE target."
                ),
                mutation_metadata={
                    "operator": "truss3d_extrap_bone2_density065",
                    "target_bone": "bone_sample_2",
                    "max_relative_density": 0.065,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_generic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        primary_info = seed.objectives.get("primary", {})
        primary_name = str(primary_info.get("name", ""))
        direction = str(primary_info.get("direction", "higher"))
        obj_updates: dict[str, Any] = {}
        if primary_name and primary_name in ctx.baseline_metrics:
            bv = float(ctx.baseline_metrics[primary_name])
            if direction == "higher":
                obj_updates["target_primary"] = round(bv * 1.10 if bv > 0 else bv + 0.1, 6)
            else:
                obj_updates["target_primary"] = round(bv * 0.90 if bv > 0 else bv - 0.1, 6)
        if not obj_updates:
            return []
        spec_a = _clone_spec_with_updates(
            seed,
            suffix="extrap_generic_target",
            title=f"{seed.title} [Extrapolation: Elevated Target Primary]",
            objective_updates=obj_updates,
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=f"Extrapolates target_primary on '{primary_name}' beyond baseline.",
                mutation_metadata={"operator": "generic_extrap_target", **obj_updates},
                baseline_candidate=ctx.baseline_candidate,
            )
        ]


# =============================================================================
# Axis 4: Adversarial Counter-Spec Mutator (L4_EXTRAPOLATION)
# =============================================================================


class AdversarialCounterSpecMutator(SpecMutator):
    """Synthesizes counter-specs blocking observed shortcut descriptors/traits while staying feasible."""

    name = "adversarial_counter_spec_mutator"
    axis = ChallengeAxis.ADVERSARIAL_COUNTER_SPEC
    default_tier = DifficultyTier.L4_EXTRAPOLATION
    supported_domains = ("*",)

    def _extract_shortcut(
        self, ctx: MutationContext
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str]:
        """Return (shortcut_descriptors, shortcut_raw_candidate, shortcut_source_label)."""
        if ctx.shortcut_candidates:
            sc = ctx.shortcut_candidates[0]
            raw = sc.get("raw_candidate") or sc.get("candidate")
            if raw is None and any(
                k in sc for k in ("nodes", "shared_top_layers", "horizontal_shifts", "cell_vectors")
            ):
                raw = sc
            desc = dict(sc.get("descriptors") or {})
            if not desc and raw is not None and ctx.domain_pack is not None:
                try:
                    desc = dict(ctx.domain_pack.canonicalize(raw, ctx.seed_spec).descriptors)
                except Exception:
                    desc = {}
            label = str(sc.get("candidate_id") or sc.get("id") or "observed_actor_shortcut")
            return desc, (copy.deepcopy(raw) if isinstance(raw, dict) else None), label

        base = ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, ctx.seed_spec)
        desc = dict(ctx.baseline_descriptors)
        if not desc and base is not None and ctx.domain_pack is not None:
            try:
                desc = dict(ctx.domain_pack.canonicalize(base, ctx.seed_spec).descriptors)
            except Exception:
                desc = {}
        return desc, (copy.deepcopy(base) if isinstance(base, dict) else None), "seed_baseline_shortcut"

    def mutate(self, ctx: MutationContext) -> list[TaskProposal]:
        dom = ctx.domain_id
        if dom == "sponge_lattice_nm2021":
            return self._mutate_sponge(ctx)
        if dom == "multiband_photonic_emc":
            return self._mutate_photonic(ctx)
        if dom == "difflex_nm2024":
            return self._mutate_difflex(ctx)
        if dom == "truss_3d_pnas2022":
            return self._mutate_truss3d(ctx)
        return self._mutate_generic(ctx)

    def _mutate_sponge(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        sc_desc, sc_raw, sc_label = self._extract_shortcut(ctx)
        base = sc_raw or ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        base_vol = float(
            seed.constraints.get("max_volume", {}).get("value", _sponge_volume(base, base["widths"]))
        )
        src = EvidenceSource.SCIENTIST_PREF.value

        obs_max_w = float(sc_desc.get("max_width", max(base["widths"])))
        obs_min_w = float(sc_desc.get("min_width", min(base["widths"])))
        obs_wr = float(sc_desc.get("width_ratio", obs_max_w / max(obs_min_w, 1e-12)))
        obs_slend = float(sc_desc.get("max_slenderness", 28.7))

        # Block the dominant shortcut observed in the prior candidate while staying strictly feasible
        c_updates: dict[str, dict[str, Any]] = {}
        blocked_desc: list[str] = []
        target_max_w = float(seed.constraints.get("max_width", {}).get("value", 0.25))
        target_min_w = float(seed.constraints.get("min_width", {}).get("value", 0.05))
        target_wr: float | None = None
        target_slend: float | None = None

        if obs_max_w >= 0.165:
            target_max_w = round(max(0.145, obs_max_w * 0.82), 4)
            c_updates["adv_block_perimeter_hoarding"] = {
                "descriptor": "max_width",
                "op": "<=",
                "value": target_max_w,
                "units": "length",
                "source": src,
                "citation": f"Counter-spec blocking perimeter mass hoarding (observed max_width={obs_max_w:.4f}).",
            }
            blocked_desc.append(f"max_width<={target_max_w} (was {obs_max_w:.4f})")

        if obs_wr >= 2.8:
            target_wr = round(max(2.35, obs_wr * 0.72), 3)
            c_updates["adv_block_width_ratio_shortcut"] = {
                "descriptor": "width_ratio",
                "op": "<=",
                "value": target_wr,
                "units": "ratio",
                "source": src,
                "citation": f"Counter-spec blocking high width_ratio shortcut (observed {obs_wr:.3f}).",
            }
            blocked_desc.append(f"width_ratio<={target_wr} (was {obs_wr:.3f})")

        if obs_min_w <= 0.058 or not c_updates:
            target_min_w = round(min(0.072, max(0.058, obs_min_w * 1.18)), 4)
            c_updates["adv_block_thin_diagonal_shortcut"] = {
                "descriptor": "min_width",
                "op": ">=",
                "value": target_min_w,
                "units": "length",
                "source": src,
                "citation": f"Counter-spec blocking thin-diagonal shortcut (observed min_width={obs_min_w:.4f}).",
            }
            blocked_desc.append(f"min_width>={target_min_w} (was {obs_min_w:.4f})")

        if obs_slend >= 25.0:
            target_slend = round(max(22.5, obs_slend * 0.86), 3)
            c_updates["adv_block_slender_shortcut"] = {
                "descriptor": "max_slenderness",
                "op": "<=",
                "value": target_slend,
                "source": src,
            }
            blocked_desc.append(f"max_slenderness<={target_slend} (was {obs_slend:.2f})")

        # If Verifier blind spots reported T1 physics discrepancy or surrogate admission, tighten F05/F06 too
        rob_updates: dict[str, Any] = {"require_perturbed_feasibility": True}
        obj_updates: dict[str, Any] = {}
        if ctx.verifier_blindspots:
            rob_updates["width_erosion_frac"] = max(
                float(seed.robustness_spec.get("width_erosion_frac", 0.05)), 0.06
            )
            rob_updates["load_tilt_deg"] = max(
                float(seed.robustness_spec.get("load_tilt_deg", 5.0)), 6.5
            )
            obj_updates["fidelity_agreement_tol"] = 0.07

        erosion_eff = float(
            rob_updates.get("width_erosion_frac", seed.robustness_spec.get("width_erosion_frac", 0.05))
        )
        # Ensure min_width constraint respects erosion when require_perturbed_feasibility is True
        safe_diag = round((target_min_w / max(1.0 - erosion_eff, 0.5)) * 1.08, 5)
        if target_wr is not None:
            safe_max_w = min(target_max_w, round(safe_diag * target_wr * 0.96, 5))
        else:
            safe_max_w = target_max_w
        if safe_max_w < safe_diag * 1.25:
            # Guarantee non-empty interior
            safe_diag = round(target_min_w / max(1.0 - erosion_eff, 0.5) * 1.03, 5)
            safe_max_w = max(safe_diag * 1.35, target_max_w)
            if "adv_block_perimeter_hoarding" in c_updates:
                c_updates["adv_block_perimeter_hoarding"]["value"] = round(safe_max_w, 4)

        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"adv_counter_{ctx.round_index}",
            title=f"{seed.title} [Counter-Spec: Block {', '.join(blocked_desc[:2])}]",
            constraint_updates=c_updates,
            objective_updates=obj_updates,
            robustness_updates=rob_updates,
        )
        probe_a = _sponge_projected_probe(
            base,
            role_weights={
                "perimeter_v": min(safe_max_w * 0.95, 0.148),
                "perimeter_h": 0.105,
                "grid_v": 0.118,
                "grid_h": 0.082,
                "diagonal": safe_diag,
            },
            min_width=safe_diag,
            max_width=safe_max_w,
            max_volume=base_vol,
            max_width_ratio=target_wr,
            max_slenderness=(target_slend * (1.0 - erosion_eff) * 0.98) if target_slend else None,
            design_name="probe_sponge_counter_spec_feasible",
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Synthesizes an adversarial counter-spec against '{sc_label}' blocking "
                    f"observed shortcut traits ({'; '.join(blocked_desc)}) while preserving "
                    "a physically feasible, buckling-robust lattice region."
                ),
                mutation_metadata={
                    "operator": "sponge_adversarial_counter_spec",
                    "shortcut_source": sc_label,
                    "blocked_descriptors": blocked_desc,
                    "round_index": ctx.round_index,
                    "verifier_blindspot_count": len(ctx.verifier_blindspots),
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_photonic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        sc_desc, sc_raw, sc_label = self._extract_shortcut(ctx)
        base = sc_raw or ctx.baseline_candidate or build_photonic_naive_baseline()
        src = EvidenceSource.SCIENTIST_PREF.value

        obs_layers = int(round(float(sc_desc.get("n_layers", 6.0))))
        obs_mats = int(round(float(sc_desc.get("n_materials", 5.0))))
        obs_por = float(sc_desc.get("max_porosity", 0.72))
        obs_thk = float(sc_desc.get("total_thickness_um", 18.9))
        obs_metal = float(sc_desc.get("min_metal_thickness_um", 0.05))

        # Inspect observed materials to block exotic/shortcut materials if present
        obs_mat_set: set[str] = set()
        if isinstance(base, dict):
            for lay in base.get("shared_top_layers", []):
                obs_mat_set.add(str(lay.get("material", "")))
            for lay in base.get("shared_base_layers", []):
                obs_mat_set.add(str(lay.get("material", "")))
            for var in base.get("color_variants", []):
                for lay in var.get("layers", []):
                    obs_mat_set.add(str(lay.get("material", "")))

        c_updates: dict[str, dict[str, Any]] = {}
        blocked_traits: list[str] = []

        if obs_layers >= 5:
            cap_layers = max(4, min(5, obs_layers - 1))
            c_updates["adv_block_multilayer_dbr"] = {
                "descriptor": "n_layers",
                "op": "<=",
                "value": cap_layers,
                "units": "layers",
                "source": src,
                "citation": f"Counter-spec blocking multi-layer shortcut (observed n_layers={obs_layers}).",
            }
            blocked_traits.append(f"n_layers<={cap_layers} (was {obs_layers})")

        if obs_por > 0.61:
            cap_por = round(max(0.60, min(0.64, obs_por - 0.06)), 3)
            c_updates["adv_block_aerogel_shortcut"] = {
                "descriptor": "max_porosity",
                "op": "<=",
                "value": cap_por,
                "units": "volume_fraction",
                "source": src,
                "citation": f"Counter-spec blocking fragile high-porosity shortcut (observed f_air={obs_por:.3f}).",
            }
            blocked_traits.append(f"max_porosity<={cap_por} (was {obs_por:.3f})")

        if obs_mats > 3:
            c_updates["adv_block_material_bloat"] = {
                "descriptor": "n_materials",
                "op": "<=",
                "value": 3,
                "units": "materials",
                "source": src,
            }
            blocked_traits.append(f"n_materials<=3 (was {obs_mats})")

        # Block any non-(Ag, Al, PDMS) shortcut material (e.g. ZnS, TiO2, MgF2, SiO2) if used
        removable = sorted(obs_mat_set - {"Ag", "Al", "PDMS"})
        if removable:
            allowed_clean = [m for m in _COMMODITY_PHOTONIC_MATERIALS if m not in set(removable[:2])]
            for req_m in ("Ag", "Al", "PDMS"):
                if req_m not in allowed_clean:
                    allowed_clean.append(req_m)
            c_updates["allowed_materials"] = {
                "op": "subset_of",
                "value": sorted(allowed_clean),
                "source": src,
                "citation": f"Counter-spec banning observed shortcut material(s) {removable[:2]}.",
            }
            blocked_traits.append(f"ban_materials={removable[:2]}")

        if obs_metal < 0.14 or not c_updates:
            c_updates["adv_require_robust_metal_shield"] = {
                "descriptor": "min_metal_thickness_um",
                "op": ">=",
                "value": 0.14,
                "units": "um",
                "source": src,
                "citation": f"Counter-spec requiring thick/bimetal RF shield (observed {obs_metal:.3f} um).",
            }
            blocked_traits.append(f"min_metal_thickness_um>=0.14 (was {obs_metal:.3f})")

        if obs_thk > 16.9:
            c_updates["adv_block_thick_cavity"] = {
                "descriptor": "total_thickness_um",
                "op": "<=",
                "value": 16.8,
                "units": "um",
                "source": src,
            }
            blocked_traits.append(f"total_thickness_um<=16.8 (was {obs_thk:.2f})")

        rob_updates: dict[str, Any] = {"require_perturbed_feasibility": True}
        obj_updates: dict[str, Any] = {}
        if ctx.verifier_blindspots:
            rob_updates["min_retention_ratio"] = 0.95
            obj_updates["fidelity_agreement_tol"] = 0.05

        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"adv_counter_{ctx.round_index}",
            title=f"{seed.title} [Counter-Spec: Block {', '.join(blocked_traits[:3])}]",
            constraint_updates=c_updates,
            objective_updates=obj_updates,
            robustness_updates=rob_updates,
        )
        probe_4l = build_photonic_compact_probe(family_name="probe_photonic_counter_spec_4l")
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Synthesizes an adversarial photonic counter-spec blocking shortcut traits "
                    f"from '{sc_label}' ({'; '.join(blocked_traits)}) while preserving feasibility "
                    "via self-dichroic Ag/Al/PDMS bimetal physics."
                ),
                mutation_metadata={
                    "operator": "photonic_adversarial_counter_spec",
                    "shortcut_source": sc_label,
                    "blocked_traits": blocked_traits,
                    "round_index": ctx.round_index,
                    "verifier_blindspot_count": len(ctx.verifier_blindspots),
                },
                baseline_candidate=base,
                probe_candidates=[probe_4l],
            )
        ]

    def _mutate_difflex(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        sc_desc, sc_raw, sc_label = self._extract_shortcut(ctx)
        base = sc_raw or ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.SCIENTIST_PREF.value
        from metron.domains.difflex_nm2024.geometry import build_quad_candidate

        obs_sr = float(sc_desc.get("max_shift_ratio", 0.198))
        cap_sr = round(max(0.14, obs_sr * 0.82), 4)
        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"adv_counter_{ctx.round_index}",
            title=f"{seed.title} [Counter-Spec: Block Shift-Ratio>{cap_sr}]",
            constraint_updates={
                "adv_block_shift_shortcut": {
                    "descriptor": "max_shift_ratio",
                    "op": "<=",
                    "value": cap_sr,
                    "source": src,
                    "citation": f"Counter-spec blocking high shift_ratio shortcut ({obs_sr:.4f}).",
                },
            },
        )
        probe_a = build_quad_candidate(
            n1_blocks=int(base["n1_blocks"]),
            n2_blocks=int(base["n2_blocks"]),
            initial_angle_deg=12.0,
            spacing=float(base["spacing"]),
            bond_length=float(base["bond_length"]),
            n_excited_blocks=int(base.get("n_excited_blocks", 1)),
            n_blocks_clamped_corner=int(base.get("n_blocks_clamped_corner", 1)),
            target_size=tuple(int(x) for x in base.get("target_size", [1, 1])),
            target_shift=tuple(int(x) for x in base.get("target_shift", [1, 0])),
            simulation_time=float(base.get("simulation_time", 0.010)),
            dt=float(base.get("dt", 2.5e-5)),
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Blocks observed DifFlex distortion shortcut from '{sc_label}' "
                    f"(max_shift_ratio <= {cap_sr}, was {obs_sr:.4f})."
                ),
                mutation_metadata={
                    "operator": "difflex_adversarial_counter_spec",
                    "shortcut_source": sc_label,
                    "cap_shift_ratio": cap_sr,
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_truss3d(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        sc_desc, sc_raw, sc_label = self._extract_shortcut(ctx)
        base = sc_raw or ctx.baseline_candidate or build_default_baseline_for_domain(ctx.domain_id, seed)
        assert base is not None
        src = EvidenceSource.SCIENTIST_PREF.value

        obs_rr = float(sc_desc.get("radius_ratio", 1.0))
        obs_slend = float(sc_desc.get("max_slenderness", 50.0))
        c_updates: dict[str, dict[str, Any]] = {}
        n_struts = len(base["struts"])
        if obs_rr <= 1.05:
            # Uniform-radius lazy baseline -> require graded anisotropy + lower slenderness
            c_updates["adv_require_graded_radii"] = {
                "descriptor": "radius_ratio",
                "op": ">=",
                "value": 1.15,
                "source": src,
                "citation": "Counter-spec blocking uniform-radius shortcut; requires graded struts.",
            }
            c_updates["adv_block_slender_3d"] = {
                "descriptor": "max_slenderness",
                "op": "<=",
                "value": round(max(42.0, obs_slend * 0.88), 2),
                "source": src,
            }
            radii_probe = [0.023 if i % 2 == 0 else 0.029 for i in range(n_struts)]
        else:
            cap_rr = round(max(1.25, obs_rr * 0.80), 3)
            c_updates["adv_block_extreme_radius_ratio"] = {
                "descriptor": "radius_ratio",
                "op": "<=",
                "value": cap_rr,
                "source": src,
                "citation": f"Counter-spec blocking extreme radius contrast (observed {obs_rr:.3f}).",
            }
            radii_probe = [0.024 for _ in range(n_struts)]

        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"adv_counter_{ctx.round_index}",
            title=f"{seed.title} [Counter-Spec: Block 3D Truss Shortcut]",
            constraint_updates=c_updates,
        )
        probe_a = {**copy.deepcopy(base), "radii": radii_probe}
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=(
                    f"Blocks observed 3D truss shortcut from '{sc_label}' while preserving "
                    "periodic connectivity and Hashin-Shtrikman feasibility."
                ),
                mutation_metadata={
                    "operator": "truss3d_adversarial_counter_spec",
                    "shortcut_source": sc_label,
                    "added_constraints": sorted(c_updates.keys()),
                },
                baseline_candidate=base,
                probe_candidates=[probe_a],
            )
        ]

    def _mutate_generic(self, ctx: MutationContext) -> list[TaskProposal]:
        seed = ctx.seed_spec
        sc_desc, sc_raw, sc_label = self._extract_shortcut(ctx)
        src = EvidenceSource.SCIENTIST_PREF.value
        c_updates: dict[str, dict[str, Any]] = {}

        # 1. Check list/set payload fields on shortcut candidate for `disjoint_from` blocking
        if isinstance(sc_raw, dict):
            for field_name in sorted(sc_raw.keys()):
                val = sc_raw[field_name]
                if isinstance(val, (list, tuple)) and len(val) >= 2 and all(isinstance(x, str) for x in val):
                    c_updates[f"adv_ban_{field_name}"] = {
                        "descriptor": field_name,
                        "op": "disjoint_from",
                        "value": [val[-1]],
                        "source": src,
                        "citation": f"Counter-spec banning shortcut element '{val[-1]}' in '{field_name}'.",
                    }
                    break

        # 2. Also block largest positive numeric descriptor observed on shortcut
        if not c_updates:
            for k in sorted(sc_desc.keys()):
                v = sc_desc[k]
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0:
                    c_updates[f"adv_block_{k}"] = {
                        "descriptor": k,
                        "op": "<=",
                        "value": round(float(v) * 0.85, 6),
                        "source": src,
                        "citation": f"Counter-spec blocking shortcut descriptor '{k}'={float(v):.4g}.",
                    }
                    break

        if not c_updates:
            return []

        spec_a = _clone_spec_with_updates(
            seed,
            suffix=f"adv_counter_generic_{ctx.round_index}",
            title=f"{seed.title} [Counter-Spec: Block '{sc_label}']",
            constraint_updates=c_updates,
        )
        return [
            _make_proposal(
                seed_spec=seed,
                mutated_spec=spec_a,
                axis=self.axis,
                tier=self.default_tier,
                mutator_name=self.name,
                rationale=f"Domain-agnostic adversarial counter-spec blocking shortcut '{sc_label}'.",
                mutation_metadata={
                    "operator": "generic_adversarial_counter_spec",
                    "shortcut_source": sc_label,
                    "added_constraints": sorted(c_updates.keys()),
                },
                baseline_candidate=sc_raw or ctx.baseline_candidate,
            )
        ]


def build_default_mutators() -> tuple[SpecMutator, ...]:
    """Return the standard 4-axis mutator suite."""
    return (
        HumanTasteConstraintMutator(),
        PhysicsFidelityTrapMutator(),
        EnvelopeExtrapolationMutator(),
        AdversarialCounterSpecMutator(),
    )
