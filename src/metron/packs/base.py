"""Minimal `DomainContext` protocol and tiny domain-pack registry (`metron.packs.base`).

Allows Generator v3 to target computational metamaterials, physical PDE topology
optimization (`skfem`), or any arbitrary open scientific domain with ZERO pre-built
pack or seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from metron.generator.golden_seeds import GoldenSeed


@dataclass(frozen=True)
class DomainContext:
    """Immutable domain specification injected into Generator v3 auditing & synthesis."""

    domain_id: str
    display_name: str
    auditor_role: str
    synthesizer_role: str
    governing_physics_hint: str
    public_constants: dict[str, Any] = field(default_factory=dict)
    allowed_solvers: tuple[str, ...] = ("numpy", "scipy")
    seeds: tuple[GoldenSeed, ...] = ()
    engine_ids: tuple[str, ...] = ()

    def get_seed(self, seed_id: str) -> GoldenSeed | None:
        for gs in self.seeds:
            if gs.seed_id == seed_id:
                return gs
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "display_name": self.display_name,
            "auditor_role": self.auditor_role,
            "synthesizer_role": self.synthesizer_role,
            "governing_physics_hint": self.governing_physics_hint,
            "has_public_constants": bool(self.public_constants),
            "allowed_solvers": list(self.allowed_solvers),
            "seed_ids": [gs.seed_id for gs in self.seeds],
            "engine_ids": list(self.engine_ids),
        }


def generic_domain_context(
    domain_id: str,
    description: str = "",
    *,
    allowed_solvers: tuple[str, ...] = ("numpy", "scipy", "torch", "torcwa", "skfem"),
) -> DomainContext:
    """Create a zero-pack `DomainContext` for any arbitrary scientific/engineering domain."""
    raw = str(domain_id or "open_scientific_domain").strip()
    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_") or "open_scientific_domain"
    display = raw if (" " in raw or any(ch.isupper() for ch in raw)) else raw.replace("_", " ").title()
    desc_clean = description.strip()
    physics_hint = (
        f"First-principles computational modeling, conservation laws, stability/passivity bounds, "
        f"and realistic manufacturing or operating uncertainty corners for {display}"
        + (f": {desc_clean}" if desc_clean else ".")
    )
    return DomainContext(
        domain_id=slug,
        display_name=display,
        auditor_role=f"senior computational {display.lower()} scientist and numerical physicist",
        synthesizer_role=f"computational {display.lower()} scientist and inverse-design benchmark author",
        governing_physics_hint=physics_hint,
        public_constants={},
        allowed_solvers=tuple(allowed_solvers),
        seeds=(),
        engine_ids=(),
    )


_DOMAIN_PACK_REGISTRY: dict[str, DomainContext] = {}


def register_domain_pack(pack: DomainContext) -> DomainContext:
    """Register a `DomainContext` under its `domain_id`."""
    _DOMAIN_PACK_REGISTRY[pack.domain_id] = pack
    return pack


def get_domain_pack(pack_id: str) -> DomainContext:
    """Retrieve a registered `DomainContext` by `pack_id` (raises `KeyError` if unknown)."""
    key = str(pack_id).strip().lower()
    if key not in _DOMAIN_PACK_REGISTRY:
        raise KeyError(
            f"Unknown domain pack {pack_id!r}. Available: {list_domain_packs()}"
        )
    return _DOMAIN_PACK_REGISTRY[key]


def list_domain_packs() -> tuple[str, ...]:
    """Return sorted IDs of all registered domain packs."""
    return tuple(sorted(_DOMAIN_PACK_REGISTRY.keys()))


__all__ = [
    "DomainContext",
    "generic_domain_context",
    "get_domain_pack",
    "list_domain_packs",
    "register_domain_pack",
]
