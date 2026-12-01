"""Domain Packs for Cross-Domain Generator v3 (`metron.packs`).

Ships two curated flagship packs (`metamaterials` and `pde_topology`) plus
`generic_domain_context(domain_id, description)` for arbitrary zero-pack open domains.
"""

from __future__ import annotations

from metron.packs.base import (
    DomainContext,
    generic_domain_context,
    get_domain_pack,
    list_domain_packs,
    register_domain_pack,
)
from metron.packs.metamaterials import METAMATERIALS_PACK
from metron.packs.pde_topology import (
    PDE_CATALOG_VERSION,
    PDE_CONVENTIONS,
    PDE_PUBLIC_CONSTANTS_CATALOG,
    PDE_TOPOLOGY_GOLDEN_SEEDS,
    PDE_TOPOLOGY_PACK,
    export_pde_public_constants_json,
    render_pde_constants_python_literal,
)

register_domain_pack(METAMATERIALS_PACK)
register_domain_pack(PDE_TOPOLOGY_PACK)

__all__ = [
    "DomainContext",
    "METAMATERIALS_PACK",
    "PDE_CATALOG_VERSION",
    "PDE_CONVENTIONS",
    "PDE_PUBLIC_CONSTANTS_CATALOG",
    "PDE_TOPOLOGY_GOLDEN_SEEDS",
    "PDE_TOPOLOGY_PACK",
    "export_pde_public_constants_json",
    "generic_domain_context",
    "get_domain_pack",
    "list_domain_packs",
    "register_domain_pack",
    "render_pde_constants_python_literal",
]
