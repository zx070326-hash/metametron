"""Asymmetric Progressive-Disclosure Domain Packs (`metron.packs`)."""

from metron.packs.loader import (
    DEFAULT_PACKS_ROOT,
    GeneratorDomainPack,
    PackMetadata,
    PublicDomainPack,
    discover_packs,
    generic_generator_pack,
    load_generator_pack,
    load_pack_script,
    load_public_pack,
)

# Clean aliases preserving ergonomic imports in generator modules
DomainContext = GeneratorDomainPack
generic_domain_context = generic_generator_pack

__all__ = [
    "DEFAULT_PACKS_ROOT",
    "DomainContext",
    "GeneratorDomainPack",
    "PackMetadata",
    "PublicDomainPack",
    "discover_packs",
    "generic_domain_context",
    "generic_generator_pack",
    "load_generator_pack",
    "load_pack_script",
    "load_public_pack",
]
