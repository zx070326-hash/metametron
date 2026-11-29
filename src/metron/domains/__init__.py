"""Pluggable DomainPack registry (Layer 2) with lazy imports for fast CLI/MCP startup.

Core modules NEVER import this package.
"""

from __future__ import annotations

from metron.core.spi import DomainPack, DomainRegistry


def _load_structural_truss_2d() -> DomainPack:
    from metron.domains.structural_truss_2d.pack import StructuralTruss2DPack

    return StructuralTruss2DPack()


def _load_sponge_lattice_nm2021() -> DomainPack:
    from metron.domains.sponge_lattice_nm2021.pack import SpongeLatticeNM2021Pack

    return SpongeLatticeNM2021Pack()


def _load_truss_3d_pnas2022() -> DomainPack:
    from metron.domains.truss_3d_pnas2022.pack import Truss3DPNAS2022Pack

    return Truss3DPNAS2022Pack()


def _load_scale_rich_nature2026() -> DomainPack:
    from metron.domains.scale_rich_nature2026.pack import ScaleRichNature2026Pack

    return ScaleRichNature2026Pack()


def _load_difflex_nm2024() -> DomainPack:
    from metron.domains.difflex_nm2024.pack import DifFlexNM2024Pack

    return DifFlexNM2024Pack()


def _load_multiband_photonic_emc() -> DomainPack:
    from metron.domains.multiband_photonic_emc.pack import MultibandPhotonicEMCPack

    return MultibandPhotonicEMCPack()


def get_default_registry() -> DomainRegistry:
    reg = DomainRegistry()
    reg.register("structural_truss_2d", _load_structural_truss_2d)
    reg.register("sponge_lattice_nm2021", _load_sponge_lattice_nm2021)
    reg.register("truss_3d_pnas2022", _load_truss_3d_pnas2022)
    reg.register("scale_rich_nature2026", _load_scale_rich_nature2026)
    reg.register("difflex_nm2024", _load_difflex_nm2024)
    reg.register("multiband_photonic_emc", _load_multiband_photonic_emc)
    return reg
