"""Multiband Photonic + Thermal + RF EMC Inverse-Design DomainPack (DomainPack #6).

Real-world ultra-broadband multiphysics inverse design (0.28 um -> 25 um -> 0.08-6 GHz):
- Visible structural color (380-780 nm, >=100% sRGB gamut, angle-stable 0-45 deg DeltaE <= 3)
- Solar reflection (0.28-2.5 um AM1.5G, R_solar >= 0.80, R_NIR >= 0.90)
- Thermal IR radiative cooling (2.5-25 um at 60 C / 333.15 K, eps_TIR >= 0.90)
- RF/microwave electromagnetic shielding (0.08-6 GHz, SE_min >= 40 dB)
- Structural parsimony minimization (total thickness, functional layers, distinct materials)
"""

from __future__ import annotations

__all__ = ["MultibandPhotonicEMCPack"]


def __getattr__(name: str):
    if name == "MultibandPhotonicEMCPack":
        from metron.domains.multiband_photonic_emc.pack import MultibandPhotonicEMCPack

        return MultibandPhotonicEMCPack
    raise AttributeError(name)

