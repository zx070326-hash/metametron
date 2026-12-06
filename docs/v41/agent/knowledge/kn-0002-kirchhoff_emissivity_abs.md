# Bound card: Kirchhoff (thermal radiation)

Statement: spectral directional emissivity = absorptivity, both ≤ 1. Executable: `bounds.kirchhoff_ok`.
Assumptions: linear, reciprocal, thermal_equilibrium. Dropping reciprocity (magneto-optical media) allows
emissivity ≠ absorptivity (Zhu & Fan, PRB 90, 220301(R), 2014). Needs a nonreciprocal (gyrotropic) solver;
frontier only for now.
