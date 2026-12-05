# Metamaterials Generator Synthesis & `CodexTaskAuditor` Rubric (Private)

> **Generator-Only Artifact**: Never mounted into Solver / Harbor `/app/` workspaces.

## Physics & Conservation Audit Checklist
1. **Passivity & Energy Conservation (`self_test()`)**:
   - Every optical/RF/acoustic `TaskOracle` (`verify.py`) MUST verify `0 <= R, T, A <= 1` and `|R + T + A - 1| < 1e-6` across lossless/passive slabs, normal and oblique TE/TM polarizations, and Fresnel/Brewster or Lorentz reciprocity limits.
   - Mechanical lattices MUST verify symmetric positive-definite stiffness matrices, rigid-body zero-energy modes, and consistent Timoshenko/corotational equilibrium.
2. **Causal Dispersion & Public Constant Parity (Track A)**:
   - Every constitutive constant in `verify.py` and `low_fidelity_baseline.py` MUST match `public/assets/materials.json` (`materials_lib.py`) bit-for-bit with zero hidden undocumented coefficients.
   - Ultrathin metals MUST include Fuchs-Sondheimer electron surface scattering; thermochromic `VO2`/`W_VO2` MUST use passive Bruggeman mixing (`Im(eps) >= 0`).
3. **Genuine T1 Multi-Fidelity Discrepancy**:
   - `low_fidelity_baseline.py` must be an honest textbook physical simplification (e.g. bulk Drude, lossless dielectric, normal incidence, 1D effective medium) with real >10% physical discrepancy — NEVER synthetic random noise.
4. **Worst-Case Fabrication Corners & Method Neutrality**:
   - Evaluate correlated & anti-correlated tolerance corners (+/-4–6% thickness/CD/etch drift).
   - Zero internal agent/Metron jargon, zero witness leakage, and valid standalone G1–G5 isolation.
