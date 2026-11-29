---
name: beat-the-paper-protocol
description: Five anti-cheating rules and three-track Scientist Checkpoint protocol for dry-lab Beat-the-Paper design challenges.
---

# Beat-the-Paper & Scientist-in-the-Loop Protocol

## Five Mandatory Rules Before Claiming Superiority Over a Published Paper

1. **Rule 1 — Reproduction Calibration Gate & Sealed Anchors**:
   - Never compare your local solver output directly against numbers printed in a PDF. First reconstruct the paper's original design and re-evaluate it on the frozen Zone C Reference Oracle. Only proceed if reproduction error is within declared tolerance.
   - In `agent` MCP mode, `check_beat_the_paper` requires a Zone-C-sealed `anchor_id` pre-registered in SQLite (`anchor_register` is scientist-only); caller-supplied raw anchor floats are rejected under P1.
2. **Rule 2 — Paper-Original vs Paper-Twin & Multi-Fidelity `claim_scope`**:
   - `paper_original` (anonymized spec) establishes same-oracle dry-lab design superiority; `paper_twin` (perturbed target/constraints + hidden factors L1–L5) establishes zero-contamination generalization.
   - `claim_scope` explicitly distinguishes `"high_fidelity_verified_beat"` (verified at `high_fidelity` / `independent_external` / `experimental`, rank `>= 3`) from `"reduced_order_reference_beat"` (rank `< 3`).
3. **Rule 3 — Strict-Parity (`Track_S`) vs Expanded-DOF (`Track_E`)**:
   - Never relax material, thickness, mass/volume, or minimum-feature constraints silently. Any expanded DOF must be declared under `Track_E` and never reported as `Track_S`.
   - `spec_amend` is an out-of-band human scientist action (`metron spec amend` or `--role scientist` MCP) and is NOT exposed on `agent` MCP.
4. **Rule 4 — Strict `ADMITTED` + Pareto Dominance + Multi-Fidelity Anti-Cherry-Picking (`CORE_F06`)**:
   - Requires a genuine Zone C `evaluation` record minted by `REFERENCE_ORACLE` with strict `ADMITTED` status (`ADMITTED_BOUNDED` from forged tools and arbitrary `journal_record` nodes cannot settle Beat-the-Paper).
   - Primary objective beat beyond numerical margin + zero degradation on all secondary metrics + worst-case perturbed performance `>=` paper baseline.
   - **Anti-Cherry-Picking (`CORE_F06`)**: If any higher-fidelity evaluation exists for the same candidate and fails or triggers `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`, `check_beat_the_paper` is blocked regardless of which lower-fidelity `record_id` is submitted.
5. **Rule 5 — Never Optimize RSI Against the Sealed Challenge Suite**:
   - Use only `burnt_dev` tasks for development; freeze configuration before running sealed challenge tasks.

## Scientist Checkpoints (3 Orthogonal Tracks)

- **Track A (`metron spec amend` / scientist MCP)**: Out-of-band human-signed constraint amendments creating a new `spec_digest` with explicit `EvidenceSource`.
- **Track B (`diagnostic_critique`)**: Mechanism feedback strictly confined to `diagnostic` regime (never propagates admission).
- **Track C (`create_blind_packet` / `record_blind_judgment`)**: Source-blind pairwise ranking and structured rejection tags (`infeasible`, `robustness_fragile`, `missing_mechanism`, `pareto_imbalanced`, `acceptable`).
