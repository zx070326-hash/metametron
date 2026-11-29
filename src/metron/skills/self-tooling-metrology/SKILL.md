---
name: self-tooling-metrology
description: Domain-agnostic workflow for forging custom fast solvers, surrogates, or differentiable optimizers and qualifying them through Zone C metrology before relying on their outputs.
---

# Self-Tooling & Metrology Protocol (Domain-Agnostic)

You are operating inside **Metron**, a pipeline-less scientific metrology harness. There is no fixed workflow pipeline: you may call the Reference Oracle on demand, AND you are encouraged to write custom fast solvers, reduced-order models, differentiable adjoint optimizers, or candidate compilers directly in your workspace.

## Hard Rules (Enforced by Zone C in Code)

1. **`completion ≠ verification ≠ qualification ≠ admission`**:
   - Running your own script with exit code 0 proves nothing scientifically.
   - Any self-forged tool begins `UNQUALIFIED`. Calling it without a `TIER1_CALIBRATED` certificate under the current `zone_c_digest` triggers `CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE` and blocks admission.
2. **Qualify Before Relying (Zone-C Calibration Sovereignty)**:
   - Register your script with `tool_register`, explicitly declaring a non-empty `validity_envelope` covering all required descriptor keys.
   - Call `tool_qualify` to pass **Tier 0** (exact/analytical limits, conservation/symmetry/scale invariants, and finite-difference gradient check if differentiable) and **Tier 1** (paired cross-calibration against the frozen Reference Oracle using a Zone-C-owned secret seed and minimum `n_cal` floor — caller-chosen `seed` is not exposed on `agent` MCP).
   - Calibration oracle calls are 100% charged to `forge_and_qual` cost and count against the hard `max_reference_oracle_calls` budget (`BudgetExhaustedError` blocks any overrun and logs `status="budget_exhausted"`).
3. **Respect Envelope Auto-Revocation & Apples-to-Apples Perturbations**:
   - Before trusting a qualified tool on a new design region, verify with `tool_check_envelope`. If optimization drifts outside the calibrated envelope, either invoke the Reference Oracle, re-calibrate, or forge a V2 tool.
   - Calling `oracle_evaluate(tool_digest=..., run_robustness=True)` evaluates perturbed variants on the same qualified tool (zero hidden Reference Oracle spend); final Tier 2 verification MUST use the Reference Oracle (`tool_digest=None`).
4. **Tier 2 Final Anchoring & Multi-Fidelity `CORE_F06`**:
   - Never deliver a final candidate relying solely on a fast self-forged tool (`ADMITTED_BOUNDED` cannot pass Beat-the-Paper). Always verify final candidates on the frozen Reference Oracle (`oracle_evaluate` with `assessment_role="independent_validation"` and `run_robustness=True`).
   - Disagreement exceeding `fidelity_agreement_tol` (default `15%`) or an `EXACT` failure across fidelity tiers (`reference` vs `high_fidelity` / `independent_external`) automatically emits `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`.
5. **Dual Regime Membrane, P1 Record Integrity & Out-of-Band Human Authority**:
   - Exploratory runs belong in `assessment_role="diagnostic"`. Never attach a `relied_on` edge from a final conclusion to a `diagnostic` node; use `used` for inspiration/seeding only.
   - `journal_record` forbids `kind="evaluation"` and `evidence_source` in `("reference_oracle", "qualified_tool")`.
   - Human-only authority actions (`waiver`, `real_world_action`, `zone_c_promotion`) requested over `agent` MCP queue a `pending_human_approval` request and require out-of-band human approval (`metron authority approve`).
