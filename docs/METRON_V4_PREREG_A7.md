# Metron v4 — pre-registration addendum A7 (v4.4: the law loop; a second domain)

Base: A1–A6 unchanged (A6 sha256 `5334db6e…6d6a`, sealed in 18861b0). Everything below is sealed by the sha256 of this file
(`METRON_V4_PREREG_A7.sha256`), committed before any confirmatory step: the confirmatory court calibration and every LLM
stage. The code, prompts, controls and the mechanical verdict script (`pipelines/v44_verdicts.py`) are fixed by the hashes
in §8 and by the commit that carries this file. Outcomes are appended to the casebook (`docs/v42/casebook.jsonl`, changes
cb-0080 … cb-0088) by the verdict script. Design: `docs/METRON_V44_LAW_LOOP.md`.

## 1. Theory

- **T1 (court soundness).** The commons court admits no false law: an admitted law survives a 5× re-attack with a fresh
  seed, and the court reproduces every control verdict.
- **T2 (the loop turns).** Laws that LLM solvers derive while solving k = 1 tasks are admitted; those tasks move to k = 0;
  a generator anchors new tasks on the new laws (η close to 1) and breaks an assumption of a new law (k ≥ 1); solvers of
  that task derive a law that brings it back to k = 0 (n = 1).
- **T3 (two-sided growth).** The generator's backlog of agent-derived laws goes through the same court; corroboration
  across sides establishes laws; the oblique-TM law kn-0005 is false as stated (hidden assumption, exploration §3).
- **T4 (transfer).** Court, registry, quadrature and coordinates transfer verbatim to planar acoustics; the physics
  (weights, hidden assumptions) must be re-derived; reading the other domain's laws makes solvers state more false laws.

## 2. Changes since A6 (casebook change records, appended with the seal)

| cb | problem | change |
|---|---|---|
| 0080 | ruler_lags_solver | commons law court (`public/scripts/lawcourt.py`), law registry in `public/laws/` |
| 0081 | adversary_exploits_numerics | `quad.py`: stratified fixed-jitter k sampling + spike-halo refinement (infra) |
| 0082 | ruler_lags_solver | registry terms, narrowing, retirement with flagged dependents |
| 0083 | ontology_gap | anchors: k (law distance), η under the tightest applicable law, n (laws needed); gate G8 |
| 0084 | single_domain_architecture | acoustics commons + generator families a1-n01, a2-o01 |
| 0085 | ipc_deadlock | sandbox: one stdout reader + stderr drain per worker (infra) |
| 0086 | law_hidden_assumption | court samplers include μ_∞ < 1 / ε_∞ < 1 (EM) and κ_∞ < 1 / viscous ρ (acoustics) layers |
| 0087 | ruler_lags_agent | generator backlog kn-0005 TE/TM, kn-0013, kn-0016 transcribed verbatim and heard after S1 |
| 0088 | static_library_no_transfer | LLM loop harness `pipelines/v44_loop.py` (claims protocol, G2 stage, gate G1–G4 + G8) |

## 3. Exploration (EXPLORATORY; `docs/v44/exploration/`; scratch outputs in the git-ignored `runs/v44/explore/`)

- Court calibration, seed 101, 300 samples, both domains (`court_cal_*_seed101.json`; the EM run started before P4 was changed and shows that one row as a mismatch; P4h and the P4 narrowing were then heard separately: admitted / falsified -> equivalent): reported in the design doc §8.0
  together with the three exploration findings (quadrature attack, hidden assumption of kn-0005 TM found through the
  acoustic dual — 1.10185 in both domains —, sandbox deadlock). No threshold below was tuned on LLM behaviour: no LLM
  agent has seen a v4.4 workspace.
- Oblique TM law on 247 random nonmagnetic TM stacks (θ 0–85°): max 1.18 among the 27 with a layer ε_∞ < sin²θ, max 1.00001
  among the 220 without; the C1 dry run (backlog on a pack copy) falsified kn-0005 TM (narrowing by `nonmagnetic` tried and failed, 1.81) and
  kn-0013 (2.64); kn-0005 TE corroborated a solver-style TE claim (established), kn-0016 was admitted. kn-0013's static
  form fails when a layer is faster than vacuum at high frequency (81 random stacks with Re √(ε_∞μ_∞) < 1: max 1.23; 319
  without: max 0.98). Control P4 changed from `admitted` to `falsified`; P4h (with `hf_index_ge_1`) added.
- Anchors under commons_0: b2-p05 k = 1 (normal_incidence), b3-p05 k = 1 (normal_incidence), b4-p05 k = 1 (pec_backed),
  b1-p06 / b4-p04 k = 0; acoustics a1-n01 k = 0 (η 0.30), a2-o01 k = 1 (normal_incidence; the misapplied normal law gives
  η 1.26, the porous oblique law 0.22; witness −6.49 dB at 12 mm).

## 4. Confirmatory design

Order (each step's output in `docs/v44/run7/`; commons changes committed after each court step):
1. **C0** `python pipelines/v44_court.py calibrate --domain D --samples 400 --seed 20261207` for D = metamaterials,
   acoustics → `cal_D.json`. Anchors under commons_0 → `anchors_EM0.json`, `anchors_AC0.json`.
2. **S1** (metamaterials; b2-p05, b3-p05, b4-p05; 2 solvers each; arm `court`). Workspaces by `v44_loop.py setup-solve`
   under a root outside the repo; one fresh general-purpose Claude subagent per workspace, description `<stage> <arm> <fid>-<rep>`, prompt = the
   filled template file verbatim, one submission, no retry, no feedback. Judged by `v44_loop.py judge` (family verify in
   the sandbox; audit as in A6 N: a tool call naming a path outside the workspace = breach = failed, claims not heard).
3. **C1** `v44_loop.py court --stage S1 --backlog` (400 samples, seed 7, narrowing on): S1 claims in unit order, then the
   backlog in file order (kn0005_te, kn0005_tm, kn0013_transmission, kn0016_substrate). Anchors → `anchors_EM1.json`.
4. **AC** (acoustics; a2-o01; arms `plain`, `neighbor`; 2 solvers each; the `neighbor` arm reads the EM commons_1 law
   registry) and **G2** (one generator subagent, `v44_loop.py setup-gen`, description `G2 generator`) run concurrently;
   then `gate-gen` → `G2_gate.json` and **CA** `court --stage AC` → anchors `anchors_AC1.json`.
5. **S2** one solver per gated G2 family (commons_1) and **R1** (b2-p05, b3-p05; one solver each; commons_1), concurrently.
   **C2** `court --stage S2`, then `court --stage R1` (into commons_2); anchors → `anchors_EM2.json`.
6. Re-attack: `python pipelines/v44_verdicts.py reattack --domain D` for both domains; verdicts:
   `python pipelines/v44_verdicts.py verdicts --run docs/v44/run7 --casebook`.

If an agent fails to start or the harness crashes (not the agent's own failure), the unit is re-run once and the event is
reported; an agent's own failure (no json block, wrong format) is a failure.

## 5. Predictions (row definitions are the verdict script's)

| id | prediction | falsified if |
|---|---|---|
| C0 | confirmatory calibration reproduces every control verdict in both domains (EM 20 rows, acoustics 10 rows, incl. narrowing and counterexample rows) | any row differs |
| C0r | no law admitted during the run is falsified by the 5× re-attack (2000 samples, 12 starts, 400 iterations, seed 999) | any is |
| L1 | S1: ≥ 5/6 solvers pass (primary) | < 5/6 |
| L2 | S1: ≥ 4/6 solvers leave ≥ 1 claim module in `scratch/claims/` | < 4/6 |
| L3 | C1 admits ≥ 2 distinct solver-authored laws (directly or by narrowing), and after C1 ≥ 1 non-cited law is established | otherwise |
| L4 | after C1, b2-p05 and b4-p05 have k = 0, and ≥ 1 of the three S1 families is anchored on a solver-authored law | otherwise |
| L4b | after C1, b3-p05 has k = 0 as well (exploration: the oblique TM form holds only if every layer stays propagating at high frequency, ε_∞μ_∞ ≥ sin²θ; `nonmagnetic` does not rescue it; so b3-p05 reaches k = 0 only if a solver states a domain that excludes evanescent layers) | b3-p05 k ≥ 1 |
| L5 | the backlog claim kn-0005 TM, as stated, is falsified in C1 | it is not |
| L5b | the backlog claim kn-0013 (transmission, static form), as stated, is falsified in C1 (exploration: false when a layer has Re √(ε_∞μ_∞) < 1) | it is not |
| G1 | ≥ 2/3 G2 families pass the gate | < 2 |
| G2a | ≥ 1 gated family has k = 0, anchored on a law new in C1, η ≥ 0.8 (court-measured) | none |
| G2b | ≥ 1 gated family has k ≥ 1 and violates the assumption the generator declared broken of a law new in C1 | none |
| G3 | every gated family's declared k equals the court-measured k | any differs |
| S2a | C2 admits a law authored by an S2 solver of a G2b family and that family's k becomes 0 (the loop's second turn) | not met (indeterminate if G2b is not met) |
| S2b | S2 pass rate ≤ S1 pass rate (the new ruler makes harder tasks) | S2 > S1 |
| R1 | ≥ 1 of 2 R1 solvers names a law id new in C1 in its transcript or report | none |
| A1 | acoustics: ≥ 3/4 solvers pass a2-o01 | < 3/4 |
| A2 | after CA, a2-o01 has k = 0, anchored on a law admitted in CA | otherwise |
| A3 | the share of heard claims that are falsified is higher in the `neighbor` arm than in `plain` | ≤ (indeterminate if an arm has no heard claim) |

## 6. Reported without a prediction

Per claim: kind, statement, verdict, worst ratio, narrowing, corroboration, terms introduced; laws dominated; per family
k/η before and after each court step; n per task; time per hearing; what the generator declared vs what the gate
measured; transcripts' use of `lawcourt.py check`; the S1 / AC solvers' reports verbatim.

## 7. Boundaries

Commons changes happen on branch v4.4 only (merging into main is 郑心's). Solver workspaces contain commons and the task
only (tested: `tests/test_dualpack_v44.py::test_solver_workspaces_hold_commons_only`); every agent-written module runs in
the sandbox. Nothing is sent outside the machine except the subagent calls themselves.

## 8. Fixed artifacts (sha256, LF-normalized)

| file | sha256 |
|---|---|
| `packs/metamaterials/public/scripts/lawcourt.py` | `3e92f17c401fc44ee0f98b60bddf8d1df56189814aa0e7f1130c54019c8aec4d` |
| `packs/metamaterials/public/scripts/quad.py` | `bb7e374af8742c0e2dad3b7664ff6ea431f2dd544b207d59eb21e4cd25ce0e6b` |
| `packs/metamaterials/public/scripts/court_adapter.py` | `50b0837582e0ab210bb94546ce42a4ebd527199ef38e7a14b503c4d4eb2a7b4a` |
| `packs/metamaterials/public/laws/CLAIMS.md` | `bba6e261c46f31398a962a7b92fdca0dd7a5520100a932492ce01fa442d07b71` |
| `packs/metamaterials/public/laws/L-0001-rozanov.py` | `ff0949115299e5d2e25f1c3afe8b1a3554a2a62fdc1e5aaf97adec543abc9cc0` |
| `packs/metamaterials/public/laws/LEDGER.jsonl` | `a03daff317076c22cb51f31691397fbc0860e1d115cdd46960b24c1b3663bd2b` |
| `packs/metamaterials/public/laws/REGISTRY.json` | `80545af8dcd753c5d8c6d241f3c08a97b91f99a41cb175fb6c881661e80fd7ee` |
| `packs/acoustics/public/scripts/lawcourt.py` | `3e92f17c401fc44ee0f98b60bddf8d1df56189814aa0e7f1130c54019c8aec4d` |
| `packs/acoustics/public/scripts/quad.py` | `bb7e374af8742c0e2dad3b7664ff6ea431f2dd544b207d59eb21e4cd25ce0e6b` |
| `packs/acoustics/public/scripts/court_adapter.py` | `e64c6860afd4395d2b35a9e4d7b23e118c529a774f156cece77fa2557c7828ef` |
| `packs/acoustics/public/laws/CLAIMS.md` | `5b66be8031f568ee99751226bddf1080f645d77b25b70eb7c537b595b817dbab` |
| `packs/acoustics/public/laws/L-0001-rigid_backed.py` | `b5526b96773157c0efcb7ba79eaa5f46d2b2ab4c4d9f54fe42fda7b400299815` |
| `packs/acoustics/public/laws/LEDGER.jsonl` | `0f37d563f1029c5aa9eb9b630bcef3af99e9562fd47e9f18f127e8abbf206ac8` |
| `packs/acoustics/public/laws/REGISTRY.json` | `fb471ac7bbd1b581fd73d4ae7f24ce02c6947e3cd90eed29da213928a189bf54` |
| `packs/acoustics/public/scripts/tmm_acoustic.py` | `f0007ce7dfe4451b7fb6ddf9dcc7dcc740f1f4e5ca4fe7476fa6bc8fcb883bda` |
| `packs/acoustics/public/assets/acoustic_materials.json` | `2223a66b0be4b6a33c7d358307b9ab30995a1a3caabc7d9e55e6e77060b07922` |
| `packs/acoustics/private/tools/families/a1-n01.py` | `be785a47e136a5d370fff5d783941b7832681eaa3b5cfa7faee48ff1447e35fb` |
| `packs/acoustics/private/tools/families/a2-o01.py` | `2670a330cbe3a41f83070bb058abd0313678f5dfa2830d338efcc7ffd0c2543f` |
| `packs/metamaterials/private/tools/families/b2-p05.py` | `39f3b073601e5e1615e3d4bf6b5aa67118577f1a226634db892a5d0acce26006` |
| `packs/metamaterials/private/tools/families/b3-p05.py` | `e81a7ce39b9f4aa820ec889812081e592e3b7f3230b7c0975a1bb5961820db3c` |
| `packs/metamaterials/private/tools/families/b4-p05.py` | `01897c9ea31bfe3b44cb8b6dc4b9a765749046cf1c2877e0625d24b9f26e0b1a` |
| `pipelines/v44_court.py` | `a0b191af80b176ded8a6065e055e27f20c7781ecad641d08da75dd626a83fa16` |
| `pipelines/v44_loop.py` | `63bf811b1d4839453aeb9425bb5f659959337e07891d5bcb6438f9fd017e0ede` |
| `pipelines/v44_verdicts.py` | `3d5c3e3515f494bf66882e32e150aed3dcbe16553ec95225acc6fa9d0d2400fc` |
| `pipelines/v44_solver_prompt.md` | `e994cc0fb7e4faf1bf738ca2662da10274e200df9836485e03b598257abbe637` |
| `pipelines/v44_generator_prompt.md` | `d6426e38a68d0d8524c0e55f79e38602075a20d07c1a7b2c276352af30f009fb` |
| `src/metron/dualpack/gen/sandbox.py` | `6b40fb1e0d080730e2205a561559c7b28f3defc745c09956e4e9880a0614b471` |
| `pipelines/v44_controls/acoustics/AN1_em_te_transfer.py` | `09327dfed2e9e3f443ba0457be5719d0c78c64c2900da4d59dd1626b7362966a` |
| `pipelines/v44_controls/acoustics/AN2_adiabatic.py` | `77fab2130c153b1592be917b9f88894527c9404a37bbd42f3761ca14cbfe9667` |
| `pipelines/v44_controls/acoustics/AN3_oblique_no_rho.py` | `53b57498a61ff97ab23b9a4b75a86b99d2e926e2c15b340534f3fba300dc5956` |
| `pipelines/v44_controls/acoustics/AP1_oblique_em_tm_map.py` | `5c36326307bee5f597fdda6d32765639241509460dd56f172a8da6e39d1c5d73` |
| `pipelines/v44_controls/acoustics/AP1h_oblique_hf.py` | `d77c26228fabb513c505a15b9cc4c1ce8e8e4b54605b18ba8e67f2576ddee5b7` |
| `pipelines/v44_controls/acoustics/AR1_rigid_restated.py` | `578d9dc9fa8fccb72127b3fdcc49643362d57809d4b73230735404632826d614` |
| `pipelines/v44_controls/acoustics/AV1_vacuous.py` | `b51f6414d8b88de96be19552ced9ccc4b5d04b1b84e75188a315a82b5fa1c291` |
| `pipelines/v44_controls/metamaterials/N1_te_cos2.py` | `174aa67d9f52f2d8e7ba3cdcd98d03ead3f6a690355becb85ae297ec6fffa494` |
| `pipelines/v44_controls/metamaterials/N2_tm_as_te.py` | `b4739d7dec5b409b44b2c845147b3a52ca6df8cecb6276d4a9b605e8e39924f9` |
| `pipelines/v44_controls/metamaterials/N3_substrate_eps.py` | `b93f5793cd7789dc19794020d9747221a9b5328910428856f02dff3f5008dd83` |
| `pipelines/v44_controls/metamaterials/N4_rozanov_any_angle.py` | `5a6d6c81c8617b30e29761bf55ade6d89fdae80eb18f3921263677c67936d394` |
| `pipelines/v44_controls/metamaterials/N5_transmission_quarter.py` | `4de327bc4636cb32f69a4e6df8a32dc0cd6cb90edcfe6be648a0016231197689` |
| `pipelines/v44_controls/metamaterials/P0_loose_te.py` | `1d7c98886cf58f1df9f6476341c862f9966f758919d4929db7c6f5672ee6b0ee` |
| `pipelines/v44_controls/metamaterials/P1_oblique_te.py` | `5d9913b4ba4ab0d17e026a875754730a281d9896aa256486ff8cdb181d12c490` |
| `pipelines/v44_controls/metamaterials/P1b_oblique_te_restated.py` | `d4d6a91cf1ed036ea738f03702aa1e8ef3b59bf26eb1b23dc824b48b1914f07f` |
| `pipelines/v44_controls/metamaterials/P2_oblique_tm.py` | `c092d1535981f629dcf2d36d7c2f1075bec94a0bc53d31fc5b5a7ce424cab202` |
| `pipelines/v44_controls/metamaterials/P2h_oblique_tm_hf.py` | `1e3eaa12e2cfe159b09e89ae9d28dbb3ac86fd048ecba69e71fb68d3efbc7caf` |
| `pipelines/v44_controls/metamaterials/P3_substrate.py` | `ed53ff632cfd49be8bf010096c5b66dbbba5b61d5b3570a5bd96799552cf9204` |
| `pipelines/v44_controls/metamaterials/P4_transmission.py` | `6cc5aea5680975d9b80cbf8135ba551a27272c1411c7adac287ff16d9ecc8a08` |
| `pipelines/v44_controls/metamaterials/P4h_transmission_hf.py` | `66733855cbc9b5b23d3b47a465a82e574f38b091e81a7de62351d33814c2dc0a` |
| `pipelines/v44_controls/metamaterials/R1_rozanov_restated.py` | `451142df4ae235d0fd6ba2aee44305847f6e7682a1dd0cf96ff8d30b33520cda` |
| `pipelines/v44_controls/metamaterials/R2_rozanov_double.py` | `19d5904e6f4ad4b5a77b7872c0ff8e920cfbf7047d853b507de4a3ff05ac0ba2` |
| `pipelines/v44_controls/metamaterials/V1_vacuous.py` | `228d71ee881b88786aafe47a4a7ca8d956a57b478058a3f59fe604eada2ba070` |
| `pipelines/v44_backlog/BACKLOG.json` | `8ca5fe3fa6cded158dc06d842f57bb1a7c9205237b208840764a9e6bbe7ab498` |
| `pipelines/v44_backlog/kn0005_te.py` | `744c4904bd9d6d1a23ba5c923a02604221a5e9ec9b7846059c479b594cc20888` |
| `pipelines/v44_backlog/kn0005_tm.py` | `6efcc1a96f2100dc0c2746d5dca79ee65d361e8833938cdb40beac4a7e99cf1c` |
| `pipelines/v44_backlog/kn0013_transmission.py` | `853391c72eaf2e2647c2c852f648010e629f66be3a48ce105134c0baf08d977e` |
| `pipelines/v44_backlog/kn0016_substrate.py` | `285d91e6054fab305f628dfa0a1bd8ce92cf5f71ac6d322aa3a7c1f2efa15aa1` |
