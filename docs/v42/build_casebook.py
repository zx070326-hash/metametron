"""Seed the v4.2 casebook (docs/v42/casebook.jsonl): retro records for A1-A4 from the published docs, then the v4.2
changes with their sealed predictions. Outcomes of A5 are appended by pipelines/dualpack_v42_verdicts.py.
Run once: python docs/v42/build_casebook.py  (refuses to overwrite an existing book)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from metron.dualpack.casebook import Casebook  # noqa: E402

BOOK = ROOT / "docs" / "v42" / "casebook.jsonl"
if BOOK.exists():
    sys.exit(f"{BOOK} exists; the casebook is append-only")
cb = Casebook(BOOK)
OWN = {"ref": "docs/METRON_V4_DUAL_DOMAIN.md", "evidence": "A"}
A5 = "docs/METRON_V4_PREREG_A5.md"


def change(**kw):
    kw.setdefault("rejected_alternatives", [])
    kw.setdefault("infra", False)
    return cb.append(dict(kind="change", **kw))


def outcome(ch, pred, verdict, value=None, run=None, note=None):
    cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": pred, "verdict": verdict, "value": value, "run": run, "note": note,
               "date": ch["date"]})


# ------------------------------------------------ retro: A1-A4 (date = commit date of the run, all 2026-12-06; commits 3acd6a7, 42e11c5, 4c8dc8b, bceddd4) ------------------------------------------------
c = change(date="2026-12-06", recurring_problem="learning_signal_starved", symptom="runs 1-3: learning minus frozen +20 / +10 / 0 pp",
           change="A3: calibration table, generator write-back, ZPD-steered tasks (eta axis)",
           motivation="near-frontier tasks leave a weak solver too few successes to learn from", sources=[OWN],
           expected={"predictions": ["A3:ZPD success in [0.25,0.75]", "A3:learning - frozen >= +10 pp"]},
           context={"prereg": "docs/METRON_V4_PREREG_A3.md", "commit": "3acd6a7", "run": "run 3 (seed 20261208), 42e11c5"})
outcome(c, "A3:ZPD success in [0.25,0.75]", "falsified", 0.20, "run 3")
outcome(c, "A3:learning - frozen >= +10 pp", "falsified", 0.0, "run 3")
c = change(date="2026-12-06", recurring_problem="unrealizable_intent", symptom="runs 1-2: 0 bound-breaking tasks realized",
           change="A3: witnessed eta* per combo in calibration; bound-breaking realized only from a witness", motivation="intents had no witness",
           sources=[OWN], expected={"predictions": ["A3:bound-breaking realized"]}, context={"prereg": "docs/METRON_V4_PREREG_A3.md"})
outcome(c, "A3:bound-breaking realized", "pass", "10/10", "run 3")
c = change(date="2026-12-06", recurring_problem="difficulty_axis_wrong", symptom="run 3 ZPD failed; success non-monotone in eta",
           change="A4: cognitive axis rho_view = eta / eta*_V (frontier of the solver's declared methods)",
           motivation="the solver's reach, not the physical bound, decides success", sources=[OWN],
           expected={"predictions": ["Q2a", "Q2b", "Q2c", "Q2d", "Q2e", "Q2f"]}, context={"prereg": "docs/METRON_V4_PREREG_A4.md", "commit": "4c8dc8b"},
           rejected_alternatives=[{"what": "rho = eta/eta* (generator frontier)", "why": "AUC 0.51 (Q2b)", "ref": "run 4"}])
for p, v, x in (("Q2a", "pass", 0.538), ("Q2b", "pass", 0.511), ("Q2c", "pass", 0.858), ("Q2d", "pass", "0.633 vs 0.824"), ("Q2e", "pass", None),
                ("Q2f", "falsified", "rho_view 0.95, eta 0.35, rho 0.25")):
    outcome(c, p, v, x, "run 4", "batch success rate cannot detect per-task ZPD" if p == "Q2f" else None)
c = change(date="2026-12-06", recurring_problem="learning_signal_starved", symptom="sibling copies of one skill each too thin to decide (run 2)",
           change="A4: evidence back-off (Policy.pool_siblings): merge same-title provisional items across sibling cells",
           motivation="pool thin evidence", sources=[OWN], expected={"predictions": ["Q3a", "Q3b", "Q3c", "Q3d", "Q3e", "Q3f"]},
           context={"prereg": "docs/METRON_V4_PREREG_A4.md", "commit": "4c8dc8b"})
for p, v, x in (("Q3a", "pass", "5/5"), ("Q3b", "pass", "18 vs 33"), ("Q3c", "falsified", "0.167 vs 0.333"), ("Q3d", "indeterminate", "0 promotions"),
                ("Q3e", "not_met", "+3.3 pp"), ("Q3f", "pass", "21 vs 33")):
    outcome(c, p, v, x, "run 4", "pooling widened a skill into a sibling cell where its effect is zero (scope collision)" if p == "Q3c" else None)
c = change(date="2026-12-06", recurring_problem="static_library_no_transfer", symptom="scripted generator cannot propose new bounds or contracts",
           change="A4: LLM generator agent behind gate G1-G7", motivation="new task families need new bounds and contract primitives", sources=[OWN],
           expected={"predictions": ["Q1a", "Q1b", "Q4a", "Q4b", "Q4c"]}, context={"prereg": "docs/METRON_V4_PREREG_A4.md", "commit": "4c8dc8b"})
for p, v, x in (("Q1a", "pass", "6 of 8 novel published"), ("Q1b", "pass", "0 breaches"), ("Q4a", "pass", "0.029 vs 0.036"),
                ("Q4b", "falsified", "0.250 vs 0.025"), ("Q4c", "pass", "1.0 ceiling")):
    outcome(c, p, v, x, "run 4", "the ruler (calibration eta*) could not record the agent's own witnessed frontier" if p == "Q4b" else None)

# ------------------------------------------------ v4.2 ------------------------------------------------
V42 = {"prereg": A5, "branch": "v4.2"}
NOTES = {"ref": "Feishu notes (65 papers), docs/v42/NOTES_TO_METRON.md", "evidence": "B"}
c = change(recurring_problem="gate_not_isolated", symptom="v4.1 gate imports agent modules into its own process (F3)",
           change="gen/sandbox.py: each proposal module runs in a fresh isolated subprocess over a world copy (commons + module only), "
                  "audit hooks deny network/process/ctypes/writes outside scratch/reads outside the world; JSON-lines RPC with task handles",
           motivation="nothing may enter the generator pack before it ran isolated (boundary 7)",
           sources=[{"ref": "arXiv 2611.06585 (germline execution)", "evidence": "A"}, NOTES], expected={"predictions": [], "gain": "isolation"},
           context=dict(V42, files=["src/metron/dualpack/gen/sandbox.py", "src/metron/dualpack/gen/_sandbox_worker.py", "pipelines/dualpack_sandbox_check.py"]),
           infra=True, rejected_alternatives=[{"what": "AST whitelist only (v4.1 G1)", "why": "importlib/getattr routes bypass static checks", "ref": "red-team"}])
outcome(c, "sandbox regression + red team", "infra_ok", "8/8 gate verdicts identical; 0/12 escapes", "docs/v42/sandbox_check.json")
c = change(recurring_problem="verdict_too_coarse", symptom="verify returns one failure key (F4); mechanism-id verify crashed on non-dict answers (b1-p03)",
           change="absorber_tasks.verify: typed diagnosis {failure (ordered veto), all_failing, margins (dB, mm), counterexample (f, R at argmax)}; "
                  "verify_mechanism parses defensively", motivation="a counterexample tells the solver where and by how much it failed",
           sources=[{"ref": "arXiv 2610.18760 (ARBITER)", "evidence": "A"}, {"ref": "arXiv 2608.12097 (GSR veto gates)", "evidence": "B"}],
           expected={"predictions": [], "gain": "diagnostic signal; candidate M (margin as learning signal) sealed, not run"},
           context=dict(V42, files=["packs/metamaterials/private/tools/absorber_tasks.py"]), infra=True)
outcome(c, "tests", "infra_ok", "test_typed_verdict_and_mechanism_crash_fixed")
c = change(recurring_problem="ontology_gap", symptom="b1-p05 rejected at G1 for an axis outside commons (binding_bound)",
           change="ontology.json: additive non-cell axes incidence_angle_deg, polarization, backing, binding_bound", motivation="locate novel families",
           sources=[OWN], expected={"predictions": []}, context=dict(V42, files=["packs/metamaterials/public/assets/ontology.json"]), infra=True)
c = change(recurring_problem="id_collision", symptom="kn-0012, kn-0013 duplicated in v4.1 agent packs",
           change="store._new_id skips numbers used by indexed items or by files on disk", motivation="hand-written files are legitimate",
           sources=[OWN], expected={"predictions": []}, context=dict(V42, files=["src/metron/dualpack/store.py"]), infra=True)
outcome(c, "tests", "infra_ok", "test_identity_dedupe_and_free_ids")
c = change(recurring_problem="ruler_lags_agent", symptom="Q4b falsified: agent's witnessed eta* (0.90, 1.20) vs gate's (0.30, 0.40)",
           change="dualpack_agent.accept_frontier_claims: a proposal may carry frontier claims {spec, eta, design}; the gate re-verifies each on the "
                  "near-bound task at d = d_nm/eta and only then raises eta_star_by_family (witnessed_claims keeps provenance)",
           motivation="the ruler must be able to record what the agent found, but only with a witness",
           sources=[{"ref": "arXiv 2610.36826 (RuHarness)", "evidence": "A"}, {"ref": "Sauron 2610.17724 (evidence first)", "evidence": "B"}],
           expected={"predictions": [], "gain": "candidate F6 sealed, not run (needs a new agent batch)"},
           context=dict(V42, files=["pipelines/dualpack_agent.py"]), infra=True)
outcome(c, "tests", "infra_ok", "test_ruler_accepts_only_verified_frontier_claims")
c = change(recurring_problem="change_history_lost", symptom="why A1-A4 mechanisms changed lives only in prose", change="casebook.py + this book",
           motivation="second-order memory indexed by recurring problem, for a future evolve/ layer",
           sources=[{"ref": "arXiv 2611.18856 (SIM)", "evidence": "A"}], expected={"predictions": [], "gain": "candidate C sealed, not run"},
           context=dict(V42, files=["src/metron/dualpack/casebook.py", "docs/v42/casebook.jsonl"]), infra=True)
c = change(recurring_problem="promotion_too_loose", symptom="run 4: A3's 4 promotions had held-out gain +0.28, +0.40, 0.00, -0.06 (F1)",
           change="Policy(confirm_window=24, ablate_p=0.2, reconfirm_every=10): the online rule only nominates; a fresh paired window on unseen "
                  "in-domain pool tasks (one-sided sign test, alpha 0.05, <= 2 tries, cumulative) decides; established items stay hidden 20% of the time",
           motivation="wide search, strict adoption: adoption is decided on tasks the item never saw, by the same paired replay as held-out validity",
           sources=[{"ref": "arXiv 2608.02636 (validation-filtered search)", "evidence": "A"}, {"ref": "arXiv 2608.07449 (SkillProx audit)", "evidence": "A"},
                    {"ref": "arXiv 2609.34151 (LOTS removal)", "evidence": "A"}, {"ref": "arXiv 2609.32274 (SkillDelta paired gain)", "evidence": "A"}],
           expected={"predictions": ["S1", "S2", "S3"], "gain": "no null promotions at no online cost"}, context=dict(V42, files=["src/metron/dualpack/convergence.py"]),
           rejected_alternatives=[{"what": "confirm_window 16", "why": "exploration: 0 promotions; a skill with held-out +0.22 got 4-0 (p 0.0625) and was never retried",
                                   "ref": "docs/v42/exploration/explore_summary_db4.json"},
                                  {"what": "A4 sibling pooling", "why": "Q3c falsified", "ref": "run 4"}])
c = change(recurring_problem="experience_to_skill_gap", symptom="a success becomes a prose skill; the design itself is discarded (F5)",
           change="laws.py LawBook: witness cards (design + spec + measured worst dB), written only after a commons re-check, bound to the commons hash; "
                  "LawSolver.span: re-verify (exact) or rescale every witness on a new spec before optimizing (physical dominance)",
           motivation="what physics can re-check is kept as an executable fact, not as language",
           sources=[{"ref": "arXiv 2608.11654 (Basis/Span coverage)", "evidence": "A"}, {"ref": "arXiv 2608.27454 (WikiSkill middle layer)", "evidence": "A"},
                    {"ref": "arXiv 2606.26511 (MemStrata deterministic retirement)", "evidence": "A"}, {"ref": "VerMem 2608.03137 (write-time check)", "evidence": "B"},
                    {"ref": "arXiv 2608.11224 (failure boundaries)", "evidence": "A"}],
           expected={"predictions": ["L1", "L2"], "gain": "late success"}, context=dict(V42, files=["src/metron/dualpack/laws.py", "pipelines/dualpack_solvers_v42.py"]))
c = change(recurring_problem="scope_collision", symptom="run 4: merged sibling cells pooled opposite effects of one skill (F2); salisbury skills promoted with gain 0",
           change="'use M' skills filed at family|task_type with an executable precondition: admitted iff M is not a default attempt, no rescaled "
                  "witness (of M or of a default method) already meets the target, and some witness of M lands within 8 dB (skills live on the band "
                  "just outside the span); write-time no-op check in the distiller; warm start from that witness",
           motivation="decide scope per task by a commons probe, not by cell or title similarity",
           sources=[{"ref": "arXiv 2610.11781 (Skill-V contracts)", "evidence": "A"}, {"ref": "arXiv 2609.11060 (environment probing)", "evidence": "A"},
                    {"ref": "arXiv 2610.25858 (retrieval collision)", "evidence": "A"}, {"ref": "arXiv 2609.32274 (task-conditional gain)", "evidence": "A"},
                    {"ref": "EASE 2609.36746 (executor-specific)", "evidence": "B"}],
           expected={"predictions": ["L3", "L4", "L5", "L6"], "gain": "fewer skills, each with gain where admitted"},
           context=dict(V42, files=["pipelines/dualpack_solvers_v42.py", "src/metron/dualpack/convergence.py"]),
           rejected_alternatives=[{"what": "probe margin alone (feasibility only)", "why": "exploration delta 2 dB: admitted gain 0.036 < rejected 0.103; it admits "
                                   "tasks a stored witness or the default already solves", "ref": "docs/v42/exploration/explore_summary_db2.json"},
                                  {"what": "Jaccard title dedupe", "why": "'use jaumann2' and 'use salisbury' share 5/7 tokens", "ref": "test"}])
c = change(recurring_problem="learned_what_physics_knows", symptom="runs 1-4: bound-breaking success is learned by trial (A3 rounds 2-3: 0.57)",
           change="red-line card: Rozanov + {nonmagnetic, normal_incidence, planar_layered, pec_backed} => eta_nonmag > 1 impossible; methods "
                  "declaring all four are pruned there with zero episodes",
           motivation="what a commons bound decides is not left to episodes (working rule 2)",
           sources=[{"ref": "arXiv 2608.11224 (physical red lines)", "evidence": "A"}, NOTES],
           expected={"predictions": ["R1"], "gain": "episodes saved"}, context=dict(V42, files=["pipelines/dualpack_solvers_v42.py"]))
print(len(cb.records()), "records;", cb.check() or "valid")
