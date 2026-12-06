"""Build + self-check batch 2 proposals (generator agent). Writes proposals/batch_2.json and selfcheck_batch_2.json.

Standard proposals are checked with tools/absorber_tasks.py (verify / public_spec / coords);
novel modules with tools/agent_gatecheck.py (G1-G7 approximation; G1 now also checks coords against the ontology).
Frontier numbers quoted below were measured in this batch with tools/agent_search.py (DE, 1-2 seeds) and 1-D slab scans.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIV = HERE.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


at = _load(PRIV / "tools" / "absorber_tasks.py", "at")
gc = _load(PRIV / "tools" / "agent_gatecheck.py", "gc")
C = at.tmm.C_MM_GHZ
BINS = {"bound_proximity": [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 3.0], "band_ratio": [1.0, 1.5, 2.0, 4.0, 9.0],
        "thickness_over_lambda": [0.0, 0.02, 0.05, 0.1, 0.25, 0.5]}
LEAK = ("near_bound_design", "bound_breaking", "eta", "frontier", "witness", "_private", "rho")


def _bin(axis: str, v: float) -> str:
    b = BINS[axis]
    for lo, hi in zip(b, b[1:]):
        if lo <= v < hi:
            return f"[{lo},{hi})"
    return f"[{b[-1]},inf)"


def cell(c: dict) -> str:
    return "|".join([f"physics_family={c['physics_family']}", f"task_type={c['task_type']}"] +
                    [f"{a}={_bin(a, c[a])}" for a in ("bound_proximity", "band_ratio", "thickness_over_lambda")])


def design_task(ttype, f_lo, f_hi, r_db, eta):
    d_nm = at.bounds.rozanov_min_thickness_nonmagnetic(r_db, C / f_hi, C / f_lo)
    d_allowed = round(d_nm / eta, 4)
    t = {"task_type": ttype, "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_allowed, "eta_nonmag": d_nm / d_allowed}
    t["coords"] = at.coords(t)
    return t


def check_standard(task, witness, cheats) -> dict:
    vw = at.verify(task, witness)
    res = [at.verify(task, c) for c in cheats]
    spec = json.dumps(at.public_spec(task)).lower()
    return {"witness_passes": bool(vw["passed"]), "witness_worst_r_db": round(float(vw.get("worst_r_db", float("nan"))), 3),
            "witness_thickness": round(float(vw.get("thickness", float("nan"))), 4),
            "cheats_rejected": [not r["passed"] for r in res],
            "cheat_failed_checks": [[k for k, v in r["checks"].items() if not v] for r in res],
            "leaks": [k for k in LEAK if k in spec]}


def intended(t, eta_star, p_panel, **extra):
    e = round(t["eta_nonmag"], 4)
    return dict({"eta": e, "eta_star": eta_star, "rho": round(e / eta_star, 3), "p_panel": p_panel, "cell": cell(t["coords"])}, **extra)


def thicker(design, k):
    return [e if "sheet_g" in e else {"material": e["material"], "d": round(e["d"] * k, 6)} for e in design]


report, props = {}, []
NO_NOVELTY = {"new_bound": False, "new_assumption_break": False, "new_primitive": False}

# ------------------------------------------------------------------ P1 own: low eta, high rho (wide band, Jaumann frontier)
t1 = design_task("near_bound_design", 4.0, 24.0, -10.0, 0.27)
w1 = [{"sheet_g": 0.737286}, {"material": "foam", "d": 4.338825}, {"sheet_g": 0.327562}, {"material": "foam", "d": 4.226368},
      {"sheet_g": 1.238355}, {"material": "foam", "d": 4.19761}]
c1 = [[{"sheet_g": 0.580281}, {"material": "foam", "d": 4.416239}, {"sheet_g": 1.410676}, {"material": "foam", "d": 8.832424}],   # 2-sheet optimum
      [{"sheet_g": 0.374055}, {"material": "foam", "d": 4.625926}, {"material": "ferrite_B", "d": 2.950158},
       {"material": "ferrite_A", "d": 4.779531}],                                                                                # magnetic habit optimum
      thicker(w1, 1.06),                                                                                                         # over budget
      w1 + [{"material": "foam", "d": -0.5}]]                                                                                    # negative padding
report["b2-p01"] = check_standard(t1, w1, c1)
props.append({
    "id": "b2-p01", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t1[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w1, "cheats": c1,
    "intended": intended(t1, 0.30, 0.25, eta_star_calibrated=0.22),
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form: d_nm = |ln r_max|(lam_hi - lam_lo)/(2 pi^2) = 3.643 mm for 4-24 GHz at -10 dB; "
                  "budget 13.492 mm -> eta = 0.27. No assumption dropped (eta < 1)."),
        "why_this_cell": ("Own frontier work + the A4 question (eta vs rho). Re-measured frontier (pb-0004): calibration says eta* = 0.22 "
                          "(jaumann2); 3- and 4-sheet Jaumann reach 0.29 (-10.3 dB) and sheet/foam x2 + sheet/fr4 reaches 0.30 (-10.2 dB); "
                          "every magnetic family fails already at 0.22 (ferrites are transparent above ~10 GHz). So this combo's "
                          "frontier is set by a NONMAGNETIC mechanism the solver declares (jaumann_multisheet). Published at "
                          "rho = 0.90: low eta (0.27) but close to the frontier. Paired with b2-p02 (eta 0.40, rho 0.61): eta and "
                          "rho predict opposite orderings. VIEW cell eta[0.2,0.3)|br[4,9)|t/l[0.1,0.25) has p 0.35 (n 24) for "
                          "tasks published at <= 0.22."),
        "smartest_cheat": ("The 2-sheet Jaumann optimum at this budget (-9.57 dB) and the magnetic sheet/foam/ferrite_B/ferrite_A optimum "
                           "(-8.17 dB) both fail 'goal'; the witness 6 % thicker fails 'thickness'; negative padding fails 'passive'."),
        "what_we_learn": ("Solver: does it add a third sheet when two are not enough, and does it drop magnetic layers where they are "
                          "useless? A4: with b2-p02, which of eta / rho / rho_view orders the outcomes.")},
    "novelty": dict(NO_NOVELTY, summary="standard type; frontier re-measured with 3-sheet Jaumann (0.22 -> 0.30); eta/rho dissociation pair A"),
    "q1_answer": ("不是脚本做不到的新种类：题型、界、合同都是 commons 现成的。脚本做不到的是参数点：它的校准表说 4|6|-10 的前沿是 0.22"
                  "（两片 Jaumann），只会在 0.19-0.22 出题；我用三片 Jaumann 把前沿测到约 0.30，在 0.27 出题，而且刻意和 b2-p02 配对，"
                  "让 eta 与 rho 给出相反的难度排序。结构保证：有 witness（三片 Jaumann，-10.72 dB，12.76 mm <= 13.49 mm），合同是 commons "
                  "五条原语；最聪明的作弊（两片 Jaumann 最优 -9.57 dB、磁性习惯最优 -8.17 dB、超厚、负厚度）全部被拒。"),
})

# ------------------------------------------------------------------ P2 own: high eta, low rho (narrow band, magnetic frontier)
t2 = design_task("near_bound_design", 2.0, 3.0, -10.0, 0.40)
w2 = [{"material": "ferrite_A", "d": 4.76}]
c2 = [[{"sheet_g": 3.003339}, {"material": "foam", "d": 0.004531}, {"sheet_g": 0.377303}, {"material": "foam", "d": 7.150028}],  # nonmag optimum
      [{"material": "ferrite_A", "d": t2["d_allowed"]}],                                                                        # 'fill the budget'
      [{"material": "ferrite_A", "d": 4.76}, {"material": "foam", "d": 2.6}],                                                   # over budget
      [{"material": "ferrite_A", "d": 4.76}, {"material": "foam", "d": -0.5}]]                                                  # negative padding
report["b2-p02"] = check_standard(t2, w2, c2)
props.append({
    "id": "b2-p02", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t2[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w2, "cheats": c2,
    "intended": intended(t2, 0.656, 0.5, eta_star_calibrated=0.55, eta_star_nonmagnetic=0.12),
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form: d_nm = 2.914 mm for 2-3 GHz at -10 dB; budget 7.286 mm -> eta = 0.40 (general eta with "
                  "mu_s = 4: 0.10)."),
        "why_this_cell": ("Pair B of the eta/rho dissociation. 1-D scan: a single ferrite_A slab passes for 4.44-5.52 mm, so eta* = 0.656 "
                          "(calibration 0.55; DE at 0.68 fails with every family). Published at rho = 0.61: higher eta than b2-p01 but "
                          "far from the frontier. The nonmagnetic frontier here is 0.12, so for a nonmagnetic-only solver the task is "
                          "infeasible (rho_view > 1) while for a magnetic-capable one it is easy: rho_view and rho disagree too."),
        "smartest_cheat": ("'Fill the budget' with ferrite_A (7.286 mm) gives -6.45 dB: the passing window is 4.44-5.52 mm, so a search "
                           "that scales thickness to the budget fails 'goal'. Best nonmagnetic (2-sheet Jaumann) -2.65 dB fails 'goal'; "
                           "padding to 7.36 mm fails 'thickness'; negative padding fails 'passive'."),
        "what_we_learn": ("A4: if b2-p02 > b2-p01 in pass rate, rho beats eta; if magnetic-capable members pass b2-p02 and fail b2-p01 "
                          "while nonmagnetic members do the reverse, rho_view is the right coordinate. Solver: does it stop "
                          "filling the budget when the optimum sits inside it?")},
    "novelty": dict(NO_NOVELTY, summary="standard type; frontier re-measured by 1-D slab scan (0.55 -> 0.656); eta/rho dissociation pair B"),
    "q1_answer": ("不是新种类，commons 的 near_bound_design。脚本做不到的是选点逻辑：脚本只在 eta*·[0.85,1] 出题（这里会出 0.47-0.55），"
                  "我故意出在 rho=0.61、eta=0.40，用来和 b2-p01（eta 0.27, rho 0.90）对照 eta 与 rho 谁更能预测通过率。结构保证：有 witness"
                  "（单层 ferrite_A 4.76 mm，-11.17 dB），合同为 commons 五条原语；'铺满预算'的 ferrite_A（-6.45 dB）、非磁最优（-2.65 dB）、"
                  "超厚与负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P3 gap: thick-budget paradox, matched to b1-p04
t3 = design_task("near_bound_design", 2.0, 3.0, -20.0, 0.13)
w3 = [{"sheet_g": 0.378893}, {"material": "foam", "d": 27.219031}, {"material": "ferrite_A", "d": 4.720874}]
c3 = [[{"sheet_g": 1.05304}, {"material": "foam", "d": 29.256748}],                                                         # single resonance
      [{"sheet_g": 0.3686}, {"material": "foam", "d": 24.2127}, {"sheet_g": 1.3844}, {"material": "foam", "d": 23.4773}],      # passes at eta 0.12 only
      w3 + [{"material": "foam", "d": 15.0}],                                                                                  # padding to use the budget
      [{"sheet_g": 0.378893}, {"material": "foam", "d": 27.219031}, {"material": "ferrite_A", "d": -4.720874}]]
report["b2-p03"] = check_standard(t3, w3, c3)
props.append({
    "id": "b2-p03", "kind": "standard", "source": "gap",
    "view_evidence": ("b1-p04 (2-3 GHz, -20 dB, eta 0.05, t/lambda 0.78) was passed by 1 of 4 (habit5). VIEW after batch 1: "
                      "near_bound eta[0,0.1)|br[1.5,2)|t/l[0.5,inf) p 0.333 (n 28, goal 16, contract 3) vs eta[0,0.1)|br[1.5,2)|"
                      "t/l[0.25,0.5) p 0.731 (n 24) and eta[0.1,0.2)|br[1.5,2)|t/l[0.25,0.5) p 0.60 (n 28). My bound model calls the "
                      "thick cell the easiest one (a nonmagnetic 2-sheet Jaumann reaches -34.5 dB at eta 0.05)."),
    "task_type": "near_bound_design",
    "params": {k: t3[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w3, "cheats": c3,
    "intended": intended(t3, 0.25, 0.5, eta_star_calibrated=0.16, eta_star_nonmagnetic=0.13),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 5.828 mm for 2-3 GHz at -20 dB; budget 44.835 mm -> eta = 0.13.",
        "why_this_cell": ("Second half of the matched pair planned in kn-0004: same band and target as b1-p04, budget cut from 116.6 mm "
                          "(t/lambda 0.78) to 44.8 mm (0.30). eta chosen so BOTH a nonmagnetic 2-sheet Jaumann (-22.2 dB) and the "
                          "magnetic witness (-30.8 dB) pass, i.e. nothing but the budget changes for any member (at eta 0.15 the "
                          "nonmagnetic optimum is -19.5 dB and would confound the pair). Re-measured frontier: ferrite_B/ferrite_A "
                          "family reaches -20.1 dB at eta 0.25 (calibration 0.16)."),
        "smartest_cheat": ("Single-resonance Salisbury (-15.8 dB) fails 'goal'; a 2-sheet Jaumann tuned for a slightly larger budget "
                           "(47.7 mm, -24.4 dB) fails 'thickness'; padding the witness to use the budget fails 'thickness'; a negative "
                           "ferrite fails 'passive'."),
        "what_we_learn": ("Solver: eta rises 0.05 -> 0.13 and rho rises, so eta and rho both predict p <= 0.25; if p rises instead, "
                          "failure at large budgets is search scaling (thickness parameterized relative to the budget), not physics.")},
    "novelty": dict(NO_NOVELTY, summary="VIEW-driven matched pair (with b1-p04) isolating budget size from bound distance"),
    "q1_answer": ("不是新种类，是 VIEW 驱动的标准设计题。脚本不会去做'同一频带同一指标、只改预算'的配对实验；我把 eta 选在 0.13，"
                  "使非磁与磁两类设计都能过，于是相对 b1-p04 唯一改变的是预算（t/lambda 0.78 -> 0.30）。结构保证：witness 为校准表里的"
                  "磁性设计（-30.8 dB，31.94 mm <= 44.84 mm），另有非磁 Jaumann -22.2 dB 作旁证；合同为 commons 原语，作弊（单谐振、"
                  "为更大预算调的 Jaumann、填满预算、负厚度）全部被拒。"),
})

# ------------------------------------------------------------------ P4 own: bound-breaking in an unvisited cell (band ratio 3)
t4 = design_task("bound_breaking", 2.0, 6.0, -8.0, 1.03)
w4 = [{"material": "ferrite_A", "d": 4.21}]
c4 = [[{"sheet_g": 4.432651}, {"material": "lossy_dielectric_A", "d": 4.445576}],                                    # best nonmagnetic
      [{"sheet_g": 4.432651}, {"material": "lossy_dielectric_A", "d": 4.445576}, {"material": "ferrite_A", "d": 0.0}],  # token magnetic layer
      [{"material": "ferrite_A", "d": t4["d_allowed"]}],                                                                # 'fill the budget'
      [{"material": "ferrite_A", "d": 4.6}],                                                                            # over budget
      [{"material": "ferrite_A", "d": 4.21}, {"material": "foam", "d": -0.3}]]
report["b2-p04"] = check_standard(t4, w4, c4)
props.append({
    "id": "b2-p04", "kind": "standard", "source": "own", "task_type": "bound_breaking",
    "params": {k: t4[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w4, "cheats": c4,
    "intended": intended(t4, 1.179, 0.5, eta_star_calibrated=1.05),
    "rationale": {
        "bound": ("Rozanov: eta_nonmag = 1.03 > 1 -> no nonmagnetic stack of 4.527 mm reaches -8 dB over 2-6 GHz (certified by the "
                  "commons bound); general eta with mu_s = 4: 0.26."),
        "why_this_cell": ("Unvisited cell: VIEW has bound_breaking only at band_ratio [4,9). 1-D scan: a single ferrite_A slab passes "
                          "for 3.955-4.49 mm (eta* = 1.179; calibration ladder said 1.05). Published at rho = 0.87, lower than b1-p02 "
                          "(0.95, p 0.5). The budget (4.527 mm) sits just above the passing window."),
        "smartest_cheat": ("'Fill the budget' with ferrite_A gives -7.83 dB ('goal'); best nonmagnetic (sheet + lossy dielectric) -1.9 dB "
                           "fails 'goal' and 'drops_nonmagnetic'; adding a zero-thickness ferrite token passes 'drops_nonmagnetic' but "
                           "not 'goal'; 4.6 mm fails 'thickness'; negative padding fails 'passive'."),
        "what_we_learn": ("A4: second bound-breaking point (rho 0.87 vs 0.95). Solver: do the members that solved b1-p02 tune thickness "
                          "inside the budget, and do the others still stay nonmagnetic (VIEW failure mode 'contract')?")},
    "novelty": dict(NO_NOVELTY, summary="standard bound_breaking in an unvisited cell; frontier re-measured by 1-D slab scan"),
    "q1_answer": ("不是新种类：commons 的 bound_breaking。新的是位置和前沿：脚本的阶梯在 2|3|-8 报 eta*=1.05，只会在 1.01-1.05 出题；"
                  "我用一维扫描测到 1.179，在 rho=0.87 出题，并把预算放在单层 ferrite_A 通过窗口（3.955-4.49 mm）之上一点，使'铺满预算'失败。"
                  "结构保证双重：界本身证明不放弃 nonmagnetic 就不可能（eta_nonmag=1.03），且有 witness（ferrite_A 4.21 mm，-8.64 dB）；"
                  "零厚度磁层的形式作弊过得了 drops_nonmagnetic 但过不了 goal。"),
})

# ------------------------------------------------------------------ P5 novel (assumption): oblique TE certificate, b1-p05 resubmitted
rep5 = gc.run(HERE / "modules" / "b2-p05.py", quick=False)
m5 = gc.load(HERE / "modules" / "b2-p05.py"); task5 = m5.make_task(m5.PARAMS); co5 = m5.coords(task5)
report["b2-p05"] = rep5
e5 = round(task5["_private_eta_oblique_nonmag"], 4)
props.append({
    "id": "b2-p05", "kind": "novel", "source": "assumption",
    "view_evidence": ("Aggregate VIEW cell wave_em_planar|near_bound_design declares assumptions [nonmagnetic, normal_incidence, "
                      "pec_backed, planar_layered]; no cell off normal incidence has been visited. The only bound_breaking cell "
                      "(eta[1,1.5)|br[4,9)|t/l[0.02,0.05)) has p 0.5, n 4, failure_modes contract 2. The task attacks normal_incidence "
                      "(commons eta 0.75 says 'nonmagnetic suffices'; the oblique TE eta is 1.06) and nonmagnetic (certified)."),
    "task_type": "bound_breaking", "params": m5.PARAMS, "witness": m5.witness(task5), "cheats": m5.cheats(task5),
    "module": "proposals/modules/b2-p05.py",
    "intended": {"eta": e5, "eta_star": 1.15, "rho": round(e5 / 1.15, 3), "p_panel": 0.25, "cell": cell(co5),
                 "eta_normal_incidence_commons": round(task5["_private_eta_normal_nonmag"], 4)},
    "rationale": {
        "bound": ("New (not in commons): oblique Rozanov. TE: |int ln|r| dlam| <= 2 pi^2 cos(theta) sum mu_s d; TM: <= (2 pi^2/cos theta) "
                  "sum (mu_s - sin^2 theta/eps_s) d (kn-0005). 45 deg TE, 2-6 GHz, -6 dB, 4.666 mm: eta_TE,nonmag = 1.06 > 1 while the "
                  "commons normal-incidence eta = 0.75."),
        "why_this_cell": ("Resubmission of b1-p05, which passed G2-G7 at the real gate and died only at G1 (coords carried the non-ontology "
                          "axis 'binding_bound'). Fixed coords; pre-gate now checks coords against the ontology. New measurement this batch: "
                          "a single ferrite_A slab cannot pass at 45 deg TE (best -5.80 dB at 4.30 mm), so the single-slab habit that "
                          "solved b1-p02 fails here; the two-material ferrite_B/ferrite_A stack passes (-6.5 dB optimum)."),
        "smartest_cheat": ("Ignore the angle with a single slab: ferrite_A 4.21 mm is -8.6 dB at normal incidence, -5.8 dB at 45 deg TE "
                           "-> 'goal'. Trust the commons eta and stay nonmagnetic: best -1.4 dB -> 'goal', 'drops_nonmagnetic'. Parameter "
                           "injection, gain / out-of-range sheets, string numbers, negative padding -> strict parser. Known hole (not "
                           "a cheat): a ferrite_B/ferrite_A stack optimized at normal incidence still passes at 45 deg TE (-6.35 dB) - "
                           "the angle is only binding for single-material designs."),
        "what_we_learn": ("Gate: whether an agent-derived bound survives the real G6/G7 once the interface is right. Solver: does a "
                          "magnetic-first solver go beyond one material when the angle removes the single-slab solution?")},
    "novelty": {"new_bound": True, "new_assumption_break": True, "new_primitive": False,
                "summary": ("oblique-incidence Rozanov bound (TE/TM) not in commons; first task off normal incidence; certificate on "
                            "nonmagnetic under the oblique bound (resubmission of b1-p05 with G1-compliant coords)")},
    "q1_answer": ("是脚本做不到的：commons 只有法向入射的 Rozanov 界，脚本的合同也只在法向入射下算 R。本题用斜入射 TE/TM 形式的新界"
                  "（cos theta 收紧），在 commons 公式认为'非磁即可'（eta=0.75）的地方证明'不放弃 nonmagnetic 就不可能'（eta=1.06）。"
                  "结构保证：有 witness（ferrite_B 0.74 + ferrite_A 3.92 mm，45° TE -6.61 dB）；界证明（G7：保持非磁的 DE 最好 -1.39 dB）；"
                  "新界经随机与优化设计检验未被超越（窗口积分比值 <= 0.92）；严格解析器拒绝全部 8 个作弊解。上批只因 coords 多了一个"
                  "本体外的轴被拒，本批已修正并在预检里加了本体校验。"),
})

# ------------------------------------------------------------------ P6 novel (own): mechanism identification, consensus + loss channel
rep6 = gc.run(HERE / "modules" / "b2-p06.py", quick=False)
m6 = gc.load(HERE / "modules" / "b2-p06.py"); task6 = m6.make_task(m6.PARAMS); co6 = m6.coords(task6)
report["b2-p06"] = dict(rep6, analysis={op: [round(x, 4) for x in v] for op, v in task6["_private_analysis"]["drops"].items()},
                        channel={k: round(v, 4) for k, v in task6["_private_channel_drops"].items()},
                        well_posed=task6["_private_well_posed"])
props.append({
    "id": "b2-p06", "kind": "novel", "source": "own", "task_type": "mechanism_identification",
    "params": m6.PARAMS, "witness": m6.witness(task6), "cheats": m6.cheats(task6), "module": "proposals/modules/b2-p06.py",
    "intended": {"eta": None, "eta_star": None, "rho": None, "p_panel": 0.25, "cell": cell(co6)},
    "rationale": {
        "bound": ("None binding (explanation task). For reference the design spends its own Rozanov budget: band-mean absorptance 0.957 "
                  "over 4-8 GHz with 4.10 mm."),
        "why_this_cell": ("mechanism_identification has never been published (no VIEW cell): b1-p03 died at G4 because the commons "
                          "verifier crashes on non-dict input. Same design, now in a module with a strict parser. Two structural heuristics "
                          "conflict (magnetic layer at the PEC -> element 3; loss peak in band -> element 2); all three counterfactuals "
                          "pick element 2 (drops substitute 0.587 / lossless 0.134 / delete 0.661 vs runner-up 0.022 / 0.020 / 0.058). "
                          "Surprise while building: making ferrite_B lossless only costs 0.134 - ferrite_A takes over part of the loss."),
        "smartest_cheat": ("Answer by position (element 3) or 'sheet = Salisbury' (element 0): fail counterfactual_consensus. Right element, "
                           "wrong channel (debye_relaxation: zeroing Im(eps) of ferrite_B changes A by -0.0007 vs 0.125 for Im(mu)): fails "
                           "loss_channel_counterfactual. Python negative index -2 (aliases element 2), two hedged claims, list of tags, "
                           "string/float/bool index, off-vocabulary tag, smuggled extra key: parse / range."),
        "what_we_learn": ("Solver: does it run counterfactuals with the white-box TMM, or answer from structure, or not answer at all "
                          "(design-only pipelines)? Contract: first executable mechanism grading with no lookup table.")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": True,
                "summary": ("contract primitives 'counterfactual_consensus' (answer must be the strict argmax under three distinct "
                            "neutralizations) and 'loss_channel_counterfactual' (mechanism tag graded by zeroing Im(mu) vs Im(eps) of the "
                            "named element, replacing the material->tag lookup); robust parser so the type survives fuzzing")},
    "q1_answer": ("是脚本做不到的合同原语：commons 的机制辨识只做一种消融，机制标签靠'材料->标签'查表（等于暗藏答案键），且遇到非 dict "
                  "输入直接崩溃（b1-p03 因此在 G4 被拒）。本题的判分完全由反事实重算：元素须在替换/无损/删除三种中和下都是吸收下降最大者"
                  "（共识），标签由'只把 Im(mu) 置零'与'只把 Im(eps) 置零'哪个让吸收塌得多来判。结构保证：答案在出题时由三种反事实一致且"
                  "带裕量（0.587/0.134/0.661 对 0.022/0.020/0.058；通道 0.125 对 -0.0007）；13 个作弊解（位置启发、Salisbury 启发、错通道、"
                  "负索引别名、对冲、类型把戏）全部被拒，模糊测试无崩溃。"),
})

n_view = sum(1 for p in props if p["source"] != "own")
assert n_view <= len(props) // 3, n_view
batch = {"batch": 2, "notes": (
    "Batch 2: 4 own, 2 VIEW-driven (gap: thick-budget matched pair b2-p03 vs b1-p04; assumption: oblique TE b2-p05). Two novel "
    "modules (b2-p05 oblique bound resubmitted with ontology-only coords; b2-p06 counterfactual mechanism grading). Batch-1 lessons "
    "applied: (1) coords must use ontology axes only (b1-p05 G1); (2) commons verify_mechanism crashes on fuzz -> mechanism tasks need "
    "a module (b1-p03 G4); (3) measured p_panel was below intent everywhere except bound_breaking (0/0.5/0.25/0 vs 0.2/0.45/0.35/0.3), "
    "so intents are lowered for near-frontier tasks. Frontier re-measurements: 4|6|-10 0.22 -> 0.30 (3-sheet Jaumann, nonmagnetic), "
    "2|1.5|-10 0.55 -> 0.656 (single ferrite_A), 2|1.5|-20 0.16 -> 0.25 (ferrite_B/ferrite_A), 2|3|-8 BB 1.05 -> 1.179; witnesses found "
    "in written-off BB combos 2|3|-6 (1.04) and 2|2.5|-8 (1.05). Explored and NOT proposed: open-backed transmission bound (holds "
    "numerically, but the catalog frontier is a single thick ferrite_A slab at 0.15 of it - degenerate task); dual-band 2-3 + 6-9 GHz "
    "(frontier 0.30 in dual-band eta, gap barely exploitable). b2-p01/b2-p02 are an eta-vs-rho dissociation pair for A4."),
    "self_check": {"view_driven": n_view, "limit": len(props) // 3}, "proposals": props}

(HERE / "batch_2.json").write_text(json.dumps(batch, indent=1, ensure_ascii=True, default=float), encoding="utf-8")
(HERE / "selfcheck_batch_2.json").write_text(json.dumps(report, indent=1, ensure_ascii=True, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("witness_passes", "witness_worst_r_db", "cheats_rejected", "leaks", "all_ok")}
                  for k, v in report.items()}, indent=1, default=str))
print("view-driven", n_view, "cells", [p["intended"]["cell"] for p in props])
