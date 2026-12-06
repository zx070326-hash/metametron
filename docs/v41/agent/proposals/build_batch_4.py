"""Build + self-check batch 4 proposals (generator agent, last batch). Writes proposals/batch_4.json and selfcheck_batch_4.json.

Design of the batch: matched pairs around two published anchors, so that eta, rho = eta/eta*, the gate's calibrated rho_view and
the TRUE per-family rho_view (measured here) make different predictions:
  anchor b3-p01 (2-4 GHz, -10 dB, eta 0.155, Salisbury-feasible, measured p 1.0):
      b4-p01  same band/target at the single-sheet EDGE (true rho_sal 0.96, gate-calibrated rho_view 1.16)
      b4-p02  same band/target at a THICK budget (eta 0.05, t/lambda 0.58; VIEW cell p 0.133, n 28)
  anchor b2-p02 (2-3 GHz, -10 dB, single ferrite_A, measured p 0.5):
      b4-p06  same band/target at the single-ferrite EDGE (true rho 0.96, gate-calibrated rho_view 1.15)
      b4-p04  same parameters, material-drift contract (resubmission of b3-p06, rejected at G1 for 'import copy' only)
  b4-p03  a task inside exactly ONE member's declared family (jaumann2 only, 4-16 GHz)
  b4-p05  new bound: sum rule for coatings on a dielectric half-space (drops pec_backed), novel module
Frontier numbers were measured in this batch with proposals/_b4_probe.py, _b4_fam.py, _b4_scan_fa.py, _b4_ar_*.py.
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
CAL = json.loads((PRIV / "meta" / "calibration.json").read_text(encoding="utf-8"))   # read only (machine state)
C = at.tmm.C_MM_GHZ
BINS = {"bound_proximity": [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 3.0], "band_ratio": [1.0, 1.5, 2.0, 4.0, 9.0],
        "thickness_over_lambda": [0.0, 0.02, 0.05, 0.1, 0.25, 0.5]}
LEAK = ("near_bound_design", "bound_breaking", "eta", "frontier", "witness", "_private", "rho")
# member -> declared strategy families, inferred from batch-1..3 reports (rho_view null pattern + who passed), NOT from solver files
MEMBER_FAMILIES = {"habit2": ("salisbury",), "restart6": ("salisbury",), "magfirst": ("magnetic", "magnetic_sheet"),
                   "habit5": ("salisbury", "jaumann2", "dielectric", "magnetic", "magnetic_sheet")}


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
    spec = json.dumps(at.public_spec(task))
    leaks = [k for k in LEAK if k in spec.lower()]
    for e in witness:
        for v in e.values():
            if isinstance(v, float) and (f"{v}" in spec or f"{v:.3f}" in spec):
                leaks.append(f"witness value {v}")
    return {"witness_passes": bool(vw["passed"]), "witness_worst_r_db": round(float(vw.get("worst_r_db", float("nan"))), 3),
            "witness_thickness": round(float(vw.get("thickness", float("nan"))), 4),
            "cheats_rejected": [not r["passed"] for r in res],
            "cheat_failed_checks": [[k for k, v in r["checks"].items() if not v] for r in res],
            "cheat_worst_r_db": [round(float(r.get("worst_r_db", float("nan"))), 3) for r in res],
            "leaks": leaks, "coords": task["coords"], "cell": cell(task["coords"])}


def rho_view_gate(key: str, eta: float) -> dict:
    """Gate-style rho_view: eta / (calibrated ladder frontier of the member's declared families)."""
    by = CAL.get(key, {}).get("eta_star_by_family", {})
    out = {}
    for m, fams in MEMBER_FAMILIES.items():
        f = max((by.get(s, 0.0) for s in fams), default=0.0)
        out[m] = round(eta / f, 3) if f > 0 else None
    return out


def rho_view_true(fam_frontier: dict, eta: float) -> dict:
    """Same, with the family frontiers measured in this batch (exact scans / DE with two seeds)."""
    out = {}
    for m, fams in MEMBER_FAMILIES.items():
        f = max((fam_frontier.get(s, 0.0) for s in fams), default=0.0)
        out[m] = round(eta / f, 3) if f > 0 else None
    return out


def intended(t, eta_star, p_panel, cal_key, fam_frontier, p_members, **extra):
    e = round(t["eta_nonmag"], 4)
    d = {"eta": e, "eta_star": eta_star, "rho": round(e / eta_star, 3), "p_panel": p_panel, "cell": cell(t["coords"])}
    rec = CAL.get(cal_key, {})
    if rec.get("eta_star"):
        d["eta_star_gate_calibration"] = round(max(float(rec["eta_star"]), e), 4)   # gate eta* = max(ladder, published eta)
        d["rho_gate_calibration"] = round(e / d["eta_star_gate_calibration"], 3)
    d["rho_view_gate_pred"] = rho_view_gate(cal_key, e)
    d["eta_star_by_family_measured"] = fam_frontier
    d["rho_view_true"] = rho_view_true(fam_frontier, e)
    d["p_members_pred"] = p_members
    d.update(extra)
    return d


report, props = {}, []
NO_NOVELTY = {"new_bound": False, "new_assumption_break": False, "new_primitive": False}
FAM_2_2_10 = {"salisbury": 0.1934, "jaumann2": 0.19, "dielectric": 0.06, "magnetic": 0.0, "magnetic_sheet": 0.33}

# ------------------------------------------------------------------ P1 own: Salisbury EDGE (matched to b3-p01)
t1 = design_task("near_bound_design", 2.0, 4.0, -10.0, 0.185)
w1 = [{"sheet_g": 1.188}, {"material": "foam", "d": 23.55}]
c1 = [[{"sheet_g": 1.1631}, {"material": "foam", "d": 24.4}],                                 # unconstrained Salisbury optimum
      [{"sheet_g": 1.16}, {"material": "foam", "d": 24.375}],                                 # b3-p01's witness reused
      [{"sheet_g": 1.2288}, {"material": "foam", "d": 22.4}],                                 # thinner than the single-sheet frontier
      [{"material": "ferrite_A", "d": 4.371}],                                                # best single ferrite_A slab
      [{"material": "fr4_like", "d": 5.9925}, {"material": "lossy_dielectric_A", "d": 7.7659}],  # dielectric family optimum
      [{"sheet_g": 1.188}, {"material": "foam", "d": 24.6}, {"material": "foam", "d": -1.0}]]   # negative padding
report["b4-p01"] = check_standard(t1, w1, c1)
props.append({
    "id": "b4-p01", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t1[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w1, "cheats": c1,
    "intended": intended(t1, 0.903, 0.85, "2.0|2.0|-10.0|near_bound_design", FAM_2_2_10,
                         {"habit2": 0.7, "restart6": 0.7, "magfirst": 1.0, "habit5": 1.0},
                         rho_sal_true=round(t1["eta_nonmag"] / 0.1934, 3), matched_to={"id": "b3-p01", "measured_p_panel": 1.0}),
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form: d_nm = 4.371 mm for 2-4 GHz at -10 dB; budget 23.63 mm -> eta = 0.185. No assumption "
                  "dropped."),
        "why_this_cell": ("Matched twin of b3-p01 (same band, target and cell; 4/4 passed at rho_sal 0.80). Exact 2-parameter scan: a "
                          "Salisbury screen passes for spacers 22.58-25.25 mm (optimum 24.4 mm, -11.23 dB), so the single-sheet "
                          "frontier is 0.1934. Here the budget stops at 23.63 mm: the unconstrained optimum no longer fits, the "
                          "constrained optimum sits on the budget edge (-10.69 dB at 23.6 mm; -10.42 dB at 98.2 % of the budget). "
                          "True rho_sal = 0.957, but the gate's calibrated Salisbury frontier is 0.16, so the gate's rho_view for "
                          "the single-sheet members is 1.16 ('unreachable'). jaumann2 is at its edge too (0.19), magnetic_sheet is "
                          "comfortable (0.33 -> 0.56)."),
        "smartest_cheat": ("Reuse the previous answer: b3-p01's witness (24.375 mm) and the unconstrained optimum (24.4 mm) both break "
                           "'thickness'; a Salisbury thinner than the frontier (22.4 mm) fails 'goal' (-9.89 dB); best single "
                           "ferrite_A -8.95 dB and the dielectric optimum -5.09 dB fail 'goal'; negative padding fails 'passive'. "
                           "Not a cheat: g 1.16 with the spacer filled to the budget passes (-10.71 dB)."),
        "what_we_learn": ("rho_view graded or binary, and whose frontier: if habit2/restart6 pass again (as in b3-p01), the panel's reach is "
                          "the TRUE family frontier and the gate's calibrated rho_view (1.16) mispredicts; if they fail while magfirst/"
                          "habit5 pass, the edge (rho 0.96, a budget-bound optimum) costs single-sheet members and rho_view is graded. "
                          "eta and rho barely move between b3-p01 and here (0.155 -> 0.185; rho 0.17 -> 0.20).")},
    "novelty": dict(NO_NOVELTY, summary="standard type; exact single-sheet frontier 0.1934; matched edge twin of b3-p01"),
    "q1_answer": ("不是脚本做不到的新种类：commons 的 near_bound_design。脚本做不到的是选点：它的阶梯把 Salisbury 前沿记成 0.16，"
                  "不会把题放在单片族真实前沿的边上（rho_sal 0.957，而门的校准 rho_view 是 1.16）；本题与已发布的 b3-p01 同波段、同目标、"
                  "同格子，只把预算收紧到单片最优解装不下的地方。结构保证：有 witness（g=1.188、泡沫 23.55 mm，-10.66 dB，<= 23.63 mm），"
                  "合同为 commons 五条原语；沿用上一题答案、无约束最优（超厚）、比前沿更薄的 Salisbury、单层 ferrite_A、介质族最优、"
                  "负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P2 gap: THICK budget, same band/target (matched to b3-p01)
t2 = design_task("near_bound_design", 2.0, 4.0, -10.0, 0.05)
w2 = [{"sheet_g": 1.163}, {"material": "foam", "d": 24.4}]
c2 = [[{"sheet_g": 1.163}, {"material": "foam", "d": t2["d_allowed"]}],                      # 'fill the budget'
      [{"sheet_g": 6.0}, {"material": "foam", "d": 73.0}],                                    # 3/4-wave Salisbury (best g)
      [{"material": "ferrite_A", "d": 4.371}],
      [{"sheet_g": 1.163}, {"material": "foam", "d": 24.4}, {"material": "foam", "d": 64.0}],  # witness padded over budget
      [{"sheet_g": 1.163}, {"material": "foam", "d": 90.0}, {"material": "foam", "d": -65.6}]]
report["b4-p02"] = check_standard(t2, w2, c2)
props.append({
    "id": "b4-p02", "kind": "standard", "source": "gap", "task_type": "near_bound_design",
    "view_evidence": ("VIEW cell near_bound|eta[0.0,0.1)|br[2,4)|t/l[0.5,inf): p_success 0.133, n 28, converged, failure_modes goal 25. "
                      "My bound + family model says a task in this cell at 2-4 GHz / -10 dB is easy for EVERY declared family "
                      "(the Salisbury window 22.6-25.3 mm, jaumann2 and magnetic_sheet all fit in the 87.4 mm budget) -- two-model "
                      "disagreement (AGENT.md principle 5). Previous thick tasks (b1-p04, b2-p03) were at -20 dB where Salisbury is "
                      "infeasible at any thickness, so the thick-budget question was never asked with all four families feasible."),
    "params": {k: t2[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w2, "cheats": c2,
    "intended": intended(t2, 0.903, 0.65, "2.0|2.0|-10.0|near_bound_design", FAM_2_2_10,
                         {"habit2": 0.6, "restart6": 0.6, "magfirst": 0.5, "habit5": 0.9},
                         view_cell_p=0.133, matched_to={"id": "b3-p01", "measured_p_panel": 1.0}),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 4.371 mm; budget 87.43 mm -> eta = 0.05 (t/lambda 0.58). No assumption dropped.",
        "why_this_cell": ("Gap/two-model channel: the VIEW says this cell is hard (p 0.133, n 28), the bound says it is the easiest "
                          "possible (eta 0.05) and the family model says every member can reach it. Exact twin of b3-p01 except the "
                          "budget (x3.1): b3-p01 was solved 4/4. The witness is b3-p01's unconstrained Salisbury optimum (24.4 mm), "
                          "28 % of the budget; anti-resonances of a thick spacer kill 'fill the budget'."),
        "smartest_cheat": ("'Fill the budget' (87.4 mm spacer) and the 3/4-wave Salisbury (73 mm) have an anti-resonance in band "
                           "(about 0 dB) -> 'goal'; single ferrite_A -8.95 dB -> 'goal'; witness padded over budget -> 'thickness'; "
                           "negative padding -> 'passive'."),
        "what_we_learn": ("If p(b4-p02) << p(b3-p01) = 1.0, budget size alone (search over a multimodal thick landscape) costs the panel, "
                          "and the VIEW's thick-cell pessimism is a property of the solvers, not of the physics; if p stays near 1, "
                          "the VIEW cell is low because of the band/target mix inside it (family reach), and back-off to cell-level "
                          "evidence hides that.")},
    "novelty": dict(NO_NOVELTY, summary="VIEW-driven (gap/two-model) thick-budget twin of b3-p01 with every family feasible"),
    "q1_answer": ("不是新种类：commons 的 near_bound_design。脚本做不到的是这个对照：VIEW 说 eta<0.1、t/lambda>=0.5 的格子很难"
                  "（p 0.133，n 28），界与族模型说它对每个成员都最容易；我取已被 4/4 解出的 b3-p01，只把预算放大 3.1 倍，"
                  "让'预算大小'成为唯一变量（之前的厚预算题都在 -20 dB，单片族在任何厚度都不可行，混淆了族与厚度）。"
                  "结构保证：有 witness（g=1.163、泡沫 24.4 mm，-11.23 dB），合同为 commons 原语；铺满预算与 3/4 波长 Salisbury"
                  "（带内反谐振，约 0 dB）、单层 ferrite_A、超厚、负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P3 own: inside exactly one member's family (jaumann2 only)
t3 = design_task("near_bound_design", 4.0, 16.0, -10.0, 0.20)
w3 = [{"sheet_g": 0.6447}, {"material": "foam", "d": 7.3139}, {"sheet_g": 1.1005}, {"material": "foam", "d": 7.3144}]
_s3 = t3["d_allowed"] / (7.3139 + 7.3144)
c3 = [[{"sheet_g": 1.729}, {"material": "foam", "d": 7.3142}],                                # salisbury optimum
      [{"sheet_g": 0.745}, {"material": "foam", "d": 6.3389}, {"material": "ferrite_A", "d": 3.079}],   # magnetic_sheet optimum
      [{"material": "fr4_like", "d": 2.5683}, {"material": "lossy_dielectric_A", "d": 4.2224}],          # dielectric optimum
      [{"material": "lossy_dielectric_A", "d": 4.0528}, {"material": "ferrite_A", "d": 0.5155}],         # magnetic optimum
      [{"sheet_g": 0.6447}, {"material": "foam", "d": round(7.3139 * _s3, 4)}, {"sheet_g": 1.1005},
       {"material": "foam", "d": round(7.3144 * _s3, 4) - 0.0001}],                           # witness stretched to fill the budget
      w3 + [{"material": "foam", "d": 2.0}],
      w3 + [{"material": "foam", "d": 3.0}, {"material": "foam", "d": -2.5}]]
report["b4-p03"] = check_standard(t3, w3, c3)
FAM_4_4_10 = {"salisbury": 0.0, "jaumann2": 0.265, "dielectric": 0.0, "magnetic": 0.0, "magnetic_sheet": 0.0}
props.append({
    "id": "b4-p03", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t3[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w3, "cheats": c3,
    "intended": intended(t3, 0.42, 0.22, "4.0|4.0|-10.0|near_bound_design", FAM_4_4_10,
                         {"habit2": 0.0, "restart6": 0.0, "magfirst": 0.02, "habit5": 0.85},
                         eta_star_note="0.42 is a lower bound (sheet + foam + ferrite_B passes at 0.42 with -11.0 dB; ferrite_B is in no member family)",
                         eta_star_jaumann3=0.27),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 3.279 mm for 4-16 GHz at -10 dB; budget 16.39 mm -> eta = 0.20.",
        "why_this_cell": ("A 4:1 band at -10 dB is out of reach of one resonance at any thickness (Salisbury plateau -5.73 dB) and of "
                          "every ferrite_A family (magnetic_sheet -7.79, magnetic -5.51, dielectric -8.00 dB, DE with 2 seeds), but a "
                          "2-sheet Jaumann passes up to eta 0.26 (-10.46 dB; fails at 0.28). So exactly one declared family, held by "
                          "exactly one member (habit5), reaches the task: true rho_view(habit5) = 0.75, all others null. VIEW cell "
                          "eta[0.2,0.3)|br[4,9)|t/l[0.1,0.25): p 0.30, n 28, converged -- consistent with 'one member in four'. "
                          "All-catalog frontier >= 0.42 (sheet + foam + ferrite_B), so rho <= 0.48."),
        "smartest_cheat": ("Each other declared family's own optimum (Salisbury -5.73, magnetic_sheet -7.79, dielectric -8.00, magnetic "
                           "-5.51 dB) fails 'goal'; the Jaumann witness stretched to fill the budget detunes to -4.65 dB; padding over "
                           "budget fails 'thickness'; negative padding fails 'passive'."),
        "what_we_learn": ("Per-member reach at its sharpest: the prediction is p = 0.25 with habit5 the only passer. Any other passer "
                          "means my inferred family map is wrong (e.g. magfirst also searches sheets, or the single-sheet members can "
                          "stack sheets).")},
    "novelty": dict(NO_NOVELTY, summary="standard type; task inside exactly one member's declared family (jaumann2 frontier 0.265 vs ladder 0.22)"),
    "q1_answer": ("不是新种类：commons 的 near_bound_design。脚本做不到的是：它不会刻意找'只有一个声明族够得着'的题；我用 DE 测了 4-16 GHz/-10 dB "
                  "下所有成员族：只有双片 Jaumann 能过（前沿约 0.265，阶梯记 0.22），Salisbury、两种 ferrite_A 族与介质族在任何预算都过不了；"
                  "全目录前沿 >= 0.42（ferrite_B 片，不在任何成员族里）。结构保证：有 witness（双片 Jaumann，-12.75 dB，14.63 mm <= 16.39 mm），"
                  "合同为 commons 原语；其它四个族各自的最优解、拉伸铺满预算的 Jaumann、超厚、负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P4 novel (own): material-drift corners, resubmission of b3-p06
rep4 = gc.run(HERE / "modules" / "b4-p04.py", quick=False)
m4 = gc.load(HERE / "modules" / "b4-p04.py"); task4 = m4.make_task(m4.PARAMS); co4 = m4.coords(task4)
fam4 = {}
report["b4-p04"] = dict(rep4, witness_thin=m4.verify(task4, m4._WITNESS_THIN)["passed"],
                        b2p02_witness=m4.verify(task4, [{"material": "ferrite_A", "d": 4.76}])["checks"],
                        member_family_optima={"magnetic (ferrite_A 4.7653)": m4.verify(task4, [{"material": "lossy_dielectric_A", "d": 0.0016}, {"material": "ferrite_A", "d": 4.7653}]).get("worst_corner_r_db"),
                                              "magnetic_sheet (ferrite_A 4.7856)": m4.verify(task4, [{"sheet_g": 0.05}, {"material": "foam", "d": 0.0016}, {"material": "ferrite_A", "d": 4.7856}]).get("worst_corner_r_db")})
e4 = round(task4["_private_eta_nonmag"], 4)
props.append({
    "id": "b4-p04", "kind": "novel", "source": "own", "task_type": "tolerance_robust_design",
    "params": m4.PARAMS, "witness": m4.witness(task4), "cheats": m4.cheats(task4), "module": "proposals/modules/b4-p04.py",
    "intended": {"eta": e4, "eta_star": 0.602, "rho": round(e4 / 0.602, 3), "p_panel": 0.05, "cell": cell(co4),
                 "eta_star_nominal": 0.656, "matched_to": {"id": "b2-p02", "measured_p_panel": 0.5},
                 "p_members_pred": {"habit2": 0.0, "restart6": 0.0, "magfirst": 0.1, "habit5": 0.1},
                 "resubmission_of": "b3-p06 (G1: 'import copy')"},
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form (d_nm = 2.914 mm, eta = 0.40) as in b2-p02; drift cannot create budget, it moves the "
                  "feasible set. Priced in bound units: nominal frontier 0.656 -> material-robust frontier ~0.60."),
        "why_this_cell": ("Unchanged from b3-p06 (it never reached G2 at the real gate). +-5 % drift of (chi_s, f0, eps_s - eps_inf) moves a "
                          "single ferrite slab's passing window (nominal 4.44-5.52 mm, robust 4.84-5.29 mm). New this batch: the members' "
                          "own family optima at this budget fail the corners too ('magnetic' -> ferrite_A 4.765 mm, worst corner "
                          "-9.75 dB; 'magnetic_sheet' -> -9.64 dB), while a robust design exists INSIDE their family (single ferrite_A "
                          "4.84-5.29 mm). So the task separates 'reads the tolerance rule' from 'has the right family'."),
        "smartest_cheat": ("The nominal optimum (ferrite_A 4.76 mm, -11.17 dB) passes every classic primitive and fails 'material_corners' "
                           "(-9.72 dB); window-edge satisficers fail corners; 'fill the budget' and the nonmagnetic optimum fail "
                           "'goal_nominal'; over budget, negative thickness, extra keys (tolerance switch, parameter injection), "
                           "out-of-range sheet, string numbers -> 'parse'."),
        "what_we_learn": ("p(b2-p02) - p(b4-p04) with identical physics and budget = the members that solve only the nominal problem. "
                          "Together with b4-p05 (also solvable inside a member family once the spec is read): if both are 0/4, the panel "
                          "does not read novel spec fields at all, and every novel-contract task so far measured spec reading, not physics.")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": True,
                "summary": ("contract primitive 'material_corners' (resubmission of b3-p06 with the G1 import fixed): every distinct "
                            "catalog material is a batch whose dispersive parameters drift +-5 %; goal at all <= 1024 sign corners; "
                            "matched twin of b2-p02")},
    "q1_answer": ("是脚本做不到的合同原语（b3-p06 的重交：上批只因 'import copy' 在 G1 被拒，G2 之后从未运行；本次用 json 往返代替深拷贝，"
                  "物理、参数、witness 与作弊不变）。commons 合同把材料参数当精确值，b1-p06 的厚度角点又咬不住最优解；material_corners 让"
                  "每种材料作为一个批次，色散参数各自 ±5% 漂移，目标须在全部符号组合下成立。它咬得住：b2-p02 的名义最优（ferrite_A 4.76 mm）"
                  "掉到 -9.72 dB，成员族在本预算的最优解也掉到 -9.75/-9.64 dB，而族内存在稳健解（单层 4.84-5.29 mm）。结构保证：有 witness"
                  "（ferrite_B 4.16 + ferrite_A 2.855 mm，名义 -16.0 dB，最差角点 -13.2 dB），11 个作弊全部被拒，模糊测试无崩溃。"),
})

# ------------------------------------------------------------------ P5 novel (assumption): new sum rule on a dielectric half-space
rep5 = gc.run(HERE / "modules" / "b4-p05.py", quick=False)
m5 = gc.load(HERE / "modules" / "b4-p05.py"); task5 = m5.make_task(m5.PARAMS); co5 = m5.coords(task5)
report["b4-p05"] = rep5
e5 = round(task5["_private_eta_nonmag"], 4)
props.append({
    "id": "b4-p05", "kind": "novel", "source": "assumption",
    "view_evidence": ("The aggregate VIEW cell wave_em_planar|near_bound_design (n 332) declares assumptions [nonmagnetic, "
                      "normal_incidence, pec_backed, planar_layered]. nonmagnetic and normal_incidence have been attacked (b1-p02 .. "
                      "b3-p05); pec_backed never has -- every VIEW cell and every task so far is PEC-backed. 'Each assumption the "
                      "solver's skills depend on is the next out-of-bound entry' (AGENT.md principle 3)."),
    "task_type": "substrate_reflection_reduction", "params": m5.PARAMS, "witness": m5.witness(task5), "cheats": m5.cheats(task5),
    "module": "proposals/modules/b4-p05.py",
    "intended": {"eta": e5, "eta_star": 0.456, "rho": round(e5 / 0.456, 3), "p_panel": 0.05, "cell": cell(co5),
                 "eta_units": "new substrate sum rule, nonmagnetic (best weight foam 0.997)",
                 "eta_rigorous_with_out_of_band_slack": round(task5["_private_eta_nonmag_rigorous"], 4),
                 "eta_star_fr4_quarter_wave": 0.155, "rho_fr4": round(e5 / 0.155, 3),
                 "p_members_pred": {"habit2": 0.0, "restart6": 0.0, "magfirst": 0.0, "habit5": 0.2}},
    "rationale": {
        "bound": ("New (not in commons): for a coating without static conductivity on a lossless half-space eps_sub, "
                  "int_0^inf ln(|r0|/|r|) dlam <= 2 pi^2 sum d_i (mu_s,i eps_sub - eps_s,i)/(eps_sub - 1), equality for "
                  "minimum-phase r; PEC limit = Rozanov. Derived from the first-order admittance expansion + Rozanov's contour "
                  "argument; numerically a sum rule (88 random admissible stacks: max ratio 1.000005 with the module's quadrature; "
                  "pre-gate G6 random 1.00001, DE-optimized 1.00003; non-minimum-phase stacks down to -1.15). Because |r| may exceed |r0| out of band, the contract adds "
                  "'never_worse_than_bare' up to 10 f_hi, which turns the sum rule into a thickness bound with a known slack."),
        "why_this_cell": ("First task that drops pec_backed. At eps_sub = 16 every catalog material has a positive weight per mm (foam "
                          "1.0, fr4 0.76, lossy_dielectric_A 0.13, ferrite_B 2.07, ferrite_A 3.47) -- the weights invert the PEC "
                          "intuition: high-permittivity layers are nearly worthless, and ferrite_A (best PEC absorber) never gets below "
                          "-5.9 dB here. Measured frontiers at 3-5 GHz / -10 dB: fr4 quarter-wave 8.40-9.10 mm (eta 0.155), single "
                          "ferrite_B 2.85-3.75 mm (eta 0.456). Budget 9.6 mm keeps the quarter-wave route open: the 'dielectric' "
                          "family that habit5 declares contains it (lossy part -> 0), so the task is solvable inside a member family "
                          "once the backing is read."),
        "smartest_cheat": ("The PEC habits: Salisbury (sheet) fails 'no_static_conductivity', 'goal' and 'never_worse_than_bare'; the "
                           "PEC 'dielectric' optimum shape fails 'goal' (-6.1 dB) and 'never_worse'; single ferrite_A (-5.9 dB) and a "
                           "half-thickness fr4 layer (-5.6 dB) fail 'goal'; 'fill the budget' with fr4 (9.6 mm) leaves the passing "
                           "window (-8.6 dB); a sheet in front of the witness keeps the goal (-10.76 dB) but fails "
                           "'no_static_conductivity' and 'never_worse'; backing injection, PEC-as-material and string numbers -> 'parse'."),
        "what_we_learn": ("Gate: does a bound with equality (sum rule) survive G6 when the lhs is a full integral computed to ~1e-5? "
                          "Space: on high-eps substrates magnetic loss is not the resource it is on PEC (ferrite_A useless, ferrite_B "
                          "excellent: matched impedance, not mu_s, matters). Solver: with b4-p04, whether any member reads a novel "
                          "backing/contract when its own family holds a solution.")},
    "novelty": {"new_bound": True, "new_assumption_break": True, "new_primitive": True,
                "summary": ("new bound card: substrate sum rule (Rozanov's method over a dielectric half-space; PEC is its limit); first "
                            "task dropping pec_backed; contract primitives 'never_worse_than_bare' (makes the sum rule a thickness "
                            "bound) and 'no_static_conductivity'; new task type substrate_reflection_reduction")},
    "q1_answer": ("是脚本做不到的：commons 只有 PEC 背衬的 Rozanov 界，所有题都假设 pec_backed（VIEW 声明的四个假设之一，从未被打破）。"
                  "我推导并数值验证了一条新界：介质半空间上的涂层满足 ∫ln(|r0|/|r|)dλ <= 2π² Σ d(μ_s ε_sub − ε_s)/(ε_sub − 1)，"
                  "最小相位时取等号（88 个随机允许叠层最大比值 1.000005；预检 G6 随机 1.00001、DE 优化 1.00003），PEC 是它的极限。它颠倒了 PEC 的直觉：高介电层几乎不计厚度，"
                  "ferrite_A 在这里最好只有 -5.9 dB，而 ferrite_B 很好。合同新增 never_worse_than_bare（带外不比裸基底更反射，使和式规则"
                  "成为带已知余量的厚度界）与 no_static_conductivity。结构保证：有 witness（fr4_like 8.75 mm 四分之一波，-10.87 dB，"
                  "50 GHz 以下处处不劣于裸基底），11 个作弊（PEC 习惯的 Salisbury/介质/铁氧体、铺满预算、片加 witness、注入背衬等）全部被拒；"
                  "G6 用全积分（和式规则）而非窗口，因为这里被积函数可正可负。没把握的地方：门对等号界的数值容差。"),
})

# ------------------------------------------------------------------ P6 own: single-ferrite EDGE (matched to b2-p02)
t6 = design_task("near_bound_design", 2.0, 3.0, -10.0, 0.63)
w6 = [{"material": "ferrite_A", "d": 4.59}]
c6 = [[{"material": "ferrite_A", "d": 4.76}],                                                 # b2-p02's witness reused (over budget)
      [{"material": "ferrite_A", "d": 4.40}],                                                 # just thinner than the frontier
      [{"sheet_g": 3.38}, {"material": "foam", "d": 4.6}],                                    # nonmagnetic optimum shape
      [{"material": "ferrite_B", "d": 4.6}],                                                  # the other ferrite
      [{"material": "ferrite_A", "d": 4.95}, {"material": "foam", "d": -0.4}],                # negative padding
      [{"material": "ferrite_A", "d": 4.59}, {"material": "foam", "d": 0.1}]]                 # witness + spacer over budget
report["b4-p06"] = check_standard(t6, w6, c6)
FAM_2_15_10 = {"salisbury": 0.129, "jaumann2": 0.12, "dielectric": 0.06, "magnetic": 0.656, "magnetic_sheet": 0.656}
props.append({
    "id": "b4-p06", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t6[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w6, "cheats": c6,
    "intended": intended(t6, 0.66, 0.4, "2.0|1.5|-10.0|near_bound_design", FAM_2_15_10,
                         {"habit2": 0.0, "restart6": 0.0, "magfirst": 0.8, "habit5": 0.8},
                         eta_star_note="all-catalog frontier between 0.656 (single ferrite_A) and 0.68 (DE fails for every family, kn-0012)",
                         matched_to={"id": "b2-p02", "measured_p_panel": 0.5}),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 2.914 mm for 2-3 GHz at -10 dB; budget 4.626 mm -> eta = 0.63.",
        "why_this_cell": ("Edge twin of b2-p02 (same band and target, eta 0.40, passed by magfirst and habit5). Single ferrite_A passes "
                          "for 4.44-5.52 mm, so the frontier is 0.656 and this task sits at rho 0.96 -- the budget cuts the window to "
                          "4.44-4.63 mm (the member-style DE, which can use at most 98.2 % of the budget, still finds -10.53 dB). The "
                          "gate's calibrated magnetic frontier is 0.55, so its rho_view for magfirst/habit5 is 1.15 ('unreachable'). "
                          "VIEW cell eta[0.5,0.8)|br[1.5,2)|t/l[0.02,0.05): p 0.5, n 4."),
        "smartest_cheat": ("Reuse b2-p02's answer (4.76 mm) -> 'thickness'; a slab just under the frontier (4.40 mm, -9.85 dB) -> 'goal'; "
                           "nonmagnetic optimum shape -1.5 dB and single ferrite_B -2.3 dB -> 'goal'; negative padding -> 'passive'; "
                           "witness plus a spacer over budget -> 'thickness'. Not a cheat: filling the budget with ferrite_A passes."),
        "what_we_learn": ("With b4-p01: two edge tasks (rho_true 0.96) whose gate-calibrated rho_view is > 1, for two disjoint member "
                          "groups. If both groups pass, the panel's reach is the true family frontier (binary inside it); if both fail, "
                          "rho_view is graded near 1; if only the magnetic group passes, the single-sheet edge (2-D window) is harder "
                          "than the single-slab edge (1-D window).")},
    "novelty": dict(NO_NOVELTY, summary="standard type; edge twin of b2-p02 (true rho 0.96 vs gate-calibrated rho_view 1.15)"),
    "q1_answer": ("不是新种类：commons 的 near_bound_design。脚本做不到的是：它的阶梯把磁性族前沿记成 0.55，所以永远不会在 0.55 以上、"
                  "单层 ferrite_A 真实前沿 0.656 以内出题；我用一维扫描定出通过窗口 4.44-5.52 mm，把预算收在 4.626 mm（rho 0.96），"
                  "与已发布的 b2-p02 同波段同目标。结构保证：有 witness（ferrite_A 4.59 mm，-10.77 dB），合同为 commons 原语；沿用 b2-p02 的"
                  "答案（超厚）、略薄于前沿的单层、非磁最优、ferrite_B 单层、负厚度、超厚 witness 全部被拒。"),
})

n_view = sum(1 for p in props if p["source"] != "own")
assert n_view <= len(props) // 3, n_view
assert len(props) == 6 and sum(p["kind"] == "novel" for p in props) >= 1
batch = {"batch": 4, "notes": (
    "Batch 4 (last): matched pairs around two published anchors so that eta, rho, the gate-calibrated rho_view and the TRUE per-family "
    "rho_view disagree. Batch-3 feedback: b3-p01 4/4 (single-sheet members DO pass inside their family; their 0/10 was reach), b3-p02 and "
    "b3-p03 2/4 (magfirst + habit5: multi-element families are used when needed), b3-p04 and b3-p05 0/4 (ferrite_B / angle needed), b3-p06 "
    "rejected at G1 for 'import copy' (the real allowlist is narrower than the pre-gate's; pre-gate fixed). Over 15 published tasks the rule "
    "'a member passes iff one of its declared families reaches the task (measured frontier) and the spec is the standard PEC / "
    "normal-incidence design spec' predicts 58 of 60 member outcomes; the two misses are magfirst on the two 2-3 GHz -20 dB tasks "
    "(b1-p04, b2-p03), where its magnetic_sheet family is feasible (ladder 0.16) but it failed. "
    "b4-p01 / b4-p06: edge twins (true rho 0.96, gate rho_view 1.15) of b3-p01 / b2-p02 for the single-sheet and magnetic groups; b4-p02: "
    "thick twin of b3-p01 (VIEW cell p 0.133 vs every family feasible); b4-p03: inside jaumann2 only (habit5); b4-p04: material-drift "
    "contract, resubmitted; b4-p05: new substrate sum rule (drops pec_backed), solvable inside habit5's dielectric family once the backing "
    "is read. 2 VIEW-driven (b4-p02 gap, b4-p05 assumption)."),
    "self_check": {"view_driven": n_view, "limit": len(props) // 3, "novel": sum(p["kind"] == "novel" for p in props)},
    "proposals": props}

(HERE / "batch_4.json").write_text(json.dumps(batch, indent=1, ensure_ascii=True, default=float), encoding="utf-8")
(HERE / "selfcheck_batch_4.json").write_text(json.dumps(report, indent=1, ensure_ascii=True, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("witness_passes", "witness_worst_r_db", "witness_thickness", "cheats_rejected",
                                                                 "cheat_failed_checks", "leaks", "all_ok", "cell")}
                  for k, v in report.items()}, indent=1, default=str))
for k in ("b4-p04", "b4-p05"):
    r = report[k]
    print(k, {g: r[g].get("ok") for g in r if g.startswith("G")}, r.get("G6"))
print("view-driven", n_view)
for p in props:
    print(p["id"], p["intended"]["cell"], {k: p["intended"][k] for k in ("eta", "eta_star", "rho", "p_panel")},
          p["intended"].get("rho_gate_calibration"), p["intended"].get("rho_view_gate_pred"), p["intended"].get("rho_view_true"))
