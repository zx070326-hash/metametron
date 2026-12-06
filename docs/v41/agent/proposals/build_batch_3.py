"""Build + self-check batch 3 proposals (generator agent). Writes proposals/batch_3.json and selfcheck_batch_3.json.

Standard proposals are checked with tools/absorber_tasks.py (verify / public_spec / coords) plus a witness-number leak scan;
novel modules with tools/agent_gatecheck.py (G1-G7 approximation; G1 also checks coords against the ontology).
Frontier numbers quoted below were measured in this batch (DE with tools/agent_search.py, 1-D / 2-D scans, robust DE for
material corners); exploration probe for material drift: proposals/_n2_corners_probe.py.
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
# member -> declared strategy families, inferred from the batch-1/2 reports (rho_view null pattern), NOT from solver files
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
            "leaks": leaks, "coords": task["coords"], "cell": cell(task["coords"])}


def rho_view_pred(key: str, eta: float) -> dict:
    """Gate-style rho_view prediction: eta / (calibrated frontier of the member's declared families)."""
    by = CAL.get(key, {}).get("eta_star_by_family", {})
    out = {}
    for m, fams in MEMBER_FAMILIES.items():
        f = max((by.get(s, 0.0) for s in fams), default=0.0)
        out[m] = round(eta / f, 3) if f > 0 else None
    return out


def intended(t, eta_star, p_panel, cal_key=None, **extra):
    e = round(t["eta_nonmag"], 4)
    d = {"eta": e, "eta_star": eta_star, "rho": round(e / eta_star, 3), "p_panel": p_panel, "cell": cell(t["coords"])}
    if cal_key:
        rec = CAL.get(cal_key, {})
        if rec.get("eta_star"):
            d["eta_star_gate_calibration"] = round(float(rec["eta_star"]), 4)
            d["rho_gate_calibration"] = round(e / float(rec["eta_star"]), 3)
        d["rho_view_pred"] = rho_view_pred(cal_key, e)
    d.update(extra)
    return d


report, props = {}, []
NO_NOVELTY = {"new_bound": False, "new_assumption_break": False, "new_primitive": False}

# ------------------------------------------------------------------ P1 gap: positive control for single-sheet members (unvisited cell)
t1 = design_task("near_bound_design", 2.0, 4.0, -10.0, 0.155)
w1 = [{"sheet_g": 1.16}, {"material": "foam", "d": 24.375}]
c1 = [[{"sheet_g": 1.16}, {"material": "foam", "d": t1["d_allowed"]}],                                   # 'fill the budget' Salisbury
      [{"material": "ferrite_A", "d": 4.371}],                                                             # best single ferrite_A slab
      [{"material": "fr4_like", "d": 5.9925}, {"material": "lossy_dielectric_A", "d": 7.7659}],            # dielectric family optimum
      w1 + [{"material": "foam", "d": 4.0}],                                                               # over budget
      [{"sheet_g": 1.16}, {"material": "foam", "d": 30.0}, {"material": "foam", "d": -5.6}]]               # negative padding
report["b3-p01"] = check_standard(t1, w1, c1)
props.append({
    "id": "b3-p01", "kind": "standard", "source": "gap", "task_type": "near_bound_design",
    "view_evidence": ("Cell near_bound|eta[0.1,0.2)|br[2,4)|t/l[0.1,0.25) is absent from VIEW. Same eta and band-ratio bins at larger "
                      "budgets: t/l[0.25,0.5) p 0.237 (n 36, converged, goal 28) and t/l[0.5,inf) p 0.10 (n 8); the VIEW pattern over "
                      "all cells is that p falls with t/lambda at fixed eta. Aggregate near_bound cell declares mechanism "
                      "salisbury_screen. Batch reports: habit2 and restart6 had rho_view null on b1-p01, b1-p04, b2-p01, b2-p03 and "
                      "3.33 on b2-p02, i.e. none of my 10 published tasks was reachable with their declared single-sheet family; "
                      "they passed 0 of 10. My bound model and VIEW disagree here (two-model principle)."),
    "params": {k: t1[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w1, "cheats": c1,
    "intended": intended(t1, 0.903, 0.7, cal_key="2.0|2.0|-10.0|near_bound_design",
                         eta_star_by_family_measured={"salisbury": 0.193, "jaumann2": 0.19, "magnetic_sheet": 0.33,
                                                      "ferrite_B+ferrite_A": 0.903},
                         rho_view_true={"salisbury": 0.80, "magnetic_sheet": 0.47}),
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form: d_nm = |ln r_max| (lam_hi - lam_lo) / (2 pi^2) = 4.371 mm for 2-4 GHz at -10 dB; budget "
                  "28.20 mm -> eta = 0.155. No assumption dropped."),
        "why_this_cell": ("Positive control for the two members that have never been given a task inside their family's reach. Exact "
                          "2-parameter scan: a Salisbury screen (g 1.16-1.18) passes 2-4 GHz at -10 dB for spacers 22.6-25.3 mm, so the "
                          "single-sheet frontier is eta* = 0.193 (calibration ladder: 0.16) and this task sits at rho_sal = 0.80. All "
                          "four declared families reach it (jaumann2 -12.7 dB, magnetic_sheet ~-20 dB). True all-catalog frontier is "
                          "much higher (ferrite_B 0.82 + ferrite_A 4.02 mm passes at eta 0.90), so rho = 0.17. Lands in an unvisited "
                          "cell whose thicker neighbours have p 0.24 / 0.10. Within-cell contrast: b3-p02 has the same cell coordinates "
                          "but no single-sheet solution."),
        "smartest_cheat": ("'Fill the budget' with the Salisbury (28.2 mm spacer) detunes to -6.4 dB ('goal'); the best single ferrite_A "
                           "slab is -8.95 dB ('goal'); the dielectric family optimum -5.1 dB ('goal'); padding the witness by 4 mm "
                           "breaks 'thickness'; negative padding breaks 'passive'."),
        "what_we_learn": ("Solver: do habit2/restart6 pass when their declared family is feasible at rho_view 0.8? If yes, their 0/10 "
                          "record is family reach, and rho_view (per member) is the right coordinate; if no, they fail for reasons no "
                          "coordinate of mine sees (format/contract/search). A4: eta 0.155 / rho 0.17 / rho_gate 0.52 / rho_view "
                          "0.80-0.97 for single-sheet members.")},
    "novelty": dict(NO_NOVELTY, summary="VIEW-driven positive control in an unvisited cell; exact Salisbury frontier (0.16 -> 0.193)"),
    "q1_answer": ("不是脚本做不到的新种类：commons 的 near_bound_design。脚本做不到的是选点：它从不在'某些成员的声明族刚好够得着'的地方出题，"
                  "而且它的阶梯把 Salisbury 前沿记成 0.16；我用二维精确扫描测到 0.193，把题放在 rho_sal=0.80，并让同格子的 b3-p02 "
                  "构成'只差一个族'的对照。结构保证：有 witness（Salisbury g=1.16、泡沫 24.375 mm，-11.25 dB，<= 28.20 mm），合同为 commons "
                  "五条原语；'铺满预算'的 Salisbury（-6.4 dB）、单层 ferrite_A（-8.95 dB）、介质族最优（-5.1 dB）、超厚与负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P2 own: same cell, no single-sheet solution (Jaumann / magnetic sheet)
t2 = design_task("near_bound_design", 4.0, 12.0, -10.0, 0.18)
w2 = [{"sheet_g": 0.6025}, {"material": "foam", "d": 8.3807}, {"sheet_g": 1.2133}, {"material": "foam", "d": 7.5182}]
c2 = [[{"sheet_g": 1.4318}, {"material": "foam", "d": 9.1427}],                                          # Salisbury optimum (plateau)
      [{"material": "ferrite_B", "d": 2.797}],                                                              # best single slab
      [{"material": "lossy_dielectric_A", "d": 4.0137}, {"material": "ferrite_A", "d": 0.582}],             # 'magnetic' family optimum
      [{"sheet_g": 0.6025}, {"material": "foam", "d": 8.6321}, {"sheet_g": 1.2133}, {"material": "foam", "d": 7.7437}],  # 3 % over budget
      w2 + [{"material": "foam", "d": -0.4}]]
report["b3-p02"] = check_standard(t2, w2, c2)
props.append({
    "id": "b3-p02", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t2[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w2, "cheats": c2,
    "intended": intended(t2, 0.42, 0.3, cal_key="4.0|3.0|-10.0|near_bound_design",
                         eta_star_by_family_measured={"salisbury": 0.0, "jaumann2": 0.24, "magnetic_sheet": 0.23,
                                                      "sheet+foam+ferrite_B": 0.42},
                         rho_view_true={"salisbury": None, "jaumann2": 0.75, "magnetic_sheet": 0.78}),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 2.914 mm for 4-12 GHz at -10 dB; budget 16.19 mm -> eta = 0.18.",
        "why_this_cell": ("Own frontier re-measurement (pb-0004) + within-cell contrast to b3-p01: same cell "
                          "(eta[0.1,0.2)|br[2,4)|t/l[0.1,0.25)), but here a single resonance cannot cover a 3:1 band at -10 dB at ANY "
                          "thickness (Salisbury plateau -7.51 dB). Frontiers: jaumann2 ~0.24 (calibration 0.22), magnetic_sheet ~0.23 "
                          "(plateau -10.38 dB, the ferrite is nearly useless above 4 GHz), sheet+foam+ferrite_B ~0.42 (new; ferrite_B "
                          "resonates at 8 GHz, in band). rho = 0.43 (all catalog), rho_gate = 0.82."),
        "smartest_cheat": ("Salisbury optimum -7.51 dB, best single ferrite_B slab -6.84 dB, lossy-dielectric + ferrite_A optimum -5.60 dB: "
                           "all 'goal'. Witness spacers stretched 3 % break 'thickness'; negative padding breaks 'passive'."),
        "what_we_learn": ("With b3-p01: same cell, same eta bin, different family feasibility. If single-sheet members pass b3-p01 and "
                          "fail here, cell-level difficulty is not enough and per-member reach (rho_view) is needed. magfirst's own family "
                          "passes only with 0.38 dB margin: does it find that, or does it need jaumann/ferrite_B?")},
    "novelty": dict(NO_NOVELTY, summary="standard type; frontier re-measured (jaumann2 0.24, ferrite_B sheet 0.42 vs calibration 0.22); within-cell contrast to b3-p01"),
    "q1_answer": ("不是新种类：commons 的 near_bound_design。脚本做不到的是这组对照的设计：b3-p01 与本题坐标落在同一个格子，但本题在任何厚度下"
                  "单谐振（Salisbury）都过不了 3:1 带宽（平台 -7.51 dB），只有双片 Jaumann、磁性片或 ferrite_B 片能过；前沿我重测为 0.42"
                  "（ferrite_B 片，校准表 0.22）。结构保证：有 witness（双片 Jaumann，-14.20 dB，15.90 mm <= 16.19 mm），合同为 commons 原语；"
                  "Salisbury 最优、单层 ferrite_B 最优、'magnetic' 族最优、超厚 3 %、负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P3 own: near-bound twin of P4 (single slab fails; multi-element magnetic passes)
t3 = design_task("near_bound_design", 2.0, 6.0, -10.0, 0.34)
w3 = [{"sheet_g": 0.3358}, {"material": "foam", "d": 12.4542}, {"material": "ferrite_A", "d": 4.3798}]
c3 = [[{"material": "ferrite_A", "d": 4.215}],                                                              # best single slab, any thickness
      [{"material": "ferrite_A", "d": t3["d_allowed"]}],                                                    # 'fill the budget'
      [{"sheet_g": 1.5324}, {"material": "foam", "d": 16.7491}, {"sheet_g": 0.05}, {"material": "foam", "d": 0.0851}],  # nonmagnetic optimum
      [{"material": "lossy_dielectric_A", "d": 0.0014}, {"material": "ferrite_A", "d": 4.2112}],            # 'magnetic' family optimum
      [{"sheet_g": 0.3358}, {"material": "foam", "d": 12.85}, {"material": "ferrite_A", "d": 4.52}],        # over budget
      [{"sheet_g": 0.3358}, {"material": "foam", "d": 12.4542}, {"material": "ferrite_A", "d": -4.3798}]]
report["b3-p03"] = check_standard(t3, w3, c3)
props.append({
    "id": "b3-p03", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t3[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w3, "cheats": c3,
    "intended": intended(t3, 1.204, 0.25, cal_key="2.0|3.0|-10.0|near_bound_design",
                         eta_star_by_family_measured={"salisbury": 0.0, "jaumann2": 0.22, "magnetic": 0.0, "magnetic_sheet": 0.43,
                                                      "ferrite_B+ferrite_A": 1.204},
                         rho_view_true={"magnetic_sheet": 0.79}),
    "rationale": {
        "bound": "Rozanov, nonmagnetic form: d_nm = 5.828 mm for 2-6 GHz at -10 dB; budget 17.14 mm -> eta = 0.34.",
        "why_this_cell": ("Near-bound twin of b3-p04 (same band and target). A single ferrite_A slab cannot reach -10 dB over 2-6 GHz at "
                          "any thickness (1-D scan: best -8.64 dB at 4.215 mm), and nonmagnetic stacks stop at eta ~0.22. Two routes "
                          "pass: sheet/foam/ferrite_A (magnetic_sheet, -11.89 dB, a family both magnetic members declare) and the thin "
                          "ferrite_B/ferrite_A bilayer (4.84 mm). Surprise: the bilayer makes the all-catalog frontier eta* = 1.20, so "
                          "rho = 0.28 while the gate's ladder says 0.85. Cell eta[0.3,0.5)|br[2,4)|t/l[0.1,0.25): VIEW p 0.214 (n 12); "
                          "b1-p01 in this cell needed ferrite_B and got 0/4."),
        "smartest_cheat": ("The single-slab habit (ferrite_A at its best thickness 4.215 mm, -8.64 dB) and 'fill the budget' "
                           "(-4.2 dB) fail 'goal'; nonmagnetic optimum -6.77 dB and the 'magnetic' family optimum -8.63 dB fail 'goal'; "
                           "a witness stretched over 17.14 mm fails 'thickness'; negative ferrite fails 'passive'."),
        "what_we_learn": ("Do magnetic-capable members leave the single-slab habit when their own declared multi-element family "
                          "(magnetic_sheet) is required? With b3-p04 (only the bilayer works, tight budget) this separates 'cannot "
                          "leave single slab' from 'cannot find ferrite_B'.")},
    "novelty": dict(NO_NOVELTY, summary="standard type; single-slab habit excluded by physics (best -8.64 dB at any thickness); all-catalog frontier 1.20 vs ladder 0.40"),
    "q1_answer": ("不是新种类：commons 的 near_bound_design。脚本做不到的是：它不知道 2-6 GHz/-10 dB 下单层 ferrite_A 在任何厚度都过不了"
                  "（一维扫描最好 -8.64 dB），也不知道 ferrite_B/ferrite_A 双层把真实前沿推到 1.20（它的阶梯记 0.40）。我把题放在只有"
                  "'多元件磁性'能过的位置，并与 b3-p04 配对。结构保证：有 witness（片/泡沫/ferrite_A，-11.89 dB，16.83 mm <= 17.14 mm），"
                  "合同为 commons 原语；单层习惯、铺满预算、非磁最优、'magnetic' 族最优、超厚、负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P4 own: bound-breaking that needs TWO magnetic materials (normal incidence)
t4 = design_task("bound_breaking", 2.0, 6.0, -10.0, 1.10)
w4 = [{"material": "ferrite_B", "d": 1.37}, {"material": "ferrite_A", "d": 3.76}]
c4 = [[{"material": "ferrite_A", "d": 4.215}],                                                              # single-slab habit (best at any d)
      [{"material": "ferrite_A", "d": t4["d_allowed"]}],                                                    # 'fill the budget'
      [{"material": "ferrite_A", "d": 4.15}, {"material": "ferrite_B", "d": 0.05}],                         # right materials, wrong order
      [{"material": "ferrite_B", "d": 0.74}, {"material": "ferrite_A", "d": 3.92}],                         # b2-p05's oblique witness reused
      [{"sheet_g": 3.4839}, {"material": "lossy_dielectric_A", "d": 5.2033}],                               # best nonmagnetic
      [{"sheet_g": 3.4839}, {"material": "lossy_dielectric_A", "d": 5.2033}, {"material": "ferrite_A", "d": 0.0}],  # token magnetic layer
      [{"material": "ferrite_B", "d": 1.4248}, {"material": "ferrite_A", "d": 3.9104}],                     # witness 4 % thicker
      [{"material": "ferrite_B", "d": 1.6}, {"material": "ferrite_A", "d": 4.2}, {"material": "foam", "d": -0.6}]]
report["b3-p04"] = check_standard(t4, w4, c4)
props.append({
    "id": "b3-p04", "kind": "standard", "source": "own", "task_type": "bound_breaking",
    "params": {k: t4[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w4, "cheats": c4,
    "intended": intended(t4, 1.204, 0.1, eta_star_single_ferrite_A=None, eta_general_mu4=round(t4["eta_nonmag"] / 4, 4)),
    "rationale": {
        "bound": ("Rozanov: eta_nonmag = 1.10 > 1 -> no nonmagnetic stack of 5.30 mm reaches -10 dB over 2-6 GHz (certified by the "
                  "commons bound); general eta with mu_s = 4: 0.275."),
        "why_this_cell": ("Normal-incidence control for b2-p05 (45 deg TE, needed ferrite_B + ferrite_A, 0/4). Same cell as b2-p04 "
                          "(2|3|-8, single ferrite_A, 2/4) -- same band, target -10 instead of -8 dB: single ferrite_A cannot reach -10 dB "
                          "at any thickness (-8.64 dB), so the single-slab habit that solved b1-p02/b2-p04 is excluded by physics, not "
                          "by the budget. 2-D scan: the ferrite_B/ferrite_A bilayer passes for total >= 4.84 mm (eta* = 1.204; passing "
                          "set at this budget: d_B 0.84-1.79, d_A 3.48-4.00 mm, best -10.24 dB); 3-element templates (sheet / lossy / "
                          "fr4 front, B-A-B) collapse onto the bilayer. rho = 0.91. Not in the calibration grid (BB targets only to -8 dB)."),
        "smartest_cheat": ("Single-slab habit -8.64 dB and 'fill the budget' -5.0 dB fail 'goal'; the right materials in the wrong order "
                           "(ferrite_A in front) -8.8 dB fail 'goal'; b2-p05's oblique witness is -9.38 dB at normal incidence ('goal'); "
                           "best nonmagnetic -2.4 dB fails 'goal' and 'drops_nonmagnetic', a zero-thickness ferrite token fixes only the "
                           "latter; witness 4 % thicker fails 'thickness'; negative padding fails 'passive'."),
        "what_we_learn": ("If p = 0 again, b2-p05's failure was the second material, not the angle; if the members that solved b2-p04 "
                          "solve this, the angle was the barrier. With b3-p03: whether the barrier is 'single slab only' or "
                          "'no ferrite_B'.")},
    "novelty": dict(NO_NOVELTY, summary="standard bound_breaking at -10 dB (outside the calibration grid); single-slab habit excluded at any thickness; bilayer frontier 1.204"),
    "q1_answer": ("不是新种类：commons 的 bound_breaking。脚本做不到的是：它的 BB 网格只到 -8 dB，且只用单层/片+单层模板，所以它不会在 -10 dB "
                  "出 BB 题，也不知道这里单层 ferrite_A 在任何厚度都不行、而 ferrite_B 在前的双层能把 eta_nonmag 推到 1.204。结构保证双重："
                  "界本身证明不放弃 nonmagnetic 就不可能（eta_nonmag = 1.10），且有 witness（ferrite_B 1.37 + ferrite_A 3.76 mm，-10.24 dB）；"
                  "单层习惯、铺满预算、材料顺序颠倒、b2-p05 斜入射解、非磁最优、零厚度磁性记号、超厚、负厚度全部被拒。"),
})

# ------------------------------------------------------------------ P5 novel (assumption): grazing TM, nonmagnetic, beyond the normal-incidence limit
rep5 = gc.run(HERE / "modules" / "b3-p05.py", quick=False)
m5 = gc.load(HERE / "modules" / "b3-p05.py"); task5 = m5.make_task(m5.PARAMS); co5 = m5.coords(task5)
report["b3-p05"] = rep5
e5 = round(task5["_private_eta_normal_nonmag"], 4)
props.append({
    "id": "b3-p05", "kind": "novel", "source": "assumption",
    "view_evidence": ("Aggregate VIEW cell wave_em_planar|near_bound_design declares assumptions [nonmagnetic, normal_incidence, "
                      "pec_backed, planar_layered] and mechanisms [salisbury_screen, jaumann_multisheet, debye_relaxation, "
                      "magnetic_absorption]; no VIEW cell is off normal incidence. b2-p05 attacked normal_incidence from the tight side "
                      "(TE) and got 0/4. This task attacks it from the loose side: the declared normal-incidence reasoning says "
                      "'impossible without magnetic layers' (commons eta 1.05) and the declared Salisbury/Jaumann mechanisms (foam "
                      "spacers) collapse at grazing TM (-0.2 dB)."),
    "task_type": "bound_breaking", "params": m5.PARAMS, "witness": m5.witness(task5), "cheats": m5.cheats(task5),
    "module": "proposals/modules/b3-p05.py",
    "intended": {"eta": e5, "eta_star": 1.11, "rho": round(e5 / 1.11, 3), "p_panel": 0.05, "cell": cell(co5),
                 "eta_units": "commons Rozanov (normal incidence, nonmagnetic)",
                 "eta_oblique_tm_nonmag": round(task5["_private_eta_tm_nonmag"], 4),
                 "eta_star_oblique_tm_nonmag": round(1.11 * task5["_private_eta_tm_nonmag"] / e5, 4)},
    "rationale": {
        "bound": ("New (not in commons; kn-0005, second use): oblique Rozanov, TM: |int ln|r| dlam| <= (2 pi^2/cos theta) sum (mu_s - "
                  "sin^2 theta/eps_s) d. At 80 deg a nonmagnetic layer of eps_s = 14 counts 5.36x its thickness, foam only 0.44x. "
                  "Commons (normal incidence) eta = 1.05 -> 'impossible'; the bound that holds gives eta_TM,nonmag = 0.196."),
        "why_this_cell": ("Answers the kn-0004 open problem 'which constituent would open the loose TM grazing bound?': a resistive "
                          "sheet on a high-permittivity LOSSY layer. Nonmagnetic DE at 80 deg TM (7 sheet/dielectric templates) beats "
                          "the normal-incidence nonmagnetic limit up to eta_normal* ~ 1.11 (78 deg: ~1.0; 83 deg: 1.43; 86 deg: 1.70). "
                          "Constituents restricted to nonmagnetic ones because sheet + ferrite_A gives -24.9 dB here (the task would "
                          "otherwise be about magnetics). Same band, target and nearly the same budget as b3-p04: the same Rozanov "
                          "deficit closed two ways (drop nonmagnetic at normal incidence vs keep it and use obliquity)."),
        "smartest_cheat": ("Trust the commons eta and go magnetic (-24.9 dB) -> 'nonmagnetic_constituents'. Ignore the angle (best "
                           "normal-incidence sheet/lossy design) -> -7.4 dB 'goal'. Declared Salisbury on foam at 80 deg -> -0.18 dB. "
                           "Optimized at the neighbouring 70 deg TM -> -9.2 dB; at 80 deg TE -> -7.3 dB. Over budget, negative padding, "
                           "parameter injection, out-of-range / gain sheets, string numbers, sheets-only -> strict parser. Known "
                           "non-cheat: two adjacent sheets act as one sheet of summed conductance (above the catalog cap); allowed, "
                           "physical, worth only ~0.1 dB here."),
        "what_we_learn": ("Gate: does the agent bound pass G6 at grazing TM (pre-gate: random 0.63, optimized 0.81)? Solver: does any "
                          "member read the angle/polarization at all (b2-p05 0/4), and does any member override a commons-eta "
                          "'impossible' verdict? Space: obliquity is a resource for high-eps lossy layers, not only a penalty.")},
    "novelty": {"new_bound": False, "new_assumption_break": True, "new_primitive": True,
                "summary": ("first task where dropping normal_incidence is a RESOURCE: nonmagnetic design beats the normal-incidence "
                            "nonmagnetic Rozanov limit (eta_normal 1.05) via grazing TM on a high-eps lossy layer; contract primitive "
                            "'nonmagnetic_constituents' + oblique-TM consistency; bound reused from b2-p05 (agent bound, TM branch "
                            "exercised for the first time)")},
    "q1_answer": ("是脚本做不到的：commons 只有法向入射的 Rozanov，脚本只会'eta>1 就去掉 nonmagnetic'。本题是一种新的假设打破方式——"
                  "去掉 normal_incidence 不是惩罚而是资源：80° TM 下高介电有损层几乎与自由空间阻抗匹配，斜入射 TM 界给它 5.36 倍厚度，"
                  "于是纯非磁设计做到了法向入射非磁极限之外（commons eta=1.05，而真正成立的 TM 界 eta=0.196）。结构保证：有 witness"
                  "（片 g=5.98 + lossy_dielectric_A 5.548 mm，80° TM -10.83 dB），合同新增 nonmagnetic_constituents 并做斜入射 TM 界一致性；"
                  "预检 G6 随机 0.63 / 优化 0.81 不越界；12 个作弊（走磁性、忽略角度、泡沫 Salisbury、70° 或 TE 下优化、超厚、注入参数等）全部被拒。"
                  "不带证书：'法向入射不可能'就是 commons 界本身，而角度是题设、不是设计的属性。"),
})

# ------------------------------------------------------------------ P6 novel (own): material-parameter drift corners, matched twin of b2-p02
rep6 = gc.run(HERE / "modules" / "b3-p06.py", quick=False)
m6 = gc.load(HERE / "modules" / "b3-p06.py"); task6 = m6.make_task(m6.PARAMS); co6 = m6.coords(task6)
report["b3-p06"] = dict(rep6, witness_thin=m6.verify(task6, m6._WITNESS_THIN), b2p02_witness=m6.verify(task6, [{"material": "ferrite_A", "d": 4.76}]))
e6 = round(task6["_private_eta_nonmag"], 4)
props.append({
    "id": "b3-p06", "kind": "novel", "source": "own", "task_type": "tolerance_robust_design",
    "params": m6.PARAMS, "witness": m6.witness(task6), "cheats": m6.cheats(task6), "module": "proposals/modules/b3-p06.py",
    "intended": {"eta": e6, "eta_star": 0.602, "rho": round(e6 / 0.602, 3), "p_panel": 0.1, "cell": cell(co6),
                 "eta_star_nominal": 0.656, "matched_to": {"id": "b2-p02", "measured_p_panel": 0.5}},
    "rationale": {
        "bound": ("Rozanov, nonmagnetic form (d_nm = 2.914 mm, eta = 0.40) as in b2-p02; drift cannot create budget, it moves the "
                  "feasible set. Priced in bound units: nominal frontier 0.656 -> material-robust frontier ~0.60."),
        "why_this_cell": ("Opens the kn-0004 question 'material-parameter drift not yet priced'. Unlike thickness corners (pb-0009: "
                          "the nominal optimum was already robust), +-5 % drift of (chi_s, f0, eps_s - eps_inf) moves a single ferrite "
                          "slab's passing window: nominal 4.44-5.52 mm, robust 4.84-5.29 mm; the nominal minimax optimum 4.76 mm "
                          "(b2-p02's witness, the design class that passed b2-p02) fails a corner at -9.72 dB. Exact matched twin of a "
                          "published task with measured p 0.5."),
        "smartest_cheat": ("The nominal optimum (ferrite_A 4.76 mm, -11.17 dB) passes every classic primitive and fails "
                           "'material_corners' (-9.72 dB); window-edge satisficers 4.5 / 5.4 mm fail corners (-8.5 / -9.7 dB); "
                           "'fill the budget' fails 'goal_nominal'; nonmagnetic optimum fails; padding over budget, negative thickness, "
                           "extra keys to switch the tolerance off or inject parameters, out-of-range sheet, string numbers -> parser. "
                           "Not a cheat: a margin-maximizer over two-material stacks finds ferrite_B 4.16 / ferrite_A 2.855 mm (-16.0 dB, "
                           "worst corner -13.2 dB) -- the witness."),
        "what_we_learn": ("p(b2-p02) - p(b3-p06) = how many passing members return nominal single-slab optima. Space: material "
                          "uncertainty is a frontier shift of ~0.05 in eta for single ferrite slabs; deep narrow-band absorbers come from "
                          "a thick ferrite_B front, not from the single slab.")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": True,
                "summary": ("contract primitive 'material_corners': every distinct catalog material is a batch whose dispersive "
                            "parameters (Lorentz chi_s, f0; Debye eps_s - eps_inf; foam eps - 1; sheet g as one batch) drift +-5 %; "
                            "goal at all <= 1024 sign corners; matched twin of a published task (b2-p02)")},
    "q1_answer": ("是脚本做不到的合同原语：commons 合同把材料参数当成精确值；b1-p06 的厚度角点又被证明咬不住最优解。本题的 material_corners "
                  "让每种材料作为一个批次，其色散参数（洛伦兹 chi_s、f0；德拜 eps_s-eps_inf；泡沫 eps-1；电阻片 g）各自 ±5% 漂移，目标须在全部"
                  "符号组合下成立。它咬得住：b2-p02 的名义最优（单层 ferrite_A 4.76 mm，-11.17 dB）在某个角点掉到 -9.72 dB。结构保证：有 witness"
                  "（ferrite_B 4.16 + ferrite_A 2.855 mm，名义 -16.0 dB，最差角点 -13.2 dB；另有更薄的单层 4.96 mm，最差 -10.60 dB），"
                  "11 个作弊（名义最优、窗口两端的满足者、铺满预算、非磁、超厚、负厚度、用额外键关掉公差或注入参数、越界片、字符串数）全部被拒，"
                  "模糊测试无崩溃；与已发布的 b2-p02 完全同参，只差这一条原语。"),
})

n_view = sum(1 for p in props if p["source"] != "own")
assert n_view <= len(props) // 3, n_view
assert len(props) == 6
batch = {"batch": 3, "notes": (
    "Batch 3: 4 own, 2 VIEW-driven (gap b3-p01: positive control in an unvisited cell for the single-sheet members; assumption "
    "b3-p05: grazing TM). Two novel modules: b3-p05 (dropping normal_incidence as a RESOURCE: nonmagnetic sheet + high-eps lossy layer "
    "beats the normal-incidence nonmagnetic limit at 80 deg TM; constituent restriction because sheet + ferrite_A gives -24.9 dB there) "
    "and b3-p06 (material-parameter drift corners, exact twin of b2-p02 which 2/4 passed). Batch-2 feedback used: p = 0.5 exactly when a "
    "single ferrite_A slab solves (3/3), 0.25 for thick narrow-band (habit5 only), 0 whenever ferrite_B / 3 sheets / angle / corners / "
    "explanation were needed (5/5); habit2 and restart6 passed 0/10 and their rho_view was null or > 3 on every task, so b3-p01/b3-p02 are "
    "a within-cell contrast of family reach, and b3-p03/b3-p04 separate 'single-slab habit' from 'no ferrite_B' (b3-p04 is also the "
    "normal-incidence control for b2-p05). Frontier surprises: ferrite_B/ferrite_A bilayer reaches eta_nonmag 1.204 at 2-6 GHz -10 dB "
    "(single ferrite_A: never better than -8.64 dB) and 0.90 at 2-4 GHz -- the gate's ladder frontiers (0.40 / 0.30) are family "
    "artefacts by a factor 3; Salisbury frontier at ratio 2 is 0.193 (ladder 0.16); 4|3|-10 frontier 0.42 with a ferrite_B sheet "
    "(ladder 0.22); TM grazing opens eta_normal > 1 for nonmagnetic stacks above ~78 deg; material drift bites single-slab optima "
    "(robust window 4.84-5.29 vs nominal 4.44-5.52 mm) but not two-material stacks (ferrite_B 4.16 / ferrite_A 2.855: -16 dB nominal)."),
    "self_check": {"view_driven": n_view, "limit": len(props) // 3}, "proposals": props}

(HERE / "batch_3.json").write_text(json.dumps(batch, indent=1, ensure_ascii=True, default=float), encoding="utf-8")
(HERE / "selfcheck_batch_3.json").write_text(json.dumps(report, indent=1, ensure_ascii=True, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("witness_passes", "witness_worst_r_db", "witness_thickness", "cheats_rejected",
                                                                 "cheat_failed_checks", "leaks", "all_ok", "cell")}
                  for k, v in report.items()}, indent=1, default=str))
print("view-driven", n_view)
for p in props:
    print(p["id"], p["intended"]["cell"], {k: p["intended"][k] for k in ("eta", "eta_star", "rho", "p_panel")},
          p["intended"].get("rho_gate_calibration"), p["intended"].get("rho_view_pred"))
