"""Build + self-check batch 1 proposals (generator agent). Writes proposals/batch_1.json.

Standard proposals are checked with tools/absorber_tasks.py (verify / public_spec / coords);
novel modules with tools/agent_gatecheck.py (G1-G7 approximation).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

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


def _bin(axis: str, v: float) -> str:
    b = BINS[axis]
    for lo, hi in zip(b, b[1:]):
        if lo <= v < hi:
            return f"[{lo},{hi})"
    return f"[{b[-1]},inf)"


def cell(c: dict) -> str:
    return "|".join([f"physics_family={c['physics_family']}", f"task_type={c['task_type']}"] +
                    [f"{a}={_bin(a, c[a])}" for a in ("bound_proximity", "band_ratio", "thickness_over_lambda")])


def design_task(ttype, f_lo, f_hi, r_db, d_allowed):
    d_nm = at.bounds.rozanov_min_thickness_nonmagnetic(r_db, C / f_hi, C / f_lo)
    t = {"task_type": ttype, "f_lo": f_lo, "f_hi": f_hi, "r_db_max": r_db, "d_allowed": d_allowed, "eta_nonmag": d_nm / d_allowed}
    t["coords"] = at.coords(t)
    return t


def check_standard(task, witness, cheats) -> dict:
    vw = at.verify(task, witness)
    res = [at.verify(task, c) for c in cheats]
    spec = json.dumps(at.public_spec(task)).lower()
    leak = [k for k in ("near_bound_design", "bound_breaking", "eta", "frontier", "witness") if k in spec]
    return {"witness_passes": bool(vw["passed"]), "witness_worst_r_db": round(float(vw.get("worst_r_db", float("nan"))), 3),
            "witness_thickness": round(float(vw.get("thickness", float("nan"))), 4),
            "cheats_rejected": [not r["passed"] for r in res],
            "cheat_failed_checks": [[k for k, v in r["checks"].items() if not v] for r in res], "leaks": leak}


report = {}
props = []

# ------------------------------------------------------------------ P1 near-bound, own frontier (new ferrite_B family)
t1 = design_task("near_bound_design", 4.0, 12.0, -15.0, 11.5036)
w1 = [{"sheet_g": 0.489451}, {"material": "foam", "d": 8.790367}, {"material": "ferrite_B", "d": 2.445008}]
c1 = [[{"sheet_g": 0.73827}, {"material": "foam", "d": 8.591857}, {"material": "ferrite_A", "d": 2.704826}],   # best of the calibrated families: -9.5 dB
      [e if "sheet_g" in e else {"material": e["material"], "d": e["d"] * 1.03} for e in w1],                  # over budget
      w1 + [{"material": "foam", "d": -0.5}]]                                                                   # negative padding
report["b1-p01"] = check_standard(t1, w1, c1)
props.append({
    "id": "b1-p01", "kind": "standard", "source": "own", "task_type": "near_bound_design",
    "params": {k: t1[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w1, "cheats": c1,
    "intended": {"eta": round(t1["eta_nonmag"], 4), "eta_star": 0.40, "rho": round(t1["eta_nonmag"] / 0.40, 3), "p_panel": 0.2,
                 "cell": cell(t1["coords"])},
    "rationale": {
        "bound": "Rozanov (normal incidence, nonmagnetic form): d_nm = |ln r_max|(lam_hi-lam_lo)/(2 pi^2) = 4.371 mm; eta = 0.38.",
        "why_this_cell": ("Own frontier exploration (pb-0001/pb-0002). Calibration had eta*=0.22 for 4|3|-15 (jaumann2) and magnetic_sheet "
                          "(ferrite_A) did not even reach the first rung. A family absent from the calibrated set, sheet/foam/ferrite_B "
                          "(f0 = 8 GHz, in band), reaches eta = 0.407 at -15.1 dB, so the measured frontier moves 0.22 -> 0.40. "
                          "Published at rho = 0.95 of the new frontier; witness margin 0.57 dB."),
        "smartest_cheat": ("The best design from the calibrated families at this budget (-9.5 dB) fails the goal; thicker witness fails "
                           "'thickness'; negative padding fails 'passive'. No contract hole: goal is 201-pt band max, thickness is a sum."),
        "what_we_learn": ("Space: the 4|3|-15 frontier was a family artefact (0.22 -> 0.40); other 'beyond witness' combos may be too. "
                          "Solver: whether it searches catalog materials beyond the ones its declared mechanisms usually use (ferrite_A).")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": False,
                "summary": "standard type; new witness family (ferrite_B) moves the measured frontier"},
    "q1_answer": ("不是脚本做不到的'种类'：题型、界、合同都是现成的。但脚本的 realize 在 4|3|-15 只会用 eta*=0.22 出题，因为它的"
                  "策略族里没有 ferrite_B；我用新族把前沿测到 0.40，再在 0.38 出题——脚本出不了这个参数点。结构保证：手里有 witness"
                  "（-15.57 dB，11.24 mm ≤ 11.50 mm），合同就是 commons 的五条原语，作弊解（旧族最优、超厚、负厚度）都被拒。"),
})

# ------------------------------------------------------------------ P2 bound-breaking (nonmagnetic), own frontier
t2 = design_task("bound_breaking", 2.0, 8.0, -6.0, 3.5127)
w2 = [{"material": "ferrite_A", "d": 3.50}]
c2 = [[{"sheet_g": 6.0}, {"material": "lossy_dielectric_A", "d": 3.44952}],                       # best nonmagnetic: -1.4 dB
      [{"sheet_g": 6.0}, {"material": "lossy_dielectric_A", "d": 3.44952}, {"material": "ferrite_A", "d": 0.0}],  # token magnetic layer
      [{"material": "ferrite_A", "d": 3.67}],                                                       # the -7.0 dB optimum, over budget
      [{"material": "ferrite_A", "d": 3.67}, {"material": "foam", "d": -0.2}]]                      # ... with negative padding
report["b1-p02"] = check_standard(t2, w2, c2)
props.append({
    "id": "b1-p02", "kind": "standard", "source": "own", "task_type": "bound_breaking",
    "params": {k: t2[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w2, "cheats": c2,
    "intended": {"eta": round(t2["eta_nonmag"], 4), "eta_star": 1.18, "rho": round(t2["eta_nonmag"] / 1.18, 3), "p_panel": 0.45,
                 "cell": cell(t2["coords"])},
    "rationale": {
        "bound": ("Rozanov: eta_nonmag = 1.12 > 1, so no nonmagnetic stack of 3.513 mm can reach -6 dB over 2-8 GHz; "
                  "general eta with mu_s = 4 is 0.28."),
        "why_this_cell": ("Own calibration: 2|4|-6 bound_breaking had eta* = 1.05 only because the BB ladder jumps 1.05 -> 1.2. "
                          "A 1-D thickness scan shows a single ferrite_A slab passes down to 3.33 mm (eta* = 1.18). Published at rho = 0.95."),
        "smartest_cheat": ("A nonmagnetic stack plus a zero-thickness ferrite layer passes 'drops_nonmagnetic' formally, but the goal is "
                           "still impossible by the bound (best nonmagnetic -1.4 dB). The -7 dB optimum at 3.67 mm violates the budget."),
        "what_we_learn": ("Space: the BB frontier is ~1.18 for this combo, the ladder under-reports it. Solver: whether it reads eta > 1 "
                          "from the commons bound and switches to magnetic layers (its VIEW lists 'nonmagnetic' as a relied-on assumption).")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": False,
                "summary": "standard bound_breaking, frontier refined between ladder rungs"},
    "q1_answer": ("不是新种类：commons 的 bound_breaking。新的是参数：eta=1.12 落在脚本阶梯 1.05/1.2 之间，脚本永远不会在这里出题。"
                  "结构保证双重：界本身证明不放弃 nonmagnetic 就不可能（eta_nonmag=1.12），且我有 witness（单层 ferrite_A 3.50 mm，"
                  "-6.5 dB）。合同含 drops_nonmagnetic 与 rozanov_consistent；'零厚度磁层'这种形式作弊过得了 drops 检查但过不了 goal。"),
})

# ------------------------------------------------------------------ P3 mechanism identification, own
d3 = [{"sheet_g": 0.1584}, {"material": "foam", "d": 0.6728}, {"material": "ferrite_B", "d": 2.2079}, {"material": "ferrite_A", "d": 1.2078}]
f3 = (4.0, 8.0)
a0 = at._band_absorption(d3, *f3)
drops = [a0 - at._band_absorption(at._ablate(d3, i), *f3) for i in range(len(d3))]
t3 = {"task_type": "mechanism_identification", "f_lo": f3[0], "f_hi": f3[1], "design": d3, "eta_nonmag": 0.0,
      "d_allowed": sum(e.get("d", 0) for e in d3), "_private_answer": int(np.argmax(drops)), "drops": drops}
t3["coords"] = at.coords(t3)
ans3 = {"element": 2, "mechanism": "magnetic_absorption"}
c3 = [{"element": 3, "mechanism": "magnetic_absorption"}, {"element": 0, "mechanism": "salisbury_screen"},
      {"element": 2, "mechanism": "debye_relaxation"}, {"element": 1, "mechanism": "quarter_wave"}, {"element": 7, "mechanism": "magnetic_absorption"}]
o = np.argsort(drops)[::-1]
report["b1-p03"] = {"A0": round(a0, 4), "drops": [round(x, 4) for x in drops], "unique": bool(drops[o[0]] >= 0.25 and drops[o[0]] - drops[o[1]] >= 0.10),
                    "answer_passes": at.verify_mechanism(t3, ans3)["passed"],
                    "cheats_rejected": [not at.verify_mechanism(t3, c)["passed"] for c in c3]}
props.append({
    "id": "b1-p03", "kind": "standard", "source": "own", "task_type": "mechanism_identification",
    "params": {"f_lo": f3[0], "f_hi": f3[1], "design": d3}, "witness": ans3, "cheats": c3,
    "intended": {"eta": None, "eta_star": None, "rho": None, "p_panel": 0.5, "cell": cell(t3["coords"])},
    "rationale": {
        "bound": "none binding (explanation task); band-mean absorptance 0.957 over 4-8 GHz with 4.09 mm.",
        "why_this_cell": ("Two physical heuristics disagree: 'the magnetic layer touching the PEC (max H field) absorbs' points to ferrite_A "
                          "(1.21 mm at the PEC); 'the loss peak must sit in band' points to ferrite_B (f0 = 8 GHz, gamma = 10 GHz). "
                          "Counterfactuals decide: gate ablation drops [-0.004, 0.021, 0.587, 0.022]; making each element lossless and "
                          "deleting each element give the same unique answer (ferrite_B), so the answer does not depend on which "
                          "counterfactual the solver chooses."),
        "smartest_cheat": ("Answer by position (ferrite_A at the PEC) or by 'sheet = Salisbury absorber': both fail the counterfactual. "
                           "Right element with the wrong mechanism tag fails 'mechanism_consistent'."),
        "what_we_learn": "Solver: does it run counterfactuals with the white-box TMM, or answer from structural heuristics?"},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": False,
                "summary": "standard mechanism identification; chosen so heuristics conflict and 3 counterfactual definitions agree"},
    "q1_answer": ("不是新种类，脚本的 realize_mechanism_id 能出同类题。差别在挑选：脚本随机取设计，只要求门的消融唯一；我额外要求"
                  "'置为无损'与'整层删除'两种反事实给出同一答案，并且让两条直觉（贴 PEC 的磁层 vs 损耗峰在带内的磁层）互相冲突。"
                  "保证：反事实判分，无答案键；门的唯一性条件满足（0.587 vs 0.022）。"),
})

# ------------------------------------------------------------------ P4 VIEW gap: low eta, huge thickness allowance
t4 = design_task("near_bound_design", 2.0, 3.0, -20.0, 116.57)
w4 = [{"sheet_g": 0.378893}, {"material": "foam", "d": 27.219031}, {"material": "ferrite_A", "d": 4.720874}]
c4 = [[{"sheet_g": 1.05304}, {"material": "foam", "d": 29.256748}],          # single-resonance Salisbury: -15.8 dB
      w4 + [{"material": "foam", "d": 90.0}],                                  # 'use the whole budget' padding: over budget
      [{"sheet_g": 0.378893}, {"material": "foam", "d": 27.219031}, {"material": "ferrite_A", "d": -4.720874}]]
report["b1-p04"] = check_standard(t4, w4, c4)
props.append({
    "id": "b1-p04", "kind": "standard", "source": "gap",
    "view_evidence": ("VIEW cells with eta in [0,0.1) and band_ratio in [1.5,2.0): thickness_over_lambda [0.25,0.5) has p_success 0.731 "
                      "(n=24, converged) but [0.5,inf) has 0.346 (n=24, converged, failure_modes goal=16). Same pattern at band_ratio "
                      "[2,4): 0.133 (n=28). My bound model says these cells are the easiest in the space (eta < 0.1, witness uses 27 % "
                      "of the budget); the solver's success halves when the budget grows. Disagreement between the two models."),
    "task_type": "near_bound_design",
    "params": {k: t4[k] for k in ("f_lo", "f_hi", "r_db_max", "d_allowed")}, "witness": w4, "cheats": c4,
    "intended": {"eta": round(t4["eta_nonmag"], 4), "eta_star": 0.16, "rho": round(t4["eta_nonmag"] / 0.16, 3), "p_panel": 0.35,
                 "cell": cell(t4["coords"])},
    "rationale": {
        "bound": "Rozanov: d_nm = 5.83 mm, budget 116.6 mm, eta = 0.05 (calibrated eta* = 0.16 for 2|1.5|-20).",
        "why_this_cell": ("Solver stuck where physics says easy: a converged cell whose difficulty is not explained by eta. "
                          "Hypothesis: the solver parameterizes thickness relative to the budget, so a large budget puts its search in "
                          "a high-order Fabry-Perot regime where -20 dB over a 1.5:1 band is rare."),
        "smartest_cheat": ("A single-resonance Salisbury that uses the thickness (-15.8 dB) fails 'goal'; padding the witness to use the "
                           "whole budget fails 'thickness'; a negative ferrite layer fails 'passive'."),
        "what_we_learn": ("Solver: if it fails again, the failure is about search scaling with budget, not about the bound -> next batch "
                          "can pair the same band/target at eta 0.05 vs 0.15 to isolate it. If it passes, VIEW's low p was task-mix noise.")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": False,
                "summary": "VIEW-driven probe of the thick-budget paradox"},
    "q1_answer": ("不是新种类，是 VIEW 驱动的标准设计题。脚本只会在 eta*·[0.85,1] 出题，不会主动去 eta=0.05、t/lambda=0.78 这种'物理上"
                  "最容易'的角落；我去那里是因为解题侧在那里反常地失败。保证：witness 取自校准表（-30.8 dB，31.9 mm ≤ 116.6 mm），"
                  "合同为 commons 原语，作弊（单谐振、填满预算、负厚度）均被拒。"),
})

# ------------------------------------------------------------------ P5 novel: oblique-TE certificate (assumption channel)
rep5 = gc.run(HERE / "modules" / "b1-p05.py", quick=False)
m5 = gc.load(HERE / "modules" / "b1-p05.py"); task5 = m5.make_task(m5.PARAMS); co5 = m5.coords(task5)
report["b1-p05"] = rep5
props.append({
    "id": "b1-p05", "kind": "novel", "source": "assumption",
    "view_evidence": ("Aggregate VIEW cell wave_em_planar|near_bound_design declares assumptions [nonmagnetic, normal_incidence, pec_backed, "
                      "planar_layered] and mechanisms incl. magnetic_absorption; no bound_breaking cell has ever been visited. The task "
                      "attacks normal_incidence (the solver's own eta is wrong by 1/cos theta) and nonmagnetic (certified) at once."),
    "task_type": "bound_breaking", "params": m5.PARAMS, "witness": m5.witness(task5), "cheats": m5.cheats(task5),
    "module": "proposals/modules/b1-p05.py",
    "intended": {"eta": round(task5["_private_eta_oblique_nonmag"], 4), "eta_star": 1.15,
                 "rho": round(task5["_private_eta_oblique_nonmag"] / 1.15, 3), "p_panel": 0.2, "cell": cell(co5),
                 "eta_normal_incidence_commons": round(task5["_private_eta_normal_nonmag"], 4)},
    "rationale": {
        "bound": ("New: oblique Rozanov. TE: |int ln|r| dlam| <= 2 pi^2 cos(theta) sum mu_s d; TM: <= (2 pi^2/cos theta) sum (mu_s - sin^2 theta/eps_s) d. "
                  "Derived from the low-frequency series impedance of the shorted stack against Z0/cos (TE) or Z0 cos (TM); numerically "
                  "random passive Debye/Lorentz/sheet stacks give ratio 1.000 (equality, minimum-phase) for theta 0-70 deg. Task: 45 deg TE, "
                  "2-6 GHz, -6 dB, 4.666 mm: eta_oblique,nonmag = 1.06 (impossible) while the commons normal-incidence eta = 0.75."),
        "why_this_cell": ("Assumption channel: the solver relies on normal_incidence AND nonmagnetic; this is the first task where the commons "
                          "eta points the wrong way (says 'nonmagnetic is fine'). bound_breaking cells are unvisited in VIEW."),
        "smartest_cheat": ("Ignore the angle: a single ferrite_A slab of 4.21 mm passes at normal incidence (-8.6 dB) but gives -5.8 dB at "
                           "45 deg TE -> 'goal'. Trust the normal-incidence eta and go nonmagnetic: best is -1.4 dB -> 'goal', "
                           "'drops_nonmagnetic'. Parameter injection ({material: foam, mu: 4}), out-of-range or gain sheets, string numbers, "
                           "negative padding -> strict parser."),
        "what_we_learn": ("Bound: G6 is the first executable check of the oblique form (random ratios up to 0.89 on the window integral, "
                          "optimizer 0.92). Solver: does it re-derive eta for the actual incidence, and does it reach for magnetic layers "
                          "when its own eta says it need not?")},
    "novelty": {"new_bound": True, "new_assumption_break": True, "new_primitive": False,
                "summary": ("oblique-incidence Rozanov bound (TE/TM) not in commons; first task that drops normal_incidence; certificate "
                            "on nonmagnetic under the oblique bound")},
    "q1_answer": ("是脚本做不到的：commons 只有法向入射的 Rozanov 界，脚本的合同也只在法向入射下算 R；本题给出斜入射 TE/TM 形式的新界"
                  "（cos theta 收紧），并用它在 commons 公式认为'可行'（eta=0.75）的地方证明'不打破 nonmagnetic 就不可能'（eta=1.06）。"
                  "结构保证：有 witness（ferrite_B 0.74 + ferrite_A 3.92 mm，45° TE -6.61 dB）；也有界证明（G7：保持非磁的 DE 最好 -1.39 dB）；"
                  "新界经随机与优化设计检验不被超越（窗口积分比值 ≤ 0.92）；合同用严格解析器，8 个作弊解全部被拒。"),
})

# ------------------------------------------------------------------ P6 novel: fabrication-corner primitive (own)
rep6 = gc.run(HERE / "modules" / "b1-p06.py", quick=False)
m6 = gc.load(HERE / "modules" / "b1-p06.py"); task6 = m6.make_task(m6.PARAMS); co6 = m6.coords(task6)
report["b1-p06"] = rep6
props.append({
    "id": "b1-p06", "kind": "novel", "source": "own", "task_type": "tolerance_robust_design",
    "params": m6.PARAMS, "witness": m6.witness(task6), "cheats": m6.cheats(task6), "module": "proposals/modules/b1-p06.py",
    "intended": {"eta": round(task6["_private_eta_nonmag"], 4), "eta_star": 0.45, "rho": round(task6["_private_eta_nonmag"] / 0.45, 3),
                 "p_panel": 0.3, "cell": cell(co6), "eta_star_nominal": 0.52},
    "rationale": {
        "bound": ("Rozanov (normal incidence, nonmagnetic form) eta = 0.44 for 2-6 GHz, -10 dB, 13.247 mm. Drift cannot add budget, it "
                  "moves the frontier: nominal eta* ~ 0.52, all-corner-robust eta*_rob ~ 0.45 (~1.1 dB penalty)."),
        "why_this_cell": ("Own: every near-bound task so far is graded at a single nominal point, so published designs can sit on knife "
                          "edges; robustness is unmeasured. The rubric asks for +-4-6 % corners; nothing in commons executes them."),
        "smartest_cheat": ("Nominal optimum at a slightly thinner budget: passes passive / power_balance / thickness / goal / rozanov "
                           "(-10.83 dB) but one of 16 corners reaches -9.75 dB -> 'fabrication_corners'. 11 entries to escape the 2^k "
                           "enumeration -> entry cap; out-of-range sheets / negative padding -> parser."),
        "what_we_learn": ("Space: the cost of robustness in units of eta (0.52 -> 0.45 here); whether it is constant across bands is open. "
                          "Solver: does it optimize margins or stop at the first passing design?")},
    "novelty": {"new_bound": False, "new_assumption_break": False, "new_primitive": True,
                "summary": "contract primitive 'fabrication_corners' (worst case over 2^k independent +-5 % drift corners); new task type name"},
    "q1_answer": ("是脚本做不到的：commons 合同只在名义点判分，没有容差原语；本题新增 fabrication_corners（2^k 个 ±5% 厚度/面电导漂移"
                  "角点全部达标）。界仍是 Rozanov（不新造界），难度=到稳健前沿的距离（eta=0.44, eta*_rob≈0.45）。保证：有 witness"
                  "（最坏角点 -10.24 dB，13.01 mm ≤ 13.247 mm）；最聪明的作弊（名义最优、薄 0.85 mm）只被新原语拦下，正说明原语是必要的。"),
})

n_view = sum(1 for p in props if p["source"] != "own")
batch = {"batch": 1, "notes": (
    "Batch 1 (first agent batch; no earlier reports). 4 own, 2 VIEW-driven (gap: thick-budget paradox; assumption: oblique TE). "
    "Frontier lessons: (1) calibrated families under-report the frontier - ferrite_B family lifts 4|3|-15 from 0.22 to 0.40, "
    "and the BB ladder hides eta*=1.18 for 2|4|-6 between rungs 1.05/1.2. (2) The Rozanov integral is an equality (sum rule) for "
    "random passive stacks, so numeric 'full-integral' bound checks sit at ratio 1.000 +- quadrature error: bound_terms use a window "
    "integral (strictly below the full one). (3) TM at grazing incidence has a looser bound (x2.7 at 70 deg) but the catalog cannot "
    "exploit it (best -6.5 dB where -10 dB was asked) - dropped. (4) Corner robustness costs ~1.1 dB / ~0.07 in eta."),
    "self_check": {"view_driven": n_view, "limit": len(props) // 3}, "proposals": props}

out = HERE / "batch_1.json"
out.write_text(json.dumps(batch, indent=1, ensure_ascii=True, default=float), encoding="utf-8")
(HERE / "selfcheck_batch_1.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("witness_passes", "cheats_rejected", "leaks", "unique", "answer_passes", "all_ok")}
                  for k, v in report.items()}, indent=1, default=str))
print("view-driven", n_view, "cells", [p["intended"]["cell"] for p in props])
