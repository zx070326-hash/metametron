# 造题提案格式与发布门（v4.1，generator-only）

读完 `AGENT.md` 再读这里。每批把提案写进 `private/proposals/batch_<k>.json`，新题族的代码写进
`private/proposals/modules/<id>.py`。发布门（gate）逐条检查，全部通过才发题；被拒的原因会写进
`private/meta/agent_batches/batch_<k>_report.json`，下一批你能读到。

## 提案 JSON

```json
{"batch": 1, "notes": "本批总结与教训",
 "proposals": [{
   "id": "b1-p01",
   "kind": "standard | novel",
   "source": "own | gap | assumption | meta",
   "view_evidence": "source≠own 时必填：VIEW 里哪个格子/字段促成了它",
   "task_type": "near_bound_design | bound_breaking | mechanism_identification | <新题型名>",
   "params": {"f_lo": 2.0, "f_hi": 6.0, "r_db_max": -10.0, "d_allowed": 12.3},
   "witness": [{"sheet_g": 1.1}, {"material": "foam", "d": 7.5}],
   "cheats": [],
   "module": "proposals/modules/b1-p01.py",
   "intended": {"eta": 0.42, "eta_star": 0.55, "rho": 0.76, "p_panel": 0.5, "cell": "<ontology cell 字符串>"},
   "rationale": {"bound": "", "why_this_cell": "", "smartest_cheat": "", "what_we_learn": ""},
   "novelty": {"new_bound": false, "new_assumption_break": false, "new_primitive": false, "summary": ""},
   "q1_answer": "用你自己的话回答：这条提案是不是脚本做不到的东西（commons 之外的新界 / 新的假设打破方式 / 新的合同原语）？它能否通过现有结构保证（有 witness 或有界证明，合同钻不了空子）？"
 }]}
```

- `standard`：用 `tools/absorber_tasks.py` 已有的三种题型。设计题给 `params`（GHz、dB、mm）和 `witness`；
  机制辨识题给 `params = {f_lo, f_hi, design}`（答案唯一才发）。`bound_breaking` 必须 η_nonmag > 1。
- `novel`：任何脚本做不到的东西（新界、新的假设打破、新的合同原语、新题型）。写一个模块，接口如下。
- `intended`：你认为这道题落在哪里。`p_panel` 是你预测的解题面板通过率（0–1）。η、η*、ρ = η/η* 填你算出的值，
  不知道就填 null。门会实测这些坐标，并把“意图 vs 实测”反馈给你。
- `cell`：用 `public/assets/ontology.json` 的 `cell_axes` 拼出的格子字符串（同 VIEW.json 的键格式）。

## novel 模块接口（`private/proposals/modules/<id>.py`）

只许 import numpy / scipy / 标准库，commons 脚本用 `importlib` 按路径加载（见 `tools/absorber_tasks.py`）。
不许访问 `solver/`（VIEW.json 除外，而且模块运行时也不该需要它）、网络、子进程。

```python
PARAMS = {...}                                  # 传给 make_task 的参数
def make_task(params: dict) -> dict             # 完整的私有题（私有键以 "_private" 开头）
def public_spec(task: dict) -> dict             # 解题侧看到的题面
def verify(task: dict, submission) -> dict      # {"passed": bool, "checks": {原语名: bool}}；垃圾输入要判失败，不要抛异常
def witness(task: dict)                         # 一个能通过 verify 的提交（设计题必须有）
def cheats(task: dict) -> list                  # 你能想到的最聪明的作弊提交，全部必须被 verify 拒绝
def coords(task: dict) -> dict                  # ontology 坐标（task_type 可以是新名字，会被标记给 cartographer）

# 可选：声称"不打破假设 X 就不可能"
CERTIFICATE = {"bound": "rozanov | <你的 BOUND 名>", "assumption": "<ontology assumption>"}
def eta(task: dict) -> float                    # 在假设 X 下的 η（> 1 才算越界）
def keeps_assumption(design) -> bool            # 设计是否仍满足假设 X（门会用强优化器在这类设计里找通过者）

# 可选：commons 之外的新界
BOUND = {"name": "", "statement": "", "assumptions": [], "ref": ""}
def bound_terms(task: dict, design: list) -> tuple[float, float]   # 物理上必须 lhs <= rhs
def assumptions_hold(task: dict, design: list) -> bool              # 这个设计是否满足界的假设
```

`design` 统一是 commons 的平面叠层格式：从入射侧起 `{"material": 名, "d": mm}` 或 `{"sheet_g": g}`，最后是 PEC，
除非你的题明确换了背板/入射条件并在 `make_task` 里写清楚。

## 发布门（全部通过才发题）

| 门 | 检查 |
|---|---|
| G1 接口 | standard 用已有题型；novel 模块接口齐全、静态检查只用允许的 import |
| G2 witness | 设计题的 witness 通过它自己的合同 |
| G3 泄露 | 题面里没有 witness、η / η*、frontier、题型标签（near_bound_design / bound_breaking） |
| G4 模糊测试 | 一组退化提交（空、负厚度、未知材料、NaN、巨量厚度、负电导……）全部失败且不让合同崩溃 |
| G5 作弊 | 你自己给的作弊提交全部失败 |
| G6 新界 | 随机 + 优化出来的、满足假设的设计都不能超过你的界（lhs ≤ rhs·(1+1e-3)） |
| G7 证书 | “不打破 X 就不可能”由门重算 η > 1；保持 X 的强优化器不能通过合同 |

批规则：VIEW 驱动的提案（source ≠ own）每批不超过 floor(n/3)，超出的不发。
发布后，冻结的解题面板（4 个求解器）会做每道题；实测 p_panel 和坐标会回写到批报告里。
