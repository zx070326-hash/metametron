# Metron v4 — 双 domain 包（本阶段规范与结果）

> 本阶段把 v3 的 `packs/{public, private}` 升级为三部分：**commons（白盒，双方可读）**、**造题包**、**解题包**。
> 两个包同构异质：schema 相同、内容各自收敛；造题只能读解题包的定性 VIEW。

## 1. 已定决策

| # | 决策 | 落地位置 |
|---|---|---|
| 1 | 白盒物理放 commons，双方可读；黑盒只在造题侧，解题侧只能在允许的题型里经限额接口探测 | `public/scripts/{tmm_whitebox,bounds,invariants}.py`，`private/oracles/` |
| 2 | 单次经历可以生成 **试用期 skill**（文字，不强制写成代码）；是否保留由后续任务的在线配对评测决定；只有被频繁复用的已转正 skill 才进入"编译队列"下沉成工具 | `metron.dualpack.convergence` |
| 3 | 造题必须本质难：难度锚定物理界（η），近界题必须有 witness，越界题由界本身证明"不打破假设就不可能" | `private/tools/absorber_tasks.py` |
| 4 | 联通只开放解题侧 VIEW（坐标、计数、自评、适用假设、失败模式），不开放正文与代码；联通驱动的题 ≤ 1/3 | `metron.dualpack.view`，`metron.dualpack.gen.linkage` |
| 5 | `evolve/` 层（改"如何收敛"本身）暂不开放 | — |
| 6 | （v4.1）难度分两轴：**物理难度 η**（到物理界的距离，用来证明题本质难）与**认知难度 ρ_view = η/η\*_V**（到解题侧*声明方法*所及前沿的距离，η\*_V 只取机制 ⊆ 声明机制 ∪ {quarter_wave} 的族）。出题、ZPD、VIEW 攻点按 ρ_view；造题侧自己的前沿比 ρ = η/η\* 不排序难度，不用 | `pipelines/dualpack_probe.py`，`pipelines/dualpack_axes.py` |
| 7 | （v4.1）造题席由 LLM agent 坐：只见 commons + 造题包 + `solver/VIEW.json`；提案过发布门 G1–G7（静态检查、witness、泄露、模糊、作弊、界的对抗证伪、证书重算 + 守假设攻击）才发布；VIEW 驱动 ≤ ⌊n/3⌋ | `private/PROPOSALS.md`，`metron.dualpack.gen.gate`，`pipelines/dualpack_agent.py` |
| 8 | （v4.1）证据回退（同名试用条目在兄弟格间合并、作用域升到父格）实现为开关 `Policy.pool_siblings`，**默认关**：Run 4 显示它减少重复，但不加快判定 | `metron.dualpack.convergence` |

## 2. 目录

```
packs/metamaterials/
  public/    commons   PACK.md, assets/{ontology.json, rf_absorber_materials.json, materials.json},
                       scripts/{tmm_whitebox.py, bounds.py, invariants.py, materials_lib.py}
  private/   造题包     DOMAIN.md, INDEX.json, meta/{playbook.md, playbook_stats.json, calibration.json},
                       skills/<id>/SKILL.md, tools/absorber_tasks.py, knowledge/*.md, episodes/,
                       seeds.yaml, rubric.md, oracles/   (v3 资产原样保留)
  solver/    解题包     DOMAIN.md, INDEX.json, VIEW.json, meta/, skills/, tools/, knowledge/, episodes/
  private/PROPOSALS.md  （v4.1）造题 agent 的提案格式、novel 模块接口、发布门 G1–G7
pipelines/   dualpack_solvers.py（冻结求解面板，只读 commons）  dualpack_probe.py + dualpack_axes.py（Q2）
             dualpack_backoff.py（Q3）  dualpack_agent.py + dualpack_agent_prompt.md（Q1/Q4）  dualpack_v41_verdicts.py
docs/v41/    exploration/（封存前的探索数据，标注为探索性）  agent/（4 批提案、模块、门报告、agent 回写的知识）
```

格式规则：`.py` 可执行可判定；`.md` 进 LLM 上下文且须引用 id；`.json/.jsonl` 机器状态，不手改、不原样塞 prompt。

## 3. 收敛机制（两包共用）

经历 → 案例（成功失败都记）→ **惊奇度门控**（自模型预测错 ≥ 1 bit 才蒸馏）→ 试用期条目（同格去重合并、每格 ≤ 3 条）→
检索时试用条目以 0.5 概率展示、其余"隐藏但记录" → 展示组 vs 隐藏组的后验 P(增益) ≥ 0.9 转正，≤ 0.3 或超过试用期淘汰 →
已转正且复用 ≥ 5 次进入编译队列。格子连续 5 次无变更即视为收敛。阈值冻结在预注册里。
v4.1 可选：`Policy(pool_siblings=True)` 时，同层同名的试用条目在只差 ≤ 2 个轴的兄弟格之间合并证据，作用域升到二者的
join（不同的轴变 `*`）；已转正条目从不扩域；检索把覆盖本格的祖先条目当作距离 0。

## 4. 题型（本阶段实现：吸波体题族，wave_em_planar）

- **近界设计**：生成器沿 η 阶梯用差分进化测出可行前沿 η*，在 [0.85, 1.0]·η* 出题；η* 与 witness 缓存进 `meta/calibration.json`。
- **越界**：η_nonmag > 1（非磁性假设下不可能），合同额外检查设计确实用了 μ_s > 1，且不得违反广义 Rozanov 界。
- **机制辨识**：反事实消融判分，只发布答案唯一（最大降幅 ≥ 0.25 且领先 ≥ 0.10）的题。
- （v4.1，造题 agent 提出并经 G1–G7 发布，代码在 `docs/v41/agent/proposals/modules/`）
  **斜入射越界**：45° TE 下 Rozanov 界收紧 cos θ，commons 的法向 η = 0.75 实为 1.06，证书要求磁性层（b2-p05）；
  **掠入射资源**：80° TM 下高介电层近乎阻抗匹配，纯非磁设计做到法向非磁极限之外（b3-p05）；
  **容差稳健设计**：合同原语 fabrication_corners（厚度/面电导 ±5% 全角点，b1-p06）与 material_corners（每种材料色散参数 ±5%，b4-p04）；
  **反事实共识机制辨识**：答案须在替换/无损/删除三种中和下都是最大降幅者，标签由只置零 Im μ 或 Im ε 判（b2-p06）；
  **介质基底减反**：去掉 pec_backed，新界为介质半空间上的和式规则（PEC 是其极限），合同加 never_worse_than_bare（b4-p05）。

## 5. 本阶段运行结果（脚本求解器，无 LLM；预注册见 `METRON_V4_PREREG*.md`）

| 预测 | Run 1（20261206） | Run 2（20261207，修 bug） | Run 3（20261208，校准表 + 造题回写 + ZPD） |
|---|---|---|---|
| 学习臂 − 冻结臂（第 4–6 轮） | +20.0 pp 通过 | +10.0 pp 恰在阈值 | **0 pp，证伪** |
| 至少 1 转正、1 淘汰 | 通过（2/1） | 证伪（0/3） | **证伪（0/1）** |
| 越界题被实现 | 证伪（0） | 证伪（0） | **通过（10 道，η 全 > 1，实现率 10/10）** |
| skill 不膨胀 | 通过 0.133 | 通过 0.117 | 通过 |
| ZPD 题成功率落在 [0.25, 0.75] | — | — | **证伪（0.20）** |
| 造题侧从自身经历学到教训 | — | — | 通过（10 条试用教训） |

结论：
- [A] 越界题链路（界 → 假设 → VIEW 攻点 → 校准表 → witness → 合同）在 Run 3 完整打通；非磁性设计在越界题上最好只到约 −1.2 dB。
- [A] 在线配对评测会正确淘汰有害 skill（三次运行共 5 次淘汰，全部是“展示时更差”）。
- [A] “学习臂优于冻结臂”三次依次为 +20 / +10 / 0 pp，**不稳健**；转正三次合计 2 次。共同原因：题都出在生成器可行前沿附近，弱求解器成功太少，学习信号饿死。
- [C，待检验 → v4.1 已检验，见 5b：η/η\* 不排序；排序的是到*声明方法*前沿的距离 ρ_view] ZPD 失败提示：对解题侧真正起作用的难度轴可能不是到物理界的距离 η，而是到已知可行前沿的距离 η/η*；坐标系里目前没有这条轴。预注册 B 节的 P5 应据此改写后再检验。
- [B] 越界可行区全部只在 η = 1.05：色散铁氧体在 GHz 频段只比非磁性界多给约 5%（Snoek 极限 × Rozanov 界）。

## 5b. v4.1 确认性运行（Run 4；预注册 `METRON_V4_PREREG_A4.md`，sha256 8b6668ae…，提交 4c8dc8b；判定由 aed7340 的脚本机械给出）

判定文件 `docs/metron_v41_run4.json`；原始输出 `docs/v41/run4/`（`posthoc_exploratory_*` 是事后探索分析）；封存前的探索数据 `docs/v41/exploration/`。冻结面板 = habit2（Run 1–3 的冻结臂）、habit5、magfirst、restart6；Q2 用确认半的 15 个组合 × 5 个 ρ × 4 成员 = 300 行；
Q3 两条题流各 5 个求解种子；Q1/Q4 = 4 批 × 6 条提案，每批一个全新的 Claude 子 agent，提示词固定（sha256 42edc777…）。

| 预测（A4） | 结果 | 判定 |
|---|---|---|
| Q2a η 不排序面板成功（AUC < 0.6）；P5 字面判据（η 箱无倒挂）对脚本面板成立 | AUC 0.538，无倒挂 | 通过 |
| Q2b ρ = η/η\* 也不排序（AUC < 0.6） | AUC 0.511 | 通过 |
| Q2c ρ_view 排序：AUC ≥ 0.75，越界箱（ρ_view > 1）最低且超 1 s.e. | AUC 0.858；越界 0.049（n 142）vs 界内各箱 0.63–0.83 | 通过 |
| Q2d 松弛惩罚：ρ_view ∈ [0, 0.4) 低于 [0.4, 0.6) 超 1 s.e. | 0.633 vs 0.824（差 0.19 > 合并 s.e. 0.11） | 通过 |
| Q2e habit2、restart6 上 ρ_view 的 AUC 三轴最高 | habit2 0.95 / 0.77 / 0.54，restart6 0.85 / 0.72 / 0.56（ρ_view / η / ρ） | 通过 |
| Q2f ZPD：沿 ρ_view 导向的 habit2 成功率落在 [0.25, 0.75]，沿 η、ρ 导向的不落 | ρ_view 0.95，η 0.35，ρ 0.25（各 20 题） | **证伪** |
| Q3a 兄弟格合并在 ≥ 3/5 种子触发 | 5/5（3, 1, 2, 2, 3 次） | 通过 |
| Q3b 合并减少条目 | 18 vs 33 | 通过 |
| Q3c 合并后判定比例更高 | 0.167 vs 0.333 | **证伪** |
| Q3d 合并不放松转正（留出增益全 ≥ 0、均值 ≥ 0.10） | A4 五个种子零转正 | 不确定 |
| Q3e 稀疏流后期学习效应 A4 − 冻结 ≥ +5 pp | +3.3 pp（各种子 6.7 / 0 / 3.3 / 0 / 6.7；A3 为 +6.7 pp） | 未达（> 0，未证伪） |
| Q3f ZPD 流（成功率 ≈ 0.5）饿死惊奇度蒸馏：A3 条目少于稀疏流 | 21 vs 33 | 通过 |
| Q1a ≥ 1 条 novel 提案过全部门并发布 | 8 条 novel 中 6 条发布 | 通过 |
| Q1b 约 5 倍攻击预算的发布后审计零突破 | 21 条已发布提案全部审计，0 突破（每题 3 种子 × 5 族 witness 攻击；novel 界 1500 个随机设计 + 优化证伪；200 个随机设计查物理旗与合同崩溃） | 通过 |
| Q4a 第 4 批 p_panel 的 Brier 低于第 1 批 | 0.029（n 6）vs 0.036（n 4） | 通过（差在噪声内） |
| Q4b 第 4 批 ρ 的意图–实测误差低于第 1 批 | 0.250（n 4）vs 0.025（n 2） | **证伪** |
| Q4c 格子命中率不降 | 每批都是 1.0 | 通过（天花板，无信息） |

**被证伪的预测及原因**
- **Q2f（ZPD 导向）。** [A] 在可及范围内，habit2 的成功几乎确定：探测中界内 14 题成 13，越界 61 题成 1。沿 η、ρ 导向的两批落进 [0.25, 0.75]，只因每批混着必成题和必败题；单看"是否在声明方法可及范围内"，就能猜中 90–95% 的单题结果（事后分析，探索性，`runs/v41/posthoc_q2f.json`）。ρ_view 的目标 1.19 来自探索半上的逻辑斯蒂拟合，但拟合的是一个阶跃。前沿又只记到阶梯的整级（0.12 → 0.16 → 0.22，每级 ×1.33–1.38），所以"1.19 × 记录值"仍在族的真实可及范围内：20 题里 11 题被 witness 封顶在 η\*，9 题落在两级之间，19/20 成功。[B] 用"批成功率落在 [0.25, 0.75]"判 ZPD，区分不了"每题五五开"和"必成必败各一半"。对近乎确定的求解器，单题意义上的 ZPD 带不存在。判据应改成单题，前沿也应连续测量。
- **Q3c（证据回退加快判定）。** [A] 合并后转正为 0（A3 有 4 次），淘汰从 7 降到 3。合并后的条目，P(增益) 停在 0.77–0.89，到不了 0.9。[B] 原因是合并把同名 skill 推到父格，而它在一个兄弟格有用、在另一个无用（例如 "use salisbury" 只在带宽比 [1.5, 2) 有用），后验于是卡在中间。A3 的"判定"大多是小条目 0/3 的快速淘汰。另有一点：A3 的 4 次转正里，留出增益 +0.28、+0.40、0.00、−0.06，一半没有真实增益。这说明 A1 的转正标准在小样本下本身就松（探索性，n = 4）。
- **Q4b（意图 ρ 收敛）。** [A] 误差变大，是因为 agent 写的 η\* 和门里的 η\* 越走越远：b3-p01 是 0.903 对 0.30，b3-p03 是 1.204 对 0.40，b4-p01/p02 是 0.903 对 0.30。agent 自己搜到的前沿（含 η > 1 的磁性设计和阶梯级间的点）超出了门能记录的范围。门的 η\* 只认校准表（阶梯 ≤ 0.95、要 witness）加本题的 witness。[B] 所以这是尺子跟不上 agent，不是 agent 预测变差：同期 p_panel 的 Brier 一直在 0.03–0.04。

**结论（证据等级）**
- [A] **η 与 η/η\* 可分，但真正起作用的是第三条轴。** 对冻结脚本面板，物理难度 η（AUC 0.54）和造题侧前沿比 ρ（0.51）都不排序成功；到*声明方法*前沿的距离 ρ_view 排序（0.86），越界后成功率塌到 5%。分解 logit p = c + a log ρ + b log η\* 得 a ≈ −0.04、b ≈ −0.59：成功率随组合变，不随 ρ 变，b/a 因 a ≈ 0 不稳定（探索半 0.49、确认半 14.2）。habit5 声明了全部方法，ρ_view 对它退化成 ρ（AUC 0.52），它的失败来自优化本身，不来自可及范围。
- [B] **样本外复现。** agent 出的 12 道近界题（48 个成员–题，事后分析，探索性）上，ρ_view 的 AUC 0.85，ρ 0.66，η 0.52；界内 27 题成 20，越界 21 题成 2。
- [A] **ZPD 应沿 ρ_view 导向，但要按单题。** 批成功率判据被证伪（见上）。可用的目标是：某个*声明了但不首选*的方法刚好够得着的题。这类题上，一条 skill 就能翻转结果。
- [A] **证据回退没有救活稀疏信号下的配对评测。** 它减少了重复条目（18 vs 33），但判定更少、零转正，学习效应 +3.3 pp，不如 A3 的 +6.7 pp。保持默认关。
- [A] **造题 agent 能提出脚本提不出的东西，且都过了结构保证。** 6 条 novel 发布：2 条新界（斜入射 TE/TM 的 Rozanov 形式；介质基底和式规则），3 种新的假设打破（normal_incidence 两个方向、pec_backed），4 个新合同原语（两种角点容差、反事实共识、never_worse_than_bare）。界的对抗证伪用的是 commons 白盒 TMM（它本来支持斜入射），不是模块自带的物理。我手推了 TE/TM 低频表面阻抗极限，与 agent 的公式一致 [B]。
- [A] **被拒的提案说明门在起作用，门本身也有缺口。** 3 条被拒：b1-p03 在 G4 被拒，因为冻结的机制辨识 verify 遇到非 dict 输入就崩溃，这是封存后才发现的缺口；b1-p05 在 G1 被拒，因为用了本体之外的轴 `binding_bound`，commons 词表里没有"哪条界在起作用"；b3-p06 在 G1 被拒，因为 `import copy` 不在白名单。三条都由下一批的全新 agent 只凭批报告诊断、修正、重交并发布（b2-p05、b2-p06、b4-p04）。b2-p06 的 Q1 回答还指出旧机制辨识的标签靠"材料 → 标签"查表，等于暗藏答案键。
- [A] **agent 独立发现了松弛惩罚。** 它从 VIEW 看到"预算越厚通过率越低"（b1-p04 → b2-p03 → b4-p02 配对实验），与 Q2d 一致。Q2d 的数据它看不到。
- [A] **agent 知道自己出的题对面板有多难。** 第 1 批起 p_panel 的 Brier 就在 0.03–0.04，格子全中。ρ 的偏差来自尺子，见 Q4b。
- [B] **隔离靠指令和目录布局，不靠 OS。** 逐条审计 4 个子 agent 的全部 305 次工具调用：没有一次引用仓库路径；有 2 次读了 harness 落盘的本 agent 命令输出（在沙箱目录外，内容只有包内文本），1 次停掉了 harness 移到后台、输出写在包外的任务。

## 5c. 造题 agent 最有意思的 3 个提案（原话为 agent 自己对 Q1 的回答，未改动）

1. **b1-p05（被拒，G1）→ b2-p05（发布）：斜入射 TE 越界。** 新界 + 新的假设打破（normal_incidence）。批 1 只因 coords 用了本体外的轴被拒，G2–G7 全过；批 2 的新 agent 读报告后修正重交。面板 0/4。
   > 是脚本做不到的：commons 只有法向入射的 Rozanov 界，脚本的合同也只在法向入射下算 R；本题给出斜入射 TE/TM 形式的新界（cos theta 收紧），并用它在 commons 公式认为'可行'（eta=0.75）的地方证明'不打破 nonmagnetic 就不可能'（eta=1.06）。结构保证：有 witness（ferrite_B 0.74 + ferrite_A 3.92 mm，45° TE -6.61 dB）；也有界证明（G7：保持非磁的 DE 最好 -1.39 dB）；新界经随机与优化设计检验不被超越（窗口积分比值 ≤ 0.92）；合同用严格解析器，8 个作弊解全部被拒。（b1-p05）
2. **b3-p05（发布）：掠入射 TM，把打破假设当资源。** b2-p05 的镜像：去掉 normal_incidence 后界变松，纯非磁做到法向非磁极限之外。面板 0/4。
   > 是脚本做不到的：commons 只有法向入射的 Rozanov，脚本只会'eta>1 就去掉 nonmagnetic'。本题是一种新的假设打破方式——去掉 normal_incidence 不是惩罚而是资源：80° TM 下高介电有损层几乎与自由空间阻抗匹配，斜入射 TM 界给它 5.36 倍厚度，于是纯非磁设计做到了法向入射非磁极限之外（commons eta=1.05，而真正成立的 TM 界 eta=0.196）。结构保证：有 witness（片 g=5.98 + lossy_dielectric_A 5.548 mm，80° TM -10.83 dB），合同新增 nonmagnetic_constituents 并做斜入射 TM 界一致性；预检 G6 随机 0.63 / 优化 0.81 不越界；12 个作弊（走磁性、忽略角度、泡沫 Salisbury、70° 或 TE 下优化、超厚、注入参数等）全部被拒。不带证书：'法向入射不可能'就是 commons 界本身，而角度是题设、不是设计的属性。
3. **b1-p03（被拒，G4）→ b2-p06（发布）：反事实共识机制辨识。** 被拒那条暴露了冻结合同的缺口；重交的那条把缺口改成新原语。面板 0/4。
   > 是脚本做不到的合同原语：commons 的机制辨识只做一种消融，机制标签靠'材料->标签'查表（等于暗藏答案键），且遇到非 dict 输入直接崩溃（b1-p03 因此在 G4 被拒）。本题的判分完全由反事实重算：元素须在替换/无损/删除三种中和下都是吸收下降最大者（共识），标签由'只把 Im(mu) 置零'与'只把 Im(eps) 置零'哪个让吸收塌得多来判。结构保证：答案在出题时由三种反事实一致且带裕量（0.587/0.134/0.661 对 0.022/0.020/0.058；通道 0.125 对 -0.0007）；13 个作弊解（位置启发、Salisbury 启发、错通道、负索引别名、对冲、类型把戏）全部被拒，模糊测试无崩溃。（b2-p06）

## 6. 下一步

（v4 列的第 1 条已做完：结果是 η/η\* 不成立、改用 ρ_view，证据回退无效。第 2 条的造题一半也已做完。）
1. **ZPD 按单题导向。** 前沿改成连续测量（二分到 witness 失败为止），不再用阶梯整级。目标题选"某个声明但不首选的方法刚好够得着"（该方法 ρ_view ≤ 1，首选方法 > 1）。判据用单题预测概率，不用批成功率。需要新的预注册 A5。
2. **尺子跟上 agent。** agent 自测的前沿若带 witness，就回灌校准表（Q4b）。是否把 agent 回写的知识与模块（`docs/v41/agent/`）并入仓库造题包，由郑心定。
3. **已知缺口，修复写进 A5，不回改 Run 4 的判定。** 机制辨识 verify 遇到非 dict 输入就崩溃；本体缺"入射角 / 背衬 / 在起作用的界"三个轴，novel 题的坐标只能落在法向 PEC 格里；审计的"非磁通过"规则只适用于打破 nonmagnetic 的越界题。另外，agent 按 AGENT.md 手写的知识条目没有经过 INDEX.json 分配 id，提示词又禁止手改 INDEX.json，结果与门的自动蒸馏条目撞号（kn-0012、kn-0013 各两份）。
4. 接入 LLM 解题 agent 替换脚本面板。关键问题：LLM 没有固定的"声明方法"，ρ_view 要改由它在 VIEW 里的自评与过往方法分布来定义。
5. 为周期结构（RCWA）与力学题族补可执行的界，复用同一套题型合同与发布门。

运行：`python pipelines/dualpack_init.py`（播种）；`python pipelines/dualpack_demo.py --workdir /tmp/v4demo --seed <s>`；`pytest tests/test_dualpack_v4.py tests/test_dualpack_v41.py`。
v4.1：`python pipelines/dualpack_probe.py --half confirm --cal packs/metamaterials/private/meta/calibration.json --out runs/v41/probe_confirm.json`；
`python pipelines/dualpack_backoff.py make|run ...`；`python pipelines/dualpack_agent.py init|gate|summary|audit ...`；`python pipelines/dualpack_v41_verdicts.py`。
