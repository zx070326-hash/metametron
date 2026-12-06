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

## 2. 目录

```
packs/metamaterials/
  public/    commons   PACK.md, assets/{ontology.json, rf_absorber_materials.json, materials.json},
                       scripts/{tmm_whitebox.py, bounds.py, invariants.py, materials_lib.py}
  private/   造题包     DOMAIN.md, INDEX.json, meta/{playbook.md, playbook_stats.json, calibration.json},
                       skills/<id>/SKILL.md, tools/absorber_tasks.py, knowledge/*.md, episodes/,
                       seeds.yaml, rubric.md, oracles/   (v3 资产原样保留)
  solver/    解题包     DOMAIN.md, INDEX.json, VIEW.json, meta/, skills/, tools/, knowledge/, episodes/
```

格式规则：`.py` 可执行可判定；`.md` 进 LLM 上下文且须引用 id；`.json/.jsonl` 机器状态，不手改、不原样塞 prompt。

## 3. 收敛机制（两包共用）

经历 → 案例（成功失败都记）→ **惊奇度门控**（自模型预测错 ≥ 1 bit 才蒸馏）→ 试用期条目（同格去重合并、每格 ≤ 3 条）→
检索时试用条目以 0.5 概率展示、其余"隐藏但记录" → 展示组 vs 隐藏组的后验 P(增益) ≥ 0.9 转正，≤ 0.3 或超过试用期淘汰 →
已转正且复用 ≥ 5 次进入编译队列。格子连续 5 次无变更即视为收敛。阈值冻结在预注册里。

## 4. 题型（本阶段实现：吸波体题族，wave_em_planar）

- **近界设计**：生成器沿 η 阶梯用差分进化测出可行前沿 η*，在 [0.85, 1.0]·η* 出题；η* 与 witness 缓存进 `meta/calibration.json`。
- **越界**：η_nonmag > 1（非磁性假设下不可能），合同额外检查设计确实用了 μ_s > 1，且不得违反广义 Rozanov 界。
- **机制辨识**：反事实消融判分，只发布答案唯一（最大降幅 ≥ 0.25 且领先 ≥ 0.10）的题。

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
- [C，待检验] ZPD 失败提示：对解题侧真正起作用的难度轴可能不是到物理界的距离 η，而是到已知可行前沿的距离 η/η*；坐标系里目前没有这条轴。预注册 B 节的 P5 应据此改写后再检验。
- [B] 越界可行区全部只在 η = 1.05：色散铁氧体在 GHz 频段只比非磁性界多给约 5%（Snoek 极限 × Rozanov 界）。

## 6. 下一步

1. 把 η/η*（到已知前沿的距离）加入坐标词表，作为出题和 ZPD 的主轴；技能统计在证据不足时回退到父格。
2. 接入 LLM 造题 agent（读 `private/AGENT.md`）与 LLM 解题 agent（替换脚本求解器），检验预注册 B 节 P1–P5。
3. 为周期结构（RCWA）与力学题族补可执行的界，复用同一套三题型合同。

运行：`python pipelines/dualpack_init.py`（播种）；`python pipelines/dualpack_demo.py --workdir /tmp/v4demo --seed <s>`；`pytest tests/test_dualpack_v4.py`。
