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

| 预测 | Run 1（seed 20261206） | Run 2（seed 20261207，修复后） |
|---|---|---|
| D1 学习臂 − 冻结臂（第 4–6 轮）≥ +10 pp | **+20.0 pp，通过** | **+10.0 pp（恰在阈值），按文字通过，统计上不显著** |
| D2 至少 1 次转正、1 次淘汰 | 通过（2 / 1） | **证伪**（0 / 3） |
| D3 越界题被实现 | **证伪**（0 道，校准误杀 + 意图不可实现） | **证伪**（0 道，可行窗口小 + 随机抽样） |
| D4 skill 数 ≤ 0.35 × 经历数 | 通过（0.133） | 通过（0.117） |
| D5 / D6r / D7r | D5 证伪（不适定，已撤回） | D6r、D7r 证伪（无越界题） |

结论 [A，就本实现而言]：写入路径、在线配对评测、VIEW 隔离、联通配额都按设计工作；学习臂在两次运行里都不差于冻结臂。
未达成的两点都指向同一个设计问题：**证据稀疏**。60 次经历分散在约 13 个格子里，配对证据不够转正；越界可行窗口只占
18 组中的 5 组，随机抽样撞不上。运行后做的全网格扫描（探索，非检验）已把这 5 组写入造题校准表，且全部只在 η = 1.05
可行，说明色散铁氧体在该频段只比非磁性界多给约 5%（与 Snoek 极限一致，[B]）。

## 6. 下一步

1. 预注册 A3 后重跑：校准表已含越界可行区，检验 D3r/D6r/D7r；同时检验"放宽单元格粒度（回退到父格）"能否解决 D2 的证据稀疏。
2. 接入 LLM 解题 agent（替换脚本求解器），检验预注册 B 节 P1–P5。
3. 为周期结构（RCWA）与力学题族补可执行的界，复用同一套三题型合同。

运行：`python pipelines/dualpack_init.py`（播种）；`python pipelines/dualpack_demo.py --workdir /tmp/v4demo --seed <s>`；`pytest tests/test_dualpack_v4.py`。
