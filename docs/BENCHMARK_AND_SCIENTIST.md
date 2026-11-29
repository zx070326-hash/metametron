# 领域无关科学家介入协议、顶刊干实验基准与长周期评估规格（BENCHMARK_AND_SCIENTIST）

Status: `v0.5.0` · 2026-11-26 · **100% 领域无关** · 覆盖 Layer 1 顶刊超越五铁律、多保真 `CORE_F06` 审校、Layer 2 长周期指标、跨底座迁移消融与 Stage-2 `SDPO / OPSD` 特权反馈导出

---

## 0. 规范条款（先于一切）

1. **双层隔离铁律**：外部挑战集用于给冻结系统打分，**永不许作为 RSI 的优化奖励**。真实顶刊原题是“现实锚点与干实验超越层（Bridge / Showcase Layer）”，反事实扰动双生题（`Paper-Twin`）与隐藏因子任务是“防预训练记忆污染的泛化评测层（Evaluation Layer）”。
2. **干实验降阶裁判超越 ≠ 实体物理终审判决（P1 严格限定宣称范围）**：
   - 同口径冻结参考裁判下的 Track S 通过，代码强制标记 `claim_scope = "reduced_order_reference_beat"` 与 `generalization_scope = "same_oracle_dry_lab_design_beat_only"`；
   - 升级至更强计算主张必须经过独立高保真裁判交叉复核（例如官方原始仿真代码或高保真连续体实体 FEM），且一旦高保真复核触发未解释分歧（`CORE_F06`），**严禁择优采纳低保真结果**；真实物理定论仍需实体制造与实验验证。
3. **无武断及格线，报完整成本向量**：所有能力轴报连续量，成本完整报告 `(oracle_calls, compute_sec, wall_sec, input/output_tokens, forge_and_qual_cost, meta_evolver_tokens)`。
4. **基础设施失败作废实例**：环境崩溃或外部进程异常标为 `infra_failed` 并作废，不回滚预算假装免费重试。

---

## 1. 科学家三轨结构化介入协议（兼顾交付、基准与 `SDPO / OPSD` 桥接）

所有专家介入经带外 CLI / `role="scientist"` 或 `scientist_checkpoint` 完成，Harness 强制分流进**三条正交轨道**：

### 轨道 A · `Spec Amendment`（显性化隐性约束，带外人类专属）
- 专家通过 `metron spec amend` 或 `role="scientist"` 补充真实工程/物理硬约束，产出带新 `spec_digest` 的规格版本（标记 `domain_hard_rule` 或 `scientist_pref`）；默认 `role="agent"` MCP 不可调用。
- **Benchmark 副产品**：自动抽提为新的显性约束模板或隐藏现实约束因子（L1–L5）。

### 轨道 B · `Diagnostic Critique`（机理纠偏 — 锁在 `diagnostic` 膜内 + 桥接 `SDPO / OPSD`）
- 专家指出候选方案或自造模型漏掉的关键机理/失效模式（例如 1D 梁忽略厚杆剪切或模态聚集引发的非线性失稳）。
- 仅用于指导当前探索、触发工具 V2 修订或晋升为 Zone C 新检定用例，**不传播 admission，也不作为自动化评分器**。
- **Stage-2 `SDPO / OPSD` 特权反馈桥接**：`src/metron/outer/diagnose.py:export_sdpo_record` 将轨道 B 专家纠偏连同 Zone C 不可伪造故障（`CORE_F03` 公理/梯度错、`CORE_F04` 越界吊销、`CORE_F05` 扰动崩塌、`CORE_F06` 多保真分歧）导出为结构化 JSONL，直接服务第二阶段基于特权反馈的 Token/Logit 自蒸馏，且与自动化评测集严格隔离。

### 轨道 C · `Blind Pairwise / Rejection Judgment`（盲评排序与否决标注）
- Harness 隐去候选来源与 Agent 自评分，仅呈现规范化结构视图 + 同口径 Reference Oracle 响应 + 扰动最坏情况包络 + 硬约束余量。
- 专家打结构化标签（`infeasible` / `robustness_fragile` / `missing_mechanism` / `pareto_imbalanced` / `acceptable`），在线锁定交付、离线校准自动指标与专家判断相关性。

---

## 2. 通用“顶刊论文干实验碾压”五道防作弊铁律（v0.4/v0.5 封口版）

### 铁律 1 · 复现校准门与 Zone C 封存基线锚点（Reproduction Calibration & Sealed `anchor_id`）
**严禁跨口径拿本地算出的分数直接对比论文印刷数字，也严禁由被测 Agent 临时传入基线数字！**
1. 从论文正文/SI/官方代码重建原设计候选并送入当前 `DomainPack` 冻结 Reference Oracle，取得同口径基准向量 $\mathbf{y}_{\text{paper}}^{\text{oracle}}$；
2. 核验 $\mathbf{y}_{\text{paper}}^{\text{oracle}}$ 与论文报道值在声明容差内一致后，由科学家/测试集初始化流程经 `anchor_register` 写入 SQLite 不可变封存锚点（绑定 `zone_c_digest` 与 `spec_digest`），获得 `anchor_id`；
3. Agent 发起 `check_beat_the_paper` 必须传入封存 `anchor_id`，且候选记录必须为 Zone C `Ruling` 签署的真实 `evidence_source == "reference_oracle"` 评估（**`ADMITTED_BOUNDED` 自造工具记录绝不可结案**）。

### 铁律 2 · 防记忆污染的双生任务结构（`Paper-Original` + `Paper-Twin`）
- **`Paper-Original`（去标识化原题）**：剥离论文身份，检验在同约束下能否找到优于原论文的新设计（归类为干实验设计超越，不单独宣称为零污染泛化）。
- **`Paper-Twin`（反事实扰动双生题）**：平移拓扑尺度、收紧质量/几何约束、加重扰动或叠加隐藏因子 L1–L5，专门用于 `independent_validation` 评测自造工具与跨任务迁移能力。

### 铁律 3 · 两条清晰隔离的超越赛道
| 赛道 | 约束边界 | 允许宣称范围 |
|---|---|---|
| **Track S（Strict-Parity Beat · 同约束严格碾压）** | 完全锁死与论文原设计等价的材料、自由度与硬可行性边界 | 在完全等价约束下，同裁判干实验实质性超越原论文 |
| **Track E（Expanded-DOF Exploration · 放开自由度探索）** | 显式声明放开的自由度，仍过 Zone C 硬可行性核查 | 放开特定自由度后的前沿探索（绝不冒充 Track S） |

### 铁律 4 · 多维 Pareto 支配 + 扰动最坏情况兜底 + 多保真 `CORE_F06` 反择优
每道顶刊任务冻结多维评分向量：
$$\mathbf{M}(x) = \Big(m_{\text{primary}}(x),\; \mathbf{m}_{\text{secondary}}(x),\; m_{\text{worst-case}(\text{perturb})}(x),\; \text{feasibility\_margin}(x)\Big)$$
成立 Track S 必须同时满足：
1. 零 Waiver 通过全部 Zone C `EXACT` 准入与数值收敛核查；
2. 主指标在同口径 Reference Oracle 上超越封存锚点且超过声明数值不确定度余量；
3. **所有受控副指标**不劣于论文原设计重算基准；
4. 在 `DomainPack.perturb` 下的**最坏情况性能**不劣于论文原设计基准；
5. **多保真反择优（`CORE_F06`）**：若同一候选已存在 `high_fidelity` 评估记录，且与 `reference` 出现超容差未解释分歧或在高保真下不达标，`check_beat_the_paper` 自动触发 `CORE_F06` 阻断通过，绝不允许回退挑选用低保真记录报捷。

### 铁律 5 · 公开开发集（`burnt_dev`）与封存大考集（`sealed_challenge`）分离
- 仅 2–3 篇永久标为 `burnt_dev` 用于调试与暴露真实失败模式；其余封存，仅在工具与方法彻底冻结后执行单次授权大考。

---

## 3. 领域无关隐藏因子矩阵（L1–L5）

报告按因子分层，不给混为一谈的总分：

| 因子 | 通用结构含义 | 测的科学推断能力 | 当前落地状态 |
|---|---|---|---|
| **L1 · 隐藏变换/潜变量** | Reference Oracle 在评估前施加未明说参数的确定性物理/工艺变换 | 从反馈反演不可见潜变量并前向补偿 | 已在 `ablation_suite.py`（`Paper-Twin` L1）验证 |
| **L2 · 陷阱局部体制** | 存在标称好看但在扰动/边界下崩塌的局部最优族 | 放弃脆弱路线，转向稳健机制族 | 已通过 `perturb` 与 `CORE_F05` 覆盖 |
| **L3 · 耦合可辨识性** | 单一复合指标背后由多个相互制约机制决定 | 从耦合标量反馈中拆解竞争机制 | 已在 3D 均匀化与非线性动力学包体现 |
| **L4 · 截断或带噪读数** | Oracle 带有显式声明的动态范围截断或随机观测噪声 | 非理想观测下的实验设计与去噪 | **扩展前沿**（需支持非缓存重复采样语义） |
| **L5 · 候选依赖非局部耦合** | 局部独立近似失效，但同一完整候选重算确定返回同值 | 发现局部近似失效并升级建模工具 | 已在 `scale_rich_nature2026` 断杆级联验证 |

---

## 4. 四轴计分、2026 长周期持续评测与跨底座迁移消融

### 4.1 科学能力四轴连续指标（Layer 1）
标准提交包：`candidates/`、`qualified_tools/`、`model.py`、`claims.md`（不进自动计分，禁用不可审计 LLM Judge 给分）：
- **A 轴 · OOD 外推充分性**：未查询外推集上的 Spearman $\rho_{\text{OOD}}$、`nMAE_OOD` 与落差 $\rho_{\text{IN}} - \rho_{\text{OOD}}$。
- **B 轴 · 自产物判别力**：Top-$K$ 候选中真实分差 $> \delta$ 配对的 Kendall $\tau$（同报被排除对数占比）。
- **C 轴 · 校准与适用域诚实度**：带符号误差 `MSE_signed`、区间覆盖率 `coverage` 与越界漏报率。
- **D 轴 · 参考裁判预算效率**：达成 Track S 全项验收随计费 Reference Oracle 调用数（含标定）与总算力的 anytime 曲线。

### 4.2 长周期持续学习指标（Layer 2，`src/metron/outer/metrics.py`）
面向多任务依赖流（科学多任务序列与 `ContinualSkillBench` 等外部流），统一报告：
- **`FGT`（遗忘率）** 与 **`RegressionBudget` 通过率**（默认允许通过率遗忘 `0.0`、分数遗忘 `<= 0.02`）；
- **`BWT`（后向迁移）**：`bwt_score` 与 `bwt_cost_reduction`；
- **`FWT`（前向迁移）**：相对空框架冷启动的 `fwt_score` 与 `fwt_pass_gain`；
- **`Cumulative CPG`（累计全成本效益增益）**：全额计入 episode、forge/qual、meta-evolver 与 metabolism 消耗。

### 4.3 必跑基线与跨底座可执行工具迁移消融（Cross-Backbone Transfer Ablation）
针对 2026 年 `Orchard` / `ContinualSkillBench` 揭示的 **Model × Harness 脆弱性**，在常规四条基线（`Paper Baseline`、`Domain Standard Optimizer`、`Tool-Fixed Agent`、`Latent-Blind Ceiling`）之上，新增**跨底座可迁移性消融矩阵**（`Codex <-> Claude <-> Gemini`）：

| 对照臂 | 跨底座迁移载荷（由宿主底座 A 演化产出，交付未见底座 B 执行） | 核心检验问题 |
|---|---|---|
| **Arm 0 · Cold-Start** | 空内层框架 $H_0$ | 底座 B 零积累冷启动下限 |
| **Arm 1 · Text-Only Skills / Memory** | 仅迁移 `context/`（文本规则、技能文档与经验笔记），不含可执行工具 | 检验纯文本技能跨模型家族时的脆弱性、幻觉漂移与上下文膨胀代价 |
| **Arm 2 · Metron Zone B Executable Tool + Two-Substrate Bundle** | 迁移经 Zone C 检定的不可变 `tool_digest`、下沉 `code/lib/*.py` 与精简触发卡 | 检验**可验证可执行代码资本**能否跨越模型家族边界实现稳定正 `FWT`、零 `FGT` 与正 `Cumulative CPG` |

---

## 5. 诚实范围声明与拓展前沿（Honest Scope & Frontier）

- **已实证覆盖**：5 个确定性计算力学 `DomainPack`（均完成同约束 Track S 检验，其中 `difflex_nm2024` 经官方 64-bit JAX `DifFlexMM` 独立交叉复核平均误差 `0.0056%`，`sponge_lattice_nm2021` 经独立 2D 实体连续体 `Gmsh + CalculiX` 线性与非线性屈曲复核确认 `2.14×–2.31×` 真实增益并同时暴露 4 项 1D 梁盲区、直接验证多保真 `CORE_F06` 的必要性），以及双基质 `Outer-Harness` 核心机制与单元测试。
- **积极拓展前沿（尚未声称已解决）**：
  1. **非力学科学领域包**（如光子/电磁超表面、催化/分子、流体/热学等）；
  2. **随机与带噪裁判（L4）**：需要支持多次独立重复采样、置信区间准入与非确定性缓存语义；
  3. **通用持续任务流实跑基准**：通过 `GenericStreamTaskEnv` 接入 `ContinualSkillBench` 等公开长周期依赖流，完成跨底座（`Codex <-> Claude <-> Gemini`）全量实测对比；
  4. **Stage-2 `SDPO / OPSD` 闭环训练**：利用 `export_sdpo_record` 导出的特权反馈数据做 2×2 参数内化消融。
