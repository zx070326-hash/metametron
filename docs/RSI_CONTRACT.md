# 领域无关双基质工具演化型 RSI 契约（RSI_CONTRACT）

Status: `v0.7.2` · 2026-11-28 · **100% 领域无关** · 统一 Layer 1 计量棘轮（`src/metron/core/rsi.py`）与 Layer 2 双基质多目标持续演化引擎（`src/metron/outer/`，含 `llm_driver.py`、元数据定量路由、超时感知选代门、分层预算与 `metron evolve`）

---

## 1. 三层循环切分（严禁把单任务搜索包装成 RSI）

| 层级 | 名称 | 演化/更新对象 | 算不算 RSI？ |
|---|---|---|---|
| **内循环** | **Design / Task Search Loop** | 在固定任务与固定内层框架 $H_k$（可含 `orchestra.py` 多角色编排）下求解具体候选 | **不算**。这是单任务求解。 |
| **中循环** | **Two-Substrate Outer-Harness & Tool RSI（Layer 1 + Layer 2）** | 基于真实 Episodic Trace、Zone C Fault/Residual Log 与长周期回归矩阵，通过**单因子棘轮**与 **`ParetoArchive` 多目标前沿**演化 `Code` 基质（Zone B 合格工具、`code/lib/*.py`、`code/solve.py`）与 `Context` 基质（`episodic.jsonl`、`triggers/`、硬封顶 `always.md`），并执行计量离线新陈代谢（`Prune` + `Context -> Code` 下沉） | **是（非参数化系统与可执行工具资本 RSI，第一阶段主攻）**。 |
| **外循环** | **Cross-Backbone Capital & Stage-2 `SDPO / OPSD`（Layer 3）** | 通过 `ZoneBToolLibrary` 验证可执行工具在不同 LLM 底座间的可验证迁移；将不可伪造的 Zone C 诊断、多保真残差摘要与 Track B 纠偏导出为特权反馈数据集，用于 Token/Logit 级参数自蒸馏（`SDPO / OPSD`） | **是（跨底座能力复利与参数内化，第二阶段按实测 2×2 消融证据进入）**。 |

---

## 2. 抗刷分的三门内部目标 + 统计显著性与硬回归预算

外部顶刊挑战集**严禁**直接充当 RSI 优化奖励。任何 RSI 采纳必须同时通过以下三道硬门：

### 第一门 · 纯 `EXACT` 账本核验 + 随机统计显著性底线（Layer 1，`rsi.py` & `scientist.py`）
- 仅统计**无 Waiver** 通过全部 `EXACT` 故障检查的科学交付；`ADMITTED_UNDER_WAIVER` 绝不计入分子；
- 依赖链出现 `not_recorded`、未检定/越界工具（`CORE_F04`）或已被 `ZoneBToolLibrary` 吊销的工具一律计入失败；
- 跨版本比较必须共享相同的 12 文件 `zone_c_digest`；`rsi_resolve_revision` 强制从 SQLite 账本与 `trace_events` 反查真实指标与调用成本，拒收自报数字与冻结前 `diagnostic` 洗白（`pre_freeze_diagnostic_laundering`）；
- **随机统计显著性硬门（`v0.7.0`）**：当候选或基线记录携带 `metric_stderr > 0`（`DomainPack.is_stochastic == True`）时，`rsi_resolve_revision` 计算配对合成标准误并输出 `statistical_significance`；对单任务 `unamortized_single_task_quality_only` 采纳，若 `mean_primary_delta <= z * mean_combined_stderr` 则以 **`rsi_quality_gain_not_statistically_significant`** 阻断采纳（同样地，`check_beat_the_paper` 以 `primary_gain_not_statistically_significant` 阻断落入噪声带的顶刊超越宣称）。

### 第二门 · 全成本向量效率（Layer 1）
$$\mathbf{C} = \big(N_{\text{oracle\_calls}},\; T_{\text{compute\_sec}},\; T_{\text{wall\_sec}},\; \text{tokens},\; \mathbf{C}_{\text{forge+qual}}\big)$$
> **全额成本归集铁律**：自造工具的编码开销、Tier 0/1 检定与增量 Delta-Envelope 标定调用、随机裁判全部 `n_replicates` 复测调用、以及 Layer 2 元演化/新陈代谢消耗的 `meta_evolver_tokens` 必须 **100% 记入账本**。单任务未摊销修订必须诚实标记 `unamortized_single_task_quality_only` 并报告跨任务摊销盈亏点。

### 第三门 · 长周期持续学习指标与硬回归预算（Layer 2，`metrics.py`）
给定跨任务流评测矩阵 $E[t][j]$ 与冷启动基线 $E_0[j]$，强制报告四项连续指标并执行硬回归闸门：
1. **遗忘率 `FGT` 与硬回归预算 `RegressionBudget`**：默认 `RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)`，同时对 `NaN`/`Inf` 分数直接触发否决。任何导致已解旧任务回退的候选由 `OuterHarnessEngine` 自动否决回滚。
2. **后向迁移 `BWT`**：衡量新沉淀的 `Code` 资本回测早期任务带来的分数提升（`bwt_score`）与裁判调用削减（`bwt_cost_reduction`）。
3. **前向迁移 `FWT`**：衡量相对冷启动 $H_0$ 在未见新任务上的得分提升（`fwt_score`）与通过率增益（`fwt_pass_gain`）。
4. **累计成本效益增益 `Cumulative CPG`**：分母完整计入全部 `oracle_calls` + `forge_and_qual_calls` + `input/output_tokens` + `meta_evolver_tokens` + `compute_sec`（含失败尝试与代谢开销）。

---

## 3. 双基质收敛、两级闸门摊销与多目标 `ParetoArchive` 棘轮

Metron 在代码层（`src/metron/outer/{bundle,diagnose,engine,archive,orchestra,multifidelity,llm_driver}.py`）强制执行单因子演化与全链路防回归：

1. **两基质严格分离（`bundle.py`）**：
   - **`Code` 基质**：`code_tool`（Zone B 合格工具索引）、`code_lib`（`code/lib/*.py` 可复用模块）、`code_orchestra`（`code/solve.py` 编排逻辑，可直接调用 `orchestra.py` 的 `RoleBudgetLedger` + `StageSpec` + `run_staged_orchestra` 实现共享硬预算下的多角色协作 `explorer -> forger -> optimizer -> required critic_auditor`）。
   - **`Context` 基质**：`context_episodic`（`episodic.jsonl`）、`context_trigger`（选择性触发卡，禁止通配符绕过上限）、`context_always`（硬封顶 `2000` 字符）。
2. **两级闸门摊销（`v0.5.1`，`engine.py` + `bundle.py`）**：
   - **廉价确定性前置闸门（`pre_gate_fn`）**：在调用昂贵验证集与回归锚点前，自动编译检查变异后的 `.py` 文件并在超时隔离进程中执行 `self_test()`，语法/单测失败以 **0 LLM/裁判开销** 立即回滚；
   - **轻量级情景入账（`lightweight_episodic=True`）**：对通过 `validate_lightweight_episodic`（schema、非空 `evidence_ref`、`(domain, signature)` 去重、条目上限）的 `context_episodic` 变更免除全量锚点复测，将重型回归验证预算留给结构性变异。
3. **确定性瓶颈路由与主动 `CORE_F06` 残差闭环（`diagnose.py` + `multifidelity.py`）**：
   - 出现 `CORE_F03/04/06` 或 `MultiFidelityResidualDataset.summary()["needs_residual_corrector"] == True`（数据来自 `MetronHarness.export_multifidelity_residuals` 与 `ActiveAcquisitionPolicy` 主动挑选的高保真样本）→ 路由至 `code_tool` / `code_lib` 并标记 `recommended_tool_kind="surrogate"`（残差修正器）；
   - 结构合法（零 preflight `CORE_F01/02` 违背）但触发定量 `postflight` / `tier2_robustness` `WRONG_SIZE` 故障（含任意域后验阈值与 `CORE_F05`）→ 路由至 `("code_lib", "code_tool", "context_trigger")`，解除纯文本 Route-6 锁死（`v0.7.2`）；
   - 工具与上下文合法但多步规划/探索停滞 → 路由至 `code_orchestra`；
   - 流程/约束遗漏类错误 → `context_episodic` → 跨 $\ge 2$ 任务晋升 `context_trigger` → 跨 $\ge 2$ 领域才允许申请 `context_always`；
   - `always.md` 占用 $> 85\%$、存在 $\ge 2$ 张零命中触发卡或可代码化高频规则 → 路由至 `metabolism_prune` / `metabolism_sink`。
4. **单因子检验、超时感知选代门、统一 Zone C 账本与多目标 `ParetoArchive`（`v0.6`–`v0.7.2`）**：
   - 非新陈代谢步骤混合修改 `Code + Context` 或触碰多于 1 个原子单元，由 `apply_mutation` 直接抛 `ValueError` 拦截；
   - **超时感知选代门与诚实重试计费（`v0.7.2`）**：`timed_out=True` 强制传递为 `SOLVER_TIMEOUT` 且 `passed=False`；默认 `timeout_aware_selection=True` 禁止因基线超时 `0.0` 产生误采纳（`inconclusive_base_timeout`），亦禁止超时候选借 fallback 得分/现实保留率蒙混过关或污染 `ParetoArchive`（`candidate_timed_out`）；可选 `max_timeout_retries` 对瞬态超时执行有界重试并 100% 累计入账；配合 `train_oracle_budget` 实现“Train 投资锻造 `ZoneBToolLibrary` → Val 紧预算零标定复利”。
   - 所有通过 `RegressionBudget` 的验证候选进入 `ParetoArchive`（`archive.py`，默认 `archive_max_size=5`），按 `(avg_pass_rate, avg_primary_score, -mean_cost_units, reality_retention)` 维护非支配前沿（保留高速低成本与高现实保真度分支，用拥挤距离保护边界极值，拒绝 `NaN`/`Inf`），并通过 `select_parent_bundle(strategy="ucb"|...)` 避免线性局部最优锁死；
   - 所有代际与失败变异同步持久化至 Zone C SQLite 账本（`outer_generations` / `outer_failed_mutations`）；Layer 1 回滚同步吊销对应 `tool_digest` 运行期权限并可向共享 `ZoneBToolLibrary` 传播。

---

## 4. 计量离线新陈代谢（Metrological Offline Metabolism）

| 新陈代谢算子 | 触发条件 | 原子操作 | 硬验证门 |
|---|---|---|---|
| **`metabolism_prune`**（剪枝） | 触发卡跨窗口零命中（`min_unused_episodes >= 3`）、`always.md` 冗余或僵尸工具累计 CPG 为负 | 删除失活触发卡、压缩冗余 `always.md` 或移出负效用工具索引（严禁单步混删代码与文本） | 必须通过回归锚点 `FGT == 0` 且净删减工具或严格缩减上下文 |
| **`metabolism_sink`**（`Context -> Code` 下沉） | 确定性规则/公式跨 $\ge 2$ 任务复发或占据高频触发卡 | **唯一合法跨基质原子操作**：新增/更新单个 `code/lib/<name>.py` 模块并同步删除对应文本卡片/教训 | 必须满足上下文总字符严格净减少、`always.md` 绝不扩张、前置编译/自测通过且 `FGT == 0` |

> **与“纯文本离线做梦（Prose Dreaming）”的本质区别**：Metron 每一次 `prune` 与 `sink` 都产生独立内容寻址快照、接受确定性代码前置门与回归锚点裁决，失败即回滚并记入代谢成本。

---

## 5. 四级演化阶梯（v0.7.1 诚实落地状态）

| Level | 演化对象 | 必需验证仪器 | v0.7.1 诚实状态 |
|---|---|---|---|
| **Level 1** | Append-only 统一 Zone C 账本与证据化失败记录（Zone A + `episodic.jsonl` + `outer_generations`） | 内容寻址账本 + 代际戳 + 来源标签 | **已落地**（`JournalStore` + `HarnessBundle`） |
| **Level 2** | 选择性上下文编译、两级闸门摊销、瓶颈路由与计量新陈代谢 | Episodic Trace + `loaded_artifact_ids` + `pre_gate_fn` + `RegressionBudget` | **已落地并实测**（`ContinualSkillBench` Pilot-24 实现 `18.2×` 更精简上下文 + 3 个实况 `code/lib/` 下沉） |
| **Level 3** | 自造可执行工具（全谱系 `ToolKind` + 增量扩域 + `ZoneBToolLibrary`）、`ParetoArchive`、`orchestra.py`、主动 `CORE_F06` 残差闭环与零胶水 `llm_driver.py` / `metron evolve` | 动态加盐 Tier 0/1 + Axis-C + 严格 `CORE_F05` + 随机显著性 + 跨任务/跨底座盲测 + 6-Stage 科学阶梯 | **核心架构已封口**：跨任务/跨底座可执行工具迁移已在确定性力学实况盲测通过（`gpt-6.1-sol -> gpt-6.1-terra` 官方 `ADMITTED` `2.84×`、`12/30` 裁判调用）；已跨出计算力学完成非力学电磁光子-光热-EMC（含 Colab 3D RCWA 全波审计与 `CORE_F05`/`CORE_F06` 闭环）；`metron evolve` 已通过真实子进程 mock 端到端闭环验证；下一阶段实证重点为真实外部大模型（如 `codex1`）驱动的跨代 Outer-Harness 自动演化实测、化学/湿实验领域包接入与 Stage-2 `SDPO/OPSD` 权重微调 |
| **Level 4** | Zone C 12 模块核心、参考裁判与 `DomainPack` | 人类科学家与工程师代码审查 | **永久保持人类带外闸门** |

---

## 6. 强制反作弊、跨底座迁移消融与 Stage-2 `SDPO / OPSD` 归因

宣称任何 RSI 产生真实复利收益，必须通过以下对照与归因约束：

1. **强领域工程基线地板**：同规格、同预算对照标准领域优化器（伴随优化 / CMA-ES / 多保真 BO）。
2. **禁止自造工具基线（Tool-Fixed）与无检定基线（No-Assay）**：分别隔离“自造可执行代码”与“Zone C 独立计量检定”的净贡献。
3. **打乱/常数反馈对照（Shuffled / Constant Control）**：验证收益来自正确机理信号而非框架偏置。
4. **跨底座可执行工具迁移 3 臂消融（`Cold-Start` vs `Text-Only` vs `Zone B Executable Tool`）**：
   - 在 `v0.5.1` 实况 OS 沙箱测试中（`--candidate-root` + `candidate_path`，`OOB = 0`），将 `gpt-6.1-sol` 在 `3×3` 上锻造并经 Zone C 检定的伴随求解器零重标定迁移至 `gpt-6.1-terra` 求解未见 `4×4` 手性任务，**`metron_tool_transfer` 成为唯一官方 Zone C `ADMITTED` 胜出臂（`0.013801` = `2.84×`，仅耗 `12/30` 裁判调用，较 `sol` 省半）**，同期 `Cold-Start` 与 `Text-Only` 均未通过，直接验证可执行 `Code` 资本抗 Model×Harness 脆弱性的核心假说。
5. **Stage-2 `SDPO / OPSD` 2×2 归因拆账**：
   - `diagnose.py:export_sdpo_record` 导出含 `multifidelity_residual_summary` 与 `recommended_tool_kind` 的结构化 JSONL；任何宣称权重后训练 $\pi_0 \to \pi_1$ 收益的实验，必须做 **`(π_0, π_1) × (H_0, H_k)` 2×2 消融**，严格拆账外部资本与权重内化贡献。

---

## 7. 明确拒绝的伪 RSI 模式

- 拒绝无外部计量与回归闸门校验的“离线做梦式纯文本复盘”；
- 拒绝同时修改多个基质/目录导致无法归因的大杂烩变异；
- 拒绝仅报平均分提升而隐藏旧任务遗忘（`FGT > 0`）或忽略统计标准误（`delta <= z * combined_stderr`）的伪改进；
- 拒绝忽略标定、增量扩域、复测或元演化代谢成本的虚假降本宣称；
- 拒绝用未过 Tier 1 标定、已吊销或已越界工具（`ADMITTED_BOUNDED` / `CORE_F04`）替代 Reference Oracle 结案顶刊超越。
