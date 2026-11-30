# Open-World Metamaterial Frontier Problem-Generation Pipeline Specification (`BENCHMARK_GENERATOR_SPEC`)

> **Status**: v1.0 · 2026-11-29 · **Method-Neutral · Witness-Guaranteed · Adversarially Escalated to Stump Bare Frontier LLMs**
>
> **定位**：本文档定义 Metron v2 **产物 1（`Generator / AI-G`）** 的大规模开放世界超材料造题管线设计契约。
> 管线**不局限于手写的固定 DomainPack**，而是通过**广泛文献/知识挖掘 + 三件套逆向存在性合成 + 五门物理验证器自审 + 裸 LLM 对抗循环升难**，规模化产出**完全无方法倾向、100% 物理可解、且具有实测客观难度梯度（直击裸 LLM 0%–10% 通过率天花板）**的超材料前沿难题库。

---

## 1. 设计第一性原理：为什么直接让 LLM 造难题一定会失败？

让单个 LLM 凭空“写一道很难的超材料题”存在天然悖论（**Generator–Solver Asymmetry Paradox**）：
- 若靠直觉改写旧题：容易落入预训练语料分布，**裸 LLM 靠背题轻松答对**；
- 若强行堆叠苛刻条件：缺乏物理存在性证明，极易造出**矛盾无解的废题**或存在数值漏洞的**伪题**。

因此，本管线融合学界 2024–2026 年五大最前沿造题范式，系统性构造 **4 重出题者不对称优势（Generator Asymmetry）**：

| 不对称机制 | 学术范式来源 | 在本超材料造题管线中的具体实现 |
|---|---|---|
| **① 特权知识与跨概念原创组合** | *AutoBencher* (2024), *PromptCoT 2.0* (2025), *MathSmith* (AAAI 2025) | 造题端可广泛检索最新超材料论文与物理方程库，每次跨机制采样 **2–3 个正交物理原语 + 真实工艺边界**，先推导深层物理耦合链（Rationale）再原创出题，绝不复述教材模板 |
| **② 逆向存在性构造（`y* -> x`）** | *SWE-smith* (2025), *Backward Synthesis* | **先算解，再反推题！** 造题端拥有特权数值求解器/优化器沙箱，先搜索出具备反直觉性能或严苛帕累托权衡的真实物理结构 $y^*$，再围绕 $y^*$ 及其鲁棒邻域反切出紧致题目规格 $x$——**$y^*$ 本身即数学存在性证明（100% 保证可解）** |
| **③ 自包含可执行验证器五门自审** | *Prime Intellect Genesys*, *PSV* (2025), *DiscoverPhysics* / *PHYSGYM* | 每道新题强制附带独立可执行 `verify.py`，必须通过 **AST 安全、物理守恒/解析极限自检、证人解通过、平凡/随机解拒收、邻域平滑性** 5 道硬门，杜绝宽松水题与数值尖峰幻觉 |
| **④ 裸 LLM 对抗循环升难与客观定档** | *Humanity's Last Exam (HLE)*, *AZR Learnability*, *DyVal*, *AutoEvol* | 每道过审题必须接受**强裸 LLM（零数值工具 / 单轮直答）**实测过滤；只要裸 LLM 能答对，即触发 **6 大物理增难杠杆**循环升级并重算证人解 $y^*$，直至压入目标高难/前沿档位 |

---

## 2. 六大“把题造到足够难、让裸 LLM 必败”的物理增难杠杆

管线严禁通过“文字绕口令”或“藏匿信息”来人为刁难，**所有难度必须 100% 来自真实超材料物理与工程复杂性**：

1. **杠杆 1 · 逆向贴边切题（Backward Pareto Frontier Carving）**：
   - 造题端运行多起点数值优化器（DE / CMA-ES / 伴随梯度）找到真实物理帕累托前沿解 $y^*$（性能 $J^*$），然后设定题目目标为 $J_{\text{target}} = J^* - \delta_{\text{margin}}$（保留严格大于数值误差的合法可行域，但把所有手工估算、均质初值、简单启发式全部挡在门外）。
2. **杠杆 2 · 多物理机制强耦合冲突（Multi-Mechanism Orthogonal Coupling）**：
   - 强制同时满足 2–4 个相互掣肘的超材料指标（如：弹性波宽带隙 + 低质量密度 + 高静态等效刚度；光学结构色高色域 + 高太阳反射 + 高红外热发射 + 强微波屏蔽；声学低频吸声 + 通风透气率；负泊松比 + 大应变抗失稳 + 疲劳应力上限）。裸 LLM 无法靠单公式心算平衡强非线性耦合。
3. **杠杆 3 · 制造公差极小极大鲁棒（Worst-Case Min-Max Perturbation）**：
   - 要求结构不仅在标称参数下达标，还必须在 $\pm 5\%\text{--}10\%$ 几何侵蚀/膜厚漂移、材料损耗波动、或斜入射/偏心载荷的**最坏组合角点**下全部达标。直接击穿高 Q 值单点尖峰作弊解。
4. **杠杆 4 · 低保真近似失效区（Multi-Fidelity / Dispersive Reality Gap）**：
   - 有意将物理工作区推入经典解析简化（1D Euler-Bernoulli 梁、准静态均匀化、有效介质近似 EMT、无色散理想金属）必然产生严重误差的区间（如高细长比非线性屈曲、亚波长近衍射极限耦合、频变色散损耗、有限阵列边界效应），要求真正基于精确耦合方程求解。
5. **杠杆 5 · 高维离散-连续混合约束（Discrete Material Catalog + Topology Bounds）**：
   - 叠加真实实验室/工业约束：有限真实材料库（带实测色散/模量表）、层数/胞元拓扑上限、最小可加工特征尺寸与长宽比约束，使问题变为非凸混合整数非线性规划（MINLP），裸 LLM 几乎不可能直接猜中可行最优解。
6. **杠杆 6 · 去教材标签与反背题变体（De-Clichéd Parameterization）**：
   - 借鉴 *PHYSGYM* / *DiscoverPhysics*，在保持物理定律完全真实的条件下，采用非常规目标波段/频段、非对称载荷比、或无提示性中立参数命名，杜绝裸 LLM 靠检索预训练论文记忆直接复现参数。

---

## 3. 端到端管线架构（Open-World Scalable Factory）

```text
┌──────────────────────────┐    ┌─────────────────────────────────────────┐
│ 1. 开放文献与物理原语挖掘 │───►│ 2. 跨概念组合 + 逆向三件套合成            │
│  · 电磁/光子/热辐射超表面 │    │  (a) 中立物理题干 Spec x（零 Agent 术语）  │
│  · 声学/弹性波带隙超材料  │    │  (b) 自包含可执行验证器 verify.py          │
│  · 力学屈曲/负泊松比/折纸 │    │  (c) 数值优化产出的存在性证人解 y*         │
│  · 多物理耦合与工艺约束库 │    └────────────────────┬────────────────────┘
└──────────────────────────┘                         ▼
                                ┌─────────────────────────────────────────┐
                                │ 3. 验证器五门物理完整性自审（零 LLM）    │
                                │  G1 AST/沙箱安全  G2 守恒/极限 self_test│
                                │  G3 证人解 y* 必过 G4 平凡/随机解必败    │
                                │  G5 y* 邻域平滑非数值毛刺               │
                                └────────────────────┬────────────────────┘
                                                     ▼ (过审)
                                ┌─────────────────────────────────────────┐
                                │ 4. 裸 LLM 对抗试探 + 迭代升难循环       │
                                │  · 跑强裸 LLM（零数值工具，k 次采样）    │
                                │  · 若裸 LLM 通过率过高 → 自动加难并重算  │
                                │    y*（最多 R 轮升级）                  │
                                └────────────────────┬────────────────────┘
                                                     ▼
                                ┌─────────────────────────────────────────┐
                                │ 5. 客观难度梯度定档 & 公开 Bench 导出   │
                                │  · 严格按裸 LLM 通过率 + 随机可行密度    │
                                │    + 经典优化缺口划分 T1 / T2 / T3 / T4  │
                                │  · 导出 method-neutral JSON / Markdown  │
                                └─────────────────────────────────────────┘
```

---

## 4. 三件套任务包与五门自审契约（Schemas & Gates）

### 4.1 标准任务包结构（Method-Neutral `OpenWorldTask`）

每道入库题目均为**自包含、零 Metron 专有术语、可被任何外部 Agent / LLM / 数值优化器独立评测**的标准包：

```python
@dataclass(frozen=True)
class OpenWorldTask:
    task_id: str
    title: str
    subdomain: str                  # e.g. photonic_metasurface | acoustic_phononic | mechanical_architected | thermal_radiative | multiphysics_coupled
    concept_tags: tuple[str, ...]   # 组合使用的物理机理原语标签
    literature_anchors: tuple[str, ...]  # 启发来源论文/物理原理（不泄露答案）
    problem_statement: str          # 100% 纯物理与工程中立题干（零 Agent/Metron 术语）
    candidate_schema: dict[str, Any]# 候选解 JSON schema 与物理单位说明
    verifier_source: str            # 自包含 Python verify.py：必须实现 verify(candidate) 与 self_test()
    witness_solution: dict[str, Any]# 存在性证人解 y*（仅存放于独立 sealed_witness 文件，评测集默认剥离防泄露！）
    witness_report: dict[str, Any]  # verify(y*) 的确定性指标与安全裕度
    audit_report: VerifierAuditReport
    difficulty_profile: ObjectiveDifficultyProfile
    tier: Literal["T1_FOUNDATION", "T2_INTERMEDIATE", "T3_HARD", "T4_FRONTIER"]
    task_digest: str
```

> **严格防泄露原则**：公开发布的 Benchmark JSON **仅包含题干 + `candidate_schema` + `verify.py` 接口（或只读验证端点）**；`witness_solution` 单独存储在 `sealed_witnesses.json`，用于学术复现审计与可解性公证，严禁暴露给被测系统。

### 4.2 `verify.py` 必须满足的五门硬审（`VerifierAuditGate`）

任何 LLM 或模板生成的 `verify.py` 在被接纳前，必须在隔离沙箱内通过全部 5 门检验：

| 门控 | 名称 | 确定性检查逻辑 | 拦住什么垃圾题？ |
|---|---|---|---|
| **G1** | **Sandbox & AST Safety** | 静态 AST 检查：禁止 `os/subprocess/socket/urllib/open` 写盘与网络调用，仅允许纯数学科学计算库（`math`, `numpy`, `scipy` 等）；限定单次运行超时 | 拦住恶意代码、依赖外部文件或死循环的验证器 |
| **G2** | **Physics Self-Test (`self_test()`)** | 执行 `verify.py` 内置 `self_test()`：强制验证至少 1 条解析物理守恒/对称/极限不变量（如能量守恒 $R+T+A=1$、刚度矩阵正定、Bragg 条件/Euler 屈曲解析解） | 拦住物理方程写错、符号反号、单位错乱的假验证器 |
| **G3** | **Witness Solvability** | 执行 `verify(witness_solution)` 必须返回 `passed=True`、有限主指标、且所有硬约束残差严格留有正裕度（`min_margin >= 0`） | **100% 杜绝无解烂题！** |
| **G4** | **Null / Random Rejection** | 构造平凡初值（全均值/下界/上界）与 $N_{\text{rand}}$（默认 32–64）个域内均匀随机候选：平凡解必须 `0%` 通过，随机可行密度必须低于目标上限（高难档 `< 5%`、前沿档 `0%`） | 拦住“怎么写都能过”的水题与宽松约束 |
| **G5** | **Neighborhood Smoothness** | 对 `witness_solution` 的连续参数施加微小扰动（$\pm 0.5\%$）执行复测：不得出现 `NaN/Inf` 或指标剧烈奇异跳变 | 拦住只靠浮点数值毛刺侥幸通过的伪证人解 |

---

## 5. 客观难度梯度定档协议（彻底去主观贴标签）

> **生产级精简原则（2026-11-29 修订定型）**：
> 1. **金标锚点直接复用预注入的人类科学家题与顶刊论文题**（保证物理真实性与科研价值），但因为原始论文题对当代强模型已偏简单，管线专门通过**“升保真（如 1D→RCWA / 4×4 P–SV / 非线性分岔）+ 跨论文机理融合 + 强证人 93–97% 真前沿切题”**把金标种子推升至本质难题区（不靠硬堆 60 维凑复杂度）。
> 2. **零多厂商冗余**：审计只需 **`G1–G5` 确定性五门物理硬审 + `codex`（`gpt-6.2-sol`）自身代码/逻辑自审**，无需跨模型家族红队。
> 3. **过滤门与主实验基线合一**：直接以 **`gpt-6.2-sol (high)` 黑盒限额 10 次** 的实测表现作为统一难度标尺（Tier 1 禁代码裸模型 vs Tier 2 带 Python 标准 Coding Agent），既完成客观分档，又天然沉淀主实验基线数据。

每道通过五门自审的题目，使用**完全中立的客观指标**自动计算 `ObjectiveDifficultyProfile` 并定档：

1. **裸 LLM 实测通过率 `bare_llm_pass_at_k`**（如 `k = 4` 次零工具单轮推理，覆盖至少 1–2 个前沿基座模型）；
2. **随机可行密度 `random_pass_rate`**（$N = 64$ 域内随机采样，衡量可行域在搜索空间中的针眼程度）；
3. **简单无梯度基线缺口 `simple_opt_gap`**（固定极小预算随机局部搜索相对目标的相对缺口）；
4. **最坏扰动衰减 `perturbation_drop_rel`**（制造公差下性能衰减幅度）。

| 难度档位 | 客观定档判据（Method-Neutral） | 典型物理特征 |
|---|---|---|
| **`T1_FOUNDATION`（基础档）** | 裸 LLM `pass@4` $\in [0.50, 0.85)$，随机通过率 $< 0.20$ | 单物理机制 + 常规工程约束，测基础物理建模 |
| **`T2_INTERMEDIATE`（进阶档）** | 裸 LLM `pass@4` $\in [0.15, 0.50)$，随机通过率 $< 0.05$ | 2–3 目标帕累托张力 + 真实材料/尺寸边界 |
| **`T3_HARD`（高难档）** | 裸 LLM `pass@4` $\in (0, 0.15)$，随机通过率 $\approx 0$，但带数值迭代工具可解 | 强多物理耦合 + 制造公差极小极大鲁棒 + MINLP |
| **`T4_FRONTIER`（前沿天花板档）** | **裸 LLM `pass@4 == 0.0`**，简单局部搜索失败，但独立存在性证人解 $y^*$ 经 `verify.py` 100% 验证通过 | 逼近物理帕累托前沿 + 复杂色散/非线性/耦合波机制 + 严格工艺鲁棒 |

> **自动升难闭环（Hardness Escalator）**：若目标生成 `T3_HARD` 或 `T4_FRONTIER` 难题，但当前草稿被裸 LLM 测出 `pass@4 > 0.15`（或随机采样轻易过关），管线自动调用 **逆向升难算子**（按 `y*` 边界收紧目标 50% 剩余裕度 / 增加互斥物理副目标 / 提升工艺公差扰动幅度 / 增加跨机制耦合层），重算并重审新证人解 $y^*_{\text{next}}$，最多迭代 $R = 3$ 轮直至压进目标高难档位！

---

## 6. 与 Metron v2 主线双演化系统的接口对齐

- **完全中立、零耦合**：`src/metron/generator/open_world/` 导出的任何 `OpenWorldTask` 只依赖标准 Python/NumPy/SciPy，不导入 `metron.actor` 或 `metron.verifier`，确保可作为**独立公开超材料 Benchmark** 公平评测任意外部模型与 5 类 Baseline（`Memory / Skill / Tool / Decomp / Orchestrate`）。
- **无缝接入 Metron v2 主线**：通过轻量适配器将 `OpenWorldTask.verify(candidate)` 包装为 `CandidateRecord`，即可直接送入 `HybridVerifier`（叠加人类科学家的稀疏品味反馈）与 `DualEvolutionLoop` 进行主线双演化实验；同时，旧版基于 6 个 `DomainPack` 的 `src/metron/generator/{mutators,quality_gate,pipeline}.py` 继续保留作为确定性内置物理回归生成路径。

---

## 7. 并行推进路线（Step A 实施清单）

1. **并行线 1（构建 `src/metron/generator/open_world/` 引擎）**：
   - 实现开放超材料物理概念库 + 跨子领域合成器（涵盖声学/弹性波带隙、光学/热辐射超表面、负泊松比/手性力学超材料、多物理耦合，且支持任意外部文献概念 JSON 扩展）；
   - 实现 **五门物理验证器自审引擎（`verifier_audit.py`）**；
   - 实现 **逆向证人优先造题器 + 迭代增难闭环（`backward_synth.py`）**；
   - 实现 **可插拔裸 LLM 对抗探针（`bare_llm_probe.py`，支持真实 `codex` CLI 零工具直答模式）与 `T1–T4` 客观定档导出器**；
   - 配套完整单元与集成测试（`tests/test_open_world_generator.py`）。
2. **并行线 2（真实前沿文献概念挖掘 + 实测造出一批裸 LLM 挂掉的硬题）**：
   - 通过实时文献检索提炼一批 2024–2026 超材料顶刊前沿物理机理与工艺边界，写入开放概念库 `runs/open_world_metamaterial_bench/frontier_concepts.json`；
   - 接入真实外部裸 LLM 探针，实跑生成第一批通过五门自审、**裸 LLM `pass@k` 极低/为 `0%`、但证人解 `100%` 验证通过**的超材料高难梯度题库！
