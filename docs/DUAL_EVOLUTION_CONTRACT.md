# Metron v2 设计契约：双信号耦合演化框架（Dual-Evolution RSI Contract）

> **Status**: Draft v1.0 · 2026-11-29 · **模型无关（Model-Agnostic）三产物在线演化架构 + 模型反哺副线（Side Bonus）**
> **交互式 Figure 1 架构图**：[metron_v2_architecture.html](metron_v2_architecture.html)（静态版：[Metron-v2-双演化架构.png](Metron-v2-双演化架构.png)）
>
> **核心定位（One-Sentence Thesis）**：现有 Self-Evolving Agent（`Memory / Skill / Tool / Decomp / Orchestrate`）全都是在**静态裁判 $V_0$** 下做单边 `Actor` 演化；本架构提出**双信号耦合演化范式**——由稀疏**人类科学家反馈**驱动 **`Verifier` 进化（$V_0 \to V_t$，逐步 mimic 人类并取代昂贵精确求解器 `求` 与重复人工）**，再由进化后的结构化 **`Verifier`** 驱动 **`Actor` 与其 Harness 进化（$A_0 \to A_t$）**；配合持续供题的 **`Generator` 自动出题管线**，三者自然闭合形成真正可审计、可消融、不漂移的科学 RSI 闭环。

---

## 1. 三层逻辑与三大实体产物（不做虚胖的第三层）

本架构在概念上分为三个递进逻辑层，但在工程上**严格收敛为 3 个边界清晰的实体产物**（Layer 3 不是独立巨石模块，而是前两层产物就位后自然运行的闭环操作）：

```text
  [Layer 1: Data 前沿输入]                    [Layer 2: Agent 在线双演化（模型无关）]           [Layer 3: 自然涌现 RSI]
┌──────────────────────────────┐            ┌────────────────────────────────────────┐
│ Human (种子任务 & 稀疏反馈)    │───信号1───►│ 产物 3: Verifier (V_0 -> V_t)          │
│                              │            │  · T1 物理保真与可信包络 (Phys)          │
├──────────────────────────────┤  前沿缺口Δ  │  · T2 可执行人类直觉谓词 (Taste-Exec)   │───┐
│ 产物 1: Generator (AI-G)     │───────────►│  · T3 校准偏好/权衡打分 (Pref)          │   │
│  自动出题难倒当前系统         │            └──────────────────┬─────────────────────┘   │ 信号 2
└──────────────┬───────────────┘                               │ 取代（带包络）            │ (T1/T2/T3
               │                                               ▼                         │  结构化诊断)
        昂贵精确求解 / 人工 `求` ◄──────────────────── 仅在包络外/分歧点触发                │
               ▲                                                                         ▼
               │                            ┌────────────────────────────────────────┐   │
               │                            │ 产物 2: Actor (A_0 -> A_t, Harness)    │◄──┘
               │                            │  · Exec-Tools  (认证物理算子/求解器)    │
               │                            │  · Exec-Policy (约束感知搜索与编排代码) │
               │                            │  · Thin-Mem    (极薄高阶策略索引)       │
               │                            └──────────────────┬─────────────────────┘
               │                                               │
               └───────── 更强 Actor 攻破旧前沿 & 暴露新盲区 ────┴──► 驱动下一轮出题 & 副产物导出
```

### 1.1 三大最终产物（Core Deliverables）

| 产物 | 名称 | 核心职责 | 对外独立价值 |
|---|---|---|---|
| **产物 1** | **`Generator`（自动出题管线 / `AI-G`）** | 围绕当前 `Actor` 能力边界与 `Verifier` 盲区，按物理保真陷阱、人类工艺约束收紧、尺度外推、反捷径 4 类算子持续生成可解且非平凡的新科学任务 | 沉淀为可公开发布的 **Benchmark #1（Frontier Scientific Discovery Bench）**；作为数据供题基础设施，**不做独立消融** |
| **产物 2** | **`Actor`（解题系统与可演化 Harness）** | 面对任务流执行物理建模、工具调用与设计优化，并基于 `Verifier` 的分层诊断信号演化自身 Harness（`Exec-Tools / Exec-Policy / Thin-Mem`） | 可审计的**输入数据前后 Harness 结构变化 Diff** 与超越 5 类现有 Baseline 的科学解题能力 |
| **产物 3** | **`Verifier`（蒸馏人类感觉的评判系统）** | 吸收稀疏人类科学家 feedback 与精确物理 `求` 残差，持续演化为**能 mimic 人类判断且物理完备的混合验证器**，判断 `Actor` 解得好不好 | ① 逐步**取代**重复人工审稿与昂贵 `求`；② 导出 **Benchmark #2（Model Scientific Judgment Bench）** 与 **DPO/SDPO/RLVR 蒸馏包**（并行 Side Bonus，反哺基础模型） |

---

## 2. 核心设计一：Human $\to$ Verifier 进化机制（$V_0 \to V_t$）

> **设计目标**：让人类 feedback 的唯一职责是**训练/演化 `Verifier`，使其越来越能 mimic 人类科学家判断，且物理更完备**——彻底杜绝“往 LLM-as-a-Judge 的 prompt 里追加自然语言批注”带来的高方差、漂移与 Reward Hacking。

### 2.1 三层可编译混合验证器（3-Tier Compilable Hybrid Verifier）

每个版本快照 $V_t$ 由 3 个强类型、可独立审计与剥离的子模块组成：

$$V_t(x, y) = \big(V_t^{\text{phys}}(x, y),\;\; V_t^{\text{taste}}(x, y),\;\; V_t^{\text{pref}}(x, y)\big)$$

| 层级 | 名称 | 形式化载体 | 进化信号来源 | 为什么不能用纯 Prompt Judge 替代？ |
|---|---|---|---|---|
| **T1** | **`PhysicsEnvelopeVerifier`（物理保真与包络）** | Zone C 精确/多保真核 + 代理可信域包络 $\mathcal{D}_t$ + `CORE_F04/F05/F06` 残差预测器 | 高保真精确 `求` 抽检残差 + 人类对物理近似失真的质疑 | 硬数值与物理守恒定律必须确定性检验；包络外强制回退至精确 `求`，保证“取代 `求`”零幻觉坍塌 |
| **T2** | **`TastePredicateLibrary`（可执行人类品味谓词库）** | 声明式约束（复用 `spec.constraints`）+ 确定性 Python 工艺/材料/结构品味检查函数 | 人类稀疏自然语言批注（如“层数太多加工难”“材料需实验室易得”“公差不可过窄”）经 **Distill-to-Code 编译器** 转化 | 一经编译成代码即 **100% 确定性、零方差、零 LLM 推理成本、跨模型不退化**，且可直接注入 Actor 可行域 |
| **T3** | **`CalibratedPreferenceModel`（校准权衡打分器）** | 基于结构化物理与工艺特征向量的轻量偏好排序模型（Bradley-Terry / 校准权重 + 极简辅助 Rubric） | 无法硬编码成二值规则的人类成对偏好（如“A 指标略低但简洁稳健，优于 B”） | 在硬门槛都通过后做连续多目标审美权衡，具备可解释权重与定量一致率 |

### 2.2 Verifier 进化算子（Distill-Verify-Compile Loop）

给定一批新的稀疏人类反馈 $\Delta \mathcal{H}_t$ 与高保真 `求` 残差 $\Delta \mathcal{R}_t$：

1. **因子归类（Feedback Factorizer）**：
   - 识别每条人类反馈属于：① **可编译硬品味**（$\to$ T2 新增/收紧可执行谓词）；② **物理建模失真**（$\to$ T1 触发定向 `求` 采样并更新残差/包络）；③ **连续权衡偏好**（$\to$ T3 更新成对排序参数）。
2. **可执行编译与单测（Compile & Sandbox Check）**：
   - T2 新增谓词必须通过语法、纯函数确定性、边界单测校验；严禁引入依赖外部网络的黑盒逻辑。
3. **Verifier 防退化一致性棘轮（Verifier Consistency Ratchet）**：
   - 将候选 $V_{t+1}$ 回放至**全部历史已确认人类反馈集 $\mathcal{H}_{1:t}$**；
   - **采纳硬门**：
     - 在新增人类反馈 $\Delta \mathcal{H}_t$ 上一致率严格上升；
     - 在历史已对齐人类共识 $\mathcal{H}_{1:t-1}$ 上回退不超过设定容忍阈值（默认 **0 回退**，严禁学新忘旧）；
     - 不破坏任何 T1 精确物理不变量。
4. **结构化证书输出（Factorized Verdict Certificate）**：
   - `Verifier` 绝不向 `Actor` 返回黑盒 0/1 分数，而是返回携带精确归因的 `VerifierCertificate`（详见第 4 节接口契约），为 `Actor` 进化提供低熵梯度级指导信号。

---

## 3. 核心设计二：Verifier $\to$ Actor 进化机制（$A_0 \to A_t$）

> **设计目标**：围绕 **`Verifier` 输出的 T1/T2/T3 结构化诊断信号**，实现比现有 5 类 Self-Evolving Baseline（`Memory / Skill / Tool / Decomp / Orchestrate`）更强、更可归因、且**能平稳应对非平稳 `Verifier`（$V_t \to V_{t+1}$）**的在线演化。

### 3.1 彻底瘦身的 Actor Harness 三载体（告别 8 轴 Context 泥潭）

`ActorHarness` 严格收敛为 **3 个正交、边界零重叠的组件**（每次变更均精确入账并可独立剥离消融）：

| 组件 | 职责与运行期绑定方式 | 严禁越界的内容 |
|---|---|---|
| **`Exec-Tools`（认证物理算子库）** | 经 $V_t^{\text{phys}}$ 检定的数值求解器、伴随梯度、多保真残差修正器；**运行时通过工具注册表硬挂载调用** | 严禁未过检定/无包络脚本入库；严禁靠长文本祈祷 LLM 手动 import |
| **`Exec-Policy`（约束感知搜索与编排策略）** | 可执行优化算法、可行域投影/剪枝器、多阶段任务拆解与预算分配代码；**运行时直接执行** | 严禁把硬约束只写成自然语言提醒 |
| **`Thin-Mem`（极薄策略索引记忆）** | 严格硬封顶（如 $\le 1200$ 字符）的高阶领域启发式与失败路由摘要 | 严禁存放数值公式、重复教训与完整历史日志（可代码化内容必须下沉至 `Exec-Tools/Policy`） |

### 3.2 三大核心进化机制

1. **信号路由精确进化（Signal-Routed Factorized Evolution）**：
   - **`V_t` 返回 T1 失败（物理失真 / `CORE_F04` / `CORE_F06`）** $\longrightarrow$ 路由至 **`Exec-Tools`**：锻造或升级带包络的数值算子 / 多保真残差修正器；
   - **`V_t` 返回 T2 失败（人类品味 / 可加工性 / 材料约束违背）** $\longrightarrow$ 路由至 **`Exec-Policy`（可行域编译）**：直接将 $V_t^{\text{taste}}$ 约束编译进 Actor 的参数化边界、候选过滤器与优化投影算子，从搜索源头杜绝人类厌恶的废解；
   - **`V_t` 返回 T3 排序落后或搜索停滞** $\longrightarrow$ 路由至 **`Exec-Policy`（搜索与分解策略）**（仅在确实无法代码化时允许极小幅度更新 `Thin-Mem`）。
2. **非平稳 Verifier 下的资产自动重检定（Capital Re-Certification on $V_t \to V_{t+1}$）**：
   - **这是相对所有静态-Verifier Baseline 的核心创新机制**：当 $V_t$ 吸收新人类反馈升级为 $V_{t+1}$ 时，触发全量资产审计：
     - 底层物理算子（`Exec-Tools` 中与品味正交的物理引擎）自动校验通过并**无损继承**；
     - 依赖旧标准 $V_t$、在新标准 $V_{t+1}$ 下产出高违约率设计的旧搜索策略或旧 `Thin-Mem` 条目，自动标记 **`STALE_UNDER_Vt+1`** 并触发定向重构或淘汰，彻底防止“旧标准经验投毒”。
3. **同标准零遗忘选代门（Aligned Regression Ratchet）**：
   - 任何单因子候选演化 $A_t \to A_{t+1}$ 必须通过：① 确定性编译与沙箱单测前置门（0 LLM 成本）；② 在**同一版当前 $V_t$** 下新题严格提升且历史锚点零遗忘（`FGT == 0`）；③ 全额诚实成本记账（含工具锻造、标定与元演化开销）。

---

## 4. 模块重命名与代码库重构映射（v0.7.2 $\to$ v2 架构）

为了让代码结构与论文叙事 **1:1 严格对齐**，建议执行清晰、自解释的模块命名方案（保留底层精确物理求解与计量核资产，避免推倒重来）：

### 4.1 架构与项目命名候选（供决策）
- **保留主项目名 `metron`（推荐）**，论文副标题/范式名可选：
  - **方案 A（最直白学术）**：*Metron: Co-Evolving Human-Distilled Verifiers and Executable Actors for Scientific Discovery*
  - **方案 B（强调双信号闭环）**：*Dual-Evolution Scientific Agents: Distilling Human Taste into Executable Verifiers to Drive Actor RSI*
  - **方案 C（强调超越静态裁判）**：*Beyond Static Evaluators: Coupled Verifier-Actor Evolution with Human-Grounded Metrology*

### 4.2 代码模块精确重命名映射表

| 新模块路径（v2 清晰语义） | 对应产物 / 角色 | 从 v0.7.2 继承与重构来源 | 核心变更说明 |
|---|---|---|---|
| `src/metron/metrology/` *(或保留 `core/` 并提供兼容别名)* | **底层物理 `求` 与计量基座** | `src/metron/core/` (`harness.py`, `journal.py`, `types.py`, `tool_library.py`, `spi.py`) | 保持 Zone C 不可变性、`CORE_F01..F06`、声明式 `spec.constraints` 与 6 大物理 `domains/` 零破坏复用 |
| `src/metron/domains/` | **精确物理求解器 `求`（6 域）** | 保持原位不变 | 力学（5 域 + 3D CalculiX FEM）与光子-光热-EMC（TMM + 3D RCWA） |
| **`src/metron/generator/`** *(新建)* | **产物 1：`Generator`（自动出题管线 / `AI-G`）** | 复用 `spec.constraints` 与 `domains/` 规格构造器 | 新增 `mutators.py`（4 类科学家挑刺算子）、`quality_gate.py`（可解性/非平凡性过滤）、`benchmark_export.py`（Benchmark #1 导出） |
| **`src/metron/verifier/`** *(新建)* | **产物 3：`Verifier`（人类反馈蒸馏评判系统）** | 吸收 `core/scientist.py` + `outer/multifidelity.py` 残差闭环 | 新增 `schema.py`（`HumanFeedback` / `VerifierCertificate`）、`hybrid.py`（T1/T2/T3 三层验证器）、`evolver.py`（Distill-to-Code + Consistency Ratchet）、`human_eval.py`（盲测 Mimic-Human 一致率）、`model_export.py`（Side Bonus：Model Bench #2 & DPO/SDPO/RLVR 导出） |
| **`src/metron/actor/`** *(由 `outer/` 瘦身重构)* | **产物 2：`Actor`（信号路由解题与 Harness 演化）** | 从 `src/metron/outer/` (`bundle.py`, `diagnose.py`, `engine.py`, `llm_driver.py`, `archive.py`) 瘦身重构 | **砍掉冗余的 8 轴 Context 叙事**，收敛为 `harness.py`（`ExecTools / ExecPolicy / ThinMem`）、`router.py`（T1/T2/T3 信号路由）、`recertify.py`（$V_t \to V_{t+1}$ 资产重检定）、`diff_audit.py`（Data 输入前后结构 Diff 与剥离消融报告） |
| **`src/metron/baselines/`** *(新建)* | **5 类学界标准 Self-Evolving Baseline** | 统一复用 `actor/driver.py` 与同一预算账本 | 在同一接口下洁净实现 `memory_baseline.py`、`skill_baseline.py`、`tool_baseline.py`、`decomp_baseline.py`、`orchestrate_baseline.py` |
| **`src/metron/loop/`** *(新建，轻量化 $\le 250$ 行)* | **Layer 3 自然涌现 RSI 调度器** | 薄胶水编排层 | 串联 `Generator -> Actor -> Verifier (+ sparse Human) -> Actor/Verifier Update`，记录全链路可审计时间线 |

> **向后兼容原则**：重构期间对现有 `metron.core` / `metron.outer` 保留平滑过渡或分阶段迁移，确保现有 155 个测试持续绿灯，不破坏已有 `v0.7.2` 证据资产。

---

## 5. 核心接口与数据结构契约（Interface Schemas）

### 5.1 人类反馈输入契约（Human $\to$ Verifier）

```python
@dataclass(frozen=True)
class HumanFeedback:
    feedback_id: str
    round_index: int
    domain_id: str
    kind: Literal["critique", "pairwise", "verdict"]
    # 针对哪个或哪对候选设计发表判断
    candidate_ids: tuple[str, ...]
    preferred_candidate_id: str | None          # pairwise 场景
    human_approved: bool | None                 # verdict 场景
    rationale: str                              # 人类科学家自然语言感觉/理由
    suggested_axes: tuple[str, ...] = ()        # 可选标签：manufacturability / material / physics_fidelity / elegance
    is_held_out_eval: bool = False              # True 时严格隔离进盲测集，永不参与 Verifier 进化
```

### 5.2 Verifier 分层诊断证书契约（Verifier $\to$ Actor）

```python
@dataclass(frozen=True)
class VerifierCertificate:
    verifier_version: str                       # 内容寻址版本 V_t
    task_id: str
    candidate_id: str
    verdict: Literal["ADMITTED", "REJECTED_T1_PHYSICS", "REJECTED_T2_TASTE", "REJECTED_T3_PREF", "ESCALATE_TO_ORACLE"]
    # T1: 物理保真与包络诊断
    t1_oracle_replaced: bool                    # 是否由代理/快速验证安全取代昂贵 `求`
    t1_physics_faults: tuple[dict[str, Any], ...]  # CORE_F01..F06 与残差幅度
    # T2: 可执行人类品味谓词诊断
    t2_failed_predicates: tuple[dict[str, Any], ...]  # {predicate_id, observed, limit, margin, source_feedback_id}
    # T3: 校准权衡评分
    t3_preference_score: float
    t3_tradeoff_summary: str
    # 路由推荐（确定性产出，非黑盒）
    recommended_actor_target: Literal["exec_tools", "exec_policy_feasible", "exec_policy_search", "thin_mem", "none"]
```

### 5.3 Actor Harness 快照与白盒结构 Diff 契约

```python
@dataclass(frozen=True)
class ActorHarnessSnapshot:
    harness_id: str                             # 内容寻址版本 A_t
    aligned_verifier_version: str               # 当前对齐检定的 V_t
    exec_tools: dict[str, ToolCertRecord]       # 运行时硬挂载的认证物理算子
    exec_policy: dict[str, PolicyModuleRecord]  # 可行域约束器 / 搜索与分解策略代码
    thin_mem: tuple[MemoryPrior, ...]           # 硬封顶极薄先验

@dataclass(frozen=True)
class HarnessDiffReport:
    before_harness_id: str                      # H_0（Data 输入前）
    after_harness_id: str                       # H_T（Data 输入后）
    added_tools: tuple[str, ...]
    upgraded_tools: tuple[str, ...]
    recertified_or_retired_assets: tuple[dict[str, str], ...]  # 因 V_t 演化触发的重检定/淘汰清单
    added_or_modified_policies: tuple[str, ...]
    thin_mem_char_delta: int
```

---

## 6. 实验评测与消融协议（紧扣论文核心观测）

> **明确原则**：**不对 `Generator (AI-G)` 做消融**——`Generator` 作为统一的前沿题流基础设施，保证所有对比系统接受完全相同的题目流、相同总预算与相同盲审评测标准。

### 6.1 核心实验 1：对比 5 类现有 Self-Evolving Baselines（主表）

在**同一 `Generator` 题流**（力学 + 电磁光子双域）与**严格留出的盲审评测集（精确物理 `求` + 真实人类科学家盲审打分）**下对比：

| 系统 | Actor 演化机制 | Verifier 演化机制 | 核心验证目标 |
|---|---|---|---|
| `B0: Cold-Start` | 无（$A_0$） | 静态 $V_0$ | 零演化能力地板 |
| `B1: Memory-Evolving` | Episodic/Semantic 文本记忆（Reflexion/ExpeL 范式） | 静态 $V_0$ | 检验纯记忆演化的遗忘、幻觉与天花板 |
| `B2: Skill-Evolving` | 任务工作流/代码技能缓存（Voyager/AWM 范式） | 静态 $V_0$ | 检验 Verifier 演进时旧 Skill 过时失效 |
| `B3: Tool-Evolving` | 无计量自造工具（CREATOR/ToolMaker 范式） | 静态 $V_0$ | 检验 Surrogate Mirage（高假通过率、低真物理通过率） |
| `B4: Decomp-Evolving` | 任务自动拆解策略演化 | 静态 $V_0$ | 检验纯分解壳子脱离物理与品味信号的局限 |
| `B5: Orchestrate-Evolving` | 多角色工作流图演化（ADAS/AFlow 范式） | 静态 $V_0$ | 检验编排壳子在错误/不完备静态裁判下的过拟合 |
| `Abl-V0: Ours-Actor + Static V0` | 我们的信号路由 Actor（$A_t$） | 静态 $V_0$（关闭人类反馈蒸馏） | 隔离 **`Verifier` 进化**的净贡献 |
| `Abl-PromptV: Ours-Actor + Prompt-Judge Vt` | 我们的信号路由 Actor（$A_t$） | 纯 Prompt 拼接人类反馈的 LLM Judge | 隔离 **3-Tier 可编译 Verifier** 相对 Prompt Judge 的净贡献 |
| **`Ours (Full Dual-Evolution)`** | **信号路由 + 资产重检定 Actor（$A_t$）** | **3-Tier 可编译人类蒸馏 Verifier（$V_t$）** | **完整双信号闭环** |

### 6.2 核心实验 2：Data 输入前后的白盒变化与成分剥离消融

1. **Actor & Harness 白盒变化（回答“输入 Data 前后 Actor 和 Harness 到底变了什么？”）**：
   - 完整列出 `HarnessDiffReport`（新增/升级/重检定/淘汰的具体算子与策略）；
   - **成分剥离消融**：在留出测试题上分别测试 $H_0$、仅保留 `Thin-Mem`、仅保留 `Exec-Tools`、仅保留 `Exec-Policy`、关闭 `Capital Re-Certification`、完整 $H_T$。
2. **Verifier 演化白盒变化（回答“Verifier 到底变了什么？有没有学会 Mimic 人类并更完善？”）**：
   - 展示 $V_0 \to V_1 \to \dots \to V_T$ 每轮从人类反馈蒸馏出的 T2 可执行谓词清单、T1 多保真包络扩展与 T3 权重变化；
   - **留出盲测人类评判集指标**：Pairwise Agreement（成对一致率）、Human-Rejection Recall（人类一票否决拦截率）、False-Rejection Rate（误杀率）、以及**安全取代精确 `求` 与重复人工的比例**；
   - **闭环反哺因果检验**：固定同一 Actor 架构，对比由 $V_0$ 指导进化出的 $A(V_0)$ 与由 $V_T$ 指导进化出的 $A(V_T)$ 在**盲审人类科学家 + 精确 `求`** 下的最终胜率。

### 6.3 并行 Side Bonus：反向作用于基础模型（另一套 Bench + 蒸馏收益）

由 `Verifier` ($V_T$) 与闭环轨迹自动导出两类模型级产物：
1. **Model-Level Judgment Bench（Benchmark #2）**：汇集“低保真高分但被人类/物理 Verifier 否决的伪优解 vs 认证通过解”，评测主流大模型（闭源 + 开源）的**科学直觉对齐度与代理幻觉识破率**；
2. **Model Distillation Pack（DPO / SDPO / RLVR）**：将对比样本与可插拔 `Verifier` 奖励函数用于开源基座微调，验证“从人 $\to$ Verifier $\to$ 基础模型权重”的二次蒸馏增益。

---

## 7. 实施顺序（最小风险、并行推进）

1. **Phase 1（确认命名与接口骨架）**：敲定最终模块目录名（`generator / actor / verifier / baselines / loop`）并建立核心 dataclass 与协议单测。
2. **Phase 2（双线并行开发核心产物）**：
   - **线 A**：实现 `src/metron/verifier/`（T1/T2/T3 混合验证器 + HumanFeedback 编译 + Consistency Ratchet + Mimic-Human 评测 + Model Bench/DPO 导出）；
   - **线 B**：实现 `src/metron/generator/`（4 类科学家挑刺出题算子 + 可解性/非平凡性过滤门 + Benchmark #1 导出）。
3. **Phase 3（重构 `actor/` 与接入 5 类 Baseline）**：把现有 `outer/` 瘦身升级为信号路由 + 资产重检定 `actor/`，补齐 5 类统一接口 Baseline，跑通首轮端到端双演化主实验与白盒 Diff/消融报告。
4. **Phase 4（Side Bonus 并行验证）**：导出 Benchmark #2 与 DPO/RLVR 数据包，在主流模型与开源小模型微调上完成反向赋能验证。
