# 领域无关核心架构与认识论规格（CORE_ARCHITECTURE）

Status: `v0.7.2`（Saturated Architecture + Live-Hardened Zero-Glue Evolve）· 2026-11-28 · **本文件 100% 领域无关**（`src/metron/core/`、`src/metron/mcp/`、`src/metron/outer/` 经 `tests/test_domain_isolation.py` AST 测试强制零领域导入与零领域词元耦合）

---

## 0. 三层统一架构定位（Metron v0.7.1）

Metron 是面向科学发现与长周期持续演化的三层领域无关统一架构，已在 `v0.7.1` 完成内核计量、声明式约束、严格扰动可行性、跨任务工具资本、随机统计准入与零胶水外层演化的完整架构闭合：

| 层级 | 名称与代码归属 | 核心职责与已封口边界 |
|---|---|---|
| **Layer 1** | **Scientific Epistemology & Metrology Kernel**<br>（`src/metron/core/`、`src/metron/mcp/`、`src/metron/domains/`、`src/metron/cli.py`） | 写入点 P1 准入膜；内容寻址不可变账本（`JournalStore`，含统一 Zone C `outer_generations` / `outer_failed_mutations` 溯源表）；只读 `0444` 沙箱子进程池（`ToolWorkerPool`）；Zone C 秘密加盐 Tier 0/1 计量与全谱系 `ToolKind`（`FORWARD_SOLVER` / `DIFFERENTIABLE_SOLVER` / `SURROGATE` Axis-C / `OPTIMIZER` / `COMPILER`）检定；增量 Delta-Envelope 标定（`expand_envelope` / `tool_qualify(..., incremental=True)`）；**Core 原生声明式 `spec.constraints` 校验（`v0.7.1`）**（零改包 Track A `spec_amend`，保持 `zone_c_digest` 不变）；**严格 `CORE_F05` 扰动硬约束传播（`v0.7.1`）**；原生随机计量与统计显著性（`is_stochastic`、`metric_stderr`、`n_replicates`、`z * combined_stderr`）；跨任务共享工具库（`ZoneBToolLibrary`）；沙箱限定 `--candidate-root` + `candidate_path`；带外人类授权闸门（`role="agent"` 严格 18 原语 vs `role="scientist"` 22 原语 / CLI）；以及多保真残差导出（`export_multifidelity_residuals`）。 |
| **Layer 2** | **Two-Substrate General `Outer-Harness`**<br>（`src/metron/outer/`） | 零领域耦合的通用外层演化框架：将持续演化内层框架 $H_k$ 收敛为 **`Code` + `Context` 双基质**（`bundle.py`）；执行两级闸门摊销（廉价确定性 `pre_gate_fn` + `lightweight_episodic`）、瓶颈路由单因子棘轮（`diagnose.py` + `engine.py`）、长周期指标与硬回归预算（`FGT`/`BWT`/`FWT`/`Cumulative CPG`）、计量离线新陈代谢（`metabolism.py`）、**多目标 `ParetoArchive` 前沿档案**（`archive.py`）、**可组合多角色 `solve.py` 编排原语**（`orchestra.py`）、**主动 `CORE_F06` 多保真采集与残差闭环**（`multifidelity.py`），以及 **`v0.7.1` 零胶水外部 CLI 驱动**（`llm_driver.py` 与 `metron evolve` CLI）。同一引擎无缝驱动科学 `DomainPack`（`MetronDomainTaskEnv`）与通用任务流（`GenericStreamTaskEnv`）。 |
| **Layer 3** | **Compounding Scientific Capital & Reality-Driven Discovery** | 通过持久化内容寻址 `ZoneBToolLibrary` 实现跨任务、跨 LLM 底座的可验证能力复利（已实测 `gpt-6.1-sol -> gpt-6.1-terra` 官方 Zone C `ADMITTED` `2.84×`、仅 `12/30` 裁判调用）；通过 `export_multifidelity_residuals` + `ActiveAcquisitionPolicy` + `MultiFidelityResidualDataset` 将高保真分歧（`CORE_F06`）转化为残差修正器演化信号；并通过 `export_sdpo_record` 将 Zone C 精确诊断、残差摘要与 Track B 专家纠偏导出为 Stage-2 `SDPO / OPSD` 特权反馈数据集。 |

> **诚实适用范围声明（Honest Scope Statement）**：
> - **已落地与实证**：Core 层已完成确定性与原生随机计量（`is_stochastic`、多次独立复测 `n_replicates`、无偏 `metric_stderr` 与 `z * combined_stderr` 显著性闸门，已由合成带噪 `DomainPack` 与 6-Stage Continual Scientific Ladder Stage 5 验证）、声明式 `spec.constraints` 与严格 `CORE_F05` 扰动可行性传播；Layer 2 已覆盖 6 个跨物理域科学 `DomainPack`（5 计算力学 + 1 跨学科电磁光子-光热-EMC，均含独立高保真复核）与 `ContinualSkillBench` 通用流，并内置零胶水 `llm_driver.py` / `metron evolve` 驱动。
> - **尚未封口的开放前沿（不提前宣称已解决）**：真实外部大模型驱动 `metron evolve` 的端到端多代自进化实况评测、化学/分子/湿实验自动化闭环、以及 Stage-2 `SDPO / OPSD` 参数微调的 2×2 消融实证。

---

## 1. 固定术语（写入点强制拦截，不靠文档自觉）

- **`completion`**：脚本、仿真或工具调用正常退出。
- **`verification`**：输出通过声明的格式、类型与单测检查。
- **`qualification`**：AI 自造可执行工具通过 Zone C 独立计量检定，取得绑定 `tool_digest`、`validity_envelope`、`ToolKind` 专项检查与实测误差带的合格证。
- **`admission`**：测量记录或设计结论可作为科学决策与下游依赖的合法依据。
  - **铁律**：`completion` ⇏ `verification` ⇏ `qualification` ⇏ `admission`。未获 `qualification` 或超出声明 `validity_envelope` 的自造工具输出，最多处于 `diagnostic` 态，绝不可 `admitted`。
- **`relied_on` vs `used`**：`relied_on` 沿依赖边自动传播 admission 降级/吊销；`used` 仅作启发式输入，不传播 admission。
- **Evidence 来源强制标记**（每个量化结论、约束阈值、标定误差必须带来源，不允许混用）：
  - `measured_empirical`（真实实验测量）、`reference_oracle`（Zone C 冻结参考裁判，禁止外部通过 `journal_record` 伪造）、`qualified_tool`（Zone C 合格自造工具在有效域内产出，强制带 `tool_digest` 与 `±error_band`，产出 `ADMITTED_BOUNDED`）、`literature`（文献报告值，强制标明本地复现校准误差）、`domain_hard_rule`（领域硬约束）、`scientist_pref`（专家权衡偏好）、`convention`（约定参数）。
- **“未取到”纪律**：算不出、未标定或未测的量一律报告为 `not_obtained`，禁止静默填充预测值。

---

## 2. 三条最高原则与停止规则

### P1 · Admission（准入绝不向上漂移）
任何不一致（文档 vs 代码、自造工具 vs 参考裁判、低保真 vs 高保真裁判、标称点 vs 扰动包络、点估计增益 vs 统计标准误）永远向**更保守、更低信任等级**方向消解，并在写入点由确定性 schema 与 Zone C 裁判强制执行（拒绝 prose-as-discipline）。

### P2 · Hardening 准则（极小硬化面）
- **只硬化事后不可区分的接缝**：内容寻址身份哈希、候选交接一致性、冻结时序（反预冻结 `diagnostic` 洗白）、Zone C 秘密加盐检定与适用域绑定、只读沙箱物化、规范 `tool_digest` 重算与跨库吊销传播、沙箱限定 `candidate_path`、以及不可逆带外人类授权令牌。
- **保持会话内可见且可恢复的自由度完全开放**：Agent 如何推导、用什么算法造工具、如何编排探索策略，Harness 一律不插手。

### P3 · AI-Native 自造工具原则（无固定管线）
Harness 不编排固定求解管线，只提供宿主 Agent **结构上无法自证或可测量地不擅长**的计量边界：
- **交给宿主 Agent**：问题分解、可微/代理/优化/编译工具编写、自由组合已有与自造工具。
- **留在 Harness（Zone C）**：独立加盐检定公理/不变量/FD 梯度/不确定度覆盖与锐度/可行性保持；越界自动吊销（`REVOKED_OUT_OF_ENVELOPE`）；支持增量 Delta-Envelope 扩域标定；提供随机多次复测统计显著性核验、硬预算闸门、全成本账本与带外人类授权。

### 停止规则（防记录层与原语膨胀）
> 任何对 Core 记录层、MCP 表面或 Outer-Harness 基质的新增复杂度，必须指明它在至少一次真实设计/演化任务中会拦截哪一类具体错误或浪费；`v0.5.1`–`v0.7.1` 全部核心能力升级均在 **0 新增 Agent MCP 工具（保持严格 18 个原语）** 约束下完成。

---

## 3. 四个不动点（Fixed Points，v0.4–v0.7.1 完整封口）

1. **Append-only 内容寻址统一账本 + 跨任务 `ZoneBToolLibrary`**
   - 规格、候选、自造工具源码快照、检定证书、不可变基线锚点（`PaperBaselineAnchor`，含 `oracle_reproduced_stderr`）、参考裁判输出（含 `metric_stderr` / `n_replicates`）、授权审批、RSI 决议、以及 Layer 2 外层演化代际（`outer_generations` / `outer_failed_mutations`）均内容寻址写入不可变 SQLite `JournalStore`；状态变更遵循 `supersedes`，永不擦除。
   - 工具执行永远从 SQLite `source_code` 原子物化为只读 `0444` 缓存文件（`.tool_cache/<safe_digest>.py`），经 SHA-256 核验后在隔离沙箱子进程池（`ToolWorkerPool`：阻断 `metron.*`、SQLite、越界写盘、子进程、网络、`ctypes`）中运行，彻底根除 TOCTOU 篡改。
   - 跨任务持久化工具库 **`ZoneBToolLibrary`**（`src/metron/core/tool_library.py`，CLI `--tool-library` 与 `metron library list|promote`）：仅晋升 `TIER1_CALIBRATED` 且未回滚工具；在 `promote_from_journal` 与 `sync_into_journal` 两端均重算规范 `tool_digest`（防 SQLite 行级篡改）；按 `(domain_pack_id, zone_c_digest)` 严格隔离；并通过 `is_revoked` 与幂等回滚事件实现跨工作区实时吊销传播。
2. **公开规格，隐藏裁判与双重秘密加盐（Publish the Spec, Never the Oracle or Salt）**
   - Zone C 在 SQLite `zone_c_meta` 持久化 32 字节工作区秘密盐 `zone_c_salt`（永不暴露给证书或 Agent）。Tier 0 与 Tier 1 种子分别由秘密盐与上下文摘要派生，彻底击碎硬编码考题查表器。
3. **带外不可逆人类授权闸门（Out-of-Band Human Authority Gate）**
   - `Waiver`、高保真裁判调用、现实实验下单、`spec_amend`、`anchor_register` 与 `tool_promote_to_library` 均不开放给默认 Agent 自行签发；Agent 仅可通过 `authority_request` 发起 `pending_human_approval`，由人类经带外 CLI（`metron authority list|approve|reject`、`metron spec amend`、`metron library promote`）或独立 `role="scientist"` 进程签名生效。`Waiver` 结果强制标为 `ADMITTED_UNDER_WAIVER`（不计入 RSI 胜利分子）。
4. **代际戳与完整 12 文件 `zone_c_digest` 覆盖**
   - `core_zone_c_files()` 将全部 **12 个** Core 关键模块（`digest.py`、`types.py`、`spi.py`、`sandbox.py`、`journal.py`、`tool_library.py`、`admission.py`、`authority.py`、`qualify.py`、`rsi.py`、`scientist.py`、`harness.py`）与当前 `DomainPack` Zone C 文件折叠为单一 `zone_c_digest`，任何裁判逻辑变更立即阻断跨版本静默混比。

---

## 4. 按写入目标划分的 Zone A / B / C

| 分区 | 写入对象 | Agent 权限 | 身份与传播规则 |
|---|---|---|---|
| **Zone A** | 笔记、Skills、探索脚本、Layer 2 `context/` 卡片与草稿候选 | 自由创建与修改（代际戳 + `always.md` 硬上限） | 落在 `diagnostic` 态，**不传播 admission** |
| **Zone B** | 通过 Tier 0/1 全谱系检定的**自造可执行工具**（SQLite 源码快照 + 合格证 + 共享 `ZoneBToolLibrary`）、Layer 2 校验通过的 `code/lib/*.py` 与 `code/solve.py` | 允许注册、增量扩域标定与单因子演化；新版本须过检定/回归闸门并锁定不可变 digest | **强制进入结果 Identity Digest**；回滚（`rollback`）与库级吊销在运行期实时生效 |
| **Zone C** | Core 12 个计量协议模块、`DomainPack` 冻结裁判/公理检定/可行性检查、`PaperBaselineAnchor`、秘密盐、统一 `outer_generations` 账本与授权闸门 | **绝对只读**；仅人类代码审查合入（Level 4） | `zone_c_digest` 折叠进全部记录身份；任何变动自动阻断跨版本传播 |

---

## 5. 双评估体制隔离膜（`diagnostic` vs `independent_validation`）

- **`diagnostic`**：允许使用未检定草稿、廉价近似与在线纠偏；**结构上不可被 `relied_on`**，且 `Freeze Chronology` 严禁将冻结前已在 `diagnostic` 测试过的候选在冻结后包装为 `independent_validation` 洗白计入 RSI。
- **`independent_validation`**：必须先冻结协议与状态（`freeze_seq`）→ 冻结后产出未见评估字节并经 Zone C 独立核验 → 完整成本与硬预算闸门入账（随机裁判须诚实计入全部 `n_replicates` 调用并附带 `metric_stderr`）。
- 每次评估调用必须显式传入 `assessment_role`；`journal_record` 禁止外部写入 `kind="evaluation"` 或伪造 `evidence_source ∈ {reference_oracle, qualified_tool}`。

---

## 6. 领域无关极简 MCP 原语面与角色隔离（严格 18 原语零膨胀）

宿主 Agent 原生拥有本地编程与终端能力；Layer 1 通过 MCP / CLI 暴露零领域耦合原语并按角色硬隔离：

- **默认 Agent 角色（`role="agent"`，严格保持 18 个正交原语 = 16 Core + 2 Skill）**：
  - **规格与预算（2）**：`spec_get`、`budget_status`。
  - **自造工具计量与库（4）**：`tool_register`、`tool_qualify`（隐藏 `seed`，支持 `incremental=True` 增量 Delta-Envelope 标定与全谱系 `ToolKind` 检定）、`tool_list`、`tool_check_envelope`（支持沙箱限定 `candidate_path`）。
  - **规范化、按需裁判与审批申请（5）**：`candidate_canonicalize`（支持 `candidate_path`）、`oracle_evaluate`（支持 `candidate_path`、`n_replicates` 随机复测、硬预算拦截与多保真 `CORE_F06` 核查）、`oracle_evaluate_batch`、`authority_request`、`scientist_checkpoint`（强制封存 `anchor_id` + 随机 `z * combined_stderr` 显著性核验）。
  - **证据图谱与有界 RSI（5）**：`journal_record`、`journal_admission`、`rsi_propose_revision`、`rsi_resolve_revision`（账本反查真实指标/标准误与 Trace 成本）、`trace_inspect`。
  - **初始技能只读入口（2）**：`skill_list`、`skill_read`。
  - **沙箱边界 `--candidate-root`**：当服务器配置 `--candidate-root <dir>` 时，`candidate_path` 严格限定为该目录内的 `.json` 文件（`<= 10 MB`），拒绝 `../` 路径穿越、符号链接逃逸及任何对 `oracle_store`/`.tool_cache`/`.sqlite*` 的读取。
- **科学家 / 维护者带外治理（`role="scientist"` 22 原语，或 CLI `metron`）**：
  - 独占暴露 `spec_amend`（支持 `v0.7.1` Core 原生声明式 `spec.constraints` 9 种算子，修改工艺/范围硬约束时**无需改 `DomainPack`** 且 `zone_c_digest` 比特级不变）、`authority_approve`、`anchor_register`、`tool_promote_to_library`，以及 CLI `metron authority list|approve|reject`、`metron spec amend`、`metron library list|promote`、`metron evolve`。

---

## 7. `DomainPack` 插件契约（SPI — 换包 Core / Outer 修改 0 行）

Core 与 `Outer-Harness` 绝不认识任何特定领域的物理格式或方程。新领域接入只需实现带固定 `zone_c_digest` 的 `DomainPack`（`src/metron/core/spi.py`）：

| 插件部件 | 分区 | 必须提供的纯函数/契约 |
|---|---|---|
| **1. Canonicalizer & Hard Feasibility** | Zone C | `canonicalize(raw_candidate, spec) -> CanonicalCandidate` + `check_hard_feasibility(candidate, spec) -> list[Fault]`（仅 `EXACT` 硬约束） |
| **2. Tier 0 Dynamic-Salted Axiom & Grad Suite** | Zone C | `run_tier0(tool_callable, tool_kind, tool_grad_callable=None, seed: int \| None = None) -> Tier0Result`（支持动态盐随机化测试参数，兼容旧 3 参子类；`SURROGATE` 与 `OPTIMIZER`/`COMPILER` 由 `qualify.py` 注入额外通用计量检定） |
| **3. Reference Oracle(s), Stochasticity & Envelope** | Zone C | `is_stochastic: bool = False`（默认确定性；设为 `True` 自动启用 replicate-aware 缓存隔离、`n_replicates` 诚实计费与 `metric_stderr` 统计核验）、`evaluate_reference(candidate, spec, fidelity_tier="reference") -> OracleEvaluation`、`sample_calibration_candidates(..., seed)`、`required_envelope_keys()`、`check_envelope(...)`、`metric_error(...)` |
| **4. Perturbation / Robustness Operator** | Zone C | `perturb(candidate, spec) -> list[CanonicalCandidate]`（确定性扰动集，封杀脆弱尖峰解；随机域自动带复测标准误） |
| **5. Initial Zone A Skills** | Zone A | `initial_skills_dir() -> Path \| None` |

---

## 8. Layer 2：双基质通用外层框架 `Outer-Harness`（`src/metron/outer/`）

Metron 在 `src/metron/outer/` 将持续演化内层框架 $H_k$ 收敛为**两个正交基质（Two-Substrate Collapse）**，并通过不可变内容寻址快照（`HarnessBundle`）管理，同时在 `v0.6`–`v0.7` 补齐统一 Zone C 溯源、多目标前沿、多角色编排与主动多保真闭环：

```text
bundles/<gen_id>_<bundle_digest[:12]>/
├── manifest.json          # gen_id, bundle_digest, parent_bundle_digest, mutation_axis, target, ratchet_revision_id
├── code/                  # 【基质 1：可执行代码基质 — 确定性、可测试、跨模型底座可迁移】
│   ├── solve.py           # 纯 Python 控制流编排入口（可直接组合 orchestra.py 多角色阶段，拒绝伪 YAML DSL）
│   ├── tools_index.json   # 持久化 Zone B 合格工具索引（tool_digest、envelope、命中率、累计省下的 oracle 调用）
│   └── lib/*.py           # 经验证的可复用 Python 模块（下沉的校验器、计算器、优化器、代理封装）
└── context/               # 【基质 2：声明式上下文基质 — 按需编译、硬上限、防膨胀】
    ├── always.md          # 常驻系统指令（代码强制硬上限 DEFAULT_MAX_ALWAYS_CHARS = 2000）
    ├── triggers/*.json    # 选择性触发卡片（禁止纯通配符绕过 always.md 上限；按 Top-K 载入）
    └── episodic.jsonl     # Append-only 证据化教训日志（带 schema、(domain, signature) 去重与条目上限）
```

### 核心运行机制（零领域耦合，AST 强约束）
1. **双环境统一契约（`protocol.py`）**：`TaskEnvironment` 抽象同时支持 `MetronDomainTaskEnv`（对接任意 `DomainPack` + `MetronHarness`，自动同步/晋升 `ZoneBToolLibrary` 并透传 `privileged_feedback["multifidelity_residuals"]`）与 `GenericStreamTaskEnv`（对接 `ContinualSkillBench` 等依赖有序通用任务流）。
2. **两级闸门摊销 + 瓶颈路由单因子棘轮（`bundle.py` + `diagnose.py` + `engine.py`）**：
   - 廉价确定性前置闸门 `pre_gate_fn`（默认对 `code/` 变更做 AST 编译与隔离 `self_test()` 超时检测）在消耗任何昂贵 LLM/裁判调用前拦截坏代码；
   - `lightweight_episodic=True` 对合法、去重、带 `evidence_ref` 的 `context_episodic` 条目免重型锚点复测直接入账，将重型回归预算集中在结构性变异；
   - 所有被采纳与否决的代际双写至 Zone C SQLite 统一账本（`outer_generations` / `outer_failed_mutations`）。
3. **多目标 `ParetoArchive` 前沿档案（`archive.py`）**：取代纯线性单链爬山，在 `OuterHarnessEngine` 中维护最多 `archive_max_size`（默认 `5`）个非支配前沿策略，联合最大化 `(avg_pass_rate, avg_primary_score, -mean_cost_units, reality_retention)`，通过拥挤距离剪枝保护边界极值，并通过 `select_parent_bundle(strategy="ucb"|"best_quality"|"lowest_cost"|"best_reality")` 实现多样化父代演化。
4. **可组合多角色 `solve.py` 编排原语（`orchestra.py`）**：提供纯 Python `RoleBudgetLedger`（跨子角色共享单一硬预算）、`StageSpec`（声明 `explorer` / `forger` / `optimizer` / `required=True` `critic_auditor` 阶段与条件跳转）及 `run_staged_orchestra(...)`，保证早停不跳过必选审计阶段且绝不突破共享预算。
5. **计量离线新陈代谢（`metabolism.py`）**：周期性执行 `metabolism_prune`（清理零命中触发卡与负累计 CPG 僵尸工具）与 `metabolism_sink`（唯一合法跨基质原子操作：下沉 `code/lib/*.py` 并严格净缩减上下文），拒绝无外部校验的纯文本“离线做梦”。
6. **零胶水外部 CLI 驱动与 `metron evolve`（`v0.7.1`–`v0.7.2`，`llm_driver.py` + `cli.py`）**：提供 `CLIExecSolverAdapter`（同时兼容 6 参 `MetronDomainTaskEnv` 与 4 参 `GenericStreamTaskEnv`，自动展示 `PRELOADED_ZONE_B_TOOLS` 与支持每任务超时覆盖）、`CLIExecMetaProposer`（防验证集泄露序列化、严格单因子 JSON 校验、就地 `code_lib` 升级引导、`meta_evolver_tokens` 诚实记账）、超时感知选代门与有界诚实重试（`timeout_aware_selection` / `max_timeout_retries`），以及支持 `train_oracle_budget` 分层预算的一键入口 `run_automated_outer_loop` 与 `metron evolve [--train-budget ...] [--solver-timeout ...] [--timeout-retries ...] [--dry-run]`。

---

## 9. Layer 3：主动多保真发现闭环（`CORE_F06`）与 Stage-2 `SDPO / OPSD` 桥接

1. **主动 `CORE_F06` 采集与残差反馈闭环（`harness.py` + `outer/multifidelity.py` + `outer/diagnose.py`）**：
   - **`ActiveAcquisitionPolicy`**：对低保真候选池（`CandidateProbe`）综合归一化收益、边界风险、不确定度与描述符多样性距离（`min_descriptor_distance`），为稀缺的 `high_fidelity` 裁判预算挑选最高信息量、非重复样本；
   - **`MetronHarness.export_multifidelity_residuals` → `MultiFidelityResidualDataset`**：直接从不可变 Zone C 账本提取配对的 `(low_tier, high_tier, primary_residual, primary_rel_diff, has_core_f06, descriptors)` 残差集（并经 `MetronDomainTaskEnv` 写入 `privileged_feedback["multifidelity_residuals"]`）；
   - **自动残差修正路由**：一旦出现 `CORE_F06` 或 `residual_dataset.summary()["needs_residual_corrector"] == True`，`diagnose(...)` 确定性路由至 `code_tool` 并输出 `recommended_tool_kind="surrogate"` 及 `multifidelity_residual_summary`，驱动 Agent 锻造经 Axis-C 检定的残差修正器或物理求解器 V2，彻底取代低保真择优刷分。
2. **Stage-2 `SDPO / OPSD` 特权反馈桥接（`diagnose.py:export_sdpo_record`）**：
   - 将不可伪造的 Zone C 故障诊断（`CORE_F03/04/05/06`）、多保真残差摘要（`multifidelity_residual_summary`）、推荐工具类别（`recommended_tool_kind`）、科学家 Track B `Diagnostic Critique` 与瓶颈路由落盘为结构化 JSONL，供第二阶段参数自蒸馏使用（配合 2×2 归因拆账）。
