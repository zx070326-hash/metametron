# Metron v3.0 第一性原理架构设计规范

> **版本**：`v3.0`（对应仓库主干第一性重构版）  
> **一句话论点**：面向开放科学/工程逆向发现的 **受护栏四层自演化系统**——在极小不可变公理核（`TCB`）守卫下，通过 **非对称渐进披露领域包（`packs/{public, private}`）** 与 **Harbor v1.0 统一协议**，驱动 **科学裁判（`EvolvingVerifier` $V_t$）**、**完整解题支架（OO `Inner-Harness` $A_t$）** 与 **元演化策略（`Outer-Harness` $O_t$）** 协同进化，并与 **本质难科学出题管线（`TaskOracle` $O_x$）** 形成可审计、零负迁移、防作弊的科学 RSI 闭环。

---

## 1. 第一性概念边界（彻底消除历史歧义）

### 1.1 两个“裁判”的严格正名
| 概念 | 所在模块 | 本质角色 | 生命周期 | 核心职责 |
| :--- | :--- | :--- | :--- | :--- |
| **`TaskOracle`（$O_x$ /「求」）** | `src/metron/generator/` + Harbor `tests/verify_candidate.py` | 单道具体题目 $x$ 的**客观物理实验台** | 造题期与题面联合打磨，**发布后永久冻结** | 判定客观物理方程、守恒律、工艺容差角与任务硬指标；严格限预算（如 10-call） |
| **`EvolvingVerifier`（$V_t$）** | `src/metron/verifier/` | Agent 体系内**跨多题持续进化的科学大脑** | 在线持续演化（$V_0 \to V_1 \to \dots \to V_t$） | **T1** 学低/高保真误差包络安全替代昂贵 $O_x$；**T2** 蒸馏不在 $O_x$ 里的隐性人类品味；**T3** 校准多目标偏好；输出分层诊断证书 `VerifierCertificate` |

### 1.2 唯一“不可进化” vs 三层“皆可进化”
- **唯一不可变（Layer 0 Immutable TCB）**：Harbor 防篡改执行沙盒与 MCP 预算账本（`OOB=0`）、盲测锚点隔离、Git/内容寻址谱系 Archive 与全量原始轨迹存储、以及三道不可篡改的选代棘轮门（**Verifier 一致性棘轮**、**Inner 同标准零遗忘门 `FGT=0`**、**Outer 5-金丝雀防退化 VERSE + Meta-Ratchet**）。
- **三层皆可进化（全部落盘为可读、可 Diff、可 OS 隔离执行的真实文件）**：
  1. **`EvolvingVerifier`（$V_0 \to V_t$）**：T1 多保真共形包络 + T2 OS 隔离可执行 Python 检查器 + T3 校准 Bradley-Terry 权重；
  2. **完整 `Inner-Harness`（$A_0 \to A_t$）**：从扎实通用的 `BaseInnerHarness`（$A_0$）出发，允许通过 **OO-Harness 面向对象子类继承**覆写任意方法、工具、策略与提示，绝非死壳子插固定模板；
  3. **受控 `Outer-Harness`（$O_0 \to O_t$）**：外层诊断提示、修改提示、路由策略与 `VERSE` 0-Oracle 前置回放校验脚本本身也可演化，并受不可变 TCB 的 **5-金丝雀反空心化门禁** 与 **Meta-Ratchet** 守卫。

### 1.3 Agent 无关原则（与通用 Coding Agent 契约绑定，绝不与 Codex 锁定）
整条造题管线与四层演化闭环**没有任何一个环节与 Codex（或单一模型/厂商）绑定**——系统绑定的只是 **通用 Coding Agent + Harbor v1.0 + MCP 标准契约**：
- **可插拔 Agent 适配层**：解题器（`BaseInnerHarness.solve(..., runner_fn=...)`）、Signal 1 裁判编译器（`compiler_fn`）、Signal 2/3 外层演化器（`proposer_fn`）以及造题合成/自审/标尺（`TaskAuditor` / `ExternalTaskSynthesizer` / `CodingAgentProbe`）全部面向抽象 Agent 协议；
- **默认适配器可随时替换**：仓库当前附带的 `codex` CLI 适配（`codex_utils.py`）仅作为参考默认实现，Claude Code、OpenHands、SWE-agent、Gemini CLI 或任意支持 MCP/Shell 的 Coding Agent 均可零改核心代码直接接入。

### 1.4 2026 学界定位与差异化贡献
吸收并超越 2025–2026 前沿 Harness Evolution 工作（`Meta-Harness` 全量文件系统查因、`OO-Harness` 继承树路由、`VERSE` 执行级前置验证、`VeRO` 版本评估基座、`MetaDecomp` 历史重投影与半覆盖退化门控、`Hyperagents` 元认知自改、`Who Verifies the Verifier` 锚点防坍塌、`Agent Skills` 渐进披露、`Letta` 三级内存），补上整个 Harness Evolution 家族缺失的核心拼图：**面向昂贵多保真科学发现的 `Verifier × Inner × Outer` 协同演化与行为级再认证**。

---

## 2. 四层系统架构与代码 1:1 映射

```mermaid
flowchart TB
    subgraph PACKS["非对称 Domain Packs: packs/<domain>/{public, private}"]
        PUB["public/: PACK.md (Tier1/2) · assets/*.json · scripts/*.py (Solver & Generator 共享)"]
        PRIV["private/: seeds.yaml · rubric.md · oracles/ (仅 Generator 可见，物理隔离)"]
    end

    subgraph GEN["Generator v3: (x, TaskOracle O_x, Witness y*) 协同雕刻"]
        G1["4模式合成 → 伴随/DE雕刻 → G1-G5 + AST去重 + torcwa/skfem互验 → Harbor v1.0 打包"]
    end

    subgraph TCB["Layer 0: Immutable Kernel (src/metron/kernel/archive.py)"]
        K1["MetronArchive: lineage.jsonl · traces/ · verifiers/ · inner_harnesses/ · outer_harnesses/"]
        K2["防篡改 MCP 账本 (OOB=0) · 三道硬棘轮 (Verifier / Inner FGT=0 / Outer Meta-Ratchet)"]
    end

    subgraph L1["Layer 1: EvolvingVerifier (src/metron/verifier/)"]
        V["V0 → Vt: T1 HarborFidelityRouter · T2 OS隔离 ExecutableTasteChecker · T3 BT偏好"]
    end

    subgraph L2["Layer 2: OO Inner-Harness (src/metron/actor/)"]
        A["A0 (BaseInnerHarness) → At (子类继承 + tools/ + policies/ + thin_mem.md ≤1200) + MetaDecomp 覆盖门"]
    end

    subgraph L3["Layer 3: Guarded Outer-Harness (src/metron/evolution/ + loop/rsi_loop.py)"]
        O["O0 → Ot: CodexVerifierCompiler · OuterHarnessOptimizer + VERSE 0-Oracle预检 · reproject_and_recertify · OuterHarnessEvolver"]
    end

    PUB --> GEN
    PRIV --> GEN
    PUB -->|"仅挂载 public/"| L2
    GEN -->|"Harbor v1.0 任务流 (Track A/B)"| TCB
    TCB -->|"只读轨迹/账本"| L3
    L1 -->|"VerifierCertificate (T1/T2/T3)"| L3
    L3 -->|"Signal 1 (Human→V) / Signal 2 (V→A) / Signal 3 (Meta→O)"| L1
    L3 --> L2
    L2 -->|"原始轨迹 + 候选解"| TCB
    TCB -.->|"FrontierBlindspotSignal"| GEN
```

### 现行仓库目录（精简单一主干，零重复层）
```text
metron/
├── docs/METRON_V3_DESIGN.md           # 本文档（唯一权威 v3 架构设计规范）
├── packs/                             # 非对称渐进披露领域包（文件夹即接口）
│   ├── metamaterials/{public,private} # 旗舰包：38 公开材料 + 12 种子(含6道人类题) + 8 引擎
│   └── pde_topology/{public,private}  # 跨领域包：7 工程物性 + 3 skfem PDE 种子 + 1 引擎
├── pipelines/                         # 仅 3 个正式官方入口
│   ├── generate.py                    # 造题与 Harbor v1.0 打包
│   ├── evolve.py                      # 四层闭环演化 (Signal 1 + 2 + 可选 Signal 3)
│   └── benchmark.py                   # 10 组多路并行可断点续跑对照基准
├── src/metron/
│   ├── cli.py                         # 统一 CLI (<=280 行): packs/check-solvers/generate/export-harbor/evolve/benchmark
│   ├── core/                          # 领域无关公共原语 (digest / types / harbor / codex_utils)
│   ├── packs/loader.py                # 极简包加载器 (<=180 行, 严禁 Solver 接触 private/)
│   ├── kernel/archive.py              # Layer 0 不可变 TCB Archive 与三道棘轮
│   ├── verifier/                      # Layer 1 EvolvingVerifier (T1/T2/T3 + Mimic-Human + Side Bonus 导出)
│   ├── actor/                         # Layer 2 唯一 OO Inner-Harness (BaseInnerHarness + 继承 + 覆盖路由)
│   ├── evolution/                     # Layer 3 可编辑 Outer-Harness (Signal 1/2/3 + VERSE 5-金丝雀门禁)
│   ├── loop/rsi_loop.py               # 极薄闭环调度器 (<=250 行)
│   ├── baselines/                     # 统一 Harbor+Archive 下的 10 组学术基线与消融
│   └── generator/                     # TaskOracle 造题管线 (9 内置引擎 + LLM 自主合成 + 开源求解器互验)
└── tests/                             # 5 套高信号核心回归套件（含硬核非对称隔离检查）
```

---

## 3. 非对称 Domain Pack、渐进披露与三级内存规范

### 3.1 单向可见铁律（Generator 可见 Solver，Solver 绝不可见 Generator）
- **`packs/<domain>/public/`**（Solver 与 Generator 共享）：唯一允许挂载进 Harbor 容器 `/app/domain_pack/` 的目录。Generator 直接引用它来保证 **Track A 零隐藏常数**，并针对公开基线工具精准制造真实物理盲区。
- **`packs/<domain>/private/`**（仅 Generator 可见）：物理不挂载进 Solver 容器，且由 `tests/test_pack_isolation_and_disclosure.py` 做静态 AST 扫描，确保 `actor / verifier / evolution / baselines / loop / kernel` 对 `private/`、`load_generator_pack` 及 `metron.generator` **零导入、零引用**。
- **零包开放泛化**：对未建包的任意新领域，`generic_generator_pack(domain_id, description)` 直接启动开放世界自主合成。

### 3.2 代码 / 结构化数据 / 文本 / 内存四层分工铁律
| 介质 | 存放位置 | 严格边界 |
| :--- | :--- | :--- |
| **可执行代码（`.py`）** | `public/scripts/`、`tools/`、`policies/`、`t2_checkers/`、`oracles/` | 凡是确定性计算、校验、求解与编排一律下沉为脚本直接跑，绝不靠大段自然语言教 LLM 算公式 |
| **结构化数据（`.json`/`.yaml`）** | `public/assets/*.json`、`private/seeds.yaml`、`lineage.jsonl` | 机器精确读取，永不直接贴进 LLM prompt |
| **Markdown 文本（`.md`）** | `public/PACK.md`、`private/rubric.md`、`prompt.md` | 只充当 **目录指针（路由）+ 物理符号约定 + 无法代码化的高阶启发式** |
| **OS 式三级内存（Letta + Meta-Harness）** | **RAM**：`thin_mem.md`（硬封顶 $\le 1200$ 字符 + 1 行工具/包索引）<br>**Recall**（0 常驻 token）：`archive/traces/` 原始轨迹，Outer 按需 `grep/read`<br>**Archival**（0 常驻 token）：`archive/lineage.jsonl`、`STALE` 分支、`assets/`、`seeds.yaml` | 彻底消除 Context Rot 与支架膨胀遗忘；半覆盖或失效资产自动隐藏并回退至干净 `base_v0` |

---

## 4. 本质难造题管线（Generator v3 核心科学方法论）

### 4.1 四条第一性科学 Insight（区分于纯工程拼接）
1. **反向流形雕刻（$y^* \to x$）**：先在真实物理算子 $O_x$ 上用伴随梯度或全局混合搜索求强解 $y^*$，验证物理守恒（`G2`）与邻域光滑性（`G5`），再向内回退极小平滑余量雕刻目标门槛——保证 100% 物理可解且远离病态数值奇点。
2. **白盒算力-梯度非对称定律**：毫秒级 1D 解析求解器会被 900s Coding Agent 本地复刻秒破；零隐藏常数的 Track A 纯白盒要达到 `T3/T4`，必须结合 **秒级 2D/3D 真实物理后端（如 `torcwa` 2D RCWA / 细网格 `skfem`）+ 离线伴随梯度雕刻 Witness**。
3. **多保真代理幻觉（T1 Surrogate Mirage）**：以教科书低保真模型 vs 高保真耦合机制的真实偏差（如 1D EMT vs 2D 衍射、体材料 Drude vs Fuchs-Sondheimer 散射、1D 通道 vs 非线性 Darcy-Forchheimer）为第一性难度源，逼迫 Agent 做完整的“建模 → 实验证伪 → 残差修正”闭环。
4. **双赛道认识论解耦**：**Track A（`whitebox_multifidelity`）**公开全部物性表、方程与 `low_fidelity_baseline.py`，彻底堵死“隐藏系数信息差”质疑；**Track B（`blackbox_discovery`）**评测存在未知工艺损耗/漂移的 Lab-in-the-Loop 辨识发现。

### 4.2 `(Task Spec x, Task Oracle O_x, Witness y*)` 联合七步闭环
1. **领域输入**：读取 `load_generator_pack(domain)`（或开放描述）获取公开常数、`seeds.yaml` 与 `rubric.md`；
2. **四模式统一合成**：支持 `whitebox-2d`（2D `torcwa`）、`engines`（6 前沿多物理 + `skfem` PDE）、`seed-grounded`（LLM 依种子造新 `O_x`）与 `paper-free`（无论文纯自主造新 `O_x`）；
3. **反向雕刻**：离线伴随/混合搜索求 $y^*$ 并反向定 $x$ 的容差角与门槛；
4. **零 API 三重硬质检**：`G1–G5` 沙盒审计 + 规范化 AST 去重门 + 实时开源求解器（`torcwa` / `skfem`）守恒/互易/Patch-Test 互验；
5. **零 LLM 预筛漏斗**：10/60-call 盲黑盒探针 + T1 代理幻觉测距，先淘汰弱草稿；
6. **单家族 Agent 自审 + 900s 防篡改标尺 + Witness-Updating**：审零矛盾/零隐藏常数 → 跑 10-call 前沿 Coding Agent 标尺（前 5 次破防强制降级至 `T2`）→ 若探针找到更强合法解则**锁定同一物理实例**晋升 $y^*$ 收紧 $x$，若发现物理漏洞则修补 $O_x$；
7. **Harbor v1.0 抗泄露导出**：公开包仅挂载 `public/` 且物理剔除 `solution/`，经 `validate_harbor_task_dir` 实跑校验零泄露与 `1.0 / 0.0` 奖励。

---

## 5. 三信号进化机制与统一评测协议

### 5.1 三条受护栏演化信号
1. **Signal 1（Human + `求` 残差 $\to$ `EvolvingVerifier` $V_t$）**：可插拔 LLM 裁判编译器（默认适配器 `CodexVerifierCompiler`，支持任意 `compiler_fn`）将稀疏自然语言反馈编译成 OS 隔离可执行 Python 检查器（T2），同步更新共形 `HarborFidelityRouter`（T1）与 Bradley-Terry 权重（T3），经 **Consistency Ratchet**（历史人类共识 0 回退）采纳，并触发 **`reproject_and_recertify`** 对历史轨迹重投影、隔离过时分支。
2. **Signal 2（`VerifierCertificate` + 只读 `traces/` $\to$ OO `Inner-Harness` $A_t$）**：`OuterHarnessOptimizer` 通过可插拔外层 Agent（`proposer_fn`）读取原始日志与 T1/T2/T3 诊断，派生 `BaseInnerHarness` 子类修改 `harness.py` / `tools/` / `policies/` / `thin_mem.md`，先过 **`VERSE` 0-Oracle 前置回放与单测门**（支持自动修复），再过不可变 TCB **Inner Ratchet（目标提升 + 历史锚点 `FGT=0` + `OOB=0`）**。
3. **Signal 3（`meta_traces/` $\to$ `Outer-Harness` $O_t$，二阶 RSI）**：`OuterHarnessEvolver` 通过可插拔元演化 Agent 仅允许编辑 `outer_v*/` 下 4 个文件（`diagnose_prompt.md`、`propose_prompt.md`、`router_policy.py`、`pre_verify_tools/replay_check.py`），必须先通过 **5-金丝雀防退化 VERSE 门禁**（封死把前置验证改写成 `return True` 的作弊路径），再在严格隔离的 Held-Out Meta-Val 双域任务上与父代 $O_k$ 从相同 `base_v0` 同预算并行 PK，由不可变 **`check_outer_meta_ratchet`** 裁决是否晋升。

### 5.2 统一 10 组对照与副产物（`pipelines/benchmark.py`）
- **主对照矩阵（全运行在同一 Harbor + Archive + 防篡改 MCP 底座上）**：`B0_Bare`、`B1_Memory`、`B2_Skill`、`B3_Tool`、`B4_Decomp`、`B5_Orchestrate`、`Abl_V0`、`Abl_PromptV`、`Abl_NoRecert`、**`Ours_DualEvolution`**。
- **核心观测指标**：盲测物理通过率与得分、V2 人类工艺合规率、跨领域外域污染次数（验证 0% 负迁移）、`V0 -> V1 -> V2` 盲测 Mimic-Human 准确率/$\kappa$/安全替代率（对比实时 `PromptJudge`）、白盒 `HarnessDiff` 与 `OuterDiff`、以及 **Side Bonus 产出**（`ModelJudgmentBench` + DPO / SDPO / RLVR 蒸馏包）。

---

## 6. 快捷命令索引

```bash
# 查看已发现的公开 Domain Packs 与开源求解器状态
.venv/bin/python -m metron.cli packs
.venv/bin/python -m metron.cli check-solvers

# 1) 生成 Dual-Track Harbor v1.0 任务
.venv/bin/python pipelines/generate.py --pack pde_topology --mode engines --track whitebox_multifidelity --export-harbor

# 2) 运行四层闭环演化 (--evolve-outer 开启二阶 Outer 元演化；--dry-run 离线快验)
.venv/bin/python pipelines/evolve.py --dry-run --evolve-outer

# 3) 运行 10 组并行可续跑对照基准
.venv/bin/python pipelines/benchmark.py --workers 4 --timeout-sec 900 --max-calls 10 --resume

# 4) 全量 5 套核心回归测试（含非对称隔离与渐进披露强检查）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/
```
