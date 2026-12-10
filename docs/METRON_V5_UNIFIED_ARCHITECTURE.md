# Metron v5 — Unified Architecture Specification (`v3 Evolution Engine × v4.4 Epistemic Substrate`)

> **版本与定位**：`v5.2`（唯一权威统一架构规范，收束 `v3.0` 四层 RSI 演化引擎、`v4.1–v4.4` 三域定律环确认性实证、65 篇 Agent 自演化文献综述、`v5.1` 七项结构化机械升级与 `v5.2` 六项生产/范式拔高）  
> **核心论点**：开放科学逆向发现的可持续递归自改进（CRSI），必须将 **“如何搜索与演化解题支架”的控制引擎（`v3 Evolution Engine`）** 与 **“物理真值、可达前沿与支配覆盖如何度量”的认识论环境底座（`v4.4 Epistemic Environment & Verification Substrate`）** 正交解耦、跨代锁相耦合——由不可变公理核（`TCB`）守卫，通过钩子化记忆、可证伪技能微契约、AST 驱动的脚本到工具编译反瘦身、双池非精英孵化棘轮与双时间尺度裁判锁相，构筑零提示税、零串味泄露、零负迁移的单代演化闭环。

---

## 1. Top-Level Synthesis & Single-Generation Closed Loop (`Gen g -> Gen g+1`)

### 1.1 正交双核定位（`v3 Engine × v4.4 Substrate`）
- **`v3` = Evolution Engine（支架演化与谱系控制核）**：驻留于 `src/metron/{kernel,verifier,actor,evolution,loop}/`。管理文件系统优先谱系账本（`MetronArchive`）、面向对象可继承解题支架（OO `Inner-Harness` $A_t$：`tools/`、`policies/`、`skills/`、`thin_mem.md`）、三层演化科学裁判（`EvolvingVerifier` $V_t$）、带 VERSE 0-Oracle 预检与二阶病历本的外层优化器（`Outer-Harness` $O_t$），以及不可篡改的选代棘轮门。
- **`v4.4` = Epistemic Environment & Verification Substrate（认识论物理底座）**：驻留于 `packs/<domain>/{public,solver,private}` 与 `src/metron/dualpack/`。承载白盒公共物理与跨域逐字节一致的定律法庭（`commons` + `LawCourt`）、每条物理界的可达达成前沿（Reachable Frontier `s*`）、写入前重验的实例定律书与物理支配偏序覆盖集（`LawBook` + `U(W)`），以及仅暴露纯数值覆盖边界 `eta_cov` 的单向只读视图（`solver/VIEW.json`）。
- **单向隔离桥接**：跨代调度器 `src/metron/loop/generation.py`（`GenerationConfig`、`GenerationRecord`、`run_generation`、`run_generations`）通过函数契约驱动单代闭环，由官方入口 `pipelines/run_generation.py` 装配 `src/metron/dualpack/harbor_bridge.py`；解题侧目录（`core/kernel/verifier/actor/evolution/baselines/loop`）对 `metron.generator`、`metron.dualpack.gen` 与 `packs/*/private` 保持 **零导入、零引用**（AST 静态审计门强制）。

### 1.2 单代完整演化生命周期（`Gen g -> Gen g+1`）

```mermaid
flowchart TB
    subgraph SUB["v4.4 Epistemic Environment & Verification Substrate"]
        COM["Layer 0 Commons & LawCourt (REGISTRY.json: laws L-xxxx + reachable frontier s*)"]
        VIEW["Read-Only solver/VIEW.json (numeric coverage_boundary & slice_boundary eta_cov)"]
        BRIDGE["harbor_bridge.py: 2/3 Frontier ('own') + <=1/3 Anchor-Twist-Tighten ('consolidation_escalated', spec_distance>=0.12)"]
        LBOOK["Layer 1 LawBook (knowledge/laws.jsonl: witness U(W), red_line, failure_region, commons_hash)"]
    end

    subgraph ENG["v3 Evolution Engine (metron.loop.{generation,sleep_consolidation} + pipelines/run_generation.py)"]
        LOCK["Phase 1 Two-Timescale Phase Lock: freeze commons, TaskOracle Ox & EvolvingVerifier Vg intra-gen"]
        HOOK1["Phase 3a Pre-Solve Hook: U(W) exact/rescaled dominance short-circuit or warm_start.json"]
        SKILL["Phase 3b Inner-Harness At: <=1 active 4-section SKILL.md (append-only, unbind on falsify_if) + tools/"]
        HOOK2["Phase 3c Pre-Oracle Hook: deductive red_line prefix gate -> metered TaskOracle Ox (OOB == 0)"]
        ATTR["Phase 4 Post-Episode Ingestion: LawBook check() + defer s* attainment + 4-state SkillPlumber + AST scratch scan"]
        OUTER["Phase 5 Outer-Harness Ot: query Layer 5 SIM Casebook -> mutate SKILL.md or compile tools/*.py + Reverse-Slim"]
        POOL["Dual-Pool Gate: Paired Counterfactual ACTIVE Trunk (FGT==0, OOB==0) vs 3-slot INCUBATING Pool (min_margin, TTL=2)"]
        SLEEP["Phase 6 s* Commit, View Export & Hysteresis Sleep (min_gap=2, max_gap=5): Guarded Consolidation + Domain->base_v0 Meta + Signal 3"]
    end

    COM --> BRIDGE
    VIEW --> BRIDGE
    BRIDGE -->|"Phase 2 Harbor v1.0 Tasks"| LOCK
    LOCK --> HOOK1
    LBOOK --> HOOK1
    HOOK1 -->|"Uncovered (outside U(W))"| SKILL
    HOOK1 -->|"Covered (0 LLM / 0 Oracle)"| ATTR
    SKILL --> HOOK2
    HOOK2 --> ATTR
    ATTR -->|"Verified witness / failure_region"| LBOOK
    ATTR --> OUTER
    OUTER --> POOL
    POOL -->|"Next branch + Casebook outcome + MetaEpisodeRecord"| SLEEP
    SLEEP -->|"Commit deferred s* advance"| COM
    SLEEP -->|"Updated eta_cov"| VIEW
```

单代 `run_generation` 按 6 个确定性相位顺序收敛：
1. **Phase 1 跨代边界锁相**：仅当外部提供高保真物理残差（`physics_residuals`）或人类盲测锚点（`new_human_feedback`）时，在代初演进 $V_{g-1} \to V_g$ 并重投影历史谱系（若现役分支失格为 `STALE` 则立即重置回 `base_v0`）；进入本代后 `commons`（含 `REGISTRY.json` 原始指纹）、`TaskOracle` 与 $V_g$ 在 Phase 1–5 全程严格只读锁死（`commons_phase_locked == True`）。
2. **Phase 2 `2/3` 前沿探索 + `<= 1/3` 锚定扭转加压巩固出题**：`generate_frontier_harbor_tasks` 读取 `commons`（`L-xxxx` 与 `s*`）、`solver/VIEW.json`（`coverage_boundary` 与 `slice_boundary`）及现行 `LawBook`（同步幂等补齐演绎 `red_line` 卡）：其中 `>= 2/3`（`task_source = "own"`）探索新前沿切片，至多 `1/3`（`max_view = n_tasks // 3`，`task_source = "consolidation_escalated"`）按 **Anchor-Twist-Tighten** 规则生成结构正交扭转且硬度越过 `eta_cov` 的防同质巩固题（强制归一化 L1 距离 `spec_distance >= 0.12`、`dominates == False`、`k = 0`、`scan_hint_leaks == []`）。
3. **Phase 3 钩子化内层求解**：先经 `pre_solve_hook` 执行 `U(W)` 精确/电长度重验支配短路或写入 `warm_start.json`；未覆盖题由本地 `lawcourt.py` 现场计算坐标（`k, eta, s_star, eta_cov, eta_frontier`），按 `when` 互斥激活至多 `1` 条 `SKILL.md`（追加预算语义），每次触发 `oracle_evaluate` 前经 MCP 级 `pre_oracle_hook` 零调用成本剪枝违反 `red_line` 的推测前缀。
4. **Phase 4 底座回灌与细粒度归因**：`record_episode_to_substrate(..., defer_s_star=True)` 执行写入前重验——通过解记入 `LawBook` `witness`（绑 `commons_hash`）并暂存待提交的 `s*` 候选更新（保持代内 `commons` 零写入漂移）；失败解记入带裕量、反例与 `falsified_skills` 的 `failure_region`；同步产出 4 态 *SkillPlumber* 归因与扣除已编译活跃 `tools/*.py` AST 指纹后的未编译 `scratch/*.py` 同构簇。
5. **Phase 5 病历引导外层演化与双池棘轮**：`OuterHarnessOptimizer` 从 `ACTIVE` 主干或最优 `INCUBATING` 踩脚石派生分支，查询 `SIM Casebook` 阻断已证伪改法，定向修订 `SKILL.md` 或编译 `tools/*.py` 并反向瘦身；候选与锚点反事实求解均保持 `allow_short_circuit=False` 的 `warm_start.json` 对等基线，由双池门禁（晋升时将同域旧 `ACTIVE` 主干及祖先标记为 `STALE` 防僵尸复活；孵化分支坚持同题 `focus_t` 配对比较）裁决主干晋升、孵化保留或 `TTL=2` 过期退役，并持久化真实 `MetaEpisodeRecord`。
6. **Phase 6 `s*` 提交、边界导出、守卫休眠整合与 Signal 3 元演化**：校验 Phase 1–5 锁相不变量后，调用 `commit_frontier_updates` 将暂存的 `s*` 推进正式落盘至 `commons`，再经 `refresh_solver_view` 刷新 `solver/VIEW.json`；向 `SleepWatermarkState`（单调 `cumulative_gen` + 跨休眠保留亚阈值滚动计数）记入本代增量信号，由迟滞冷却门（`min_gap=2, max_gap=5`）按需触发派生自 `src_id`（保留完整 OO 继承链 + `disabled_assets` 墓碑 + VERSE 与 `FGT == 0` 锚点门禁）的 4 步休眠整合、跨域 `Domain -> base_v0` Meta 晋升及 5-金丝雀守卫的真实 Signal-3 `OuterHarnessEvolver`（`outer_v0 -> outer_v*`），移交 `Gen g+1`。

### 1.3 仓库模块 1:1 映射
```text
metron/
├── docs/METRON_V5_UNIFIED_ARCHITECTURE.md  # 本文档：v5 唯一权威统一架构规范 (v3 Engine × v4.4 Substrate)
├── packs/<domain>/                         # metamaterials · acoustics · pde_topology
│   ├── public/                             # Layer 0 Commons: PACK.md · assets/ · scripts/{lawcourt,quad,court_adapter}.py · laws/
│   ├── solver/                             # Solver 状态与单向只读 VIEW.json (纯数值 coverage_boundary / slice_boundary) + knowledge/laws.jsonl
│   └── private/                            # Generator 物理隔离私包: seeds.yaml · rubric.md · oracles/ · tools/families/
├── pipelines/                              # 4 个官方顶层入口
│   ├── run_generation.py                   # 跨代闭环主入口 (<= 95L: 装配 harbor_bridge <-> loop.{generation,sleep_consolidation})
│   ├── generate.py                         # Dual-Track Harbor v1.0 造题与质检管线
│   ├── evolve.py                           # 四层 RSI 演化管线 (Signal 1 Verifier + Signal 2 Inner + Signal 3 Outer)
│   └── benchmark.py                        # 10 臂并行可断点续跑对照基准与副产物导出
└── src/metron/
    ├── kernel/{archive,qd_pool}.py             # Layer 0 TCB Archive · ACTIVE 主干顺序棘轮 · MAP-Elites QD 孵化池 · LOO 搭便车审计
    ├── verifier/{*,box_algebra}.py             # Layer 4c EvolvingVerifier (T1 共形路由 · T2 可执行品味 · T3 BT) · 连续 HyperBox DNF 代数
    ├── actor/{inner_harness,skill_contract,memory_hooks,tool_synthesis}.py  # OO Inner · 钩子记忆 · 4 段微契约 · 去噪 AST 反统一与 TOOL_ABI
    ├── evolution/{outer_harness,outer_evolver,casebook_router}.py           # Casebook 语义 AST/DNF 指纹 + UCB1 强盗路由 + 5-金丝雀 VERSE
    ├── loop/{generation,oracle_cascade,sleep_consolidation,rsi_loop}.py     # 跨代锁相闭环 (<=275L) · 三级验证瀑布 · 迟滞休眠 (<=275L)
    └── dualpack/{laws,poset,coverage,view,casebook,harbor_bridge,gen/claim_court}.py # 定律书 · 声明式 PosetSpec · 三域双向法庭 · Harbor 桥接 (<=265L)
```

---

## 2. Six-Layer Partition & Single Source of Truth

全部持久化资产按职责划分为 **六层严格正交的单一事实源（SSOT）**，杜绝同一物理事实跨文件重复表达：

| 层级 | 唯一事实源（Path & Module） | 承载对象 | 读写权限与核心不变量 |
| :--- | :--- | :--- | :--- |
| **0. Commons + LawCourt + Reachable Frontier `s*`** | `packs/<domain>/public/{PACK.md,assets/,scripts/,laws/}` · `src/metron/kernel/archive.py` | 白盒物理算子、可执行全称界 `L-xxxx`、可达前沿 `s*`、`MetronArchive` 谱系与原始 `traces/` | `lawcourt.py` 跨域**逐字节相同**；定律与 `s*` 仅经 `Court.hear` / `Court.record_attainment` 自算放行；`MetronArchive` 只追加防篡改 |
| **1. Hooked Memory** | `<pack_or_solver>/knowledge/laws.jsonl` (`LawBook`) · `inner_harnesses/*/thin_mem.md` | 实例级可重验卡（`witness` 覆盖集 `U(W)`、`red_line`、`failure_region`、`counterexample`）+ 极薄路由索引 | `LawBook` 写入前必经 `commons` 复验并绑 `commons_hash`；`thin_mem.md <= 1200` 字符（`MAX_THIN_MEM_CHARS`）；原始轨迹 `0` 常驻 token |
| **2. Skill** | `inner_harnesses/<branch>/skills/<id>/SKILL.md` (`src/metron/actor/skill_contract.py`) | 4 段式可证伪战术微契约（`when` / `hypothesis` / `falsify_if` / `provenance`） | `<= 40` 非空行；仅在 `U(W)` 覆盖外激活；单题严格 `<= 1` 条互斥挂载；追加预算语义（引导绝不命令） |
| **3. Tool** | `inner_harnesses/<branch>/{tools,policies}/*.py` | 经 AST 同构聚类编译的确定性数值算子、局部检查器与搜索策略 | 职责单一、显式超时/`NaN` 降级保护；准入前必过 OS 隔离子进程 `< 5s self_test()`；强制触发父 `SKILL.md` 反向瘦身 |
| **4. Three-Way Decoupled Verification** | `tests/verify_candidate.py` (`TaskOracle`) · `public/scripts/lawcourt.py` (`LawCourt`) · `src/metron/verifier/` (`EvolvingVerifier`) | 单题客观物理真值 $O_x$ × 跨题全称界与前沿法庭 × 多保真/人类品味演化裁判 $V_t$ | 三权分立（表 2.1）；物理隔离防篡改；代内严格冻结，严禁解题器或外层在代内自改判据 |
| **5. 2nd-Order SIM Casebook** | `archive/casebook.jsonl` (`src/metron/dualpack/casebook.py`) | 外层演化器的二阶因果病历本（按 `recurring_problem` 索引的 `change` 与 `outcome`） | 只追加 JSONL 机器账本；记录动机、预期判据、被拒替代方案与实测结果；机械拦截同病灶重复失败补丁 |

### 表 2.1 三权分立验证矩阵（Layer 4 Three-Way Decoupled Verification）
| 验证权威 | 认识论对象 | 演化时间尺度 | 核心防作弊与校准机制 |
| :--- | :--- | :--- | :--- |
| **`TaskOracle`（$O_x$）** | 单道具体题目 $x$ 的客观物理方程、守恒律、角点容差与否决序裕量/反例 | 造题期 `G1–G5` 审计，**发布后永久冻结** | 独立 MCP 账本沙盒隔离，硬限调用预算（如 10-call），任何越界读取判 `OOB > 0` 一票否决 |
| **`LawCourt`** | 跨题全称物理不等式 `observable <= rhs` 的准入、印证、收窄、退役及可达前沿 `s*` | 跨代生长，仅凭法庭独立求值与反例演进 | 法庭自算 `observable`（绝不信自述），分层抖动加密求积 + Nelder-Mead 对抗攻击（`TOL = 0.003`） |
| **`EvolvingVerifier`（$V_t$）** | **T1** 多保真共形误差包络路由 + **T2** OS 隔离可执行品味检查器 + **T3** 校准 BT 偏好 | **代内冻结**；仅在**代际边界**凭外部信号演进 | **Consistency Ratchet**（历史人类盲测共识 `0` 回退）锁死漂移边界，升级即触发 `reproject_and_recertify` |

---

## 3. Five Core Architectural Mechanisms (巧思)

直接回应 65 篇文献综述 §4.5 与 §5 批注中的五大演化死穴：

### 3.1 Memory-as-Hooks（零提示税生命周期钩子，`src/metron/actor/memory_hooks.py`）
- **所解死穴（§5.1 `可能需要hook掉` / *MemoryTax* 2610.29823）**：把历史经验压成摘要塞进 Prompt 既交高昂记忆税、压没科学边界细节，又会因向量相似度召回引发跨前提检索碰撞（2610.25858）。
- **三道 0-Prompt-Tax 确定性钩子**：
  1. **`Pre-Solve` 支配短路与热启动数据注入（`pre_solve_hook`）**：按物理支配偏序 `coverage.dominates`（同入射切片、子频带 `[f_lo, f_hi]`、更松目标 `r_db_max`、预算 `d_allowed >= thickness`）扫描现行 `witness`。精确支配直接返回 `PreSolveHookResult(short_circuited=True, via="span_exact")`（**`0` LLM token、`0` Oracle 调用**）；电长度缩放经 `commons` 复验通过返回 `via="span_rescaled"`；未覆盖（`via="unmatched"`）则从非支配反链基 `coverage.antichain` 抽取最近邻 witness 落盘为 `work_dir/warm_start.json`，把热启动编译成纯数据而非提示词散文。
  2. **`Pre-Oracle` 红线推测前缀门（`pre_oracle_hook`）**：在消耗稀缺 `oracle_evaluate` 预算前，用演绎 `red_line` 卡（`assumptions + bound => eta > 1` 或假设谓词违例）静态门控候选解（2606.31023），违例即原地拦截并返回 `{allowed: False, reason, counterexample}`。
  3. **`Post-Episode` 写入前重验与漂移清退（`record_episode_to_substrate` + `post_solve_memory_hook`）**：入库防脏（*VerMem* 2608.03137）——通过解必经 `commons` 复算无误才写入 `witness`（绑 `commons_hash`）并交 `Court.record_attainment` 核定 `s*` 推进；失败解记为带裕量与反例频点的 `failure_region`；`commons_hash` 漂移时零提示税确定性清退旧卡。

### 3.2 Guide-Never-Command Falsifiable Skill Micro-Contracts（可证伪微契约，`src/metron/actor/skill_contract.py`）
- **所解死穴（§5.1 `依旧是不明确的`、`引导但是不命令` / *One Skill Takes Over* 2610.25064）**：散文技能不可证伪；多技能同挂导致大模型整段丢弃规则；技能先插又会挤掉默认基线预算造成负增益（`Run 5 L4`）。
- **4 段式微契约与路由归因机制**：
  - `parse_and_validate_skill_md` 强制 `<= 40` 非空行与四必填段：`when`（基于任务坐标 `k, eta, eta_frontier` 的 `eval_safe_expression` 安全布尔式）、`hypothesis`（高层探索引导，严禁 `ignore all / bypass oracle` 等盲目全局覆写）、`falsify_if`（带明确数值比较的本地快探针退订阈值）、`provenance`（至少 1 个轨迹或定律卡 ID）。
  - `select_active_skill` 在 `covered_by_memory=True` 时恒返回 `None`（`Run 6` 两族 1569 对配对证实 `U(W)` 内技能效应恰为 `0`）；在 `U(W)` 外严格互斥选出 **至多 `1` 条**最高优先级技能，以 **Append-Only（追加预算）** 语义挂载（`Run 6` 伤害对 `5 -> 0`）。
  - `attribute_skill_outcome` 执行 *SkillPlumber*（2611.25429）4 态机械归因，并映射至 `Casebook.PROBLEMS` 驱动 `Outer` 精准手术（严禁因单题噪声全局改写 `prompt.md`）：

| *SkillPlumber* 归因态 | 轨迹机械判据 | 映射 `Casebook` 病灶 | `Outer-Harness` 定向手术 |
| :--- | :--- | :--- | :--- |
| `not_triggered` | `when` 谓词未命中或无技能激活 | `skill_not_triggered` | 校准/放宽 `when` 坐标边界或为新盲区新建微契约 |
| `ignored` | `SKILL.md` 已挂载但轨迹未执行探针 | `skill_ignored_or_late_falsified` | 收紧 `hypothesis` 可执行路径与 `falsify_if` 快探针 |
| `falsified_cleanly` | 本地快探针命中 `falsify_if` 安全解绑退出 | `physics_residual_gap`（技能无过） | 保留该契约边界，转向修复局部物理代理或新建正交契约 |
| `adopted_and_helped` | 执行探针且最终通过 `TaskOracle` | `repeated_scratch_uncompiled`（满 `>=3` 次时） | 累计证据；若 `scratch/*.py` AST 同构复现 `>=3` 次则升维编译为 `Tool` |

### 3.3 Mechanical `scratch -> Skill -> Tool` Promotion Staircase & Reverse-Slimming Rule（编译阶梯与反向瘦身）
- **所解死穴（§5.1 `升级台阶比较难` / *Compile Away Uncertainty* 2610.39508）**：临时探索脚本与持久化工具之间缺少机械晋升台阶，且编译工具后若保留原散文会导致上下文膨胀。
- **AST 聚类晋升与反向瘦身闭环**：
  1. `detect_compilable_scratch_cluster` 用标准库 `ast` 对历次工作区 `scratch/*.py` 函数做 $\alpha$-归一化结构指纹哈希（零 `metron.generator` 依赖）；同一算子骨架跨 `>= 3` 个 episode 同构复现即触发工具编译。
  2. 编译产出的 `tools/<name>.py` 须保持单一职责粒度（2609.24161）、内置超时与 `NaN`/发散回退保护（2610.32555），并在 OS 隔离子进程中通过 `< 5s self_test()`。
  3. **Reverse-Slimming 铁律（`slim_skill_after_tool_compile`）**：工具落盘瞬间强制裁剪父 `SKILL.md`——删去冗长过程散文，替换为单行编译工具调用指针：

```markdown
---
skill_id: jaumann_ring_probe
title: Jaumann Two-Sheet Boundary Probe
when: k == 0 and eta > eta_cov and eta_frontier <= 1.0
falsify_if: probe_margin_db > 4.0
provenance: [law-00012, trace_g01_t02]
tools_used: [tools/jaumann_grid_scan.py]
---
## Hypothesis
Invoke compiled `tools/jaumann_grid_scan.py` (`jaumann_grid_scan(spec, warm_start)`) as an append-only probe; unbind on `falsify_if`.
```

### 3.4 Non-Elitist Incubation Pool × Paired Counterfactual Trunk Ratchet（双池孵化与配对主干棘轮）
- **所解死穴（§4.5 `容易全部不进化了` × §5.3 `防止过度防御性和pass@n`）**：严格单调门会扼杀需多步重构的“半成品踩脚石”（*SkillNEO* 2610.20926）；但降低门槛或多 seed 抽签又会放进 `pass@n` 假阳性噪声。
- **双池分治（`src/metron/kernel/archive.py`）**：
  - **严苛配对反事实主干（`ACTIVE` Trunk，`check_inner_ratchet`）**：晋升主干必须在 **同预算、同随机种子（same-budget, same-seed）** 配对反事实比较下取得严格净提升（封死 `pass@n` 彩票），且历史锚点零遗忘 `FGT == 0`、`verifier_digest` 对齐、`OOB == 0`。
  - **有界非精英孵化池（`INCUBATING` Pool，`check_incubation_stepping_stone`）**：未达主干二元翻转但满足 `OOB == 0` 且瓶颈连续裕量 `min_margin` 增益 `>= min_margin_gain`（默认 `0.25`）的分支，准入 **`max_incubating = 3` 槽位、`ttl_generations = 2` 代** 的孵化池供下代 `Outer` 继续精炼；超 `TTL=2` 代未转正者自动退役为 `STALE`。

### 3.5 Two-Timescale Phase Locking（双时间尺度跨代锁相，`src/metron/loop/generation.py`）
- **所解死穴（§4.5 `其实很难做，非常难` / *RuHarness* 2610.36826 / *Reward Hacking* 2609.28614）**：静态裁判会掉队，而同频在线改裁判会引发自评漂移坍塌。
- **快慢双尺度锁相**：代内（快尺度）`TaskOracle`、`commons` 与 `EvolvingVerifier` $V_g$ 绝对锁死（无外部信号则 $V_{g+1} = V_g$，`0` 自发漂移）；仅在代际边界（慢尺度）凭外部高保真物理残差或独立人类盲测锚点触发 $V_g \to V_{g+1}$ 编译，经 **Consistency Ratchet**（历史人类共识 `0` 回退）放行后立即执行 `reproject_and_recertify` 重认证全谱系分支。

---

## 4. Document Constitution & Asset Lifecycle State Machine

### 4.1 三介质分工与硬容量宪法
- **`.py`（确定性逻辑唯一载体）**：承载全部物理算子、定律谓词、检查器与工具；严守核心体量红线（`packs/loader.py <= 180`L、`loop/rsi_loop.py <= 250`L、`loop/sleep_consolidation.py <= 275`L、`loop/generation.py <= 275`L、`dualpack/harbor_bridge.py <= 265`L、`cli.py <= 280`L）及 `tools/*.py` `< 5s self_test()`。
- **`.md`（受限路由与可证伪软契约）**：严守 **`thin_mem.md <= 1200` 字符** 与 **`SKILL.md <= 40` 非空行（4 段完备）**；零原始 JSON/日志倾倒，零不可证伪空话。
- **`.json` / `.jsonl`（写入前校验的只追加机器账本）**：`REGISTRY.json`、`LEDGER.jsonl`、`laws.jsonl`、`VIEW.json`、`lineage.jsonl`、`casebook.jsonl` 均在落盘前强校验 schema 与物理一致性，永不手改、永不原样入 Prompt。

### 4.2 确定性版本退役与全资产状态机

```mermaid
stateDiagram-v2
    [*] --> CANDIDATE: Outer mutation + VERSE pre-check (OOB == 0)
    CANDIDATE --> ACTIVE: Paired same-seed net gain + FGT == 0
    CANDIDATE --> INCUBATING: No pass flip, min_margin gain >= 0.25 (<= 3 slots)
    CANDIDATE --> REJECTED: OOB > 0 or FGT > 0 or no margin gain
    INCUBATING --> ACTIVE: Next-gen Outer refinement passes Trunk Ratchet
    INCUBATING --> STALE: Age > TTL (2 gens) without promotion
    ACTIVE --> STALE: verifier_digest / commons_hash shift fails recertification
```

| 资产类型 | 写入/准入门（Write-Time Verification） | 试用 / 孵化态 | 正式转正条件（Promotion） | 确定性降级与软退役（Deterministic Retirement） |
| :--- | :--- | :--- | :--- | :--- |
| **Commons 定律 `L-xxxx`** | 沙箱加载 + `>=30` 样本非空洞 + 法庭自算 Nelder-Mead 攻击 `<= 1.003` | `provisional`（附法庭实测 `s*`） | 两个独立作者等价推导印证 $\to$ `established` | 合法 `counterexample` 复算超界 $\to$ `retired`（所引新词移出词表，子定律标记待重审）；或被更紧更广定律 `dominated` |
| **LawBook 卡 `law-xxxxx`** | `LawBook.add(check=...)` 经 `commons` 复验通过，打上 `commons_hash` | 无（入库即激活，`witness` 并入 `U(W)`） | 驱动 `Pre-Solve` 支配短路；破纪录时经 `Court.record_attainment` 抬升 `s*` | `commons_hash` 一变，`LawBook.retire_stale()` 追加 `retirement` 记录确定性封存旧卡（不靠相似度猜过期） |
| **Skill 微契约 `SKILL.md`** | `parse_and_validate_skill_md`（`<=40` 行 + 4 段完备 + 安全 `when`） | 随候选/`INCUBATING` 分支在线检验 | 随分支通过同种子配对主干棘轮；高频步骤收敛后升维编译 | 编译为 `tools/*.py` 时强制 **Reverse-Slimming**；分支 `STALE` 或覆盖 `< min_coverage` 时隐藏并回退 `base_v0` |
| **Tool 算子 `tools/*.py`** | `>= 3` 次 AST 同构 `scratch` 复现 + OS 隔离 `< 5s self_test()` + 容错保护 | 驻留于候选/`INCUBATING` 分支 | VERSE 0-Oracle 回放通过 + `check_inner_ratchet` 晋升 `ACTIVE` | `self_test()` 失败或新 `verifier_digest` 重投影失格时随分支标为 `STALE` |

---

## 5. Curriculum, Guardrails, Sleep Consolidation & Two-Tier Meta-Compounding

### 5.1 `2/3` Frontier + `1/3` Anchor-Twist-Tighten Escalated Consolidation Curriculum (`harbor_bridge.py`)
- **对偶证书前沿环带**：`LawBook` 的 `witness` 界定可行上集合 `U(W)`（导出纯数值组合边界 `coverage_boundary` 与切片边界 `slice_boundary`），`LawCourt` 定律界定不可行区（`eta > 1`）及实测可达前沿 `s*`（`Court.anchor` 返回 `k, eta, s_star, eta_frontier = eta / s*`）。
- **`2/3` 前沿探索（`"own"`）+ `<= 1/3` 锚定扭转加压巩固（`"consolidation_escalated"`）**：当 `VIEW` 存在历史覆盖或活跃能力格时，至多 `max_view = n_tasks // 3` 道题执行 **Anchor-Twist-Tighten** 组合升级，其余 `>= 2/3` 探索新前沿切片，导出前统一通过 `scan_hint_leaks == []`：
  1. **Anchor（踩脚石锚定）**：锚定在解题器已取得部分进展（`eta_cov > 0` 或活跃 `VIEW["cells"]` / `LawBook` witness）的组合与物理机制上，允许借助既有工具与 `warm_start.json` 向上攀登；
  2. **Twist（结构正交反同质扭转）**：相对锚点确定性扭转 **至少 1 个正交结构维度**（如 `incidence_angle_deg` `0 -> 30/45`、`metamaterials` 极化翻转 `TE <-> TM`、频带比 `f_hi/f_lo` 切换或反射指标 `r_db_max` 收紧 `1.5–2.0 dB`），并在 `(f_lo, f_hi/f_lo, r_db_max, incidence_angle_deg, polarization)` 五维归一化 L1 距离上对全部现存 `LawBook` witness 及同批任务强制 **`spec_distance(cand_spec, other_spec) >= 0.12`**——**零同质化参数克隆**；
  3. **Tighten（切片硬度跃迁）**：精确计算扭转后切片上的 `eta_cov`，将目标 `eta_tgt` 置于 `eta_cov` 严格上方（`eta_cov < eta_tgt <= s*`，或凭已验 `k = 0` 生成侧 witness 挑战 `s*`），数学保证对所有既有 `LawBook` witness 恒有 **`dominates(...) == False`**（阻断平凡记忆短路，倒逼结构迁移与工具复合）。

### 5.2 `SIM Casebook` 防重复失败与 `L0–L4` 可逆性风控
- **二阶反重复失败门**：`OuterHarnessOptimizer` 提案前按 `Casebook.PROBLEMS` 查 `archive/casebook.jsonl`，注入 `"Prior Falsified Attempts (Do Not Repeat)"` 并机械拒收与已证伪记录摘要重复的补丁；裁决后追加 `change` + `outcome`。
- **五级动作可逆性分级矩阵（`L0–L4` Reversibility Classes，2611.22075）**：

| 等级 | 动作范畴 | 风险与可逆性特征 | 强制系统门禁 |
| :--- | :--- | :--- | :--- |
| **`L0`** | 纯只读本地探测：`commons` 白盒求值、`U(W)` 支配判定、本地 `lawcourt.py check` | 完全无状态、毫秒级、`0` 外部预算消耗 | 零开销自由放行 |
| **`L1`** | 瞬态工作区写入：`scratch/*.py`、`warm_start.json`、`candidate.json` | 单题沙盒内完全隔离，任务结束快照归档即销毁 | 越界监控（`OOB == 0`）+ 单脚本 `<= 45s` 限时 |
| **`L2`** | 限额预算与试用态：`oracle_evaluate`、`LawBook` 写卡、`INCUBATING` 池准入 | 消耗稀缺评测配额或孵化槽位，可按规则确定性退役 | `pre_oracle_hook` + MCP 硬账本 + 写前 `check()` + `TTL=2` |
| **`L3`** | 跨代持久权威态：`ACTIVE` 主干、休眠嫁接/Meta 晋升、$V_{g+1}$ 升级、`s*` 刷新 | 改变跨代全局主干/底座策略或公共物理尺子 | 配对主干棘轮（`FGT==0`）/ 0-Oracle 反例边界门 / Consistency Ratchet |
| **`L4`** | 不可逆公理核：修改 `kernel/archive.py` TCB、封存预注册或 `packs/*/private` | 触及评测公信力与物理隔离根基，不可由 Agent 自撤回 | **对全体 Agent 物理只读锁死**，仅限人类架构师审批变更 |

### 5.3 Sleep Consolidation × Two-Tier Meta-Compounding (`src/metron/loop/sleep_consolidation.py`)
- **双层复利解耦（Two-Tier Compounding）**：
  - **Tier 1 域内密度复利（Intra-Domain Density Compounding）**：域专属分支（`sub_g*_<domain>`）、`LawBook`（`U(W)` / `red_line` / `failure_region`）与物理特化 `SKILL.md` / `tools/*.py` 沿同域扭转前沿持续加密物理覆盖与窄域战术包络；
  - **Tier 2 休眠期 AST 解耦 `Domain -> Base Meta` 晋升 + `Casebook -> Outer` Signal-3 内省**：面向异构人类真实科学任务（跨域迁移时具体物理方程不共享），休眠期以 `is_domain_agnostic_meta_asset` 执行 AST + 标识符去耦审计（硬拒 `tmm`、`rozanov`、`ferrite`、`foam`、`mpp`、`pec_backed`、`rigid_backed`、`court_adapter`、`rf_absorber`、`acoustic_materials`、`skfem` 等域耦合符号，放行代理残差校准、活跃角点极小极大筛查、预算配速搜索与裕量投影等通用算子），将跨 `>= meta_min_families`（默认 `2`）个域族实证生效的算子直接晋升至 `inner_harnesses/base_v0/tools/`（新异构域开箱自动继承），同时汇总跨任务 `Casebook` 高频病灶供 Signal-3 `Outer` 元演化内省。
- **增量水位线 + 迟滞冷却动态触发器（Delta-Event Watermark + Hysteresis Cooldown）**：
  - `SleepWatermarkState`（持久化于 `archive/sleep_state.json`）仅追踪距上次休眠 `last_sleep_gen` 的**净增量事件**（绝不对静态技能总数反复触发）；`should_trigger_sleep(gen_index, state, cfg)` 在满足冷却下界 `gen_index - last_sleep_gen >= min_gap`（`2`）的前提下，当且仅当 **复利增量就绪**（新增 `>= 1` 次带 `scratch/*.py` 的惨胜、或 `>= 2` 个可嫁接 `INCUBATING` 分支/可合并窄技能、或 `>= 1` 个跨域 Meta 候选）、或 **技术债增量就绪**（`>= 2` 个僵尸零触发/净证伪技能或无引用死工具）、或达到心跳上界 `gen_index - last_sleep_gen >= max_gap`（`5`）时触发，休眠后清零增量水位并更新 `last_sleep_gen`——**零抖动（Zero Thrashing）、零饥饿（Zero Starvation）、零魔法浮点权重**。
- **四步零/低 Oracle 休眠整合流水线（`run_sleep_consolidation`）**：
  1. **Step 1 — `0`-Oracle Ledger Pruning & Antichain `O(1)` Anchor Compaction**：将连续 `>= zombie_window_gens`（`2`）代零触发的僵尸技能、零助益且多次证伪/忽略（`>= 2`）的净负技能及零引用的死 `tools/*.py` 移入 `stale/`；用 `coverage.antichain` 将历史 `anchor_tasks` / `LawBook` witness 压缩至 `<= max_anchors`（`4`）个最紧非支配前沿代表，锁定后续棘轮验证开销为 `O(1)`。
  2. **Step 2 — Pyrrhic-Victory `0`-Oracle `scratch -> Tool` Distillation**：扫描上次休眠以来高代价惨胜轨迹（`passed == True` 且 `calls_used >= ceil(0.7 * max_calls)`）中的 `workspace_snapshot/scratch/*.py`，将可复用函数封装自检并在隔离子进程通过 `< 5s run_asset_self_test` 后直接蒸馏为 `tools/<name>.py`（`0` Oracle 消耗），同步对关联 `SKILL.md` 执行 `slim_skill_after_tool_compile` 反向瘦身。
  3. **Step 3 — Orthogonal Branch Grafting & Failure-Region-Guarded Narrow-Skill Envelope Merge**：将活跃 `INCUBATING` 分支中无命名冲突且自检通过的 `tools/*.py` 与 `when` 谓词互斥的 `SKILL.md` 正交嫁接至整合主干；对共享 `tools_used` 或标题词干的 `>= 2` 条窄 `SKILL.md` 构造并集包络 `when = "(w1) or (w2)"`，**仅当**对 `LawBook` 全部 `failure_region` 规格做 `0`-Oracle 边界复核均不误放行已知失败区时才予合并。
  4. **Step 4 — AST Domain-Decoupled Meta Promotion & Outer Introspection**：将跨 `>= 2` 个域/类别实证通过且满足 `is_domain_agnostic_meta_asset` 的通用工具晋升入 `base_v0/tools/`，输出 `Casebook` 跨任务病灶分布摘要赋能 Signal-3 `Outer` 内省，并重置增量水位线。

### 5.4 官方入口与端到端回归验证
```bash
# 运行三域多代统一闭环干跑 (2/3 Frontier + 1/3 Anchor-Twist-Tighten + Guarded Hysteresis Sleep Consolidation)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m metron.cli generation --domain metamaterials --generations 3 --tasks-per-gen 3 --dry-run
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m metron.cli generation --domain acoustics --generations 3 --tasks-per-gen 3 --dry-run
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m metron.cli generation --domain pde_topology --generations 3 --tasks-per-gen 3 --dry-run

# 运行全量回归与硬隔离审计套件（含三域 LawCourt 逐字节一致性、AST 单向隔离、休眠整合与 v5.1 结构升级验证）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/
```

---

## 6. `v5.1` Seven Structural Upgrades Summary

| 升级项 | 核心模块 | 结构化机械机制 |
| :--- | :--- | :--- |
| **1. 声明式类型化偏序与对称协议 + 三域逐字节一致 `LawCourt`** | `src/metron/dualpack/poset.py` · `packs/pde_topology/public/` | `PosetSpec`（`AxisRule`: `exact` / `interval_contain` / `leq` / `geq`）泛化支配覆盖 `U(W)`、反链基、归一化距离与对称缩放；`pde_topology` 配备逐字节一致 `lawcourt.py`/`quad.py`、变分算子适配器与已印证 Wiener/Hele-Shaw 连续统物理界（`L-0001`, `L-0002`）。 |
| **2. 去噪 AST 结构反统一 + 现场 I/O 追踪与类型化 `TOOL_ABI`** | `src/metron/actor/tool_synthesis.py` | 剥离 `print`/`logging`/`assert`/docstring 噪声计算结构骨架指纹；跨轨迹变化的数值常量自动提参为带默认值的关键字超参；从 `.metron_tool_io.jsonl` 与 AST 调用点抽取真实回放探针并生成 `TOOL_ABI` 头与超时/`NaN` 守卫。 |
| **3. 连续超盒（`HyperBox`）DNF 布尔代数与失败区域局部挖除** | `src/metron/verifier/box_algebra.py` | 以连续区间与离散集合的 `HyperBox` DNF 代数替代有限离散采样，精确判定 `are_predicates_disjoint`、吸收化简并集包络，并在 `merge_with_failure_carving` 中对单侧未证伪失败点做局部空洞挖除而非整包拒收。 |
| **4. 三级推测验证瀑布 + T1/T2/T3 因子化信号路由** | `src/metron/loop/oracle_cascade.py` · `generator/blackbox_mcp.py` | 串联 `Red-Line (0-Oracle)` $\to$ `HarborFidelityRouter (Conformal LF SAFE_REJECT_LF + 在线校准)` $\to$ `TaskOracle (HF)`，同步记录 `lf_calls_saved` 并接入 `actor/router.py:route_from_certificates`。 |
| **5. Micro MAP-Elites QD 孵化池 + 顺序配对确认 + 反事实 LOO 审计** | `src/metron/kernel/qd_pool.py` · `kernel/archive.py` | 按行为生态位 `niche_key` 做槽内精英选优与跨槽多样性保留；支持多生态位提案、顺序配对确认棘轮（`check_sequential_paired_ratchet`）及休眠 Step 1 反事实留一法（`audit_counterfactual_loo_free_riders`）清退搭便车技能。 |
| **6. 双向 `Solver Claim -> Phase 6 沙箱法庭 -> 自动 Red-Line` 闭环 + 混合对抗攻击** | `src/metron/dualpack/gen/claim_court.py` · `packs/*/public/scripts/lawcourt.py` | `lawcourt.py:_attack` 升级为 Halton 准蒙特卡洛覆盖 + `L-BFGS-B` 平滑梯度攻击 + `Nelder-Mead` 折点精修（三域逐字节一致）；解题器 `claims/*.py` 在 Phase 4 延迟登记、Phase 6 `SandboxedModule` 审理落盘并自动回灌 `LawBook` `red_line`。 |
| **7. 语义 AST/DNF 补丁指纹 + 上下文强盗（`UCB1`）病历手术路由** | `src/metron/evolution/casebook_router.py` · `evolution/outer_harness.py` | `compute_semantic_patch_signature` 对 Python 工具（去噪 AST 骨架）与 `SKILL.md`（规范化 DNF `when` + `falsify_if` 关系签名）生成重命名不变摘要，零 Oracle 拦截等价改写死胡同；`CasebookBanditRouter` 基于历史成败用 `UCB1` 自适应切换外层手术算子。 |

---

## 7. `v5.2` Six Production & Paradigm Elevations Summary

| 拔高方向 | 核心模块 | 落地机制 |
| :--- | :--- | :--- |
| **1. 内核/容器硬沙盒 + 多后端运行时 + 测试时算力路由** | `src/metron/core/agent_runtime.py` · `actor/inner_templates.py` | `SandboxPolicy` 自动调度 Docker / macOS Seatbelt (`sandbox-exec` SBPL 封锁密封路径与外网) / Linux Bubblewrap / `host_strict`；`audit_command_for_escape` 与 `audit_workspace_symlinks` 封堵路径穿越、混淆逃逸与越界软链接；`AgentBackend` 协议解耦 Codex CLI 与任意模型后端；`route_test_time_compute` 按难度与工具覆盖按需路由 `fast / balanced / frontier` 推理算力。 |
| **2. Live 无侵入现场 I/O 探针 + 持久共形 `(LF, HF)` 校准** | `src/metron/actor/live_probes.py` · `generator/blackbox_mcp.py` | `install_scratch_io_probe` 注入零依赖 `sitecustomize.py`，自动记录 `scratch/*.py` 真实入参/输出至 `.metron_tool_io.jsonl` 供 AST 反统一回放；`PersistentConformalCalibrator` 跨代/跨进程持久化 `(LF, HF)` 残差并与 `blackbox_mcp.py`（`--low-fidelity-py` / `--conformal-state-json`）实时同步，让真实 LLM 直接触发 `SAFE_REJECT_LF` 零 HF 拦截。 |
| **3. 跨题失败聚类综合 + QD 语义杂交与双亲联合零遗忘棘轮** | `src/metron/evolution/crossover.py` · `loop/oracle_cascade.py` | `synthesize_batch_failure_clusters` 对比同批失败/通过任务生成结构化差分根因简报，抑制单题过拟合；`select_crossover_parents` + `stage_crossover_parents` 面向多生态位冲突修改提供双亲只读上下文与 diff，`check_crossover_joint_ratchet` 强制对双亲获胜题与锚点同步 `FGT == 0`。 |
| **4. 可演化求解控制流图（`SolverGraph`）与阶段级瓶颈归因** | `src/metron/actor/solve_graph.py` · `evolution/outer_templates.py` | 以声明式 `SolveGraphSpec` 刻画多阶段科学搜索拓扑（`coarse_explore -> sensitivity_screen -> local_refine -> boundary_check`），TCB 校验器在 `VERSE` 0-Oracle 门禁强制 DAG 无环、预算份额 `<= 1.0`、扇出 `<= 4`；`execute_solve_graph` 与 `attribute_phase_bottleneck` 将 *SkillPlumber* 延伸至阶段级控制流诊断并映射 `Casebook.PROBLEMS`。 |
| **5. 非参数/离散开放科学 `EpistemicAdapter` 与机器校验引理** | `src/metron/dualpack/epistemic_adapter.py` | 泛化 `PosetSpec` 与 `LawBook` 至非参数开放科学域，提供 `VerifiedLemma` 门控与两个内置参考适配器：`AlgorithmicKernelAdapter`（复杂度/内存偏序 + $n\log_2 n$ 信息论红线与基数排序规约）与 `MolecularGraphAdapter`（纯 Python SMILES 图解析、桥边可旋转键与价态守恒/Lipinski 红线）。 |
| **6. 统一经济账本 + 可复现消融矩阵 + 零外链 SVG/HTML 仪表盘** | `src/metron/loop/telemetry.py` · `pipelines/run_generation.py` | `EvolutionTelemetryLedger`（`archive/telemetry.jsonl`）按代统计 HF 调用、LF/红线/`U(W)` 节省率、估算 USD 成本与单位成本前沿推进效率；支持 `run_generation.py --ablation --export-dashboard` 一键运行多臂消融并导出零 CDN、XML 校验内联 SVG 的自包含 HTML 演化仪表盘。 |
| **7. 原则性异质性注入与按需 Challenger Agent（`Normal Science -> Paradigm Shift`）** | `src/metron/evolution/heterogeneity.py` · `loop/oracle_cascade.py` | 仅在可审计的停滞或同质化信号触发时（`STAGNATION_PARADIGM_SHIFT` / `SURGERY_DEADLOCK` / `NICHE_MONOCULTURE`）按需注入认知异质性：重定向至 `claims/*.py` 新界发现或拉起空白 `base_v0` / 异构后端 **Challenger Agent** 与停滞主干执行同种子配对对决，经同一 `FGT == 0` 棘轮破局而不引入任何退化。 |
| **8. 外部 `BYO-Task` 代码产物任务流 + 通用元坐标 Zero-Shot 迁移** | `src/metron/core/external_tasks.py` · `actor/meta_coords.py` | 支持 `--task-stream` 零 `LawCourt` 直接消费任意外部 Harbor 任务池及可执行 `solution.py` 代码产物；9 维通用元坐标打通休眠 Step 4 跨多域 `base_v0` 元技能晋升，实现全新 OOD 域第 1 代 Zero-Shot 生效。 |
