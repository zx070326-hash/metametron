# METRON

**Three-Layer Domain-Agnostic Epistemological Metrology Kernel & Two-Substrate Continual Outer-Harness for Self-Tooling Scientific Design, Verified Tool-Evolution RSI, and Long-Horizon Continual Benchmarks.**

Status: `v0.7.2`（Saturated Architecture + Live-Hardened Zero-Glue Evolve）· 2026-11-28 · Layer 1 认识论与全谱系/随机/声明式/严格扰动计量内核 + Layer 2 双基质多目标 `Outer-Harness`（含 `llm_driver.py`、元数据定量路由、超时感知选代门、Train/Val 分层预算与 `metron evolve`）+ 6 个跨物理域 `DomainPack`（5 计算力学 + 1 多波段电磁光子-光热-EMC）+ 6-Stage Continual Scientific Ladder（Core / MCP / Outer 经 AST 测试强制 0 领域耦合，155/155 回归全绿）

---

## 三层统一架构定位（Metron v0.7.1）

1. **Layer 1 · Scientific Epistemology & Metrology Kernel**（`src/metron/core/`、`src/metron/mcp/`、`src/metron/domains/`、`src/metron/cli.py`）
   - 写入点 P1 准入膜与 12 文件完整 `zone_c_digest`；内容寻址不可变统一账本（`JournalStore`，含 `outer_generations` / `outer_failed_mutations` 溯源表与 Day-1 Episodic Trace）；只读 `0444` 沙箱子进程池（`ToolWorkerPool`）；Zone C 秘密加盐 **Tier 0/1 全谱系 `ToolKind` 检定**（`FORWARD_SOLVER` / `DIFFERENTIABLE_SOLVER` + `SURROGATE` Axis-C 覆盖率/锐度/完备性 + `OPTIMIZER` / `COMPILER` 确定性与硬可行性保持）；**增量 Delta-Envelope 标定**（`expand_envelope`、`tool_qualify(..., incremental=True)`）；**Core 原生声明式 `spec.constraints` 校验（`v0.7.1`）**（9 种算子，Track A `spec_amend` 无需改 `DomainPack` 且保持 `zone_c_digest` 比特级不变）；**严格 `CORE_F05` 扰动硬约束传播（`v0.7.1`）**（默认阻断任一扰动变体的 `EXACT`/`THRESHOLD` 硬违背，防高标量保留率掩盖边缘违规）；**原生随机计量与统计显著性**（`is_stochastic`、replicate-aware 缓存、`metric_stderr`、`n_replicates`、`z * combined_stderr` 闸门）；**跨任务共享 `ZoneBToolLibrary`**（规范 `tool_digest` 校验 + 实时吊销传播）；沙箱限定 `--candidate-root` + `candidate_path`；带外人类授权闸门（`role="agent"` **严格保持 18 个原语，0 膨胀** vs `role="scientist"` 22 原语 / CLI）；以及多保真残差导出（`export_multifidelity_residuals`）。
2. **Layer 2 · Two-Substrate General `Outer-Harness`**（`src/metron/outer/`）
   - 将持续演化内层框架 $H_k$ 收敛为 **`Code`**（Zone B 合格工具、`code/lib/*.py`、`code/solve.py`）+ **`Context`**（`episodic.jsonl`、选择性触发卡 `triggers/`、硬封顶 `2000` 字符 `always.md`）双基质。
   - 集成**两级闸门摊销**（廉价确定性 `pre_gate_fn` + `lightweight_episodic`）、瓶颈路由单因子棘轮、计量离线新陈代谢（`metabolism_prune` + `metabolism_sink`）、长周期硬回归指标（`FGT` / `BWT` / `FWT` / `Cumulative CPG`）、**多目标 `ParetoArchive` 前沿档案**（`archive.py`）、**可组合多角色 `solve.py` 编排原语**（`orchestra.py`：`RoleBudgetLedger` + `StageSpec` + `run_staged_orchestra`）、**主动 `CORE_F06` 多保真采集与残差闭环**（`multifidelity.py`），以及 **`v0.7.1` 零胶水通用闭环驱动**（`llm_driver.py`：`CLIExecSolverAdapter` / `CLIExecMetaProposer` / `run_automated_outer_loop` 与 `metron evolve` CLI）。同一引擎无缝驱动任意 `DomainPack`（`MetronDomainTaskEnv`）与通用任务流（`GenericStreamTaskEnv`）。
3. **Layer 3 · Compounding Scientific Capital & Reality-Driven Discovery**
   - 通过 `ZoneBToolLibrary` 实现跨任务、跨 LLM 底座（`Codex <-> Claude <-> Gemini`）的可验证代码资本复利；通过 `export_multifidelity_residuals` → `MultiFidelityResidualDataset` → `diagnose.py` 将高保真分歧（`CORE_F06`）自动路由为残差代理/物理求解器 V2 升级；并经 `export_sdpo_record` 导出 Stage-2 `SDPO / OPSD` 特权反馈 JSONL。

---

## 六大模块架构（克制命名、AST 强约束零领域耦合）

| 模块 | 定位 | 内部组成（真实代码路径） |
|---|---|---|
| **Metron Core** | Layer 1 领域无关认识论、工具库与权限底座 | `types.py`、`digest.py`（12 文件 `core_zone_c_files()`）、`journal.py`（Append-only + `zone_c_salt` + 封存锚点 + 统一 `outer_generations`/`outer_failed_mutations`）、`tool_library.py`（`ZoneBToolLibrary`）、`admission.py`、`authority.py`、`harness.py`（声明式 `spec.constraints` + 严格 `CORE_F05` + 随机 `n_replicates` + `export_multifidelity_residuals`）、`mcp/server.py`（`agent` 18 原语 + `candidate_path` / `scientist` 22 原语）、`cli.py`（8 子命令含 `evolve`） |
| **Metron Assay** | AI 自造工具全谱系反作弊计量检定台 | `qualify.py`（动态加盐 Tier 0/1、`FORWARD`/`DIFFERENTIABLE`/`SURROGATE` Axis-C/`OPTIMIZER`/`COMPILER`、增量 `expand_envelope`、`REVOKED_OUT_OF_ENVELOPE`）+ `sandbox.py`（`0444` 物化 + 隔离 `ToolWorkerPool`） |
| **Metron Ratchet** | Layer 1 有界工具演化 RSI 引擎 | `rsi.py`（Trace 锚定、Qualification-Before-Benchmark、Freeze Chronology、账本反查指标/标准误/成本、统计显著性闸门、回滚实时吊销） |
| **Metron Outer** | Layer 2 双基质多目标持续演化外层框架 | `src/metron/outer/`：`bundle.py`、`protocol.py`（`GenericStreamTaskEnv` / `MetronDomainTaskEnv` + `multifidelity_residuals`）、`metrics.py`、`diagnose.py`、`metabolism.py`、`archive.py`（`ParetoArchive`）、`orchestra.py`（`RoleBudgetLedger`/`run_staged_orchestra`）、`multifidelity.py`（`ActiveAcquisitionPolicy`/`MultiFidelityResidualDataset`）、`engine.py`、`llm_driver.py`（零胶水外部 CLI 适配与自动演化循环） |
| **Metron Bench** | 科学家三轨介入、顶刊五铁律与持续科学阶梯 | `scientist.py`（三轨介入 + 封存 `anchor_id` + 随机 `z * combined_stderr` + 多保真 `CORE_F06`）+ `benchmarks/ablation_suite.py` + `benchmarks/run_scientific_ladder.py`（6-Stage Ladder）+ `benchmarks/colab_highfid_audit/` + `benchmarks/colab_photonic_rcwa/` |
| **Metron Packs** | 可插拔物理领域包（换包 Core/Outer 改 0 行） | `spi.py`（含 `is_stochastic`、`run_tier0(..., seed)`）+ `domains/*`（5 个计算力学顶刊领域包 + 1 个多波段电磁光子-光热-EMC 领域包） |

---

## 已验证的 6 个跨物理领域包与核心实证里程碑

### 1. 六大物理领域包（Track S 同约束、零 Waiver）与独立 Colab 高保真复核

| Pack ID | 对应顶刊 / 物理体制 | 核心实测结果与独立高保真复核 |
|---|---|---|
| `structural_truss_2d` | 2D 悬臂桁架静力学 + 欧拉屈曲 | 柔度 **-37.51%**、最坏扰动 **-37.51%**、应力比 **-60.66%**、屈曲安全系数 **+80.03%** |
| `sponge_lattice_nm2021` | **Fernandes & Bertoldi, *Nature Materials* 2021** · 2D 玻璃海绵梁框架屈曲 | 1D 梁基线临界应力 **+54.82%**（盲测 `codex1` 自造 77 行伴随求解器达 **2.41×**）；独立 Colab **2D 实体连续体 `Gmsh`+`CalculiX`（43k–52k `CPE6` 线性 + Neo-Hooke NLGEOM）** 复现论文基线至 `1.04%` 并确认 **`2.27×`**（按不同体积口径 **`2.14×–2.31×`**）真实增益，同时捕获厚杆剪切与模态聚集 snap-back 等 4 项 1D 梁盲区 |
| `truss_3d_pnas2022` | **Bastek & Kochmann, *PNAS* 2022** · 3D 周期 Timoshenko 梁 $6\times 6$ 均匀化 | 刚度张量 `tensor_nrmse` **-58.6%**、最坏 `±3%` 扰动 **-49.5%**、相对密度反轻 **2.1%** |
| `scale_rich_nature2026` | **Both, Portela, Barabási et al., *Nature* 2026** · 多尺度网络与 L5 断杆容忍 | 比刚度 **+176.02%**、应力去局域化 **+138.13%**、最坏断杆/偏载比刚度 **+221.13%** |
| `difflex_nm2024` | **Bordiga & Bertoldi, *Nature Materials* 2024** · 2D 瞬态非线性动力学 | 能量聚焦 **+5.84%**（较初态 **5.29×**）、最坏扰动 **+5.72%**、目标能量比 **+23.18%**；独立 Colab **官方未修改 64-bit JAX `DifFlexMM`** 全量 21 次评估复核确认全部指标超越（平均数值差异 **`0.0056%`**） |
| `multiband_photonic_emc` | **跨学科非力学多波段物理** · 可见光结构色 (`380–780 nm`) + 太阳光反射 (`0.28–2.5 μm`) + 热红外发射 (`2.5–25 μm`) + 射频 EMC (`0.08–6 GHz`) | 零修改 Core/MCP/Outer 接入；v1→v2 经人类三轨介入将堆叠从 `15L/4M` 极简至自二向色 `Ag(60)/Al(100)+pPDMS(0.60)` **`4L/3M`**（`-73%` 层数、0 DBR、`SE=60.32 dB`）；v3 经 Colab T4 独立 `tmm`/`grcwa`/`torcwa` 平面复核至 **`1.18×10⁻¹³`–`1.90×10⁻⁷`**、74 组真实 3D RCWA 超原子揭示固态超原子物理硬墙（严守 `R≥80%` 仅 `3.74%` sRGB）并量化真实室温发色团阶梯（商业染料 `21.6%` → J-聚集体 **`64.1%–89.9%` sRGB**，`R_sol≥80.2%`，`ΔE_00≤1.83`）；Minimax `v3-Robust-5L (2.5 nm Al2O3)` 在新版 v0.7.1 严格 `CORE_F05` 下 `0` 扰动违背 `ADMITTED`（旧版 `v2-A` 现场被拦）并导出真实 `CORE_F06` 残差集 |

### 2. 跨底座迁移、通用持续流与 6-Stage 科学阶梯里程碑
- **测试套件与零耦合保障**：全仓 **`155/155`** 项零缓存自动化测试全绿（含 v0.4–v0.7.2 红队越狱、全谱系计量、随机显著性、声明式约束、严格 `CORE_F05`、定量 postflight 代码路由、超时感知选代门、分层预算与 `metron evolve` 套件），`tests/test_domain_isolation.py` 严格守门 Core / MCP / Outer 0 领域耦合。
- **跨底座可执行工具迁移实况盲测（`v0.5.1` `--candidate-root` + `candidate_path`，`OOB = 0`）**：将 `gpt-6.1-sol` 在 `3×3` 上锻造的合格伴随求解器零重标定迁移至 `gpt-6.1-terra` 求解未见 `4×4` 任务，**`terra_metron_tool_transfer` 取得官方 Zone C Track S `ADMITTED` `0.013801`（`2.84×`，距 `sol` 仅 `0.36%`），且仅耗 `12/30` 次参考裁判调用（为 `sol` 的一半）**；同期 `Cold Start` 与 `Text-Only` 均未通过（[summary.md](runs/cross_backbone_transfer_v051/summary.md)）。
- **6-Stage Continual Scientific Ladder（`benchmarks/run_scientific_ladder.py`）**：串联 `L1_clean_buckling_3x3` → `L2_topology_shift_4x4`（零样本迁移 + 扩域）→ `L3_hidden_physics_L1`（隐含制造偏差触发 `CORE_F06`）→ `L4_multifidelity_mirage`（对齐 CalculiX 2D 连续体盲区的多保真防海市蜃楼门）→ `L5_stochastic_noisy_oracle`（异方差带噪裁判）→ `L6_cross_physics_transient`（跨物理零遗忘迁移 `FGT == 0`）。
- **领域无关通用任务流压力测试**：`ContinualSkillBench` Pilot-24（`Finance-12` + `Math-12`）验证 `src/metron/outer/` 零领域耦合与 **`18.2×` 更精简上下文**（`806` vs `14,685` 字符）及 3 个实况 `code/lib/` 下沉模块（[runs/INDEX.md](runs/INDEX.md)）。

---

## 诚实适用范围声明（Honest Scope Statement）

- **已充分验证**：Layer 1 认识论与安全边界、全谱系 `ToolKind` 检定、增量 Delta-Envelope 标定、跨任务 `ZoneBToolLibrary`、Core 原生声明式 `spec.constraints` 与严格 `CORE_F05` 扰动可行性门、原生随机计量与统计显著性（合成带噪包 + Ladder L5）、Layer 2 `ParetoArchive` / `orchestra.py` / 主动 `CORE_F06` 闭环 / 零胶水 `llm_driver.py` 与 `metron evolve`（已在 A/B/C 三大场景共 **134 条真实 `codex1` LLM 轨迹、`OOB = 0`** 下完成双真 LLM 实况压力评测，详见 [runs/INDEX.md](runs/INDEX.md)，并已于 `v0.7.2` 修复实测暴露的定量 postflight/`CORE_F05` Route-6 锁死、超时感知选代门与诚实重试计费、Train/Val 分层预算与 `ZoneBToolLibrary` 预载提示及就地 `code_lib` 升级引导）、以及 **6 个跨学科物理领域包**（5 计算力学 + 1 多波段电磁光子-光热-EMC，均含独立 Colab 高保真 JAX / CalculiX / 3D RCWA 复核）。
- **开放前沿（不提前宣称已攻克）**：基于 `v0.7.2` 分层预算与超时感知选代门重跑新一轮干净双真 LLM 论文主表、化学/分子/湿实验自动化领域包接入、以及 Stage-2 `SDPO / OPSD` 权重自蒸馏 2×2 消融。

---

## 快速验证与使用

```bash
# 1. 运行全仓测试（155 项零缓存全绿：零耦合 AST + 红队 + 6 物理域 + Outer-Harness + v0.7.2 全套件）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider

# 2. 验证 6-Stage Continual Scientific Ladder（零 LLM 确定性全链路核验）
.venv/bin/python benchmarks/run_scientific_ladder.py --verify-ladder

# 3. 运行端到端自造工具 + 计量检定 + 有界 RSI + Track S 演示与四轴消融套件
.venv/bin/python examples/e2e_self_tooling_rsi_demo.py
.venv/bin/python benchmarks/ablation_suite.py

# 4. 启动带沙箱路径与共享 Zone B 工具库的 MCP 服务、带外治理与零胶水 Outer-Harness CLI
.venv/bin/metron domains
.venv/bin/metron mcp --workspace /tmp/ws --domain sponge_lattice_nm2021 --candidate-root /tmp/work --tool-library /tmp/shared_tools.sqlite
.venv/bin/metron library list --tool-library /tmp/shared_tools.sqlite
.venv/bin/metron library promote --workspace /tmp/ws --tool-library /tmp/shared_tools.sqlite --tool-digest <tool_digest>
.venv/bin/metron authority list --workspace /tmp/ws
.venv/bin/metron evolve --domain sponge_lattice_nm2021 --spec <spec.json> --workspace /tmp/evolve_ws --dry-run
.venv/bin/metron host-export --target /tmp/my-metron-project --host claude --domain sponge_lattice_nm2021
```

---

## 文档与实证索引

| 文档 | 职责 |
|---|---|
| [docs/CORE_ARCHITECTURE.md](docs/CORE_ARCHITECTURE.md) | `v0.7.1` 三层饱和架构、12 文件 Zone C、`ZoneBToolLibrary`、声明式约束、严格 `CORE_F05`、18 原语 MCP 与 Layer 2 `Outer-Harness` |
| [docs/QUALIFICATION_PROTOCOL.md](docs/QUALIFICATION_PROTOCOL.md) | **Metron Assay** 全谱系 `ToolKind` 计量协议、Axis-C 不确定度门、增量 Delta-Envelope、严格 `CORE_F05`、随机统计显著性与 Fault Schema |
| [docs/RSI_CONTRACT.md](docs/RSI_CONTRACT.md) | **Metron Ratchet & Outer** 单因子棘轮、两级闸门摊销、`ParetoArchive`、`orchestra.py`、零胶水 `llm_driver.py`、计量新陈代谢与 `SDPO/OPSD` 归因 |
| [docs/BENCHMARK_AND_SCIENTIST.md](docs/BENCHMARK_AND_SCIENTIST.md) | **Metron Bench** 科学家三轨介入、顶刊五铁律、多保真 `CORE_F06` 与跨底座迁移评测规格 |
| [docs/METRON_NEXT_EVOLUTION.md](docs/METRON_NEXT_EVOLUTION.md) | v0.3 安全与认识论深度红队审计报告（v0.4–v0.7.1 硬化封口溯源） |
| [docs/PAPER_SURVEY.md](docs/PAPER_SURVEY.md) | 30 篇 2018–2026 顶刊论文系统调研与 `burnt_dev` / `sealed_challenge` 分层 |
| [runs/INDEX.md](runs/INDEX.md) | 全仓保留实验证据、高保真 Colab 复核、跨底座实况盲测、多波段光子 v1–v3 与 `ContinualSkillBench` 总目录 |
| [runs/cross_backbone_transfer_v051/summary.md](runs/cross_backbone_transfer_v051/summary.md) | `gpt-6.1-sol -> gpt-6.1-terra` 实况 OS 沙箱跨底座可执行工具迁移报告（官方 `ADMITTED` `2.84×`、`12/30` 裁判调用） |
| [runs/colab_highfid_audit/summary.md](runs/colab_highfid_audit/summary.md) | 官方 JAX `DifFlexMM`（`0.0056%`）与 2D 实体连续体 `Gmsh + CalculiX`（`2.27×`）独立高保真复核报告 |
| [runs/multiband_photonic_emc_v3/summary.md](runs/multiband_photonic_emc_v3/summary.md) | 非力学多波段电磁-光热-EMC v3 报告：Colab T4 3D 全波 RCWA 审计、真实发色团阶梯、Minimax `AlOx` 鲁棒版与 `CORE_F05`/`CORE_F06` 实测 |

---

## 协作与写入权限说明（Collaboration & Write Access Policy）

- 本仓库为 **公开仓库（Public Repository）**，欢迎自由浏览、引用与复现全部代码、计量协议与实验报告。
- **写入权限须由仓库所有者邀请授权（Write Access by Invitation Only）**：向 `main` 分支直接推送（Direct Push）或协作者写入权限仅限仓库所有者 `@zx070326-hash` 主动发出 GitHub Collaborator 邀请授权；未获邀请的外部贡献者可通过 **Fork + Pull Request** 或提交 **Issue** 参与讨论与代码审阅。
