# 领域无关自造工具全谱系计量检定协议（QUALIFICATION_PROTOCOL）

Status: `v0.7.1` · 2026-11-28 · Zone C 通用计量核心（`src/metron/core/{qualify,sandbox,tool_library,harness,scientist,rsi}.py`；具体公理考题与参考裁判由各 `DomainPack` 注入）

---

## 1. 核心问题：如何让 AI 自造工具变得“科学可信”？

允许宿主 Agent 按需自造专用求解器、可微伴随引擎、带不确定度代理模型、优化器或构造编译器时，最大风险是**循环自证幻觉**（用有 bug 的自造工具算出漂亮数字并自我宣布成功）。

本协议将每个 AI 自造工具视为一台**待计量院检定的新仪器**：Harness 不替 Agent 写工具，而是强制任何想进入可信证据链的工具在**隔离只读沙箱**中通过**分级独立计量检定**，获取绑定 `tool_digest`、`zone_c_digest`、`validity_envelope` 与实测误差/校准指标的有限准入证书（`QualificationCertificate`）。

---

## 2. 四元规范身份哈希与内容寻址只读沙箱

任何进入计量或评估的对象必须绑定四元不可变身份哈希（防交接失真、TOCTOU 篡改与跨版本漂移）：

1. **`candidate_digest`**：由 `DomainPack.canonicalize` 产出的规范候选字节哈希。
2. **`spec_digest`**：冻结的任务目标、物性/环境参数与带 `EvidenceSource` 硬约束的规则哈希。
3. **`tool_digest`**：内容寻址工具身份哈希 `content_digest({name, version, domain_pack_id, kind, callable_name, validity_envelope, sha256(source_code)}, prefix="tool")`；工具运行永远从 SQLite `source_code` 原子物化为只读 `0444` 文件（`.tool_cache/<safe_digest>.py`），经 SHA-256 核验后在 **`ToolWorkerPool`** 隔离进程（阻断 `metron.*` 导入、SQLite 读取、越界写盘、子进程、网络与 `ctypes`）中执行，绝不执行可变磁盘路径。
4. **`zone_c_digest`**：覆盖 Core 全部 12 个 Zone C 模块（含 `tool_library.py`、`qualify.py`、`sandbox.py`、`harness.py`）与当前 `DomainPack` Zone C 文件的完整版本哈希。

---

## 3. 全谱系 `ToolKind` 三级递进计量检定（Tier 0 → Tier 1 → Tier 2）

自造工具经 `tool_register` 登记后初始态为 `UNQUALIFIED`（强制声明非空且覆盖 `DomainPack.required_envelope_keys()` 的有限数值 `validity_envelope`）。Zone C 使用持久化于 `zone_c_meta` 的 32 字节工作区秘密盐 `zone_c_salt`（永不暴露给 Agent 或证书）动态派生 Tier 0 与 Tier 1 考题种子，并按 `ToolKind` 执行全谱系专项检定：

### Tier 0 · 公理、解析极限与 `ToolKind` 专项自洽检定（不耗参考裁判）

| `ToolKind` | Zone C Tier 0 强制检定项（`qualify.py`） | 失败后果 |
|---|---|---|
| **`FORWARD_SOLVER` / `DIFFERENTIABLE_SOLVER`** | 调用 `DomainPack.run_tier0(tool, kind, grad_fn, seed=tier0_seed)`：1) 动态加盐精确退化/解析极限校验；2) 守恒律、对称性、正定性与无量纲尺度不变量校验；3) 离散收敛与中心有限差分梯度校验（声明 `grad_callable` 时）。 | 任一项不通过 → `REJECTED_TIER0` + `CORE_F03`（`EXACT`） |
| **`SURROGATE`** | `_run_surrogate_tier0`：1) 重复调用确定性；2) 输出全部数值有限（拒 `NaN`/`Inf`）；3) 非退化输入敏感性（阻断常数作弊器）；4) 若声明不确定度输出，检验标准差非负、有限且格式合规。 | 任一项不通过 → `REJECTED_TIER0` + `CORE_F03`（`EXACT`） |
| **`OPTIMIZER` / `COMPILER`** | `_run_optimizer_tier0`：1) 固定输入确定性；2) 产出候选 100% 通过 `DomainPack.canonicalize` 与 `check_hard_feasibility`（零 `EXACT` 违规）；3) 严格有限包络校验 `_check_envelope_strict`（拒绝缺失或 `NaN`/`Inf` 描述符绕过）。 | 任一项不通过 → `REJECTED_TIER0` + `CORE_F03`（`EXACT`） |

通过 Tier 0 → 状态晋升为 `TIER0_AXIOM_PASSED`。

---

### Tier 1 · 参考裁判加盐交叉标定、Axis-C 不确定度检定与适用域绑定

Zone C 强制执行 `n_cal` 下限与 `max_allowed_error` 上限（隐藏 `seed` 防止 Agent 挑选简单考题），全部标定参考裁判调用 100% 记入总成本账本并在预算不足时由硬预算闸门拦截：

1. **求解器类（`FORWARD_SOLVER` / `DIFFERENTIABLE_SOLVER`）**：
   - 在 $E_{\text{declared}}$ 内部与边界用秘密盐抽样 $N_{\text{cal}}$ 个合法候选，同步运行自造工具与 `DomainPack.evaluate_reference`（过滤参考裁判带 `postflight_faults` 的坏点）；
   - 执行**多指标全覆盖标定**（主指标 + 全部共享次指标），记录 `max_error`、`q95_error`、`signed_bias`、`speedup` 与 `calibration_cost`。
2. **代理模型类（`SURROGATE`）与 Axis-C 不确定度计量门**：
   - 除完整多指标点精度标定外，只要代理模型在任意有效标定点输出不确定度（`pred_std` 等），Zone C 强制执行三项防绕过 **Axis-C 闸门**（任一不通过即触发 `CORE_F06` 拒签）：
     - **完备性（Completeness）**：要求 `n_uncertainty_points == n_valid_points`，彻底封堵“在难样本上选择性省略 `pred_std` 逃避检定”漏洞；
     - **经验覆盖率（Empirical 95% Coverage）**：当 `n_valid_points >= 6` 时，要求 `empirical_coverage_95 >= 0.65`，拦截过度自信模型；
     - **无量纲锐度上限（Sharpness）**：按 `rel_std = std / max(|ref_primary|, 1e-12)` 强制要求 `mean_rel_std <= max(4.0 * max_allowed_error, 0.25)` 且 `max_rel_std <= max(10.0 * max_allowed_error, 1.0)`，同时对 `mse_overclaim` / `mse_underclaim` 做有限溢出保护，彻底封杀 `pred_std = 1e9` / `1e200` 虚报刷覆盖率攻击。
3. **优化器 / 编译器类（`OPTIMIZER` / `COMPILER`）**：
   - `_run_optimizer_tier1` 在统一预算闸门下同时评估种子输入与工具输出候选的 Reference Oracle 真值，验证 100% 硬可行性、严格有限包络（`_check_envelope_strict`）、无参考裁判 `postflight_faults` 与主指标非退化（non-regression）。
4. **证书签发与越界实时吊销**：
   - 通过 Tier 1 签发 `TIER1_CALIBRATED` 证书；后续每次调用 `invoke_tool` 自动执行 `_check_envelope_strict`：域内产出 **`ADMITTED_BOUNDED`**（强制携带 `±error_band`），越界立即触发 **`REVOKED_OUT_OF_ENVELOPE`** 与 `CORE_F04` 阻断准入传播。

---

### 增量 Delta-Envelope 标定（`expand_envelope` / `tool_qualify(..., incremental=True)`）

为根治跨任务迁移中的“适用域锁死（Envelope Lock-In）”（例如 V1 工具标定在 `[0.05, 0.24]`，新任务需要 `[0.045, 0.24]`），Metron `v0.6.0+` 提供增量扩域标定（**0 新增 Agent MCP 工具**，复用现有 `tool_register` + `tool_qualify(..., incremental=True)`）：

1. Agent 基于已达 `TIER1_CALIBRATED` 的父工具登记扩域后的 `new_envelope`（`parent_tool_digest` 指向父工具，且同源码同 `zone_c_digest`）；
2. `expand_envelope` 验证 `new_envelope` 严格包含且真扩张自 `old_envelope`（拒绝伪扩域或 `1e-12` 退化增量），**仅在增量带 `new_envelope \ old_envelope` 上抽样标定**（强制满足增量点数下限 `n_delta >= effective_min_n_cal` 且不低于 2）；
3. 合并父证书误差上界与增量带实测误差，签发覆盖完整 `new_envelope` 的新证书，同时保持父证书与历史记录完全不可变。

---

### 跨任务共享 `ZoneBToolLibrary` 与实时吊销传播

`src/metron/core/tool_library.py`（CLI `--tool-library` 与 `metron library list|promote`）使 `TIER1_CALIBRATED` 工具可跨任务与跨模型底座零重标定复用，同时保持完整 Zone C 防篡改边界：

- 仅允许晋升当前账本中处于 `TIER1_CALIBRATED` 且未回滚的工具；
- `promote_from_journal` 与 `sync_into_journal` 两端均重新计算规范 `tool_digest` 并核验与存储 `tool_digest`、`cert.tool_digest` 及 `sha256(source_code)` 逐字节一致，拦截直接篡改库 SQLite 行的攻击；
- 同步导入严格按 `(domain_pack_id, zone_c_digest)` 过滤；
- 若某工具在库中被标记 `revoked = 1`，`ZoneBToolLibrary.is_revoked(...)` 与 `sync_into_journal` 会向已打开或新打开的工作区注入幂等回滚事件并实时阻断运行期调用。

---

### Tier 2 · 现实可行性、严格扰动最坏情况终审与原生随机统计显著性（`v0.7.1`）

任何准备交付或宣称“超越基线/顶刊”的最终候选，**禁止仅凭 `ADMITTED_BOUNDED` 自造快工具结案**，必须通过 Zone C 的 Tier 2 独立终审：

1. **硬可行性与声明式 `spec.constraints` 零 Waiver 复核（`v0.7.1`）**：`DomainPack.check_hard_feasibility` 与 Core 原生声明式约束（`_check_declarative_constraints`，支持 `<=, <, >=, >, ==, !=, in, subset_of, disjoint_from`，拒绝 `NaN/Inf` 与缺失字段）均零 `EXACT` 故障；人工 Track A `spec_amend` 无需改动 `DomainPack` 即可生效且不破坏 `zone_c_digest`。
2. **冻结参考裁判验收与多保真防择优**：在 `reference` 或经人类授权的 `high_fidelity` 档位重算全部指标；若不同保真档位出现超容差未解释分歧，强制写入 `CORE_F06` 并阻断低保真择优。
3. **严格扰动最坏情况包络与硬约束传播检验（`v0.7.1`）**：调用 `DomainPack.perturb` 生成确定性扰动变体集；除主指标保留率门槛（`min_retention_ratio`）外，默认开启 `require_perturbed_feasibility=True`，逐个核查全部扰动变体的阻断性 postflight 故障（`EXACT` / `THRESHOLD` / `UNVERIFIABLE`）与声明式 `spec.constraints` 违背，并将 `worst_case_feasible` 与 `perturbed_faults` 持久化入账——任一扰动变体踩破硬指标红线即触发 `CORE_F05_ROBUSTNESS_COLLAPSE`（底层含 `EXACT` 则升级为不可豁免 `EXACT`），彻底杜绝“标量保留率 > 99% 却掩盖边缘指标越界”的漏洞。
4. **原生随机裁判计量与统计显著性闸门（`v0.7.0`）**：
   - 当 `DomainPack.is_stochastic == True` 时，`oracle_evaluate(..., n_replicates=R, replicate_id=...)` 禁用首抽缓存复用（仅在显式指定 `replicate_id` 且 `n_replicates == 1` 时按 replicate 键命中缓存），诚实执行并计费全部 $R$ 次独立抽样（带硬预算闸门与合理上限保护），计算样本均值与无偏标准误 `metric_stderr[k] = s_k / sqrt(R)` 并持久化至 `OracleEvaluation` 与账本；`run_robustness=True` 同步记录 `worst_case_stderr`。
   - `PaperBaselineAnchor` 支持持久化 `oracle_reproduced_stderr >= 0.0`（拒绝 `NaN`/负值）。
   - `check_beat_the_paper` 计算合成标准误 $\sigma_{\text{comb}} = \sqrt{\sigma_{\text{cand}}^2 + \sigma_{\text{anchor}}^2}$ 与显著性倍数 $z$（来自 `spec.objectives["primary"]["significance_z"]`，默认 `1.96`），要求主指标净增益严格超过 $\max(\text{min\_primary\_margin},\; z \cdot \sigma_{\text{comb}})$；若增益落入噪声带内则以 `primary_gain_not_statistically_significant` 明确否决。确定性领域包（$\sigma_{\text{comb}} = 0$）保持 100% 向后兼容。

---

## 4. 抽象 Fault Taxonomy Schema（Core 固定结构，领域细分由 `DomainPack` 填充）

Core 强制所有 `DomainPack` 故障目录遵守二维正交分类，直接对接 `RSI_CONTRACT` 防作弊奖励：

- **维度 1 · 精确度类（`Exactness`）**：
  - **`EXACT`**（无主观阈值旋钮：哈希一致、硬可行性、解析极限、不变量、FD 梯度、越界/未检定）→ **唯一允许进入内部 RSI 胜利分子**；
  - **`THRESHOLD`**（依赖容差：数值收敛残差、扰动退化上限）→ 必须报告与阻断，不作为可调刷分标量；
  - **`DERIVED`**（分歧类：自造工具/低保真 vs 高保真未解释分歧、Axis-C 不确定度失准）→ 强制暴露并阻断静默择优。
- **维度 2 · 后果类（`Consequence`）**：`WRONG_SUBJECT`、`WRONG_SIZE`、`UNVERIFIABLE`。

### Core 内置 6 条通用基础故障（所有 `DomainPack` 强制继承）

| 基础编码 | 阶段 | 精确度 | 后果 | 通用语义 |
|---|---|---|---|---|
| `CORE_F01_HANDOFF_DIGEST_MISMATCH` | Preflight | `EXACT` | `WRONG_SUBJECT` | 交付/送检对象规范化哈希与上游声明评估对象不一致 |
| `CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL` | Preflight | `EXACT` | `WRONG_SUBJECT` | 未通过 `DomainPack.check_hard_feasibility` 或 Core 声明式 `spec.constraints` 硬约束（无 Waiver） |
| `CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL` | Tier 0 | `EXACT` | `WRONG_SIZE` | 自造工具未通过公理极限、不变量、FD 梯度、代理健全性或优化器可行性/确定性检定 |
| `CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE` | Dispatch | `EXACT` | `UNVERIFIABLE` | 结论依赖了未获检定、已回滚/吊销或漂出 `validity_envelope` 的工具输出 |
| `CORE_F05_ROBUSTNESS_COLLAPSE` | Tier 2 | `THRESHOLD` / `EXACT` | `WRONG_SIZE` / `WRONG_SUBJECT` | 标称点达标，但 `DomainPack.perturb` 最坏情况包络崩塌，或任一扰动变体触发阻断性 postflight / 声明式硬约束违背 |
| `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT` | Tier 1/2 | `DERIVED` | `UNVERIFIABLE` | 跨保真裁判未解释分歧、Tier 1 标定误差超限或 `SURROGATE` Axis-C 不确定度失准（严禁择优取数） |
