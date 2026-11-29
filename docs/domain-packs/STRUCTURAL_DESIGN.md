# 试点 Domain Pack 01：重干实验的结构设计与力学超材料（STRUCTURAL_DESIGN）

Status: `v0.1-stub` · 2026-11-26 · **Layer 2 可插拔领域插件**（与 `docs/CORE_ARCHITECTURE.md` 零反向依赖）

---

## 1. 为什么先选“重干实验的结构设计 / 力学超材料”作为首个 Domain Pack？

1. **极高的干实验确定性与真值密度**：连续介质力学 / 梁壳桁架有限元 / 周期均匀化 / 屈曲与大变形分析完全建立在白盒力学 PDE 上，开源求解器（如 `FEniCSx`、`CalculiX`、`JAX-FEM`、开源非线性梁/桁架/壳单元求解器）可在纯 CPU/GPU 环境下容器化钉死版本，无需先打通昂贵的超净间流片或湿实验即可完成高信噪比的干实验设计验证与顶刊同口径超越。
2. **极适合验证“AI 自造工具 + 三级计量检定”**：
   - 结构设计任务天然存在巨大的多保真与专用加速空间：AI 可以按需现写快速可微桁架/梁单元求解器、周期单胞渐近均匀化（Asymptotic Homogenization）脚本、伴随灵敏度（SIMP / Level-set / 参数化形状）优化器、降阶屈曲/非线性代理模型、或定制几何参数化与最小壁厚形态学滤波器。
   - 同时，力学体系的 **Tier 0 物理公理极其硬核且不可伪造**，非常适合打磨 Zone C 计量检定实验室。
3. **无缝检验 Core 架构的领域无关性**：本插件严格通过 `CORE_ARCHITECTURE.md §7` 的 5 个 SPI 接口接入，不在 Core 中引入任何力学专有字段或 MCP 原语。

---

## 2. SPI 5 部件映射草案（待具体 Nature 论文选定后冻结版本与参数）

| Core SPI 部件 | 本 Domain Pack 的具体实现 |
|---|---|
| **1. Canonicalizer & Feasibility Checker** | 规范化几何/网格/拓扑图（统一物理单位、坐标系、去除退化单元与浮空不连通节点），输出 `candidate_digest`；检查硬可行性：连通性、零机构奇异（非松散欠约束机构）、体积分数/质量预算、最小杆径/壁厚/特征尺寸硬底线、严格 0/1 二值化（禁止灰度密度残留）。 |
| **2. Tier 0 Axiom & Invariant Suite** | ① **精确解析极限**：均质块体单轴拉伸与纯剪、Euler-Bernoulli/Timoshenko 悬臂梁挠度、双相层合板 Voigt/Reuss 精确等效模量；<br>② **力学守恒与不变量**：刚体平移/旋转零应变能（Rigid-body mode invariance）、静力平衡残差 $\|\mathbf{K}\mathbf{u}-\mathbf{f}\|/\|\mathbf{f}\|$、Betti 互易定理、等效刚度张量 $C_{ijkl}$ 对称正定性及 Hashin-Shtrikman 绝对物理界限、旋转对称张量变换律、无量纲尺度不变性；<br>③ **离散与梯度自洽**：网格加密收敛检查 + 自造伴随灵敏度随机方向中心有限差分校验。 |
| **3. Reference Oracle(s)** | 容器化钉死版本的开源参考有限元内核（例如 `FEniCSx` / `CalculiX` 细网格线性/几何非线性/屈曲求解器，视试点 Nature 论文的具体物理体制选定），自带自动网格加密收敛后检。 |
| **4. Perturbation / Robustness Operator** | 几何尺寸制造公差扰动（统一膨胀/腐蚀 `±Δ_dim`）、局部节点/壁厚随机或最坏情况缺陷（imperfection sensitivity，专杀对初始几何缺陷极度敏感的假最优屈曲/刚度结构）、载荷方向微偏（`±Δ_angle`）。 |
| **5. Initial Domain Skills & Baselines** | 初始结构优化与力学均匀化 Skill（Zone A，可演化）+ 标准工程基线（如标准 SIMP 伴随拓扑优化 / 多保真 BO / 参数化扫描）。 |

---

## 3. 领域扩展 Fault Catalogue（继承 Core `CORE_F01–F06` 之外的增量故障）

| 领域故障编码 | 阶段 | 精确度 | 后果 | 判定条件 |
|---|---|---|---|---|
| `STRUCT_F01_DISCONNECTED_OR_MECHANISM` | Preflight | `EXACT` | `WRONG_SUBJECT` | 结构不连通、存在浮空单元，或存在未声明的零能松散机构导致刚度矩阵奇异 |
| `STRUCT_F02_NON_BINARY_DENSITY` | Preflight | `EXACT` | `WRONG_SUBJECT` | 拓扑优化密度场存在未投影的中间灰度材料 |
| `STRUCT_F03_EQUILIBRIUM_OR_SPD_FAIL` | Tier 0 / Postflight | `EXACT` | `WRONG_SIZE` | 静力平衡残差超容差、等效刚度张量非对称正定、违反刚体模式不变性或越出 Hashin-Shtrikman 物理界限 |
| `STRUCT_F04_MESH_NOT_CONVERGED` | Postflight | `THRESHOLD` | `WRONG_SIZE` | 加密网格 2x 后目标刚度/屈曲载荷/应力峰值漂移超出声明收敛带 |
| `STRUCT_F05_IMPERFECTION_OR_BUCKLING_COLLAPSE` | Tier 2 | `THRESHOLD` | `WRONG_SIZE` | 理想完美几何性能极高，但施加微小几何缺陷/壁厚公差或小角度载荷偏移后刚度或临界载荷骤降 |

---

## 4. 试点 Nature 结构设计论文接入槽位（待用户确认具体论文后填写）

- **目标论文**：`[TBD — 待填入用户选定的 Nature 结构设计论文]`
- **物理体制与控制方程**：`[TBD — 线性弹性 / 大变形非线性 / 屈曲 / 能量吸收 / 负泊松比 / 可编程刚度 / 柔顺机构等]`
- **铁律 1 复现校准目标**：重建论文原几何与材料本构 → 在冻结开源参考求解器上复现主图关键曲线/指标（误差带待冻结）
- **Track S 同约束边界**：`[TBD — 质量/体积分数、包围盒、最小特征尺寸、单/多材料、边界载荷条件]`
- **Track S 干实验超越目标**：主指标显著优于复现基准 + 全部副指标不劣化 + 缺陷/公差/载荷偏移最坏情况全面占优
- **`Paper-Twin` 反事实扰动方案**：`[TBD — 改变体积分数上限 / 目标应力-应变轮廓 / 各向异性比 / 叠加隐藏几何制造缺陷算子 L1]`
