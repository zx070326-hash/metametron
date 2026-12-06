# v4.2 — arXiv 原文核实记录（证据等级 [A] 的来源）

只核实了**被采纳/变形、且依赖论文具体结论**的那些条目（25 篇），其余 40 篇在映射表里一律标 [B]（只依据笔记）。
核实方式：5 个只读 web-fetch 子代理并行读 arXiv 摘要页；标 `html` 的条目还读了全文 HTML 的前约 40k 字符（其余部分只有模型摘要，
不当作逐字证据）。所以这里的 [A] 指"读过 arXiv 原文的摘要页（部分读过正文）"，不是逐页读完全文。日期为 arXiv 页面显示的 v1 提交日。

判定：**SUPPORTED** 笔记的说法与原文一致；**PARTLY** 核心一致，但笔记有超出原文的引申；**CONTRADICTED** 与原文相反；
**MISMATCH** 编号指向的是另一篇论文。

| arXiv | 原文标题（摘要页） | 判定 | 和笔记的差别（影响我们怎么用） |
|---|---|---|---|
| 2609.32274 | When Does a Skill Add Value? Task-Conditional Gain Prediction for Selective Skill Use (SkillDelta) | **MISMATCH** | 笔记写的是 "Do Self-Evolving Skills Generalize to Held-Out Tasks? / GSO 元技能"。这个编号实际是 SkillDelta：用**同一 agent 有/无 skill 的配对执行**预测某 skill 对某题的增益，并指出 skill "often provide no benefit, and can even hurt"。GSO 的说法因此降为 [C]；SkillDelta 的内核（配对、按题条件化的增益）反而正对 F1/F2，被我们采纳 |
| 2608.11654 | Towards a Formal Definition of Agent Memory: Basis, Span, Optimality, and the Sequential Memory Problem | PARTLY (html) | 原文的 basis 是事件集合的子集，**没有正交、线性无关或最小性要求**；span 是记忆生成的知识 Φ(M)，不是"下游任务"；查询只通过"可回答性"（某个 span 元素覆盖它）进入。笔记里"正交基"是误读。被我们采纳的是覆盖关系本身 |
| 2608.13564 | Inducing Reward-Free Judging Rubrics that Reduce Over-Crediting in Agent Evaluation (RubricForge) | **CONTRADICTED** | 演化目标是"最大化与环境奖励的一致率"，不是最小化假通过率；假通过率只是评估视角。对 G-Eval 的优势不显著（McNemar p = 0.248） |
| 2608.27454 | WikiSkill: Compiling Agent Experience into Persistent Knowledge for Skill Evolution | PARTLY (html) | 中间知识层 + 验证集把关属实；"减少遗忘"原文没有测 |
| 2608.11224 | Harnessing agent memory to build lifelong AI partners for materials scientists | PARTLY | 原文存 "observations, failure boundaries, protocols and validation checks"；没说要"优先"存失效边界 |
| 2608.02636 | Rethinking Self-Evolving Agent Skills: Feedback Dynamics over Multiple Rounds | SUPPORTED | "sparse, validation-filtered search"；11 次被选中的更新都来自含失败轨迹的反馈条件 |
| 2610.00972 | VeriHarness: Scaling Agentic Verification for Long-Horizon Tasks | SUPPORTED | 分歧仲裁器 + 共识挑战者两个角色属实 |
| 2607.29468 | Self-Play Meets Skill Evolution: Self-Evolving Search Agents that Pose, Solve, and Remember (SESA) | PARTLY | 标题与笔记不同；"在当前能力边界出题"的措辞原文没有 |
| 2609.11060 | Grounding Agent Memory: Environment-Probing Curation for Enterprise Agents | SUPPORTED | 维护者有只读世界工具去 "check, scope, and refresh candidate memories" |
| 2610.25858 | Are Self-Evolving Agents Continual Learners? | SUPPORTED / PARTLY | 全局改写覆旧属实；检索碰撞原文是 "similar queries require conflicting workflows"，没有"前提不同"这层 |
| 2610.18760 | Beyond the Verdict: Agentic Code Judging with Verifiable Feedback (ARBITER) | PARTLY | 反例作为可核查证据属实；"必须构造可执行反例""反例比裸判决更利于修复"原文没有直接对照 |
| 2611.18856 | Self-Improvement Memory Enables Continual Recursive Self-Improvement (SIM) | SUPPORTED | 给 harness 优化器的记忆，按复发问题分组，记 rationale、预测与实测结果、评测上下文 |
| 2611.06585 | Signed, Sealed, Leaked: Trust Beyond Signature for MCP Toolchains | SUPPORTED | 原文术语是 germline / data-isolated execution：每次调用在一个无数据母进程派生的临时副本里跑；153 次攻击无泄露 |
| 2611.22075 | Can You Undo It? Reversibility Classes for AI Agent Actions | SUPPORTED | 5 级词表 + "prior-state capture contract"；原文自己声明没有证明全注册表准确 |
| 2610.36826 | When the Critic Falls Behind: Co-Evolving Rubrics and Harnesses (RuHarness) | PARTLY | 共演化属实；"静态 rubric 失去区分度"原文没有这句 |
| 2609.34320 | Certified Selective Automation of LLM Agent Evaluation | PARTLY | 自动判定子集的错误率 < α 的证书属实；"把不确定样本路由给人"摘要没有；"保证"原文措辞是 "valid in every regime we test" |
| 2610.39508 | Compile Away Uncertainty: Self-Evolving Agent Skills via Programmatic Compilation | PARTLY | 编译的是 "well-specified" 的操作，不是"重复的"操作 |
| 2611.25429 | Evolve Where It Matters: Coverage-Guided Self-Evolution of Agent Skills (SkillPlumber) | PARTLY | 标签是 follow / not-follow / not covered；"只改出错那条"原文没说 |
| 2610.25064 | One Skill Takes Over: Clashing Agent Skills and a One-File Fix | SUPPORTED | 只有一方要求的规则被整体丢弃；一个同时遵守两者的示例把夺权降到 1–15% |
| 2606.26300 | The Verification Horizon: No Silver Bullet for Coding Agent Rewards | PARTLY (html) | 实质（没有单一奖励构造能随能力增长保持有效）属实；"verification inversion"这个词原文未找到 |
| 2610.20926 | SkillNEO: Non-Elitist Evolutionary Optimization of Agent Skills | PARTLY (html) | 低分版本可以带有用的局部修复属实；"严格精英在哪里卡死"原文没有对照实验（附录 A 列为未来工作） |
| 2608.07449 | SkillProx (Proximal Textual Gradient Descent) | PARTLY (html) | 留一法审计只**排序**（阈值 τ = −0.001），删除要再过验证门；不是"删了不变就剪" |
| 2609.34151 | Likelihood-Guided Tool-Space Optimization (LOTS) | PARTLY | 测的是模型**自己生成的答案**的似然变化，不是"正确答案" |
| 2610.11781 | Skill-V: Verifiable Self-Evolving Skill Library for Interactive Agents | SUPPORTED (html) | 版本化、可证伪合同；正文要求 "conditions of applicability and the observable behavior expected"；修改要过回放上的非回归检查 |
| 2606.26511 | Temporal Validity in Retrieval Memory: Eliminating Stale-Fact Errors for AI Agents over Evolving Knowledge (MemStrata) | SUPPORTED | 标题与笔记不同（MemStrata 是系统名）；确定性 (subject, relation, object) 替代规则，"no similarity threshold and no LLM call" |

对 Metron 最要紧的三处更正：

1. **2609.32274 不是 GSO**。笔记里"演化元技能、现场合成专属技能"的论断失去了原文支撑（[C]）；同编号的 SkillDelta 说的是
   "skill 常常无益甚至有害，应按题配对估计增益"。这正是 A3 转正偏松（F1）和 skill 方向相反（F2）的诊断。
2. **Basis/Span 没有正交性**。我们的难度轴（η、带宽比、厚度/波长）经 Rozanov 界耦合，本来也正交不了；原文的覆盖关系
   却能在物理里**精确**成立（物理支配偏序，见 NOTES_TO_METRON.md §3）。
3. **RubricForge 优化的是一致率**。"非对称严苛"可以作为我们自己的设计原则，但不能说成这篇论文的结论。
