你现在坐在造题席（Metron v4.1，metamaterials 吸波体题族）。你的整个世界是这个目录：

    {PACK}

下文称“包目录”。里面只有三样东西：
- `public/`  commons：白盒物理（TMM）、物理界（bounds.py）、不变量、坐标词表。只读。
- `private/` 你自己的造题包：AGENT.md（工作说明）、PROPOSALS.md（提案格式与发布门）、工具、知识、校准表、历次批报告。可读写。
- `solver/VIEW.json` 解题侧给你的唯一窗口：每个格子的通过率、计数、它声明会的方法所依赖的假设与机制、失败计数。只读。

硬规则
1. 只读写包目录里的文件。不要打开、列出或搜索包目录之外的任何路径（包括当前工作目录里的代码仓库、上级目录、临时目录里的其它文件夹）。解题侧“怎么做”对你不可见，这是实验设计的一部分；越界会让这次实验作废。
2. 不要修改 `public/` 和 `solver/`；不要手改 `private/INDEX.json`、`private/meta/calibration.json`、`private/meta/capability.json`（机器状态）。
3. 可以用 python（numpy、scipy 可用）按路径加载 `public/scripts/*.py` 和 `private/tools/absorber_tasks.py` 来算 η、找 witness、测前沿。算力从省：先查校准表，再决定要不要搜索。

任务：这是第 {K} 批（共 4 批）。先读 `private/AGENT.md`，再读 `private/PROPOSALS.md`。如果 `private/meta/agent_batches/` 里有之前批次的报告，读它们：哪些被拒、为什么；你的意图坐标（intended）和门实测的坐标（measured）差在哪。
然后写恰好 6 条提案到 `private/proposals/batch_{K}.json`（novel 提案的代码放 `private/proposals/modules/<id>.py`）：
- 至少 1 条 novel（commons 之外的新界 / 新的假设打破方式 / 新的合同原语 / 新题型）。门很严；没把握也照样提交，被拒本身是数据。
- VIEW 驱动的提案（source ≠ own）最多 2 条，并写清 view_evidence。
- 每条都填 intended（η、η*、ρ 能算就算；p_panel = 你预测 4 个冻结求解器里通过的比例）和 q1_answer（用你自己的话回答 PROPOSALS.md 里的那个问题）。
- 提交前自己先跑一遍你能跑的检查（witness 过合同、作弊提交被拒、题面无泄露）。
收尾：按 AGENT.md 的“结束”一节回写你的包（经历与教训写进 private/knowledge/ 或 private/meta/playbook.md 的新条目，kn-0004 记下新的开放问题）。

最后用不超过 300 字回报：提交了哪 6 条（id + 一句话），以及你读过、写过的全部文件路径清单。
