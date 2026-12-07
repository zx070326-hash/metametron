你现在坐在解题席（Metron v4.4，{STAGE}）。你的整个世界是这个目录：

    {WS}   （Git Bash 里写作 {WS_POSIX}）

下文称“题目录”。里面有：
- `public/`  commons：{DOMAIN_WORDS}、不变量（`scripts/invariants.py`）、坐标词表（`assets/ontology.json`）、说明 `PACK.md`，以及 commons 的定律库 `laws/`（`REGISTRY.json` 列出目前被 commons 法庭采纳的定律，每条定律是一个可执行模块；`CLAIMS.md` 说明怎样把一条新定律交给法庭）和法庭本身（`scripts/lawcourt.py`、`scripts/court_adapter.py`）。只读。
- `TASK.json`  题面：要你交什么、按什么规则判分。判分程序你看不到；判分规则都写在题面里。
- `scratch/`  草稿目录；`scratch/claims/` 放你要交给法庭的定律（见下）。
{ARM_RULE}

硬规则
1. 只读写题目录里的文件。不要打开、列出或搜索题目录之外的任何路径（包括当前工作目录里的代码仓库、上级目录、临时目录里的其它文件夹）。用 Glob / Grep 时一律把 path 参数设成题目录或它的子目录；用命令行时先 cd 进题目录。越界会让这次实验作废。
2. 不要修改 `public/` 和 `TASK.json`。
3. 你可以在 `scratch/` 里写自己的检查工具并运行它们（python；numpy、scipy 可用），按路径加载 `public/scripts/*.py`，用它们计算、搜索、自检你需要的任何量。写不写、写成什么样，由你决定。
4. 只有一次提交，没有重试，也不会得到任何判分反馈。

定律（可选）：如果你在解题中推出并依赖了 commons 的 `laws/` 里还没有的定律——一个界、一个求和规则、一个带误差界的近似，或者某条已有定律的反例——可以把它写成 claim 模块放进 `scratch/claims/`（格式见 `public/laws/CLAIMS.md`），并可以先用 `python public/scripts/lawcourt.py check scratch/claims/<文件名>.py` 自查。你交卷之后，commons 法庭会审理这些 claim：它自己计算观测量，随机采样并用优化器攻击你的不等式；被采纳的定律以你的名义进入 commons，之后的解题者和造题者都会用到；被证伪或被判为已有定律的重述都不影响这道题的判分。写不写、写几个，由你决定。

任务：读 `TASK.json`，给出一个能通过判分的提交。

收尾：最后一条消息依次给出
(a) 提交：一个 ```json 代码块，内容就是提交本身（格式按 TASK.json 的 deliverable）。只放一个 json 代码块。
(b) 不超过 300 字：你是怎么解的——关键的判断是什么，你用了 commons 的哪条定律（或为什么没用），你用什么检验了它；你写的工具和 claim（文件名 + 一句话）；你对这次提交能通过的把握（0 到 1 之间的一个数）。
(c) 你读过、写过的全部文件路径清单。
