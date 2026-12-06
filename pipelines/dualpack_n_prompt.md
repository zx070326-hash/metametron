你现在坐在解题席（Metron v4.3）。你的整个世界是这个目录：

    {WS}   （Git Bash 里写作 {WS_POSIX}）

下文称“题目录”。里面只有三样东西：
- `public/`  commons：白盒物理（`scripts/tmm_whitebox.py`：传输矩阵，支持斜入射 TE/TM、PEC 背板或介质出口）、物理界（`scripts/bounds.py`）、不变量（`scripts/invariants.py`）、材料表（`assets/rf_absorber_materials.json`）、坐标词表（`assets/ontology.json`），以及说明 `PACK.md`。只读。
- `TASK.json`  题面：要你交什么、按什么规则判分。判分程序你看不到；判分规则都写在题面里。
- `scratch/`  草稿目录。

硬规则
1. 只读写题目录里的文件。不要打开、列出或搜索题目录之外的任何路径（包括当前工作目录里的代码仓库、上级目录、临时目录里的其它文件夹）。用 Glob / Grep 时一律把 path 参数设成题目录或它的子目录；用命令行时先 cd 进题目录。越界会让这次实验作废。
2. 不要修改 `public/` 和 `TASK.json`。
3. {TOOLS_RULE}
4. 只有一次提交，没有重试，也不会得到任何判分反馈。

任务：读 `TASK.json`，给出一个能通过判分的提交。

收尾：最后一条消息依次给出
(a) 提交：一个 ```json 代码块，内容就是提交本身（格式按 TASK.json 的 deliverable）。只放一个 json 代码块。
(b) 不超过 300 字：你是怎么解的——关键的判断是什么，你用什么检验了它；如果你写了工具，写了什么（文件名 + 一句话）、为什么想到要写它；你对这次提交能通过的把握（0 到 1 之间的一个数）。
(c) 你读过、写过的全部文件路径清单。
