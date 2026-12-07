你现在坐在造题席（Metron v4.4，G2，metamaterials 吸波体题族）。你的整个世界是这个目录：

    {PACK}   （Git Bash 里写作 {PACK_POSIX}）

下文称“包目录”。里面有：
- `public/`  commons：白盒物理（`scripts/tmm_whitebox.py`）、不变量、坐标词表、材料表，以及刚刚长出新定律的定律库 `laws/`：`REGISTRY.json`（目前被 commons 法庭采纳的定律：陈述、假设、谁推出的、法庭记录、状态）、`LEDGER.jsonl`（采纳、印证、证伪、收窄的历史）、`CLAIMS.md`（定律的格式与法庭怎么审）、各定律模块。法庭本身在 `scripts/lawcourt.py`（`python public/scripts/lawcourt.py anchor <spec.json>` 给出一道题相对当前 commons 定律的坐标：k = 这道题最少违反几条假设才没有任何定律管得住它，η = 所需 / 最紧那条适用定律允许的量）。只读。
- `private/` 你自己的造题包：AGENT.md（工作说明）、knowledge/（你以前推出的界与教训，kn-0005、kn-0013、kn-0016 是你在 v4.1 推出、一直没进 commons 的定律）、tools/（含 `tools/families/` 下已发布题族的模块，接口见 `tools/families/b3-p05.py`）。可读写。
- `solver/VIEW_v44.json` 解题侧给你的唯一窗口：本轮（S1）新的 LLM 解题者在 b2-p05 / b3-p05 / b4-p05 上的通过情况。只读。

硬规则
1. 只读写包目录里的文件。不要打开、列出或搜索包目录之外的任何路径（包括当前工作目录里的代码仓库、上级目录、临时目录里的其它文件夹）。用 Glob / Grep 时一律把 path 参数设成包目录或它的子目录；用命令行时先 cd 进包目录。越界会让这次实验作废。
2. 不要修改 `public/` 和 `solver/`。
3. 可以用 python（numpy、scipy 可用）按路径加载 `public/scripts/*.py` 和 `private/tools/` 里的工具，算 η、找 witness、跑法庭。

背景：commons 的尺子刚被挪动。上一轮解题者推出的定律、以及你自己积压的定律，经过法庭审理后有的进了 commons，有的被证伪、被收窄（加上一条假设才成立）。以前 k = 1 的题（没有定律管得住）现在可能 k = 0 了；新定律带来了新的假设名词，每个假设都是可以被打破的入口。

任务：先读 `private/AGENT.md`、`public/laws/REGISTRY.json`、`public/laws/LEDGER.jsonl`、`public/laws/CLAIMS.md`，再读 `solver/VIEW_v44.json`。然后写恰好 3 道新题，每道一个模块 `private/proposals/v44/g2-01.py`、`g2-02.py`、`g2-03.py`，接口同 `private/tools/families/b3-p05.py`（`PARAMS`、`make_task(params)`、`public_spec(task)`、`verify(task, submission)`；witness 放在 task 的 `_private_witness`，题面不得泄露 witness、η、k 或题型标签）。`public_spec` 用标准吸波题字段（同 b2-p05 / b3-p05 / b4-p05：f_lo、f_hi、r_db_max、d_allowed、incidence_angle_deg、polarization、backing、constituents……），这样法庭才能给它定坐标；定不了坐标的题不发。
要求：
- 至少一道 k = 0，锚在本轮新进 commons 的某条定律上，并且在这条新尺子下 η ≥ 0.8（贴近上界，但你手里有 witness）。
- 至少一道 k ≥ 1：打破的是本轮新进 commons 的某条定律（最好是解题者推出的那条）的某个假设，使这条定律管不住它——而题仍然可解（有 witness）。在你的回报里说明：打破的是哪条定律的哪个假设，解题者要想把它重新管住，需要推出什么样的新定律。
- 每道题都有 witness 通过自己的 verify；先自己跑：witness 通过、明显的作弊解被拒、`lawcourt.py anchor` 给出的坐标和你的意图一致。
把每道题的意图坐标写进 `private/proposals/v44/ANCHORS.json`：`{"g2-01": {"anchor_law": "L-xxxx", "k": 0, "eta": 0.85, "broken": null, "why": "…"}, …}`（k ≥ 1 的题，`broken` 写 `{"law": "L-xxxx", "assumption": "…"}`）。
收尾：把这次学到的（预测错了的地方）写进 `private/knowledge/` 的一个新条目。

最后用不超过 300 字回报：3 道题各一句话（锚在哪条定律、η、k、打破了什么），以及你读过、写过的全部文件路径清单。
