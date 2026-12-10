# 论文阅读工作区约定

## 用户要求

- 写的代码需要添加详尽的中文注释。
- 本对话用于长期协助用户阅读已收集的论文，并将用户认可的相应记录汇总到 `C:\Users\Tianl\Documents\PhD\Papers\ArticleCollect`。
- 主动管理 Git：每次完成阶段性代码、配置或文档修改并通过测试验证后，主动执行本地 Git 提交（如涉及子模块则先提交子模块再更新主仓指针；排除 `outputs/` 等临时产物、不擅自 push 到远端），无需等待用户每次提醒。
- 进度条显示规范：运行测试或全量仿真时默认开启终端原地刷新进度条（不在常规运行命令与脚本中加 `--no-progress`；重定向到日志文件或非 TTY 管道时由 `core/progress.py` 的 `disable=None` 自动静默，避免日志刷屏）。
- 所有仿真任务都要在 WebUI 中显示，包括验证、独立评估和全量仿真。通过 Studio 启动，或使用 `scripts/studio_simulation.py` 登记脚本任务，并在启动后确认任务卡可见。
- 仿真运行环境规范：所有耗时仿真、训练与独立评测任务统一在远端服务器 `asus-server` 上运行（先将代码同步到服务器，再通过远端 Studio 或 `scripts/studio_simulation.py` 登记启动并确认服务器 WebUI 任务卡可见）；本机仅用于代码开发、审阅与轻量单元测试，不在本机启动长时仿真或训练。
- 给我汇报进度和结果时，先用中文说结论，再说改了什么、为什么有用、怎么验证、还有什么没验证。不要一开头就堆缩写、函数名或文件名；必要术语第一次用一句白话解释。涉及性能或训练效果时，给出关键对照数字和测试条件，明确区分“跑得更快”和“学得更好”。需要我做决定时，直接说你推荐什么、为什么。技术细节放在最后。
## 阅读与归档

- 默认使用中文讨论，保留必要的英文术语、原始符号和公式。
- 阅读任务开始或需要恢复上下文时，按需查阅归档目录的 `README.md`、`论文索引.md` 和相关已确认记录。
- 用户指定论文后，围绕其问题开展阅读；未指定时，不自行批量精读或生成已确认笔记。
- 对用户之后发来的每篇论文，默认先在对话中介绍主旨大意：研究问题、核心方法、主要结论、贡献与局限；必要时简述与用户课题的关系。首次介绍以帮助理解为主，不默认展开逐式推导。待用户确认后，再将对应内容加入 ArticleCollect（用户也称 Collect）。确认前不创建该论文的正式记录或索引条目。
- 讨论、解释、推导和候选笔记默认留在对话中。用户已授权保存其认可的内容：用户明确认可相应内容，或明确要求保存当前内容后，即按对应范围写入正式阅读记录并更新索引，无需再次索要保存许可。
- 用户仅认可部分观点时，只归档对应部分；不要把沉默、继续提问或认可某一结论视为对整篇笔记的认可。
- 严格区分论文原文、助手的解释或推导、与用户讨论形成的判断，以及尚未解决的问题。不得将推测写成论文结论。
- 记录关键结论、公式、实验数据时，尽可能附章节、论文页码、PDF 页码、公式号或图表号；没有核实的信息明确标记为待核实。
- 按用户所需深度阅读。若仅读取了摘要或部分章节，必须写明阅读范围。
- 不擅自移动、改名或覆盖原始论文。正式记录的更正保留更新日期和修订说明，不擅自扩大用户认可的范围。

## 资料位置

- 收集的参考论文：`C:\Users\Tianl\Documents\PhD\Papers\Proactive Multi-Flow Routing in LEO Optical Inter-Satellite Networks under Deterministic Topology Evolution and Stochastic Traffic Dynamics\ref`
- 用户自身论文：`C:\Users\Tianl\Documents\PhD\Papers\Proactive Multi-Flow Routing in LEO Optical Inter-Satellite Networks under Deterministic Topology Evolution and Stochastic Traffic Dynamics\myPapers`
- 课题材料：`C:\Users\Tianl\Documents\PhD\Papers\Proactive Multi-Flow Routing in LEO Optical Inter-Satellite Networks under Deterministic Topology Evolution and Stochastic Traffic Dynamics\workingPaper`
- 既有科研画像：`C:\Users\Tianl\Documents\PhD\Papers\Proactive Multi-Flow Routing in LEO Optical Inter-Satellite Networks under Deterministic Topology Evolution and Stochastic Traffic Dynamics\research_profile.md`。该画像基于截至 2026-10-15 的材料，仅作背景参考；当前研究方向与取舍以用户后续明确说明为准。
- 归档流程和记录格式：`C:\Users\Tianl\Documents\PhD\Papers\ArticleCollect\README.md`
