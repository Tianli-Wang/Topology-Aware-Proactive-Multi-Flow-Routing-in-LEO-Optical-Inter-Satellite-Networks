# Hetero-MAPPO 期刊稿

英文论文入口为 [main.tex](main.tex)，双栏成稿见 [main.pdf](main.pdf)。中文阅读入口为 [Hetero-MAPPO 的决策、训练和最新实验结论](Hetero-MAPPO-中文说明.md)。保留原有 IEEE 示例和类文件，主文件沿用期刊双栏模式，使用本地 IEEEtran 类支持的 letterpaper 选项。未指定期刊、作者顺序、单位及基金，暂按匿名通用期刊稿处理。

## 编译

在本目录执行以下命令。已用 TeX Live 2025 与随附 IEEEtran.cls 核验。插图包含两幅 TikZ 原图和三幅预生成矢量 PDF，编译英文论文不需要 Python 或服务器。

~~~powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
~~~

若手动编译，依次运行 pdflatex main.tex、bibtex main、pdflatex main.tex、pdflatex main.tex。将本地源码压缩包上传到 Overleaf 后，以 main.tex 为入口，编译器选 pdfLaTeX。压缩包只含英文稿所需源文件、参考文献、类文件和图，不含实验摘要、权重或内部文档。

## 证据与复算

本目录下执行以下命令需要 Python、NumPy、pandas、SciPy 和 Matplotlib。两个脚本只读取已保存的数字，不启动仿真、训练或在线评测。更改数据后需要对照终端输出同步正文表格，再编译一次。表格文字没有自动改写功能。

~~~powershell
python evidence/analyze.py
python evidence/probe.py
~~~

- [episodes.csv](evidence/episodes.csv) 含 400 条 600 秒测试记录。A 为 8 组共 160 条，B 为 12 组共 240 条（含最新 6 态协同门控 `Hetero-MAPPO` 3 个独立训练种子 `7/17/27`、严格匹配的 6 态 `w/o Peer` 3 种子 `7/17/27`，以及 6 态 `w/o PeerOpp` 种子 `7` 对照）。相同场景和到达种子核对实际到达指纹、到达数、仿真时间、非法动作和截断。A_batch 1 为较早的 66.674/s 运行，2 为同批消融及两次训练。A 原始记录没有异构带宽统计及按大小流的完工时间，留空。零样本为早期场景 A 策略的固定部署，不和场景 B 的重训结果合并。
- [validation.csv](evidence/validation.csv) 为场景 B 验证集 `Hetero-MAPPO`（3 种子）、6 态 `w/o Peer`（3 种子）及 `w/o PeerOpp`（种子 7）各 4 个检查点、5 条轨迹，共 140 条记录。验证目标含非豁免切换费用，测试目标只计服务成本。
- [heads.json](evidence/heads.json) 含 3 个最新 13 维 6 态主方法检查点及 3 个匹配 6 态 `wopeer` 检查点的同伴残差参数与分层偏置，不含完整模型和优化器。probe.py 用矩阵乘法计算可控输入的响应，未执行新网络仿真。
- analyze.py 复算图 4 和图 6、成本分项、逐轨迹配对区间、Holm 校正和逐条删去轨迹的敏感性。probe.py 复算表 IV 和图 5。图 1、2 由 TikZ 绘制，图 3 是伪代码。表中成本、胜场、分项差从未四舍五入的原始数值各自计算，因此不保证显示值直接相减与差值最后一位相同。

### 源数据索引

2026-12-18 从 asus-server 现有项目 outputs/ 读取。沿用实验归档的批次目录与内部标识，排除非论文组以及重复出现的工程基线。原始运行文件未改动。

| 资料 | 相对 outputs/ 的位置 |
|---|---|
| A 基线 | purerl-v4-1215/eval_baselines/gradient_baselines/main_perf_runs.csv |
| A 消融与主方法 | purerl-v4-ablation-1215/eval_results/test_abl_track2/main_perf_runs.csv |
| B 主方法 6 态测试/验证 (Wave 5) | hetbw-b-1217-w5/eval_w5_3seed/{test_eval_clean,val_eval_t2}/main_perf_runs.csv |
| B 主方法 6 态模型 (s7/s17/s27) | hetbw-b-1217-w5/w5_coop_s{7/checkpoint.pt, 17/update-0080.pt, 27/update-0080.pt} |
| B 6 态消融 w/o Peer (s7/17/27) & w/o PeerOpp (s7) | hetbw-b-1217-w5/eval_w5_abl/{test_eval_clean,val_eval_t2}/main_perf_runs.csv |
| B 6 态消融入选模型 | hetbw-b-1217-w5/w5_wopeer_s{7/checkpoint.pt, 17/update-0080.pt, 27/update-0080.pt}, w5_wopeeropp_s7/checkpoint.pt |
| B 工程对比基线与 Zero-Shot | hetbw-b-1215/eval_w3/test_eval_clean/main_perf_runs.csv |

### 投稿前需要定稿的内容

1. 确定目标刊物及作者信息，按其现行要求处理匿名评审、篇幅、致谢、基金、工具使用披露与数据可用性声明。BTRDR 前作暂按原稿的已投稿未发表状态引用，正式投稿时需更新。参考文献以本稿实际引用为准。
2. 业务种子 1101–1120 在多个开发批次中复用。当前检验描述给定两组已训练模型和这些轨迹的差异。建议冻结方案后用新业务轨迹及更多独立训练种子进行最终确认，不能把 40 次运行当成 40 条独立轨迹。
3. 热点采用持续倍率和泊松到达，不含独立开关式时间突发过程。传播处理时延项会随策略变化。重计价不是实测能耗，决策计算及信令时间没有加入物理服务成本。若需要主张真实部署性能，应另做延迟与功耗校准。
4. 本稿不覆盖原大纲。实际参数组仅同伴残差头用 5 倍学习率，分层偏置保持基础学习率。临期去均值保证论文命题 2 的指数均值下界，不能保证相对原策略的选路概率单调提高。
