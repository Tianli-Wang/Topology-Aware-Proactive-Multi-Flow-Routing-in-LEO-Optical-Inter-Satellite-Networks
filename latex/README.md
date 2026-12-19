# Hetero-MAPPO 期刊稿

本版只报告场景 B。2026-12-20 第一组补充实验已完成，先读 [结果与理论说明](UPGRADE-20261220.md)。BTRDR-BW 允许提前升级后，Hetero-MAPPO 的样本平均优势从 19.73% 收窄到 3.07%，均差的配对区间跨零。原第二、三组均未启动。完整记录见 [44 条文献与 58 个编号公式核查](AUDIT-20261219.md) 和 [原 IEEE 审稿意见与三组计划](IEEE-REVIEW-20261219.md)。早版[实验复核报告](REVIEW-20261219.md)和中文说明留作历史资料，涉及场景 A 和零样本迁移的内容已从英文稿移除。

英文论文入口为 [main.tex](main.tex)，双栏成稿见 [main.pdf](main.pdf)。早期中文说明见 [Hetero-MAPPO 的决策、训练和最新实验结论](Hetero-MAPPO-中文说明.md)。保留原有 IEEE 示例和类文件，主文件沿用期刊双栏模式，使用本地 IEEEtran 类支持的 letterpaper 选项。未指定期刊、作者顺序、单位及基金，暂按匿名通用期刊稿处理。

## 编译

在本目录执行以下命令。已用 TeX Live 2025 与随附 IEEEtran.cls 核验。插图包含两幅 TikZ 原图和五幅预生成矢量 PDF，编译英文论文不需要 Python 或服务器。

~~~powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
~~~

若手动编译，依次运行 pdflatex main.tex、bibtex main、pdflatex main.tex、pdflatex main.tex。将本地源码压缩包上传到 Overleaf 后，以 main.tex 为入口，编译器选 pdfLaTeX。压缩包只含英文稿所需源文件、参考文献、类文件和图，不含实验摘要、权重或内部文档。

## 证据与复算

本目录下执行以下命令需要 Python、NumPy、pandas、SciPy 和 Matplotlib。以下脚本只读取已保存的数字，不启动仿真、训练或在线评测。更改数据后需要对照终端输出同步正文表格，再编译一次。表格文字没有自动改写功能。

~~~powershell
python evidence/analyze.py
python evidence/probe.py
python evidence/check_pairs.py
python evidence/plot_extras.py
python evidence/upgrade_analysis.py
python evidence/reviewer.py
python evidence/verify_upgrade_theory.py
~~~

- [episodes.csv](evidence/episodes.csv) 含 440 条 600 秒测试记录。A 为 8 组共 160 条，B 为 14 组共 280 条（`Hetero-MAPPO`、`w/o Peer`、`w/o PeerOpp` 均为 6 态 3 独立训练种子 `7/17/27`）。相同场景和到达种子核对实际到达指纹、到达数、仿真时间、非法动作和截断。A_batch 1 为较早的 66.674/s 运行，2 为同批消融及两次训练。A 原始记录没有异构带宽统计及按大小流的完工时间，留空。零样本为早期场景 A 策略的固定部署，不和场景 B 的重训结果合并。
- [validation.csv](evidence/validation.csv) 为场景 B 验证集 `Hetero-MAPPO`、6 态 `w/o Peer` 及 `w/o PeerOpp` 各 3 种子、4 个检查点、5 条轨迹，共 180 条记录。验证目标含非豁免切换费用，测试目标只计服务成本。
- [heads.json](evidence/heads.json) 含 3 个最新 13 维 6 态主方法检查点及 3 个匹配 6 态 `wopeer` 检查点的同伴残差参数与分层偏置，不含完整模型和优化器。probe.py 用矩阵乘法计算可控输入的响应，未执行新网络仿真。
- [scenario_b.csv](evidence/scenario_b.csv) 为 2026-12-19 从服务器复核的 1,780 条场景 B 记录。验证 300 条、开发 380 条、留出 380 条、参数与顺位 560 条、计算延迟 160 条。与旧表部分重叠，不可直接相加。字段保留服务成本、计时、流量指纹和运行状态等。场景 A 和零样本结果仅留存在旧表，不纳入本版。
- [check_pairs.py](evidence/check_pairs.py) 核对完整性及配对，复算验证选点、三项主要比较的 Holm 校正、边际置信区间和重计价阈值。每条轨迹内先平均训练种子，多顺位工况再平均顺位。开发与留出各自校正。单通道比较仅作探索。
- [upgrade_analysis.py](evidence/upgrade_analysis.py) 核对[第一组补充数据](evidence/upgrade)中的验证、冻结记录、测试配置、20 条测试结果和两张任务卡，并与原归档的实际业务到达指纹匹配。
- [reviewer.py](evidence/reviewer.py) 复算表 VI、表 VII 与式 57–58，按显示精度检查 170 个数字，重绘图 5 和图 8。另核对未完成流数、按原四个规则事后选优的历史参照、剔除种子 7 的敏感性及受控输入方向上的斜率与零点。该脚本读取本版 LaTeX 的表格和公式，改变排版或列顺序时需同步调整解析部分。
- [verify_upgrade_theory.py](evidence/verify_upgrade_theory.py) 用有理数复核随机捕获和释放的解析算例、上下界与策略差的方向，不启动仿真。
- analyze.py 复算开发集、场景 A、配对图和旧版重计价图，probe.py 读取残差权重和验证分数，plot_extras.py 重绘训练曲线和压力测试图。正文从未舍入值计算差分。旧版四态诊断图和 robustness_summary.json 只作历史记录，不再用于英文稿。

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
| B 零样本 | hetbw-b-1215/eval_w3/test_eval_clean/main_perf_runs.csv |
| B 补充消融与单通道 | hetbw-b-1217-w5/eval_w5_{wopeeropp,chan}/{test_eval_clean,val_eval_t2}/main_perf_runs.csv |
| B 留出 | hetbw-b-1217-w5/eval_w5_{unseen,wopeeropp_unseen,chan_unseen}/unseen_eval/main_perf_runs.csv |
| B 提前升级验证与冻结 | bw-upgrade-1219-r1/validation/{main_perf_runs.csv,protocol.json,frozen.json} |
| B 提前升级测试 | bw-upgrade-1219-r1/test/{main_perf_runs.csv,protocol.json} |
| B 压力与延迟 | hetbw-b-1217-w5/eval_w5_{sensitivity,delay}/*/main_perf_runs.csv |

新版表按工况、方法、流量种子和顺位去重，排除较早的 eval_w5 试跑。方法字段去掉批次前缀 w5_，coop_ 统一记为 hetero_。重复运行的成本相同，壁钟时间受并发影响。开发基线采用 eval_w5_3seed，留出基线取 eval_w5_unseen，与主方法同批。统计口径见[早版实验复核记录](REVIEW-20261219.md)，本版范围及引用依据以[最新版核查记录](AUDIT-20261219.md)为准。

### 投稿前需要定稿的内容

1. 确定目标刊物及作者信息，按其现行要求处理匿名评审、篇幅、致谢、基金、工具使用披露与数据可用性声明。BTRDR 前作暂按原稿的已投稿未发表状态引用，正式投稿时需更新。参考文献以本稿实际引用为准。
2. 1101–1120 已用于开发，2101–2120 是原版冻结策略的留出集，第一组补充对照已在同一批轨迹上作追加比较。若据此继续调参，需另留测试集。三次训练的结果不能当作三倍独立流量样本。
3. 第一组已完成。单独屏蔽等待特征和独立学习对照仍有证据缺口，待作者确定后再安排。计划和预算见[内部审稿记录](IEEE-REVIEW-20261219.md)。
4. 热点采用持续倍率和泊松到达。延迟注入包括实测计算时间和每轮固定 5 ms 加每活跃流 15 ms 两种工况，均未验证跨域信令或真实硬件能耗。
