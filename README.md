# 拓扑感知的主动多流路由研究框架

这是新论文的可运行研究框架，已对齐 [v12 研究大纲](docs/Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 完成连续时间 RL 训练环境与双通路异构图策略配置，提供“可预测几何（含可选 $J_2$ 摄动与大气余量）→ 随机到达 → BTRDR Top-8 候选 → FOU–PAT/终端/容量事件推进 → 双通路异构图 GNN–MAPPO 逐流选路 → 连续物理时间 GAE 与 PPO 更新”的完整闭环。

- **Gate 2 两流验收训练（$\delta=2\text{ s}, q=6\text{ s}, d=5\text{ s}$）**：
  ```powershell
  python -m leo_routing train --config configs/v12_gate2_two_flow.json --updates 4 --rollout-steps 16 --seed 7 --output outputs/v12_gate2_train
  python -m leo_routing evaluate --checkpoint outputs/v12_gate2_train/checkpoint.pt --steps 20 --seed 7 --output outputs/v12_gate2_eval
  ```
- **72 星 + FOU–PAT + $J_2$ 双通路异构图 R3 训练与评估**：
  ```powershell
  python -m leo_routing train --config configs/v12_rl_small.json --updates 4 --rollout-steps 16 --seed 7 --output outputs/v12_rl_train
  python -m leo_routing evaluate --checkpoint outputs/v12_rl_train/checkpoint.pt --steps 20 --seed 7 --output outputs/v12_rl_eval
  ```

非学习基线六种方案的文献依据、适配范围、公式与参数见 [docs/baselines.md](docs/baselines.md)，统一实验配置为 `configs/baselines.json`。现有学习原型已升级支持 `--arch {r3_hetero,r2_attention,legacy_homo}`、`--clip-mode {per_flow,joint}`、`--ablate-share`、`--ablate-port` 与 `--no-lookahead`。

已新增 `hybrid_pool`：传播/PAT/有效寿命三类动态候选、节点与端口两级去重、虚拟资源预留及按需补路，使用固定PAT代理分数选择。设计与诊断见 [docs/candidate_pool.md](docs/candidate_pool.md)，配置为 `configs/hybrid_pool.json`。

系统全景架构与数据流程图谱见 [docs/流程图谱.md](docs/流程图谱.md)（静态 Mermaid 多视角图谱 + 公式映射）与 [docs/workflow.html](docs/workflow.html)（直接用浏览器打开，支持切换 R3 训练、Gate 2 验收、加载评估、基线对比四种模式逐步播放，并可直达源码与 `docs/subdocs/` 知识笔记）。

二维/三维展示工具作为 Git 子模块位于 `external/Satellate-2D-visualization`。直接打开其中的 `leoRoutingWebUI.html`（二维）或 `leoRouting3DWebUI.html`（三维地球），可在页面载入本项目实验日志；支持方法切换、时间回放与路径叠加。可通过子仓库的 `export_leo_routes.py --run 实验目录 --view 3d` 导出带数据的离线页面，使用说明见 [docs/visualization.md](docs/visualization.md)。克隆时可运行 `git submodule update --init --recursive` 下载子模块。

## 快速运行

需要 Python 3.10 或更新版本。基础仿真仅用 Python 标准库；训练额外需要 PyTorch，测试需要 pytest。在项目根目录运行：

```powershell
# 可按需先建立虚拟环境，再安装基础包。
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .

# 跑72星、十对城市的端到端传播最短路基线；20步对应100秒。
python -m leo_routing simulate --config configs/baselines.json --steps 20 --seed 7 --output outputs/baseline

# 预测几何启发式：考虑PAT、几何寿命和剩余数据，尝试主动切换。
python -m leo_routing simulate --config configs/baselines.json --policy geometry_aware --steps 20 --seed 7 --output outputs/geometry_aware

# 六种基线在两个配对种子上各运行100秒，汇总CSV和逐运行日志。
python -m leo_routing compare --config configs/baselines.json --steps 20 --seeds 7 11 --output outputs/baseline_compare

# 动态候选池与完整图集中贪心对照；额外保存逐流候选诊断。
python -m leo_routing compare --config configs/hybrid_pool.json --policies centralized_greedy hybrid_pool --steps 20 --seeds 7 11 --output outputs/hybrid_pool_compare

# 安装训练和测试依赖；本地已有依赖时不必重复安装。
python -m pip install -e ".[train,dev]"
python -m pytest -q

# 已保留的最小训练入口（当前基线阶段无需执行）。
python -m leo_routing train --config configs/small_constellation.json --updates 2 --rollout-steps 16 --seed 7 --output outputs/train

# 将保存的模型用于独立环境评估。
python -m leo_routing evaluate --checkpoint outputs/train/checkpoint.pt --steps 200 --seed 7 --output outputs/evaluate

# 查看命令及可用参数。
python -m leo_routing --help
python -m leo_routing simulate --help
python -m leo_routing compare --help
python -m leo_routing train --help
python -m leo_routing evaluate --help
```

如果当前环境已具备依赖，也可不安装本地包，在 PowerShell 中先设置 `$env:PYTHONPATH = 'src'`，再使用上述 `python -m leo_routing ...` 命令。pytest 已配置 `src` 搜索路径。

当前场景为72星与十对城市，配置保存在 `configs/small_constellation.json`。使用相同随机种子可以重现实验输入；不同策略的对比应使用独立但同种子的环境。

### v9 环境验收

运行 `python -m pytest -q tests/test_environment_v9.py`，可复核并行建链、异向转向、共享槽位、同刻事件和 PAT 失败。环境配置设 `event_driven: true` 时，`delta_t` 表示全局心跳周期，`channel_slots` 缺省为每条边 4 槽。可用 `relay_processing_s: 0.005` 加入逐跳中继处理时延。按 v9 主实验计费时，将 `weights` 中的 `switch`、`pat_start`、`invalid`、`rejection` 置零，并设置 `allow_rejection: false`。

事件模式的 `step` 返回实际持时 `duration_s` 和边界原因 `decision_triggers`。按共同物理时域比较时，从 Python 调用 `step(actions, until=观测终点)`，达到终点后结束，并比较 `summary()["cost_per_physical_second"]`。命令行的 `--steps` 仍表示决策次数，事件模式下相同步数可能对应不同物理时长。

`shortest` 基线现在按完整当前几何图求总距离最短路，等价于传播时延最短；不受 Actor 的前 J 条候选截断。正在建立的目标持续保留，已服务流每步重算，等长时保持旧路。求解检查路径内部终端可行性，跨流占用仍由环境仲裁。此前的“保持路径、否则最少跳”策略保留为 `--policy keep_shortest_hops`。`proactive` 是简单几何寿命启发式。上述策略均不读取未来实际业务到达。

| 主基线命令名 | 决策依据 | 对照目的 |
| --- | --- | --- |
| `shortest` | 当前传播最短路 | 瞬时传播时延 |
| `persistent_shortest` | 有效服务路保持，失效后重新最短 | 路径稳定性 |
| `delay_bounded` | 旧路不超过最短路1.2倍则保持 | 稳定性与传播绕行折中 |
| `pat_aware` | 传播＋并行PAT瓶颈＋新边启动 | 当前建链与复用 |
| `geometry_aware` | PAT感知＋寿命安全门槛＋提前切换 | 未来几何与剩余数据 |
| `centralized_greedy` | 按ID逐流预留终端并复用共享边 | 简单集中多流协调 |

前两种是ILSR/ILPR思路的本文模型适配，第三种是DBR-style相对门槛适配；后三种为本项目自定义可解释启发式，不声称严格复现ISASR或STARM。六种均不主动拒绝业务，无路时等待；参考配置也显式关闭拒绝动作。参数在 `baselines` 映射下配置，运行目录保存实际参数。所有主基线在完整当前可见图上求路，`generate_candidates=false` 仅省略Actor预建候选；旧演示策略依赖候选，需将其设为true。

## 小星座与上一篇论文的十对源宿

小星座的可配置几何起点为 **6 个轨道面 × 每面 12 星 = 72 星**，高度 550 km、倾角 53°；这是新建的理想圆轨道测试场景，不复现旧 STK 历元。参数位于 `configs/constellation_small.json`，导出命令为：

```powershell
python -m leo_routing build-constellation --output outputs/constellation_small
```

输出 `satellites.csv`、`positions_eci.csv`、`geometric_isl.csv` 和 `summary.json`。几何可见边只检查距离和球形地球遮挡，尚不等于完成终端分配或已经 ACTIVE；10 秒采样也不等于精确连续接触边界。

十对地面城市及坐标已从上一篇项目的 `AddGroundStationAccess.py` 中 `DEFAULT_GROUND_STATIONS` 原样提取：见 `configs/traffic_pairs.csv`、`configs/ground_stations.csv`，来源记录见 `configs/traffic_pairs.provenance.json`。每对到达率 0.024/s 是本项目新设的占位值，不是旧论文参数。旧论文十对单独评价，新论文拟在同一环境中产生多流。

**当前接入状态**：72星几何、20个城市节点、十对随机业务已接入同一个 `RoutingEnv`。默认路径为“源城市—GSL—卫星ISL路径—GSL—宿城市”，其他城市不作为中继。卫星编号0–71，城市编号72–91，具体名称映射随实验输出到 `nodes.csv` 和 `traffic_pairs.csv`。城市身份在任务期间保持不变，接入卫星可随路由动作改变。

`WalkerMegaGeometry`（`mega_constellation.py`）使用 `constellation.py` 中的 WGS84 城市坐标，解析圆轨道转到 ECEF，并计算 GSL 仰角与斜距；ISL 在稀疏定向四端口候选池上检查球形地球/大气安全余量遮挡和距离。默认 `small_constellation` 仰角门限 0°、GSL 距离上限 4500 km（`mega_constellation` 默认 20°、2800 km）。零时刻格林尼治角为 0，这是测试初相位，不是旧 STK 历元。轨道与地球自转作为两个外生相位记录，不能仅凭星历可持续计算就断言稳态存在。

**几何精度约定**：运行环境默认每1秒采样可见性，左端结果保持至下一网格点；距离连续计算并在事件间采用中点积分。环境会在几何网格、PAT、到达、完成事件处推进，但这不代表已经精确求出真实可见性根。可用 `geometry_step_seconds` 调整分辨率，正式实验仍需做网格精度检查。

**资源与切换约定**：每星4个定向ISL终端（0–3，分别对应前/后/西/东四扇区）和1个独立GSL终端（4）；每座地面站可通过 `max_gsl_links_per_station` 配置接入候选卫星数（按 `Edge(sat, 4, gs, sat)` 各自绑定独立波束槽位）。GSL同样经历 OFF/PAT/ACTIVE，其PAT可单独配置。默认小星座场景GSL/ISL均为2秒（巨型星座默认 `gsl_pat_duration=0.0`），模型不含排队或容量竞争。

每对城市的0.024/s到达率合计0.24/s，数据量默认4–12 Mbit、有效交付速率1 Mbit/s。这些是新项目初始参数。短窗口内无接入、终端竞争和未完成任务都会影响结果，不保证每时刻每对城市均连通。

## 文件分工

按入口、场景、环境、非 RL 基线和 RL 策略分类的阅读索引见 [代码功能索引](docs/代码功能索引.md)。

| 文件或目录 | 职责 |
| --- | --- |
| `src/leo_routing/core/models.py` | 终端对物理边、链路三态、任务、原始动作与独立状态快照 |
| `src/leo_routing/core/config.py` | 决策间隔、PAT 模式（deterministic/fou）、切换协议、候选规模和成本权重 |
| `src/leo_routing/core/pat.py` | 式(6)各向同性 FOU–PAT 统计模型、冻结描述符与因果条件后验估计 |
| `src/leo_routing/core/candidates.py` | core 层统一 BTRDR Top-8 候选路径生成与路径窗口就绪特征（式(13)–(14)） |
| `src/leo_routing/scenario/geometry.py` | 可替换的几何接口与确定性接触计划 |
| `src/leo_routing/scenario/constellation.py` | 解析 Walker 轨道（可选 $J_2$ 摄动与大气层安全余量）、WGS84 地面站定义与几何导出 |
| `src/leo_routing/scenario/mega_constellation.py` | 统一的稀疏定向四端口 Walker 几何（`WalkerMegaGeometry`）：GSL 仰角/距离、视线角速度 $\omega_e$ 与向量化帧表缓存 |
| `src/leo_routing/scenario/two_flow.py` | 论文第 I-B 节与 E0/E5a 两流异向争用/同边共享 Gate 2 验收场景 |
| `src/leo_routing/scenario/traffic.py` | Poisson 到达与可复现的脚本业务输入 |
| `src/leo_routing/core/routing.py` | 候选路径生成及显式终端绑定 |
| `src/leo_routing/core/shortest_path.py` | 完整可见物理图上的传播最短路及距离候选 |
| `src/leo_routing/baseline/baseline_search.py` | 完整图PAT混合max–sum路径搜索与路径分数 |
| `src/leo_routing/baseline/candidate_pool.py` | 三类动态候选、路线/端口去重与多样性补充 |
| `src/leo_routing/baseline/hybrid_policy.py` | 池上联合选择、虚拟资源预留和按需补路 |
| `src/leo_routing/core/environment.py` | 原子仲裁、物理事件推进、数据交付、利用率积分、七项成本与统计 |
| `src/leo_routing/baseline/baselines.py` | 可解释的启发式参照策略 |
| `src/leo_routing/experiment/experiments.py` | 配对种子批量对照、到达指纹校验、成本分解及CSV聚合 |
| `src/leo_routing/scenario/scenario.py` | 组装星座、地面节点和业务参数 |
| `src/leo_routing/learning/` | 四层异构图构建、R3 双通路 / R2 注意力模型、连续时间 GAE 与 MAPPO 训练器 |
| `src/leo_routing/cli.py` | 仿真、训练和结果保存入口 |
| `tests/` | 可手算的物理事件测试与学习更新测试 |
| `outputs/` | 本地运行结果；不作为源代码或已确认论文结论 |

所有代码中的卫星和终端编号从 0 开始，论文符号仍可使用从 1 开始的编号。距离用米，时间用秒，演示数据用 bit、速率用 bit/s；更换数据单位时必须同步更换速率单位。

## 一次决策如何执行

1. 所有流读取同一份 `Snapshot`，同步提出 `KEEP`、`ROUTE(path)` 或 `REJECT`。没有路径的 `KEEP` 表示等待；已有目标的 `KEEP` 继续等待该目标 PAT。
2. 执行器按任务编号升序仲裁。每条请求先检查路径连通性、几何和整个物理边并集的终端约束，通过后才提交。失败请求不启动部分链路、不替策略重选路径，计入 `invalid`。
3. 物理时间推进到区间内最近的到达、PAT 完成、几何变化、任务完成或决策边界。只有整条服务路径 ACTIVE 时才扣减剩余数据，并按真实持续时间积分成本。
4. 剩余数据归零的任务正常完成；显式拒绝是失败退出。无人引用的物理边立即释放，仍被其他流引用的共享边继续保留。
5. 返回下一份快照、团队奖励 `reward = -cost`、分项成本和事件计数。环境持续运行，`terminated` 与 `truncated` 始终为 `False`。

到达发生在连续时间 `[start,end)` 内，新流从到达时刻开始计等待，下一个决策时刻才能提出接入请求。可通过 `env.add_flow(...)` 在当前时刻注入初始任务，但不能借此直接创建 ACTIVE 服务路径。

`make_before_break` 在新路径建立期间保留旧服务，要求新旧物理边并集可行。`break_before_make` 在事务获批后释放该流旧服务引用，再建立新路，产生中断；若新请求不可行，旧服务不会被失败请求拆除。共享边是否释放始终由全部流的引用共同决定。

## 与论文模型的对应关系

当前论文主稿为[研究大纲 v12](docs/Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md)。v11 的固定到达顺序稿见 Git 提交 `db71731`，v10 集中式策略见 `21c1b0a`，v9 见 `93bf45d`。v8 可在 `6385117` 中查阅，v7、SCI v2 和合并稿可在 `2c63cd0` 中查阅。

事件模式下可用 `python -m leo_routing train --config <事件模式配置> --order-mode random --order-seed 17` 运行 v12 顺序原型。设置 `--order-mode arrival` 或 `reverse` 可做固定顺序对照。用 `evaluate --checkpoint <检查点> --order-seed <排列种子>` 可在同一业务种子下换用独立排列种子。原型实现逐流物理掩码、采样快照回放和物理时间折扣，图编码使用完整图重算。论文双通路局部观测和完整实验矩阵仍需验证。

| 论文中的量 | 实现位置或约定 |
| --- | --- |
| 终端对边、OFF/PAT/ACTIVE、剩余 PAT | `Edge`、`LinkState`；PAT 与 ACTIVE 都占终端 |
| 剩余数据量与动作相关的完成时刻 | `Flow.remaining_data`；以 `rate` 在完整服务路径上交付 |
| 服务路径、目标路径及共享物理边并集 | `service_path`、`target_path`、环境资源执行器 |
| 式（16）七项成本 | `waiting/interruption/latency/rejection/switch/pat_start/invalid` |
| 式（17）长期平均目标 | 当前输出有限窗每步平均成本；长时收敛需另行实验与论证 |
| 奖励差分价值与式（31）TD | `R - g_hat + H(S_next) - H(S)` |
| 无折扣 GAE 与 PPO | 连续片段保留末状态 bootstrap，使用原始联合动作的概率比 |

成本前三项是“区间积分 / 决策间隔 × 对应权重”，其余四项是“真实事件次数 × 对应权重”。多个流共享同一物理边时，PAT 只按物理启动次数计一次；传播时延则按每条正在服务的流计费。

主动切换只计仍有旧服务时接受新路径的请求；失效后恢复接入不误计主动切换。基线代理评分用于选路，环境仍以式(16)的完整分项成本评价，二者不能混为一谈。

训练时 rollout 的末尾只是截取数据，不重置星座、链路、PAT 或任务，也不把 Critic 后续价值设为零。平均奖励基线在同批旧策略数据上估计，并在该次 PPO 更新期间固定。短片段均值只能作为工程近似，不能据此断言已估准稳态平均奖励。

关系图显式包含流、候选动作路径、物理链路和终端节点，特征区分地面终端、卫星GSL终端和GSL边。输入包括剩余数据与服务时间、链路三态和 PAT 进度、未来几何寿命、当前物理距离以及路径总距离；全局节点提供轨道/地球自转相位和当前流/链路数量。当前距离使策略能够区分同跳数路径的传播时延，预测寿命仅表示几何条件，不承诺未来终端空闲。

## 查看实验结果

每次运行将结果写入指定 `--output` 目录。概要统计包括到达数、完成数、拒绝数、未完成数、平均成本、完成率、拒绝率、平均完成时间、服务期间传播时延及实际交付量。训练还保存损失日志与模型检查点，便于检查采样和更新过程。

| 输出文件 | 内容 |
| --- | --- |
| `config.json` | 当前场景标签、随机种子与实际使用的环境/训练参数 |
| `nodes.csv` / `traffic_pairs.csv` | 实际使用的92个网络节点和十对业务的城市/节点映射 |
| `steps.jsonl` | 逐步成本、GSL/ISL启动数、未完成流及终端对服务/目标路径 |
| `summary.json` | 网络服务与逐城市对统计；训练另外含更新幅度、损失等诊断量 |
| `training.jsonl` | 每次 PPO 更新的损失、熵、梯度范数、联合概率比和平均奖励估计 |
| `checkpoint.pt` | 模型和优化器权重及训练配置；可用于加载策略评估 |

评估默认从检查点恢复训练时的星座、城市、业务参数、环境参数和动作集，重新生成独立到达序列。显式传入 `--config` 或 `--scenario` 才覆盖相应设定，`config.json` 记录最终值。缺少场景元数据的检查点需要显式指定配置或场景；旧 demo 检查点不能自动恢复原场景。

检查点目前不包含环境和随机数生成器的完整状态，不能据此精确恢复同一条实验轨迹。输出目录必须为空，重复运行请指定新目录以保留既有实验。

`compare` 另外生成 `runs.csv`（每策略/种子的标量指标）、`aggregate.csv`（各指标均值、有效样本数、样本标准差）与 `comparison.json`（状态、输入配对校验、完整汇总）。每个子目录保存该运行的配置、节点/源宿表、请求日志、分项成本和逐城市统计。同种子实际到达任务的指纹必须一致；完成时间没有样本时保留null，不当作零秒。当前没有隐式预热，所有统计都对应有限观察窗，不等于稳态结果。

这些统计有明确的观测窗边界：未完成任务仍留在网络，不能直接当成失败；平均完成时间仅对窗口内已完成任务统计，存在删失偏差；传播时延按服务流秒加权。比较策略时应统一负载、随机种子、观察时长，并为后续正式实验增加预热期、多种子重复和置信区间。

## 当前边界与后续替换点

- 默认场景使用理想圆轨道、球形地球ISL遮挡、WGS84站点和采样GSL仰角；尚未接入真实STK星历、J2和终端指向模型。自定义几何的 `next_event(t)` 必须严格晚于 `t`，并覆盖其所定义模型的可见性变化；连续距离中点积分与几何网格精度需单独检查。
- 暂不考虑容量、排队或共享速率竞争。多流共享 ACTIVE 边时仍各按自己的有效速率交付，不能据此讨论拥塞控制或吞吐容量上界。
- 候选路径生成与终端实例化均为小规模原型，默认候选数量、跳数有限；执行器不会用其他路径替代被拒请求。后续可在固定接口后优化候选集与大规模性能。
- 图策略原型使用共享全网图信息。它提供参数共享的逐流 Actor 与集中 Critic，但尚未完成严格的局部观测隔离，不能声称已实现仅依赖局部信息的分散部署。
- 平均奖励、差分价值和联合概率比更新均按当前思路落实，但稳态存在性、混合速度、估计偏差与大流数联合比率稳定性仍待研究；短训练能运行不等于收敛或具有性能保证。
- 演示成本权重、图特征及启发式参数用于建立可检查的起点，后续需要结合研究问题逐项确认，不能当作定稿参数或实验结论。

建议下一步先核对接触计划和切换协议的物理细节，再替换真实星历，随后固定图观测、候选生成与训练评估方案。
