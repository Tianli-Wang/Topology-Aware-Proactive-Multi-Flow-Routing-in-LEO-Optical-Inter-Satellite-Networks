# RL Training Studio

LEO Optical Network Research Platform 使用项目已有的连续时间逐流 MAPPO 训练器。进入 **New Experiment** 会载入 1,584 星的 `medium` 模板。启动前可直接编辑表单，也可切换到 Gate 2 双流等其他模板。

## 安装与启动

从仓库根目录，在已有 PyTorch 训练环境执行。CUDA 版 PyTorch 应沿用服务器现有的驱动配套版本。

```sh
python -m pip install -e ".[train]"
python -m pip install -r webui/requirements.lock
npm ci --prefix webui/frontend
npm run build --prefix webui/frontend
python -m uvicorn webui.backend.main:app --host 127.0.0.1 --port 8000
```

打开 [训练工作台](http://127.0.0.1:8000) 或 [交互式 API 文档](http://127.0.0.1:8000/docs)。Python 直接服务依赖和前端依赖分别见 requirements.lock 和 frontend/package-lock.json。浏览器验收使用本机 Microsoft Edge（Windows）或 Chrome（Linux）。

Linux 开发时执行 `bash webui/start.sh development`，打开 [Vite 开发地址](http://127.0.0.1:5173)。Windows 开发时在两个终端分别运行上面的 uvicorn 命令和 `npm --prefix webui/frontend run dev`。生产模式使用 `bash webui/start.sh production`。运行一个 Uvicorn worker，使用本机文件系统保存 WAL 数据库。

systemd 模板见 rl-training-studio.service，安装前修改 User、WorkingDirectory、虚拟环境和 StateDirectory。服务器仅监听 loopback。远程通过已有 Tailscale ACL 允许的 SSH 主机连接，在客户端执行 `ssh -N -L 8000:127.0.0.1:8000 user@tailscale-host`，浏览器仍访问本机 8000。服务本身未实现多用户身份与角色管理。

## 使用

### 启动 medium 流量实验

1. 在顶部选择运行目标，打开 **New Experiment**。默认选中的 `medium` 来自 `configs/webui/medium.json`，采用 1,584 星、24 个地面站和 36 组 OD，流量倍率为 1.0。
2. 在 **scenario** 中编辑 `traffic_scale`（统一缩放 36 组 OD 的到达率），在 **Training** 中编辑 `updates`、`rollout_steps` 和 `device`。初始配置为 55 个 Update、单 Worker 和 CPU。使用服务器 GPU 时将 `device` 设为 `cuda`，并按需要填写 `gpu_devices` 与 `num_workers`。
3. 点击 **创建并启动实验**。调优模板含 BTRDR 环境预热和行为克隆，首轮采样前会执行预热。若只想快速确认能否跑通，可将 `updates` 设为 1，将 **PPO** 中的 `warmup_seconds`、`bc_warmup_steps`、`critic_warmup_updates` 设为 0。
4. 想复用修改后的配置，先填写 `experiment_name`，再点击 **保存浏览器模板**，也可用 **导出配置** 保存 JSON。

### 从本机控制 asus-server

查看服务器路由回放时，从远端工作台的 Settings 打开「三维星座与终端资源」，点击「浏览」，进入「仿真仓库 outputs」并选择实验目录。查看器由本机提供，目录列表和回放数据经 SSH 获取。可载入的目录需要在同一个子目录下同时具有 config.json 与 steps.jsonl。Phase 3 训练输出中的 training.jsonl 用于 Training Monitor。

打开 [本机工作台的服务器视图](http://127.0.0.1:8000/?target=asus-server)，或在页面顶部「运行目标」选择 asus-server。看到「SSH 已连接」即可新建实验、暂停、恢复、停止或查看服务器资源。原有本机实验可切换回「本机」查看。每个标签页独立选择目标。

验证与全量仿真统一通过 WebUI 启动或登记。在项目根目录使用项目 Python 环境运行 `python scripts/studio_simulation.py --job <唯一任务名> --name <显示名> command -- <原命令及参数>` 可登记脚本仿真。独立 Phase 3 检查点评估可改用 `eval` 子命令，展示已完成轨迹数，参数见 `python scripts/studio_simulation.py --job help --name help eval --help`。Dashboard 显示运行中任务。Training Monitor 的顶部实验下拉框同时列出托管实验与 CLI 任务，包括近期完成和失败的 CLI 任务。状态和独立评估文件写入 `outputs/studio_jobs/<唯一任务名>`。

本机 API 使用已配置的 OpenSSH 别名与密钥，在随机本机端口建立到服务器 127.0.0.1:18765 的 SSH 转发。HTTP 控制、日志、资源采样、报告下载和 WebSocket 训练事件经此通道传输。SSH 断线时远程页面暂停控制并自动重试，重连后补读服务器指标。模型与完整实验文件保存在服务器部署目录的 outputs/studio 下。训练控制页面只管理这个服务创建的实验。

服务器控制 API 使用用户级 systemd 服务 rl-studio-control；登录服务器后可用 `systemctl --user status rl-studio-control` 和 `journalctl --user -u rl-studio-control` 检查状态及启动日志。安装模板见 rl-studio-control.service。浏览器端到端验收命令为 `node webui/frontend/ssh-smoke.mjs`，会实际创建一个两轮的服务器 CPU 实验。

1. New Experiment 可选择仓库模板或浏览器保存的模板，导入 JSON，修改训练、PPO、模型、管理参数或直接编辑环境与场景 JSON。多卡选择指定 CUDA 可见范围，当前优化器使用单卡。训练与评估各有一个执行槽。
2. Dashboard 和 Training Monitor 根据真实事件展示采样、优化和 Update。WebSocket 重连补读历史。曲线支持三类横轴、五轮滑动均值、实验比较、CSV、JSON、SVG 和 PNG 导出。缺失值留空。估计剩余时间采用最近五轮采样和优化的实测耗时，不含排队与暂停。
3. Pause、Stop、手动保存均由训练进程在 Update 边界执行。暂停保留进程、Worker 和显存。Force Stop 仅针对当前平台记录并核实身份的进程。停止的实验可通过 continue 创建近似续训任务，再点击 start。该任务使用父模型和两组 Adam 状态，重新创建环境、Worker 与随机序列，从零记录本次新增 Update。
4. Checkpoints 中的编号模型和 latest.pt 均通过同目录临时文件替换。共享网络只写一份 state_dict。eval_interval 默认为 0；正数表示每隔指定 Update 生成编号模型并排队做独立 CPU 评估。自动评估固定种子 10007、20 步、原实验场景与负载，以平均单位物理时间代价最低选择 best.pt。选择依据记录在 best.json；这是可复现的短窗工程默认值，论文评估应另选评估窗与多个种子。
5. Evaluation 和 Baseline Comparison 支持选择编号模型、种子、步数、可用场景的流量倍数。配对比较使用现有 evaluate_methods_parallel 与 BTRDR-Rand，保留到达指纹核验和多种子均值、标准差；页面可选择场景模板并查看均值及一个标准差区间。评估报告和 CSV 独立保存。Ablation Study 对所选种子创建 Full、Without Share、Without Port、Without Lookahead 四类 R3 训练。
6. System Resources 采集 CPU 利用率与温度、每核心负载与温度（传感器可用时）、内存、Swap、磁盘与本平台进程；NVML 可用时显示 GPU 及进程显存。CPU 温度优先读取 IPMI BMC 的 CPU 插座传感器（需要 `ipmitool`，`sudo -n` 可用时自动使用），其次在 Linux 通过 psutil 读取 coretemp/k10temp 等、在 Windows 读取 LibreHardwareMonitor WMI 数据，最后回退 ACPI 热区（可能滞后且不区分核心）；无可用传感器时显示“不可用”。IPMI 的多个 CPU 插座温度分别列出，卡片中的主温度为其中最高值。若服务单元设置了 `NoNewPrivileges=yes`，`sudo` 会被禁止提权，需添加 `NoNewPrivileges=no` 的 systemd drop-in（或改为授权 `/dev/ipmi0`）；IPMI 查询有 10 秒短缓存，避免资源页轮询反复触发慢查询。GPU 启动前按 NVML 编号核查其他计算进程和显存，当前空闲判据为无计算进程且已用显存不超过 256 MiB。此检查仅反映启动时采样。Settings 提供主机配置和既有 2D/3D 拓扑查看器入口，查看器读取用户选择的兼容仿真日志。
7. 默认数据目录在 outputs/studio，可在启动服务前用 RL_STUDIO_DATA 指定其他专用目录。建议 Windows 使用短路径。每个 UUID 目录保留原始配置、版本元数据、metrics.jsonl、summary.json、logs、training、checkpoints 和 evaluation。归档隐藏列表项，原始数据保留。

## 集成与验证

训练入口为 src/leo_routing/learning/parallel.py 的 train_parallel_mappo。适配层 runner.py 使用可选观察器记录 rollout、epoch、update、生命周期边界并生成检查点。训练诊断读取核心指标。每个 Worker 的采样耗时额外计时。PPO 损失、连续时间 GAE、奖励、Actor/Critic 结构、动作掩码与环境转移使用原实现。

从仓库根目录复验：

```sh
python -m pytest webui/tests tests/test_ordered_mappo.py tests/test_phase3_mega_and_baselines.py
npm --prefix webui/frontend run build
node webui/frontend/smoke.mjs
```

在 Windows 开发机已实测原 CLI 的 1 Update、4 步 CPU 训练；浏览器新建 2 Update 的训练、刷新、真实配对评估；生命周期测试验证暂停、服务重建、继续、停止、自动评估选优和近似续训，并与未接入观察器的同种子模型逐张量比对。既有 MAPPO 与 Phase 3 回归覆盖双 Worker。浏览器验收使用独立临时目录和随机 loopback 端口。

## 适用边界

核心指标图各自显示趋势。训练指标比较前五个和最近五个有效 Update 的中位数，以窗口内中位绝对偏差和 1% 相对变化过滤小幅波动。Value Loss、Entropy 和 Approx KL 显示变化方向，供结合采样条件和实际策略表现解读。时延评价仅比较同一评估协议下两个不同模型 Update，重复评估同一模型时取最近结果。趋势标签为描述性提示，不参与训练或模型选优。

Training Monitor 并排显示 Mean Reward、Explained Variance、Value Loss、Entropy、Approx KL 和 Evaluation E2E Delay。训练曲线的横轴是 Update；时延图以独立评估完成时间为横轴，显示评估器跨种子汇总的平均端到端时延（ms）。脚本任务每五秒读取一次，最多展示最近 100 条完整 Update 记录。配对评估结束后，从同一训练种子和方法的标准评估报告读取时延；没有有效观测时留空。

本次全量回归为 147 项通过，已有张量转标量测试出现 1 条 PyTorch 警告。最终生产包通过 TypeScript 和 Vite 构建。Edge 已核对实际 WebSocket 帧中的 Rollout、PPO、Epoch、Update 四类事件。生产包包含完整 ECharts，Vite 对大于 500 kB 的资源块给出体积提示。

- Worker 环境与队列未序列化，检查点支持近似续训。进程内暂停恢复保留其现场。
- 当前工作台没有训练过程的逐步拓扑快照、GNN 编码/图构建分项计时、独立评估 P95/P99 时延分布。可用评估指标以原评估器的报告为准。
- 当前仓库非学习基线注册表含 BTRDR-Rand。工作台未接入需要额外训练权重的 GRouting 和 DGA-IES。原有研究脚本继续可用。
- Linux systemd、Tailscale、GPU OOM、真实多 GPU 设备占用及跨主机部署需在目标环境验收。
