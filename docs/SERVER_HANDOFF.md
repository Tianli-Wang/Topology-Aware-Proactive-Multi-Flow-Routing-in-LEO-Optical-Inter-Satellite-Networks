# Phase 3 Linux 服务器交接说明（Context Handoff）

本文档随仓库同步，用于在切换至 Linux 服务器后，帮助新的 Antigravity 会话快速恢复此前在本地完成的设计决策、性能优化、实验修复与运行约定，无需依赖旧机器的对话历史。

---

## 1. 当前项目进度（截至本地 `b5d3462`）

- **已完成**：
  - 论文 v12 主体环境与算法：`WalkerMegaGeometry`（1,584 星 72×22 星座、36 热门 OD、FOU-PAT 因果模型、连续时间事件驱动仿真）、单一 BTRDR 候选引擎、`Main-Perf` 五方对比与消融、以及 `Proto-Order` 四协议族；
  - Gate 2 两流竞争与协议反转多种子验证，以及 Phase 3 1,584 星本地冒烟联调；
  - 迁往服务器前的全部审阅修复与对齐均已落地：C++ 原生入口索引/CSR 越界校验、各轨迹独立派生 `pat_seed`、DGA-IES `elite_state` 深拷贝保存与按 `workers` 对齐交互预算、`setup.py` 可选编译回退与 `--require-cpp` 严格校验；
  - 全量测试 `pytest -q` 全部通过（含完整列表与 10 路等价并列排序校验、越界/CSR 异常校验、`pat_seed` 独立派生及 `elite_state` 校验）。
- **待开展（当前正要进入的阶段）**：
  - 在 Linux 多核服务器上开展 **Phase 3 正式全量实验**：三档负载（`configs/v12_phase3_mega_{light,medium,heavy}.json`）× 5 个训练种子（`7, 17, 42, 73, 101`）的训练、`600s` 配对评估（含 `compute_delay` 对照）与 `Proto-Order` 评估。

---

## 2. 近期关键提交与已落地结论

| 提交 | 内容与结论 |
| :--- | :--- |
| `9cfe965` / `a5332aa` | 默认开启终端 `tqdm` 单行原地刷新进度条（`core/progress.py` 使用 `disable=None`，非 TTY / 重定向日志文件自动静默；常规命令不加 `--no-progress`）。 |
| `97948dd` | 修复 4 项公平性与统计严谨性问题：<br>1. **GRouting** 按物理执行顺序使用带前序流占用的下一步图/掩码做 Double-DQN bootstrap；<br>2. **DGA-IES** `_centered_ranks` 对并列回报采用平均秩，消除全员同分伪梯度；<br>3. **评估截尾隔离**（`parallel.py`）：正式汇总仅纳入同一种子组内全部方法均未触及 `hit_max_steps` 且到达指纹严格一致的运行，截尾组进入 `truncated_seeds`；<br>4. **`Proto-Order` 顺位等待分箱**：直接归组环境精确物理积分 `env.flow_waiting_seconds`，保证早/中/晚三箱之和与环境总等待流秒严格守恒。 |
| `dce4e7f` | 新增 `SharedWalkerGeometryTable`（`multiprocessing.shared_memory` 跨进程只读零拷贝共享 1,584 星帧表，已接入 `parallel.py`、`grouting.py`、`dga_ies.py`、`proto_order.py`）。 |
| `cf6d1bf` / `b5d3462` | 新增并重命名 C++17 扩展 `leo_routing.core.btrdr_search`（`src/leo_routing/core/btrdr_search.cpp`）：利用 `Snapshot.btrdr_frame` 帧静态底表 + 仅几十条占用边增量覆写 + C++ 原地 CSR 构建与释放 GIL 的批量 Dijkstra/A*，将 1,584 星 BTRDR 从 `98.86 ms/step` 压缩至 `1.74 ms/step`（**`56.97x`**），端到端决策提速 **`9.64x`**。 |
| 迁移前审阅修复（本轮） | 1. **C++ 边界校验**：`ranked_routes_fast_edges` / `ranked_routes_fast_batch` 在进无锁搜索前校验边端点、CSR `indptr` 单调性与终点、邻居与查询节点范围，越界统一抛 `ValueError`；<br>2. **独立 PAT 随机种子**：`build_env_from_raw` 从轨迹种子派生 `traffic_seed` 与 `pat_seed = seed * 1000003 + 17` 传入 `RoutingEnv(..., pat_seed=...)`，不再共用 `_seed=0`；<br>3. **DGA-IES 预算与精英修复**：`base_vec = theta_param.detach().clone()` 修复 `elite_state` 漂移；`phase3.py` 未传 `--population-size` 时默认按 `workers` 偶数对齐（如 24 workers → 种群 24），使环境交互步数预算与 MAPPO 对齐；<br>4. **可选编译与后端护栏**：`setup.py` 无编译器时允许回退纯 Python（设 `LEO_REQUIRE_CPP_EXT=1` 强制编译）；`phase3.py` 与 `run_phase3_server.sh` 统一记录 `btrdr_backend` 并支持 `--require-cpp`。 |

---

## 3. 已达成的关键技术共识（勿重复走弯路）

1. **`geometry_step_seconds = 5.0` 与 `delta_t = 1.0` 的关系**：
   `5.0s` 仅是轨道可见性查表网格步长（550 km LEO 每 5s 轨道推进约 $0.31^\circ$）；在此 5s 帧内部，`1s` 决策心跳仍按连续剩余寿命 `boundary_end - time` 校准主动预建链时机，泊松到达、流完成与 FOU-PAT 建链事件均在连续时间推进。
2. **`env.observe()` 保持纯 Python**：
   当前单步耗时瓶颈已从 BTRDR 转移至 `env.observe()`（约 `50 ms`，主要为字典拷贝与 `LinkState` 构造）。因其直接服务全部 RL 与策略观测边界，**不建议用 C++ 重写 `env.observe()`**；若未来确需再加速，应采用纯 Python `MappingProxyType + ChainMap` 帧级增量方案。
3. **计算特征为严格 CPU 密集型**：
   本地 RTX 4070 Ti SUPER（4 workers）基准实测：32 步 GPU 更新仅 `0.641s`、峰值显存 **`32.19 MB`**，吞吐 `30.23 steps/s`。换更高算力显卡几乎无加速，**提升服务器效率的核心是 CPU 物理核数与多任务并发**：
   - 将 `--workers` 设至单 NUMA 节点核心数附近，并锁定 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`；
   - 因显存仅 ~32 MB，可考虑同卡并发多档负载或多种子任务以吃满整机 CPU 核。

---

## 4. Linux 服务器首次部署与运行 Checklist

### 第一步：编译 C++17 扩展与检查共享内存容量（必做！）
`.pyd` / `.so` 被 `.gitignore` 忽略，拉取代码后必须在服务器激活对应 Python/Conda 环境并编译 `.so`（设 `LEO_REQUIRE_CPP_EXT=1` 确保失败不静默跳过）：

```bash
LEO_REQUIRE_CPP_EXT=1 python setup.py build_ext --inplace
python -c "from leo_routing.core.candidates import has_cpp_btrdr; print('has_cpp_btrdr =', has_cpp_btrdr())"
df -h /dev/shm
```
**务必确认输出 `has_cpp_btrdr = True`**（即生成 `src/leo_routing/core/btrdr_search.*.so`），且 `/dev/shm` 有充足空闲空间（`DGA-IES` 默认 100 代 × `phase_stride_s=30` 会额外覆盖 2,970 秒几何表）。`scripts/run_phase3_server.sh` 已全量开启 `--require-cpp`，缺失扩展会在启动时立即报错。

### 第二步：单组基准核验、24-worker 共享内存短跑校验（开长任务前先做）
```bash
pytest -q tests/test_phase3_mega_and_baselines.py
python -m leo_routing.experiment.phase3 benchmark --config configs/v12_phase3_mega_medium.json --workers 24 --device cuda --require-cpp
# 24-worker 短跑确认服务器 /dev/shm 能完整挂载 DGA-IES + 正式几何表规模：
python -m leo_routing.experiment.phase3 train --config configs/v12_phase3_mega_medium.json --method dga_ies --seed 7 --workers 24 --updates 2 --rollout-steps 4 --phase-stride-s 30 --require-cpp --output /tmp/shm_probe_dga
```

### 第三步：启动 Phase 3 仿真（建议先跑单种子摸底，再跑全量 5 种子）
服务端统一脚本为 `scripts/run_phase3_server.sh`（支持 `numactl` 绑核与 BLAS 单线程限流）：

```bash
# 建议先用 medium 单种子摸底收敛与 600s 评测耗时
SEEDS="7" GPU_ID=0 NUMA_NODE=0 WORKERS=24 bash scripts/run_phase3_server.sh medium

# 摸底确认无误后跑全量 5 种子（light / medium / heavy 可按 CPU 核数拆分并发）
GPU_ID=0 NUMA_NODE=0 WORKERS=24 bash scripts/run_phase3_server.sh medium
```

### 第四步：出表验收清单
- 评测汇总 JSON 中确认 **`truncated_seeds` 为空**（无任何 `hit_max_steps` 截尾进入均值）；
- 确认同一种子组下各方法到达序列 SHA256 指纹校验通过；
- 如修改代码并测试通过，按 `AGENTS.md` 执行本地 Git 提交（排除 `outputs/`、`build/`、`*.so`、`*.pyd`）。

---

## 5. 关键文档与代码索引

- 工作区全局约定与 Git/测试规范：`AGENTS.md`
- 论文最新研究大纲与实验矩阵：`docs/Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md`
- C++17 BTRDR 核心：`setup.py`、`src/leo_routing/core/btrdr_search.cpp`、`src/leo_routing/core/candidates.py`
- 星座共享内存表：`src/leo_routing/scenario/mega_constellation.py`（`SharedWalkerGeometryTable`）
- 并行训练与 600s 评测汇总：`src/leo_routing/learning/parallel.py`
- 服务器启动入口：`scripts/run_phase3_server.sh`
- 三档正式配置：`configs/v12_phase3_mega_light.json`、`configs/v12_phase3_mega_medium.json`、`configs/v12_phase3_mega_heavy.json`
