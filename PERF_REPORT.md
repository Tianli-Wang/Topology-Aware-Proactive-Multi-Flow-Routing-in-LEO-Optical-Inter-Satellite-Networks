# Hetero-MAPPO 仿真与训练性能专项优化报告（Track 1：严格数学物理等价）

> **分支与环境**：`feature/performance`（基于 `64074c9` 增量演进至 Stage 4） | **配置**：`configs/v12_phase3_mega_heavy.json`（1,584 颗 Walker 卫星 Mega 星座 Heavy 场景） | **原则**：Track 1 默认关闭 `safe_keep_min_life_s`（该阈值门控归入 Track 2 算法分支），不改变物理模型、PAT 因果随机边界、奖励函数、GAE 与模型结构。

## 一、总体优化成效摘要

| 优化维度 | 历史文档基准 | 本机 Stage 0 基线 (64w) | Stage 3/4 最终结果 | 加速比 | 物理与数学等价性 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **训练单轮总耗时 (64w, Single GPU A100)** | `42.64 s/update` | `27.42 s` (`8.64+18.78`) | **`10.78 s`** (`7.87+2.91`) | **`3.96x`** vs 文档 / **`2.54x`** vs S0 | 15 轨迹 100% SHA256 一致；FP32 梯度 cos=`0.9999996` |
| **训练单轮总耗时 (32w, Single GPU A100)** | - | `31.26 s` (`11.98+19.28`) | **`12.99 s`** (`10.18+2.81`) | **`2.41x`** vs S0 | 同上 |
| **GPU 3-epoch PPO 更新 (Fixed Batch, A100)** | `26.64 s` | `17.62 s` (8x, `10283.2 MiB`) | **`2.64 s`** (32x 单卡) / **`1.487 s`** (2-GPU DDP) | **`6.67x`** (单卡) / **`11.85x`** (双卡) | BF16 chunk MaxGradDelta `7.81e-03`; 2-GPU FP32 cos=`1.0000134` |
| **Deterministic Eval `hetero_mappo` (15 轨迹 600s)** | `217.1 ms/step` | `229.49 ms/step` | **`202.43 ms/step`** | **`1.13x`** | 30/30 `actions_sha256` & `arrivals_sha256` 一致，误差 `0.000e+00` |
| **Deterministic Eval `btrdr_rand` (15 轨迹 600s)** | - | `115.30 ms/step` | **`42.23 ms/step`** | **`2.73x`** | 30/30 `actions_sha256` & `arrivals_sha256` 一致，误差 `0.000e+00` |
| **反事实回放 (`counterfactual_replay.py`, 4 seeds×224 状态)** | - | `607.98 s` | **`372.27 s`** (`scan=90.51s, replay=281.69s`) | **`1.63x`** | `224/224` 状态、`601784` 决策，最大数值差 **`0.000e+00`** |

> **目标达成情况**：Heavy 单轮更新时间已从历史基准 `42.64 s/update`（同机 Stage 0 基线 `27.42 s/update`）压降至 **`10.78 s/update`**（64 workers），显著超越第一阶段 `25–30 s/update` 目标及 `15–20 s/update` 探索目标。

## 二、硬件配置与复现基线口径

- **CPU 与 NUMA 架构**：`2x AMD EPYC 9754 128-Core (256 physical cores total, NUMA0/NUMA1)`，训练与采样固定绑定 NUMA1（避免跨 Node 内存与 IPC 穿透）。
- **GPU**：单卡基线与主扫描使用 `NVIDIA A100-SXM4-80GB (GPU 4 on NUMA1)`；Stage 3 异构双卡 DDP 评测使用 `NVIDIA A100-SXM4-80GB, NVIDIA RTX 6000D`。
- **线程环境变量**：所有采样、评估与测试均固定 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，防止 BLAS 线程过订阅。
- **数据来源**：所有指标均由 `outputs/perf_round2_heavy_s{0,1,2,3}/` 与 `$MAIN_REPO/outputs/studio_jobs/perf-*` 原始 JSON/CSV 经 `docs/perf_comparison_stages0_4.json` 自动抽取生成。

## 三、各阶段全链路扫描横向汇总（Heavy, 5 轮稳态均值）

| Stage | Workers | Collect (s) | PPO (s) | **Update 总耗时 (s)** | Tail (s) | Max/Mean | Observe (s) | BTRDR (s) | SampleRound (s) | EnvStep (s) | Pack+IPC (s) | Actor (s) | Critic (s) | H2D (s) | Peak VRAM (MiB) | Tree RSS (MiB) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 16 | 21.46 | 19.82 | **41.28** | 2.92 | 1.16x | 0.30 | 14.13 | 155.94 | 21.80 | 10.74 | 17.96 | 0.48 | 0.88 | 10955.9 | - |
| S0 | 32 | 11.98 | 19.28 | **31.26** | 1.74 | 1.17x | 0.63 | 14.38 | 158.81 | 22.67 | 10.85 | 17.45 | 0.47 | 0.86 | 11048.7 | - |
| S0 | 64 | 8.64 | 18.78 | **27.42** | 1.45 | 1.20x | 1.38 | 15.32 | 178.49 | 24.97 | 11.09 | 16.88 | 0.46 | 0.87 | 10648.4 | - |
| S0 | 96 | 8.98 | 18.89 | **27.87** | 1.51 | 1.20x | 2.58 | 17.45 | 214.06 | 30.76 | 11.68 | 16.93 | 0.46 | 0.88 | 10778.3 | - |
| S0 | 128 | 9.58 | 18.38 | **27.96** | 1.30 | 1.16x | 4.13 | 19.31 | 236.17 | 36.01 | 12.03 | 16.37 | 0.47 | 0.87 | 10460.7 | - |
| S1 | 16 | 20.00 | 3.13 | **23.13** | 2.66 | 1.15x | 0.28 | 13.71 | 145.80 | 22.28 | 4.22 | 2.33 | 0.49 | 0.14 | 3925.8 | 19939.8 |
| S1 | 32 | 11.11 | 3.10 | **14.21** | 1.64 | 1.18x | 0.69 | 14.02 | 145.40 | 22.44 | 4.20 | 2.29 | 0.47 | 0.15 | 3477.4 | 31490.4 |
| S1 | 64 | 8.18 | 3.19 | **11.36** | 1.21 | 1.18x | 1.31 | 15.09 | 168.14 | 24.70 | 4.19 | 2.28 | 0.46 | 0.17 | 3526.9 | 52932.3 |
| S1 | 96 | 8.56 | 3.29 | **11.85** | 1.48 | 1.21x | 2.66 | 16.90 | 190.64 | 29.89 | 4.32 | 2.27 | 0.46 | 0.20 | 3552.7 | 74646.2 |
| S1 | 128 | 9.19 | 3.34 | **12.53** | 1.13 | 1.15x | 4.15 | 19.12 | 219.87 | 36.68 | 4.43 | 2.21 | 0.47 | 0.21 | 3507.1 | 96788.5 |
| S2 | 16 | 18.02 | 3.17 | **21.19** | 2.17 | 1.14x | 0.28 | 13.72 | 120.93 | 22.30 | 4.16 | 2.35 | 0.49 | 0.15 | 4141.1 | 19975.1 |
| S2 | 32 | 10.38 | 3.07 | **13.45** | 1.68 | 1.20x | 0.60 | 14.03 | 120.85 | 22.81 | 4.00 | 2.26 | 0.48 | 0.15 | 3590.7 | 31495.4 |
| S2 | 64 | 7.73 | 3.19 | **10.92** | 1.11 | 1.17x | 1.60 | 15.36 | 142.32 | 25.79 | 4.21 | 2.28 | 0.46 | 0.17 | 3377.7 | 52930.1 |
| S2 | 96 | 8.02 | 3.25 | **11.27** | 1.20 | 1.18x | 2.73 | 17.26 | 162.76 | 30.71 | 4.45 | 2.24 | 0.46 | 0.19 | 3437.0 | 74667.8 |
| S2 | 128 | 9.04 | 3.33 | **12.37** | 1.13 | 1.15x | 4.11 | 19.18 | 187.31 | 37.95 | 4.39 | 2.20 | 0.47 | 0.21 | 3494.6 | 96678.5 |
| S3 | 32 | 10.18 | 2.81 | **12.99** | 1.46 | 1.17x | 0.64 | 14.04 | 121.02 | 22.57 | 4.11 | 2.02 | 0.47 | 0.13 | 7907.0 | 31449.8 |
| S3 | 64 | 7.87 | 2.91 | **10.78** | 1.22 | 1.19x | 1.55 | 15.36 | 142.57 | 25.63 | 4.15 | 2.02 | 0.48 | 0.14 | 7630.7 | 52851.2 |

## 四、分阶段实现原理与 9 项强制验收详情

### 阶段 0：全链路性能基线与 Profiling（Commit `9b58cca`）

1. **修改文件与原理**：在 `src/leo_routing/learning/parallel.py` 及 `scripts/{perf_round2,perf_round2_local,perf_round2_ppo,studio_simulation}.py` 中补齐细粒度计时器（`h2d_critic_s`、`h2d_actor_s`、`port_cache_s`、`gae_adv_s`、Worker 忙闲比与尾部等待、CUDA Peak VRAM），建立 Workers `16/32/64/96/128` 与 PPO Chunk `1x–8x` 扫描基线，并固定 15 条 600s 零延迟轨迹（`perf-s0-5`）与 4 seeds × 224 状态反事实回放基线（`perf-s0-6`）。
2. **性能基线**：64w 为同步收集最优点（`8.64s collect + 18.78s PPO = 27.42 s/update`）；`96w/128w` 因 IPC 与 `EnvStep` 锁/调度开销上升导致 `collect_wall_s` 回升至 `8.98s / 9.58s`。`perf-s0-4` 8x 分块 PPO `17.62s` 中 Actor 独占 `16.31s (92.6%)`，Critic 仅 `0.44s`；`perf-s0-3` 审计表明 Actor R3 局部子图严格节点/关系占比 P50 仅 **7.8%–9.3% / 10.4%–11.4%**，与全图前向 logits 绝对误差 **`0.000e+00`**（256 样本）。
3. **峰值显存与内存**：64w 峰值显存 `10648.4 MiB`（32w `11048.7 MiB`）；1x–8x PPO 峰值显存 `7739.8 -> 10283.2 MiB`。
4–7. **等价性锚点**：`perf-s0-5-heavy-eval-anchor`（`truncated_seeds=[]`，`30/30` 轨迹）`hetero_mappo mean_step_wall_ms = 229.49 ms`（总成本均值 `44585.90`，完成率 `0.913945`），`btrdr_rand = 115.30 ms`（`45049.31`）。`perf-s0-6-heavy-cf-baseline` 共扫描 `601784` 个决策、`224` 个状态，耗时 `607.983 s`。
8. **主要瓶颈揭示**：(a) PPO 中全图 Actor 编码占 92.6% 耗时与 ~6.6 GiB IPC 序列化；(b) Rollout 采样中全量扫描 `occupied_slots` 与 `sample_round` 验证占用高；(c) 评估与反事实回放存在多轮重复轨迹扫描。

### 阶段 1：Local Graph Rollout（R3 局部子图训练与预训练，Commits `7f1d376`, `41c84b8`, `ca2a0f5`）

1. **修改文件与原理**：修改 `src/leo_routing/learning/{graph.py,hetero_model.py,batching.py,trainer.py,parallel.py}` 与 `scripts/perf_round2.py`、新增 `scripts/verify_stage1_local_rollout.py` 与 `tests/test_ordered_mappo.py` 用例。核心原理是将 R3 局部子图构建从 deterministic eval 扩展至随机训练采样（`sample_round`）、BC 与 CF 预训练，并在 `FlowSample` 中保存局部子图与准确的 `local flow index`，同时保持全图 Critic 语义不变。
2. **优化前后性能对比**：64w 下 PPO 从 `18.78 s` 降至 **`3.19 s`**（**`5.90x`**，Actor `16.88 -> 2.28 s` **`7.40x`**），`Pack+IPC` 从 `11.09 s` 降至 **`4.19 s`**（**`2.65x`**），IPC 体积从 `6604.0 MiB` 压缩至 **`957.8 MiB`**（**`6.89x`**），单轮总耗时 `27.42 -> 11.36 s`（**`2.41x`**）。8x PPO 专项对比 `17.62 -> 2.91 s`（`6.05x`）。
3. **峰值显存与内存**：64w GPU 峰值显存从 `10648.4 MiB` 大幅降至 **`3526.9 MiB`**（降低 `66.9%`）；Tree RSS 分别为 `19939.8 MiB` (16w) / `31490.4 MiB` (32w) / `52932.3 MiB` (64w) / `74646.2 MiB` (96w) / `96788.5 MiB` (128w)。
4. **单元测试结果**：`pytest -q tests/test_ordered_mappo.py` 等核心套件 **55 passed**（最终在 Stage 4 合并后 5 文件回归 **87 passed in 94.47s**）。
5–6. **15 轨迹无延迟等价性**：`perf-s1-5-heavy-eval-verify` 相对 `s0-5`：`30/30` 轨迹（`hetero_mappo` 15 + `btrdr_rand` 15）`actions_sha256`、`actual_arrivals_sha256`、成本分项（waiting/interruption/switches）与事件计数（pat/isl/gsl starts, failures, arrivals, completions）全部 **`0.000e+00`** 差异；`hetero_mappo` `mean_step_wall_ms = 229.12 ms`。
7. **前向与梯度一致性（`perf-s1-1` 6/6 PASS）**：
   - `[1/6]` 46,785 样本（含 46,748 竞争样本）合批前向：`max_logits_diff = 7.033e-06`，同边共享/端口争用 `7.033e-06`，单样本 vs 合批 `3.338e-06`；
   - `[3/6]` GPU FP32 反向梯度：`actor_grad_max_abs = 5.662e-07`，最小余弦相似度 `0.9999996`，8-minibatch 参数差异 `3.156e-06`；
   - `[5/6]` Heavy 16 步在线配对采样：动作与掩码 `100%` 一致（`max_lp_diff = 0.000e+00`）；
   - `[6/6]` Heavy BC（`24.48 -> 22.66 s`）与 CF 预训练（`0.35 -> 0.33 s`）：`BC init=2.751e-08, final=5.330e-08`，`CF init=0.000e+00, final=3.729e-08`。
8. **遗留瓶颈**：训练采样中 `SampleRound` 耗时仍高（64w 下 sum=`168.14 s`），且每次候选动作验证都在扫描全网边集合构建 `occupied_slots`。

### 阶段 2：物理终端增量索引与内联批量动作验证（Commit `f212df5`）

1. **修改文件与原理**：
   - `src/leo_routing/core/models.py`：在 `Snapshot` 中新增 `occupied_terminals: dict[tuple[int, int], Edge] | None = None`。
   - `src/leo_routing/core/environment.py`：实现 `_build_terminal_index()`、O(|added|) 增量验证 `_validate_preview_action()`、`available_map` 优化的 `_valid_path()`、以及无中间临时字典/函数调用开销的扁平内联批量接口 `can_preview_actions(snapshot, fid, actions)`；在 `observe()` / `preview_action()` 中增量维护 `occupied_terminals`，并将 `_execute_ordered()` 改为零拷贝原地更新。
   - `src/leo_routing/learning/{graph.py,trainer.py,parallel.py}`：复用 `occupied_terminals` 于 `_sync_dirty` 与 `build_hetero_graph`，并在 `sample_round` 与 `_bc_warmup_actor_from_btrdr` 接入 `can_preview_actions`。
   - 注：32 步 Heavy 微剖析实测 `can_preview` 从 `28.34 ms/step` 降至 `5.18 ms/step`（**`5.47x`**，其中 `_valid_path` `2.47 ms/step`、终端/槽位互斥 `2.71 ms/step`），纯 Python 内联已充分接近边界，故未引入跨 C++17 边界 marshaling `dict/Flow/Snapshot` 的额外序列化开销。
2. **优化前后性能对比**：64w 下 `SampleRound` sum 从 `168.14 s` 降至 **`142.32 s`**，全链路 Collect 从 `8.17 s` 降至 **`7.73 s`**（32w `11.11 -> 10.38 s`；16w `19.99 -> 18.02 s`），单轮训练总耗时 `11.36 -> 10.92 s`。评估链路获益尤巨：`hetero_mappo` step wall 从 `229.12 ms` 降至 **`202.10 ms`**（`-27.02 ms/step`），纯 CPU `btrdr_rand` 从 `115.61 ms` 骤降至 **`42.31 ms`**（**`2.73x`**，单轨迹总耗时 `409.52 -> 191.14 s`）。
3. **峰值显存与内存**：64w GPU 峰值显存 `3377.7 MiB`，Tree RSS `52930.1 MiB`，新增终端索引对内存无明显增量（`<0.1%`）。
4. **单元测试结果**：在 `tests/test_environment.py` 新增 `test_stage2_terminal_index_and_batch_preview_equivalence` 覆盖同边共享、跨端点互斥、MBB 新旧路径并集与 CANCEL 语义；4 文件回归 **84 passed in 86.52s**。
5–6. **15 轨迹无延迟等价性**：`perf-s2-2-heavy-eval-verify` 相对 `s0-5` `30/30` 轨迹 `actions_sha256`、`actual_arrivals_sha256`、物理成本与事件计数全部 **`0.000e+00`** 误差。
7. **特征与梯度一致性**：`graph.py` 复用 `occupied_terminals` 后输入异构图特征与 Actor/Critic 掩码完全一致，无策略偏移。
8. **遗留瓶颈**：GPU PPO Chunk 默认 `8x`（SM 利用率 87.7%）、Critic 独立预热前 10 轮仍无谓打包与传输 Actor 局部图，以及全量端到端单卡 PPO 仍有优化空间。

### 阶段 3：GPU PPO 优化、Critic 预热裁剪、BC/CF 复用与双卡 DDP（Commits `9fb44df`, `208bb23`, `220fbf4`, `fe01d69`）

1. **修改文件与原理**：
   - `src/leo_routing/learning/batching.py`：`resolve_chunk_limits(..., local_actor_graph)` 针对 ≥64 GiB 显存与局部子图将单 chunk 上限提升至 `(8192 graphs, 1,048,576 edges)`（32x），并开启 `non_blocking=True` 异步 H2D；`pack_rollout_for_ipc(..., include_actor_chunks)` 支持按需裁剪 Actor 分块。
   - `src/leo_routing/learning/parallel.py` & `trainer.py`：CUDA 上启用 `Adam(..., fused=True)` 与 `zero_grad(set_to_none=True)`；在 `update_actor=False` 的 Critic 预热期跳过 Actor 分块打包、IPC 传输、H2D 与 port cache；在 `TrainConfig` 新增 `init_bc_checkpoint` / `init_cf_checkpoint` 跳过重复预训练。
   - `scripts/perf_round2_ppo.py`（1x–32x 扫描）与 `scripts/bench_stage3_ddp.py`（预热裁剪与异构 2-GPU DDP 基准）。
2. **优化前后性能对比**：
   - **PPO 分块扩展 (`perf-s3-1`, Fixed Batch)**：

| Factor | PPO (s) | Critic (s) | Actor (s) | H2D (s) | PortCache (s) | Peak VRAM (MiB) | SM Util (%) | BF16 MaxGradDelta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x | 10.99 | 1.01 | 9.44 | 0.09 | 0.34 | 1422.5 | 43.3% | 0.00e+00 |
| 2x | 5.99 | 0.64 | 4.99 | 0.07 | 0.19 | 1735.8 | 56.2% | 7.81e-03 |
| 4x | 3.41 | 0.47 | 2.63 | 0.07 | 0.14 | 2396.3 | 83.4% | 7.81e-03 |
| 8x | 2.89 | 0.44 | 2.22 | 0.06 | 0.10 | 3124.5 | 87.7% | 7.81e-03 |
| 16x | 2.74 | 0.44 | 2.07 | 0.06 | 0.10 | 4908.2 | 91.1% | 7.81e-03 |
| 32x | 2.64 | 0.44 | 1.98 | 0.06 | 0.10 | 7772.2 | 91.6% | 7.81e-03 |

   - **Critic 预热裁剪 (`perf-s3-2`)**：Worker 打包时间 `3.479 -> 0.460 s`（**`7.56x`**），IPC 体积 `957.8 -> 231.1 MiB`（**`4.15x`**），更新参数最大绝对误差 `3.18e-05`。
   - **双卡异构 DDP (`perf-s3-2`, A100 + RTX 6000D)**：端到端 3-epoch PPO `2.564 -> 1.487 s`（**`1.72x`**），Compute+NCCL `2.394 -> 1.311 s`（`1.83x`）。
   - **端到端 Workers 扫描 (`perf-s3-3`)**：32w `12.99 s/update`（PPO `3.07 -> 2.81 s`）；64w **`10.78 s/update`**（`7.87 collect + 2.91 PPO`，相对 `42.64 s` 实现 **`3.96x`** 加速）。
3. **峰值显存与内存**：32x PPO 单卡峰值显存 `7630.7 MiB`（不足 A100 80 GiB 的 10%）；2-GPU DDP 将 Rank 0 显存进一步由 `7618.0 MiB` 降为 `4617.0 MiB`（Rank 1 `4803.4 MiB`）；64w Tree RSS `52851.2 MiB`。
4. **单元测试结果**：在 `tests/test_ordered_mappo.py` 新增 `test_stage3_critic_warmup_pruning_and_pretrain_checkpoint_reuse`，4 文件回归 **85 passed in 87.80s**。
5–6. **15 轨迹无延迟等价性**：`perf-s3-4-heavy-eval-verify` 相对 `s0-5` `30/30` 轨迹 `actions_sha256`、`actual_arrivals_sha256`、物理成本与事件计数 **`0.000e+00`** 误差（`hetero_mappo 202.43 ms/step`, `btrdr_rand 42.23 ms/step`）。
7. **Actor/Critic 前向与梯度一致性**：单卡 32x 验证 BF16 梯度最大差 `7.81e-03`；双卡 DDP FP32 `actor_grad_cos_sim = 1.0000134`（`max_abs_diff = 3.58e-07`），`critic_grad_cos_sim = 0.9999999`。
8. **遗留瓶颈**：CPU 采样（`EnvStep + BTRDR`）现占 64w 更新总耗时 **73.0%**（`7.87 / 10.78 s`），GPU 端仅剩 `2.91 s`。

### 阶段 4：反事实回放架构重构（Commit `526c128`）

1. **修改文件与原理**：
   - 重构 `scripts/counterfactual_replay.py` 为 **两阶段“单次扫描 + 动态任务队列”架构**：
     - **Phase 1（`_scan_seed_reference`）**：每个 seed 从原先按 7 个分桶各扫一次（共 28 次参考轨迹扫描）合并为 **仅扫描 1 次**，利用 Stage 2 `can_preview_actions()` 批量筛选候选，并抽样序列化关键状态任务队列（`pack_counterfactual_state` / `restore_counterfactual_state`）。
     - **Phase 2（`_init_replay_worker` / `_execute_replay_task`）**：进程池启动后每个 Worker 仅创建一次只读星历环境模板（`bootstrap_env`），通过共享队列动态消费所有 `(seed, state, future_idx)` 任务，消除跨 seed/分桶静态切分的尾部长尾倾斜；同时在同一 `(state, future)` 下对仅需校验 1 次的 `BTRDR baseline`（`KEEP` / 非 KEEP 基线）实施单次计算并复用至所有偏离分支，并修补了 `clone_env_for_counterfactual` 对 `_ground_nodes`/`_has_edge` 与 `clone_snapshot_for_branch` 对 `occupied_terminals` 的克隆一致性。
   - `tests/test_cf_multifuture.py`：新增 `test_stage4_single_scan_queue_and_baseline_reuse` 验证单次扫描与多 future CRN/基线复用等价性。
2. **优化前后性能对比（4 seeds × 32 workers, `perf-s0-6` vs `perf-s4-1`）**：总壁钟耗时从 **`607.98 s`** 降至 **`372.27 s`**（`scan = 90.51 s` + `replay = 281.69 s`，总分支 `726`），实现 **`1.63x`** 提速（`seed=101` 单种子 preflight 耗时 `308.5 s`，4 种子合批动态调度后总耗时仅 `372.27 s`，均摊 `93.1 s/seed`）。
3. **峰值内存对比**：Phase 1 4-seed 并行扫描仅 7 进程，Tree RSS **`3636.5 MiB`**；Phase 2 全 32-worker 动态回放（35 进程树）峰值 Tree RSS **`25698.2 MiB`**（约 `734 MiB/进程`）。
4. **单元测试结果**：最终代码（Commit `526c128`）在 5 个回归测试文件上全量运行：**`87 passed in 94.47s`**（`tests/{test_cf_multifuture,test_environment,test_environment_v9,test_ordered_mappo,test_phase3_mega_and_baselines}.py`）。
5–7. **224 状态配对反事实等价性校验（`perf-s4-1` vs `perf-s0-6`）**：
   - 总决策样本量：`601784`（100% 匹配），各分类分桶计数 `100%` 一致（`bucket_counts_exact = True`）；
   - 全部 `224/224` 状态 × `726` 分支的 `c_30, wait_30, int_30, sw_30, c_60, wait_60, int_60, sw_60, delta_c30, delta_c60` 及汇总表全部 15 项统计字段最大绝对差 **`0.000e+00`**；
   - 自比较 CRN 误差 `max_self_crn_err = 0.000e+00`。
8. **遗留瓶颈**：Phase 2 现占全流程 `75.7%`（`281.7 / 372.3 s`），主要受制于 726 条 60s Heavy `BTRDR` 分支的 Python 事件循环步进；在当前 `32 workers` NUMA1 单节点物理核数约束下接近纯仿真线性吞吐上限，若需继续压缩可扩大 `--workers` 至双 NUMA 节点（64–128 workers）。

### 阶段 5（Track 2）：可选算法与采样机制加速开关（5.1 + 5.2 + 5.3，Commit `2f3eab7`）

> **边界声明**：本阶段全部开关在 `TrainConfig` 中默认保持 `None / False`，不影响 Track 1 严格数学/物理等价基准；仅当用户显式开启时改变动作掩码集合或引入 1 步策略滞后。

1. **修改文件与原理**：
   - `src/leo_routing/learning/trainer.py`：`TrainConfig` 新增 `dynamic_worker_steps`、`dynamic_worker_min_ratio`、`dynamic_worker_max_ratio`、`dynamic_worker_ema_alpha`、`async_rollout_overlap`、`async_clip_epsilon` 及其范围校验，旧检查点向后兼容默认全关。
   - `src/leo_routing/learning/parallel.py`：
     - **5.2 动态步数负载均衡**：`_rollout_worker_loop` 固定回传 `pack_s` 与 `worker_busy_s`；`update_worker_step_ema()` 平滑每事件真实耗时，`allocate_dynamic_worker_steps()` 基于单调分段线性二分投影 + 最大余数取整保证总事件预算 `total_events` 严格守恒（返回纯 Python `int`）。
     - **5.3 采样与更新异步重叠（1-step Stale Policy）**：拆分 `ParallelRolloutPool.collect()` 为 `start_collect()` + `finish_collect()`，在 `start_collect()` 内置轻量级后台管道接收线程 `_drain_pipes()` 持续排空子进程 Pipe 字节流（避免 64-worker 大载荷写满 OS 管道缓冲而阻塞 GPU 更新）；`train_parallel_mappo` 在完成 Critic 初值校准且启动 GPU PPO 更新前立即派发下一批采样，并在 `update_mappo_from_rollouts(..., is_stale_policy=True)` 首 minibatch 零额外前向开销记录 `stale_init_kl` / `stale_init_ratio_abs_dev` / `stale_init_clip_fraction` 及支持 `async_clip_epsilon`。
   - `src/leo_routing/experiment/phase3.py`：在 `[mappo_protocol]` 中显式打印生效的 Track 2 开关。
   - 新增 `scripts/bench_stage5_track2.py`（64w × 32 事件 = 2048 真实全量事件 5 组 A/B 基准与安全门控检查点生成工具）及 `tests/test_ordered_mappo.py` 两项端到端单测。
2. **64-Worker 真实全量负载 (`2048` 事件/轮) A/B 性能对比 (`perf-s5-1-heavy-track2-ab`)**：

| 实验配置 | SafeKeep | DynSteps | Async | **单轮总耗时 (s)** | 加速比 | 暴露采样 (s) | 异步跨度 (s) | 重叠节省 (s) | PPO (s) | Tail (s) | Max/Mean | Step区间 | Active流数 | Stale Init KL | Stale Clip% | Peak VRAM (MiB) | Tree RSS (MiB) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `T1_sync_baseline` | OFF | OFF | OFF | **18.00** | **1.00x** | 13.64 | 13.64 | 0.00 | 4.36 | 4.51 | 1.17x | 32–32 | 94182 | 0.0000 | 0.00% | 11163.0 | 61685.9 |
| `T2_5_1_safe_keep_15s` | 15s | OFF | OFF | **10.31** | **1.74x** | 8.98 | 8.98 | 0.00 | 1.34 | 3.21 | 1.16x | 32–32 | 5369 | 0.0000 | 0.00% | 5224.8 | 54334.5 |
| `T2_5_2_dynamic_steps` | OFF | ON | OFF | **17.91** | **1.00x** | 13.58 | 13.58 | 0.00 | 4.33 | 4.35 | 1.18x | 26–41 | 94197 | 0.0000 | 0.00% | 11201.2 | 61713.0 |
| `T2_5_3_async_overlap` | OFF | OFF | ON | **13.67** | **1.32x** | 9.14 | 13.67 | 4.53 | 4.53 | 5.05 | 1.19x | 32–32 | 94777 | 0.0020 | 1.55% | 11278.8 | 62520.7 |
| `T2_5_123_combined` | 15s | ON | ON | **9.14** | **1.97x** | 7.55 | 9.14 | 1.58 | 1.58 | 2.84 | 1.12x | 27–39 | 5215 | 0.0076 | 3.92% | 5158.1 | 54864.5 |

   - **5.1 (`safe_keep_min_life_s=15s`)**：单轮由 `18.00 s` 降至 **`10.31 s`**（**`1.74x`**）；`SampleRound sum` 从 `270.80 s` 骤降至 **`28.89 s`**（`9.37x`），可训练流从 `94182` 降至 `5369`（跳过 `94.3%`），PPO 由 `4.36 s` 降至 `1.34 s`（`Actor 3.21 -> 0.40 s`）。
   - **5.2 (`dynamic_worker_steps`)**：配额范围在 `26–41` 间动态调节，单独启用时从 `18.00 s` 降至 `17.91 s`（收益仅 `~0.08 s`，源于 Heavy 稳态泊松到达在连续 32-步窗口间具有随机突发波动，历史 EMA 单独预测窗口内突发幅度有限）；但与 5.1+5.3 联合时成功将负载不均 `Max/Mean` 由 `1.17x` 压至 **`1.12x`**（Tail `4.51 -> 2.84 s`）。
   - **5.3 (`async_rollout_overlap`)**：单独启用从 `18.00 s` 降至 **`13.67 s`**（**`1.32x`**），通过后台管道接收 thread + CUDA 并发将全部 **`4.53 s`** 的 PPO 更新完美隐藏到采样跨度中（实测 1-step 策略滞后 `stale_init_kl = 0.0020`，`stale_clip = 1.55%`）。
   - **三项联合 (`T2_5_123_combined`)**：在完整 `2048`-event Heavy 上进一步压缩至 **`9.14 s/update`**（相对 Stage 3 后的 `18.00 s` 再提速 **`1.97x`**，隐匿 PPO `1.58 s`，Peak VRAM `5158.1 MiB`）。
3. **峰值显存与内存**：启用 `safe_keep=15s` 后因 Active Actor 流减少 94%，Peak VRAM 从 `11163.0 MiB` 减半至 **`5224.8 MiB`**（联合分支 `5158.1 MiB`），Tree RSS 从 `61685.9` 降至 `54334.5–54864.5 MiB`。
4. **单元测试结果**：在 `tests/test_ordered_mappo.py` 新增 `test_stage5_dynamic_worker_steps_allocator_and_parallel_train` 与 `test_stage5_async_rollout_overlap_and_warmup_transition`，5 文件全量回归 **`89 passed in 99.71s`**。
5–7. **`safe_keep_min_life_s=15s` 评估吞吐与决策语义对照（`perf-s5-2` vs `perf-s3-4`, 15 轨迹 600s 零延迟）**：
   - 到达轨迹完全对齐（`arrivals_sha256 = 15/15`，`invalid = 0`，`truncated_seeds = []`）；
   - 评估耗时：`mean_step_wall_ms` 从 `202.43 ms` 降至 **`98.93 ms`**（**`2.05x`**，`elapsed 686.54 -> 356.69 s`）；
   - 策略语义与成本变化（直接将 `safe_keep=15s` 套用于未按 15s 重训的 seed-7 权重）：`only_keep_ratio` 由 `48.82%` 升至 `96.32%`，`switches` 骤减 `-94.54%`（`5345.1 -> 291.6`）、中断代价降 `6.47%`，但长生命流错失部分早期绕行致等待延迟上升 `24.14%`、总成本 `+7.80%`（`44585.90 -> 48063.73`）、完成率 `-0.0079`。**实证结论**：这验证了将 5.1 严格划归 Track 2 并保留默认 `None` 的必要性——若正式采用 `safe_keep=15s`，必须在训练与评估阶段成对启用并重训模型，不可混用或作为默认无损优化。

## 五、尚未解决的性能瓶颈与 Track 2 后续方向

1. **CPU 采样瓶颈迁移**：经 Stage 1–3 优化，PPO 更新已从 69% 占比压缩至仅 `2.91 s`（27%），`EnvStep`（`25.63 s` worker-sum）与 `BTRDR`（`15.36 s` worker-sum）已成为主要壁钟决定项。
2. **多 Worker 同步尾部等待（Tail Skew ~`1.19x`）与内存**：64w 上升后，同步栅栏下最慢 Worker 造成约 `1.22 s/round` 等待；进程树内存随 Worker 线性增长（64w `52.8 GiB`, 128w `96.7 GiB`）。后续可在不引入算法语义改动前提下探索进程池只读星历写时复制（fork COW）/共享指针压缩，以及按历史步耗时动态调整各 worker `rollout_events` 长度（依赖独立分支论证）。
3. **Track 2 使用建议（已作为独立开关完整交付并实测，默认关闭）**：
   - **快速超参粗扫**：组合开启 `TrainConfig.init_bc_checkpoint` / `init_cf_checkpoint` + `async_rollout_overlap=True`（1-step off-policy 无需改策略分布即可省去全部 `~4.5 s` PPO 壁钟时间），或按需配套 `safe_keep_min_life_s=15.0`（2048-event Heavy 可压至 `9.14 s/update`）；
   - **论文正式出表实验**：严格使用 Track 1 默认配置（`safe_keep_min_life_s=None, async_rollout_overlap=False, dynamic_worker_steps=False`），若作为正式算法门控引入 `safe_keep_min_life_s=15.0`，需全流程重训并在训练与评估保持一致。

## 六、关键复现命令清单

```bash
# 通用环境变量（Linux qx-server NUMA1 + GPU 4）
export PYTHONPATH=/home/wtl/Projects/leo-routing-perf/src:/home/wtl/Projects/leo-routing-perf:/home/wtl/Projects/leo-routing-perf/scripts
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=4

# 1. 回归单元测试（89 passed）
/home/wtl/miniconda3/bin/python -m pytest -q \
  tests/test_cf_multifuture.py tests/test_environment.py tests/test_environment_v9.py \
  tests/test_ordered_mappo.py tests/test_phase3_mega_and_baselines.py

# 2. Workers 全链路扫描（Stage 3: 32/64w）
numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/perf_round2.py --config configs/v12_phase3_mega_heavy.json \
  --checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --workers 32 64 --rounds 5 --warmup-rounds 1 --output outputs/perf_round2_heavy_s3/scan

# 3. GPU PPO 分块 1x–32x 扫描与 BF16 一致性
numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/perf_round2_ppo.py --capture outputs/perf_round2_heavy_s1/capture \
  --checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --factors 1 2 4 8 16 32 --output outputs/perf_round2_heavy_s3/ppo_suite

# 4. Stage 3 Critic 预热裁剪与异构 2-GPU DDP 基准
CUDA_VISIBLE_DEVICES=4,0 numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/bench_stage3_ddp.py --capture outputs/perf_round2_heavy_s1/capture \
  --checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --output outputs/perf_round2_heavy_s3/ddp_warmup

# 5. 15 条固定轨迹 600s 零延迟评估等价验证
numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/eval_main_performance.py --config configs/v12_phase3_mega_heavy.json \
  --checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --workers 30 --compute-delay-mode none --output outputs/studio_jobs/perf-s3-4-heavy-eval-verify

# 6. Stage 4 反事实回放重构（4 seeds × 32 workers）
numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/counterfactual_replay.py --config configs/v12_phase3_mega_heavy.json \
  --v3-checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --seeds 101 102 103 104 --workers-per-seed 8 --workers 32 \
  --output outputs/studio_jobs/perf-s4-1-heavy-cf-verify

# 7. Stage 5 (Track 2: 5.1/5.2/5.3) 64w 全量 2048-event A/B 实测
numactl --cpunodebind=1 --membind=1 /home/wtl/miniconda3/envs/vllm/bin/python \
  scripts/bench_stage5_track2.py \
  --checkpoint outputs/phase3_v3_heavy_seed7/train/hetero_mappo/seed_7/checkpoint.pt \
  --workers 64 --events-per-worker 32 --warmup-rounds 2 --measured-rounds 5 \
  --safe-keep-s 15.0 --output outputs/perf_round2_heavy_s5
```

## 七、关联提交记录

- `2f3eab7 feat(stage5): add Track 2 optional dynamic_worker_steps and async_rollout_overlap with benchmarks`
- `e6b9257 docs(perf): add PERF_REPORT.md and Stages 0-4 comparison CSV/JSON`
- `526c128 perf(stage4): refactor counterfactual_replay into single-scan + dynamic worker queue with baseline reuse`
- `fe01d69 fix(stage3): handle None grads, file-based rank results, and IEEE FP32 grad check in bench_stage3_ddp`
- `220fbf4 fix(stage3): use continuous_time_gae and pickle payload sizing in bench_stage3_ddp`
- `208bb23 fix(stage3): include 16x/32x in verify_one_minibatch v_orders and reuse completed ab summary`
- `9fb44df perf(stage3): optimize GPU PPO chunking/Adam, prune Critic-warmup actor IPC/H2D, add pretrain reuse & dual-GPU DDP audit`
- `f212df5 perf(stage2): add incremental terminal index and inlined batch action validation`
- `ca2a0f5 Use two-tier init/final equivalence thresholds for multi-epoch Adam BC and CF checks`
- `41c84b8 Fix Stage 1 single-vs-batch log_softmax check and enforce IEEE FP32 for equivalence audits`
- `7f1d376 Stage 1: Enable R3 local subgraph rollout for training, BC, and CF pretraining`
- `9b58cca Add Stage 0 performance profiling, PPO stage timers, and Studio wait-job queue support`
