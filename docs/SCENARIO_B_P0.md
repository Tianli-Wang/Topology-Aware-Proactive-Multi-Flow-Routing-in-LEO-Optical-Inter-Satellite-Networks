# 场景 B 的中断与主动切换审计

2026-12-17 新增诊断记录。基于 caea410，保留原始论文、正式模型和已归档结果。本记录仅覆盖训练种子 7 的原始 CSV，未复现服务器上的逐流事件。

## 原始数据结论

按 1101–1120 逐局匹配业务指纹、业务种子、PAT 种子、顺位种子和 600 秒时长。20 局均无非法动作，Hetero-MAPPO 18 胜 2 负。表中差额均为 Hetero-MAPPO 减 BTRDR-BW。只列累计中断上升的 5 局。

| 测试种子 | 综合成本差 /s | 中断差（流秒） | 错失次数（本文 / 基线） | 每次错失对应中断流秒（本文 / 基线） |
|---|---:|---:|---:|---:|
|1102|+0.883|+731.98|57 / 57|41.04 / 28.19|
|1104|−3.885|+445.31|57 / 61|75.07 / 62.85|
|1106|−3.195|+153.81|55 / 70|65.74 / 49.45|
|1113|+0.218|+1125.19|52 / 71|81.66 / 43.96|
|1115|−0.401|+840.93|49 / 63|63.25 / 35.85|

20 局错失总数由 1323 降至 1053，累计中断流秒除以总错失次数由 45.68 增至 47.89。19 局错失次数下降，11 局每次错失对应中断负担上升。该比值包含零时长恢复、观察窗末尾尚未恢复等情况，不能解释为已恢复事件的平均恢复时间。

1113 的中断额外成本为 3.751/s，小于等待收益 4.419/s。若时延不变，该局仍可获胜。增加的时延成本 0.886/s 使净差转正。1102 单独的额外中断成本已经抵消等待收益。败局平均额外切换 136 次，胜局平均额外切换 152 次。只看切换总数无法解释这两次落败。

## 复核与追踪

只读汇总可在本机执行。每次追加一组 --runs 即可加入另一训练模型。最新版训练种子 17 需要使用 eval_w4，不能混入旧 eval_w3_s17。

```bash
python scripts/audit_hetbw.py --runs outputs/paper_check/eval_w3.csv w3_full_s7
```

后续仿真、训练、评估仅在 asus-server 同步代码后经 Studio 启动。以下命令在服务器项目根目录运行，先从对应 test_eval_clean/main_perf_runs.csv 的 method 列及 val_selection.json 核对模型别名和权重路径。每个任务启动后在 WebUI 核对任务卡。输出目录和任务名须唯一。

```bash
cfg=configs/v12_phase3_mega_hotspot_hetbw.json
root=outputs/hetbw-b-1215
python scripts/studio_simulation.py --job p0-b-1217 --name "Hetero-MAPPO 场景 B 中断追踪" command -- python scripts/run_hetbw_audit.py \
  --runs "$root/eval_w3/test_eval_clean/main_perf_runs.csv" w3_full_s7 "$ckpt7" \
  --runs "$root/eval_w4/test_eval_clean/main_perf_runs.csv" "$method17" "$ckpt17" \
  --runs "$root/eval_w4/test_eval_clean/main_perf_runs.csv" "$method27" "$ckpt27" \
  --output outputs/p0-b-1217
```

matrix.json 记录各模型胜负和逐局分项。pair 文件按中断事件次数与观察时长对称分解，分别统计起因和恢复状态，列出增加中断最多的十条流。追踪保留中断前备路状态、剩余数据、速率、各状态占用流秒及右删失标记。候选阻塞是最近决策顺位上的观测，只有全部候选受相应资源约束才归入这一类。它不能单独证明某次切换造成中断。先检查逐流流秒与环境积分守恒，再检查分数及关键指标与原始记录一致。比较 1113 与 1115 等反例时应同步检查时延和初次等待。

## 反事实回放与候选模型

无 --fit 时只记录样本。每段随机起点后分别选择一次符合条件的保持和主动切换决策，最多各一次，不能用于估计全体切换的有效比例。当前轮保留相同顺位和前序动作，改变焦点动作后重新推理其余业务，后续按物理时间与流号固定顺位。分支共享外生业务和逐边 PAT 随机源。两支观察相同的有限时间，末尾不外推价值，建议另做 30、120 秒敏感性检查。未做多个独立未来的条件期望估计。

训练收益为保持成本减切换成本，再扣除两支切换次数差乘 0.25 和 PAT 启动次数差乘 0.05。系数仅为试验假设，非能耗实测。净收益绝对值不超过 0.5 的样本不参与学习。只调整保持动作头并限制相对原模型的分数偏移。禁止用诊断集微调，候选模型只用于评估。

```bash
python scripts/studio_simulation.py --job p0-fit-1217 --name "Hetero-MAPPO 场景 B 切换收益" command -- python scripts/hetbw_switch_replay.py \
  --config "$cfg" --checkpoint "$ckpt7" --seeds 4001 4002 4003 4004 4005 4006 4007 4008 \
  --output outputs/p0-fit-1217 --fit
python scripts/studio_simulation.py --job p0-val-1217 --name "Hetero-MAPPO 场景 B 配对验证" command -- python scripts/eval_hetbw.py \
  --stage probe --config "$cfg" --test-seeds 301 302 303 304 305 --workers 8 \
  --zero-shot-ckpt "parent=$ckpt7" --zero-shot-ckpt "candidate=outputs/p0-fit-1217/candidate.pt" \
  --output-dir outputs/p0-val-1217
python scripts/audit_hetbw.py --screen outputs/p0-val-1217/probe_eval/main_perf_runs.csv parent candidate
```

每一步成功后再启动下一步。只有综合成本均值不升且优于基线、最差配对差值不增、平均中断不增加、平均完成数量不降、平均切换和 PAT 均下降时才通过初筛。初筛不是非劣证明。候选仍需在未参与开发的独立种子和多训练种子上复核，报告配对置信区间和最差场景，不自动替换原模型。

## 三、全量三模型 P0 初始等待与资源持有者归因实证（2026-12-17）

在完成未入网初始等待流诊断扩展、阻塞资源持有者（blocker holder）归因、`service_bw` / MBB 额外边秒积分以及等待/中断流秒守恒校验后，我们在 `asus-server` 上通过 Studio 提交任务 `p0-b-wait-audit-1217`（12 workers，耗时约 `267.2 s`，状态 `COMPLETED`），对 **场景 B** 的 3 个代表测试种子进行 12 轨迹全量重放（`BTRDR-BW` 对比 `Hetero-MAPPO` 三个独立训练种子 `s7`、`w4_s17`、`w4_s27`）：

- `1102`：唯一三模型共同败局（轻中负载）。
- `1113`：双败局（`s7`、`w4_s27` 负，`w4_s17` 胜）。
- `1108`：重负载三模型共同大胜对照。

所有 12 条轨迹均通过与归档 CSV 的逐指标 `verify()` 校验（`abs_tol=1e-6`）、业务到达指纹 SHA256 一致性校验，以及初始等待和中断恢复的流秒守恒校验（`abs_tol=1e-8`）。新增工具支持通过 `--seeds` 指定子集和 `--workers` 多进程并行：

```bash
python scripts/run_hetbw_audit.py \
  --seeds 1102,1113,1108 \
  --workers 12 \
  --out-dir outputs/p0-b-wait-audit-1217 \
  --quiet-progress
```

### 1. 三模型 × 三种子等待与中断归因总表

| 测试种子 (`BTRDR-BW` 基准) | 模型 (`dTot`) | `dWait_s` (`elephant` / `mice`) | 等待最大增项持有者 (流秒差) | `proactive_backup_mixed` 等待增量 | `mbb_proactive_extra_edge_s` | `dIntr_s` (`elephant_throttled_service` 贡献) |
|---|---|---|---:|---:|---:|---|
| `1102` (`49.226/s`, Wait `20.712/s`, `2*Intr` `5.357/s`) | `s7` (`+0.883/s`) | `-965.2s` (`+949.3` / `-1914.5`) | `elephant_throttled_service`: `-1193.5s`；`ready_legal_alternative`: `+207.4s` | `+64.6s` (`68.9` vs `4.3`) | `47.4` (`+23.1`) | `+732.0s` (`+659.2s`, `cnt 54 vs 54`) |
| `1102` | `w4_s17` (`+1.430/s`) | `+1750.3s` (`+1681.6` / `+68.8`) | `elephant_throttled_service`: `+1963.5s` (`13887.3` vs `11923.8`) | `+85.9s` (`90.2` vs `4.3`) | `70.0` (`+45.7`) | `-474.0s` (`-452.5s`, `cnt 35 vs 54`) |
| `1102` | `w4_s27` (`+3.085/s`) | `+2615.8s` (`+1452.0` / `+1163.8`) | `elephant_throttled_service`: `+1630.1s`；`ready_legal_alternative`: `+421.1s`；`no_ready_candidate`: `+409.9s` | `+40.7s` (`45.0` vs `4.3`) | `46.3` (`+22.0`) | `-352.8s` (`-439.3s`, `cnt 55 vs 54`) |
| `1113` (`66.088/s`, Wait `33.541/s`, `2*Intr` `10.404/s`) | `s7` (`+0.218/s`) | `-2651.2s` (`-205.8` / `-2445.3`) | `elephant_throttled_service`: `-3335.9s`；`ready_legal_alternative`: `+252.7s` | `+177.4s` (`237.0` vs `59.6`) | `48.7` (`+30.2`) | `+1125.2s` (`+947.0s`, `cnt 51 vs 71`) |
| `1113` | `w4_s17` (`-0.417/s`) | `+782.4s` (`+889.5` / `-107.1`) | `elephant_throttled_service`: `+762.0s` (`20583.1` vs `19821.1`)；`ready_legal_alternative`: `+126.0s` | `+2.1s` (`61.7` vs `59.6`) | `54.2` (`+35.7`) | `-792.6s` (`-779.2s`, `cnt 52 vs 71`) |
| `1113` | `w4_s27` (`+0.809/s`) | `+578.8s` (`+1387.3` / `-808.6`) | `elephant_throttled_service`: `-872.7s`；`ready_legal_alternative`: `+744.3s`；`no_ready_candidate`: `+475.8s` | `+107.3s` (`166.8` vs `59.6`) | `56.6` (`+38.1`) | `-135.6s` (`-483.6s`, `cnt 59 vs 71`) |
| `1108` (`83.691/s`, Wait `40.384/s`, `2*Intr` `20.219/s`) | `s7` (`-8.405/s`) | `-262.7s` (`-822.1` / `+559.5`) | `elephant_throttled_service`: `-1031.4s`；`ready_legal_alternative`: `+348.4s` | `+257.8s` (`279.4` vs `21.6`) | `49.5` (`+28.0`) | `-2444.2s` (`-2561.0s`, `cnt 68 vs 92`) |
| `1108` | `w4_s17` (`-3.219/s`) | `+1751.1s` (`+1623.1` / `+128.0`) | `elephant_throttled_service`: `+1140.9s` (`25121.6` vs `23980.7`)；`normal_service_only`: `+308.5s` | `+114.2s` (`135.8` vs `21.6`) | `75.0` (`+53.5`) | `-1953.8s` (`-2030.8s`, `cnt 60 vs 92`) |
| `1108` | `w4_s27` (`-7.075/s`) | `+3281.7s` (`+1719.0` / `+1562.7`) | `ready_legal_alternative`: `+1442.3s`；`elephant_throttled_service`: `+942.1s`；`no_ready_candidate`: `+472.2s` | `+171.4s` (`193.0` vs `21.6`) | `39.7` (`+18.3`) | `-3667.3s` (`-4039.6s`, `cnt 66 vs 92`) |

### 2. 核心实证结论

1. **直接由 MBB 备用路径端口预留导致的阻塞占比较小**：
   - 在全部 9 组模型-种子对照中，`proactive_backup_only` 均为 `0.0 s`，`proactive_backup_mixed` 导致的初始等待增量在败局 `1102/1113` 上仅 `+2.1 s` 到 `+177.4 s`（占比不足 `5%`），而在大胜局 `1108` 上反而是 `+114.2 s` 到 `+257.8 s`；同时，多出的 MBB 双路并存额外边秒 `mbb_proactive_extra_edge_s` 在 600 秒内仅 `+18.3` 到 `+53.5` edge-s。因此，仅用“MBB 备份路径直接抢端口”不能解释共同败局。
2. **占支配地位的真实瓶颈是降速在服大象流占位与保守接入/选路滞后**：
   - 无论基线还是 `Hetero-MAPPO`，超过 `90%` 的初始等待与中断恢复阻塞都归因于 **`elephant_throttled_service`**（单一持有者类别即达 `10,730–25,122` 流秒，表示至少一条降速在服大象流与阻塞位置重合）。
   - 在 `1102` 上，`w4_s17` 和 `w4_s27` 的等待上升集中在**高带宽大象流到达**（`elephant` 分别 `+1681.6 s` 和 `+1452.0 s`），具体表现为 `elephant_throttled_service` 上升（`+1963.5 s` / `+1630.1 s`）以及 `w4_s27` 的 `ready_legal_alternative`（`+421.1 s`，存在可用合法路径但仍等待）与 `no_ready_candidate`（`+409.9 s`）。`1113` 的 `w4_s27` 还表现出 `elephant_full_s` 下降 `-291.7 s`，同时 `elephant_throttled_s` 上升 `+147.4 s`、`mice_throttled_s` 上升 `+476.0 s`。
3. **重负载 `1108` 的大胜揭示了策略的时空权衡本质**：
   - `w4_s17` 和 `w4_s27` 在 `1108` 上的初始等待同样明显增加（`+1751.1 s` 和 `+3281.7 s`），但因为提前绕开即将失配的走廊并减少在服拥堵占用，直接将归因于 `elephant_throttled_service` 的中断恢复流秒砍掉 `-2030.8 s` 至 `-4039.6 s`（且中断项在综合目标中权重为 `2x`），最终反超基准 `-3.219/s` 至 `-7.075/s`；而 `s7` 则是在轻量级种子 `1102`/`1113` 上通过更激进地服务小鼠流（`mice` 等待 `-1914.5 s` / `-2445.3 s`）压低了等待成本，但换来了 `+732.0 s` / `+1125.2 s` 的中断回升。
4. **结构性正效应：`ready_but_masked` 大幅下降**：
   - 全部 9 组对照中，因仅剩被 10 秒冷却/稳态屏蔽路径而等待的 `ready_but_masked` 均大幅下降（`-814.3 s` 至 `-3191.6 s`），说明 `Hetero-MAPPO` 已学会将候选路由引离即将失效/冷却受限的死角端口，只是部分流量转移成了等待大象流腾位（`all_port_blocked` / `all_port_and_capacity_blocked`）或暂缓切换（`ready_legal_alternative`）。

