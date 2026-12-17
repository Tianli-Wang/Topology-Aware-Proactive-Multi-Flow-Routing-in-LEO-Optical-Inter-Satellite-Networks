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
