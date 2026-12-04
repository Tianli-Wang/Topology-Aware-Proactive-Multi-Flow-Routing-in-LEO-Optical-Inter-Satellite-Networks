"""用固定的事件成员比较 R3 三档分块，调用实际 PPO 优化器路径。"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import subprocess
from time import perf_counter, sleep

import torch
from torch.nn.functional import pad

from leo_routing.core.progress import make_progress
from leo_routing.learning import batching, parallel

from perf_round2 import csv_row, initial, optimizers, snapshot_machine, summary, write_json


def groups_by_worker(packed, member_ids):
    """块只在单个原始 worker 内生成；按固定 worker 分组保留每个事件的所有动作。"""
    critic, actor = [], []
    offsets = []
    for rollout in packed:
        nc, na = len(rollout.critic_chunks_cpu), len(rollout.actor_chunks_cpu)
        offsets.append((range(sum(critic), sum(critic)+nc), range(sum(actor), sum(actor)+na)))
        critic.append(nc)
        actor.append(na)
    groups = tuple([[idx for wid in members for idx in offsets[wid][stream]]
                    for members in member_ids] for stream in (0, 1))
    return groups, sum(critic), sum(actor)


@contextmanager
def fixed_minibatches(groups, chunk_counts, epochs):
    """基准专用替换，使用真实 PPO 更新，按 Critic/Actor 顺序交付固定索引。"""
    original = parallel._partition_chunk_indices
    calls = 0

    def indices(n, num_minibatches):
        nonlocal calls
        which = calls % 2
        if n != chunk_counts[which] or num_minibatches != len(groups[which]):
            raise ValueError("固定 minibatch 的块计数与 PPO 输入不匹配")
        calls += 1
        return groups[which]

    parallel._partition_chunk_indices = indices
    try:
        yield
        if calls != 2*epochs:
            raise RuntimeError("PPO 未按预期分别请求每轮 Critic 和 Actor 分组")
    finally:
        parallel._partition_chunk_indices = original


def padding_audit(model, rollout, packed):
    """验证动作矩阵 padding 只位于打分之后，合图节点与关系数量是原图严格相加。"""
    samples = [sample for event in rollout.flow_samples for sample in event]
    tensor_fields = ("flow_features", "path_features", "edge_features", "terminal_features",
                     "pe_path_idx", "demand_flow_idx", "edge_terminal_idx")
    audits = {"actor_chunks": 0, "critic_chunks": 0, "added_pad_columns": 7, "pad_max_error": 0.0}

    def check_graph(merged, graphs):
        # 节点 / demand / 路径跳边没有 padding；Critic 池化编号随图真实行数重复。
        for field in tensor_fields:
            actual = getattr(merged, field).shape[0]
            expected = sum(getattr(graph, field).shape[0] for graph in graphs)
            assert actual == expected, (field, actual, expected)

    for i, ((start, end), chunk) in enumerate(zip(packed.actor_spans, packed.actor_chunks_cpu)):
        check_graph(chunk[0], [sample.graph for sample in samples[start:end]])
        for index, sample in enumerate(samples[start:end]):
            width = len(sample.mask)
            assert not chunk[5][index, width:].any()
        if i == 0:
            # 多加七个无效动作槽位；Actor 共享/端口计数发生在生成这些槽位之前。
            padded = (*chunk[:2], chunk[2]+7, *chunk[3:5], pad(chunk[5], (0, 7), value=False), *chunk[6:])
            with torch.inference_mode():
                original_logits, _, _ = batching._forward_actor_chunk_masked_logits(model, chunk)
                padded_logits, _, _ = batching._forward_actor_chunk_masked_logits(model, padded)
                assert torch.equal(original_logits, padded_logits[:, :chunk[2]])
                assert torch.isneginf(padded_logits[:, chunk[2]:]).all()
                expected = batching._forward_actor_chunk(model, chunk)
                actual = batching._forward_actor_chunk(model, padded)
                for before, after in zip(expected, actual):
                    # 扩展归约宽度可改变 FP32 求和顺序，原 logits 仍逐位一致。
                    torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-5)
                    audits["pad_max_error"] = max(audits["pad_max_error"], float((before-after).abs().max()))
        audits["actor_chunks"] += 1
    offset = 0
    for graph, fgid, egid, size in packed.critic_chunks_cpu:
        originals = rollout.graphs[offset:offset+size]
        check_graph(graph, originals)
        expected_f = torch.tensor([len(g.flow_features) for g in originals])
        expected_e = torch.tensor([len(g.edge_features) for g in originals])
        assert torch.equal(torch.bincount(fgid, minlength=size), expected_f)
        assert torch.equal(torch.bincount(egid, minlength=size), expected_e)
        offset += size
        audits["critic_chunks"] += 1
    assert offset == len(rollout.graphs)
    return audits


@contextmanager
def gpu_monitor(output):
    """同时采整卡利用率与每进程 SM 利用率，用于识别共卡任务污染。"""
    with ((output / "gpu_device.csv").open("x") as device_log,
          (output / "gpu_process.txt").open("x") as process_log):
        commands = (
            (["nvidia-smi", "-i", "4", "--query-gpu=timestamp,utilization.gpu,memory.used",
              "--format=csv,noheader,nounits", "-lms", "200"], device_log),
            (["nvidia-smi", "pmon", "-i", "4", "-s", "u", "-d", "1", "-o", "DT"], process_log),
        )
        jobs = [subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT) for cmd, out in commands]
        try:
            yield
        finally:
            for proc in jobs:
                proc.terminate()
                proc.wait()


def ab(args, output):
    if args.capture is None:
        raise ValueError("ppo 需要 --capture")
    snapshot_machine(output / "machine_prepare.txt")
    checkpoint, _, cfg, model = initial(args.run, device="cuda")
    paths = sorted(args.capture.glob("worker_*.pt"))
    assert len(paths) == 32 and cfg.num_minibatches == 8
    # 在看到任何分块之前固定事件成员。按原 worker 整条 32 事件轨迹分配，保留 GAE 轨迹边界。
    permutation = torch.randperm(len(paths), generator=torch.Generator().manual_seed(7)).tolist()
    members = [permutation[i::cfg.num_minibatches] for i in range(cfg.num_minibatches)]
    event_groups = [[(paths[w].stem, i) for w in group for i in range(32)] for group in members]
    membership_hash = hashlib.sha256(json.dumps(event_groups).encode()).hexdigest()
    write_json(output / "minibatches.json", dict(event_groups=event_groups, sha256=membership_hash))
    versions = {factor: [] for factor in (1, 2, 4)}
    audits = defaultdict(list)
    for path in make_progress(paths, total=len(paths), desc="固定成员再打包", unit="worker"):
        rollout = torch.load(path, weights_only=False)
        assert len(rollout.flow_samples) == 32
        for factor in versions:
            packed = batching.pack_rollout_for_ipc(
                rollout, arch=cfg.arch, clip_mode=cfg.clip_mode,
                chunk_size=256*factor, max_demands_per_chunk=32768*factor)
            audits[factor].append(padding_audit(model, rollout, packed))
            versions[factor].append(packed)
    write_json(output / "padding_checks.json", audits)
    plans = {f: groups_by_worker(packed, members) for f, packed in versions.items()}
    if args.wait_pid:
        # 防止本轮 worker 扫描与本轮分块实验彼此争用 GPU。
        print(f"CPU 打包完成，等待实验进程 {args.wait_pid} 退出", flush=True)
        while os.path.exists(f"/proc/{args.wait_pid}"):
            sleep(3)
    snapshot_machine(output / "machine_before.txt")
    model = model.cuda()
    rows = []
    # 先交错预热两轮，再交错测三轮；每次都恢复相同模型、Adam 状态和随机种子。
    orders = ((1, 2, 4), (2, 4, 1), (4, 1, 2), (1, 2, 4), (2, 4, 1))
    with (
        gpu_monitor(output),
        (output / "runs.csv").open("x") as out,
        make_progress(total=15, desc="PPO 分块 A/B", unit="upd") as progress,
    ):
        for repeat, order in enumerate(orders):
            for factor in order:
                model.load_state_dict(checkpoint["model_state"])
                # 每次从检查点独立深拷贝 Adam 状态，含 CPU 上的阶数张量。
                opt = optimizers(model, cfg, checkpoint)
                torch.manual_seed(cfg.seed)
                timed_cfg = replace(cfg, r3_chunk_size=256*factor, r3_max_demands_per_chunk=32768*factor)
                packed = versions[factor]
                groups, nc, na = plans[factor]
                actor_events = []
                with fixed_minibatches(groups, (nc, na), cfg.epochs):
                    torch.cuda.synchronize()
                    began = datetime.now(timezone.utc).isoformat()
                    clock = perf_counter()
                    metrics = parallel.update_mappo_from_rollouts(
                        model, *opt, packed, timed_cfg, actor_cuda_events=actor_events)
                    torch.cuda.synchronize()
                    wall = perf_counter()-clock
                    ended = datetime.now(timezone.utc).isoformat()
                assert len(actor_events) == cfg.epochs
                row = dict(repeat=repeat+1, warmup=repeat<2, factor=factor, graphs=256*factor,
                           demand_limit=32768*factor, actor_chunks=na, critic_chunks=nc,
                           pid=os.getpid(), start_utc=began, end_utc=ended, ppo_wall_s=wall,
                           actor_s=sum(a.elapsed_time(b) for a, b in actor_events)/1000.0,
                           peak_mib=metrics["peak_vram_mb"], loss=metrics["loss"],
                           actor_loss=metrics["actor_loss"], value_loss=metrics["value_loss"],
                           gradient_norm=metrics["gradient_norm"], actor_gradient_norm=metrics["actor_gradient_norm"],
                           critic_gradient_norm=metrics["critic_gradient_norm"])
                csv_row(out, row)
                if repeat >= 2:
                    rows.append(row)
                progress.set_postfix(factor=factor, ppo=f"{wall:.2f}s")
                progress.update()
    device_samples = []
    with (output / "gpu_device.csv").open() as log:
        for row in csv.reader(log, skipinitialspace=True):
            if len(row) == 3 and row[1].isdigit():
                stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                device_samples.append((stamp, float(row[1])))
    process_samples = []
    with (output / "gpu_process.txt").open() as log:
        for line in log:
            parts = line.split()
            if len(parts) > 5 and parts[0].isdigit() and parts[3].isdigit() and parts[5].isdigit():
                stamp = datetime.fromisoformat("T".join(parts[:2])).replace(tzinfo=timezone.utc)
                process_samples.append((stamp, int(parts[3]), float(parts[5])))
    for row in rows:
        low, high = map(datetime.fromisoformat, (row["start_utc"], row["end_utc"]))
        # pmon 的 SM 利用率按进程采样；设备利用率同时包含其它任务。
        device = [v for t, v in device_samples if low <= t < high]
        process = [v for t, pid, v in process_samples if low <= t < high and pid == row["pid"]]
        others = sorted({pid for t, pid, v in process_samples if low <= t < high and pid != row["pid"] and v > 0})
        row.update(device_util_percent=summary(device) if device else None,
                   process_sm_percent=summary(process) if process else None, concurrent_gpu_pids=others)
    write_json(output / "measured_with_gpu_util.json", rows)
    metrics = ("loss", "actor_loss", "value_loss", "gradient_norm", "actor_gradient_norm", "critic_gradient_norm")
    reference = {r["repeat"]: r for r in rows if r["factor"] == 1}
    comparisons = {}
    for factor in versions:
        chosen = [r for r in rows if r["factor"] == factor]
        comparisons[factor] = {k: summary([r[k] for r in chosen])
                               for k in ("ppo_wall_s", "actor_s", "peak_mib", *metrics)}
        for key in ("device_util_percent", "process_sm_percent"):
            utilization = [r[key]["mean"] for r in chosen if r[key] is not None]
            comparisons[factor][key] = summary(utilization) if utilization else None
        comparisons[factor]["concurrent_gpu_pids"] = sorted({
            pid for r in chosen for pid in r["concurrent_gpu_pids"]})
        comparisons[factor]["max_abs_delta"] = {
            k: max(abs(r[k]-reference[r["repeat"]][k]) for r in chosen) for k in metrics}
        comparisons[factor]["within_fp32_tolerance"] = {
            k: all(abs(r[k]-reference[r["repeat"]][k]) <= 1e-4+1e-4*abs(reference[r["repeat"]][k])
                   for r in chosen) for k in metrics}
    write_json(output / "summary.json", comparisons)


def verify_one_minibatch(args, output):
    """在单线程 CPU 上隔离首次梯度，避免三 epoch 的优化轨迹放大舍入差异。"""
    snapshot_machine(output / "machine_before.txt")
    checkpoint, _, cfg, model = initial(args.run, device="cpu")
    cfg = replace(cfg, epochs=1, num_minibatches=1)
    paths = sorted(args.capture.glob("worker_*.pt"))
    permutation = torch.randperm(len(paths), generator=torch.Generator().manual_seed(7)).tolist()
    # 沿用 D 的第一个固定 minibatch，由 4 条原始轨迹组成，GAE 仍按轨迹计算。
    first_group = permutation[::8]
    raw = [torch.load(paths[i], weights_only=False) for i in first_group]
    rows = []
    versions = {}
    for factor in (1, 2, 4):
        versions[factor] = [batching.pack_rollout_for_ipc(
            rollout, arch=cfg.arch, clip_mode=cfg.clip_mode,
            chunk_size=256*factor, max_demands_per_chunk=32768*factor) for rollout in raw]
    write_json(output / "members.json", [paths[i].name for i in first_group])
    with (output / "runs.csv").open("x") as out, make_progress(total=15, desc="首次梯度核对", unit="回放") as bar:
        for rep in range(5):
            for factor in ((1, 2, 4), (2, 4, 1), (4, 1, 2))[rep % 3]:
                model.load_state_dict(checkpoint["model_state"])
                torch.manual_seed(cfg.seed)
                result = parallel.update_mappo_from_rollouts(
                    model, *optimizers(model, cfg, checkpoint), versions[factor], cfg)
                row = dict(repeat=rep+1, warmup=rep<2, factor=factor,
                           **{k: result[k] for k in ("loss", "actor_loss", "value_loss", "gradient_norm",
                                                      "actor_gradient_norm", "critic_gradient_norm")})
                csv_row(out, row)
                if rep >= 2:
                    rows.append(row)
                bar.update()
    ref = {r["repeat"]: r for r in rows if r["factor"] == 1}
    write_json(output / "summary.json", {
        factor: {
            k: max(abs(r[k]-ref[r["repeat"]][k]) for r in rows if r["factor"] == factor)
            for k in ("loss", "actor_loss", "value_loss", "gradient_norm",
                      "actor_gradient_norm", "critic_gradient_norm")
        } for factor in versions})
