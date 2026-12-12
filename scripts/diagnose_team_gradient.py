"""在同一批旧策略动作上比较事件重加权、短轨迹标准化和延长采样窗对梯度的影响。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import random

import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import batching, parallel, trainer
from leo_routing.learning.rollout import continuous_time_gae


def advantages(rollout, stop, cfg):
    """在同一条连续轨迹上截取前缀，终点用旧 Critic 估值，不把窗口末端当作终止。"""
    end_value = rollout.values[stop] if stop < len(rollout.values) else rollout.bootstrap_value
    return continuous_time_gae(
        torch.tensor(rollout.rewards[:stop]), torch.tensor(rollout.values[:stop]),
        torch.tensor(rollout.durations[:stop]), end_value, cfg.discount_rate,
        cfg.gae_lambda, gae_decay_rate=cfg.gae_decay_rate,
    )[0]


def probe(task):
    """只在前 10 秒反传，后 10 秒用来检查改变片段终点对前半段优势的影响。"""
    run, seed = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    path = run / "checkpoint.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = trainer.TrainConfig(**ckpt["config"])
    if (cfg.arch != "r3_hetero" or cfg.btrdr_residual_prior or not cfg.skip_forced_actor_samples
            or cfg.physical_window_schedule != "fixed" or cfg.rollout_physical_seconds != 10):
        raise ValueError("本诊断要求 10 秒固定窗 R3、无残差先验并跳过强制动作")
    model = trainer.load_policy(path, device="cpu").model
    raw = parallel.apply_training_shaping_weights(
        json.loads((run / "config.json").read_text(encoding="utf-8")),
        switch_weight=cfg.train_switch_weight, pat_start_weight=cfg.train_pat_start_weight,
        exempt_proactive_s=cfg.train_switch_exempt_proactive_s,
    )
    env = parallel.build_env_from_raw(seed, raw)
    parallel._warmup_env_with_btrdr(env, cfg.warmup_seconds, cfg.order_seed, cfg.use_lookahead)
    # 固定顺序随机流，采用真实后继状态延长窗口。提高事件上限只用于防止长轨迹提前触顶。
    longer = replace(cfg, rollout_physical_seconds=20.0, rollout_event_cap=4096)
    roll = trainer.collect_rollout(env, model, 4096, longer, random.Random(cfg.order_seed))
    times = torch.tensor(roll.durations, dtype=torch.float64).cumsum(0)
    stops = [int(torch.searchsorted(times, t - 1e-9)) + 1 for t in (5., 10., 20.)]
    if stops[-1] != len(roll.rewards) or not all(
            abs(float(times[n - 1]) - t) < 1e-6 for n, t in zip(stops, (5., 10., 20.))):
        raise RuntimeError("真实事件没有对齐 5、10、20 秒边界")
    n5, n, _ = stops
    a5, a, a20 = [advantages(roll, stop, cfg) for stop in stops]
    events = [[s for s in group if batching.is_trainable_actor_sample(s)]
              for group in roll.flow_samples[:n]]
    counts = torch.tensor([len(group) for group in events])
    flat = [s for group in events for s in group]
    indices = torch.arange(n).repeat_interleave(counts)
    # 旧参数处重要性比率为 1，裁剪未生效。先计算 A、1、A/K、1/K 对应的梯度基，
    # 再在主进程线性组合，保证不同方案使用完全相同的状态、动作和掩码。
    inv = 1.0 / counts.clamp_min(1)
    weights = torch.stack([a, torch.ones_like(a), a * inv, inv, a20[:n], a20[:n] * inv])
    params, _ = trainer.split_actor_critic_params(model)
    grads = torch.zeros(len(weights), sum(p.numel() for p in params))
    max_diff = 0.
    for start in range(0, len(flat), 32):
        chunk_samples = flat[start:start + 32]
        chunk, = batching._prepare_actor_chunks_cpu(chunk_samples, chunk_size=32)
        lps, _ = batching._forward_actor_chunk(model, chunk)
        old = torch.tensor([s.old_log_prob for s in chunk_samples])
        max_diff = max(max_diff, float((lps.detach() - old).abs().max()))
        products = weights[:, indices[start:start + 32]] @ lps
        for j, product in enumerate(products):
            parts = torch.autograd.grad(product, params, retain_graph=j < len(weights) - 1,
                                        allow_unused=True)
            grads[j] += torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                                   for p, g in zip(params, parts)])
    if not torch.isfinite(grads).all() or max_diff > 1e-3:
        raise RuntimeError(f"梯度或旧策略回算异常，最大对数概率误差 {max_diff}")
    # 返回普通数组，避免进程池退出时共享句柄失效。
    return dict(seed=seed, events=n, decisions=len(flat), max_diff=max_diff,
                flips5=int((a5 * a20[:n5] < 0).sum()), n5=n5,
                flips10=int((a * a20[:n] < 0).sum()), adv=a.tolist(), long_adv=a20.tolist(),
                valid=counts.tolist(), grads=grads.numpy())


def summarize(rows, model):
    """仅比较方向，省略每种方法所有样本共有的正分母，不省略环境间的相对尺度。"""
    all_a = torch.tensor([v for r in rows for v in r["adv"]], dtype=torch.float64)
    mu = all_a.mean()
    groups = {"actor": [], "encoder": [], "head": [], "phi_s": [], "phi_c": []}
    offset = 0
    for name, p in model.named_parameters():
        if not name.startswith("actor_"):
            continue
        span = slice(offset, offset + p.numel())
        groups["actor"].append(span)
        groups["encoder" if name.startswith("actor_encoder.") else "head"].append(span)
        for branch in ("phi_s", "phi_c"):
            if name.startswith(f"actor_encoder.{branch}."):
                groups[branch].append(span)
        offset += p.numel()
    batch = []
    for row in rows:
        a = torch.tensor(row["adv"], dtype=torch.float64)
        std = a.std(unbiased=False)
        if std <= 1e-8:
            raise ValueError("短轨迹优势退化，需单独处理")
        g, z, gw, zw, glong, gwlong = torch.as_tensor(row["grads"]).double()
        # 固定前 10 秒的打分样本，比较两种延长策略：只延长回报标签，以及连标准化统计窗也延长。
        full = torch.tensor(row["long_adv"], dtype=torch.float64)
        prefix = full[:len(a)]
        if min(prefix.std(unbiased=False), full.std(unbiased=False)) <= 1e-8:
            raise ValueError("延长轨迹优势退化")
        row["prefix_flip"] = int(((a - a.mean()) * (prefix - prefix.mean()) < 0).sum())
        row["long_flip"] = int(((a - a.mean()) * (prefix - full.mean()) < 0).sum())
        batch.append(torch.stack([(gw - a.mean() * zw) / (std + 1e-8),
                                  (g - a.mean() * z) / (std + 1e-8),
                                  gw - mu * zw, g - mu * z, g, glong,
                                  (gwlong - prefix.mean() * zw) / (prefix.std(unbiased=False) + 1e-8),
                                  (gwlong - full.mean() * zw) / (full.std(unbiased=False) + 1e-8),
                                  gw - a.mean() * zw, (gw - mu * zw) / (std + 1e-8)]))
        row["center_flip"] = int(((a - a.mean()) * (a - mu) < 0).sum())
        row["mean"], row["std"] = float(a.mean()), float(std)
    total = torch.stack(batch).sum(0)
    results = {}
    for label, i, j in (("remove_equal", 0, 1), ("pool_norm", 0, 2),
                        ("both", 0, 3), ("raw10_vs_raw20", 4, 5),
                        ("extend_targets", 0, 6), ("extend_targets_and_norm", 0, 7),
                        ("pool_std_only", 0, 8), ("pool_center_only", 0, 9)):
        results[label] = {}
        for name, spans in groups.items():
            vectors = torch.cat([total[:, span] for span in spans], 1)
            results[label][name] = float(torch.cosine_similarity(vectors[i], vectors[j], dim=0))
    return dict(cosine=results, seeds=[{k: v for k, v in r.items()
                                        if k not in ("grads", "adv", "long_adv", "valid")} for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301, 302, 303, 304, 305])
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    with ProcessPoolExecutor(max_workers=min(5, len(args.seeds)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        with make_progress(total=len(args.seeds), desc="同批梯度核对", unit="种子") as progress:
            for row in pool.map(probe, [(args.run, seed) for seed in args.seeds]):
                rows.append(row)
                progress.update()
    model = trainer.load_policy(args.run / "checkpoint.pt", device="cpu").model
    result = summarize(rows, model)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.file.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
