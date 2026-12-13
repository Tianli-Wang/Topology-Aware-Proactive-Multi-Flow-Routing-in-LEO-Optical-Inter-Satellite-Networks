"""冻结 P01 的短梯度诊断：同一动作样本比较三种减基准方法，不做优化器更新。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random

import numpy as np
import torch

from leo_routing.core.models import ActionKind
from leo_routing.learning import batching, parallel, trainer
from leo_routing.learning.rollout import continuous_time_gae


# 固定事件序号，不能按轨迹最终有效动作数再筛选或重权。
# 前十秒约百余事件；取前 120 事件中的 16 个固定位置，短轨迹未到达的位置按零贡献处理。
EVENTS = tuple(range(0, 121, 8))
NAMES = ("team", "round_start", "prefix")


def get_trajectory(run, seed):
    """同一训练检查点，采集新的 10 秒真实 Heavy 轨迹；使用物理时间 GAE。"""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    checkpoint = run / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = trainer.TrainConfig(**saved["config"])
    assert (cfg.arch, cfg.rollout_physical_seconds, cfg.physical_window_schedule,
            cfg.btrdr_residual_prior, cfg.gae_decay_rate) == ("r3_hetero", 10.0, "fixed", 0.0, 0.05)
    model = trainer.load_policy(checkpoint, device="cpu").model.eval()
    raw = parallel.apply_training_shaping_weights(
        json.loads((run / "config.json").read_text(encoding="utf-8")),
        switch_weight=cfg.train_switch_weight, pat_start_weight=cfg.train_pat_start_weight,
        exempt_proactive_s=cfg.train_switch_exempt_proactive_s,
    )
    env = parallel.build_env_from_raw(seed, raw)
    parallel._warmup_env_with_btrdr(env, cfg.warmup_seconds, cfg.order_seed, cfg.use_lookahead)
    roll = trainer.collect_rollout(env, model, cfg.rollout_event_cap, cfg, random.Random(cfg.order_seed))
    if len(roll.rewards) >= cfg.rollout_event_cap or roll.batch_physical_s < 9.99:
        raise RuntimeError("轨迹触及事件上限或在 10 秒前终止")
    a = continuous_time_gae(
        torch.tensor(roll.rewards, dtype=torch.float64), torch.tensor(roll.values, dtype=torch.float64),
        torch.tensor(roll.durations, dtype=torch.float64), roll.bootstrap_value,
        cfg.discount_rate, cfg.gae_lambda, gae_decay_rate=cfg.gae_decay_rate,
    )[0].numpy()
    times = np.cumsum([0.0, *roll.durations])
    x0, xp, y, w, flat = [], [], [], [], []
    for e in EVENTS:
        if e >= len(roll.rewards):
            continue
        g = roll.graphs[e]
        lookup = {fid: k for k, fid in enumerate(g.flow_ids)}
        n = max(1, len(lookup))
        earlier_routes = 0
        for pos, sample in enumerate(roll.flow_samples[e]):
            idx = lookup[sample.flow_id]
            if batching.is_trainable_actor_sample(sample):
                # 轮首对照也看得到当前流的轮首特征；前缀组只额外看当前动作之前的状态。
                x0.append([roll.values[e], times[e], n, *g.flow_features[idx].tolist()])
                xp.append([pos/n, earlier_routes/n, int(sample.mask.sum()),
                           *sample.graph.flow_features[sample.flow_index].tolist()])
                flat.append(sample)
                y.append(a[e])
                w.append(1.0 / (n * len(EVENTS)))
            earlier_routes += g.actions[idx][sample.action_index].kind == ActionKind.ROUTE
    x0, xp = np.array(x0), np.array(xp)
    if x0.ndim != 2:
        raise RuntimeError(f"轨迹没有非强制动作: {seed}")
    return model, (x0, np.column_stack([x0, xp]), np.array(y), np.array(w)), flat, len(roll.rewards)


def worker(task):
    run, seed, fits = task
    model, arrays, flat, count = get_trajectory(run, seed)
    if fits is None:
        return arrays, count
    x0, xp, y, w = arrays
    residual = [y, y-predict(x0, fits[0]), y-predict(xp, fits[1])]
    weights = torch.from_numpy(np.stack(residual) * w).float()
    params, _ = trainer.split_actor_critic_params(model)
    groups = {"all_actor": [], "same_edge": [], "cross_edge": []}
    start = 0
    for name, p in model.named_parameters():
        if not name.startswith("actor_"):
            continue
        loc = np.arange(start, start+p.numel())
        groups["all_actor"].append(loc)
        if name.startswith("actor_encoder.phi_s."):
            groups["same_edge"].append(loc)
        if name.startswith("actor_encoder.phi_c."):
            groups["cross_edge"].append(loc)
        start += p.numel()
    total = torch.zeros(len(NAMES), start, dtype=torch.float64)
    logp_error = 0.
    for begin in range(0, len(flat), 16):
        samples = flat[begin:begin+16]
        chunk, = batching._prepare_actor_chunks_cpu(samples, chunk_size=16)
        lps, _ = batching._forward_actor_chunk(model, chunk)
        old = torch.tensor([s.old_log_prob for s in samples])
        logp_error = max(logp_error, float((old-lps.detach()).abs().max()))
        for k, term in enumerate(weights[:, begin:begin+len(samples)].matmul(lps)):
            parts = torch.autograd.grad(term, params, retain_graph=k < len(NAMES)-1, allow_unused=True)
            total[k] += torch.cat([(torch.zeros_like(p) if dy is None else dy).flatten()
                                   for p, dy in zip(params, parts)]).double()
    if not torch.isfinite(total).all() or logp_error > 1e-3:
        raise RuntimeError(f"旧策略 logp 回算未过门槛: seed={seed} max_error={logp_error}")
    return (total.numpy(), {n: np.concatenate(slices) for n, slices in groups.items()},
            dict(seed=seed, samples=len(flat), events=count, logp_error=logp_error,
                 weighted_residual_mse=[float(np.average(r*r, weights=w)) for r in residual]))


def fit(x, y, weight, alpha=0.10):
    """拟合轨迹单独计算均值、尺度和固定岭系数；测试轨迹不能调整模型。"""
    w = weight / weight.sum()
    avg = np.average(x, weights=w, axis=0)
    scale = np.maximum(np.sqrt(np.average((x-avg)**2, weights=w, axis=0)), 1e-6)
    z = (x-avg) / scale
    ybar = np.average(y, weights=w)
    coef = np.linalg.solve(z.T @ (w[:, None]*z)+alpha*np.eye(z.shape[1]), z.T @ (w*(y-ybar)))
    return avg, scale, ybar, coef


def predict(x, fn):
    avg, scale, ybar, coef = fn
    return (x-avg)/scale @ coef + ybar


def summarize(vectors):
    """以整条未见轨迹作单位，评估梯度协方差迹和配对均值变化。"""
    v = np.stack(vectors)  # [测试轨迹, 比较组, 参数]
    n = len(v)
    mean = v.mean(axis=0)
    trace = np.square(v-mean).sum(axis=(0, 2))/(n-1)
    delta = v[:, 2]-v[:, 1]
    delta_mean = delta.mean(axis=0)
    delta_se = float(np.sqrt(np.square(delta-delta_mean).sum()/((n-1)*n)))
    norm = np.linalg.norm(mean, axis=1)
    diff = float(np.linalg.norm(delta_mean))
    cos = np.sum(mean[1]*mean[2])/max(float(norm[1]*norm[2]), 1e-30)
    # 对整条配对轨迹重采样。预先算 Gram 矩阵，避免为每次 bootstrap 重建大参数向量。
    mats = [v[:, k] @ v[:, k].T for k in (1, 2)]
    draws = np.random.default_rng(90613).multinomial(n, [1/n]*n, size=2000)
    var = [(draws @ m.diagonal() - np.einsum("ij,jk,ik->i", draws, m, draws)/n)/(n-1)
           for m in mats]
    ratios = var[1][var[0]>1e-20]/var[0][var[0]>1e-20]
    return dict(grad_cov_trace=dict(zip(NAMES, trace.tolist())),
                prefix_over_round=float(trace[2]/max(trace[1], 1e-30)),
                prefix_over_round_ci95=np.quantile(ratios, [.025, .975]).tolist() if len(ratios) else None,
                mean_norm=dict(zip(NAMES, norm.tolist())), prefix_vs_round_mean_cosine=float(cos),
                paired_mean_difference_norm=diff, paired_mean_error_scale=delta_se)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    train = list(range(301, 303) if args.pilot else range(341, 347))
    test = list(range(321, 323) if args.pilot else range(361, 373))
    assert not set(train) & set(test)
    total = len(args.run)*(len(train)+len(test))
    i, result = 0, {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for run in args.run:
            data = []
            for seed, (arrays, count) in zip(train, pool.map(worker, [(run, s, None) for s in train])):
                data.append(arrays)
                i += 1
                print(f"[{i}/{total}] {run.name} 拟合轨迹 {seed}，{count} 事件", flush=True)
            x0, xp, labels, w = (np.concatenate(x) for x in zip(*data))
            fits = (fit(x0, labels, w), fit(xp, labels, w))
            groups, records, grads = {}, [], []
            for v, groups, record in pool.map(worker, [(run, s, fits) for s in test]):
                grads.append(v)
                records.append(record)
                i += 1
                print(f"[{i}/{total}] {run.name} 盲测轨迹 {record}", flush=True)
            result[run.name] = dict(heldout=records, metrics={
                name: summarize([g[:, ix] for g in grads]) for name, ix in groups.items()
            })
    args.output.write_text(json.dumps(dict(fit_seeds=train, heldout_seeds=test, event_indices=EVENTS,
                                         checkpoint_results=result), ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
