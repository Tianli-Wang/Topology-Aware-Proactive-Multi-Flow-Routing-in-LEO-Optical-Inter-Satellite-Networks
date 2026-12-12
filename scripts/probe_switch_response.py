"""在共同的 BC 前缀上重算改路倾向，并检查同一批轮首图上的 Critic 混合精度误差。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

import torch

from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.models import ActionKind
from leo_routing.core.progress import make_progress
from leo_routing.learning import batching, parallel, trainer
from leo_routing.learning.graph import RoundGraphCache, build_hetero_graph


def readout_fp32(layer, args, output):
    """只重算末层线性读出，防止大偏置和流级残差在 BF16 加法中丢失小数值变化。"""
    # 此处不能仅把 output 转为单精度。加上数千量级偏置时发生的舍入已不可逆。
    # 传入同一个低精度隐藏层输出，控制变量只限于末层计算及后续聚合精度。
    with torch.autocast("cuda", enabled=False):
        return torch.nn.functional.linear(args[0].float(), layer.weight.float(), layer.bias.float())


def precision(model, chunks):
    """比较同检查点同图、相同前向逻辑下三种精度，始终在离线副本上临时挂钩。"""
    def forward(amp):
        with parallel._amp_bf16_context(torch.device("cuda"), amp):
            return torch.cat([batching._forward_critic_chunk(model, c) for c in chunks])

    ref = forward(False)
    mixed = forward(True)
    # 先记录原模型的两种前向结果，再注册钩子。三条分支全部返回 FP32 后，
    # 流内相加、按图累加与加上全局偏置的计算也会沿用 FP32。
    heads = (model.critic_head, model.critic_flow_self_head, model.critic_flow_comp_head)
    hooks = [head[-1].register_forward_hook(readout_fp32) for head in heads]
    try:
        corrected = forward(True)
    finally:
        for hook in hooks:
            hook.remove()
    result = {"bias": float(model.critic_head[-1].bias.item()), "mean_ref": float(ref.mean())}
    for name, pred in (("fp32", ref), ("amp", mixed), ("fp32_head", corrected)):
        # delta_mae 比较相邻状态的估值差，不能等同于对真实回报或 TD 目标的误差。
        error = pred.float() - ref
        result[name] = dict(dtype=str(pred.dtype), unique=int(pred.unique().numel()),
                            mae=float(error.abs().mean()), maximum=float(error.abs().max()),
                            delta_mae=float(error.diff().abs().mean()))
    return result


def changed_route_mask(flow, options):
    """与有序执行器的改路计数一致，排除初次接入、KEEP、CANCEL 及重选已有路径。"""
    return [flow.service_path is not None and opt.kind == ActionKind.ROUTE
            and opt.path != flow.service_path and opt.path != flow.target_path for opt in options]


def collect(seed, raw, bc, n):
    """只有 BC 的贪心动作会推进仿真，所有待比较模型都看到相同的临时占用和可行动作。"""
    env = parallel.build_env_from_raw(seed, raw)
    parallel._warmup_env_with_btrdr(env, 60., 17, True)
    order_rng = random.Random(17)
    graphs, samples, masks, groups = [], [], [], []
    snapshot = env.observe()
    for _ in range(n):
        state = btrdr_candidate_snapshot(snapshot, processing_s=env.config.relay_processing_s,
                                         max_paths=env.config.max_paths, use_lookahead=True)
        cache = RoundGraphCache(state)
        graphs.append(build_hetero_graph(state, allow_cancel=True, use_lookahead=True,
                                         compact_edges=True, round_cache=cache))
        meta = []

        def observe(cur, fid, options, valid, choice, probs):
            # 当前流动作尚未执行，读取的在服路径和目标路径不受该动作影响。
            # 给每个候选保留改路标记，统一约束本次重算的所有模型。
            flow = cur.flows[fid]
            flags = changed_route_mask(flow, options)
            # 用旧路的剩余寿命和任务余量定义分层，避免以未来是否切换成功分组。
            label = "excluded"
            if any(flag and ok for flag, ok in zip(flags, valid)):
                lifetime = min(env.geometry.lifetime(e, env.time, env.config.lookahead)
                               for e in flow.service_path)
                enough = flow.remaining_data / flow.rate <= lifetime
                label = ("enough" if enough else "urgent" if lifetime <= 6.0
                         else "early" if lifetime <= 15.0 else "later")
            meta.append((fid, flags, label, int(flags[choice])))

        order, actions, records = trainer.sample_round(
            env, bc, state, order_rng, "random", True, compact_edges=True,
            round_cache=cache, save_forced_graph=False, decision_observer=observe)
        for rec, (fid, flags, label, _) in zip(records, meta, strict=True):
            assert rec.flow_id == fid and len(flags) == len(rec.mask)
            if label != "excluded" and batching.is_trainable_actor_sample(rec):
                samples.append(rec)
                groups.append(label)
                masks.append(torch.tensor(flags))
        before = env.totals["switches"]
        snapshot = env.step(actions, order=order).snapshot
        assert env.totals["switches"] - before == sum(item[3] for item in meta)
    return graphs, samples, masks, groups


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(311, 316)))
    parser.add_argument("--events", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = json.loads((args.root / "w0.json").read_text(encoding="utf-8"))
    bc = trainer.load_policy(raw["training"]["init_bc_checkpoint"], device="cpu").model
    device = torch.device("cuda")
    assert torch.cuda.is_bf16_supported() and args.events > 1
    models = {tag: trainer.load_policy(args.root / tag / "checkpoint.pt", device="cuda").model
              for tag in ("w0", "w5", "w10", "w25")}
    # 两个交叉模型只交换策略编码器。打分头包含 KEEP 和 CANCEL 的上下文分支。
    for enc, head in (("w0", "w25"), ("w25", "w0")):
        hybrid = deepcopy(models[head])
        hybrid.actor_encoder.load_state_dict(models[enc].actor_encoder.state_dict())
        models[enc + "_enc_" + head + "_head"] = hybrid
    saved = {"device": torch.cuda.get_device_name(), "events": args.events, "runs": []}
    with make_progress(total=len(args.seeds), desc="同前缀策略重算", unit="种子") as bar:
        for seed in args.seeds:
            graphs, samples, masks, groups = collect(seed, raw, bc, args.events)
            chunks = batching._prepare_critic_chunks(graphs, device, chunk_size=8)
            row = dict(seed=seed, precision={}, groups={})
            for name in ("w0", "w5", "w10", "w25"):
                row["precision"][name] = precision(models[name], chunks)
            del chunks
            # 分块输出可能有不同槽位数。逐块补齐对应的改路掩码，非法动作已在前向中置为负无穷。
            scores = {name: [] for name in models}
            for start in range(0, len(samples), 32):
                block = samples[start:start + 32]
                chunk, = batching._prepare_actor_chunks(block, device, chunk_size=32)
                route = torch.nn.utils.rnn.pad_sequence(masks[start:start+32], batch_first=True).to(device)
                for name, model in models.items():
                    logits = batching._forward_actor_chunk_masked_logits(model, chunk)[0]
                    prob = (logits.softmax(-1) * route).sum(1)
                    greedy = route.gather(1, logits.argmax(1, keepdim=True)).flatten()
                    scores[name].append(torch.stack([prob, greedy.float()], 1).cpu())
            # 记录各层样本数和概率总和，避免不同种子的机会数不同却被强行等权。
            for label in sorted(set(groups) | {"all"}):
                subset = torch.tensor([label in ("all", g) for g in groups])
                row["groups"][label] = dict(n=int(subset.sum()), scores={
                    k: torch.cat(v)[subset].double().sum(0).tolist() for k, v in scores.items()})
            saved["runs"].append(row)
            print(seed, row["groups"]["all"], flush=True)
            bar.update()
    args.file.write_text(json.dumps(saved, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
