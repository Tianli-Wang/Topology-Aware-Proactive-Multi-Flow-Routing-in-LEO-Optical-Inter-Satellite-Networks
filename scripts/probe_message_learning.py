"""在同一批 Heavy 合法决策上区分消息向量、计数、图编码器与策略头的作用。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import batching, parallel, trainer


def variants(initial, trained):
    """只为评估生成反事实副本。原检查点和训练进程不受影响，禁止用混合权重续训。"""
    for tag in ("no_share", "no_port", "no_vectors", "no_messages", "bc_encoder", "bc_head",
                "bc_share", "bc_port", "bc_both"):
        copy = deepcopy(trained)
        copy.pop("optimizer_state", None)
        # 原生消融会连同对数计数一起关掉；只清零消息网络则仍然保留邻居数量。
        if tag == "no_messages":
            copy["config"].update(ablate_share=True, ablate_port=True)
        for key, value in copy["model_state"].items():
            if not key.startswith("actor_"):
                continue
            if ((tag in ("no_share", "no_vectors") and key.startswith("actor_encoder.phi_s."))
                    or (tag in ("no_port", "no_vectors") and key.startswith("actor_encoder.phi_c."))):
                value.zero_()
            # 分支单独回退到模仿学习权重，区别于将消息抹零造成的分布外扰动。
            if ((tag in ("bc_share", "bc_both") and key.startswith("actor_encoder.phi_s."))
                    or (tag in ("bc_port", "bc_both") and key.startswith("actor_encoder.phi_c."))
                    or (tag == "bc_encoder" and key.startswith("actor_encoder."))
                    or (tag == "bc_head" and not key.startswith("actor_encoder."))):
                value.copy_(initial["model_state"][key])
        yield tag, copy


def evidence(model, initial, trained):
    """从实际 Adam 二阶矩检查历史梯度，避免把一次人工反传误当成真实 PPO 更新。"""
    result = {}
    names = {id(p): name for name, p in model.named_parameters()}
    for role, params in zip(("actor", "critic"), trainer.split_actor_critic_params(model)):
        opt = trained["optimizer_state"][role]
        ids = [i for group in opt["param_groups"] for i in group["params"]]
        for branch in ("phi_s", "phi_c"):
            prefix = f"{role}_encoder.{branch}."
            pairs = [(names[id(p)], opt["state"][i]) for p, i in zip(params, ids, strict=True)
                     if names[id(p)].startswith(prefix)]
            # 按正式训练构造优化器时的参数顺序匹配，且核对每项形状。
            assert pairs and all(s["exp_avg_sq"].shape == trained["model_state"][k].shape
                                 for k, s in pairs)
            old, new = [torch.cat([ck["model_state"][k].flatten() for k, _ in pairs])
                        for ck in (initial, trained)]
            result[prefix] = dict(relative_change=float((new - old).norm() / old.norm()),
                                  grad_second_moment=sum(float(s["exp_avg_sq"].sum()) for _, s in pairs),
                                  steps=min(int(s["step"]) for _, s in pairs))
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[211, 212, 213])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    paths = {"bc": args.bc, "full": args.run / "checkpoint.pt"}
    initial, trained = [torch.load(p, map_location="cpu", weights_only=True) for p in paths.values()]
    cfg = trainer.TrainConfig(**trained["config"])
    # 探针只比较标准完整模型和它的干预副本，不能混入不同维数或不同先验的检查点。
    for key in ("arch", "hidden_dim", "enable_alt_pool", "enable_bottleneck_pool",
                "enable_unified_head", "ablate_share", "ablate_port", "btrdr_residual_prior"):
        if initial["config"].get(key) != trained["config"].get(key):
            raise ValueError(f"初始化与训练检查点的 {key} 不一致")
    assert cfg.arch == "r3_hetero" and not cfg.btrdr_residual_prior
    assert not cfg.ablate_share and not cfg.ablate_port
    for tag, ck in variants(initial, trained):
        paths[tag] = args.out / f"{tag}.pt"
        torch.save(ck, paths[tag])
    models = {tag: trainer.load_policy(path, device="cpu").model for tag, path in paths.items()}
    result = {"optimizer": evidence(models["full"], initial, trained), "runs": []}
    print(result["optimizer"], flush=True)
    raw = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    with make_progress(total=len(args.seeds), desc="同状态消息干预", unit="种子") as progress:
        for seed in args.seeds:
            # 所有模型都在完整策略产生的同一前缀上打分，排除轨迹分叉和强制 KEEP 的稀释。
            torch.manual_seed(seed)
            env = parallel.build_env_from_raw(seed, raw)
            parallel._warmup_env_with_btrdr(env, cfg.warmup_seconds, cfg.order_seed, cfg.use_lookahead)
            rollout = trainer.collect_rollout(env, models["full"], 16, cfg)
            samples = [s for event in rollout.flow_samples for s in event
                       if batching.is_trainable_actor_sample(s)]
            chunks = batching._prepare_actor_chunks_cpu(samples, chunk_size=32)
            probs = {}
            if not samples:
                raise ValueError(f"种子 {seed} 没有非强制动作，无法诊断")
            for tag, model in models.items():
                # 使用与 MAPPO 更新相同的合批实现，并与采样使用的原生前向逐槽核对。
                values = []
                for chunk in chunks:
                    logits, _, _ = batching._forward_actor_chunk_masked_logits(model, chunk)
                    values.extend(logits.softmax(-1).unbind())
                for s, p in zip(samples[:32], values):
                    native = model._try_cpp_actor_logits(s.graph, s.flow_index)
                    assert native is not None
                    torch.testing.assert_close(native.masked_fill(~s.mask, -torch.inf).softmax(-1),
                                               p[:len(s.mask)], atol=1e-4, rtol=1e-4)
                probs[tag] = torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
            ref = probs["full"]
            row = {"seed": seed, "n": len(samples), "metrics": {}}
            for tag, p in probs.items():
                # 总变差衡量每个状态下被重新分配的概率质量。动作翻转只用于诊断，不代表收益。
                row["metrics"][tag] = dict(
                    tv=float((ref - p).abs().sum(1).mean() / 2),
                    flip=float((ref.argmax(1) != p.argmax(1)).float().mean()),
                    keep=float(p[:, 0].mean()))
            result["runs"].append(row)
            print(row, flush=True)
            progress.update()
    # 按有效决策数汇总，保留上面的逐种子记录，避免把同一场景中的决策当成独立重复试验。
    n = sum(row["n"] for row in result["runs"])
    result["pooled"] = {
        tag: {key: sum(row["metrics"][tag][key] * row["n"] for row in result["runs"]) / n
              for key in ("tv", "flip", "keep")} for tag in models
    }
    (args.out / "probe.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
