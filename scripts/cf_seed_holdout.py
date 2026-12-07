"""对反事实图数据按流量种子轮流留出，检验竞争与合作消息的样本外决策价值。"""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import torch

from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import _pretrain_actor_from_counterfactual
from leo_routing.learning.trainer import TrainConfig, split_actor_critic_params


def predict(sample, model, prior, save_scores=False):
    """仅在真实回放过的可行动作中打分，并诊断部署时是否会选到未回放槽位。"""
    actions = {a["slot"]: a for a in sample["eval_actions"]}
    ref = sample["btrdr_ref_slot"]
    mask = sample["mask"]
    if ref not in actions or not all(mask[k] for k in actions):
        raise ValueError("回放动作与合法掩码不一致")
    alternative = None
    if model is None:
        slot = ref
        unrestricted = ref
    else:
        # 数据集已保存决策前的局部图，避免对同一局部图再次裁剪。
        dist = model.masked_distribution(
            sample["graph"], sample["flow_index"], mask, _is_local=True,
            prior_slot=ref, prior_bonus=prior,
        )
        if not torch.isfinite(dist.logits[mask.to(dist.logits.device)]).all():
            raise FloatingPointError("合法动作评分出现非有限值")
        scores = dist.logits.tolist()
        unrestricted = max((i for i, valid in enumerate(mask) if valid), key=scores.__getitem__)
        slot = max(sorted(actions), key=scores.__getitem__)
        # 独立记录非基线候选的首选，即使最终沿用基线也能做跨策略组合诊断。
        alternative = max((k for k in sorted(actions) if k != ref), key=scores.__getitem__, default=None)
    chosen = actions[slot]
    # 空值代表物理不可行的槽位；单独保存实际回放集合以便离线重建排序和收益。
    audit = {}
    if save_scores and model is not None:
        audit["scores"] = json.dumps([v if ok else None for v, ok in zip(scores, mask)])
        audit["replayed_gain60"] = json.dumps({k: a["delta_c60"] for k, a in actions.items()})
    return {
        **audit,
        "seed": sample["seed"], "time": sample["time"], "category": sample["category"],
        "flow_id": sample["graph"].flow_ids[sample["flow_index"]], "slot": slot, "ref": ref,
        "unreplayed_choice": unrestricted not in actions, "deviated": slot != ref,
        "alternative_slot": alternative,
        "alternative_gain60": actions[alternative]["delta_c60"] if alternative is not None else None,
        "gain60": chosen["delta_c60"], "gain30": chosen["delta_c30"],
        "wait_gain60": chosen["delta_wait60"], "interruption_gain60": chosen["delta_int60"],
    }


def summarize(rows):
    """有害偏离率以偏离次数为分母；始终遵守基线时该比率无定义。"""
    n = len(rows)
    deviations = sum(r["deviated"] for r in rows)
    # 忽略浮点消去造成的极小负数，保留所有实际成本用于计算均值。
    harms = sum(r["deviated"] and r["gain60"] < -1e-8 for r in rows)
    return dict(n=n, mean_gain60=sum(r["gain60"] for r in rows) / n, deviations=deviations,
                harms=harms, harm_rate=harms / deviations if deviations else None,
                unreplayed_choices=sum(r["unreplayed_choice"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--long-horizon-ranking", action="store_true", help="采用 60 秒主排序与 30 秒辅助监督")
    parser.add_argument("--frozen-full", action="store_true", help="仅验证完整图，并保存折内检查点与所有候选评分")
    parser.add_argument("--init-seed", type=int, default=7, help="只改变模型参数初始化")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    # 固定样本顺序，避免并行采样的分片完成次序影响两个模型的比较。
    data.sort(key=lambda s: (s["seed"], s["time"], s["graph"].flow_ids[s["flow_index"]]))
    seeds = sorted({s["seed"] for s in data})
    if len(seeds) < 3:
        raise ValueError("外层测试和内部选轮至少需要三个独立流量种子")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(arch="r3_hetero", seed=7, hidden_dim=64, device=device.type,
                      cf_long_horizon_ranking=args.long_horizon_ranking,
                      cf_pretrain_epochs=args.epochs, btrdr_residual_prior=1.25, use_amp_bf16=False)
    if args.frozen_full:
        # 独立目录避免重复启动时覆盖用于交叉复核的参数。
        (args.output / "checkpoints").mkdir(exist_ok=False)
        torch.use_deterministic_algorithms(True)
    summaries, diagnostics, all_predictions = [], [], []
    for fold, test_seed in enumerate(seeds):
        # 下一个流量种子只用于选择检查点，其余种子用于学习；外层测试仅在选轮后读取。
        inner_seed = seeds[(fold + 1) % len(seeds)]
        fitting = [s for s in data if s["seed"] != test_seed]
        testing = [s for s in data if s["seed"] == test_seed]
        for method in (("full",) if args.frozen_full else ("btrdr", "full", "no_port_share")):
            model = None
            if method != "btrdr":
                # 两个模型使用相同参数初始化、训练顺序、先验、选轮规则，仅切换消息开关。
                torch.manual_seed(args.init_seed)
                ablate = method == "no_port_share"
                model = build_actor_critic(cfg.arch, cfg.hidden_dim, ablate_port=ablate,
                                           ablate_share=ablate).to(device)
                if args.frozen_full:
                    # 初始化完成后恢复固定训练随机流，保持批次调度一致。
                    torch.manual_seed(cfg.seed)
                actor_params, _ = split_actor_critic_params(model)
                diag = _pretrain_actor_from_counterfactual(model, actor_params, cfg, device,
                                                           raw_items=fitting, val_seed=inner_seed)
                diagnostics.append(dict(seed=test_seed, method=method, inner_seed=inner_seed, **diag))
                if args.frozen_full:
                    path = args.output / "checkpoints" / f"heldout_{test_seed}.pt"
                    torch.save(dict(state=model.state_dict(), init_seed=args.init_seed, test_seed=test_seed,
                                    inner_seed=inner_seed, best_epoch=diag["best_epoch"], config=asdict(cfg)), path)
                    # 评分从已落盘参数读回，保证每一行都能追溯到实际交付的检查点。
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["state"])
                model.eval()
            with torch.inference_mode():
                rows = [dict(method=method, **predict(s, model, cfg.btrdr_residual_prior, args.frozen_full)) for s in testing]
            summaries.append(dict(seed=test_seed, method=method, **summarize(rows)))
            all_predictions.extend(rows)
        print(f"[{fold + 1}/{len(seeds)}] held-out seed {test_seed} complete", flush=True)
    # 同时保存逐状态选择，允许从原始回放独立复核收益、偏离和伤害计数。
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_predictions[0].keys())
        writer.writeheader()
        writer.writerows(all_predictions)
    report = dict(init_seed=args.init_seed, frozen_full=args.frozen_full, dataset=str(args.dataset), config=asdict(cfg), device=str(device), folds=summaries,
                  diagnostics=diagnostics, strong_positive_states=sum(
                      any(min(a["delta_c30"], a["delta_c60"]) > cfg.cf_gain_threshold
                          for a in s["eval_actions"]) for s in data))
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
