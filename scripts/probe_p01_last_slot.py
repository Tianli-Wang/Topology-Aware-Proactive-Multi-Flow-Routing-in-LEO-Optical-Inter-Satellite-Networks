"""用冻结的 P01 检查点，复核双流争用最后一个槽位时是否该让路。"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from cf_same_edge_slots import fixture, outcome, snap_with_routes
from leo_routing.core.models import Action
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.trainer import load_policy


def probe_actor(env, work, opts, policy):
    """使用正常物理掩码，不为制造结果而替 A 禁掉首选。"""
    graph = build_hetero_graph(work, allow_cancel=True, use_lookahead=policy.use_lookahead)
    idx = graph.flow_ids.index(0)
    actions = graph.actions[idx]
    valid = [bool(x) for x in env.can_preview_actions(work, 0, actions)]
    for action in opts.values():
        assert action in actions and valid[actions.index(action)]
    if policy.btrdr_residual_prior or policy.safe_keep_min_life_s is not None:
        raise ValueError("此探针要求 P01 原先的零残差先验、无安全跳过门控")
    with torch.inference_mode():
        prob = policy.model.masked_distribution(graph, idx, torch.tensor(valid)).probs
    p = {name: float(prob[actions.index(action)]) for name, action in opts.items()}
    odds = math.log(p["detour"]) - math.log(p["reuse"])
    return dict(p=p, choice=max(p, key=p.get), detour_vs_reuse_log_odds=odds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = {}
    hashes = {}
    for run in args.run:
        checkpoint = run / "checkpoint.pt"
        with checkpoint.open("rb") as stream:
            hashes[run.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        model = load_policy(checkpoint, device="cpu")
        model.model.eval()
        models[run.name] = model

    rows = []
    fixed_focal = None
    for i, backup in enumerate((1.0, 5.0, None), 1):
        env, routes = fixture(3, backup)
        work = snap_with_routes(env, routes)
        opts = {"reuse": Action.route(routes[0][0]), "detour": Action.route(routes[0][1]),
                "wait": Action.keep()}
        focal = [(path, tuple((work.pat_duration_s[e], work.distance_m[e]) for e in path))
                 for path in routes[0]]
        if fixed_focal is None:
            fixed_focal = focal
        assert focal == fixed_focal, "A 的路径/捕获时间/传播距离随 B 的备路改变"
        for act in opts.values():
            assert env.can_preview_action(work, 0, act), "A 的候选必须仍然合法"
        # 反事实中的后缀统一由原角色情景的 BTRDR 决定，模型只做首次打分。
        outcomes = {name: outcome(3, backup, name) for name in opts}
        truth = min(outcomes, key=lambda k: outcomes[k]["cost"])
        assert truth == ("reuse" if backup == 1.0 else "detour")
        policies = {name: probe_actor(env, work, opts, model) for name, model in models.items()}
        rows.append(dict(b_pat_seconds=backup, truth=truth, outcomes=outcomes, policies=policies))
        print(f"[{i}/3] B备用捕获={backup}, 真值={truth}, 策略="
              f"{[(n, p['choice'], round(p['detour_vs_reuse_log_odds'], 4)) for n, p in policies.items()]}",
              flush=True)
    args.output.write_text(json.dumps(dict(checkpoints_sha256=hashes, cases=rows),
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
