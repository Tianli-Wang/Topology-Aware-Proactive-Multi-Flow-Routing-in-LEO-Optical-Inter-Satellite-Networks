"""追踪 B 的备用链路信息是否进入冻结 P01 的 A 决策局部图。"""
import argparse
import json
from pathlib import Path

import torch

from cf_same_edge_slots import fixture, snap_with_routes
from leo_routing.core.models import Action
from leo_routing.learning.trainer import load_policy, sample_round


class FixedOrder:
    """把 A 放第一，和上一阶段反事实的决策前缀对齐。"""
    def sample(self, population, length):
        assert len(population) == length and population[0] == 0
        return list(population)


def take(policy, backup):
    env, routes = fixture(3, backup)
    work = snap_with_routes(env, routes)
    obs = {}

    def observe(snapshot, fid, options, mask, choice, probs):
        if fid == 0:
            obs.update(opts=tuple(options), mask=tuple(map(bool, mask)), probs=probs)

    with torch.no_grad():
        order, _, samples = sample_round(
            env, policy.model, work, FixedOrder(), "random", deterministic=True,
            arch=policy.arch, use_lookahead=policy.use_lookahead,
            btrdr_residual_prior=policy.btrdr_residual_prior,
            safe_keep_min_life_s=policy.safe_keep_min_life_s, decision_observer=observe,
        )
        first = samples[0]
        local = first.graph
        assert order[0] == first.flow_id == 0 and local.is_local_actor_graph
        ia = first.flow_index
        ib = local.flow_ids.index(1)
        a_slots = [obs["opts"].index(Action.route(path)) for path in routes[0]]
        b_slot = local.actions[ib].index(Action.route(routes[1][1]))
        owners, slots = local.path_owner_flow, local.path_action_slot

        def row(owner, slot):
            match = torch.nonzero((owners == owner) & (slots == slot)).flatten()
            assert match.numel() == 1
            return int(match.item())

        rows = [row(ia, slot) for slot in a_slots]
        backup_row = row(ib, b_slot)
        h_flow, h_path, _ = policy.model.actor_encoder.encode(local)
    return dict(opts=obs["opts"], mask=obs["mask"], a_input=local.path_features[rows],
                a_flow=local.flow_features[ia], b_input=local.path_features[backup_row],
                a_embed=h_path[rows], probs=[obs["probs"][slot] for slot in a_slots],
                local_flows=list(local.flow_ids), b_slot=b_slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = {}
    for i, run in enumerate(args.run, 1):
        p = load_policy(run / "checkpoint.pt", device="cpu")
        p.model.eval()
        a, b = (take(p, backup) for backup in (1.0, 5.0))
        assert a["opts"] == b["opts"] and a["mask"] == b["mask"]
        assert torch.equal(a["a_input"], b["a_input"]) and torch.equal(a["a_flow"], b["a_flow"])
        b_delta = float((b["b_input"] - a["b_input"]).norm())
        a_delta = (b["a_embed"] - a["a_embed"]).norm(dim=-1).tolist()
        gate = b_delta > 1e-6 and a_delta[0] > 1e-6
        out[run.name] = dict(gate=gate, local_flows=a["local_flows"], b_slot=a["b_slot"],
                             b_backup_input_delta_l2=b_delta, a_route_embedding_delta_l2=a_delta,
                             a_prob_at_1s=a["probs"], a_prob_at_5s=b["probs"])
        print(f"[{i}/{len(args.run)}] {run.name}: {out[run.name]}", flush=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
