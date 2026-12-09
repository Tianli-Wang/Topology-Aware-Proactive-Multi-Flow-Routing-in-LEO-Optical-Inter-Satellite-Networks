"""用当前轮尚未行动的流构造同边候选消息，对冻结异构 Actor 做离线残差校正。"""

from pathlib import Path

import numpy as np
import torch

from leo_routing.core.candidates import expected_reservation_s, path_readiness_features
from leo_routing.core.models import Action
from leo_routing.learning.hetero_model import build_actor_critic


def shared_peers(work, fid, later):
    """只处理新接入流。B 必须尚未占有路，且与 A 至少有一条候选共享实际物理边。"""
    a = work.flows[fid]
    if a.service_path or a.target_path:
        return []
    edges = {e for path in work.candidates.get(fid, ()) for e in path}
    return [
        b
        for b in later
        if not (work.flows[b].target_path or work.flows[b].service_path)
        and any(e in edges for p in work.candidates.get(b, ()) for e in p)
    ]


def features(env, work, fid, peers, actions, *, preview_wait=False):
    """逐个假设 A 动作，读取可观测的 B 的最早就绪时间变化和可用路损失。"""
    flow = work.flows[fid]

    def ready(w, p):
        return path_readiness_features(w, p)["expected_ready_s"]

    rows = []
    for act in actions:
        after = env.preview_action(work, fid, act)
        assert after is not None
        keep = act == Action.keep()
        own = 0.0 if keep else ready(work, act.path)
        # A 释放新占资源的时间代理，仅使用当前剩余业务量和速率。
        # 这是预测量，不读取尚未到达的业务，也不读取未来 PAT 随机结果。
        release = expected_reservation_s(work, act.path, flow.remaining_data / flow.rate, work.horizon) if not keep else 0.0
        delay = lost = stranded = 0.0
        for b in peers:
            paths = [
                p
                for p in work.candidates[b]
                if env.can_preview_action(work, b, Action.route(p))
            ]
            if not paths:
                continue
            before = min(ready(work, p) for p in paths)
            left = [
                p for p in paths if env.can_preview_action(after, b, Action.route(p))
            ]
            # B 可在剩余合法路上绕行，或在 A 释放后重试原路。
            best = min([release + before, *(ready(after, p) for p in left)])
            delay += best - before
            lost += (len(paths) - len(left)) / len(paths)
            stranded += int(not left)
        if keep and preview_wait:
            # 让路后，按可观察的顺位试排其余冲突流；下一心跳到来时，
            # A 仍需要为当时可用的路付出建链时间。试排不推进物理时间。
            projected = work
            releases = []
            for b in peers:
                for p in projected.candidates[b]:
                    nxt = env.preview_action(projected, b, Action.route(p))
                    if nxt is not None:
                        peer = projected.flows[b]
                        releases.append(
                            expected_reservation_s(projected, p, peer.remaining_data / peer.rate, work.horizon)
                        )
                        projected = nxt
                        break
            next_tick = work.delta_t - work.time % work.delta_t
            left = [
                ready(projected, p)
                for p in work.candidates[fid]
                if env.can_preview_action(projected, fid, Action.route(p))
            ]
            # 若已无路，最早一条业务完成只给出乐观的重试时刻。
            # 当前估计不向策略泄露下一次业务到达或 PAT 结果。
            own = (
                next_tick + min(left)
                if left
                else max(next_tick, min(releases, default=next_tick))
            )
        rows.append([own, delay, lost, stranded, float(keep)])
    return np.asarray(rows)


class PeerActor:
    """冻结编码器和原有先验，在线性残差头中融合候选和后续竞争流的局部消息。"""

    def __init__(self, init):
        cp = torch.load(
            Path(f"outputs/cf_frozen_dual_init{init}/checkpoints/heldout_108.pt"),
            map_location="cpu",
            weights_only=True,
        )
        self.model = build_actor_critic("r3_hetero", 64).eval()
        self.model.load_state_dict(cp["state"])
        self.prior = cp["config"]["btrdr_residual_prior"]

    @torch.inference_mode()
    def logits(self, graph, fid, actions, base):
        idx = graph.flow_ids.index(fid)
        slots = graph.actions[idx]
        mask = torch.tensor([a in actions for a in slots])
        dist = self.model.masked_distribution(
            graph, idx, mask, prior_slot=slots.index(base), prior_bonus=self.prior
        )
        return np.array([dist.logits[slots.index(a)].item() for a in actions])

    def fit(self, batches):
        # 同状态内做中心化，辨识动作之间的成本差。原 Actor 权重和先验完全冻结。
        x = np.vstack([v - v.mean(axis=0) for v, _, _ in batches])
        y = np.concatenate([(-c - l) - (-c - l).mean() for _, l, c in batches])
        self.weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)

    def choices(self, x, logits, *, preview_wait=False):
        # 规则以 1 秒作为主动等待的价格，与学习头共用同一份决策时输入。
        return dict(
            old=int(logits.argmax()),
            learned=int((logits + x @ self.weights).argmax()),
            rule=int((x[:, 0] + x[:, 1] + (0 if preview_wait else x[:, 4])).argmin()),
        )
