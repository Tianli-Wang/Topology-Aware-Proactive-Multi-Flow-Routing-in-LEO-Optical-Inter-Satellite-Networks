"""第一组补实验的轻量单元测试。只构造静态快照，不启动仿真或策略训练。"""

from dataclasses import replace
from pathlib import Path
import sys

import pytest

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy, upgrade_saving_seconds
from leo_routing.core.models import ActionKind, Edge, Flow, LinkState, LinkStatus, Snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_hetbw_step1_strong_baseline import (  # noqa: E402
    PW_WEIGHTS,
    VAL_SEEDS,
    choose_pw_weight,
    pw_method_key,
)
from eval_hetbw_upgrade import THRESHOLDS, VALIDATION, choose_threshold, method_key  # noqa: E402

# 三条不同端口的直接路径。旧路速率 1，第一条备路速率 2、建链 2 秒，
# 剩余 12 比特时先送 2 比特再用 5 秒送完，净节省恰好 5 秒。
OLD, FAST, OTHER = ((Edge(0, k, 1, k),) for k in range(3))


class Preview:
    """简单预演替身。两个流的场合只允许一人占据第一条备路。"""

    def __init__(self, rate=2.0):
        self.rates = {OLD: 1.0, FAST: rate, OTHER: 2.0}

    def path_effective_rate(self, flow, path):
        return self.rates[path]

    def preview_action(self, snap, fid, action):
        if any(f.target_path == action.path for f in snap.flows.values()):
            return None
        return replace(snap, flows={**snap.flows, fid: replace(snap.flows[fid], target_path=action.path)})


def decide(threshold, *, life=20.0, ready=2.0, window=25.0, rate=2.0,
           remaining=12.0, service=OLD, pending=None, candidates=(FAST,), n=1):
    """只改变一个局部条件。使用真实就绪特征计算与候选顺位，不推进时间。"""
    flows = {i: Flow(i, 0, 1, 0, remaining, remaining, 4.0, service, pending) for i in range(n)}
    links = {p[0]: LinkState(p[0]) for p in (OLD, FAST, OTHER)}
    links[OLD[0]].status = LinkStatus.ACTIVE
    snap = Snapshot(0.0, 0, links, flows, {i: list(candidates) for i in flows},
                    {e: True for e in links}, {OLD[0]: life, FAST[0]: window, OTHER[0]: 25.0},
                    300.0, 0.0, pat_duration_s={FAST[0]: ready, OTHER[0]: 2.0})
    policy = BTRDRRandPolicy(bw_greedy=True, upgrade_min_saving_s=threshold)
    order, actions = policy.decide(Preview(rate), snap)
    return policy, [actions[i] for i in order]


def test_overlap_and_old_window():
    """旧路覆盖整个建链、只覆盖一段以及已能提前完成三个边界。"""
    assert upgrade_saving_seconds(12, 1, 2, 20, 2) == 5
    assert upgrade_saving_seconds(12, 1, 2, 1, 2) == 4.5
    assert upgrade_saving_seconds(12, 1, 2, 20, 12) == 0
    assert upgrade_saving_seconds(12, 1, 2, 1, 9) < 0


def test_strict_threshold_and_default():
    """只允许净收益严格高于门槛，且默认配置继续保持稳态路径。"""
    for t in (None, 5, 10):
        policy, actions = decide(t)
        assert actions[0].kind == ActionKind.KEEP and policy.early_upgrade_requests == 0
    for t in (0, 2):
        policy, actions = decide(t)
        assert actions[0].path == FAST and policy.early_upgrade_requests == 1
        assert policy.early_upgrade_gain_sum_s == 5


@pytest.mark.parametrize("options", [
    {"pending": OTHER}, {"ready": 12}, {"window": 2}, {"rate": 1.01},
    {"rate": 0.9}, {"candidates": ()}, {"life": 6, "ready": 10},
])
def test_guards(options):
    """已有目标、原路径可先完成、候选到期、速率不足及预测负收益均保持。"""
    assert decide(0, **options)[1][0].kind == ActionKind.KEEP


@pytest.mark.parametrize("opts", [{"service": None}, {"life": 5}, {"life": 4, "rate": 0.5}])
def test_legacy_decisions(opts):
    """初次接入和原临期预切保持原语义，高门槛不会阻止必要的原动作。"""
    original, new = decide(None, **opts), decide(10, **opts)
    assert original[1] == new[1] and new[1][0].path == FAST
    assert new[0].early_upgrade_requests == 0


def test_prefix_and_tie_break():
    """同收益按原顺序。首条流预留后，次条流不能复用不再可行的候选。"""
    assert decide(0, candidates=(FAST, OTHER))[1][0].path == FAST
    assert decide(0, candidates=(FAST, OTHER), ready=3)[1][0].path == OTHER
    policy, actions = decide(0, n=2)
    assert actions[0].path == FAST and actions[1].kind == ActionKind.KEEP
    assert policy.early_upgrade_requests == 1


@pytest.mark.parametrize("bad", [-1, True, float("nan"), float("inf"), "0"])
def test_invalid_parameter(bad):
    with pytest.raises(ValueError):
        BTRDRRandPolicy(bw_greedy=True, upgrade_min_saving_s=bad)


def test_freeze_selection():
    """选点必须使用所有验证种子，同分取更高门槛。缺行或重复时拒绝选点。"""
    rows = [dict(method=method_key(t), seed=s, cost_per_physical_second=abs(t - 3.5))
            for t in THRESHOLDS for s in VALIDATION]
    assert choose_threshold(rows)["threshold_s"] == 5
    for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            choose_threshold(bad)


@pytest.mark.parametrize("bad", [-0.5, True, False, float("nan"), float("inf"), "1.0"])
def test_invalid_peer_wait_weight(bad):
    with pytest.raises(ValueError):
        BTRDRRandPolicy(bw_greedy=True, peer_wait_weight=bad)


@pytest.mark.parametrize("kwargs", [{"bw_greedy": False}, {"use_lookahead": False}])
def test_peer_wait_requires_bw_lookahead(kwargs):
    with pytest.raises(ValueError):
        BTRDRRandPolicy(peer_wait_weight=1.0, **kwargs)


class _SingleSlotPreview:
    """支持单槽位与端口冲突检查的轻量预演替身，供同伴等待特征测试使用。"""

    def __init__(self):
        self.rates = {OLD: 1.0, FAST: 2.0, OTHER: 2.0}

    def path_effective_rate(self, flow, path):
        return self.rates[path]

    def preview_action(self, snap, fid, action):
        if action.kind != ActionKind.ROUTE or not action.path:
            return snap
        edge = action.path[0]
        if snap.occupied_slots.get(edge, 0) >= snap.channel_slots:
            return None
        new_occ = dict(snap.occupied_slots)
        new_occ[edge] = new_occ.get(edge, 0) + 1
        return replace(
            snap,
            flows={**snap.flows, fid: replace(snap.flows[fid], target_path=action.path)},
            occupied_slots=new_occ,
        )


def _competition_snapshot(flow0_candidates):
    """流 0 在服 OLD（速率 1）且可提前升级；流 1 等待接入且唯一候选为 FAST。"""
    import random

    order_seed = next(s for s in range(20) if random.Random(s).sample([0, 1], 2) == [0, 1])
    flows = {
        0: Flow(0, 0, 1, 0, 12.0, 12.0, 4.0, OLD, None),
        1: Flow(1, 0, 1, 0, 12.0, 12.0, 4.0, None, None),
    }
    links = {p[0]: LinkState(p[0]) for p in (OLD, FAST, OTHER)}
    links[OLD[0]].status = LinkStatus.ACTIVE
    snap = Snapshot(
        0.0,
        0,
        links,
        flows,
        {0: list(flow0_candidates), 1: [FAST]},
        {e: True for e in links},
        {OLD[0]: 20.0, FAST[0]: 25.0, OTHER[0]: 25.0},
        300.0,
        0.0,
        occupied_slots={OLD[0]: 1},
        channel_slots=1,
        pat_duration_s={FAST[0]: 2.0, OTHER[0]: 3.0},
    )
    return order_seed, snap


def test_peer_wait_zero_matches_none():
    order_seed, snap = _competition_snapshot((FAST, OTHER))
    p_none = BTRDRRandPolicy(order_seed=order_seed, bw_greedy=True, upgrade_min_saving_s=0.0, peer_wait_weight=None)
    p_zero = BTRDRRandPolicy(order_seed=order_seed, bw_greedy=True, upgrade_min_saving_s=0.0, peer_wait_weight=0.0)
    assert p_none.decide(_SingleSlotPreview(), snap) == p_zero.decide(_SingleSlotPreview(), snap)


def test_peer_wait_suppresses_blocking_upgrade_and_reroutes():
    """启用正同伴等待罚项后，阻塞同伴唯一候选的 FAST 应被放弃或改走 OTHER。"""
    order_seed, snap_both = _competition_snapshot((FAST, OTHER))
    p_off = BTRDRRandPolicy(order_seed=order_seed, bw_greedy=True, upgrade_min_saving_s=0.0, peer_wait_weight=None)
    p_on = BTRDRRandPolicy(order_seed=order_seed, bw_greedy=True, upgrade_min_saving_s=0.0, peer_wait_weight=1.0)
    _, act_off = p_off.decide(_SingleSlotPreview(), snap_both)
    _, act_on = p_on.decide(_SingleSlotPreview(), snap_both)
    assert act_off[0].path == FAST
    assert act_on[0].path == OTHER

    order_seed_s, snap_only = _competition_snapshot((FAST,))
    p_only = BTRDRRandPolicy(order_seed=order_seed_s, bw_greedy=True, upgrade_min_saving_s=0.0, peer_wait_weight=1.0)
    _, act_only = p_only.decide(_SingleSlotPreview(), snap_only)
    assert act_only[0].kind == ActionKind.KEEP
    assert p_only.early_upgrade_requests == 0


def test_choose_pw_weight_integrity_and_tie_break():
    """权重选点要求完整笛卡尔积，完全同分时选择更保守的较小权重。"""
    rows = [
        dict(method=pw_method_key(w), seed=s, cost_per_physical_second=50.0)
        for w in PW_WEIGHTS
        for s in VAL_SEEDS
    ]
    assert choose_pw_weight(rows)["peer_wait_weight"] == PW_WEIGHTS[0]
    for bad in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            choose_pw_weight(bad)

