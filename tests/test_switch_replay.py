"""轻量单测只用手工小图与合成日志，不启动星座评估。"""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_hetbw import compare, matrix
from hetbw_switch_replay import branch, fit, label, route_logit
from trace_stage_interruptions import InterruptionTrace
from test_hetbw_hotspot import _BottleneckTestGeometry
from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.trainer import LoadedPolicy
from leo_routing.scenario.traffic import ScriptedTraffic


def test_pairing_and_decomposition():
    """包含右删失、同流重复事件和基线独有流，验证正负差额均保留。"""
    def trace(method, rows):
        return dict(method=method, traffic_seed=7, pat_seed=1, order_seed=17,
                    arrivals_sha256="a", config_sha256="c",
                    summary=dict(interruption_flow_seconds=sum(r[1] for r in rows)),
                    episodes=[dict(flow=f, duration_s=d, censored=c, onset="geometry_loss",
                                   seconds_by_recovery_state={"target_pat": d}) for f,d,c in rows])
    a = trace("Hetero-MAPPO", [(1, 5, True), (1, 2, False)])
    b = trace("BTRDR-BW", [(2, 4, False)])
    r = compare(a, b)
    assert r["count_effect_s"] + r["duration_effect_s"] == pytest.approx(3)
    assert r["model"]["recovered_mean_s"] == 2
    assert r["top_excess_s"] == [(1, 7)]
    assert compare(a, trace("BTRDR-BW", []))["count_effect_s"] == 7
    with pytest.raises(ValueError):
        compare(a, dict(b, pat_seed=0))
    with pytest.raises(ValueError):
        matrix([{1102: {}}])


def test_resource_label():
    """微弱物理收益可被资源代价抵消，物理收益本身仍如实输出。"""
    d = label(dict(cost=3, switches=0, pat=1), dict(cost=2.7, switches=1, pat=3), .25, .05)
    assert d["gain"] == pytest.approx(.3)
    assert d["net"] == pytest.approx(-.05)


def tiny():
    """两个独立端口方向形成直连和绕行两条物理路径。"""
    direct, a, b = Edge(0, 3, 4, 2), Edge(0, 0, 1, 1), Edge(1, 3, 4, 1)
    geom = _BottleneckTestGeometry((direct, a, b), planes=8, sats_per_plane=4)
    cfg = EnvConfig(delta_t=1., pat_duration=0., event_driven=True, pat_mode="deterministic",
                    weights=CostWeights(switch=0., pat_start=0., rejection=0., invalid=0.),
                    max_paths=4, link_bandwidth_profile={"intra_plane_bps": 2e6, "inter_plane_bps": 1e6})
    env = RoutingEnv(cfg, geom, ScriptedTraffic([Flow(0, 0, 4, 0., 20e6, 20e6, 2e6)]))
    env.step({0: Action.route((direct,))}, order=(0,))
    return env, (a, b)


def test_replay_and_gradient():
    """检验真实分层动作头、顺位及环境隔离，梯度只改变保持头。"""
    torch.manual_seed(7)
    env, path = tiny()
    model = build_actor_critic("r3_hetero", 16, enable_peer_opp_head=True, peer_opp_dim=12,
                               enable_hierarchical_head=True)
    policy = LoadedPolicy(model.eval(), False, True)
    rng = copy.deepcopy(policy.order_rng)
    old = copy.deepcopy(env.totals)
    k, r = [branch(env, policy, rng, 0, act, 2., 17) for act in (Action.keep(), Action.route(path))]
    assert env.totals == old and policy.order_rng.getstate() == rng.getstate()
    assert k["switches"] == 0 and r["switches"] == 1 and r["pat"] == 2
    assert r["peer"] == pytest.approx(0, abs=1e-6)
    samples = []
    policy.replay_intervention = lambda state, opts, sample, probs: samples.append(sample)
    policy.decide(env, env.observe())
    s = samples[0]
    before = route_logit(model, s).item()
    weights = copy.deepcopy(model.state_dict())
    # 合成多数正/负例，检验两侧方向；不将该探针当作训练效果。
    sign = 1 if before <= 0 else -1
    assert fit(model, [(s, sign)]*7 + [(s, -sign)], .5) == 8
    assert sign * (route_logit(model, s).item() - before) > 0
    assert all(torch.equal(w, weights[key]) for key, w in model.state_dict().items()
               if not key.startswith("actor_keep_head."))
    policy.replay_intervention = lambda *args: 999
    with pytest.raises(ValueError, match="不可行"):
        policy.decide(env, env.observe())


def test_baseline_observer():
    """挂接基线追踪后不得改变原决策。"""
    env, _ = tiny()
    p = BTRDRRandPolicy(bw_greedy=True)
    tr = InterruptionTrace()
    p.candidate_observer = tr.observe_baseline
    assert p.decide(env, env.observe()) == BTRDRRandPolicy(bw_greedy=True).decide(env, env.observe())
    assert 0 in tr.decisions

def test_screen():
    """不允许把少切换但中断增加的候选当作改进，也不允许用旧盲测集筛选。"""
    from audit_hetbw import screen
    row = dict(delta=-1, interruption_s=-7, switches=3, pat=8, completed=2,
               arrivals="a", pat_seed=1, order_seed=17, traffic_seed=301, bw=50)
    better = dict(row, switches=2, pat=7)
    assert screen({301: row}, {301: better})["passed"]
    assert not screen({301: row}, {301: dict(better, interruption_s=-6)})["passed"]
    with pytest.raises(ValueError):
        screen({1102: row}, {1102: better})


def test_interruption_splits_and_censoring():
    """一个中断跨两个积分段，仅在真正恢复时关闭。"""
    env, _ = tiny()
    trace = InterruptionTrace()
    trace.integrate(env, .1)
    old = env.flows[0].service_path
    env.flows[0].service_path = None
    trace.integrate(env, 2.)
    trace.integrate(env, 3.)
    assert len(trace.episodes) == 1 and trace.episodes[0]["censored"]
    assert trace.episodes[0]["duration_s"] == 5.
    env.flows[0].service_path = old
    trace.integrate(env, .1)
    assert not trace.episodes[0]["censored"]

def test_blocker_evidence():
    """所有候选被同一类资源挡住时才归到对应类型。"""
    from dataclasses import replace
    env, path = tiny()
    env.flows[0].service_path = None
    snap = env.observe()
    tr = InterruptionTrace()
    other = Edge(0, 0, 2, 1)
    for edge, expected in [(path[0], "all_capacity_blocked"), (other, "all_port_blocked")]:
        state = replace(snap, channel_slots=1, occupied_slots={edge: 1}, occupied_terminals=None)
        tr.observe_baseline(state, 0, [path], [])
        assert tr.decisions[0]["blocker"] == expected
