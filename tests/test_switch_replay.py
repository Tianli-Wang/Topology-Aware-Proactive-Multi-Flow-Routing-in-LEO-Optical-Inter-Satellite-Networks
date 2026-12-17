"""轻量单测只用手工小图与合成日志，不启动星座评估。"""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_hetbw import compare, matrix, summarize_waiting
from hetbw_switch_replay import branch, fit, label, route_logit
from run_hetbw_p1_audit import summarize_p1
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


def test_waiting_conservation_and_quantiles():
    """验证初始等待流分解与持有者归因严格守恒，且支持接入分位数与 compare 增量统计。"""
    env, _ = tiny()
    # 新增两条未获服初始等待流：流 1 最终接入，流 2 到结尾仍右删失
    f1 = Flow(1, 0, 4, 0.0, 20e6, 20e6, 2.0e6)
    f2 = Flow(2, 0, 4, 0.0, 10e6, 10e6, 0.8e6)
    env.flows[1] = f1
    env.flows[2] = f2
    tr = InterruptionTrace(env=env)
    tr.decisions[1] = dict(blocker="all_port_blocked", blocker_holder="proactive_backup_only",
                           time=env.time, ready_legal=0, ready_count=0, routes=2, legal_routes=0)
    tr.decisions[2] = dict(blocker="all_capacity_blocked", blocker_holder="elephant_throttled_service",
                           time=env.time, ready_legal=0, ready_count=0, routes=2, legal_routes=0)
    tr.integrate(env, 1.5)
    f1.service_path = env.flows[0].service_path
    f1.ever_served = True
    tr.integrate(env, 2.5)
    assert len(tr.waiting_episodes) == 2
    ep1, ep2 = tr.waiting_episodes
    assert ep1["duration_s"] == pytest.approx(1.5) and not ep1["censored"]
    assert ep2["duration_s"] == pytest.approx(4.0) and ep2["censored"]
    wsum = summarize_waiting(tr.waiting_episodes)
    assert wsum["observed_s"] == pytest.approx(5.5)
    assert wsum["admitted_mean_s"] == pytest.approx(1.5)
    assert wsum["admitted_quantiles_s"] == [1.5, 1.5, 1.5]
    assert wsum["holders_s"]["proactive_backup_only"] == pytest.approx(1.5)
    assert wsum["holders_s"]["elephant_throttled_service"] == pytest.approx(4.0)
    assert wsum["classes_s"]["elephant"] == pytest.approx(1.5)
    assert wsum["classes_s"]["mice"] == pytest.approx(4.0)

    # 验证 compare() 正确接入 waiting 与 service_bw
    base_rec = dict(method="BTRDR-BW", traffic_seed=7, pat_seed=1, order_seed=17,
                    arrivals_sha256="a", config_sha256="c",
                    summary=dict(interruption_flow_seconds=0.0, waiting_flow_seconds=1.5),
                    episodes=[], waiting_episodes=[ep1], service_bw=dict(elephant_full_s=4.0))
    mod_rec = dict(base_rec, method="Hetero-MAPPO",
                   summary=dict(interruption_flow_seconds=0.0, waiting_flow_seconds=5.5),
                   waiting_episodes=tr.waiting_episodes, service_bw=dict(tr.service_bw))
    cmp_res = compare(mod_rec, base_rec)
    assert cmp_res["waiting"]["wait_delta_s"] == pytest.approx(4.0)
    assert cmp_res["waiting"]["holder_delta_s"]["elephant_throttled_service"] == pytest.approx(4.0)


def test_waiting_blocker_holder_attribution():
    """区分受阻候选的物理资源是被“在建主动备路”抢占还是被“降速大象流在服路”占满。"""
    from dataclasses import replace
    direct, a, b = Edge(0, 3, 4, 2), Edge(0, 0, 1, 1), Edge(1, 3, 4, 1)
    geom = _BottleneckTestGeometry((direct, a, b), planes=8, sats_per_plane=4)
    cfg = EnvConfig(delta_t=1.0, pat_duration=0.0, event_driven=True, pat_mode="deterministic",
                    weights=CostWeights(switch=0.0, pat_start=0.0, rejection=0.0, invalid=0.0),
                    max_paths=4, link_bandwidth_profile={"intra_plane_bps": 2e6, "inter_plane_bps": 0.4e6})
    # 大象流 0 在 0.4 Mbps 跨轨低带宽边 (a, b) 上处于降速在服状态，等待流 1 被 (a, b) 满槽挡住
    f0 = Flow(0, 0, 4, 0.0, 40e6, 40e6, 2.0e6)
    f1 = Flow(1, 0, 4, 0.0, 10e6, 10e6, 0.8e6)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([f0, f1]))
    env.step({0: Action.route((a, b)), 1: Action.keep()}, order=(0, 1))
    snap = env.observe()
    tr = InterruptionTrace(env=env)
    snap_full = replace(snap, channel_slots=1, occupied_slots={a: 1, b: 1}, occupied_terminals=None)
    tr.observe_baseline(snap_full, 1, [(a, b)], [])
    assert tr.decisions[1]["blocker_holder"] == "elephant_throttled_service"

    # 若流 0 在服走 direct 且同时拥有主动预切换备路 (a, b)，流 1 被备路边 a 占用端口挡住
    env2 = RoutingEnv(cfg, geom, ScriptedTraffic([Flow(0, 0, 4, 0.0, 40e6, 40e6, 2.0e6),
                                                  Flow(1, 0, 4, 0.0, 10e6, 10e6, 0.8e6)]))
    env2.step({0: Action.route((direct,)), 1: Action.keep()}, order=(0, 1))
    env2.flows[0].target_path = (a, b)
    snap2 = env2.observe()
    tr2 = InterruptionTrace(env=env2)
    other = Edge(0, 0, 2, 1)
    snap2_port = replace(snap2, channel_slots=4, occupied_slots={direct: 1, a: 1, b: 1},
                         occupied_terminals={(0, 0): a, (1, 1): a})
    tr2.observe_baseline(snap2_port, 1, [(other,)], [])
    assert tr2.decisions[1]["blocker_holder"] == "proactive_backup_only"


def test_service_bw_and_mbb_edge_seconds():
    """验证大象流瓶颈降速时长与 MBB 过渡期额外备路占边-秒积分准确无误。"""
    direct, a, b = Edge(0, 3, 4, 2), Edge(0, 0, 1, 1), Edge(1, 3, 4, 1)
    geom = _BottleneckTestGeometry((direct, a, b), planes=8, sats_per_plane=4)
    cfg = EnvConfig(delta_t=1.0, pat_duration=0.0, event_driven=True, pat_mode="deterministic",
                    weights=CostWeights(switch=0.0, pat_start=0.0, rejection=0.0, invalid=0.0),
                    max_paths=4, link_bandwidth_profile={"intra_plane_bps": 2e6, "inter_plane_bps": 0.4e6})
    f0 = Flow(0, 0, 4, 0.0, 40e6, 40e6, 2.0e6)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([f0]))
    env.step({0: Action.route((a, b))}, order=(0,))
    # (a, b) 跨轨道含 0.4 Mbps 瓶颈 -> 处于降速在服，且另挂 1 条额外备路 direct
    env.flows[0].target_path = (direct,)
    tr = InterruptionTrace(env=env)
    tr.integrate(env, 2.0)
    assert tr.service_bw["elephant_throttled_s"] == pytest.approx(2.0)
    assert tr.service_bw["mbb_proactive_flow_s"] == pytest.approx(2.0)
    assert tr.service_bw["mbb_proactive_extra_edge_s"] == pytest.approx(2.0)


def test_p1_self_peer_decomposition_and_horizons():
    """验证 P1 自身/同伴分解、大象/小鼠归类、多窗口截获与 PAT 种子偏移严格隔离且守恒。"""
    torch.manual_seed(7)
    direct, a, b = Edge(0, 3, 4, 2), Edge(0, 0, 1, 1), Edge(1, 3, 4, 1)
    geom = _BottleneckTestGeometry((direct, a, b), planes=8, sats_per_plane=4)
    cfg = EnvConfig(delta_t=1.0, pat_duration=0.0, event_driven=True, pat_mode="deterministic",
                    weights=CostWeights(switch=0.0, pat_start=0.0, rejection=0.0, invalid=0.0),
                    max_paths=4, link_bandwidth_profile={"intra_plane_bps": 2e6, "inter_plane_bps": 1e6})
    f0 = Flow(0, 0, 4, 0.0, 20e6, 20e6, 2.0e6)
    f1 = Flow(1, 0, 4, 0.0, 10e6, 10e6, 0.8e6)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([f0, f1]))
    env.step({0: Action.route((direct,)), 1: Action.keep()}, order=(0, 1))

    model = build_actor_critic("r3_hetero", 16, enable_peer_opp_head=True, peer_opp_dim=12,
                               enable_hierarchical_head=True)
    policy = LoadedPolicy(model.eval(), False, True)
    rng = copy.deepcopy(policy.order_rng)
    orig_seed = env._seed
    orig_totals = copy.deepcopy(env.totals)

    k, r = [
        branch(env, policy, rng, 0, act, 2.0, 17, horizons=(1.0, 2.0, 3.0), pat_seed_offset=1009)
        for act in (Action.keep(), Action.route((a, b)))
    ]
    assert env._seed == orig_seed and env.totals == orig_totals
    for res in (k, r):
        assert set(res["by_horizon"].keys()) == {"1", "2", "3"}
        for h_key in ("1", "2", "3"):
            snap = res["by_horizon"][h_key]
            assert snap["own"] + snap["peer"] == pytest.approx(snap["cost"], abs=1e-5)
            assert snap["own_wait"] + snap["own_intr"] + snap["own_delay"] == pytest.approx(snap["own"], abs=1e-5)
            assert snap["peer_wait"] + snap["peer_intr"] + snap["peer_delay"] == pytest.approx(snap["peer"], abs=1e-5)
            assert snap["peer_elephant_wait"] + snap["peer_mice_wait"] == pytest.approx(snap["peer_wait"], abs=1e-5)
            assert snap["peer_elephant_intr"] + snap["peer_mice_intr"] == pytest.approx(snap["peer_intr"], abs=1e-5)

    lbl = label(k, r, 0.25, 0.05)
    assert lbl["self_gain"] + lbl["peer_gain"] == pytest.approx(lbl["gain"], abs=1e-5)
    assert lbl["peer_wait_gain"] + lbl["peer_intr_gain"] + lbl["peer_delay_gain"] == pytest.approx(
        lbl["peer_gain"], abs=1e-5
    )
    assert "quadrant" in lbl


def test_p1_summary_aggregation():
    """验证 P1 聚合器的四象限分类、分层统计、窗口符号一致率与多未来稳定性计算。"""
    def make_rec(model, seed, switched, self_g, peer_g, gains3, ctx):
        gain = self_g + peer_g
        ex_sw, ex_pat = 1, 2
        net = gain - 0.25 * ex_sw - 0.05 * ex_pat
        from hetbw_switch_replay import _classify_quadrant
        return {
            "model": model,
            "seed": seed,
            "time": 100.0,
            "flow": 1,
            "switched": switched,
            "context": ctx,
            "gain": gain,
            "self_gain": self_g,
            "peer_gain": peer_g,
            "self_wait_gain": 0.0,
            "self_intr_gain": self_g,
            "self_delay_gain": 0.0,
            "peer_wait_gain": peer_g,
            "peer_elephant_wait_gain": peer_g,
            "peer_mice_wait_gain": 0.0,
            "peer_intr_gain": 0.0,
            "peer_elephant_intr_gain": 0.0,
            "peer_mice_intr_gain": 0.0,
            "peer_delay_gain": 0.0,
            "extra_switches": ex_sw,
            "extra_pat": ex_pat,
            "net": net,
            "quadrant": _classify_quadrant(self_g, peer_g),
            "by_horizon_labels": {
                "30": {"gain": gains3[0], "self_gain": self_g, "peer_gain": peer_g, "net": gains3[0] - 0.35},
                "60": {"gain": gain, "self_gain": self_g, "peer_gain": peer_g, "net": net},
                "120": {"gain": gains3[2], "self_gain": self_g, "peer_gain": peer_g, "net": gains3[2] - 0.35},
            },
            "stability": {
                "gains": list(gains3),
                "nets": [g - 0.35 for g in gains3],
                "mean_gain": sum(gains3) / 3.0,
                "std_gain": 0.5,
                "mean_net": sum(gains3) / 3.0 - 0.35,
                "std_net": 0.5,
                "all_same_sign_gain": all(g > 0 for g in gains3) or all(g < 0 for g in gains3),
                "all_same_sign_net": all(g - 0.35 > 0 for g in gains3) or all(g - 0.35 < 0 for g in gains3),
            },
        }

    ctx_exp = {"is_expiring_necessary": True, "flow_class": "elephant", "flow_is_throttled": True, "target_is_wider": True}
    ctx_non = {"is_expiring_necessary": False, "flow_class": "mice", "flow_is_throttled": False, "target_is_wider": False}
    recs = [
        # win_win (self=+2, peer=+1)
        make_rec("m1", 1102, True, 2.0, 1.0, [2.0, 3.0, 4.0], ctx_exp),
        # selfish_harmful (self=+1, peer=-3 -> total=-2)
        make_rec("m1", 4001, True, 1.0, -3.0, [-1.0, -2.0, -3.0], ctx_non),
        # lose_lose (self=-1, peer=-1 -> total=-2, horizon 120 翻正)
        make_rec("m2", 1108, False, -1.0, -1.0, [-2.0, -2.0, 1.0], ctx_non),
    ]
    res = summarize_p1(recs, margin=0.5)
    assert res["total_records"] == 3
    sw = res["overall"]["switched_true"]
    assert sw["count"] == 2
    assert sw["quadrants"]["counts"]["win_win"] == 1
    assert sw["quadrants"]["counts"]["selfish_harmful"] == 1
    assert sw["rates"]["selfish_harmful_rate"] == pytest.approx(0.5)
    assert sw["rates"]["harmful_gain_rate"] == pytest.approx(0.5)
    hs_all = res["horizon_sensitivity"]["all"]
    assert hs_all["sign_agreements"]["sign_agree_30_60"] == pytest.approx(1.0)
    assert hs_all["sign_agreements"]["sign_agree_60_120"] == pytest.approx(2.0 / 3.0)
    rs = res["replica_stability"]["all"]["all"]
    assert rs["same_sign_gain_rate"] == pytest.approx(2.0 / 3.0)
    assert res["price_sensitivity"]["sw_0_pat_0"]["switched_true"]["net_pos_rate"] == pytest.approx(0.5)
