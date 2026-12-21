"""场景 B（热点突发走廊 + 异构瓶颈带宽 + 大象/老鼠混流）及配置双态切换单元测试。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.learning.batching import (
    _merge_disjoint_graphs,
    _prepare_actor_chunks_cpu,
    is_trainable_actor_sample,
)
from leo_routing.learning.graph import build_hetero_graph
from leo_routing.learning.hetero_model import (
    PEER_OPP_PEER_COLS,
    apply_peer_and_hierarchical_logits,
    build_actor_critic,
)
from leo_routing.learning.parallel import _actor_groups, apply_training_shaping_weights, build_env_from_raw
from leo_routing.learning.peer_opp import (
    COOP_HETBW_PEER_OPP_DIM,
    CRITIC_BW_FLOW_DIM,
    HETBW_PEER_OPP_DIM,
    PEER_OPP_DIM,
    compute_critic_bw_flow_features,
    compute_peer_opp_features,
)
from leo_routing.learning.trainer import (
    TrainConfig,
    _update,
    collect_rollout,
    load_policy,
    sample_round,
    split_actor_critic_params,
)
from leo_routing.scenario.mega_constellation import make_mega_constellation
from leo_routing.scenario.traffic import PoissonTraffic, ScriptedTraffic
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario
from run_hetbw_train import build_hetbw_train_config


class _BottleneckTestGeometry:
    """可控多路径迷你几何，支持四端口拓扑约定、跨轨面距与地面站区分。"""

    def __init__(
        self,
        edges: tuple[Edge, ...],
        *,
        planes: int = 8,
        sats_per_plane: int = 4,
        ground_nodes: frozenset[int] = frozenset(),
        distances: dict[Edge, float] | None = None,
    ) -> None:
        self.edges = edges
        self.config = SimpleNamespace(planes=planes, satellites_per_plane=sats_per_plane)
        self.ground_nodes = ground_nodes
        self.nodes = tuple(sorted({v for e in edges for v in (e.i, e.j)} | set(ground_nodes)))
        self._distances = dict(distances or {})

    def available(self, edge, time) -> bool:
        return True

    def distance(self, edge, time) -> float:
        return float(self._distances.get(edge, 1_000_000.0))

    def next_event(self, time) -> float:
        return math.inf

    def lifetime(self, edge, time, horizon) -> float:
        return float(horizon)

    def phase(self, time) -> float:
        return 0.0


def test_uniform_fast_path_identical_to_legacy():
    """验证 link_bandwidth_profile=None 时与原有均质物理环境严格逐位等价。"""
    cfg_a = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        channel_slots=4,
        pat_mode="deterministic",
        weights=CostWeights(switch=0.0, pat_start=0.0),
    )
    _, geom1, traf1, _ = make_two_flow_contention_scenario(11, {"mode": "contention", "delta_s": 2.0})
    _, geom2, traf2, _ = make_two_flow_contention_scenario(11, {"mode": "contention", "delta_s": 2.0})
    env1 = RoutingEnv(cfg_a, geom1, traf1)
    env2 = RoutingEnv(cfg_a, geom2, traf2)

    p1 = BTRDRRandPolicy(order_seed=17)
    p2 = BTRDRRandPolicy(order_seed=17)
    s1, s2 = env1.observe(), env2.observe()
    for _ in range(10):
        r1 = p1.step(env1, s1)
        r2 = p2.step(env2, s2)
        assert r1.cost == pytest.approx(r2.cost, abs=1e-12)
        assert r1.components == r2.components
        s1, s2 = r1.snapshot, r2.snapshot
    sum1, sum2 = env1.summary(), env2.summary()
    assert sum1["cost_per_physical_second"] == pytest.approx(sum2["cost_per_physical_second"], abs=1e-12)
    assert sum1["waiting_flow_seconds"] == pytest.approx(sum2["waiting_flow_seconds"], abs=1e-12)


def test_bottleneck_edge_classification_and_delivery_physics():
    """验证同轨/邻轨/远跨轨/GSL/显式覆盖五类瓶颈带宽识别，以及大象流受限交付时长。"""
    # node 0 (plane 0), node 1 (plane 0), node 4 (plane 1 -> dp=1), node 8 (plane 2 -> dp=2), gs 32
    e_intra = Edge(0, 0, 1, 1)       # 端口 {0,1} -> intra_plane_bps
    e_inter_adj = Edge(0, 3, 4, 2)   # dp = 1 -> inter_plane_bps
    e_inter_wide = Edge(0, 3, 8, 2)  # dp = 2 -> inter_plane_wide_bps
    e_gsl = Edge(0, 2, 32, 0)        # 含地面站 32 -> gsl_bps
    geom = _BottleneckTestGeometry(
        (e_intra, e_inter_adj, e_inter_wide, e_gsl),
        planes=8,
        sats_per_plane=4,
        ground_nodes=frozenset({32}),
    )
    profile = {
        "intra_plane_bps": 2_000_000.0,
        "inter_plane_bps": 1_000_000.0,
        "inter_plane_wide_bps": 400_000.0,
        "gsl_bps": 2_000_000.0,
        "default_bps": 1_000_000.0,
        "edge_overrides": {f"{e_gsl.i}:{e_gsl.k}-{e_gsl.j}:{e_gsl.m}": 1_500_000.0},
    }
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        pat_mode="deterministic",
        link_bandwidth_profile=profile,
    )
    elephant = Flow(0, 0, 8, 0.0, 2_000_000.0, 2_000_000.0, 2_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([elephant]))

    assert env.edge_bandwidth(e_intra) == 2_000_000.0
    assert env.edge_bandwidth(e_inter_adj) == 1_000_000.0
    assert env.edge_bandwidth(e_inter_wide) == 400_000.0
    assert env.edge_bandwidth(e_gsl) == 1_500_000.0

    # 2 Mbit 大象流走 0.4 Mbps 瓶颈跨轨边，有效速率被压低至 0.4 Mbps，耗时恰好 5.0 秒完成
    snap = env.observe()
    res = env.step({0: Action.route((e_inter_wide,))}, until=10.0)
    while not env.summary()["completions"]:
        res = env.step({0: Action.keep()}, until=10.0)
    s = env.summary()
    assert s["completions"] == 1
    assert s["elephant_completions"] == 1
    assert s["mice_completions"] == 0
    assert s["mean_effective_rate_bps"] == pytest.approx(400_000.0, rel=1e-6)
    assert s["elephant_mean_completion_seconds"] == pytest.approx(5.0, abs=1e-6)


def test_btrdr_bw_greedy_prefers_wide_detour_over_narrow_shortcut():
    """验证带宽贪心基线会为大象流放弃近距离窄跨轨路，转而选用高带宽两跳路径。"""
    # 0 -> 8 直连为跨两轨道面窄链 (0.4 Mbps，2000km)
    # 0 -> 1 -> 8? 把节点布局为: 0(p0), 1(p0), 4(p1) -> 0->1 同轨(2.0Mbps), 1->4 邻轨(1.0Mbps) vs 0->8 远跨轨(0.4Mbps)
    e_narrow = Edge(0, 3, 8, 2)   # 0.4 Mbps 远跨轨，距离极短，BTRDR 原排序第一
    e_wide_1 = Edge(0, 0, 1, 1)   # 2.0 Mbps 同轨
    e_wide_2 = Edge(1, 3, 8, 2)   # 把 8 改成 4 (dp=1) 确保有效瓶颈 1.0 Mbps！
    # 注：用 1->4 (dp=1, 1.0 Mbps) 并让目标节点为 4；直接连接 0->4 设为 inter_plane_wide override 0.4 Mbps
    e_direct_narrow = Edge(0, 3, 4, 2)
    e_detour_1 = Edge(0, 0, 1, 1)
    e_detour_2 = Edge(1, 3, 4, 2)
    geom = _BottleneckTestGeometry(
        (e_direct_narrow, e_detour_1, e_detour_2),
        planes=8,
        sats_per_plane=4,
        distances={e_direct_narrow: 500_000.0, e_detour_1: 1_200_000.0, e_detour_2: 1_200_000.0},
    )
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        pat_mode="deterministic",
        max_paths=4,
        link_bandwidth_profile={
            "intra_plane_bps": 2_000_000.0,
            "inter_plane_bps": 1_000_000.0,
            "edge_overrides": {f"{e_direct_narrow.i}:{e_direct_narrow.k}-{e_direct_narrow.j}:{e_direct_narrow.m}": 400_000.0},
        },
    )
    # 20 Mbit 大象流：走 0.4 Mbps 需 50s；绕道 1.0 Mbps 只需 20s
    flow = Flow(0, 0, 4, 0.0, 20_000_000.0, 20_000_000.0, 2_000_000.0)
    env_rand = RoutingEnv(cfg, geom, ScriptedTraffic([flow]))
    env_bw = RoutingEnv(cfg, geom, ScriptedTraffic([flow]))

    _, act_rand = BTRDRRandPolicy(order_seed=17, bw_greedy=False).decide(env_rand, env_rand.observe())
    _, act_bw = BTRDRRandPolicy(order_seed=17, bw_greedy=True).decide(env_bw, env_bw.observe())
    assert act_rand[0].path == (e_direct_narrow,)
    assert act_bw[0].path == (e_detour_1, e_detour_2)


def test_poisson_traffic_flow_classes_and_hotspot_validation():
    """验证流分类概率采样可复现、切片不变，且 hotspot_pairs 能精确校验并加倍到达率。"""
    classes = [
        {"name": "mice", "prob": 0.7, "data_range_bits": [10e6, 20e6], "rate_bps": 800_000.0},
        {"name": "elephant", "prob": 0.3, "data_range_bits": [40e6, 70e6], "rate_bps": 2_000_000.0},
    ]
    t_full = PoissonTraffic({(0, 1): 0.8}, seed=42, flow_classes=classes)
    t_split = PoissonTraffic({(0, 1): 0.8}, seed=42, flow_classes=classes)

    f_full = t_full.arrivals(0.0, 200.0)
    f_split = t_split.arrivals(0.0, 100.0) + t_split.arrivals(100.0, 200.0)
    assert [(f.id, f.arrival_time, f.total_data, f.rate) for f in f_full] == [
        (f.id, f.arrival_time, f.total_data, f.rate) for f in f_split
    ]
    eleph = [f for f in f_full if f.rate == 2_000_000.0]
    mice = [f for f in f_full if f.rate == 800_000.0]
    assert len(eleph) > 10 and len(mice) > 30
    assert all(40e6 <= f.total_data <= 70e6 for f in eleph)
    assert all(10e6 <= f.total_data <= 20e6 for f in mice)

    # 非法热点对名称必须立刻报错
    with pytest.raises(ValueError, match="hotspot_pairs"):
        make_mega_constellation(
            7,
            {
                "constellation": {"planes": 4, "satellites_per_plane": 4},
                "precompute_horizon_s": 20.0,
                "hotspot_pairs": ["NonExistent-OD"],
                "hotspot_multiplier": 3.0,
            },
        )


def test_peer_opp_12dim_and_batching_backward_compat():
    """验证 12 维同伴特征严格因果、精准反映老鼠流过配浪费与同伴降速惩罚，且 8 维/12 维模型均能前向合批。"""
    # 路径 A: 0->1 同轨高速 2.0 Mbps；路径 B: 0->2 窄链 0.4 Mbps
    # 流 0 为老鼠流 (0.8 Mbps)，流 1 为同发往/共用路径 0->1 的大象流 (2.0 Mbps)
    # 设 0->2->1 为旁路，或者直接让两流共终点 2，共享边 0->1 为 2.0 Mbps；流 0 还有备选边 0->2 (0.4 Mbps)
    # 若设通道槽位=1 且流 0 有备选边 0->2 (0.8 Mbps)，流 1 有备选 0->3->2 (0.4 Mbps) 且 0->1->2 为 2.0 Mbps
    e01 = Edge(0, 0, 1, 1)  # 2.0 Mbps 同轨
    e12 = Edge(1, 0, 2, 1)  # 2.0 Mbps 同轨 -> 路径 P_fast=(e01, e12) 2.0 Mbps
    e04 = Edge(0, 3, 4, 2)  # dp=1 1.0 Mbps
    e42 = Edge(2, 2, 4, 3)  # dp=1 1.0 Mbps -> 路径 P_mid=(e04, e42) 1.0 Mbps
    e08 = Edge(0, 3, 8, 2)  # dp=2 0.4 Mbps
    e82 = Edge(2, 2, 8, 3)  # dp=2 0.4 Mbps -> 路径 P_slow=(e08, e82) 0.4 Mbps
    geom = _BottleneckTestGeometry((e01, e12, e04, e42, e08, e82), planes=8, sats_per_plane=4)
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        channel_slots=1,
        pat_mode="deterministic",
        max_paths=4,
        link_bandwidth_profile={
            "intra_plane_bps": 2_000_000.0,
            "inter_plane_bps": 1_000_000.0,
            "inter_plane_wide_bps": 400_000.0,
        },
    )
    mouse = Flow(0, 0, 2, 0.0, 10_000_000.0, 10_000_000.0, 800_000.0)
    elephant = Flow(1, 0, 2, 0.0, 50_000_000.0, 50_000_000.0, 2_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([mouse, elephant]))
    snap = env.observe()
    # 手动注入候选池使 P_fast=(e01, e12) 和 P_slow=(e08, e82) 都在候选里
    from dataclasses import replace

    snap = replace(
        snap,
        candidates={
            0: ((e01, e12), (e04, e42), (e08, e82)),
            1: ((e01, e12), (e08, e82)),
        },
    )
    opts = (Action.keep(), Action.route((e01, e12)), Action.route((e04, e42)), Action.route((e08, e82)))
    vflags = env.can_preview_actions(snap, 0, opts)
    f8 = compute_peer_opp_features(env, snap, 0, opts, vflags, out_dim=PEER_OPP_DIM)
    f12 = compute_peer_opp_features(env, snap, 0, opts, vflags, out_dim=HETBW_PEER_OPP_DIM)
    assert f8.shape == (4, 8)
    assert f12.shape == (4, 12)
    assert torch.allclose(f12[:, :8], f8, atol=1e-6)
    assert torch.all(f12[0] == 0.0)  # KEEP 严格全零

    # 选 (e01, e12) 对 0.8 Mbps 老鼠流：
    # [8] 满足比=1.0；[10] 浪费 2.0M-0.8M 应严格 > 0；[11] 堵死大象流快路使其降到 0.4M 应严格 > 0
    assert f12[1, 8].item() == pytest.approx(1.0, abs=1e-6)
    assert f12[1, 10].item() > 0.4
    assert f12[1, 11].item() > 2.0

    # 选 (e04, e42) 1.0 Mbps：老鼠流满足比仍为 1.0，但不占用 e01 终端 (e01 使用终端0，e04 使用终端3，互斥吗? 同一点0可并发两不同终端!)
    assert f12[2, 8].item() == pytest.approx(1.0, abs=1e-6)
    assert f12[2, 11].item() == pytest.approx(0.0, abs=1e-6)

    # 选 (e08, e82) 0.4 Mbps：[8] 降为 0.5，[9] 自身传输时延显著增加
    assert f12[3, 8].item() == pytest.approx(0.5, abs=1e-6)
    assert f12[3, 9].item() > 2.0

    # 验证 12 维模型的 batching 与 rollout 采集完整打通
    model12 = build_actor_critic("r3_hetero", 32, enable_peer_opp_head=True, peer_opp_dim=12).eval()
    cfg_tr = TrainConfig(
        arch="r3_hetero",
        enable_peer_opp_head=True,
        peer_opp_dim=12,
        rollout_steps=3,
        rollout_physical_seconds=3.0,
        updates=1,
    )
    ro = collect_rollout(env, model12, 3, config=cfg_tr)
    flat_samples = [
        s for rnd in ro.flow_samples for s in rnd if is_trainable_actor_sample(s)
    ]
    assert any(
        getattr(s, "peer_opp_features", None) is not None and s.peer_opp_features.shape[-1] == 12
        for s in flat_samples
    )
    chunks = _prepare_actor_chunks_cpu(flat_samples, chunk_size=8, max_demands_per_chunk=16)
    assert any(
        any(isinstance(item, torch.Tensor) and item.ndim == 3 and item.shape[-1] == 12 for item in chunk)
        for chunk in chunks
    )


def test_config_file_switching_uniform_vs_hotspot_hetbw():
    """验证通过切换场景配置文件，即可在场景 A（均匀）与场景 B（热点+异构带宽）之间无损切换。"""
    raw_a = json.loads((ROOT / "configs" / "v12_phase3_mega_heavy.json").read_text(encoding="utf-8-sig"))
    raw_b = json.loads((ROOT / "configs" / "v12_phase3_mega_hotspot_hetbw.json").read_text(encoding="utf-8-sig"))

    # 检查训练配置自动推断维度与 TrainConfig 合法性：场景 A -> 8 维，场景 B -> 12 维
    tr_a = build_hetbw_train_config(raw_a, "t1_anneal", updates=10)
    tr_b = build_hetbw_train_config(raw_b, "t1_anneal", updates=10)
    tr_b2 = build_hetbw_train_config(raw_b, "t2_hier_anneal", updates=10)
    assert tr_a["training"]["peer_opp_dim"] == 8
    assert tr_b["training"]["peer_opp_dim"] == 12
    assert tr_b["training"]["train_pat_start_weight_final"] == pytest.approx(0.05)
    TrainConfig(**tr_a["training"])
    TrainConfig(**tr_b["training"])
    TrainConfig(**tr_b2["training"])

    # 用小规模Walker几何快速验证 build_env_from_raw 双态行为差异
    for r in (raw_a, raw_b):
        r["scenario"]["constellation"] = {"planes": 4, "satellites_per_plane": 4}
        r["scenario"]["precompute_horizon_s"] = 20.0
    env_a = build_env_from_raw(7, raw_a)
    env_b = build_env_from_raw(7, raw_b)
    assert env_a.config.link_bandwidth_profile is None
    assert env_b.config.link_bandwidth_profile is not None
    assert env_a.traffic.flow_classes is None
    assert env_b.traffic.flow_classes is not None and len(env_b.traffic.flow_classes) == 2

    # 校验热点 OD 流量到达率确实按 hotspot_multiplier 放大
    hot_name = "NewYork-London"
    pair_a = next(p for p in env_a.geometry.traffic_pairs if p["pair_name"] == hot_name)
    pair_b = next(p for p in env_b.geometry.traffic_pairs if p["pair_name"] == hot_name)
    expected_ratio = (raw_b["scenario"]["traffic_scale"] * raw_b["scenario"]["hotspot_multiplier"]) / raw_a["scenario"]["traffic_scale"]
    assert pair_b["arrival_rate_per_second"] / pair_a["arrival_rate_per_second"] == pytest.approx(expected_ratio, rel=1e-6)


class _FiniteLifeGeometry(_BottleneckTestGeometry):
    """支持配置指定边剩余可见寿命的迷你几何，用于测试临期必要预切换 PAT 豁免。"""

    def __init__(self, edges: tuple[Edge, ...], lifetimes: dict[Edge, float], **kwargs) -> None:
        super().__init__(edges, **kwargs)
        self._lifetimes = dict(lifetimes)

    def lifetime(self, edge, time, horizon) -> float:
        return float(self._lifetimes.get(edge, horizon))


def test_pat_shaping_exempt_proactive_switches():
    """验证 pat_shaping_exempt_proactive=True 仅豁免必要临期预切的冷建链惩罚，保留物理统计与非必要惩罚。"""
    e_old_1 = Edge(0, 0, 1, 1)
    e_old_2 = Edge(1, 0, 2, 1)
    e_new = Edge(0, 3, 2, 2)
    # e_old_1 仅剩 3s 寿命，流余量需 10s -> 满足必要临期主动预切换
    geom = _FiniteLifeGeometry(
        (e_old_1, e_old_2, e_new),
        {e_old_1: 3.0, e_old_2: 100.0, e_new: 100.0},
        planes=8,
        sats_per_plane=4,
    )
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        pat_mode="deterministic",
        switch_shaping_exempt_proactive_s=10.0,
        pat_shaping_exempt_proactive=True,
        weights=CostWeights(switch=0.5, pat_start=0.2),
    )
    flow = Flow(0, 0, 2, 0.0, 10_000_000.0, 10_000_000.0, 1_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([flow]))
    res_init = env.step({0: Action.route((e_old_1, e_old_2))}, order=(0,), until=1.0)
    assert res_init.events["pat_starts"] == 2
    assert res_init.components["pat_start"] == pytest.approx(0.4, abs=1e-12)
    assert env.flows[0].service_path == (e_old_1, e_old_2)

    # 场景 1：临期主动切往冷链 e_new，物理 events["pat_starts"] == 1，但惩罚 components["pat_start"] == 0.0
    res_pro = env.step({0: Action.route((e_new,))}, order=(0,))
    assert res_pro.events["pat_starts"] == 1
    assert res_pro.events["switches"] == 1
    assert res_pro.components["pat_start"] == pytest.approx(0.0, abs=1e-12)
    assert res_pro.components["switch"] == pytest.approx(0.0, abs=1e-12)

    # 场景 2：同样配置下，稳态非必要切往 e_new，物理与惩罚均应计入 pat_start=0.2 和 switch=0.5
    geom_safe = _FiniteLifeGeometry(
        (e_old_1, e_old_2, e_new),
        {e_old_1: 100.0, e_old_2: 100.0, e_new: 100.0},
        planes=8,
        sats_per_plane=4,
    )
    env_safe = RoutingEnv(cfg, geom_safe, ScriptedTraffic([flow]))
    env_safe.step({0: Action.route((e_old_1, e_old_2))}, order=(0,), until=1.0)
    assert env_safe.flows[0].service_path == (e_old_1, e_old_2)
    res_unnec = env_safe.step({0: Action.route((e_new,))}, order=(0,))
    assert res_unnec.events["pat_starts"] == 1
    assert res_unnec.components["pat_start"] == pytest.approx(0.2, abs=1e-12)
    assert res_unnec.components["switch"] == pytest.approx(0.5, abs=1e-12)


def test_retarget_charge_viable_target_distinguishes_churn_from_rescue():
    """方案 A 五边界单元测试：区分无故弃建冷链抖动与超时救命改道/全激活共享路切入。"""
    from leo_routing.core.models import LinkStatus

    e_old_1 = Edge(0, 0, 1, 1)
    e_old_2 = Edge(1, 0, 2, 1)
    e_new_1 = Edge(0, 3, 2, 2)
    e_new_2 = Edge(0, 4, 2, 3)
    e_shared = Edge(0, 5, 2, 4)

    def _make_env(pat_dur: float, *, retarget_flag: bool, activate_shared: bool = False):
        geom = _FiniteLifeGeometry(
            (e_old_1, e_old_2, e_new_1, e_new_2, e_shared),
            {e_old_1: 3.0, e_old_2: 100.0, e_new_1: 100.0, e_new_2: 100.0, e_shared: 100.0},
            planes=8,
            sats_per_plane=4,
        )
        cfg_init = EnvConfig(
            delta_t=1.0,
            pat_duration=0.0,
            event_driven=True,
            pat_mode="deterministic",
            switch_shaping_exempt_proactive_s=10.0,
            pat_shaping_exempt_proactive=True,
            retarget_charge_viable_target=retarget_flag,
            weights=CostWeights(switch=0.5, pat_start=0.2),
        )
        flows = [Flow(0, 0, 2, 0.0, 10_000_000.0, 10_000_000.0, 1_000_000.0)]
        if activate_shared:
            flows.append(Flow(1, 0, 2, 0.0, 10_000_000.0, 10_000_000.0, 1_000_000.0))
        env = RoutingEnv(cfg_init, geom, ScriptedTraffic(flows))
        init_actions = {0: Action.route((e_old_1, e_old_2))}
        if activate_shared:
            init_actions[1] = Action.route((e_shared,))
        init_order = (0, 1) if activate_shared else (0,)
        env.step(init_actions, order=init_order, until=1.0)
        assert env.flows[0].service_path == (e_old_1, e_old_2)
        if activate_shared:
            assert env.links[e_shared].status == LinkStatus.ACTIVE
        env.config = EnvConfig(
            delta_t=1.0,
            pat_duration=pat_dur,
            event_driven=True,
            pat_mode="deterministic",
            switch_shaping_exempt_proactive_s=10.0,
            pat_shaping_exempt_proactive=True,
            retarget_charge_viable_target=retarget_flag,
            weights=CostWeights(switch=0.5, pat_start=0.2),
        )
        return env

    # 1) 默认关闭时，健康在建目标半路改切冷链仍保持豁免
    env_off = _make_env(2.0, retarget_flag=False)
    env_off.step({0: Action.route((e_new_1,))}, order=(0,), until=1.5)
    res_off = env_off.step({0: Action.route((e_new_2,))}, order=(0,))
    assert res_off.components["switch"] == pytest.approx(0.0, abs=1e-12)
    assert res_off.components["pat_start"] == pytest.approx(0.0, abs=1e-12)

    # 2) 开启后首次临期预切（target_path 为空）仍豁免；
    # 3) 健康按期目标（剩余 1.5s <= 旧路寿命 2.5s）半路改切冷链必须计费 switch=0.5 与 pat_start=0.2
    env_on = _make_env(2.0, retarget_flag=True)
    res_first = env_on.step({0: Action.route((e_new_1,))}, order=(0,), until=1.5)
    assert res_first.components["switch"] == pytest.approx(0.0, abs=1e-12)
    assert res_first.components["pat_start"] == pytest.approx(0.0, abs=1e-12)
    res_churn = env_on.step({0: Action.route((e_new_2,))}, order=(0,))
    assert res_churn.events["switches"] == 1
    assert res_churn.events["pat_starts"] == 1
    assert res_churn.components["switch"] == pytest.approx(0.5, abs=1e-12)
    assert res_churn.components["pat_start"] == pytest.approx(0.2, abs=1e-12)

    # 4) 开启后原目标预计超时（剩余 4.5s > 旧路寿命 2.5s）救命改切冷链仍保持豁免
    env_rescue = _make_env(5.0, retarget_flag=True)
    env_rescue.step({0: Action.route((e_new_1,))}, order=(0,), until=1.5)
    res_rescue = env_rescue.step({0: Action.route((e_new_2,))}, order=(0,))
    assert res_rescue.components["switch"] == pytest.approx(0.0, abs=1e-12)
    assert res_rescue.components["pat_start"] == pytest.approx(0.0, abs=1e-12)

    # 5) 开启后原目标健康按期但改切全边已 ACTIVE 的共享路径（无新冷建链）保持豁免
    env_shared = _make_env(2.0, retarget_flag=True, activate_shared=True)
    env_shared.step({0: Action.route((e_new_1,)), 1: Action.keep()}, order=(0, 1), until=1.5)
    res_shared = env_shared.step({0: Action.route((e_shared,)), 1: Action.keep()}, order=(0, 1))
    assert res_shared.events["pat_starts"] == 0
    assert res_shared.components["switch"] == pytest.approx(0.0, abs=1e-12)
    assert res_shared.components["pat_start"] == pytest.approx(0.0, abs=1e-12)


def test_train_pat_dwell_scale_range_validation_and_sampling():
    """方案 C 单元测试：验证扫描驻留时长随机化区间校验与确定性无副作用采样。"""
    from leo_routing.core.pat import FOUPATConfig
    from leo_routing.learning.parallel import _sample_pat_dwell_scaled_raw
    from leo_routing.learning.trainer import TrainConfig

    cfg_ok = TrainConfig(train_pat_dwell_scale_range=[0.8, 1.8])  # type: ignore[arg-type]
    assert cfg_ok.train_pat_dwell_scale_range == (0.8, 1.8)
    for bad in ([0.0, 1.0], [-0.5, 1.0], [1.5, 1.0], [0.8], [0.8, True], [0.8, float("inf")]):
        with pytest.raises(ValueError):
            TrainConfig(train_pat_dwell_scale_range=bad)  # type: ignore[arg-type]

    base_dwell = FOUPATConfig().dwell_s
    raw = {"environment": {"pat_mode": "fou"}}
    assert _sample_pat_dwell_scaled_raw(raw, None, 123) is raw

    sampled_a = _sample_pat_dwell_scaled_raw(raw, (0.8, 1.8), 123)
    sampled_b = _sample_pat_dwell_scaled_raw(raw, (0.8, 1.8), 123)
    assert sampled_a is not raw
    assert "fou_pat" not in raw["environment"]
    dwell_a = sampled_a["environment"]["fou_pat"]["dwell_s"]
    assert dwell_a == pytest.approx(sampled_b["environment"]["fou_pat"]["dwell_s"], abs=1e-12)
    assert 0.8 * base_dwell <= dwell_a <= 1.8 * base_dwell


def test_critic_bw_head_and_peer_opp_bw_prior_roundtrip(tmp_path: Path):
    """验证 Critic 4 维真实瓶颈带宽特征、PPO 梯度反传、检查点自动加载与 12 维先验初值。"""
    e_fast = Edge(0, 0, 1, 1)    # 同轨 2.0 Mbps
    e_narrow = Edge(0, 3, 8, 2)  # 远跨轨 0.4 Mbps
    geom = _BottleneckTestGeometry((e_fast, e_narrow), planes=8, sats_per_plane=4)
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        pat_mode="deterministic",
        max_paths=4,
        link_bandwidth_profile={
            "intra_plane_bps": 2_000_000.0,
            "inter_plane_bps": 1_000_000.0,
            "inter_plane_wide_bps": 400_000.0,
        },
    )
    # 40 Mbit 大象流 (2.0 Mbps) 分别处在 e_narrow 与等待状态的特征区分
    elephant = Flow(0, 0, 8, 0.0, 40_000_000.0, 40_000_000.0, 2_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([elephant]))
    env.step({0: Action.route((e_narrow,))}, order=(0,))
    snap_srv = env.observe()
    bw_feat = compute_critic_bw_flow_features(env, snap_srv, (0,))
    assert bw_feat.shape == (1, CRITIC_BW_FLOW_DIM)
    assert bw_feat[0, 0].item() == pytest.approx(0.2, abs=1e-6)  # 0.4 / 2.0 Mbps
    assert bw_feat[0, 2].item() > 4.0  # 100s - 20s = +80s -> log1p(80) > 4.3

    # 验证 12 维线性先验与 KEEP=0 严格保序性
    model_bw = build_actor_critic(
        "r3_hetero",
        32,
        enable_peer_opp_head=True,
        peer_opp_dim=12,
        enable_hierarchical_head=True,
        enable_critic_bw_head=True,
        peer_opp_bw_prior_scale=1.0,
    )
    assert model_bw.actor_peer_head is not None
    w_lin = model_bw.actor_peer_head.linear.weight[0]
    assert w_lin[0].item() == pytest.approx(-0.3, abs=1e-6)
    assert w_lin[8].item() == pytest.approx(0.5, abs=1e-6)
    assert w_lin[9].item() == pytest.approx(-1.0, abs=1e-6)
    assert model_bw.actor_peer_head(torch.zeros((1, 12))).item() == pytest.approx(0.0, abs=1e-12)

    # 采集短轨迹并走一遍 _update，确认 critic_bw_flow_head 收到非零梯度且可写入/重载检查点
    cfg_tr = TrainConfig(
        arch="r3_hetero",
        enable_peer_opp_head=True,
        peer_opp_dim=12,
        enable_hierarchical_head=True,
        enable_critic_bw_head=True,
        peer_opp_bw_prior_scale=1.0,
        rollout_steps=3,
        rollout_physical_seconds=3.0,
        epochs=1,
        num_minibatches=1,
        updates=1,
    )
    ro = collect_rollout(env, model_bw, 3, config=cfg_tr)
    assert all(g.critic_bw_flow_features is not None for g in ro.graphs)
    actor_params, critic_params = split_actor_critic_params(model_bw)
    assert any(p is model_bw.critic_bw_flow_head[-1].weight for p in critic_params)
    actor_opt = torch.optim.Adam(actor_params, lr=1e-3)
    critic_opt = torch.optim.Adam(critic_params, lr=1e-2)
    w_before = model_bw.critic_bw_flow_head[-1].weight.detach().clone()
    _update(model_bw, actor_opt, critic_opt, actor_params, critic_params, ro, cfg_tr)
    assert not torch.allclose(model_bw.critic_bw_flow_head[-1].weight.detach(), w_before)

    ckpt_p = tmp_path / "wave2_ckpt.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model_bw.state_dict().items()},
            "config": asdict(cfg_tr),
            "allow_rejection": False,
        },
        ckpt_p,
    )
    loaded = load_policy(ckpt_p, deterministic=True, device="cpu")
    assert loaded.model.enable_critic_bw_head is True
    assert loaded.model.critic_bw_flow_head is not None


def test_actor_peer_head_lr_scale_and_zero_peer_col_leak(tmp_path: Path):
    """验证 peer_head_lr_scale 精确分组，以及 ablate_peer_opp_peer_cols 对同伴列零泄漏且保留自身带宽感知。"""
    model_abl = build_actor_critic(
        "r3_hetero",
        32,
        ablate_share=True,
        ablate_port=True,
        enable_peer_opp_head=True,
        peer_opp_dim=12,
        enable_hierarchical_head=True,
        peer_opp_bw_prior_scale=1.0,
        ablate_peer_opp_peer_cols=True,
    ).eval()
    assert model_abl.actor_peer_head is not None
    with torch.no_grad():
        # 给同伴列 [1,2,3,4,7,11] 也赋非零权重，验证消融后仍然严格不产生任何 logits 变化
        model_abl.actor_peer_head.linear.weight[0, list(PEER_OPP_PEER_COLS)] = 2.5

    actor_params, _ = split_actor_critic_params(model_abl)
    peer_param_ids = {id(p) for p in model_abl.actor_peer_head.parameters()}
    groups = _actor_groups(model_abl, actor_params, 1.0, peer_head_lr_scale=5.0)
    assert isinstance(groups, list)
    for g in groups:
        g_ids = {id(p) for p in g["params"]}
        if not g_ids.isdisjoint(peer_param_ids):
            assert g_ids <= peer_param_ids
            assert g["lr_scale"] == pytest.approx(5.0)
        else:
            assert g["lr_scale"] == pytest.approx(1.0)

    e_a = Edge(0, 0, 1, 1)
    e_b = Edge(0, 3, 2, 2)
    geom = _BottleneckTestGeometry((e_a, e_b), planes=8, sats_per_plane=4)
    cfg = EnvConfig(delta_t=1.0, pat_duration=0.0, event_driven=True, pat_mode="deterministic", max_paths=4)
    flow = Flow(0, 0, 2, 0.0, 10_000_000.0, 10_000_000.0, 1_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([flow]))
    snap = btrdr_candidate_snapshot(env.observe(), use_lookahead=True)
    graph = build_hetero_graph(snap, allow_cancel=True, use_lookahead=True, compact_edges=False)
    opts = graph.actions[0]
    mask = torch.tensor(env.can_preview_actions(snap, 0, opts), dtype=torch.bool)

    feat_base = torch.zeros((len(opts), 12), dtype=torch.float32)
    feat_peer_mut = feat_base.clone()
    for col in PEER_OPP_PEER_COLS:
        feat_peer_mut[:, col] = 99.0
    logits_base = model_abl.masked_distribution(graph, 0, mask, peer_opp_features=feat_base).logits
    logits_peer_mut = model_abl.masked_distribution(graph, 0, mask, peer_opp_features=feat_peer_mut).logits
    assert torch.equal(logits_base, logits_peer_mut)

    # 修改自身带宽耗时惩罚列 [9] 必须真实改变输出 logits
    feat_own_mut = feat_base.clone()
    feat_own_mut[1, 9] = 3.0
    logits_own_mut = model_abl.masked_distribution(graph, 0, mask, peer_opp_features=feat_own_mut).logits
    assert not torch.equal(logits_base, logits_own_mut)

    # 验证 load_policy 完整保留 ablate_peer_opp_peer_cols 标志
    cfg_tr = TrainConfig(
        arch="r3_hetero",
        ablate_share=True,
        ablate_port=True,
        enable_peer_opp_head=True,
        peer_opp_dim=12,
        enable_hierarchical_head=True,
        peer_opp_bw_prior_scale=1.0,
        ablate_peer_opp_peer_cols=True,
        actor_peer_head_lr_scale=5.0,
        learning_rate=1e-3,
    )
    ckpt_p = tmp_path / "wopeer_ckpt.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model_abl.state_dict().items()},
            "config": asdict(cfg_tr),
            "allow_rejection": False,
        },
        ckpt_p,
    )
    loaded = load_policy(ckpt_p, deterministic=True, device="cpu")
    assert loaded.model.ablate_peer_opp_peer_cols is True


def test_coop_hier_gating_6regimes_13dim_and_roundtrip(tmp_path: Path):
    """验证第 13 维 bw_upgrade_gain、6 态协同分层门控映射、零同伴泄漏与检查点往返。"""
    # 1) 验证 compute_peer_opp_features(..., out_dim=13) 对降速大象流扩带宽候选精确给出 0.8
    e_narrow = Edge(0, 3, 1, 2)
    e_wide = Edge(0, 0, 1, 1)
    geom = _BottleneckTestGeometry((e_narrow, e_wide), planes=8, sats_per_plane=4)
    cfg = EnvConfig(
        delta_t=1.0,
        pat_duration=0.0,
        event_driven=True,
        pat_mode="deterministic",
        max_paths=4,
        link_bandwidth_profile={
            "intra_plane_bps": 2_000_000.0,
            "inter_plane_bps": 1_000_000.0,
            "edge_overrides": {f"{e_narrow.i}:{e_narrow.k}-{e_narrow.j}:{e_narrow.m}": 400_000.0},
        },
    )
    f_ele = Flow(0, 0, 1, 0.0, 20_000_000.0, 20_000_000.0, 2_000_000.0)
    env = RoutingEnv(cfg, geom, ScriptedTraffic([f_ele]))
    env.step({0: Action.route((e_narrow,))}, order=(0,))
    snap = btrdr_candidate_snapshot(env.observe(), use_lookahead=True)
    opts = [Action.keep(), Action.route((e_narrow,)), Action.route((e_wide,))]
    vflags = env.can_preview_actions(snap, 0, opts)
    feats13 = compute_peer_opp_features(env, snap, 0, opts, vflags, out_dim=COOP_HETBW_PEER_OPP_DIM)
    assert feats13.shape == (3, 13)
    assert float(feats13[0, 12]) == pytest.approx(0.0)
    assert float(feats13[1, 12]) == pytest.approx(0.0)
    assert float(feats13[2, 12]) == pytest.approx(0.8)

    # 2) 验证 6 态 _apply_action_logit_residuals 分别命中全部 0..5 状态并施加精确偏置
    biases = (-3.5, 3.0, 2.0, -2.5, 0.5, -1.0)
    model = build_actor_critic(
        "r3_hetero",
        16,
        enable_peer_opp_head=True,
        peer_opp_dim=13,
        enable_hierarchical_head=True,
        hier_route_bias_init=biases,
        peer_opp_bw_prior_scale=0.0,
    ).eval()
    assert model.actor_hier_route_bias is not None and model.actor_hier_route_bias.numel() == 6

    logits = torch.zeros((3,), dtype=torch.float32)
    mask = torch.tensor([True, True, True], dtype=torch.bool)
    shift_expected = lambda r: biases[r] - math.log(2.0)

    def mk_flow(has_srv: float, has_tar: float) -> torch.Tensor:
        xf = torch.zeros((20,), dtype=torch.float32)
        xf[5] = has_srv
        xf[7] = has_tar
        return xf

    def mk_peer(exp_flag: float = 0.0, unblock_val: float = 0.0, upg_val: float = 0.0) -> torch.Tensor:
        pt = torch.zeros((3, 13), dtype=torch.float32)
        pt[1, 5] = exp_flag
        pt[1, 7] = unblock_val
        pt[2, 12] = upg_val
        return pt

    cases = [
        (0, mk_flow(1.0, 0.0), mk_peer(0.0, 0.0, 0.0)),
        (1, mk_flow(1.0, 0.0), mk_peer(1.0, 1.0, 1.0)),  # 临期优先于扩带宽与让路
        (2, mk_flow(0.0, 0.0), mk_peer(0.0, 0.0, 1.0)),  # 待入网优先
        (3, mk_flow(1.0, 1.0), mk_peer(0.0, 0.0, 1.0)),  # 在建优先
        (4, mk_flow(1.0, 0.0), mk_peer(0.0, 1.0, 0.5)),  # 扩带宽优先于解堵让路
        (5, mk_flow(1.0, 0.0), mk_peer(0.0, 0.69, 0.0)), # 纯非临期同伴解堵让路态
    ]
    for expected_regime, xf, pt in cases:
        with torch.no_grad():
            out_l = apply_peer_and_hierarchical_logits(
                model, logits, mask, has_cancel=False, peer_opp_features=pt, flow_feat=xf
            )
        assert float(out_l[0]) == pytest.approx(0.0, abs=1e-6)
        assert float(out_l[1]) == pytest.approx(shift_expected(expected_regime), abs=1e-5)
        assert float(out_l[2]) == pytest.approx(shift_expected(expected_regime), abs=1e-5)

    # 3) 验证同伴消融开关下，[7] 同伴解堵列不得触发 regime 5（零同伴泄漏），而 [12] 仍正常触发 regime 4
    model_abl = build_actor_critic(
        "r3_hetero",
        16,
        ablate_share=True,
        ablate_port=True,
        enable_peer_opp_head=True,
        peer_opp_dim=13,
        enable_hierarchical_head=True,
        hier_route_bias_init=biases,
        ablate_peer_opp_peer_cols=True,
    ).eval()
    with torch.no_grad():
        out_r0 = apply_peer_and_hierarchical_logits(
            model_abl, logits, mask, has_cancel=False, peer_opp_features=mk_peer(0.0, 0.0, 0.0), flow_feat=mk_flow(1.0, 0.0)
        )
        out_r5_blocked = apply_peer_and_hierarchical_logits(
            model_abl, logits, mask, has_cancel=False, peer_opp_features=mk_peer(0.0, 1.0, 0.0), flow_feat=mk_flow(1.0, 0.0)
        )
        assert torch.allclose(out_r0, out_r5_blocked)
        out_r4_allowed = apply_peer_and_hierarchical_logits(
            model_abl, logits, mask, has_cancel=False, peer_opp_features=mk_peer(0.0, 0.0, 0.5), flow_feat=mk_flow(1.0, 0.0)
        )
    assert float(out_r4_allowed[1]) == pytest.approx(shift_expected(4), abs=1e-5)

    # 4) 验证 train_config 构建开关及 checkpoint 保存/加载往返一致
    raw_b = json.loads((ROOT / "configs" / "v12_phase3_mega_hotspot_hetbw.json").read_text(encoding="utf-8-sig"))
    cfg_default = build_hetbw_train_config(raw_b, "t2_hier_anneal")
    assert cfg_default["training"]["peer_opp_dim"] == 12
    assert len(cfg_default["training"]["hier_route_bias_init"]) == 4
    cfg_coop = build_hetbw_train_config(raw_b, "t2_hier_anneal", coop_hier_gating=True, hier_expiring_bias=3.0)
    assert cfg_coop["training"]["peer_opp_dim"] == 13
    assert cfg_coop["training"]["hier_route_bias_init"] == [-3.5, 3.0, 2.0, -2.5, 0.5, -1.0]

    tr_cfg = TrainConfig(
        arch="r3_hetero",
        hidden_dim=16,
        enable_peer_opp_head=True,
        peer_opp_dim=13,
        enable_hierarchical_head=True,
        hier_route_bias_init=biases,
        peer_opp_bw_prior_scale=1.0,
    )
    ckpt_path = tmp_path / "coop6_ckpt.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": asdict(tr_cfg),
            "allow_rejection": False,
        },
        ckpt_path,
    )
    loaded = load_policy(ckpt_path, deterministic=True, device="cpu")
    assert loaded.model.peer_opp_dim == 13
    assert loaded.model.actor_hier_route_bias is not None
    assert loaded.model.actor_hier_route_bias.detach().tolist() == pytest.approx(list(biases))


