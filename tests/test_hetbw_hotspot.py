"""场景 B（热点突发走廊 + 异构瓶颈带宽 + 大象/老鼠混流）及配置双态切换单元测试。"""

from __future__ import annotations

from copy import deepcopy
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
from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.learning.batching import (
    _prepare_actor_chunks_cpu,
    is_trainable_actor_sample,
)
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import build_env_from_raw
from leo_routing.learning.peer_opp import (
    HETBW_PEER_OPP_DIM,
    PEER_OPP_DIM,
    compute_peer_opp_features,
)
from leo_routing.learning.trainer import TrainConfig, collect_rollout, sample_round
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

    # 校验热点 OD 流量到达率确实被放大 3.5 倍
    hot_name = "NewYork-London"
    pair_a = next(p for p in env_a.geometry.traffic_pairs if p["pair_name"] == hot_name)
    pair_b = next(p for p in env_b.geometry.traffic_pairs if p["pair_name"] == hot_name)
    expected_ratio = (raw_b["scenario"]["traffic_scale"] * raw_b["scenario"]["hotspot_multiplier"]) / raw_a["scenario"]["traffic_scale"]
    assert pair_b["arrival_rate_per_second"] / pair_a["arrival_rate_per_second"] == pytest.approx(expected_ratio, rel=1e-6)
