"""检验主动 KEEP 阈值边界，以及成本拆分覆盖后到业务和失路流。"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from leo_routing.core.models import Edge


def test_keep_margin_filters_only_active_abstention(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_peer_keep_margin import gated, keep_margin

    x = [[1.0, 30.0], [11.0, 0.0], [2.0, 0.0]]
    margin = keep_margin(x, 1)
    # 等于阈值也保留 BTRDR；改走其他路仍由原有排序决定。
    assert margin == 20.0
    assert gated(1, "KEEP", margin, 20.0) == 0
    assert gated(1, "KEEP", margin, 19.0) == 1
    assert gated(2, "CAND_2", -100.0, 20.0) == 2


def test_replay_attributes_cost_without_double_counting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import validate_peer_keep_margin as mod

    # 读取积分前服务状态：A 在等待、B 中断、旁路流在服务，随后有新流进入。
    def flow(fid, service, served):
        return SimpleNamespace(id=fid, service_path=service, ever_served=served)

    def branch(env, *args, observer, **kwargs):
        env.flows = {
            1: flow(1, None, False),
            2: flow(2, None, True),
            3: flow(3, (1,), True),
        }
        observer(env, 2.0)
        env.flows = {3: env.flows[3], 4: flow(4, None, False)}
        observer(env, 3.0)
        return dict(c_60=10.0, wait_60=5.0, int_60=2.0)

    monkeypatch.setattr(mod.cf, "run_counterfactual_branch", branch)
    env = SimpleNamespace(
        config=SimpleNamespace(weights=SimpleNamespace(waiting=1.0, interruption=2.0))
    )
    out = mod.replay(env, None, (), 0, {}, 1, [2], None)
    assert out == dict(
        total=10.0,
        focal_waiting=2.0,
        focal_interruption=0.0,
        peers_waiting=0.0,
        peers_interruption=2.0,
        other_waiting=3.0,
        other_interruption=0.0,
        other_cost_terms=1.0,
    )


def test_service_window_distinguishes_completion_loss_and_pat_timeout():
    from leo_routing.learning.peer_service_preview import service_window

    # 刚好传完不算中断，PAT 恰好赶不上失效也没有在服区间。
    assert service_window(2, 6, 4, 60) == (2, 6, False)
    assert service_window(2, 6, 5, 60) == (2, 6, True)
    assert service_window(6, 6, 5, 60) == (6, 6, False)
    assert service_window(57, 65, 9, 60) == (57, 60, False)


def test_preview_releases_last_slot_when_route_expires(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cf_same_edge_slots import fixture, snap_with_routes
    from leo_routing.core.models import Action
    from leo_routing.learning.peer_service_preview import preview_cost

    env, routes = fixture(3, None)
    w = snap_with_routes(env, routes)
    action = Action.route(routes[0][0])
    _, before = preview_cost(env, w, 0, [1], action)
    # A 的独占首跳先失效，同边瓶颈本身仍可用。B 应在失效时获得末槽。
    changed = replace(w, future_lifetime={**w.future_lifetime, action.path[0]: 5.0})
    _, after = preview_cost(env, changed, 0, [1], action)
    assert before[1]["wait"] == 12.0
    assert after[1]["wait"] == 5.0
    assert after[0]["breaks"] and after[0]["interruption"] > 0
    assert not env.flows[0].target_path and not w.flows[1].target_path


def test_terminal_expansion_includes_other_edges_and_preserves_order():
    from leo_routing.learning.peer_service_preview import terminal_peers

    shared = Edge(1, 0, 3, 0)
    competitor = Edge(1, 0, 4, 0)
    independent = Edge(1, 1, 4, 1)
    candidates = {
        1: [(shared,)],
        2: [(competitor,)],
        3: [(independent,)],
        4: [(competitor,)],
        5: [(competitor,)],
    }
    flows = dict(
        (fid, SimpleNamespace(service_path=None, target_path=None))
        for fid in candidates
    )
    flows[4].target_path = (competitor,)
    flows[5].service_path = (competitor,)
    work = SimpleNamespace(candidates=candidates, flows=flows)
    # 流 2 用不同物理边却争同一端口。流 3 只共享卫星编号，4、5 已有路。
    assert terminal_peers(work, (2, 3, 4, 1, 5), [(shared,)], [1]) == [2, 1]
