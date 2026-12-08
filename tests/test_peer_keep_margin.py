"""检验主动 KEEP 阈值边界，以及成本拆分覆盖后到业务和失路流。"""

from pathlib import Path
from types import SimpleNamespace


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
