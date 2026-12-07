"""验证多未来回放只改变决策后的外生随机量，且按历史业务编号继续生成。"""
from pathlib import Path

from leo_routing.core.config import EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Edge
from leo_routing.scenario.traffic import PoissonTraffic
from test_environment import TestGeometry


def test_future_resampling_preserves_observed_prefix(monkeypatch):
    # 脚本目录也是服务器 CLI 的导入根；测试调用正式的未来构造函数。
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cf_multifuture import future_env

    env = RoutingEnv(EnvConfig(event_driven=True, delta_t=2.0),
                     TestGeometry([Edge(0, 0, 1, 0)]), PoissonTraffic({(0, 1):10.0}))
    env.step({})
    before = list(env._arrivals)
    assert before and env._seen_ids
    original_seed = env._seed
    a, sig_a = future_env(env, 101)
    b, sig_b = future_env(env, 101)
    c, sig_c = future_env(env, 102)
    assert sig_a == sig_b and sig_a != sig_c
    assert a._seed == b._seed and a._seed != c._seed
    assert env._seed == original_seed and list(env._arrivals) == before
    assert a.flows == env.flows and a._seen_ids == env._seen_ids
    assert a._arrivals[0].id == max(env._seen_ids) + 1
    assert all(f.arrival_time > env.time for f in a._arrivals)
