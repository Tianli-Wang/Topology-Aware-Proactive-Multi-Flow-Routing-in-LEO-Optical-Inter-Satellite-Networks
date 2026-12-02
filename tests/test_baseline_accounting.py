"""避免把被动恢复计成主动切换，并验证统一 BTRDR 与前瞻屏蔽边界。"""

from leo_routing.baseline.btrdr_rand import BTRDRRandPolicy, make_policy
from leo_routing.core.candidates import btrdr_candidate_snapshot
from leo_routing.core.config import EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Action, Edge, Flow
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.scenario.traffic import ScriptedTraffic


def test_recovery_after_geometry_loss_does_not_count_as_proactive_switch():
    original, replacement = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    geometry = ContactPlan((0, 1), (Contact(original, windows=((0., 1.),)), Contact(replacement)))
    env = RoutingEnv(EnvConfig(delta_t=1., pat_duration=0.), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.step({0: Action.route((original,))})
    assert env.flows[0].service_path is None and env.flows[0].ever_served
    recovered = env.step({0: Action.route((replacement,))})
    assert recovered.events['switches'] == 0
    assert recovered.components['switch'] == 0
    assert env.flows[0].service_path == (replacement,)


def test_active_reroute_still_counts_one_proactive_switch():
    first, second = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    geometry = ContactPlan((0, 1), (Contact(first), Contact(second)))
    env = RoutingEnv(EnvConfig(pat_duration=0.), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.step({0: Action.route((first,))})
    assert env.step({0: Action.route((second,))}).events['switches'] == 1


def test_btrdr_rand_does_not_require_env_candidate_precomputation():
    edge = Edge(0, 0, 1, 0)
    geometry = ContactPlan((0, 1), (Contact(edge),))
    env = RoutingEnv(EnvConfig(pat_duration=0., generate_candidates=False), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 1., 1., 1.))
    snapshot = env.observe()
    assert snapshot.candidates == {} and edge in snapshot.links
    result = make_policy('btrdr_rand').step(env, snapshot)
    assert result.events['completions'] == 1


def test_btrdr_no_lookahead_does_not_read_future_lifetime():
    """用不可读取的预测表验证 use_lookahead=False 严格不访问 future_lifetime。"""
    class NoForecast(dict):
        def get(self, *args):
            raise AssertionError('关闭前瞻后不应读取未来寿命')

        def __getitem__(self, key):
            raise AssertionError('关闭前瞻后不应读取未来寿命')

    old, alternative = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    geometry = ContactPlan((0, 1), (Contact(old, 10.), Contact(alternative, 1.)))
    env = RoutingEnv(EnvConfig(delta_t=3., pat_duration=1., light_speed=1.), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.step({0: Action.route((old,))})
    snapshot = env.observe()
    snapshot.future_lifetime = NoForecast()
    cand_snap = btrdr_candidate_snapshot(snapshot, use_lookahead=False)
    assert cand_snap.candidates[0]
    order, actions = BTRDRRandPolicy(use_lookahead=False).decide(env, cand_snap)
    assert order == (0,) and 0 in actions
