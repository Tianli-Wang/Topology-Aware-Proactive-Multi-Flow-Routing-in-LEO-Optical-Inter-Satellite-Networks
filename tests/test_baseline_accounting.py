"""避免把被动恢复计成主动切换，并验证不预建Actor候选的基线模式。"""

from leo_routing.baseline.baselines import make_policy
from leo_routing.core.config import EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.scenario.geometry import Contact, ContactPlan
from leo_routing.core.models import Action, Edge, Flow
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


def test_main_baseline_does_not_require_actor_candidate_precomputation():
    edge = Edge(0, 0, 1, 0)
    geometry = ContactPlan((0, 1), (Contact(edge),))
    env = RoutingEnv(EnvConfig(pat_duration=0., generate_candidates=False), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 1., 1., 1.))
    snapshot = env.observe()
    assert snapshot.candidates == {} and edge in snapshot.links
    result = env.step(make_policy('persistent_shortest').select(snapshot))
    assert result.events['completions'] == 1


def test_bbm_compares_switch_cost_against_still_active_old_route():
    """保持旧路只花1秒代理传播成本，不能错把它当成还需2秒PAT。"""
    old, alternative = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    geometry = ContactPlan((0, 1), (Contact(old, 1.), Contact(alternative, .9)))
    env = RoutingEnv(EnvConfig(delta_t=3., pat_duration=2., light_speed=1.,
                                switch_protocol='break_before_make'), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.step({0: Action.route((old,))})
    assert make_policy('centralized_greedy').select(env.observe())[0] == Action.keep()


def test_current_state_baselines_cannot_read_prediction_mapping():
    """用不可读取的预测表验证非预测策略的信息边界，而非仅改变寿命数值。"""
    class NoForecast(dict):
        def get(self, *args):
            raise AssertionError('当前状态基线不应读取未来寿命')

        def __getitem__(self, key):
            raise AssertionError('当前状态基线不应读取未来寿命')

    old, alternative = Edge(0, 0, 1, 0), Edge(0, 1, 1, 1)
    geometry = ContactPlan((0, 1), (Contact(old, 10.), Contact(alternative, 1.)))
    env = RoutingEnv(EnvConfig(delta_t=3., pat_duration=1., light_speed=1.), geometry, ScriptedTraffic())
    env.add_flow(Flow(0, 0, 1, 0., 100., 100., 1.))
    env.step({0: Action.route((old,))})
    snapshot = env.observe()
    snapshot.future_lifetime = NoForecast()
    for name in ('shortest', 'persistent_shortest', 'delay_bounded', 'pat_aware', 'centralized_greedy'):
        make_policy(name).select(snapshot)
