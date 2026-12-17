"""仅用手工快照测试诊断记录器，不启动仿真和策略。"""

import io
import json
from types import SimpleNamespace as Obj

from leo_routing.core.models import Edge, LinkStatus
from leo_routing.learning.resource_replay import ResourceReplay


def test_conflict_requires_all_paths_blocked():
    """一路端口冲突、一路满槽时记录两项证据，有可行绕行时不应将共享误报为受阻。"""
    writer = ResourceReplay(io.StringIO())
    held, full = Edge(1, 0, 2, 1), Edge(2, 2, 3, 3)
    other, free = Edge(1, 0, 4, 1), Edge(4, 2, 5, 0)
    snap = Obj(time=1, occupied_slots={held: 1, full: 4}, occupied_terminals=None,
               channel_slots=4, flows={7: Obj(service_path=None, target_path=None)})
    writer.baseline(snap, 7, [(other,), (full,)], [])
    assert writer.blocked[7] == [((1, 0, 2, 1), 'port'), ((2, 2, 3, 3), 'full')]
    snap.time = 2
    writer.learned(snap, 7, [Obj(path=(full,)), Obj(path=(free,))], [False, True], 1, None)
    assert not writer.blocked


def test_preparation_does_not_transmit():
    """预留的新链路尚在建链，只有旧链路贡献交付速率，实际倒计时不使用固定配置。"""
    stream = io.StringIO()
    writer = ResourceReplay(stream)
    old, new = Edge(1, 0, 2, 1), Edge(1, 1, 2, 2)
    flow = Obj(id=1, source=1, destination=2, service_path=(old,), target_path=(new,))
    env = Obj(flows={1: flow}, channel_slots=4, time=3.25, _occupied={old, new},
              links={old: Obj(status=LinkStatus.ACTIVE), new: Obj(status=LinkStatus.PAT, remaining_pat=.125)},
              _pat_started={new: 3}, edge_bandwidth=lambda e: 1000,
              path_effective_rate=lambda f, path: 800 if path == (old,) else 0)
    writer.capture(env, .125)
    data = json.loads(stream.getvalue())
    assert data['flows'][0]['bps'] == 800
    assert data['pat'] == [[[1, 1, 2, 2], 3, 3.375]]
    assert len(data['added']) == 2
