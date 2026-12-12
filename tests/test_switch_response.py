"""用最小张量和路径核查离线探针的计费口径、输出精度与权重隔离。"""
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch

from leo_routing.core.models import Action, Edge


probe = runpy.run_path(str(Path(__file__).parents[1] / "scripts/probe_switch_response.py"))


def test_new_route_only_when_served():
    # 改路只计在服流设立不同目标路径的指令。初次接入和将现有候选重新选一遍都不计。
    service, target, alternative = [(Edge(0, i, 1, i),) for i in range(3)]
    actions = [Action.keep(), Action.cancel(), Action.route(service), Action.route(target),
               Action.route(alternative)]
    flow = SimpleNamespace(service_path=service, target_path=target)
    assert probe["changed_route_mask"](flow, actions) == [False, False, False, False, True]
    flow.service_path = None
    assert not any(probe["changed_route_mask"](flow, actions))


def test_fp32_hook_preserves_small_signal():
    # 构造大偏置下相差 1 的两个值。FP32 末层应保留差异，移除钩子后不能改变原网络。
    layer = torch.nn.Linear(1, 1)
    with torch.no_grad():
        layer.weight.fill_(1.)
        layer.bias.fill_(-8200.)
        x = torch.tensor([[0.], [1.]])
        original = layer(x)
        # 两个不同的估值会落入同一 BF16 舍入区间。只转换已经产生的输出无法恢复差值。
        assert original.unique().numel() == 2
        assert original.bfloat16().float().unique().numel() == 1
        handle = layer.register_forward_hook(probe["readout_fp32"])
        try:
            assert torch.equal(layer(x), original)
            assert torch.equal(probe["readout_fp32"](layer, (x.bfloat16(),),
                                                       original.bfloat16()), original)
        finally:
            handle.remove()
        assert torch.equal(layer(x), original)
