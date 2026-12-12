"""只用小张量检查 Heavy 基线的数值路径、滞后统计和学习率分组。"""
import json
from pathlib import Path
import runpy

import pytest
import torch

from leo_routing.learning.hetero_model import _value_readout
from leo_routing.learning.parallel import _actor_groups, _history_scale
from leo_routing.learning.trainer import TrainConfig


def test_readout_precision_backward():
    # 偏置很大时 BF16 会抹去相差 1 的预测，单精度读出仍须可反传到隐藏层。
    head = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(1, 1))
    with torch.no_grad():
        head[-1].weight.fill_(1)
        head[-1].bias.fill_(-8333)
    x = torch.tensor([[1.], [2.]], requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _value_readout(head, x, False).unique().numel() == 1
        pred = _value_readout(head, x, True)
    assert pred.dtype == torch.float32
    assert pred.diff(dim=0).item() == 1
    pred.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_lagged_advantage():
    # 本批即使突然变大，也只能用上一批的统计量进行缩放，不减当前片段均值。
    group = {}
    with pytest.raises(ValueError):
        _history_scale(torch.ones(2), group, True)
    _history_scale(torch.tensor([-2., 2.]), group, False)
    out = _history_scale(torch.tensor([10., 10.]), group, True)
    torch.testing.assert_close(out, torch.tensor([5., 5.]))
    assert group["advantage_ms"] == pytest.approx(13.6)


@pytest.mark.parametrize("ratio", [0., 0.1, 1.])
def test_encoder_groups(ratio):
    # 校验编码器单独缩放、打分头保持原速，参数列表顺序不变以兼容历史诊断。
    model = torch.nn.Module()
    model.actor_encoder = torch.nn.Linear(2, 2)
    model.head = torch.nn.Linear(2, 1)
    params = list(model.parameters())
    opt = torch.optim.Adam(_actor_groups(model, params, ratio))
    assert [id(p) for g in opt.param_groups for p in g["params"]] == list(map(id, params))
    assert opt.param_groups[0].get("lr_scale", 1) == ratio
    assert opt.param_groups[-1].get("lr_scale", 1) == 1


def test_config_validation():
    # 老配置兼容，互相矛盾的配置应当在加载时失败。
    assert TrainConfig().advantage_mode == "legacy"
    with pytest.raises(ValueError):
        TrainConfig(advantage_mode="pooled", normalize_advantage=False)


def test_queue_dependencies(tmp_path, monkeypatch):
    # 只生成命令与微型配置，不启动任何训练或评估。两卡之间不能互相依赖。
    script = Path(__file__).parents[1] / "scripts/launch_heavy_p01.py"
    launch = runpy.run_path(str(script))["main"]
    source = tmp_path / "base.json"
    (tmp_path / "table.csv").write_text("stub")
    source.write_text(json.dumps({
        "scenario": {"ground_stations_file": "table.csv", "traffic_pairs_file": "table.csv"},
        "training": {"init_bc_checkpoint": "bc.pt"},
    }))
    monkeypatch.setitem(launch.__globals__, "ROOT", tmp_path / "out")
    monkeypatch.setitem(launch.__globals__, "SOURCE", source)
    commands = []
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kw: commands.append(cmd))
    launch()
    assert len(commands) == 30
    for lane in (commands[:15], commands[15:]):
        assert "--wait-job" not in lane[0]
        for prev, current in zip(lane, lane[1:]):
            assert current[current.index("--wait-job")+1] == prev[prev.index("--job")+1]
        # 每个种子的评估包含四组各三个检查点和一份 BC 参考。
        assert [cmd.count("--checkpoint") for cmd in lane[4::5]] == [13]*3
