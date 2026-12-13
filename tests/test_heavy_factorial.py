"""只用虚拟打分核对动作交换规则，不启动仿真或读取服务端模型。"""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from probe_heavy_factorial import CrossPolicy, POL
finally:
    sys.path.pop(0)


def fake(values):
    """构造服从输入掩码的确定性分数，非法动作即使分数最高也不参与排名。"""
    def distribution(graph, index, mask, **kwargs):
        logits = torch.tensor(values, dtype=torch.float32).masked_fill(~mask, -torch.inf)
        return torch.distributions.Categorical(logits=logits)

    return SimpleNamespace(masked_distribution=distribution)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("cancel,base,rl,mask,gate,rank", [
    # BC 保持、RL 发起选路。即使 BC 不选路，也应使用其路径内排序。
    (False, [5, 3, 1], [0, 2, 5], [1, 1, 1], 1, 0),
    # 取消占据第二个动作槽；互换后必须保持该索引的原含义。
    (True, [0, 1, 4, 3], [1, 6, 3, 4], [1, 1, 1, 1], 1, 3),
    # 高分非法路不能入选，仅一个合法路径时快速解码应直接返回。
    (True, [1, 0, 6, 3], [3, 1, 9, 4], [1, 1, 0, 1], 3, 3),
    # 保持与取消之间选择时无合法路径也必须成功。
    (True, [0, 4, 9], [4, 1, 8], [1, 1, 0], 0, 1),
    # 两策略都选路但偏好相反，区分哪个模型提供类别和哪个提供路径。
    (False, [0, 6, 2], [1, 2, 6], [1, 1, 1], 1, 2),
])
def test_cross_policy(monkeypatch, fast, cancel, base, rl, mask, gate, rank):
    monkeypatch.setitem(POL, "bc", SimpleNamespace(model=fake(base)))
    graph = SimpleNamespace(has_cancel=[cancel])
    for mode, expected in (("gate", gate), ("rank", rank)):
        policy = CrossPolicy(fake(rl), mode, fast)
        dist = policy.masked_distribution(graph, 0, torch.tensor(mask, dtype=torch.bool))
        assert int(dist.probs.argmax()) == expected
