"""用可手算的小例子验证梯度诊断，避免把额外采样当成训练或仿真。"""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch

from leo_routing.learning.rollout import Rollout


diagnostics = runpy.run_path(str(Path(__file__).parents[1] / "scripts/diagnose_team_gradient.py"))


def test_prefix_uses_next_state_value():
    # 截取前两步时，第三个轮首状态的估值是 4，不能误用整段末尾的 100。
    roll = Rollout(rewards=[1., 2., 3.], values=[0., 0., 4.], durations=[1., 1., 1.],
                   bootstrap_value=100.)
    cfg = SimpleNamespace(discount_rate=0.01, gae_decay_rate=0.05, gae_lambda=0.95)
    a = diagnostics["advantages"](roll, 2, cfg)
    last = 2. + 4. * torch.exp(torch.tensor(-0.01))
    torch.testing.assert_close(a, torch.stack([1. + torch.exp(torch.tensor(-0.06)) * last, last]))


def test_gradient_composition_matches_direct_event_sum():
    # 三个二维分量模拟同边消息、端口竞争与打分头；同批重算时三个部件的位置必须保持一致。
    model = torch.nn.Module()
    model.actor_encoder = torch.nn.Module()
    model.actor_encoder.phi_s = torch.nn.Linear(2, 1, bias=False)
    model.actor_encoder.phi_c = torch.nn.Linear(2, 1, bias=False)
    model.actor_score = torch.nn.Linear(2, 1, bias=False)
    gen = torch.Generator().manual_seed(47)
    rows, direct = [], []
    all_a = torch.tensor([1., 3., -2., 4., 10., 16.], dtype=torch.float64)
    for a in all_a.chunk(2):
        z = torch.randn((3, 6), dtype=torch.float64, generator=gen)
        k = torch.tensor([1., 4., 2.], dtype=torch.float64)
        # 行向量 z 已是事件内各动作得分之和，收集脚本只需额外保留五个加权和。
        rows.append(dict(adv=a.tolist(), long_adv=(a+2).tolist(), grads=torch.stack(
            [a @ z, z.sum(0), (a/k) @ z, (z/k[:, None]).sum(0), (a+2) @ z, ((a+2)/k) @ z])))
        local = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
        pooled = all_a.mean()
        direct.append(torch.stack([local/k, local, (a-pooled)/k, a-pooled, a, a+2]) @ z)
    expected = sum(direct)
    result = diagnostics["summarize"](rows, model)["cosine"]
    # 回报统一增加常数时，按本环境中心化应当完整抵消该偏移。
    assert result["extend_targets"]["actor"] == pytest.approx(1.)
    assert result["extend_targets_and_norm"]["actor"] == pytest.approx(1.)
    for label, i, j in (("remove_equal", 0, 1), ("pool_norm", 0, 2),
                        ("both", 0, 3), ("raw10_vs_raw20", 4, 5)):
        for part, sl in (("actor", slice(None)), ("encoder", slice(4)), ("head", slice(4, 6)),
                         ("phi_s", slice(2)), ("phi_c", slice(2, 4))):
            cosine = torch.cosine_similarity(expected[i, sl], expected[j, sl], dim=0)
            assert result[label][part] == pytest.approx(cosine.item())


def test_action_dependent_multiplicity_can_reverse_direction():
    # 首流采用三个等概率动作，首个动作会给后流额外留下一个选择机会。
    # 后流本身对回报没有影响，故首流优势可直接按三个结果给定。
    logits = torch.zeros(3, requires_grad=True)
    probs = logits.softmax(0)
    advantage = torch.tensor([-2., 1.8, 0.2])
    count = torch.tensor([2., 1., 1.])
    normal, = torch.autograd.grad(probs @ advantage, logits, retain_graph=True)
    weighted, = torch.autograd.grad(probs @ (advantage / count), logits)
    assert normal[2].item() == pytest.approx(1/15)
    assert weighted[2].item() == pytest.approx(-2/45)


def test_centering_reweights_events_even_with_exact_value():
    """穷举独立对称的二元动作，检验短片段中心化推导中每个事件的系数。"""
    # 每轮独立等概率选择 ±1，奖励等于动作本身。真实状态价值为零，
    # 对称策略在原点的对数概率得分正好等于动作，故未中心化期望梯度为 1。
    n = 6
    signs = torch.tensor([-1., 1.], dtype=torch.float64)
    actions = torch.cartesian_prod(*([signs] * n))
    q = 0.93
    # 显式反向递推整段优势，不在此处复用解析系数，以便抓住求和边界错误。
    advantages = actions.clone()
    for t in reversed(range(n - 1)):
        advantages[:, t] += q * advantages[:, t + 1]
    centered = advantages - advantages.mean(1, keepdim=True)
    expected = torch.tensor(
        [1 - (1 - q ** (t + 1)) / (n * (1 - q)) for t in range(n)], dtype=torch.float64
    )
    torch.testing.assert_close((actions * advantages).mean(0), torch.ones_like(expected))
    torch.testing.assert_close((actions * centered).mean(0), expected)
