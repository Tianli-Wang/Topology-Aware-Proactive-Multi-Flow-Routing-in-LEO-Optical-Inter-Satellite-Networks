"""第三组消融只允许改变修正头第 1 列。使用人工张量检查，不启动仿真。"""
from dataclasses import asdict
import pytest

torch = pytest.importorskip("torch")
from leo_routing.learning.hetero_model import build_actor_critic, apply_peer_and_hierarchical_logits
from leo_routing.learning.trainer import TrainConfig, load_policy


@pytest.mark.parametrize("batch", [True, False])
def test_one_column_only(batch, tmp_path):
    # 固定其他权重，检查原模型在相同输入手工抹零后的输出，包含解堵与升级门控。
    opts = dict(enable_peer_opp_head=True, peer_opp_dim=13, enable_hierarchical_head=True,
                hier_route_bias_init=(-3.5, 3., 2., -2.5, 0.5, -1.))
    ref = build_actor_critic("r3_hetero", 32, **opts)
    with torch.no_grad():
        ref.actor_peer_head.linear.weight.fill_(1.)
    cfg = TrainConfig(arch="r3_hetero", hidden_dim=32, ablate_peer_wait=True, **opts)
    path = tmp_path / "policy.pt"
    torch.save(dict(model_state=ref.state_dict(), config=asdict(cfg), allow_rejection=False), path)
    model = load_policy(path, deterministic=True, device="cpu").model
    assert model.ablate_peer_wait and not ref.ablate_peer_wait
    assert set(model.state_dict()) == set(ref.state_dict())
    shape = (2, 3) if batch else (3,)
    peer = torch.ones((*shape, 13))
    peer[..., 0, :] = 0
    peer[..., 5] = 0
    peer[..., 12] = 0
    if batch:
        peer[1, 1, 12] = 1
    raw = peer.clone()
    feat = torch.zeros((*shape[:-1], 11))
    feat[..., 5] = 1

    def score(net, x):
        return apply_peer_and_hierarchical_logits(
            net, torch.zeros(shape), torch.ones(shape, dtype=torch.bool), False, feat, x
        )
    zero = peer.clone()
    zero[..., 1] = 0
    # 直接记录修正头实际接收的输入，避免仅检查 logits 时偶然被零权重掩盖。
    recorded = []
    hook = model.actor_peer_head.register_forward_pre_hook(lambda _, args: recorded.append(args[0].detach()))
    y = score(model, peer.requires_grad_())
    hook.remove()
    assert torch.equal(recorded[0].reshape_as(zero), zero)
    assert torch.equal(y, score(ref, zero))
    assert not torch.equal(y, score(ref, raw))
    assert torch.equal(peer, raw)
    y[..., 1].sum().backward()
    assert torch.count_nonzero(peer.grad[..., 1]) == 0
    assert torch.count_nonzero(model.actor_peer_head.linear.weight.grad[:, 1]) == 0
    assert torch.count_nonzero(model.actor_peer_head.linear.weight.grad[:, 2]) > 0


def test_refuse_mixed_ablation():
    # 只去等待输入时不允许悄悄同时去掉图通道或整组同伴列。
    for key in ("ablate_share", "ablate_port", "ablate_peer_opp_peer_cols"):
        with pytest.raises(ValueError, match="单独屏蔽"):
            TrainConfig(ablate_peer_wait=True, enable_peer_opp_head=True, peer_opp_dim=13, **{key: True})
