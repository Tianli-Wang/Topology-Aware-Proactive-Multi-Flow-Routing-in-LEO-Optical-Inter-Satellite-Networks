"""信用分配损失的局部数值检查。仅使用人工概率，不启动环境或仿真。"""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from credit_update import paired_loss, clipped
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("method", ["cf", "rank"])
@pytest.mark.parametrize("gain", [-10., 0., 10.])
def test_action_credit_sign(method, gain):
    # 保留一个不参与对比的第三动作，验证旧策略点的相对信用不直接推高第三个分数。
    scores = torch.tensor([0.4, -1., 2.], dtype=torch.float64, requires_grad=True)
    lp = scores.log_softmax(0)[:2]
    loss = paired_loss(lp, lp.detach(), gain, method, .2)
    grad, = torch.autograd.grad(loss, scores)
    assert abs(grad[2]) < 1e-12
    if gain == 0:
        assert grad.abs().max() < 1e-12
    else:
        # 正差表示绕路成本低，梯度下降应使占用分数下降、绕路分数上升。
        assert grad[0]*gain > 0 and grad[1]*gain < 0
    if method == "cf":
        a,b = lp.detach().exp()
        assert grad[0] == pytest.approx(float(a*b/(a+b)*gain/20))


def test_clipped_negative_and_positive():
    # 负优势时下界约束与正优势相反，不能直接对概率比值一律裁剪。
    gain = torch.tensor([1., -1., 1., -1.])
    ratio = torch.tensor([1.5, 1.5, .5, .5])
    torch.testing.assert_close(clipped(ratio, gain, .2), torch.tensor([1.2, -1.5, .5, -.8]))
