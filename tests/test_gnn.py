"""基础图卷积神经网络（GCN）教学示例与冒烟测试。

保留三节点 GCN 练习实现；将耗时的 2000 轮训练演示放入 __main__ 块中，
避免 pytest 采集测试模块时产生顶层副作用。
"""

import math
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """最简单层无偏置图卷积层：H = A_hat @ X @ W。"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        # 先按对称归一化邻接矩阵做邻域聚合，再进行线性投影。
        H = A_hat @ X
        return self.linear(H)


class GCN(nn.Module):
    """两层三节点分类 GCN 练习模型。"""

    def __init__(self):
        super().__init__()
        self.gcn1 = GCNLayer(1, 8)
        self.gcn2 = GCNLayer(8, 2)

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        H = F.relu(self.gcn1(X, A_hat))
        return self.gcn2(H, A_hat)


def _toy_graph():
    """构造 3 节点无向链图、对称归一化邻接矩阵 A_hat 与节点特征。"""
    A = torch.tensor([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ])
    X = torch.tensor([[1.0], [2.0], [0.0]])
    A_tilde = A + torch.eye(3)
    degree = A_tilde.sum(dim=1)
    d_inv_sqrt = degree.pow(-0.5)
    A_hat = d_inv_sqrt[:, None] * A_tilde * d_inv_sqrt[None, :]
    y = torch.tensor([0, 1, 0])
    return X, A_hat, y


def test_gcn_smoke():
    """验证 GCN 两步前向与反向传播输出形状正确且损失有限。"""
    torch.manual_seed(0)
    X, A_hat, y = _toy_graph()
    model = GCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(2):
        logits = model(X, A_hat)
        assert logits.shape == (3, 2)
        loss = F.cross_entropy(logits, y)
        assert math.isfinite(float(loss.detach()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    X, A_hat, y = _toy_graph()
    print("聚合后的节点特征：")
    print(A_hat @ X)
    layer = GCNLayer(in_dim=1, out_dim=4)
    H = layer(X, A_hat)
    print("输出形状:", H.shape)
    print(H)

    model = GCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(2000):
        logits = model(X, A_hat)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f"Epoch={epoch}, Loss={loss.item():.4f}")
