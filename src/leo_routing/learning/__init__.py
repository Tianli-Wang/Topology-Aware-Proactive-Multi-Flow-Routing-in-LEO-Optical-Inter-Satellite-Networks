"""连续物理时间异构图 GNN–MAPPO 学习模块；导入基础仿真包时不强制加载 PyTorch。"""

from .trainer import TrainConfig, load_policy, train

__all__ = ["TrainConfig", "load_policy", "train"]
