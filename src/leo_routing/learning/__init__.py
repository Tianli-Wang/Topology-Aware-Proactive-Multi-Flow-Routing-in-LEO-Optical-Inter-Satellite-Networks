"""平均奖励图策略原型；导入基础仿真包时不强制加载 PyTorch。"""

from .trainer import TrainConfig, load_policy, train

__all__ = ["TrainConfig", "load_policy", "train"]
