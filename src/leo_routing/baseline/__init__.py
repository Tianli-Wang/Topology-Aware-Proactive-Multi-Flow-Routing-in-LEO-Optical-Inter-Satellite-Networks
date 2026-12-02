"""非学习基线包：统一提供论文 v12 领域工程参考策略 BTRDR-Rand。"""

from leo_routing.baseline.btrdr_rand import (
    BASELINE_NAMES,
    POLICY_REGISTRY,
    BTRDRRandPolicy,
    make_policy,
)

__all__ = [
    "BASELINE_NAMES",
    "POLICY_REGISTRY",
    "BTRDRRandPolicy",
    "make_policy",
]
