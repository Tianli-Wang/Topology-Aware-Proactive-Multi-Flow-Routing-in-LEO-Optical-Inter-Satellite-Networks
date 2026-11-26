"""向后兼容导出：BTRDR 候选路径生成已提升至 leo_routing.core.candidates。"""

from leo_routing.core.candidates import btrdr_candidate_snapshot, path_readiness_features

__all__ = ["btrdr_candidate_snapshot", "path_readiness_features"]
