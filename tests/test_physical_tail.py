"""验证物理窗配额的总预算、慢轨迹下限及冷启动配置。"""
import pytest

from leo_routing.learning.parallel import balanced_physical_windows
from leo_routing.learning.trainer import TrainConfig


def test_bounded_budget_under_skew():
    # 两个极端轨迹触发上下限，中间轨迹仍应获得完全相同的窗口。
    plan = balanced_physical_windows(10.0, [0.01, 1, 1, 100], 0.5, 1.5)
    assert plan == pytest.approx([15, 10, 10, 5])
    assert sum(plan) == pytest.approx(40)
    assert balanced_physical_windows(3.7, [2.0] * 7, 0.9, 1.2) == pytest.approx([3.7] * 7)


def test_physical_mode_must_have_time_target():
    # 旧配置应继续产生等长窗口，显式启用动态窗时必须有物理时间预算。
    assert TrainConfig().physical_window_schedule == "fixed"
    for mode in ("shared_budget", "forecast", "invalid"):
        with pytest.raises(ValueError, match="物理窗口"):
            TrainConfig(physical_window_schedule=mode)


def test_shared_window_training_writes_actual_allocations(tmp_path):
    """小规模穿通正式训练入口，核验共享分配、跨批重置、训练指标及保存检查点。"""
    import json
    import math
    from pathlib import Path
    from leo_routing.learning.parallel import train_parallel_mappo

    raw = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    cfg = TrainConfig(device="cpu", hidden_dim=16, updates=2, epochs=1,
                      rollout_physical_seconds=4, rollout_event_cap=64,
                      physical_window_schedule="shared_budget", bc_warmup_steps=0,
                      critic_warmup_updates=0, use_amp_bf16=False)
    train_parallel_mappo(raw, cfg, num_workers=2, output_dir=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "training.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and (tmp_path / "checkpoint.pt").is_file()
    for row in rows:
        targets = row["worker_target_physical_s"]
        assert sum(targets) == pytest.approx(8)
        assert all(2 - 1e-8 <= target <= 6 + 1e-8 for target in targets)
        assert all(actual + 1e-8 >= target for actual, target in
                   zip(row["worker_actual_physical_s"], targets))
        assert row["total_invalid"] == 0 and math.isfinite(row["loss"])
