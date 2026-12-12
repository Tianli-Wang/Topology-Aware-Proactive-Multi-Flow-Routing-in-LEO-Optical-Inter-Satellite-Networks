"""验证物理窗配额的总预算、慢轨迹下限及冷启动配置。"""
import pytest
import torch

from leo_routing.learning.parallel import _RolloutWeights, balanced_physical_windows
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
    assert TrainConfig().shared_window_increment_s is None
    for invalid in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="shared_window_increment_s"):
            TrainConfig(shared_window_increment_s=invalid)
    for mode in ("shared_budget", "forecast", "invalid"):
        with pytest.raises(ValueError, match="物理窗口"):
            TrainConfig(physical_window_schedule=mode)


def test_rollout_weight_snapshot():
    """异步派发后即使父进程立即更新模型，子进程仍须读到原批次的精确权重。"""
    model = torch.nn.Linear(3, 2)
    # 覆盖非连续视图、标量计数器、空缓冲区及精度转换会丢失的大整数。
    model.register_buffer("transposed", torch.arange(6.).reshape(2, 3).T)
    model.register_buffer("counter", torch.tensor(2**55 + 1))
    model.register_buffer("empty", torch.empty(0, dtype=torch.bool))
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    snapshot = _RolloutWeights.capture(model)
    with torch.no_grad():
        model.weight.add_(1)
        model.counter.add_(1)
    restored = snapshot.unpack()
    assert len(snapshot.blocks) == 3
    assert restored.keys() == expected.keys()
    for key, value in restored.items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    # 下一批必须刷新，且不能复写尚由上一批引用的存储。
    latest = _RolloutWeights.capture(model).unpack()
    assert torch.equal(latest["weight"], model.weight)
    assert torch.equal(restored["weight"], expected["weight"])


@pytest.mark.parametrize("overlap", [False, True])
def test_shared_window_training_writes_actual_allocations(tmp_path, overlap):
    """小规模穿通正式训练入口，核验共享分配、跨批重置、训练指标及保存检查点。"""
    import json
    import math
    from pathlib import Path
    from leo_routing.learning.parallel import train_parallel_mappo

    raw = json.loads(Path("configs/v12_gate2_two_flow.json").read_text(encoding="utf-8"))
    cfg = TrainConfig(device="cpu", hidden_dim=16, updates=2, epochs=1,
                      rollout_physical_seconds=4, rollout_event_cap=64,
                      physical_window_schedule="shared_budget", bc_warmup_steps=0,
                      critic_warmup_updates=0, use_amp_bf16=False, async_rollout_overlap=overlap,
                      shared_window_increment_s=1.0 if overlap else None)
    train_parallel_mappo(raw, cfg, num_workers=2, output_dir=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "training.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and (tmp_path / "checkpoint.pt").is_file()
    assert [row["is_stale_policy"] for row in rows] == [False, overlap]
    for row in rows:
        targets = row["worker_target_physical_s"]
        if overlap:
            # 固定 2 秒保底、每次续领 1 秒，配额必须落在整数秒网格上。
            assert all(float(target).is_integer() for target in targets)
        assert sum(targets) == pytest.approx(8)
        assert all(2 - 1e-8 <= target <= 6 + 1e-8 for target in targets)
        assert all(actual + 1e-8 >= target for actual, target in
                   zip(row["worker_actual_physical_s"], targets))
        assert row["total_invalid"] == 0 and math.isfinite(row["loss"])
