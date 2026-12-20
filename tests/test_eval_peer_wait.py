"""用人工成本表核对第三组验证选点和失败保护，无需训练数据和仿真环境。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_peer_wait import TRAIN, UPDATES, VAL, select


def validation_rows():
    # 前两个种子刻意选不同轮次，最后一个种子完全打平，应保留最早轮次。
    return [dict(method=f"wait_s{s}_{u}", seed=t,
                 cost_per_physical_second=0 if s == 27 or u == {7: 120, 17: 200}[s] else 1)
            for s in TRAIN for u in UPDATES for t in VAL]


def test_selection():
    assert select(validation_rows()[::-1])["chosen"] == {"7": 120, "17": 200, "27": 80}


@pytest.mark.parametrize("case", ["missing", "duplicate", "test_leak", "nonfinite"])
def test_reject_bad_input(case):
    rows = validation_rows()
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows.append(rows[0])
    elif case == "test_leak":
        rows[0]["seed"] = 2101
    else:
        rows[0]["cost_per_physical_second"] = float("nan")
    with pytest.raises(ValueError):
        select(rows)
