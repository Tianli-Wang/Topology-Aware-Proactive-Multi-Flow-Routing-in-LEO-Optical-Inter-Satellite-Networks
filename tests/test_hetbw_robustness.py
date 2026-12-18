"""场景 B 未见种子与参数敏感性评测脚本的轻量单元测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_hetbw_robustness import (  # noqa: E402
    DEFAULT_DWELL_S,
    build_scenario_b_variant,
    parse_args,
    summarize_grouped_paired,
)
from leo_routing.core.pat import FOUPATConfig  # noqa: E402


def test_build_scenario_b_variant_scales_load_and_pat_dwell() -> None:
    """验证负载倍率与 PAT 扫描驻留缩放能正确写入配置且通过 FOU-PAT 参数校验。"""
    base = {
        "scenario": {"traffic_scale": 0.85},
        "environment": {"pat_mode": "fou"},
    }
    snap = deepcopy(base)

    var = build_scenario_b_variant(base, traffic_scale_mult=1.3, pat_dwell_scale=2.0)
    assert base == snap
    assert var["scenario"]["traffic_scale"] == pytest.approx(0.85 * 1.3)
    assert var["environment"]["fou_pat"]["dwell_s"] == pytest.approx(DEFAULT_DWELL_S * 2.0)
    # 验证可直接用于初始化 FOUPATConfig
    pat_cfg = FOUPATConfig(**var["environment"]["fou_pat"])
    assert pat_cfg.dwell_s == pytest.approx(DEFAULT_DWELL_S * 2.0)

    var_default = build_scenario_b_variant(base, traffic_scale_mult=0.7, pat_dwell_scale=1.0)
    assert var_default["scenario"]["traffic_scale"] == pytest.approx(0.85 * 0.7)
    assert "fou_pat" not in var_default["environment"]

    with pytest.raises(ValueError):
        build_scenario_b_variant(base, traffic_scale_mult=0.0)
    with pytest.raises(ValueError):
        build_scenario_b_variant(base, pat_dwell_scale=-1.0)


def test_summarize_grouped_paired_aggregates_seeds_and_orders() -> None:
    """验证多种子先在 (seed, order_seed) 配对单元内求均值，再计算差值、LOO 与 Holm p 值。"""
    runs = []
    # 构造 4 个 (seed, order_seed) 配对单元，Hetero-MAPPO 每单元稳定领先 btrdr_bw 4.0，领先 w/o Peer 2.0
    units = [(2101, 17, 50.0), (2102, 17, 55.0), (2101, 29, 52.0), (2102, 29, 60.0)]
    for seed, o_seed, bw_cost in units:
        runs.append(
            {
                "method": "btrdr_bw_greedy",
                "seed": seed,
                "order_seed": o_seed,
                "cost_per_physical_second": bw_cost,
            }
        )
        # 两个训练种子围绕 -4.0 略有对称微扰，确保 diff_sd > 0 且均值为 -4.0
        delta_jit = 0.2 if seed == 2101 else 0.4
        runs.append(
            {
                "method": "hetero_s7",
                "seed": seed,
                "order_seed": o_seed,
                "cost_per_physical_second": bw_cost - 4.0 - delta_jit,
            }
        )
        runs.append(
            {
                "method": "hetero_s17",
                "seed": seed,
                "order_seed": o_seed,
                "cost_per_physical_second": bw_cost - 4.0 - delta_jit + 0.1 * (o_seed - 17),
            }
        )
        runs.append(
            {
                "method": "wopeer_s7",
                "seed": seed,
                "order_seed": o_seed,
                "cost_per_physical_second": bw_cost - 2.0 - 0.5 * delta_jit,
            }
        )

    groups = {
        "Hetero-MAPPO": ["hetero_s7", "hetero_s17"],
        "w/o Peer": ["wopeer_s7"],
    }
    res = summarize_grouped_paired(runs, groups, ref_name="btrdr_bw_greedy")
    assert res["group_stats"]["btrdr_bw_greedy"]["n_units"] == 4
    assert res["group_stats"]["Hetero-MAPPO"]["n_units"] == 4

    vs_bw = res["paired_vs_ref"]["Hetero-MAPPO_vs_btrdr_bw_greedy"]
    assert vs_bw["n_pairs"] == 4
    assert vs_bw["wins"] == 4
    assert vs_bw["diff_mean"] < -3.0
    assert vs_bw["loo_min"] <= vs_bw["diff_mean"] <= vs_bw["loo_max"]

    vs_peer = res["extra_pairs"]["Hetero-MAPPO_vs_w/o Peer"]
    assert vs_peer["n_pairs"] == 4
    assert vs_peer["wins"] == 4
    assert vs_peer["diff_mean"] < -1.0

    holm = res["holm_adjusted_p"]
    assert "Hetero-MAPPO_vs_btrdr_bw_greedy" in holm
    assert "Hetero-MAPPO_vs_w/o Peer" in holm
    assert 0.0 < holm["Hetero-MAPPO_vs_btrdr_bw_greedy"] <= 1.0
    assert 0.0 < holm["Hetero-MAPPO_vs_w/o Peer"] <= 1.0


def test_parse_args_compute_delay_defaults() -> None:
    """验证 --suite compute_delay 参数解析与默认未见种子范围。"""
    args = parse_args(["--suite", "compute_delay", "--output-dir", "outputs/tmp_delay"])
    assert args.suite == "compute_delay"
    assert args.seeds == list(range(2101, 2111))
