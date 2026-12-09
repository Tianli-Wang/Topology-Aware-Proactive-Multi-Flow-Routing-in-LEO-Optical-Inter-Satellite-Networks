"""验证多未来回放只改变决策后的外生随机量，且按历史业务编号继续生成。"""
from pathlib import Path

from leo_routing.core.config import EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.models import Edge
from leo_routing.scenario.traffic import PoissonTraffic
from test_environment import TestGeometry


def test_future_resampling_preserves_observed_prefix(monkeypatch):
    # 脚本目录也是服务器 CLI 的导入根；测试调用正式的未来构造函数。
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cf_multifuture import future_env

    env = RoutingEnv(EnvConfig(event_driven=True, delta_t=2.0),
                     TestGeometry([Edge(0, 0, 1, 0)]), PoissonTraffic({(0, 1):10.0}))
    env.step({})
    before = list(env._arrivals)
    assert before and env._seen_ids
    original_seed = env._seed
    a, sig_a = future_env(env, 101)
    b, sig_b = future_env(env, 101)
    c, sig_c = future_env(env, 102)
    assert sig_a == sig_b and sig_a != sig_c
    assert a._seed == b._seed and a._seed != c._seed
    assert env._seed == original_seed and list(env._arrivals) == before
    assert a.flows == env.flows and a._seen_ids == env._seen_ids
    assert a._arrivals[0].id == max(env._seen_ids) + 1
    assert all(f.arrival_time > env.time for f in a._arrivals)


def test_stage4_single_scan_queue_and_baseline_reuse(tmp_path, monkeypatch):
    """阶段4核验：环境/快照隔离拷贝（含终端反查表）、单扫描+任务队列多进程与单进程严格等价、数据集导出与多未来基线复用。"""
    import argparse
    import json
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import counterfactual_replay as cf

    # 1) 验证 clone_env_for_counterfactual 与 clone_snapshot_for_branch 完整保留只读属性与终端索引且互相隔离
    raw = cf._load_raw_config(Path("configs/v12_rl_small.json"))
    env = cf.build_env_from_raw(101, raw)
    env.step({}, until=3.0)
    snap = cf.prepare_snapshot_with_candidates(env)
    clone_env = cf.clone_env_for_counterfactual(env)
    clone_snap = cf.clone_snapshot_for_branch(snap)
    assert clone_env._ground_nodes == env._ground_nodes
    assert clone_env._has_edge is env._has_edge
    assert clone_snap.occupied_terminals == snap.occupied_terminals
    if clone_snap.occupied_terminals is not None:
        clone_snap.occupied_terminals[(999999, 0)] = Edge(0, 0, 1, 0)
        assert (999999, 0) not in (snap.occupied_terminals or {})

    # 验证 resample_future_env 保持观测前缀并在不同种子间隔离
    if not isinstance(env.traffic, PoissonTraffic) or not any(f.arrival_time <= env.time for f in env._arrivals):
        f1, d1 = cf.resample_future_env(env, 2026)
        f2, d2 = cf.resample_future_env(env, 2026)
        f3, d3 = cf.resample_future_env(env, 2027)
        assert d1 == d2 and d1 != d3
        assert f1.pat_seed == f2.pat_seed and f1.pat_seed != f3.pat_seed

    # 2) 验证单扫描 + 任务队列（1 worker vs 2 workers）在记录、桶统计与动作收益上完全位等价，且基线复用无误差
    cfg_path = Path("configs/v12_rl_small.json")
    out_single = tmp_path / "cf_single"
    out_multi = tmp_path / "cf_multi"
    ds_single = tmp_path / "ds_single.pt"
    ds_multi = tmp_path / "ds_multi.pt"

    def _make_args(out_dir, workers_cnt, ds_path, num_futures):
        return argparse.Namespace(
            config=cfg_path,
            output=out_dir,
            v3_checkpoint=None,
            seeds=[101],
            order_seed=17,
            workers_per_seed=workers_cnt,
            workers=workers_cnt,
            t_start=2.0,
            t_end=24.0,
            max_per_bucket_per_seed=2,
            min_spacing_s=1.0,
            h1_s=5.0,
            h2_s=10.0,
            num_futures=num_futures,
            buckets=list(cf.BUCKET_ORDER),
            max_eval_cands=3,
            save_dataset=ds_path,
        )

    sum_single = cf._run_pipeline(_make_args(out_single, 1, ds_single, 2))
    sum_multi = cf._run_pipeline(_make_args(out_multi, 2, ds_multi, 2))

    assert sum_single["max_self_crn_err"] == 0.0
    assert sum_multi["max_self_crn_err"] == 0.0
    assert sum_single["total_decisions"] == sum_multi["total_decisions"]
    assert sum_single["num_replayed_states"] == sum_multi["num_replayed_states"] > 0
    assert sum_single["bucket_counts"] == sum_multi["bucket_counts"]

    recs_s = [json.loads(line) for line in (out_single / "replay_records.jsonl").read_text(encoding="utf-8").splitlines()]
    recs_m = [json.loads(line) for line in (out_multi / "replay_records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs_s) == len(recs_m) > 0
    for rs, rm in zip(recs_s, recs_m):
        assert rs["seed"] == rm["seed"] and rs["state_idx"] == rm["state_idx"]
        assert rs["btrdr_action"] == rm["btrdr_action"]
        assert rs["actions"] == rm["actions"]
        assert len(rs.get("futures", [])) == 2
        assert rs["futures"] == rm["futures"]
        b_lbl = rs["btrdr_action"]
        assert rs["actions"][b_lbl]["delta_c30"] == 0.0 and rs["actions"][b_lbl]["delta_c60"] == 0.0
        for fut in rs["futures"]:
            assert fut["actions"][b_lbl]["delta_c30"] == 0.0 and fut["actions"][b_lbl]["delta_c60"] == 0.0

    # 验证导出反事实排序数据集一致
    d_s = torch.load(ds_single, map_location="cpu", weights_only=False)
    d_m = torch.load(ds_multi, map_location="cpu", weights_only=False)
    assert len(d_s) == len(d_m)
    for xs, xm in zip(d_s, d_m):
        assert xs["btrdr_ref_slot"] == xm["btrdr_ref_slot"]
        assert xs["eval_actions"] == xm["eval_actions"]

