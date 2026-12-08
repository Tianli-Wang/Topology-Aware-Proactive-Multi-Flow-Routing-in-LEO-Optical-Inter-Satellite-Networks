"""从批量配对回放导出逐流收益标签并运行预训练加 MAPPO 对照。"""

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

import counterfactual_replay as cf
from cf_multifuture import run_group
from leo_routing.learning.hetero_model import extract_local_actor_subgraph


def extract(env, w, order, idx, prefix, fid, options, rec, unused):
    """复原真实轮内前缀，按动作对象将收益与原 Actor 动作槽位对齐。"""
    graph = cf.build_hetero_graph(
        w, allow_cancel=True, use_lookahead=True, compact_edges=True
    )
    graph, fi = extract_local_actor_subgraph(graph, graph.flow_ids.index(fid))
    acts = graph.actions[fi]
    base = acts.index(options[rec["btrdr_action"]])
    return dict(
        seed=rec["seed"],
        time=rec["time"],
        graph=graph,
        flow_index=fi,
        btrdr_ref_slot=base,
        mask=torch.tensor([env.can_preview_action(w, fid, a) for a in acts]),
        eval_actions=[
            dict(slot=acts.index(options[k]), label=k, delta_c30=v[0], delta_c60=v[1])
            for k, v in rec["label_means"].items()
        ],
    )


def matrix_state():
    path = Path("outputs/studio_jobs/seven-v1-counterfactual-matrix/status.json")
    return json.loads(path.read_text()).get("status") if path.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--wait-training", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 不读取最终留出种子或 8–15 号独立验证复制。
    print("等待七种验证矩阵输出开发标签", flush=True)
    while matrix_state() != "COMPLETED":
        if matrix_state() in ("FAILED", "CANCELLED", "STOPPED"):
            raise RuntimeError("依赖的反事实任务未完成")
        time.sleep(20)
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    cf._ensure_cpp_backend(True)
    records = []
    for i, r in enumerate(json.loads((args.matrix / "states.json").read_text())):
        if r["seed"] > 416:
            continue
        matched = json.loads((args.matrix / f"state_{i:04}.json").read_text())
        fit = matched["copies"][:8]
        actions = [k for k in fit[0]["gains"] if k == "KEEP" or k.startswith("CAND_")]
        r["label_means"] = {
            k: [mean(c["gains"][k][j] for c in fit) for j in (0, 1)] for k in actions
        }
        if len(actions) > 1:
            records.append(r)
    with (
        cf.SharedWalkerGeometryTable(raw, enabled=True) as shared,
        ProcessPoolExecutor(
            max_workers=min(args.workers, len(records)),
            mp_context=mp.get_context("fork"),
        ) as pool,
    ):
        jobs = [
            pool.submit(run_group, raw, shared.spec, r, (), extract) for r in records
        ]
        # 等主进程取走所有张量后才释放 worker，避免转交共享内存时提前退出。
        items = [j.result() for j in jobs]
    dataset = args.output.parent / "actor_cf_dataset.pt"
    torch.save(items, dataset)
    train = {
        **raw["training"],
        "skip_forced_actor_samples": True,
        "actor_equal_active_event_weight": True,
        "cf_dataset_path": str(dataset.resolve()),
        "cf_pretrain_epochs": 25,
    }
    config = args.output.parent / "cf_train_config.json"
    config.write_text(json.dumps({**raw, "training": train}, indent=2))
    print(f"逐流反事实预训练样本 {len(items)}，等待同卡训练对照释放 GPU", flush=True)
    while True:
        if args.wait_training.is_file():
            status = json.loads(args.wait_training.read_text()).get("status")
            if status in ("COMPLETED", "FAILED", "CANCELLED", "STOPPED"):
                break
        time.sleep(20)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "leo_routing.experiment.phase3",
            "train",
            "--method",
            "hetero_mappo",
            "--config",
            str(config),
            "--output",
            str(args.output),
            "--workers",
            str(args.workers),
            "--seed",
            str(args.seed),
            "--device",
            "cuda",
            "--require-cpp",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
