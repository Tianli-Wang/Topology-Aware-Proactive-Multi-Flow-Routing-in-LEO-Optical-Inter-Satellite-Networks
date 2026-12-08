"""Gate 3B：用独立未来监督并检验异构 Actor 的逐流净收益预测。"""

import argparse
import json
import multiprocessing as mp
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import torch
import torch.nn.functional as F

import counterfactual_replay as cf
from batch_routing_cf_train import extract, matrix_state
from cf_multifuture import run_group
from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.trainer import split_actor_critic_params


# Linux fork 后只读共享样本。任务队列只传折编号，避免重复跨进程传图张量。
_FOLDS = {}


def sample_key(row):
    return row["seed"], row["time"], row["graph"].flow_ids[row["flow_index"]]


def legacy_samples(graphs, futures):
    """旧样本仅匹配真实有记录的动作槽位，禁止将未回放动作当作零收益。"""
    graph_index = {
        sample_key(row): row
        for row in torch.load(graphs, map_location="cpu", weights_only=False)
    }
    rows = []
    for rec in json.loads(futures.read_text()):
        sample = graph_index[rec["seed"], rec["time"], rec["fid"]]
        copies = sorted(rec["copies"], key=lambda r: r["rep"])
        assert [r["rep"] for r in copies] == list(range(16))
        gains = [r["gains"] for r in copies]
        slots = {
            a["label"]: a["slot"]
            for a in sample["eval_actions"]
            if a["label"] in gains[0]
        }
        rows.append(make_entry(sample, slots, [gains[:8], gains[8:]]))
    return rows


def make_entry(sample, actions, partitions):
    ref = sample["btrdr_ref_slot"]
    ordered = sorted(actions, key=lambda a: (actions[a] != ref, actions[a]))
    assert actions[ordered[0]] == ref and len(ordered) == len(set(actions.values()))
    assert all(bool(sample["mask"][actions[a]]) for a in ordered)
    # 保留逐未来收益后再平均，拟合与评分分别使用不同的 8 个未来。
    labels = [[mean(r[a] for r in data) for a in ordered] for data in partitions]
    assert abs(labels[0][0]) < 1e-7 and abs(labels[1][0]) < 1e-7
    return dict(
        sample=sample,
        slots=[actions[a] for a in ordered],
        fit=labels[0],
        test=labels[1],
    )


def save_graph(env, w, order, idx, prefix, fid, options, rec, unused, *, scratch):
    item = extract(env, w, order, idx, prefix, fid, options, rec, unused)
    item["category"] = rec["category"]
    path = scratch / f"{rec['seed']}_{rec['state_idx']}.pt"
    torch.save(item, path)
    return path


def matrix_samples(source, workers, output):
    print("等待独立反事实矩阵完成", flush=True)
    while matrix_state() != "COMPLETED":
        if matrix_state() in ("FAILED", "STOPPED", "CANCELLED"):
            raise RuntimeError("依赖任务未成功完成")
        time.sleep(20)
    records = []
    partitions = []
    for i, r in enumerate(json.loads((source / "states.json").read_text())):
        row = json.loads((source / f"state_{i:04}.json").read_text())
        copies = sorted(row["copies"], key=lambda c: c["rep"])
        assert [c["rep"] for c in copies] == list(range(16))
        actions = [
            k for k in copies[0]["gains"] if k == "KEEP" or k.startswith("CAND_")
        ]
        if len(actions) < 2:
            continue
        rec = {
            **r,
            "label_means": {
                k: [mean(c["gains"][k][j] for c in copies[:8]) for j in (0, 1)]
                for k in actions
            },
        }
        records.append(rec)
        partitions.append(
            [
                [{a: c["gains"][a][1] for a in actions} for c in part]
                for part in (copies[:8], copies[8:])
            ]
        )
    raw = cf._load_raw_config(Path("configs/v12_phase3_mega_heavy.json"))
    cf._ensure_cpp_backend(True)
    with (
        TemporaryDirectory(prefix="graphs_", dir=output) as scratch,
        cf.SharedWalkerGeometryTable(raw, enabled=True) as shared,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        jobs = [
            pool.submit(
                run_group,
                raw,
                shared.spec,
                r,
                (),
                partial(save_graph, scratch=Path(scratch)),
            )
            for r in records
        ]
        rows = []
        for job, parts in zip(jobs, partitions, strict=True):
            item = torch.load(job.result(), weights_only=False, map_location="cpu")
            rows.append(
                make_entry(
                    item, {a["label"]: a["slot"] for a in item["eval_actions"]}, parts
                )
            )
    print(f"已重建 {len(rows)} 个轮内 Actor 输入", flush=True)
    return rows


def predict(model, row):
    """用同一 Actor 打分的差值作为收益头，并把参考动作严格锚定为零。"""
    s = row["sample"]
    d = model.masked_distribution(
        s["graph"], s["flow_index"], s["mask"], _is_local=True
    )
    scores = d.logits[row["slots"]]
    return scores - scores[0]


def fit_and_test(fold, method, seed, epochs, checkpoint):
    train, test = _FOLDS[fold]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    off = method == "no_port_share_joint"
    model = build_actor_critic("r3_hetero", 64, ablate_port=off, ablate_share=off)
    params, _ = split_actor_critic_params(model)
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    rng = random.Random(seed)
    model.train()
    for _ in range(epochs):
        ids = list(range(len(train)))
        rng.shuffle(ids)
        for start in range(0, len(ids), 8):
            batch = []
            for idx in ids[start : start + 8]:
                row = train[idx]
                scores = predict(model, row)
                # 统一缩放到每 10 个目标代价单位；Softmax 只覆盖已配对回放的动作。
                y = scores.new_tensor(row["fit"]) / 10.0
                ranking = -(
                    torch.softmax(y, dim=0) * torch.log_softmax(scores, dim=0)
                ).sum()
                regression = F.smooth_l1_loss(scores[1:], y[1:])
                # 权重衰减限制打分头偏离；同一方法只切换收益回归项。
                batch.append(ranking if method == "full_rank" else ranking + regression)
            opt.zero_grad()
            torch.stack(batch).mean().backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
    model.eval()
    out = []
    with torch.inference_mode():
        for row in test:
            estimate = (10.0 * predict(model, row)).tolist()
            pick = max(range(len(estimate)), key=estimate.__getitem__)
            observed = row["test"]
            out.append(
                dict(
                    key=sample_key(row["sample"]),
                    category=row["sample"].get("category"),
                    ref_slot=row["slots"][0],
                    slots=row["slots"],
                    pick=pick,
                    estimate=estimate,
                    actual=observed,
                    gain=observed[pick],
                    mae=mean(abs(a - b) for a, b in zip(estimate[1:], observed[1:])),
                )
            )
    torch.save(model.state_dict(), checkpoint)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--epochs", type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.matrix:
        rows = matrix_samples(args.matrix, args.workers, args.output)
    else:
        rows = legacy_samples(
            Path("outputs/counterfactual_heavy_v6/cf_dataset.pt"),
            Path("outputs/heavy_cf_all_legal_v1/states.json"),
        )
    rows = [r for r in rows if len(r["slots"]) > 1]
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample"]["seed"]].append(row)
    # 历史样本用于留一排查；正式验证保留 417–420 的所有状态。
    folds = sorted(groups) if args.matrix is None else ["417-420"]
    (args.output / "protocol.json").write_text(
        json.dumps(
            dict(
                seeds=sorted(groups),
                n_states=len(rows),
                epochs=args.epochs,
                fit_future_reps=[0, 7],
                test_future_reps=[8, 15],
                folds=folds,
                initializations=[7, 19, 43],
            ),
            indent=2,
        )
    )
    for fold in folds:
        unseen = {fold} if isinstance(fold, int) else set(range(417, 421))
        train = [r for s in groups if s not in unseen for r in groups[s]]
        test = [r for s in groups if s in unseen for r in groups[s]]
        assert train and test
        _FOLDS[fold] = train, test
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("fork")
    ) as pool:
        jobs = {}
        for fold in folds:
            for method in ("full_joint", "no_port_share_joint", "full_rank"):
                for seed in (7, 19, 43):
                    name = f"{fold}_{method}_init{seed}"
                    f = pool.submit(
                        fit_and_test,
                        fold,
                        method,
                        seed,
                        args.epochs,
                        args.output / f"{name}.pt",
                    )
                    jobs[f] = name
        reports = defaultdict(list)
        for i, f in enumerate(as_completed(jobs), 1):
            name = jobs[f]
            rows = f.result()
            method = name.split("_", 1)[1].rsplit("_init", 1)[0]
            reports[method].extend(rows)
            (args.output / f"{name}.json").write_text(json.dumps(rows))
            print(f"[{i}/{len(jobs)}] 独立业务留出 {name}", flush=True)
    result = {}
    for method, rows in sorted(reports.items()):
        seeds = sorted({r["key"][0] for r in rows})
        gains = {s: mean(r["gain"] for r in rows if r["key"][0] == s) for s in seeds}
        deviations = [r for r in rows if r["pick"] != 0]
        result[method] = dict(
            gain_by_seed=gains,
            equal_seed_gain=mean(gains.values()),
            mae=mean(r["mae"] for r in rows),
            n=len(rows),
            deviations=len(deviations),
            coverage=len(deviations) / len(rows),
            harm_rate=(
                mean(r["gain"] < -1e-8 for r in deviations) if deviations else None
            ),
        )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
