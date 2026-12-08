"""按当前流计算 Actor 输入依赖，并在固定图上测量竞争计数。"""

from argparse import Namespace
from collections import Counter, defaultdict
from dataclasses import replace
import json
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from leo_routing.core.progress import make_progress
from leo_routing.learning import hetero_model

from perf_round2 import csv_row, initial, snapshot_machine, summary, write_json


BINS = ("28–29", "30–34", "35–39", "40–44", "45–59", "60–74", "75–89", "90+")
BIN_STOPS = (29, 34, 39, 44, 59, 74, 89, float("inf"))


def bucket(k):
    return next((name for stop, name in zip(BIN_STOPS, BINS)
                 if 28 <= k <= stop), "低于28")


def dependency_sets(graph, flow):
    """从现成特征张量追踪目标 logits 的数学依赖，统计去重后的唯一关系。

    竞争流的完整候选池用于生成 h_flow；只对查询所需的 demand 保留逐跳关系。
    为保持可表示为原异构图结构，每条保留的物理边携带它的两个端点终端。
    """
    owner = graph.path_owner_flow.tolist()
    df = graph.demand_flow_idx.tolist()
    de = graph.demand_edge_idx.tolist()
    et = graph.edge_terminal_idx.tolist()
    own_demands = [d for d, f in enumerate(df) if f == flow]
    own_edges = {de[d] for d in own_demands}
    own_terms = {t for e in own_edges for t in et[e]}
    demands = set(own_demands)
    # 共用物理边与共用终端的竞争需求均可影响目标路径；保留所有满足条件的去重需求。
    term_edges = defaultdict(set)
    for e in own_edges:
        for term in et[e]:
            term_edges[term].add(e)
    strict_incidences = {(edge, term) for edge in own_edges for term in et[edge]}
    for d, (f, e) in enumerate(zip(df, de)):
        if f != flow:
            port_terms = {term for term in et[e] if term_edges[term] - {e}}
            if e in own_edges or port_terms:
                demands.add(d)
                strict_incidences.update((e, term) for term in port_terms)
    flows = {flow} | {df[d] for d in demands}
    local_edges = {de[d] for d in demands}
    local_terms = {t for e in local_edges for t in et[e]}
    paths = {i for i, f in enumerate(owner) if f in flows}
    hops = {i for i, d in enumerate(graph.pe_demand_idx.tolist()) if d in demands}
    return (flows, paths, local_edges, local_terms, demands, hops, own_edges, own_terms,
            own_demands, strict_incidences)


def dependencies(graph, flow):
    flows, paths, edges, terms, demands, hops, own_edges, own_terms, own_demands, incidences = (
        dependency_sets(graph, flow)
    )
    et = graph.edge_terminal_idx.tolist()
    de = graph.demand_edge_idx.tolist()
    # 计数内核对每个终端展开有序对，跳过度为 1 的终端以及单流图。
    degree = Counter(t for e in de for t in et[e])
    pairs = sum(c*c for c in degree.values() if c >= 2) if len(graph.flow_features) > 1 else 0
    gsl = graph.edge_features[:, 13].tolist()
    return dict(
        full_nodes=len(graph.flow_features)+len(graph.path_features)+len(et)+len(graph.terminal_features),
        local_nodes=len(flows)+len(paths)+len(edges)+len(terms),
        strict_nodes=len(flows)+len(paths)+len(edges)+len({term for _, term in incidences}),
        full_relations=len(graph.path_features)+2*len(et)+len(graph.pe_demand_idx)+len(de),
        local_relations=len(paths)+2*len(edges)+len(hops)+len(demands),
        strict_relations=len(paths)+len(incidences)+len(hops)+len(demands),
        own_edges=len(own_edges), own_terminals=len(own_terms), competitor_demands=len(demands)-len(own_demands),
        competitor_pool_paths=len(paths)-int((graph.path_owner_flow == flow).sum()),
        gsl=any(gsl[e] > 0.5 for e in own_edges), pair_entries=pairs)


def select_events(capture):
    """先按 K 分层选事件，固定索引后再进入重复计时。"""
    groups = defaultdict(list)
    for path in sorted(capture.glob("worker_*.pt")):
        rollout = torch.load(path, weights_only=False)
        for i, samples in enumerate(rollout.flow_samples):
            groups[bucket(len(samples))].append((path, i, len(samples)))
    rng = np.random.default_rng(7)
    selected = []
    for name in BINS:
        candidates = groups[name]
        rng.shuffle(candidates)
        selected.extend(candidates[:25])
        del candidates[:25]
    leftovers = [event for name in BINS for event in groups[name]]
    rng.shuffle(leftovers)
    selected.extend(leftovers[:128-len(selected)])
    if len(selected) != 128:
        raise ValueError("固定批次中指定 K 范围内的事件少于 128 个")
    return sorted(selected)


def local(args, output):
    if args.capture is None:
        raise ValueError("local 需要 --capture")
    snapshot_machine(output / "machine_before.txt")
    _, _, _, model = initial(args.run, device="cpu")
    model.eval()
    selected = select_events(args.capture)
    write_json(output / "selected_events.json", [
        [path.name, i, k] for path, i, k in selected])
    stats = []
    kernel_elapsed = 0.0
    original = hetero_model._distinct_port_competitor_counts

    def timed_counts(*args, **kwargs):
        nonlocal kernel_elapsed
        started = perf_counter()
        result = original(*args, **kwargs)
        kernel_elapsed += perf_counter()-started
        return result

    hetero_model._distinct_port_competitor_counts = timed_counts
    try:
        total_bar = 5 * len(selected)
        done_bar = 0
        with (
            torch.inference_mode(),
            (output / "decisions.csv").open("w", encoding="utf-8", newline="") as out,
            make_progress(total=total_bar, desc="Actor 局部依赖", unit="event") as bar,
        ):
            for rep in range(5):
                previous = None
                for path, i, k in selected:
                    if path != previous:
                        rollout = torch.load(path, weights_only=False)
                        previous = path
                    for decision, sample in enumerate(rollout.flow_samples[i]):
                        # 跳过 skip_forced_actor_samples=True 时未保留图的零梯度强迫样本
                        if sample.graph is None:
                            continue
                        kernel_elapsed = 0.0
                        started = perf_counter()
                        model.masked_distribution(sample.graph, sample.flow_index, sample.mask)
                        actor = perf_counter()-started
                        if rep >= 2:
                            row = dict(repeat=rep-1, worker=path.stem, event=i, decision=decision,
                                       k=k, k_group=bucket(k), actor_s=actor, pair_count_s=kernel_elapsed,
                                       **dependencies(sample.graph, sample.flow_index))
                            csv_row(out, row)
                            stats.append(row)
                    done_bar += 1
                    if done_bar % 32 == 0 or done_bar == total_bar:
                        print(f"[{done_bar}/{total_bar}] local profile events", flush=True)
                    bar.update()
    finally:
        hetero_model._distinct_port_competitor_counts = original
    rows = []
    for name in BINS:
        for gsl in (None, False, True):
            group = [x for x in stats if x["k_group"] == name and (gsl is None or x["gsl"] == gsl)]
            if not group:
                continue
            first = [x for x in group if x["repeat"] == 1]
            fractions = [[x["strict_nodes"]/x["full_nodes"], x["strict_relations"]/x["full_relations"]]
                         for x in first]
            timings = []
            for rep in range(1, 4):
                current = [x for x in group if x["repeat"] == rep]
                denom_actor = sum(x["actor_s"] for x in current)
                if denom_actor > 0:
                    timings.append(sum(x["pair_count_s"] for x in current) / denom_actor)
            rows.append(dict(group=name, gsl=gsl, events=len({(x["worker"], x["event"]) for x in first}),
                             decisions=len(first), mean_k=mean(x["k"] for x in first),
                             median_fraction=list(np.quantile(fractions, 0.5, axis=0)),
                             p90_fraction=list(np.quantile(fractions, 0.9, axis=0)),
                             pair_entries=summary([x["pair_entries"] for x in first]),
                             count_time_fraction=summary(timings) if timings else None))
    write_json(output / "summary.json", rows)



def subgraph(graph, flow):
    """切片既有张量并重编号，只用于测试闭包遗漏，继续调用原始 Actor。"""
    flows, paths, edges, terms, demands, hops, *_ = dependency_sets(graph, flow)

    def ids(indices, size):
        keep = torch.tensor(sorted(indices), dtype=torch.long)
        remap = torch.full((size,), -1, dtype=torch.long)
        remap[keep] = torch.arange(len(keep))
        return keep, remap

    fi, fm = ids(flows, len(graph.flow_features))
    pi, pm = ids(paths, len(graph.path_features))
    ei, em = ids(edges, len(graph.edge_features))
    ti, tm = ids(terms, len(graph.terminal_features))
    di, dm = ids(demands, len(graph.demand_flow_idx))
    hi = torch.tensor(sorted(hops), dtype=torch.long)
    g = replace(
        graph,
        flow_features=graph.flow_features[fi], path_features=graph.path_features[pi],
        edge_features=graph.edge_features[ei], terminal_features=graph.terminal_features[ti],
        flow_ids=tuple(graph.flow_ids[i] for i in fi), actions=tuple(graph.actions[i] for i in fi),
        has_cancel=tuple(graph.has_cancel[i] for i in fi),
        path_owner_flow=fm[graph.path_owner_flow[pi]], path_action_slot=graph.path_action_slot[pi],
        pe_path_idx=pm[graph.pe_path_idx[hi]], pe_edge_idx=em[graph.pe_edge_idx[hi]],
        pe_demand_idx=dm[graph.pe_demand_idx[hi]], pe_features=graph.pe_features[hi],
        demand_flow_idx=fm[graph.demand_flow_idx[di]],
        demand_edge_idx=em[graph.demand_edge_idx[di]], edge_terminal_idx=tm[graph.edge_terminal_idx[ei]],
    )
    return g, int(fm[flow])


def verify(args, output):
    """逐事件核对首末决策，覆盖高竞争步和轮末低竞争步。"""
    snapshot_machine(output / "machine_before.txt")
    _, _, _, model = initial(args.run, device="cpu")
    model.eval()
    events = json.loads(args.selection.read_text())
    previous = None
    checks = []
    with torch.inference_mode(), make_progress(total=len(events), desc="局部 Actor 等价核对", unit="event") as bar:
        for idx_ev, (name, index, k) in enumerate(events, 1):
            if name != previous:
                rollout = torch.load(args.capture / name, weights_only=False)
                previous = name
            # 仅抽取实际带图的可训练样本（首末非平凡决策）进行全图 vs 局部图 logits 等价校验
            trainable_pos = [
                p for p, s in enumerate(rollout.flow_samples[index]) if s.graph is not None
            ]
            if trainable_pos:
                for pos in dict.fromkeys((trainable_pos[0], trainable_pos[-1])):
                    sample = rollout.flow_samples[index][pos]
                    local_graph, local_flow = subgraph(sample.graph, sample.flow_index)
                    ref = model.masked_distribution(sample.graph, sample.flow_index, sample.mask).logits
                    actual = model.masked_distribution(local_graph, local_flow, sample.mask).logits
                    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
                    error = float((actual[sample.mask]-ref[sample.mask]).abs().max())
                    checks.append(dict(worker=name, event=index, position=pos, k=k, max_abs_logprob_delta=error))
            if idx_ev % 32 == 0 or idx_ev == len(events):
                print(f"[{idx_ev}/{len(events)}] local equivalence verify", flush=True)
            bar.update()
    write_json(output / "equivalence.json", checks)



def footprint(args, output):
    """从固定事件重算严格依赖，单独保留可供原始双端点 encoder 使用的闭包。"""
    snapshot_machine(output / "machine_before.txt")
    events = json.loads(args.selection.read_text())
    previous = None
    rows = []
    with (
        (output / "strict_decisions.csv").open("w", encoding="utf-8", newline="") as out,
        make_progress(total=len(events), desc="严格 Actor 依赖", unit="event") as progress,
    ):
        for idx_ev, (name, index, k) in enumerate(events, 1):
            if name != previous:
                rollout = torch.load(args.capture / name, weights_only=False)
                previous = name
            for pos, sample in enumerate(rollout.flow_samples[index]):
                if sample.graph is None:
                    continue
                counts = dependencies(sample.graph, sample.flow_index)
                row = dict(worker=name, event=index, decision=pos, k=k, k_group=bucket(k), **counts)
                csv_row(out, row)
                rows.append(row)
            if idx_ev % 32 == 0 or idx_ev == len(events):
                print(f"[{idx_ev}/{len(events)}] local footprint", flush=True)
            progress.update()
    report = []
    for name in BINS:
        for gsl in (None, False, True):
            group = [r for r in rows if r["k_group"] == name and (gsl is None or gsl == r["gsl"])]
            if not group:
                continue
            row = dict(group=name, gsl=gsl, decisions=len(group),
                       events=len({(r["worker"], r["event"]) for r in group}))
            for level in ("strict", "local"):
                fractions = [[r[f"{level}_{k}"]/r[f"full_{k}"] for k in ("nodes", "relations")] for r in group]
                row[f"{level}_median"] = list(np.quantile(fractions, 0.5, axis=0))
                row[f"{level}_p90"] = list(np.quantile(fractions, 0.9, axis=0))
            report.append(row)
    write_json(output / "summary.json", report)



def local_suite(args, output):
    """串联执行 Heavy 局部子图耗时审计、logits 等价校验与严格依赖规模统计，并输出 WebUI 摘要。"""
    d_local = output / "local"
    d_verify = output / "verify"
    d_foot = output / "footprint"
    for folder in (d_local, d_verify, d_foot):
        folder.mkdir(parents=True, exist_ok=True)
    local(args, d_local)
    sub_args = Namespace(**{**vars(args), "selection": d_local / "selected_events.json"})
    verify(sub_args, d_verify)
    footprint(sub_args, d_foot)

    job_dir = getattr(args, "studio_job_dir", None)
    if job_dir is not None:
        foot_rows = json.loads((d_foot / "summary.json").read_text(encoding="utf-8"))
        checks = json.loads((d_verify / "equivalence.json").read_text(encoding="utf-8"))
        loc_rows = json.loads((d_local / "summary.json").read_text(encoding="utf-8"))
        max_delta = max((c["max_abs_logprob_delta"] for c in checks), default=0.0)
        pair_map = {(r["group"], r["gsl"]): r for r in loc_rows}
        lines = [
            "### Heavy Actor 局部子图依赖与等价性核对",
            "",
            f"- 局部子图 vs 全图最大 logits 绝对误差: `{max_delta:.3e}`（核对样本数: `{len(checks)}`）",
            "",
            "| K 分层 | GSL | 决策数 | Strict 节点占比 (P50) | Strict 关系占比 (P50) | Local 节点占比 (P50) | Local 关系占比 (P50) | 端口计数耗时占比 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in foot_rows:
            if r["gsl"] is not None:
                continue
            pr = pair_map.get((r["group"], None))
            frac = pr["count_time_fraction"]["mean"] if pr and pr.get("count_time_fraction") else 0.0
            lines.append(
                f"| {r['group']} | All | {r['decisions']} | "
                f"{100.0 * r['strict_median'][0]:.1f}% | {100.0 * r['strict_median'][1]:.1f}% | "
                f"{100.0 * r['local_median'][0]:.1f}% | {100.0 * r['local_median'][1]:.1f}% | "
                f"{100.0 * frac:.1f}% |"
            )
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
