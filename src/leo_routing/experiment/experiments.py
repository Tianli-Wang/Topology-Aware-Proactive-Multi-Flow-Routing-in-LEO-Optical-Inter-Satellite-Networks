"""在相同外生输入上比较非学习路由基线，并保存有限窗口统计。

这里不训练神经网络，也不把若干步的均值叫作稳态平均成本。每个
“策略 × 随机种子”都有独立环境；同种子的策略使用相同星座、业务参数
和评价步数。实际观察到的到达任务另存摘要指纹，用于检查配对是否成立。
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import csv
from dataclasses import asdict, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
from time import perf_counter

from leo_routing.core.progress import make_progress


# 分项名称与环境成本分解保持一致，额外事件只影响其原有环境成本。
_COMPONENTS = ('waiting', 'interruption', 'latency', 'rejection', 'switch', 'pat_start', 'invalid')
_AGGREGATE_METRICS = (
    'mean_cost', 'total_cost', 'completion_rate', 'rejection_rate', 'mean_completion_seconds',
    'mean_propagation_seconds', 'arrivals', 'completions', 'rejections', 'unfinished',
    'switches', 'pat_starts', 'isl_starts', 'gsl_starts', 'invalid', 'delivered_bits',
    'waiting_flow_seconds', 'interruption_flow_seconds', 'elapsed_seconds',
) + tuple('mean_cost_' + name for name in _COMPONENTS)


def _write_json(path: Path, value: dict) -> None:
    """拒绝非标准 JSON 数值，保留 None 为 null，避免无样本被误记成零。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _write_csv(path: Path, rows: list[dict]) -> None:
    """UTF-8 BOM 便于直接用 Windows Excel 查看，不改变指标计算。"""
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _remember_arrivals(snapshot, observed: dict) -> None:
    """只记录已经到达并出现在当前快照中的任务，不预取未来业务。

    当前环境中新到达任务需等下个决策时刻才可接入，因此本步快照中
    可完整看到它们；记录原始 total_data，不使用受路由动作影响的剩余量。
    """
    for task in snapshot.flows.values():
        if task.id not in observed:
            observed[task.id] = (task.id, task.source, task.destination, task.arrival_time,
                                 task.total_data, task.rate)


def _aggregate(rows: list[dict]) -> list[dict]:
    """按策略汇总跨种子的均值与样本标准差，使用每个指标的有效样本数。

    没有完成任务时其完成时间为 None，不能把它作为零秒样本纳入均值。
    只有一个有效种子时样本标准差无定义，输出 None 而非假装没有波动。
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row['policy']].append(row)
    result = []
    for policy, runs in groups.items():
        for metric in _AGGREGATE_METRICS:
            values = [run[metric] for run in runs if run.get(metric) is not None]
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f'指标出现非有限值：{policy}/{metric}')
            result.append({'policy': policy, 'metric': metric, 'n': len(values),
                           'mean': mean(values) if values else None,
                           'sample_std': stdev(values) if len(values) > 1 else None})
    return result


def run_comparison(raw_config: dict, policies: list[str], seeds: list[int], steps: int,
                   output_dir: Path, *, show_progress: bool = False) -> dict:
    """执行公平的多策略、多种子有限窗对照，不重置片段或暗中加预热。

    参数在创建输出目录前验证。输出目录非空则拒绝，防止覆盖已完成或
    中断的实验。若中途失败，comparison.json 保留失败状态和已完成运行，
    后续使用者不会把部分结果误认为完整比较。
    """
    # 延迟导入避免 cli -> experiments -> cli 的模块初始化循环。
    from leo_routing.baseline.btrdr_rand import make_policy
    from leo_routing.cli import _make_environment, _write_network_tables

    if not isinstance(raw_config, dict):
        raise ValueError('raw_config 必须是配置字典')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('比较步数必须是正整数')
    if not policies or len(set(policies)) != len(policies):
        raise ValueError('策略列表不能为空且不能重复')
    if any(not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name) for name in policies):
        raise ValueError('策略名称必须是安全的英文标识符')
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError('种子列表必须包含整数且不能为空')
    if len(set(seeds)) != len(seeds):
        raise ValueError('配对种子不能重复')
    baseline_parameters = raw_config.get('baselines', {})
    if not isinstance(baseline_parameters, dict):
        raise ValueError('baselines 必须是策略参数字典')
    # 工厂负责核验已知策略及参数范围，不允许到半途才发现拼写错误。
    for name in policies:
        make_policy(name, deepcopy(baseline_parameters.get(name)))
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f'比较输出目录非空，请指定新目录：{output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'status': 'running', 'comparison_type': 'paired_seeds_finite_window',
        'policies': list(policies), 'seeds': list(seeds), 'steps_per_run': steps,
        'warmup_steps': 0,
        'notes': [
            '同一种子共享外生业务输入，每个策略使用独立环境。',
            '无隐式预热；完成率和完成时间是有限窗口指标，未完成任务仍留在网络。',
            '平均完成时间仅对已完成任务计算，传播时延按正在服务的流秒加权。',
            'elapsed_seconds 仅统计决策循环，不含环境初始化和首次构图。',
            '不根据样本均值宣称稳态收敛、统计显著或全网最优。',
        ],
        'runs': [],
    }
    _write_json(output_dir / 'comparison.json', manifest)
    fingerprints = {}
    total_steps = len(policies) * len(seeds) * steps
    try:
        with make_progress(
            total=total_steps,
            desc="compare",
            unit="step",
            enabled=show_progress,
        ) as pbar:
            for name in policies:
                for seed in seeds:
                    pbar.set_postfix(policy=name, seed=seed, refresh=False)
                    env = _make_environment(seed, deepcopy(raw_config))
                    policy = make_policy(name, deepcopy(baseline_parameters.get(name)))
                    run_dir = output_dir / name / f'seed_{seed}'
                    run_dir.mkdir(parents=True)
                    _write_network_tables(env, run_dir)
                    parameters = (
                        {f.name: getattr(policy, f.name) for f in fields(policy) if f.init}
                        if is_dataclass(policy)
                        else baseline_parameters.get(name, {}) or {}
                    )
                    _write_json(run_dir / 'config.json', {
                        'scenario': env.scenario_config, 'environment': asdict(env.config),
                        'policy': name, 'policy_class': type(policy).__name__, 'baseline_parameters': parameters,
                        'seed': seed, 'steps': steps,
                    })
                    component_totals = dict.fromkeys(_COMPONENTS, 0.0)
                    observed = {}
                    snapshot = env.observe()
                    _remember_arrivals(snapshot, observed)
                    start = perf_counter()
                    with (run_dir / 'steps.jsonl').open('w', encoding='utf-8') as stream:
                        for _ in range(steps):
                            if hasattr(policy, 'decide'):
                                order, actions = policy.decide(env, snapshot)
                                result = env.step(actions, order=order)
                            else:
                                actions = policy.select(snapshot)
                                result = env.step(actions)
                            if result.terminated or result.truncated:
                                raise RuntimeError('基线比较需要持续运行环境，不允许中途终止')
                            snapshot = result.snapshot
                            _remember_arrivals(snapshot, observed)
                            pbar.update(1)
                            for component in _COMPONENTS:
                                component_totals[component] += result.components.get(component, 0.0)
                            row = {'step': snapshot.step_index, 'time': snapshot.time,
                                   'cost': result.cost, 'reward': result.reward,
                                   'components': result.components, 'events': result.events,
                                   'unfinished': len(snapshot.flows),
                                   'requests': [{'flow_id': fid, 'kind': action.kind.value,
                                                 'path': [[e.i, e.k, e.j, e.m] for e in action.path or ()]}
                                                for fid, action in sorted(actions.items())]}
                            # 请求和执行后的状态并列，不能把请求路径误当成已服务路。
                            row['flows_after'] = [
                                {'id': flow.id, 'source_node': flow.source, 'destination_node': flow.destination,
                                 'remaining_bits': flow.remaining_data,
                                 'service_path': [[e.i, e.k, e.j, e.m] for e in flow.service_path or ()],
                                 'target_path': [[e.i, e.k, e.j, e.m] for e in flow.target_path or ()]}
                                for flow in snapshot.flows.values()]
                            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                            if hasattr(policy, 'last_diagnostics'):
                                with (run_dir / 'candidates.jsonl').open('a', encoding='utf-8') as diagnostics:
                                    diagnostics.write(json.dumps({'step': snapshot.step_index, 'flows': policy.last_diagnostics}, ensure_ascii=False) + '\n')
                    elapsed = perf_counter() - start
                    arrival_rows = sorted(observed.values(), key=lambda row: (row[3], row[0]))
                    fingerprint = hashlib.sha256(json.dumps(arrival_rows, separators=(',', ':'),
                                                           allow_nan=False).encode('utf-8')).hexdigest()
                    if seed in fingerprints and fingerprints[seed] != fingerprint:
                        raise RuntimeError(f'同种子的实际到达序列不同，不能配对比较：seed={seed}')
                    fingerprints[seed] = fingerprint
                    summary = env.summary()
                    summary.update(policy=name, seed=seed, elapsed_seconds=elapsed,
                                   total_cost=sum(component_totals.values()),
                                   actual_arrivals_sha256=fingerprint,
                                   cost_component_totals=component_totals,
                                   mean_cost_components={key: value / steps for key, value in component_totals.items()})
                    _write_json(run_dir / 'summary.json', summary)
                    # CSV 只保留标量；逐城市指标和成本字典仍完整保留于该运行的 JSON。
                    flat = {'policy': name, 'seed': seed,
                            **{key: value for key, value in summary.items()
                               if key not in ('policy', 'seed') and isinstance(value, (int, float, str, type(None)))},
                            **{'mean_cost_' + key: value / steps for key, value in component_totals.items()}}
                    manifest['runs'].append(flat)
                    _write_csv(output_dir / 'runs.csv', manifest['runs'])
                    _write_json(output_dir / 'comparison.json', manifest)
        aggregates = _aggregate(manifest['runs'])
        _write_csv(output_dir / 'aggregate.csv', aggregates)
        manifest.update(status='complete', run_count=len(manifest['runs']), aggregate=aggregates,
                        paired_arrivals_verified=True)
        _write_json(output_dir / 'comparison.json', manifest)
        return manifest
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__, error=str(error))
        _write_json(output_dir / 'comparison.json', manifest)
        raise
