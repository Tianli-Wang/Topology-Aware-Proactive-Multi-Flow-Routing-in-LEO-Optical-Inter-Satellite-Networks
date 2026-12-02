"""实验命令行：统一随机种子、配置快照和可追溯输出。

示例：python -m leo_routing simulate --steps 200 --policy btrdr_rand
学习依赖采用延迟导入，因此仅运行基线无需安装 PyTorch。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime
import json
from pathlib import Path
import sys

from leo_routing.core.config import CostWeights, EnvConfig
from leo_routing.core.environment import RoutingEnv
from leo_routing.core.progress import make_progress
from leo_routing.scenario.mega_constellation import make_mega_constellation
from leo_routing.scenario.scenario import make_small_constellation
from leo_routing.scenario.two_flow import make_two_flow_contention_scenario
from leo_routing.baseline.btrdr_rand import BASELINE_NAMES, POLICY_REGISTRY, make_policy


def _positive_int(value: str) -> int:
    """在解析阶段拒绝空实验，防止零步均值误导用户。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number



def _read_config(path: Path | None) -> dict:
    """读取 JSON 配置，未知顶层字段报错而不是悄悄忽略拼写错误。"""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) - {"environment", "training", "scenario", "baselines"}:
        raise ValueError("配置应仅含 environment、training、scenario、baselines")
    if not isinstance(data.get('baselines', {}), dict):
        raise ValueError('baselines 必须为策略参数映射')
    for name, parameters in data.get('baselines', {}).items():
        make_policy(name, parameters)
    return data


def _make_environment(seed: int, raw: dict) -> RoutingEnv:
    """构造星座或两流验收场景；替换真实星历时保持 RoutingEnv 接口即可。"""
    scenario = raw.get('scenario', {'kind': 'small_constellation'})
    if not isinstance(scenario, dict):
        raise ValueError('scenario 必须为 JSON 对象')
    kind = scenario.get('kind', 'small_constellation')
    if kind == 'small_constellation':
        default, geometry, traffic, resolved_scenario = make_small_constellation(seed, scenario)
    elif kind == 'mega_constellation':
        default, geometry, traffic, resolved_scenario = make_mega_constellation(seed, scenario)
    elif kind == 'two_flow':
        default, geometry, traffic, resolved_scenario = make_two_flow_contention_scenario(seed, scenario)
    else:
        raise ValueError('未知场景类型：当前支持 small_constellation、mega_constellation 与 two_flow')
    config = {**asdict(default), **raw.get("environment", {})}
    config["weights"] = CostWeights(**config["weights"])
    env = RoutingEnv(EnvConfig(**config), geometry, traffic)
    env.scenario_config = resolved_scenario
    return env


def _write_network_tables(env, output):
    """把本次实际使用的节点编号和城市源宿表随实验导出，避免猜测映射。"""
    geometry = env.geometry
    if not hasattr(geometry, 'stations'):
        return
    with (output / 'nodes.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('node_id', 'kind', 'name', 'latitude_deg', 'longitude_deg'))
        for node in geometry.nodes:
            station = geometry.stations.get(node)
            writer.writerow((node, 'ground' if station else 'satellite', geometry.node_names[node],
                             station.latitude_deg if station else '', station.longitude_deg if station else ''))
    with (output / 'traffic_pairs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        columns = ['pair_name', 'source_station', 'destination_station', 'source_node',
                   'destination_node', 'arrival_rate_per_second']
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(geometry.traffic_pairs)


def _write_json(path: Path, value: dict) -> None:
    """标准 JSON 输出保留中文，禁止 NaN/Infinity 混入统计结果。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="低轨光学网络主动多流路由研究框架（默认72星与十对城市）")
    commands = parser.add_subparsers(dest="command", required=True)
    # 可视化只读取已完成的实验日志，不重跑随机业务，也不修改原实验文件。
    build = commands.add_parser("build-constellation", help="导出小星座的轨道位置与几何可见边")
    build.add_argument("--config", type=Path, default=Path("configs/constellation_small.json"))
    build.add_argument("--output", type=Path, default=None)
    for name, help_text in (("simulate", "运行领域参考基线 BTRDR-Rand"), ('compare', '按相同种子批量比较非学习策略'),
                            ("train", "运行连续物理时间异构图 GNN–MAPPO 训练"),
                            ("evaluate", "加载训练权重并在独立场景上评估")):
        command = commands.add_parser(name, help=help_text)
        if name == 'compare':
            command.add_argument('--seeds', type=int, nargs='+', default=[7, 11], help='配对业务随机种子')
        else:
            command.add_argument("--seed", type=int, default=7, help="输入业务及策略的随机种子")
        command.add_argument("--config", type=Path, help="JSON 配置；命令行选项优先")
        command.add_argument('--scenario', choices=('small_constellation', 'mega_constellation', 'two_flow'), default=None,
                             help='72星场景、1584星全球场景或两流 Gate 2 验收场景')
        command.add_argument("--output", type=Path, help="输出目录；默认 outputs/命令_时间戳")
        command.add_argument("--no-progress", action="store_true", help="关闭实时进度条显示")
        if name in ("simulate", "evaluate", 'compare'):
            command.add_argument("--steps", type=_positive_int, default=20 if name == 'compare' else 200)
            if name == "simulate":
                command.add_argument("--policy", choices=tuple(POLICY_REGISTRY), default="btrdr_rand")
            elif name == 'compare':
                command.add_argument('--policies', nargs='+', choices=BASELINE_NAMES, default=list(BASELINE_NAMES))
            else:
                command.add_argument("--checkpoint", type=Path, required=True)
                command.add_argument("--order-seed", type=int, default=None)
        else:
            command.add_argument("--updates", type=_positive_int, default=None)
            command.add_argument("--rollout-steps", type=_positive_int, default=None)
            command.add_argument("--order-mode", choices=("random", "arrival", "reverse"))
            command.add_argument("--order-seed", type=int, default=None)
            command.add_argument("--arch", choices=("r3_hetero", "r2_attention"), default=None)
            command.add_argument("--clip-mode", choices=("per_flow", "joint"), default=None)
            command.add_argument("--ablate-share", action="store_true", help="消融同边共享消息 m^share")
            command.add_argument("--ablate-port", action="store_true", help="消融端口争用消息 m^port")
            command.add_argument("--no-lookahead", action="store_true", help="关闭路径级星历前瞻特征")
            command.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    args = parser.parse_args(argv)
    try:
        # 星座导出是独立流程：读取专用星座配置并生成几何数据，
        # 完成后直接返回，不创建路由环境，也不进入策略仿真。
        if args.command == "build-constellation":
            from leo_routing.scenario.constellation import ConstellationConfig, export_constellation

            config = ConstellationConfig(**json.loads(args.config.read_text(encoding="utf-8-sig")))
            output = args.output or Path("outputs") / f"constellation_{datetime.now():%Y%m%d_%H%M%S_%f}"
            summary = export_constellation(config, output)
            print(json.dumps({"output": str(output.resolve()), "summary": summary}, ensure_ascii=False, indent=2))
            return
        raw = _read_config(args.config)
        # 批量比较为每组“策略、种子”创建独立环境，并由实验模块
        # 负责配对业务输入、逐次结果与汇总；完成后不再进入单次运行流程。
        if args.command == 'compare':
            from leo_routing.experiment.experiments import run_comparison

            if args.scenario is not None and raw.get('scenario', {}).get('kind') != args.scenario:
                raw['scenario'] = {'kind': args.scenario}
            output = args.output or Path('outputs') / f'baseline_compare_{datetime.now():%Y%m%d_%H%M%S_%f}'
            result = run_comparison(
                raw,
                args.policies,
                args.seeds,
                args.steps,
                output,
                show_progress=not args.no_progress,
            )
            print(json.dumps({'output': str(output.resolve()), 'status': result['status'],
                              'runs': result['run_count'], 'paired_arrivals_verified': result['paired_arrivals_verified']},
                             ensure_ascii=False, indent=2))
            return
        policy = None
        # 评估先加载训练检查点，再决定环境和场景配置；单次基线仿真
        # 和训练在这里暂不创建策略，因此 policy 保持为 None。
        if args.command == "evaluate":
            import torch
            from .learning.trainer import load_policy

            # 评估默认复用训练时的物理参数和动作集，避免无意为策略新增
            # 未训练的 REJECT 动作。显式 --config 才覆盖这些研究设定。
            torch.set_num_threads(1)
            policy = (load_policy(args.checkpoint) if args.order_seed is None
                      else load_policy(args.checkpoint, order_seed=args.order_seed))
            if args.config is None and policy.environment_config:
                raw["environment"] = policy.environment_config
            if args.config is None and args.scenario is None:
                # 缺少场景元数据时无法判断训练场景，必须显式提供配置，
                # 避免把历史检查点悄悄用于不同的物理场景。
                if not policy.scenario_config:
                    raise ValueError('检查点缺少场景信息，请显式提供 --config 或 --scenario')
                raw['scenario'] = policy.scenario_config
        # 显式场景选项优先；切换场景类型时丢弃原类型的专属参数，
        # 让新场景使用其自身默认配置。
        if args.scenario is not None:
            if raw.get('scenario', {}).get('kind') != args.scenario:
                raw['scenario'] = {'kind': args.scenario}
        env = _make_environment(args.seed, raw)


        # 显式配置覆盖检查点中的环境设定时，使加载策略使用环境实际的拒绝动作开关。
        if policy is not None and args.config is not None:
            policy.allow_rejection = env.config.allow_rejection
        output = args.output or Path("outputs") / f"{args.command}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"输出目录非空，请指定新目录以保留既有实验：{output}")
        _write_network_tables(env, output)
        resolved = {
            "scenario": env.scenario_config, "seed": args.seed,
            "environment": asdict(env.config), "command": args.command,
        }


        # 基线仿真和检查点评估共用同一决策循环；区别仅在于策略的来源。
        if args.command in ("simulate", "evaluate"):
            if args.command == "simulate":
                # 从基线注册表构造策略，并仅提取初始化公开参数，避免运行时 RNG 等内部字段进入 JSON。
                policy = make_policy(args.policy, raw.get('baselines', {}).get(args.policy))
                parameters = (
                    {f.name: getattr(policy, f.name) for f in fields(policy) if f.init}
                    if is_dataclass(policy)
                    else {}
                )
                resolved.update(policy=args.policy, policy_class=type(policy).__name__,
                                baseline_parameters=parameters, steps=args.steps)
            else:
                # 评估使用前面加载的策略，并记录检查点路径以便追溯。
                resolved.update(policy="trained_deterministic", steps=args.steps,
                                checkpoint=str(args.checkpoint.resolve()))
            _write_json(output / "config.json", resolved)


            # 每行记录一个真实决策区间，既可事后绘图，也可核对成本分解。
            policy_label = args.policy if args.command == "simulate" else "evaluate"
            with (output / "steps.jsonl").open("w", encoding="utf-8") as stream:
                snapshot = env.observe()

                with make_progress(
                    range(args.steps),
                    total=args.steps,
                    desc=f"{args.command}({policy_label})",
                    unit="step",
                    enabled=not args.no_progress,
                ) as pbar:
                    for _ in pbar:
                        result = (policy.step(env, snapshot) if (args.command == "evaluate" or hasattr(policy, "step"))
                                  else env.step(policy.select(snapshot)))
                        snapshot = result.snapshot
                        pbar.set_postfix(t=f"{env.time:.1f}s", flows=len(env.flows), refresh=False)
                        row = {"step": env.step_index, "time": env.time, "cost": result.cost,
                               "reward": result.reward, "components": result.components,
                               "events": result.events, "unfinished": len(env.flows)}
                        # 路径仍用终端对表示，配合 nodes.csv 可还原“城市—卫星—城市”。
                        row['flows'] = [{'id': f.id, 'source_node': f.source, 'destination_node': f.destination,
                                         'remaining_bits': f.remaining_data,
                                         'service_path': [[e.i, e.k, e.j, e.m] for e in f.service_path or ()],
                                         'target_path': [[e.i, e.k, e.j, e.m] for e in f.target_path or ()]}
                                        for f in env.flows.values()]
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        if hasattr(policy, 'last_diagnostics'):
                            with (output / 'candidates.jsonl').open('a', encoding='utf-8') as diagnostics:
                                diagnostics.write(json.dumps({'step': env.step_index, 'flows': policy.last_diagnostics}, ensure_ascii=False) + '\n')
            summary = env.summary()
            _write_json(output / "summary.json", summary)
        else:
            # 剩余命令为 train：仅在训练时导入学习模块，合并训练参数后启动训练。
            # 这样运行非学习基线时不需要导入 PyTorch。
            from .learning.trainer import TrainConfig, train

            parameters = dict(raw.get("training", {}))
            parameters["seed"] = args.seed
            if args.updates is not None:
                parameters["updates"] = args.updates
            if args.rollout_steps is not None:
                parameters["rollout_steps"] = args.rollout_steps
            if args.order_mode is not None:
                parameters["order_mode"] = args.order_mode
            if args.order_seed is not None:
                parameters["order_seed"] = args.order_seed
            if args.arch is not None:
                parameters["arch"] = args.arch
            if args.clip_mode is not None:
                parameters["clip_mode"] = args.clip_mode
            if args.ablate_share:
                parameters["ablate_share"] = True
            if args.ablate_port:
                parameters["ablate_port"] = True
            if args.no_lookahead:
                parameters["use_lookahead"] = False
            if args.device is not None:
                parameters["device"] = args.device
            training = TrainConfig(**parameters)
            resolved["training"] = asdict(training)
            _write_json(output / "config.json", resolved)
            summary = train(env, training, output, show_progress=not args.no_progress)
        # 完整配置和逐城市统计写入文件；终端只打印概要，避免城市表淹没结果。
        brief = {k: v for k, v in summary.items() if k not in
                 ('per_pair', 'config', 'environment_config', 'scenario_config')}
        if 'environment' in brief:
            brief['environment'] = {k: v for k, v in brief['environment'].items() if k != 'per_pair'}
        print(json.dumps({"output": str(output.resolve()), "summary": brief}, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, OSError, ImportError) as error:
        # 将常见配置、文件和依赖错误转换为命令行错误退出状态。
        # 依赖缺失和配置错误提供短消息；程序内部异常保留 traceback 供研究调试。
        print(f"运行失败：{error}", file=sys.stderr)
        raise SystemExit(2) from error
