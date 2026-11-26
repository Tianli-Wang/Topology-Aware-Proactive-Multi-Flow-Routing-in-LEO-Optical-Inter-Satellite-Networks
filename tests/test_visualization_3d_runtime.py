"""以真实仿真快照执行完整三维页面脚本；用桩替代 DOM 和 WebGL 设备。

此检查验证脚本接线、事件和 GPU 缓冲区使用，不等同于浏览器视觉或硬件着色验证。
"""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from leo_routing.baseline.baselines import make_policy
from leo_routing.cli import _make_environment


def test_full_3d_page_runtime_and_interactions():
    """运行 20 步真实路由后，核验三维初始化、连续帧和鼠标交互。

    直接使用环境执行后的服务/目标路径，避免构造不受物理执行器约束的伪快照。
    所有数据只经标准输入进入 Node；不会打开浏览器、访问 URL 或请求网络。
    """
    node = shutil.which('node')
    if node is None:
        pytest.skip('三维运行时测试需要 Node.js')
    env = _make_environment(7, {'environment': {'generate_candidates': False}})
    policy = make_policy('shortest')
    snapshot = env.observe()
    frames = []
    for _ in range(20):
        result = env.step(policy.select(snapshot))
        snapshot = result.snapshot
        frames.append({
            'step': env.step_index,
            'time': env.time,
            'flows': [
                {
                    'id': flow.id, 'source_node': flow.source,
                    'destination_node': flow.destination, 'remaining_bits': flow.remaining_data,
                    'service_path': [[e.i, e.k, e.j, e.m] for e in flow.service_path or ()],
                    'target_path': [[e.i, e.k, e.j, e.m] for e in flow.target_path or ()],
                }
                for flow in env.flows.values()
            ],
        })
    assert any(flow['service_path'] for frame in frames for flow in frame['flows'])
    payload = {'run': {'scenario': env.scenario_config, 'label': '真实 shortest seed 7', 'frames': frames}}
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [node, str(Path(__file__).with_name('visualization_3d_runtime.cjs')),
         str(root / 'external/Satellate-2D-visualization')],
        input=json.dumps(payload, ensure_ascii=True),
        capture_output=True, text=True, encoding='utf-8', check=True, timeout=30,
    )
    report = json.loads(result.stdout)
    assert report['frames'] >= 10
    assert report['drawCalls'] > report['frames']
    assert report['satelliteCount'] == 72
    assert 'vertex_bounds' in report['assertions']
