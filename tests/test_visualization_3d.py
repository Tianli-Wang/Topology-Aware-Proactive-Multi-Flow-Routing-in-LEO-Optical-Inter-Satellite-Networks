"""核验三维坐标与相机数学，不依赖浏览器绘图或第三方三维库。

这些断言以 Python 仿真几何作为独立参照，覆盖初相位、自转率、WGS84 地面站、
投影方向和地球遮挡，避免只重复 JavaScript 实现而漏掉单位或矩阵转置错误。
"""

from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from leo_routing.scenario.constellation import ConstellationConfig, GroundStation
from leo_routing.scenario.mega_constellation import WalkerMegaGeometry


_MATH_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'external/Satellate-2D-visualization/leo_routing_3d_math.js'
)


def _evaluate_node(script: str, payload=None):
    """通过标准输入传递 JSON，避免路径、城市名或换行参与命令行转义。

    每个调用仅执行真实数学模块及测试查询；UTF-8 显式指定以兼容 Windows 默认 GBK。
    未安装 Node.js 时跳过这些前端数学测试，不妨碍纯 Python 仿真测试运行。
    """
    node = shutil.which('node')
    if node is None:
        pytest.skip('三维前端数学测试需要 Node.js')
    prefix = (
        "const math=require(process.argv[1]);"
        "const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));"
    )
    result = subprocess.run(
        [node, '-e', prefix + script, str(_MATH_SCRIPT)],
        input=json.dumps(payload, ensure_ascii=True),
        capture_output=True,
        text=True,
        encoding='utf-8',
        check=True,
        timeout=20,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    'config, initial_angle, rotation_rate',
    [
        (ConstellationConfig(), 0.0, 7.2921150e-5),
        # 更换地球半径、轨道面数、倾角和初始角，避免默认值恰好掩盖单位错误。
        (
            ConstellationConfig(
                planes=3, satellites_per_plane=5, phase_factor=2,
                altitude_km=800, inclination_deg=97.6, earth_radius_km=6400, use_j2=True,
            ),
            37.5,
            1.1e-4,
        ),
    ],
)
def test_satellite_ecef_matches_simulation(config, initial_angle, rotation_rate):
    """跨时刻逐星比较归一化 ECEF，首星编号 0 和最后一星都必须正确。"""
    geometry = WalkerMegaGeometry(
        config, [], geometry_step_seconds=5.0, precompute_horizon_s=20.0,
        initial_greenwich_angle_deg=initial_angle, earth_rotation_rate=rotation_rate,
        start_time_offset_s=125.0,
    )
    times = [0.0, 5.0, 100.125, 6000.0]
    payload = {
        'c': asdict(config),
        'scenario': {
            'initial_greenwich_angle_deg': initial_angle,
            'start_time_offset_s': 125.0,
            'earth_rotation_rate': rotation_rate,
        },
        'times': times,
        'count': config.satellite_count,
    }
    actual = _evaluate_node(
        "console.log(JSON.stringify(input.times.map(t=>Array.from({length:input.count},"
        "(_,id)=>math.satellite(input.c,input.scenario,t,id)))));",
        payload,
    )
    for index, time in enumerate(times):
        expected = geometry.positions(time)
        for node in range(config.satellite_count):
            normalized = [coordinate / (config.earth_radius_km * 1000) for coordinate in expected[node]]
            assert actual[index][node] == pytest.approx(normalized, abs=2e-14)
            assert math.sqrt(sum(value**2 for value in actual[index][node])) == pytest.approx(
                1 + config.altitude_km / config.earth_radius_km,
            )


def test_ground_ecef_matches_wgs84_with_altitude():
    """地面节点按 WGS84 椭球和高度换算；地理纬度不能直接代入球面坐标。"""
    stations = [
        GroundStation(100, '赤道', 0, 0),
        GroundStation(101, '东经九十度', 0, 90),
        GroundStation(102, '北极', 90, -180, 0.2),
        GroundStation(103, '南半球高站', -35.7, 149.1, 1.9),
        GroundStation(104, '中纬度', 39.9042, 116.4074),
    ]
    earth_radius = 6400.0
    payload = {
        'earthRadius': earth_radius,
        'stations': [asdict(station) for station in stations],
    }
    actual = _evaluate_node(
        "console.log(JSON.stringify(input.stations.map(s=>math.ground(s,input.earthRadius))));",
        payload,
    )
    for index, station in enumerate(stations):
        expected = [coordinate / (earth_radius * 1000) for coordinate in station.ecef_m]
        assert actual[index] == pytest.approx(expected, abs=2e-14)
    # 北极半径小于赤道，证明使用的是椭球而非相同半径的球体。
    assert abs(actual[2][2]) < actual[0][0]


def test_perspective_projection_orientation_and_clipping():
    """相机从 +X 看向原点：+Y 向屏幕右，+Z 向屏幕上，并裁掉相机背后的点。"""
    actual = _evaluate_node('''
const eye=[3,0,0], view=math.lookAt(eye);
const perspective=math.perspective(2);
const matrix=math.multiply(perspective,view);
const project=point=>math.project(point,matrix,800,400);
console.log(JSON.stringify({
    center:project([0,0,0]), right:project([0,0.2,0]), up:project([0,0,0.2]),
    behind:project([4,0,0]), tooNear:project([2.99,0,0]), tooFar:project([-100,0,0]),
    view, identityProduct:math.multiply([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],matrix), matrix,
}));
''')
    assert actual['center']['x'] == pytest.approx(400)
    assert actual['center']['y'] == pytest.approx(200)
    assert actual['right']['x'] > 400
    assert actual['up']['y'] < 200
    assert actual['behind'] is None
    assert actual['tooNear'] is None
    assert actual['tooFar'] is None
    assert actual['identityProduct'] == pytest.approx(actual['matrix'])
    # 列主序视图矩阵的最后一列将相机位置平移到原点；原点位于相机前方 z=-3。
    assert actual['view'][12:16] == pytest.approx([0, 0, -3, 1])


def test_look_at_off_axis_target_and_aspect_ratio():
    """目标不在地心时仍位于画面中心，改变视口宽高比不会把圆形拉成椭圆。"""
    actual = _evaluate_node('''
const eye=[2.4,1.7,1.2], target=[0.1,-0.2,0.05];
const view=math.lookAt(eye,target);
const wide=math.multiply(math.perspective(2),view);
const square=math.multiply(math.perspective(1),view);
console.log(JSON.stringify({
    centered:math.project(target,wide,800,400),
    wide:math.project([0.3,0.4,0.1],wide,800,400),
    square:math.project([0.3,0.4,0.1],square,400,400),
}));
''')
    assert actual['centered']['x'] == pytest.approx(400)
    assert actual['centered']['y'] == pytest.approx(200)
    assert actual['wide']['x'] - 400 == pytest.approx(actual['square']['x'] - 200)
    assert actual['wide']['y'] == pytest.approx(actual['square']['y'])


@pytest.mark.parametrize('height', [3, -3])
def test_exact_polar_camera_remains_nondegenerate(height):
    """精确从南北极观察时改用备用上向量，视图基底仍须正交且有单位长度。

    固定使用 Z 轴作为上向量会与极点视线平行，造成屏幕两个坐标都塌缩到中心；
    因此除检查地心居中，还要检查地球两条横向方向确实能投影成独立的屏幕轴。
    """
    actual = _evaluate_node('''
const view=math.lookAt([0,0,input.height]);
const matrix=math.multiply(math.perspective(1),view);
console.log(JSON.stringify({view,center:math.project([0,0,0],matrix,400,400),
    x:math.project([0.2,0,0],matrix,400,400),
    y:math.project([0,0.2,0],matrix,400,400)}));
''', {'height': height})
    assert actual['center']['x'] == pytest.approx(200)
    assert actual['center']['y'] == pytest.approx(200)
    basis = [[actual['view'][column * 4 + row] for column in range(3)] for row in range(3)]
    for axis in basis:
        assert sum(value**2 for value in axis) == pytest.approx(1)
    for first, second in ((0, 1), (0, 2), (1, 2)):
        assert sum(a * b for a, b in zip(basis[first], basis[second])) == pytest.approx(0)
    assert abs(actual['x']['x'] - 200) > 1
    assert actual['x']['y'] == pytest.approx(200)
    assert actual['y']['x'] == pytest.approx(200)
    assert actual['y']['y'] < 200


def test_earth_occlusion_near_far_and_orbital_limb():
    """仅在视线先穿地球时隐藏对象；近侧地面点和越过地球边缘的卫星应可见。"""
    actual = _evaluate_node('''
const eye=[3,0,0];
const points={nearGround:[1,0,0],farGround:[-1,0,0],nearSatellite:[1.08,0,0],
    farSatellite:[-1.08,0,0],limbSatellite:[0,1.1,0],farLimb:[-0.5,0.7,0],inside:[0,0,0]};
const visibility=Object.fromEntries(Object.entries(points).map(([name,p])=>[name,math.occluded(p,eye)]));
// 用显式球体检查精确切线；球与 x=3 观察点的切点 x=1/3。
const tangent=[1/3,Math.sqrt(8)/3,0];
visibility.tangent=math.occluded(tangent,eye,[1,1,1]);
console.log(JSON.stringify(visibility));
''')
    assert actual == {
        'nearGround': False,
        'farGround': True,
        'nearSatellite': False,
        'farSatellite': True,
        'limbSatellite': False,
        'farLimb': True,
        'inside': True,
        'tangent': False,
    }


def test_occlusion_respects_custom_ellipsoid_axes():
    """极半径改变时遮挡结果应随之变化，避免隐藏地球边缘上方的轨道对象。"""
    actual = _evaluate_node('''
const eye=[3,0,0],point=[0,0,0.8];
console.log(JSON.stringify({sphere:math.occluded(point,eye,[1,1,1]),
    oblate:math.occluded(point,eye,[1,1,0.5]),samePosition:math.occluded(eye,eye)}));
''')
    assert actual == {'sphere': True, 'oblate': False, 'samePosition': False}
