"""核验回放坐标、两种日志格式及离线打包的安全边界。"""

import json
import math

import pytest

from leo_routing.scenario.scenario import make_small_constellation
import importlib.util
from pathlib import Path

# 展示适配器保存在子仓库；测试通过文件入口读取，避免在主包复制另一份实现。
_adapter = Path(__file__).resolve().parents[1] / 'external/Satellate-2D-visualization/export_leo_routes.py'
_spec = importlib.util.spec_from_file_location('export_leo_routes', _adapter)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
export_routes, load_run = _module.export_routes, _module.load_run


def write_run(path, field='flows'):
    """构造带已解析场景的实验目录，保留恶意标签文本用于检查内嵌转义。"""
    path.mkdir(parents=True)
    _, geometry, _, scenario = make_small_constellation()
    scenario['stations'][0]['station_name'] = '</script><script>alert(1)</script>'
    # 同步源宿表中的城市名，保证测试仍满足原始场景的引用约束。
    old_name = geometry.node_names[72]
    for pair in scenario['pairs']:
        for key in ('source_station', 'destination_station'):
            if pair[key] == old_name:
                pair[key] = scenario['stations'][0]['station_name']
    (path / 'config.json').write_text(json.dumps({'scenario': scenario, 'seed': 7, 'policy': 'shortest'}), encoding='utf-8')
    row = {'step': 1, 'time': 5, 'cost': 0, field: [
        {'id': 0, 'source_node': 72, 'destination_node': 73, 'remaining_bits': 1e6,
         'service_path': [[0, 4, 72, 0], [0, 0, 1, 0], [1, 4, 73, 0]], 'target_path': []}]}
    (path / 'steps.jsonl').write_text(json.dumps(row)+'\n', encoding='utf-8')
    return geometry


@pytest.mark.parametrize('field', ['flows', 'flows_after'])
def test_log_formats_and_coordinates(tmp_path, field):
    """坐标必须与原几何的同一时刻一致，不能沿用旧模板的 Starlink 参数。"""
    geometry = write_run(tmp_path / 'run', field)
    run = load_run(tmp_path / 'run')
    frame = run['frames'][0]
    x, y, z = geometry.positions(5)[0]
    assert frame['positions'][0] == pytest.approx([math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))])
    assert frame['flows'][0]['service_path'][0] == [0, 4, 72, 0]
    assert {tuple(pair) for pair in frame['visible_pairs']} == {(e.i, e.j) for e in geometry.visible_edges(5)}


def test_compare_discovery_escape_and_no_overwrite(tmp_path):
    """compare 根目录可自动发现运行，重复输入去重，已有页面不能被覆盖。"""
    root = tmp_path / 'comparison'
    run = root / 'shortest' / 'seed_7'
    write_run(run, 'flows_after')
    output = tmp_path / 'routes.html'
    assert export_routes([root, run], output) == 1
    text = output.read_text(encoding='utf-8')
    assert '/*__RUN_DATA__*/' not in text
    assert '</script><script>alert(1)</script>' not in text
    assert '\\u003c/script>' in text
    with pytest.raises(FileExistsError):
        export_routes([root], output)


def test_3d_export_cli_inlines_assets(tmp_path):
    """从独立脚本入口导出三维页，确认脚本、数据和纹理不再依赖相邻文件。"""
    import subprocess
    import sys

    run = tmp_path / 'run'
    write_run(run, 'flows_after')
    output = tmp_path / 'standalone_3d.html'
    # -I 去掉调用环境的 PYTHONPATH，验证子仓库脚本能自行定位主项目几何实现。
    process = subprocess.run([sys.executable, '-I', str(_adapter), '--run', str(run),
                              '--view', '3d', '--output', str(output)],
                             capture_output=True, text=True, encoding='utf-8', check=True)
    result = json.loads(process.stdout)
    assert result['view'] == '3d' and result['runs'] == 1
    text = output.read_text(encoding='utf-8')
    assert '<script src="leo_routing_adapter.js">' not in text
    assert '<script src="leo_routing_3d_math.js">' not in text
    assert '<script src="leo_routing_3d.js">' not in text
    assert '/*__RUN_DATA__*/' not in text
    assert 'data:image/jpeg;base64,' in text
    assert 'Leo3DMath' in text
    assert '</script><script>alert(1)</script>' not in text
    assert '\\u003c/script>' in text


def test_missing_flow_trace_is_rejected(tmp_path):
    """没有流状态的日志不能被误当成空流实验成功导出。"""
    run = tmp_path / 'run'
    write_run(run)
    (run / 'steps.jsonl').write_text('{"step":1,"time":5}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='缺少逐流路径'):
        load_run(run)


def test_original_template_layout_preserved():
    """用户要求复制原页面：CSS 必须完全一致，原有全部 DOM ID 必须保留。"""
    import re

    directory = _adapter.parent
    original = (directory / 'starLinkMultiFlowWebUI.html').read_text(encoding='utf-8')
    copy = (directory / 'leoRoutingWebUI.html').read_text(encoding='utf-8')
    assert re.search(r'<style>(.*?)</style>', original, re.S).group(1) == re.search(r'<style>(.*?)</style>', copy, re.S).group(1)
    assert set(re.findall(r'\bid="([^"]+)"', original)) <= set(re.findall(r'\bid="([^"]+)"', copy))


def test_project_adapter_runtime(tmp_path):
    """执行真实 JS 适配层，验证零基节点、源宿顺序、完成流消失和轨道坐标。"""
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('当前环境没有 Node.js')
    run_dir = tmp_path / 'run'
    geometry = write_run(run_dir)
    run = load_run(run_dir)
    # 第二帧已完成，不应沿用第一帧的路径。
    run['frames'].append({**run['frames'][0], 'time': 10, 'flows': []})
    payload = json.dumps([run], ensure_ascii=True)
    adapter = (_adapter.parent / 'leo_routing_adapter.js').read_text(encoding='utf-8').replace('/*__RUN_DATA__*/[]', payload)
    # DOM 桩仅接收控件写入；业务和轨道函数均使用真实适配脚本，不复制实现。
    prefix = '''
const assert=require('node:assert/strict');
const el=()=>({value:'',style:{},add(){},replaceChildren(){},before(){},setAttribute(){}});
const elements=new Map();const document={getElementById(id){if(!elements.has(id))elements.set(id,el());return elements.get(id);},querySelector:el,createElement:el};
function Option(){};let constellation={},groundStations=[],satellites=[],searchedSatId=null;
let methodMap=new Map(),flowMap=new Map(),activeMethodId=null,startTime,stopTime,currentTime;
const FLOW_COLORS=['#123456'];
function prepareGroundStations(){}function renderGroundStationControls(){}function renderConstellationInfo(){}
function renderMethodControls(){}function renderComparisonControls(){}function renderFlowList(){}function renderComparisonList(){}
function draw(){}function updateConstellationCompatibility(){}function clearLoadedMethods(){methodMap.clear();}
function updateFrame(){updateSatellites();updateCurrentRoutes();}
let updateSatellites,parseSatelliteId,doSearch,formatDate,parseDateString,updateCurrentRoutes,loadRouteFiles;
'''
    suffix = '''
assert.equal(parseSatelliteId('SAT-000'),0);
assert.deepEqual(flowMap.get('0').current.ids,[0,1]);
document.getElementById('inpSearch').value='0';doSearch();assert.equal(searchedSatId,0);
console.log(JSON.stringify(satellites[0]));
currentTime=new Date(10000);updateFrame();assert.equal(flowMap.get('0').current,null);
'''
    script = tmp_path / 'adapter_check.cjs'
    script.write_text(prefix + adapter + suffix, encoding='utf-8')
    result = subprocess.run([node, str(script)], capture_output=True, text=True, encoding='utf-8', check=True)
    satellite = json.loads(result.stdout)
    x, y, z = geometry.positions(5)[0]
    assert satellite['lon'] == pytest.approx(math.atan2(y, x))
    assert satellite['lat'] == pytest.approx(math.atan2(z, math.hypot(x, y)))

def test_compact_replay_keeps_lifetimes_and_paths(tmp_path):
    """三维导出按完整状态去重，目标变更和流结束不得丢失，也不能覆盖同种子的其他方法。"""
    root = tmp_path / 'replay'
    for label in ('Hetero-MAPPO', 'BTRDR-BW'):
        folder = root / label / 'order_17' / 'seed_1101'
        write_run(folder)
        config = folder / 'config.json'
        data = json.loads(config.read_text(encoding='utf-8'))
        data.update(policy=label, seed=1101)
        data['scenario']['kind'] = 'mega_constellation'
        config.write_text(json.dumps(data), encoding='utf-8')
        path = folder / 'steps.jsonl'
        flow = json.loads(path.read_text(encoding='utf-8'))['flows'][0]
        # 回放不保存每步变化的剩余比特数，去重键只包含路由与端点。
        flow.pop('remaining_bits')
        changed = dict(flow, target_path=flow['service_path'])
        frames = [dict(time=t, flows=active) for t, active in
                  [(1.1, [flow]), (2, [flow]), (3, [changed]), (4, [])]]
        path.write_text(''.join(json.dumps(f) + '\n' for f in frames), encoding='utf-8')
        run = load_run(folder, compact=True)
        assert [f['flows'] for f in run['frames']] == [[0], [0], [1], []]
        assert run['states'] == [flow, changed]
    output = tmp_path / 'preview.html'
    assert export_routes([root], output, '3d', preview=(2, 0)) == 2
    with pytest.raises(ValueError, match='没有流'):
        export_routes([root], tmp_path / 'invalid.html', '3d', preview=(4, 0))
