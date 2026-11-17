"""检验圆轨道几何、遮挡和旧论文源宿数据的迁移完整性。"""

import csv
import math
from pathlib import Path

import pytest

from leo_routing.scenario.constellation import CircularConstellation, ConstellationConfig, export_constellation


def test_circular_position_preserves_radius_and_period():
    c = ConstellationConfig()
    model = CircularConstellation(c)
    radius = (c.earth_radius_km + c.altitude_km) * 1000
    period = 2 * math.pi * math.sqrt((radius / 1000) ** 3 / c.mu_km3_s2)
    assert c.satellite_count == 72
    for satellite in (0, 11, 12, 71):
        start = model.position_eci_m(satellite, 0)
        assert math.sqrt(sum(x*x for x in start)) == pytest.approx(radius)
        assert model.position_eci_m(satellite, period) == pytest.approx(start, abs=1e-7)


def test_earth_occlusion_and_link_distance_both_apply():
    model = CircularConstellation(ConstellationConfig(max_isl_distance_km=20_000))
    assert not model.geometric_link((7e6, 0, 0), (-7e6, 0, 0))[0]
    assert model.geometric_link((7e6, 0, 0), (7e6, 1e6, 0))[0]
    limited = CircularConstellation(ConstellationConfig(max_isl_distance_km=500))
    assert not limited.geometric_link((7e6, 0, 0), (7e6, 1e6, 0))[0]


def test_export_geometry_and_prevent_overwrite(tmp_path):
    c = ConstellationConfig(planes=2, satellites_per_plane=4, duration_seconds=15)
    summary = export_constellation(c, tmp_path)
    assert summary['satellites'] == 8
    assert summary['samples'] == 3  # 0、10、15 秒，末点不丢失。
    with (tmp_path / 'positions_eci.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 24
    with pytest.raises(FileExistsError):
        export_constellation(c, tmp_path)


def test_previous_paper_pairs_remain_ground_stations():
    """保留城市名称和经纬度，禁止悄悄转换成任意卫星编号。"""
    root = Path(__file__).resolve().parents[1]
    with (root / 'configs/traffic_pairs.csv').open(encoding='utf-8-sig') as f:
        pairs = list(csv.DictReader(f))
    with (root / 'configs/ground_stations.csv').open(encoding='utf-8-sig') as f:
        stations = list(csv.DictReader(f))
    assert len(pairs) == 10 and len(stations) == 20
    assert pairs[0]['source_station'] == 'Beijing'
    assert pairs[0]['destination_station'] == 'Brasilia'
    assert {p['pair_name'] for p in pairs} == {s['pair_name'] for s in stations}
    assert sum(float(p['arrival_rate_per_second']) for p in pairs) == pytest.approx(.24)
