"""构造城市端到端星座场景。

默认72星使用理想圆轨道及采样地面接入，不能当作已验证的真实星历实验。
业务矩阵由独立城市/源宿表配置。
"""

from leo_routing.core.config import EnvConfig
from leo_routing.scenario.traffic import PoissonTraffic
from dataclasses import asdict
import csv
from pathlib import Path

from leo_routing.scenario.constellation import ConstellationConfig, GroundStation
from leo_routing.scenario.mega_constellation import WalkerMegaGeometry


def make_small_constellation(seed: int = 7, parameters: dict | None = None):
    """读取城市表，组装同一网络中的十对随机业务，端点在任务期间固定。

    统一采用 WalkerMegaGeometry（稀疏定向四端口光 ISL 候选池）。
    第一次从 CSV 读取后将内容嵌入 resolved 配置，检查点评估可以复原
    相同站点和流量设置，无需依赖旧项目或原 CSV 的后续修改。
    """
    parameters = dict(parameters or {})
    parameters.pop('kind', None)
    allowed = {'constellation', 'stations', 'pairs', 'ground_stations_file', 'traffic_pairs_file',
               'geometry_step_seconds', 'precompute_horizon_s', 'start_time_offset_s',
               'min_elevation_deg', 'max_gsl_distance_km', 'max_gsl_links_per_station',
               'gsl_pat_duration', 'earth_rotation_rate', 'initial_greenwich_angle_deg',
               'data_range_bits', 'rate_bps'}
    if set(parameters) - allowed:
        raise ValueError(f'未知星座场景参数：{sorted(set(parameters) - allowed)}')
    # 本文件位于 scenario 子包内，从此处上溯至项目根目录查找默认输入。
    root = Path(__file__).resolve().parents[3]

    def rows(field, path_field, default):
        if field in parameters:
            return parameters[field]
        path = Path(parameters.get(path_field, default))
        path = path if path.is_absolute() else root / path
        with path.open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    c = ConstellationConfig(**parameters.get('constellation', {}))
    station_rows = rows('stations', 'ground_stations_file', 'configs/ground_stations.csv')
    stations, by_name = [], {}
    for row in station_rows:
        name = row['station_name']
        # 同一城市若出现在多个需求中，必须复用同一个地面物理节点。
        coordinates = tuple(float(row[k]) for k in ('latitude_deg', 'longitude_deg', 'altitude_km'))
        if name in by_name:
            if coordinates != (by_name[name].latitude_deg, by_name[name].longitude_deg, by_name[name].altitude_km):
                raise ValueError(f'同名城市坐标不一致：{name}')
            continue
        station = GroundStation(c.satellite_count + len(stations), name, *coordinates)
        stations.append(station)
        by_name[name] = station
    if not stations:
        raise ValueError('地面站表不能为空')
    pair_rows = rows('pairs', 'traffic_pairs_file', 'configs/traffic_pairs.csv')
    rates, pairs = {}, []
    names = set()
    for row in pair_rows:
        source, target = row['source_station'], row['destination_station']
        if source not in by_name or target not in by_name or source == target:
            raise ValueError('源宿表必须引用两个不同且已定义的城市')
        if row['pair_name'] in names:
            raise ValueError('源宿对名称不能重复')
        names.add(row['pair_name'])
        key = by_name[source].node_id, by_name[target].node_id
        if key in rates:
            raise ValueError('同一有向源宿对不能重复配置')
        rates[key] = float(row['arrival_rate_per_second'])
        pairs.append({**row, 'source_node': key[0], 'destination_node': key[1],
                      'arrival_rate_per_second': rates[key]})
    if not pairs:
        raise ValueError('源宿业务表不能为空')
    geom_defaults = {
        'geometry_step_seconds': 1.0,
        'precompute_horizon_s': 180.0,
        'start_time_offset_s': 0.0,
        'min_elevation_deg': 0.0,
        'max_gsl_distance_km': 4500.0,
        'max_gsl_links_per_station': 6,
        'gsl_pat_duration': 2.0,
        'earth_rotation_rate': 7.2921150e-5,
        'initial_greenwich_angle_deg': 0.0,
    }
    options = {**geom_defaults, **{k: parameters[k] for k in geom_defaults if k in parameters}}
    geometry = WalkerMegaGeometry(c, stations, **options)
    traffic = PoissonTraffic(rates, data_range=tuple(parameters.get('data_range_bits', [4e6, 12e6])),
                             rate=parameters.get('rate_bps', 1e6), seed=seed)
    geometry.traffic_pairs = pairs
    # 显式补齐实际默认值，避免只保存用户给出的部分参数造成实验不可追溯。
    resolved = {'kind': 'small_constellation', 'constellation': asdict(c),
                'stations': [{'station_name': s.name, 'latitude_deg': s.latitude_deg,
                              'longitude_deg': s.longitude_deg, 'altitude_km': s.altitude_km} for s in stations],
                'pairs': pairs, 'data_range_bits': list(traffic.data_range), 'rate_bps': traffic.rate,
                'geometry_step_seconds': geometry.geometry_step_seconds,
                'precompute_horizon_s': geometry.precompute_horizon_s,
                'start_time_offset_s': geometry.start_time_offset_s,
                'min_elevation_deg': geometry.min_elevation_deg,
                'max_gsl_distance_km': geometry.max_gsl_distance_km,
                'max_gsl_links_per_station': geometry.max_gsl_links_per_station,
                'gsl_pat_duration': geometry.gsl_pat_duration,
                'earth_rotation_rate': geometry.earth_rotation_rate,
                'initial_greenwich_angle_deg': float(options['initial_greenwich_angle_deg'])}
    return EnvConfig(delta_t=5.0, max_hops=18, max_paths=8, lookahead=30.0, generate_candidates=False), geometry, traffic, resolved
