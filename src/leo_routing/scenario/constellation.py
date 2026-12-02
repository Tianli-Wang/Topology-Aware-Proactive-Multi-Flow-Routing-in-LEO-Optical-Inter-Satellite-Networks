"""可独立检查的理想圆轨道星座、地面站与几何采样导出。

此层只负责卫星运动、地面站坐标、距离与地球遮挡；不预先宣称可见边已经占用终端。
星地与星间统一几何访问由 mega_constellation.py 中的 WalkerMegaGeometry 提供；
ECI 的首轨道面 RAAN 和首星相位均为零，这是测试初相位，不能当作旧 STK 星历的复现。
"""

from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ConstellationConfig:
    """所有尺度在公式内部使用 km、s，导出的坐标/距离统一换成米。"""

    planes: int = 6
    satellites_per_plane: int = 12
    altitude_km: float = 550.0
    inclination_deg: float = 53.0
    phase_factor: int = 1
    earth_radius_km: float = 6378.137
    mu_km3_s2: float = 398600.4418
    max_isl_distance_km: float = 4500.0
    sample_seconds: float = 10.0
    duration_seconds: float = 300.0
    # 可选开启 J2 地球扁率摄动与大气层安全余量，默认关闭以完全兼容历史测试。
    use_j2: bool = False
    j2: float = 1.08263e-3
    atmosphere_margin_km: float = 0.0

    def __post_init__(self):
        for name in ('planes', 'satellites_per_plane'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} 必须为正整数')
        for name in ('altitude_km', 'earth_radius_km', 'mu_km3_s2',
                     'max_isl_distance_km', 'sample_seconds', 'duration_seconds'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} 必须为正有限数')
        if not math.isfinite(self.inclination_deg) or not 0 <= self.inclination_deg <= 180:
            raise ValueError('轨道倾角必须在 [0,180] 度')
        if isinstance(self.phase_factor, bool) or not isinstance(self.phase_factor, int) or not 0 <= self.phase_factor < self.planes:
            raise ValueError('相位因子必须为 [0,planes) 内的整数')
        if not isinstance(self.use_j2, bool):
            raise ValueError('use_j2 必须是布尔值')
        if not math.isfinite(self.j2) or self.j2 < 0:
            raise ValueError('j2 必须为非负有限数')
        if not math.isfinite(self.atmosphere_margin_km) or self.atmosphere_margin_km < 0:
            raise ValueError('atmosphere_margin_km 必须为非负有限数')

    @property
    def satellite_count(self):
        return self.planes * self.satellites_per_plane


@dataclass(frozen=True)
class GroundStation:
    """WGS84 地面站；节点编号与卫星处于同一命名空间，但不会混用。"""

    node_id: int
    name: str
    latitude_deg: float
    longitude_deg: float
    altitude_km: float = 0.0

    def __post_init__(self):
        if self.node_id < 0 or not self.name:
            raise ValueError('地面节点编号和名称不合法')
        if not math.isfinite(self.latitude_deg) or not -90 <= self.latitude_deg <= 90:
            raise ValueError('纬度必须位于 [-90,90]')
        if not math.isfinite(self.longitude_deg) or not -180 <= self.longitude_deg <= 180:
            raise ValueError('经度必须位于 [-180,180]')
        if not math.isfinite(self.altitude_km) or self.altitude_km < 0:
            raise ValueError('地面站高度必须为非负有限数')

    @property
    def up(self):
        """地理纬度对应的局部天顶法向，供仰角计算使用。"""
        lat, lon = math.radians(self.latitude_deg), math.radians(self.longitude_deg)
        return (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))

    @property
    def ecef_m(self):
        """WGS84 椭球位置，赤道半径 6378137 m、扁率 1/298.257223563。"""
        lat, lon = math.radians(self.latitude_deg), math.radians(self.longitude_deg)
        flattening = 1 / 298.257223563
        eccentricity_squared = flattening * (2 - flattening)
        normal_radius = 6_378_137 / math.sqrt(1 - eccentricity_squared * math.sin(lat) ** 2)
        height = self.altitude_km * 1000
        return ((normal_radius + height) * math.cos(lat) * math.cos(lon),
                (normal_radius + height) * math.cos(lat) * math.sin(lon),
                (normal_radius * (1 - eccentricity_squared) + height) * math.sin(lat))


class CircularConstellation:
    """等高、等倾角、均匀 RAAN 和轨内相位的解析 Walker 星座（可选含 J2 摄动）。"""

    def __init__(self, config: ConstellationConfig):
        self.config = config

    def _angles(self, satellite: int, time: float) -> tuple[float, float, float, float, float, float]:
        """计算给定卫星与时刻的 (轨道半径km, RAAN, 倾角, 轨内相位, RAAN角速度, 轨内角速度)。"""
        c = self.config
        if not isinstance(satellite, int) or not 0 <= satellite < c.satellite_count:
            raise ValueError('卫星编号超出星座范围')
        if not math.isfinite(time) or time < 0:
            raise ValueError('时间必须为非负有限数')
        plane, slot = divmod(satellite, c.satellites_per_plane)
        radius = c.earth_radius_km + c.altitude_km
        inclination = math.radians(c.inclination_deg)
        mean_motion = math.sqrt(c.mu_km3_s2 / radius ** 3)
        raan_rate = 0.0
        phase_rate = mean_motion
        if c.use_j2:
            ratio_sq = (c.earth_radius_km / radius) ** 2
            # J2 引起升交点赤经长期退行与近圆轨道平均角速度微调。
            raan_rate = -1.5 * mean_motion * c.j2 * ratio_sq * math.cos(inclination)
            phase_rate = mean_motion * (
                1.0 + 1.5 * c.j2 * ratio_sq * (4.0 * math.cos(inclination) ** 2 - 1.0)
            )
        raan = 2 * math.pi * plane / c.planes + raan_rate * time
        angle = (2 * math.pi * slot / c.satellites_per_plane
                 + 2 * math.pi * c.phase_factor * plane / c.satellite_count
                 + phase_rate * time)
        return radius, raan, inclination, angle, raan_rate, phase_rate

    def position_eci_m(self, satellite: int, time: float) -> tuple[float, float, float]:
        """将轨道平面圆周坐标依次旋转倾角和 RAAN，得到 ECI 三维位置（单位：米）。

        编号为 plane * satellites_per_plane + slot，从零开始；相邻轨道面
        初始相位差为 2πF / 总星数，开启 use_j2 时叠加升交点与相位进动。
        """
        radius, raan, inclination, angle, _, _ = self._angles(satellite, time)
        x, y = math.cos(angle), math.sin(angle)
        return (1000 * radius * (math.cos(raan) * x - math.sin(raan) * math.cos(inclination) * y),
                1000 * radius * (math.sin(raan) * x + math.cos(raan) * math.cos(inclination) * y),
                1000 * radius * math.sin(inclination) * y)

    def velocity_eci_mps(self, satellite: int, time: float) -> tuple[float, float, float]:
        """解析计算卫星在 ECI 坐标系下的三维速度矢量（单位：m/s）。"""
        radius, raan, inclination, angle, raan_rate, phase_rate = self._angles(satellite, time)
        cos_r, sin_r = math.cos(raan), math.sin(raan)
        cos_i, sin_i = math.cos(inclination), math.sin(inclination)
        cos_u, sin_u = math.cos(angle), math.sin(angle)
        scale = 1000.0 * radius
        # 对 position_eci_m 表达式关于时间 t 精确求导。
        vx = scale * (
            (-sin_r * raan_rate * cos_u - cos_r * sin_u * phase_rate)
            - (cos_r * raan_rate * cos_i * sin_u + sin_r * cos_i * cos_u * phase_rate)
        )
        vy = scale * (
            (cos_r * raan_rate * cos_u - sin_r * sin_u * phase_rate)
            + (-sin_r * raan_rate * cos_i * sin_u + cos_r * cos_i * cos_u * phase_rate)
        )
        vz = scale * sin_i * cos_u * phase_rate
        return (vx, vy, vz)

    def geometric_link(self, first, second) -> tuple[bool, float]:
        """检查距离上限与连接线段到地心的最短距离，排除地球及大气层遮挡链路。

        仅做几何资格判断，不代表链路已 ACTIVE，也未分配四个激光终端。
        安全余量由 R_clr = R_E + atmosphere_margin_km 控制（式(5)）。
        """
        delta = tuple(b - a for a, b in zip(first, second))
        length_squared = sum(v * v for v in delta)
        if length_squared == 0:
            return False, 0.0
        ratio = max(0.0, min(1.0, -sum(a * d for a, d in zip(first, delta)) / length_squared))
        closest_squared = sum((a + ratio * d) ** 2 for a, d in zip(first, delta))
        length = math.sqrt(length_squared)
        clr_radius_m = (self.config.earth_radius_km + self.config.atmosphere_margin_km) * 1000.0
        visible = (length <= self.config.max_isl_distance_km * 1000.0
                   and closest_squared > clr_radius_m ** 2)
        return visible, length


def export_constellation(config: ConstellationConfig, output: Path) -> dict:
    """输出卫星表、时序位置和采样可见边；采样点不等于精确失效时刻。

    这些 CSV 仅作几何检查，不能直接把采样可见边当作 ACTIVE 链路。
    实际 RoutingEnv 通过 mega_constellation.py 中的 WalkerMegaGeometry 查询解析轨道并做采样保持，
    再由物理执行器分配终端和推进 PAT，不从最后 CSV 采样点外推。
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('星座输出目录必须为空')
    model = CircularConstellation(config)
    with (output / 'satellites.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(('satellite_id', 'plane_id', 'slot_id'))
        for satellite in range(config.satellite_count):
            writer.writerow((satellite, *divmod(satellite, config.satellites_per_plane)))
    times = [i * config.sample_seconds for i in range(math.floor(config.duration_seconds / config.sample_seconds) + 1)]
    if times[-1] < config.duration_seconds:
        times.append(config.duration_seconds)
    with (output / 'positions_eci.csv').open('w', newline='', encoding='utf-8-sig') as pos_file, (output / 'geometric_isl.csv').open('w', newline='', encoding='utf-8-sig') as edge_file:
        positions_writer, edges_writer = csv.writer(pos_file), csv.writer(edge_file)
        positions_writer.writerow(('time_seconds', 'satellite_id', 'x_m', 'y_m', 'z_m'))
        edges_writer.writerow(('time_seconds', 'source_satellite', 'destination_satellite', 'distance_m'))
        edge_counts = []
        for time in times:
            positions = [model.position_eci_m(s, time) for s in range(config.satellite_count)]
            for satellite, position in enumerate(positions):
                positions_writer.writerow((time, satellite, *position))
            count = 0
            for i in range(config.satellite_count):
                for j in range(i + 1, config.satellite_count):
                    visible, distance = model.geometric_link(positions[i], positions[j])
                    if visible:
                        count += 1
                        edges_writer.writerow((time, i, j, distance))
            edge_counts.append(count)
    summary = {'model': 'ideal_circular_constellation_geometry_only', 'satellites': config.satellite_count,
               'samples': len(times), 'geometric_edges_min': min(edge_counts),
               'geometric_edges_max': max(edge_counts), 'config': asdict(config),
               'note': 'Geometry samples only. Runtime ground access uses WalkerMegaGeometry and RoutingEnv, not these CSV snapshots.'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
