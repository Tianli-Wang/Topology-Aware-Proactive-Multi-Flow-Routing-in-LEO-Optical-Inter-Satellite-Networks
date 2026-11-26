"""城市端点、理想轨道与 GSL/ISL 的统一几何提供器。

可见性在 geometry_step_seconds 的左端采样并保持到下个网格点，距离
则按查询时刻连续计算。事件器准确执行这个离散几何模型，不能将它
误称为真实接触窗口的精确求根。星座持续按解析轨道推进，不外推 CSV。
"""

from dataclasses import dataclass
from functools import lru_cache
import math

from leo_routing.scenario.constellation import CircularConstellation, ConstellationConfig
from leo_routing.core.models import Edge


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


class GroundAccessGeometry:
    """每星四个 ISL 端口(0..3)加一个独立 GSL 端口(4)。

    每对卫星显式列出 16 种终端对，使并行边与共享边保留原模型语义；
    每个城市可配置若干 GSL 端口。几何可见性不预占资源，执行层才做
    原子仲裁。其他城市禁止作为中继，此限制也在求路和环境中分别检查。
    """

    candidate_metric = 'distance'

    def __init__(self, constellation: ConstellationConfig, stations: list[GroundStation],
                 geometry_step_seconds: float = 1.0, min_elevation_deg: float = 0.0,
                 max_gsl_distance_km: float = 4500.0, ground_terminals: int = 1,
                 gsl_pat_duration: float = 2.0, earth_rotation_rate: float = 7.2921150e-5,
                 initial_greenwich_angle_deg: float = 0.0):
        for name, value in (('geometry_step_seconds', geometry_step_seconds),
                            ('max_gsl_distance_km', max_gsl_distance_km)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} 必须为正有限数')
        if not math.isfinite(min_elevation_deg) or not 0 <= min_elevation_deg < 90:
            raise ValueError('仰角门限必须位于 [0,90) 度')
        if isinstance(ground_terminals, bool) or not isinstance(ground_terminals, int) or ground_terminals < 1:
            raise ValueError('地面终端数必须为正整数')
        if not math.isfinite(gsl_pat_duration) or gsl_pat_duration < 0:
            raise ValueError('GSL PAT 必须为非负有限数')
        if not math.isfinite(earth_rotation_rate) or not math.isfinite(initial_greenwich_angle_deg):
            raise ValueError('地球自转参数必须有限')
        self.constellation = CircularConstellation(constellation)
        self.stations = {s.node_id: s for s in stations}
        n = constellation.satellite_count
        if len(self.stations) != len(stations) or any(s.node_id < n for s in stations):
            raise ValueError('地面节点编号重复或与卫星冲突')
        self.ground_nodes = frozenset(self.stations)
        self.nodes = tuple(range(n)) + tuple(sorted(self.stations))
        self.node_names = {i: f'SAT-{i:03d}' for i in range(n)} | {s.node_id: s.name for s in stations}
        self.geometry_step_seconds = geometry_step_seconds
        self.min_elevation_deg = min_elevation_deg
        self.max_gsl_distance_km = max_gsl_distance_km
        self.ground_terminals = ground_terminals
        self.gsl_pat_duration = gsl_pat_duration
        self.earth_rotation_rate = earth_rotation_rate
        self.initial_greenwich_angle = math.radians(initial_greenwich_angle_deg)
        self._pair_edges = {}
        for i in range(n):
            for j in range(i + 1, n):
                self._pair_edges[i, j] = tuple(Edge(i, k, j, m) for k in range(4) for m in range(4))
            for ground in sorted(self.stations):
                self._pair_edges[i, ground] = tuple(Edge(i, 4, ground, k) for k in range(ground_terminals))
        self.edges = tuple(e for edges in self._pair_edges.values() for e in edges)

    @lru_cache(maxsize=128)
    def positions(self, time: float):
        """ECI 绕 z 轴旋转到 ECEF；零时刻格林尼治角是显式测试参数。"""
        angle = self.initial_greenwich_angle + self.earth_rotation_rate * time
        cosine, sine = math.cos(angle), math.sin(angle)
        positions = {}
        for i in range(self.constellation.config.satellite_count):
            x, y, z = self.constellation.position_eci_m(i, time)
            positions[i] = (cosine * x + sine * y, -sine * x + cosine * y, z)
        positions.update({i: s.ecef_m for i, s in self.stations.items()})
        return positions

    def elevation_deg(self, satellite: int, station: int, time: float) -> float:
        """站点法向与视线夹角给出仰角，天顶为 90°、地平线为 0°。"""
        positions = self.positions(time)
        direction = tuple(a - b for a, b in zip(positions[satellite], positions[station]))
        length = math.sqrt(sum(v*v for v in direction))
        sine = sum(v*u for v, u in zip(direction, self.stations[station].up)) / length
        return math.degrees(math.asin(max(-1.0, min(1.0, sine))))

    @lru_cache(maxsize=128)
    def _visible_pairs(self, frame: int):
        """缓存一个左端采样时刻的几何结果，所有终端实现共享几何判断。"""
        time = frame * self.geometry_step_seconds
        positions = self.positions(time)
        visible = set()
        for i, j in self._pair_edges:
            if j in self.ground_nodes:
                distance = math.dist(positions[i], positions[j])
                valid = (distance <= self.max_gsl_distance_km * 1000
                         and self.elevation_deg(i, j, time) >= self.min_elevation_deg)
            else:
                valid, _ = self.constellation.geometric_link(positions[i], positions[j])
            if valid:
                visible.add((i, j))
        return frozenset(visible)

    def _frame(self, time):
        # 避免恰好位于网格边界的浮点除法被舍到上一帧；只吸附机器误差。
        ratio = time / self.geometry_step_seconds
        nearest = round(ratio)
        return nearest if abs(ratio - nearest) < 1e-10 else math.floor(ratio)

    def visible_edges(self, time: float):
        """只把当前几何可能参与决策的边送给策略，不复制数万条不可见 OFF 边。"""
        return tuple(e for pair in sorted(self._visible_pairs(self._frame(time))) for e in self._pair_edges[pair])

    def available(self, edge, time):
        return (edge.i, edge.j) in self._visible_pairs(self._frame(time))

    def distance(self, edge, time):
        positions = self.positions(time)
        return math.dist(positions[edge.i], positions[edge.j])

    def angular_rate_rad_s(self, edge: Edge, time: float) -> float:
        """计算物理边两端相对视线单位向量的瞬时转动角速度 omega_e（rad/s）。

        使用中心/前向小步长 dt = 0.05 s 计算 ECEF 下单位视线向量的变化率，
        用于式(6)中的动态伺服滞后误差项。
        """
        dt = 0.05
        pos_0 = self.positions(time)
        pos_1 = self.positions(time + dt)
        vec_0 = tuple(b - a for a, b in zip(pos_0[edge.i], pos_0[edge.j]))
        vec_1 = tuple(b - a for a, b in zip(pos_1[edge.i], pos_1[edge.j]))
        len_0 = math.sqrt(sum(v * v for v in vec_0))
        len_1 = math.sqrt(sum(v * v for v in vec_1))
        if len_0 <= 1e-6 or len_1 <= 1e-6:
            return 0.0
        unit_0 = tuple(v / len_0 for v in vec_0)
        unit_1 = tuple(v / len_1 for v in vec_1)
        dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(unit_0, unit_1))))
        return math.acos(dot) / dt

    def next_event(self, time):
        return (self._frame(time) + 1) * self.geometry_step_seconds

    def lifetime(self, edge, time, horizon):
        """预测的是采样保持模型的连续可见时长，不是空闲资源保证。"""
        return self._pair_lifetime(edge.i, edge.j, time, horizon)

    @lru_cache(maxsize=8192)
    def _pair_lifetime(self, first, second, time, horizon):
        pair = first, second
        if pair not in self._visible_pairs(self._frame(time)):
            return 0.0
        boundary = self.next_event(time)
        while boundary < time + horizon:
            if pair not in self._visible_pairs(self._frame(boundary)):
                return boundary - time
            boundary += self.geometry_step_seconds
        return horizon

    def phases(self, time):
        """轨道和地球自转是两个外生相位，不能只记录一个共同周期。"""
        c = self.constellation.config
        angular_rate = math.sqrt(c.mu_km3_s2 / (c.earth_radius_km + c.altitude_km) ** 3)
        return ((angular_rate * time / (2 * math.pi)) % 1,
                ((self.initial_greenwich_angle + self.earth_rotation_rate * time) / (2 * math.pi)) % 1)

    def phase(self, time):
        return self.phases(time)[0]

    def pat_duration(self, edge, default):
        """GSL 和 ISL 共享三态执行器，但可分别指定捕获时间。"""
        return self.gsl_pat_duration if edge.j in self.ground_nodes else default
