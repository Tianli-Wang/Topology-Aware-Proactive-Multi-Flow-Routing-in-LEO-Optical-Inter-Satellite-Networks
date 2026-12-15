"""1,584 星 Walker 巨型星座向量化几何提供器与全球 36 热门 OD 场景构造。

对应论文 v12 第 VI-A 节 Phase 3 设定：
1. 星座构型：默认 72 轨道面 × 每面 22 星（共 1,584 颗卫星），高度 550 km、倾角 53°、
   相位因子 F=1，可选开启 J2 摄动与 50 km 大气安全余量，参照 Starlink Phase 1 第一壳层；
2. 稀疏定向四端口光 ISL 图：每颗卫星通过 0..3 号 ISL 光终端仅与同轨前/后两跳及
   邻近轨道面（dp=1 的 ds∈{-1,0,+1} 与 dp∈{2,3} 的 ds=0）构造候选物理边（约 11,088 条），
   既保持 O(|V|) 级稀疏度，又确保每端均同时存在同向复用机会与异向端口争用；
3. 简化星地接入（GSL）：采用“出现在视野内即可零耗时连接”（gsl_pat_duration = 0.0），
   每个地面站配备充足多波束网关槽位，消除人工地面端瓶颈以聚焦星间光终端互斥与复用；
4. 向量化分块时间表缓存与 O(1) 几何寿命查询：按 geometry_step_seconds 批量推进轨道与可见性，
   反向递推精确计算每帧剩余连续可见寿命，并缓存帧级静态物理表供 RoutingEnv.observe 快速复用。
"""

from __future__ import annotations

from dataclasses import asdict
import csv
from functools import lru_cache
import math
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import numpy as np

from leo_routing.core.config import EnvConfig
from leo_routing.core.models import Edge, LinkState
from leo_routing.scenario.constellation import ConstellationConfig, GroundStation
from leo_routing.scenario.traffic import PoissonTraffic


def _build_walker_isl_topology(
    planes: int, sats_per_plane: int, phase_factor: int
) -> tuple[Edge, ...]:
    """为 P×S Walker 星座构建规范去重的稀疏四端口光 ISL 候选边集合。

    端口约定：
    - 0（前向）/ 1（后向）：同轨道面连接 (p, s+1) 与越级 (p, s+2)，形成同端口异向竞争；
    - 3（东向）/ 2（西向）：跨轨道面连接 dp=1 的 ds∈{-1,0,+1} 与 dp∈{2,3} 的 ds=0；
    所有边均严格规约至 0 <= i < j（若 i > j 则同步交换两端终端编号 k 与 m）。
    """
    edge_map: dict[tuple[int, int], Edge] = {}
    for p in range(planes):
        for s in range(sats_per_plane):
            u = p * sats_per_plane + s
            # 1) 同轨前向端口 0 连向后继卫星后向端口 1（+1 与 +2 跳构造同端口方向竞争）
            for ds in (1, 2):
                if ds >= sats_per_plane:
                    continue
                v = p * sats_per_plane + ((s + ds) % sats_per_plane)
                if u == v:
                    continue
                if u < v:
                    edge = Edge(u, 0, v, 1)
                    pair = (u, v)
                else:
                    edge = Edge(v, 1, u, 0)
                    pair = (v, u)
                edge_map.setdefault(pair, edge)

            # 2) 跨轨东向端口 3 连向邻轨西向端口 2（处理跨 2π RAAN 接缝的 Walker 相位偏移）
            inter_offsets: list[tuple[int, int]] = [(1, -1), (1, 0), (1, 1), (2, 0), (3, 0)]
            for dp, ds in inter_offsets:
                if dp >= planes:
                    continue
                p2 = (p + dp) % planes
                wrap_shift = phase_factor if (p + dp) >= planes else 0
                s2 = (s + ds + wrap_shift) % sats_per_plane
                v = p2 * sats_per_plane + s2
                if u == v:
                    continue
                if u < v:
                    edge = Edge(u, 3, v, 2)
                    pair = (u, v)
                else:
                    edge = Edge(v, 2, u, 3)
                    pair = (v, u)
                edge_map.setdefault(pair, edge)
    return tuple(sorted(edge_map.values()))


class WalkerMegaGeometry:
    """面向千星级 Walker 星座的向量化几何与预计算帧缓存提供器。

    完整实现 core.environment 所需的 Geometry 协议，同时向 env.observe 提供
    frame_static_data 帧级静态缓存入口，避免每步对上万条 OFF 物理边做深拷贝。
    支持通过 shared_table_spec 直接零拷贝挂载主进程预计算的只读共享内存帧表。
    """

    _SHARED_ARRAY_NAMES = (
        "_isl_avail",
        "_isl_dist",
        "_isl_omega",
        "_isl_life_frames",
        "_gsl_avail",
        "_gsl_dist",
        "_gsl_omega",
        "_gsl_life_frames",
    )

    def __init__(
        self,
        constellation: ConstellationConfig,
        stations: list[GroundStation],
        *,
        geometry_step_seconds: float = 5.0,
        precompute_horizon_s: float = 900.0,
        start_time_offset_s: float = 0.0,
        min_elevation_deg: float = 20.0,
        max_gsl_distance_km: float = 2800.0,
        max_gsl_links_per_station: int = 6,
        gsl_pat_duration: float = 0.0,
        earth_rotation_rate: float = 7.2921150e-5,
        initial_greenwich_angle_deg: float = 0.0,
        shared_table_spec: dict[str, Any] | None = None,
    ) -> None:
        if not math.isfinite(geometry_step_seconds) or geometry_step_seconds <= 0.0:
            raise ValueError("geometry_step_seconds 必须是正有限数")
        if not math.isfinite(precompute_horizon_s) or precompute_horizon_s <= 0.0:
            raise ValueError("precompute_horizon_s 必须是正有限数")
        if not math.isfinite(start_time_offset_s) or start_time_offset_s < 0.0:
            raise ValueError("start_time_offset_s 必须是非负有限数")
        if not math.isfinite(min_elevation_deg) or not 0.0 <= min_elevation_deg < 90.0:
            raise ValueError("min_elevation_deg 必须位于 [0, 90) 度")
        if not math.isfinite(max_gsl_distance_km) or max_gsl_distance_km <= 0.0:
            raise ValueError("max_gsl_distance_km 必须是正有限数")
        if isinstance(max_gsl_links_per_station, bool) or max_gsl_links_per_station < 1:
            raise ValueError("max_gsl_links_per_station 必须是正整数")
        if not math.isfinite(gsl_pat_duration) or gsl_pat_duration < 0.0:
            raise ValueError("gsl_pat_duration 必须是非负有限数")
        if not math.isfinite(earth_rotation_rate) or not math.isfinite(initial_greenwich_angle_deg):
            raise ValueError("地球自转参数必须有限")

        self.config = constellation
        self.stations = {s.node_id: s for s in stations}
        n_sat = constellation.satellite_count
        if len(self.stations) != len(stations) or any(s.node_id < n_sat for s in stations):
            raise ValueError("地面节点编号重复或与卫星编号冲突")

        self.n_sat = n_sat
        self.sorted_station_ids = tuple(sorted(self.stations))
        self.ground_nodes = frozenset(self.stations)
        self.nodes = tuple(range(n_sat)) + self.sorted_station_ids
        self.node_names = {i: f"SAT-{i:04d}" for i in range(n_sat)} | {
            s.node_id: s.name for s in stations
        }

        self.geometry_step_seconds = float(geometry_step_seconds)
        self.precompute_horizon_s = float(precompute_horizon_s)
        self.start_time_offset_s = float(start_time_offset_s)
        self.min_elevation_deg = float(min_elevation_deg)
        self.max_gsl_distance_km = float(max_gsl_distance_km)
        self.max_gsl_links_per_station = int(max_gsl_links_per_station)
        self.gsl_pat_duration = float(gsl_pat_duration)
        self.earth_rotation_rate = float(earth_rotation_rate)
        self.initial_greenwich_angle = math.radians(initial_greenwich_angle_deg)

        # 预计算轨道运动学常量数组（向量化算全星座）
        c = constellation
        sat_ids = np.arange(n_sat, dtype=np.float64)
        planes = np.floor_divide(sat_ids, c.satellites_per_plane)
        slots = np.mod(sat_ids, c.satellites_per_plane)
        self._radius_km = float(c.earth_radius_km + c.altitude_km)
        self._inclination_rad = math.radians(c.inclination_deg)
        self._cos_inc = math.cos(self._inclination_rad)
        self._sin_inc = math.sin(self._inclination_rad)
        mean_motion = math.sqrt(c.mu_km3_s2 / (self._radius_km ** 3))
        if c.use_j2:
            ratio_sq = (c.earth_radius_km / self._radius_km) ** 2
            self._raan_rate = -1.5 * mean_motion * c.j2 * ratio_sq * self._cos_inc
            self._phase_rate = mean_motion * (
                1.0 + 1.5 * c.j2 * ratio_sq * (4.0 * (self._cos_inc ** 2) - 1.0)
            )
        else:
            self._raan_rate = 0.0
            self._phase_rate = mean_motion
        self._raan0 = 2.0 * math.pi * planes / c.planes
        self._angle0 = (
            2.0 * math.pi * slots / c.satellites_per_plane
            + 2.0 * math.pi * c.phase_factor * planes / n_sat
        )
        self._clr_radius_m_sq = ((c.earth_radius_km + c.atmosphere_margin_km) * 1000.0) ** 2
        self._max_isl_dist_m = c.max_isl_distance_km * 1000.0
        self._max_gsl_dist_m = self.max_gsl_distance_km * 1000.0
        self._sin_min_elev = math.sin(math.radians(self.min_elevation_deg))

        # 地面站 ECEF 位置与天顶法向矩阵，形状均为 (N_gs, 3)（空站点列表时保持二维空形状）
        if self.sorted_station_ids:
            self._gs_ecef = np.array(
                [self.stations[gid].ecef_m for gid in self.sorted_station_ids], dtype=np.float64
            )
            self._gs_up = np.array(
                [self.stations[gid].up for gid in self.sorted_station_ids], dtype=np.float64
            )
        else:
            self._gs_ecef = np.zeros((0, 3), dtype=np.float64)
            self._gs_up = np.zeros((0, 3), dtype=np.float64)

        # 构建稀疏定向光 ISL 拓扑及其整数端点向量索引
        self.isl_edges = _build_walker_isl_topology(
            c.planes, c.satellites_per_plane, c.phase_factor
        )
        self._isl_idx_i = np.array([e.i for e in self.isl_edges], dtype=np.int64)
        self._isl_idx_j = np.array([e.j for e in self.isl_edges], dtype=np.int64)
        self._isl_edge_to_idx = {e: idx for idx, e in enumerate(self.isl_edges)}

        # 动态帧表缓存（若未来请求超出当前帧数则按块自动向右延拓并更新寿命数组）
        self._num_frames = 0
        self._isl_avail: np.ndarray | None = None
        self._isl_dist: np.ndarray | None = None
        self._isl_omega: np.ndarray | None = None
        self._isl_life_frames: np.ndarray | None = None
        self._gsl_avail: np.ndarray | None = None
        self._gsl_dist: np.ndarray | None = None
        self._gsl_omega: np.ndarray | None = None
        self._gsl_life_frames: np.ndarray | None = None
        self._known_gsl_edges: dict[tuple[int, int], Edge] = {}
        self._frame_edge_cache: dict[tuple[int, float, int], tuple] = {}
        self._sat_pos_cache: dict[float, np.ndarray] = {}
        self._shm: SharedMemory | None = None

        # 初始化预计算覆盖 [0, precompute_horizon_s + max(lookahead_pad, 300s)] 的帧矩阵
        init_frames = int(math.ceil((self.precompute_horizon_s + 300.0) / self.geometry_step_seconds)) + 2
        mounted = False
        if shared_table_spec is not None:
            mounted = self._try_mount_shared_table(shared_table_spec, init_frames)
        if not mounted:
            self._precompute_up_to(init_frames)

        # 导出初始已出现的 ISL + GSL 边集供环境建表，其余超窗 GSL 边在环境内按需延迟注册
        self.edges: tuple[Edge, ...] = tuple(self.isl_edges) + tuple(
            sorted(self._known_gsl_edges.values())
        )
        self._edge_set: set[Edge] = set(self.edges)

    def _try_mount_shared_table(self, spec: dict[str, Any], min_frames: int) -> bool:
        """尝试从跨进程共享内存零拷贝挂载只读几何帧表切片，不匹配或超窗时安全回退。"""
        base_offset = float(spec["base_offset_s"])
        step_s = float(spec["geometry_step_seconds"])
        if abs(step_s - self.geometry_step_seconds) > 1e-9:
            return False
        if spec.get("constellation") != asdict(self.config) or int(spec.get("n_gs", -1)) != len(
            self.sorted_station_ids
        ):
            return False
        if (
            abs(float(spec.get("min_elevation_deg", -1.0)) - self.min_elevation_deg) > 1e-9
            or abs(float(spec.get("max_gsl_distance_km", -1.0)) - self.max_gsl_distance_km) > 1e-9
            or int(spec.get("max_gsl_links_per_station", -1)) != self.max_gsl_links_per_station
            or abs(float(spec.get("earth_rotation_rate", -1.0)) - self.earth_rotation_rate) > 1e-12
            or abs(float(spec.get("initial_greenwich_angle_rad", -999.0)) - self.initial_greenwich_angle) > 1e-12
        ):
            return False
        delta_s = self.start_time_offset_s - base_offset
        if delta_s < -1e-9:
            return False
        offset_frames = int(round(delta_s / step_s))
        if abs(delta_s - offset_frames * step_s) > 1e-7 or offset_frames < 0:
            return False
        total_shared_frames = int(spec["num_frames"])
        if total_shared_frames - offset_frames < min_frames:
            return False

        shm = SharedMemory(name=str(spec["shm_name"]), create=False)
        try:
            arrays_meta = spec["arrays"]
            for name in self._SHARED_ARRAY_NAMES:
                meta = arrays_meta[name]
                full_view = np.ndarray(
                    tuple(meta["shape"]),
                    dtype=np.dtype(meta["dtype"]),
                    buffer=shm.buf,
                    offset=int(meta["offset"]),
                )
                sliced = full_view[offset_frames:]
                sliced.setflags(write=False)
                setattr(self, name, sliced)
            self._shm = shm
            self._num_frames = total_shared_frames - offset_frames
            if self.sorted_station_ids and self._gsl_avail is not None:
                sat_idxs, gs_idxs = np.nonzero(np.any(self._gsl_avail, axis=0))
                for s_idx, g_idx in zip(sat_idxs.tolist(), gs_idxs.tolist()):
                    g_node = self.sorted_station_ids[g_idx]
                    self._known_gsl_edges[(s_idx, g_node)] = Edge(s_idx, 4, g_node, s_idx)
            return True
        except Exception:
            for name in self._SHARED_ARRAY_NAMES:
                setattr(self, name, None)
            shm.close()
            raise

    def close(self) -> None:
        """释放子进程持有的共享内存只读视图句柄（绝不在此 unlink 共享块）。"""
        shm = getattr(self, "_shm", None)
        if shm is None:
            return
        self._shm = None
        if hasattr(self, "_frame_edge_cache"):
            self._frame_edge_cache.clear()
        # Windows mmap 要求先销毁所有导出 buffer 的 NumPy 视图再 close()
        for name in self._SHARED_ARRAY_NAMES:
            if hasattr(self, name):
                setattr(self, name, None)
        self._num_frames = 0
        shm.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _sat_positions_ecef(self, abs_time: float) -> np.ndarray:
        """向量化计算绝对时刻 abs_time 下全部卫星的 ECEF 坐标 (N_sat, 3)（单位：米）。"""
        cached = self._sat_pos_cache.get(abs_time)
        if cached is not None:
            return cached
        raan = self._raan0 + self._raan_rate * abs_time
        ang = self._angle0 + self._phase_rate * abs_time
        cos_a = np.cos(ang)
        sin_a = np.sin(ang)
        cos_r = np.cos(raan)
        sin_r = np.sin(raan)
        scale = 1000.0 * self._radius_km
        x_eci = scale * (cos_r * cos_a - sin_r * self._cos_inc * sin_a)
        y_eci = scale * (sin_r * cos_a + cos_r * self._cos_inc * sin_a)
        z_eci = scale * (self._sin_inc * sin_a)

        g_ang = self.initial_greenwich_angle + self.earth_rotation_rate * abs_time
        cg = math.cos(g_ang)
        sg = math.sin(g_ang)
        pos = np.empty((self.n_sat, 3), dtype=np.float64)
        pos[:, 0] = cg * x_eci + sg * y_eci
        pos[:, 1] = -sg * x_eci + cg * y_eci
        pos[:, 2] = z_eci
        if len(self._sat_pos_cache) >= 256:
            self._sat_pos_cache.clear()
        self._sat_pos_cache[abs_time] = pos
        return pos

    def _precompute_up_to(self, target_frames: int) -> None:
        """批量向量化预计算 [0, target_frames) 的几何矩阵并反推剩余连续可见帧数。"""
        if target_frames <= self._num_frames:
            return
        start_f = self._num_frames
        num_new = target_frames - start_f
        num_isl = len(self.isl_edges)
        num_gs = len(self.sorted_station_ids)
        dt = 0.05

        isl_avail_new = np.zeros((num_new, num_isl), dtype=np.bool_)
        isl_dist_new = np.zeros((num_new, num_isl), dtype=np.float32)
        isl_omega_new = np.zeros((num_new, num_isl), dtype=np.float32)

        gsl_avail_new = np.zeros((num_new, self.n_sat, num_gs), dtype=np.bool_)
        gsl_dist_new = np.zeros((num_new, self.n_sat, num_gs), dtype=np.float32)
        gsl_omega_new = np.zeros((num_new, self.n_sat, num_gs), dtype=np.float32)

        for local_f in range(num_new):
            frame_idx = start_f + local_f
            abs_t0 = self.start_time_offset_s + frame_idx * self.geometry_step_seconds
            abs_t1 = abs_t0 + dt
            p0 = self._sat_positions_ecef(abs_t0)
            p1 = self._sat_positions_ecef(abs_t1)

            # 1. 向量化判定星间 ISL 几何可见性、距离及相对视线角速度
            if num_isl > 0:
                a0 = p0[self._isl_idx_i]
                b0 = p0[self._isl_idx_j]
                delta0 = b0 - a0
                len_sq0 = np.einsum("ij,ij->i", delta0, delta0)
                safe_len_sq0 = np.maximum(len_sq0, 1e-12)
                proj = -np.einsum("ij,ij->i", a0, delta0) / safe_len_sq0
                ratio = np.clip(proj, 0.0, 1.0)
                closest_vec = a0 + ratio[:, None] * delta0
                closest_sq = np.einsum("ij,ij->i", closest_vec, closest_vec)
                dist0 = np.sqrt(len_sq0)
                vis = (dist0 > 1e-6) & (dist0 <= self._max_isl_dist_m) & (
                    closest_sq > self._clr_radius_m_sq
                )

                delta1 = p1[self._isl_idx_j] - p1[self._isl_idx_i]
                len1 = np.sqrt(np.einsum("ij,ij->i", delta1, delta1))
                denom0 = np.maximum(dist0, 1e-6)[:, None]
                denom1 = np.maximum(len1, 1e-6)[:, None]
                dot_u = np.clip(np.einsum("ij,ij->i", delta0 / denom0, delta1 / denom1), -1.0, 1.0)
                omega = np.arccos(dot_u) / dt

                isl_avail_new[local_f] = vis
                isl_dist_new[local_f] = dist0.astype(np.float32)
                isl_omega_new[local_f] = omega.astype(np.float32)

            # 2. 向量化判定星地 GSL 可见性：每个地面站择优接入最近 max_gsl_links_per_station 颗星
            if num_gs > 0:
                # 向量从地面站指向卫星：(N_sat, N_gs, 3)
                vec0 = p0[:, None, :] - self._gs_ecef[None, :, :]
                dist_gs0 = np.sqrt(np.einsum("sgk,sgk->sg", vec0, vec0))
                safe_d0 = np.maximum(dist_gs0, 1e-6)
                sin_el = np.einsum("sgk,gk->sg", vec0, self._gs_up) / safe_d0

                vec1 = p1[:, None, :] - self._gs_ecef[None, :, :]
                dist_gs1 = np.sqrt(np.einsum("sgk,sgk->sg", vec1, vec1))
                u_gs0 = vec0 / safe_d0[:, :, None]
                u_gs1 = vec1 / np.maximum(dist_gs1, 1e-6)[:, :, None]
                dot_gs = np.clip(np.einsum("sgk,sgk->sg", u_gs0, u_gs1), -1.0, 1.0)
                omega_gs = np.arccos(dot_gs) / dt

                cand_mask = (dist_gs0 <= self._max_gsl_dist_m) & (sin_el >= self._sin_min_elev)
                for g_idx, g_node in enumerate(self.sorted_station_ids):
                    valid_sats = np.flatnonzero(cand_mask[:, g_idx])
                    if valid_sats.size == 0:
                        # 兜底策略：若仰角门限内暂无星，按距离范围内最大仰角挑一颗，避免城市完全失联
                        range_sats = np.flatnonzero(dist_gs0[:, g_idx] <= self._max_gsl_dist_m * 1.15)
                        if range_sats.size > 0:
                            best = range_sats[int(np.argmax(sin_el[range_sats, g_idx]))]
                            chosen = np.array([best], dtype=np.int64)
                        else:
                            best = int(np.argmax(sin_el[:, g_idx]))
                            chosen = np.array([best], dtype=np.int64)
                    else:
                        order = valid_sats[np.argsort(dist_gs0[valid_sats, g_idx])]
                        chosen = order[: self.max_gsl_links_per_station]
                    gsl_avail_new[local_f, chosen, g_idx] = True
                    for s_idx in chosen.tolist():
                        pair = (s_idx, g_node)
                        if pair not in self._known_gsl_edges:
                            edge = Edge(s_idx, 4, g_node, s_idx)
                            self._known_gsl_edges[pair] = edge
                            if hasattr(self, "_edge_set"):
                                self._edge_set.add(edge)

                gsl_dist_new[local_f] = dist_gs0.astype(np.float32)
                gsl_omega_new[local_f] = omega_gs.astype(np.float32)

        if self._num_frames == 0:
            self._isl_avail = isl_avail_new
            self._isl_dist = isl_dist_new
            self._isl_omega = isl_omega_new
            self._gsl_avail = gsl_avail_new
            self._gsl_dist = gsl_dist_new
            self._gsl_omega = gsl_omega_new
        else:
            self._isl_avail = np.concatenate([self._isl_avail, isl_avail_new], axis=0)
            self._isl_dist = np.concatenate([self._isl_dist, isl_dist_new], axis=0)
            self._isl_omega = np.concatenate([self._isl_omega, isl_omega_new], axis=0)
            self._gsl_avail = np.concatenate([self._gsl_avail, gsl_avail_new], axis=0)
            self._gsl_dist = np.concatenate([self._gsl_dist, gsl_dist_new], axis=0)
            self._gsl_omega = np.concatenate([self._gsl_omega, gsl_omega_new], axis=0)

        self._num_frames = target_frames
        if hasattr(self, "_edge_set"):
            self.edges = tuple(self.isl_edges) + tuple(sorted(self._known_gsl_edges.values()))
            self._edge_set = set(self.edges)

        # 反向单遍线性扫描，预计算每一帧起算的连续可见帧数（供 O(1) lifetime 查询）
        isl_life = np.zeros_like(self._isl_avail, dtype=np.int32)
        if num_isl > 0 and self._num_frames > 0:
            isl_life[-1] = self._isl_avail[-1].astype(np.int32)
            for f in range(self._num_frames - 2, -1, -1):
                isl_life[f] = np.where(self._isl_avail[f], 1 + isl_life[f + 1], 0)
        self._isl_life_frames = isl_life

        gsl_life = np.zeros_like(self._gsl_avail, dtype=np.int32)
        if num_gs > 0 and self._num_frames > 0:
            gsl_life[-1] = self._gsl_avail[-1].astype(np.int32)
            for f in range(self._num_frames - 2, -1, -1):
                gsl_life[f] = np.where(self._gsl_avail[f], 1 + gsl_life[f + 1], 0)
        self._gsl_life_frames = gsl_life
        self._frame_edge_cache.clear()
        # 若此前挂载了共享内存而本次触发了右侧延拓，数组已被 np.concatenate 替换为本地拷贝，可释放共享句柄
        if self._shm is not None:
            shm = self._shm
            self._shm = None
            shm.close()

    def _frame(self, time: float) -> int:
        ratio = time / self.geometry_step_seconds
        nearest = round(ratio)
        return nearest if abs(ratio - nearest) < 1e-10 else math.floor(ratio)

    def _ensure_frame(self, frame: int, extra_frames: int = 0) -> None:
        needed = frame + extra_frames + 2
        if needed >= self._num_frames:
            chunk = max(needed, self._num_frames + 64)
            self._precompute_up_to(chunk)

    def has_edge(self, edge: Edge) -> bool:
        """判断物理边是否属于本星座的合法 ISL/GSL 拓扑空间。"""
        if edge in self._edge_set or edge in self._isl_edge_to_idx:
            return True
        if edge.i < self.n_sat and edge.k == 4 and edge.j in self.ground_nodes and edge.m == edge.i:
            return True
        return False

    def visible_edges(self, time: float) -> tuple[Edge, ...]:
        """仅返回当前帧几何可见的物理边，供环境压缩状态视图。"""
        frame = self._frame(time)
        self._ensure_frame(frame)
        edges: list[Edge] = []
        vis_isl = np.flatnonzero(self._isl_avail[frame])
        for idx in vis_isl.tolist():
            edges.append(self.isl_edges[idx])
        if self.sorted_station_ids:
            sat_idxs, gs_idxs = np.nonzero(self._gsl_avail[frame])
            for s_idx, g_idx in zip(sat_idxs.tolist(), gs_idxs.tolist()):
                g_node = self.sorted_station_ids[g_idx]
                edges.append(self._known_gsl_edges[(s_idx, g_node)])
        return tuple(edges)

    def available(self, edge: Edge, time: float) -> bool:
        frame = self._frame(time)
        self._ensure_frame(frame)
        isl_idx = self._isl_edge_to_idx.get(edge)
        if isl_idx is not None:
            return bool(self._isl_avail[frame, isl_idx])
        if edge.j in self.ground_nodes and edge.i < self.n_sat and edge.k == 4 and edge.m == edge.i:
            g_idx = self._gs_index(edge.j)
            return bool(self._gsl_avail[frame, edge.i, g_idx])
        return False

    @lru_cache(maxsize=64)
    def _gs_index(self, ground_node: int) -> int:
        return self.sorted_station_ids.index(ground_node)

    def distance(self, edge: Edge, time: float) -> float:
        """返回给定物理边的瞬时欧氏距离（米）；按时间帧表或按需位置计算。"""
        frame = self._frame(time)
        self._ensure_frame(frame)
        isl_idx = self._isl_edge_to_idx.get(edge)
        if isl_idx is not None:
            return float(self._isl_dist[frame, isl_idx])
        if edge.j in self.ground_nodes and edge.i < self.n_sat:
            g_idx = self._gs_index(edge.j)
            return float(self._gsl_dist[frame, edge.i, g_idx])
        raise KeyError(f"未知物理边：{edge}")

    def angular_rate_rad_s(self, edge: Edge, time: float) -> float:
        """返回物理边两端的视线旋转角速度 omega_e（rad/s）。"""
        frame = self._frame(time)
        self._ensure_frame(frame)
        isl_idx = self._isl_edge_to_idx.get(edge)
        if isl_idx is not None:
            return float(self._isl_omega[frame, isl_idx])
        if edge.j in self.ground_nodes and edge.i < self.n_sat:
            g_idx = self._gs_index(edge.j)
            return float(self._gsl_omega[frame, edge.i, g_idx])
        raise KeyError(f"未知物理边：{edge}")

    def next_event(self, time: float) -> float:
        return (self._frame(time) + 1) * self.geometry_step_seconds

    def lifetime(self, edge: Edge, time: float, horizon: float) -> float:
        """O(1) 精确查表返回当前帧起连续几何可见时长（最多截断至 horizon）。"""
        if horizon < 0 or not math.isfinite(horizon):
            raise ValueError("horizon 必须是非负有限数")
        frame = self._frame(time)
        horizon_frames = int(math.ceil(horizon / self.geometry_step_seconds)) + 1
        self._ensure_frame(frame, extra_frames=horizon_frames)
        isl_idx = self._isl_edge_to_idx.get(edge)
        if isl_idx is not None:
            k_frames = int(self._isl_life_frames[frame, isl_idx])
        elif edge.j in self.ground_nodes and edge.i < self.n_sat and edge.k == 4 and edge.m == edge.i:
            g_idx = self._gs_index(edge.j)
            k_frames = int(self._gsl_life_frames[frame, edge.i, g_idx])
        else:
            return 0.0
        if k_frames <= 0:
            return 0.0
        boundary_end = (frame + k_frames) * self.geometry_step_seconds
        return min(horizon, max(0.0, boundary_end - time))

    def positions(self, time: float) -> dict[int, tuple[float, float, float]]:
        """返回相对仿真零点 time 时刻全部卫星与地面站的 ECEF 三维坐标（单位：米）。

        直接采用双精度解析公式计算，不触发帧表扩容，供三维可视化或大跨度相位核验使用。
        """
        if not math.isfinite(time) or time < 0.0:
            raise ValueError("time 必须是非负有限数")
        pos_arr = self._sat_positions_ecef(self.start_time_offset_s + float(time))
        result: dict[int, tuple[float, float, float]] = {
            i: (float(pos_arr[i, 0]), float(pos_arr[i, 1]), float(pos_arr[i, 2]))
            for i in range(self.n_sat)
        }
        result.update({gid: s.ecef_m for gid, s in self.stations.items()})
        return result

    def elevation_deg(self, satellite: int, station: int, time: float) -> float:
        """计算给定时刻卫星相对地面站局部天顶法向的仰角（度，天顶 90°、地平线 0°）。"""
        pos = self.positions(time)
        direction = tuple(a - b for a, b in zip(pos[satellite], pos[station]))
        length = math.sqrt(sum(v * v for v in direction))
        if length <= 1e-9:
            return 90.0
        sine = sum(v * u for v, u in zip(direction, self.stations[station].up)) / length
        return math.degrees(math.asin(max(-1.0, min(1.0, sine))))

    def phases(self, time: float) -> tuple[float, float]:
        c = self.config
        abs_t = self.start_time_offset_s + time
        angular_rate = math.sqrt(c.mu_km3_s2 / (c.earth_radius_km + c.altitude_km) ** 3)
        return (
            (angular_rate * abs_t / (2.0 * math.pi)) % 1.0,
            ((self.initial_greenwich_angle + self.earth_rotation_rate * abs_t) / (2.0 * math.pi)) % 1.0,
        )

    def phase(self, time: float) -> float:
        return self.phases(time)[0]

    def pat_duration(self, edge: Edge, default: float) -> float:
        return self.gsl_pat_duration if edge.j in self.ground_nodes else default

    def frame_static_data(
        self,
        time: float,
        horizon: float,
        default_pat_s: float,
        fou_model: Any | None = None,
    ) -> dict[str, dict]:
        """缓存并复用当前几何帧全部可见边的静态物理属性与 FOU 描述符。

        由于同一个 geometry_step_seconds（默认 5 s）内常发生多次 1 s 心跳与流到达事件，
        按帧缓存距离、角速度、剩余寿命与冷启动 PAT 描述符，可将 observe() 的几何开销
        从每次遍历上万边降至毫秒级浅拷贝；帧内边随时间推进的剩余寿命在返回时按增量校准。
        """
        frame = self._frame(time)
        horizon_frames = int(math.ceil(horizon / self.geometry_step_seconds)) + 1
        self._ensure_frame(frame, extra_frames=horizon_frames)
        fou_key = id(fou_model) if fou_model is not None else 0
        key = (frame, float(horizon), fou_key)
        cached = self._frame_edge_cache.get(key)
        if cached is None:
            edges_list: list[Edge] = []
            avail_map: dict[Edge, bool] = {}
            dist_map: dict[Edge, float] = {}
            omega_map: dict[Edge, float] = {}
            life_frames_map: dict[Edge, int] = {}
            nominal_map: dict[Edge, float] = {}
            desc_map: dict[Edge, Any] = {}

            vis_isl = np.flatnonzero(self._isl_avail[frame])
            dists_f = self._isl_dist[frame]
            omegas_f = self._isl_omega[frame]
            lifes_f = self._isl_life_frames[frame]
            for idx in vis_isl.tolist():
                e = self.isl_edges[idx]
                d_val = float(dists_f[idx])
                w_val = float(omegas_f[idx])
                edges_list.append(e)
                avail_map[e] = True
                dist_map[e] = d_val
                omega_map[e] = w_val
                life_frames_map[e] = int(lifes_f[idx])
                if fou_model is not None:
                    desc = fou_model.descriptor(d_val, w_val, is_gsl=False)
                    desc_map[e] = desc
                    nominal_map[e] = desc.nominal_mean_s()
                else:
                    nominal_map[e] = default_pat_s

            if self.sorted_station_ids:
                sat_idxs, gs_idxs = np.nonzero(self._gsl_avail[frame])
                gd_f = self._gsl_dist[frame]
                gw_f = self._gsl_omega[frame]
                gl_f = self._gsl_life_frames[frame]
                for s_idx, g_idx in zip(sat_idxs.tolist(), gs_idxs.tolist()):
                    g_node = self.sorted_station_ids[g_idx]
                    e = self._known_gsl_edges[(s_idx, g_node)]
                    d_val = float(gd_f[s_idx, g_idx])
                    w_val = float(gw_f[s_idx, g_idx])
                    edges_list.append(e)
                    avail_map[e] = True
                    dist_map[e] = d_val
                    omega_map[e] = w_val
                    life_frames_map[e] = int(gl_f[s_idx, g_idx])
                    if fou_model is not None and self.gsl_pat_duration > 0.0:
                        desc = fou_model.descriptor(d_val, w_val, is_gsl=True)
                        desc_map[e] = desc
                        nominal_map[e] = desc.nominal_mean_s()
                    else:
                        nominal_map[e] = self.gsl_pat_duration

            if len(self._frame_edge_cache) >= 24:
                self._frame_edge_cache.clear()
            edges_t = tuple(edges_list)
            step_s = self.geometry_step_seconds
            frame_base_s = frame * step_s
            m_edges = len(edges_t)
            edge_to_idx = {e: idx for idx, e in enumerate(edges_t)}
            u_arr = np.array([e.i for e in edges_t], dtype=np.int32)
            v_arr = np.array([e.j for e in edges_t], dtype=np.int32)
            k_arr = np.array([e.k for e in edges_t], dtype=np.int32)
            m_arr = np.array([e.m for e in edges_t], dtype=np.int32)
            dist_arr = np.array([dist_map[e] for e in edges_t], dtype=np.float64)
            neg_log_prob = np.array(
                [
                    (
                        0.0
                        if e not in desc_map
                        else (
                            math.inf
                            if desc_map[e].success_probability() == 0.0
                            else -math.log(desc_map[e].success_probability())
                        )
                    )
                    for e in edges_t
                ],
                dtype=np.float64,
            )
            base_setup = np.array([nominal_map[e] for e in edges_t], dtype=np.float64)
            boundary_end = np.array(
                [
                    (frame_base_s + life_frames_map[e] * step_s) if life_frames_map[e] > 0 else -1.0
                    for e in edges_t
                ],
                dtype=np.float64,
            )
            max_uv = max(int(u_arr.max()), int(v_arr.max())) + 1 if m_edges > 0 else 1
            num_nodes = max(self.n_sat + len(self.stations), max_uv)
            is_ground = np.zeros(num_nodes, dtype=np.uint8)
            for gn in self.ground_nodes:
                if 0 <= gn < num_nodes:
                    is_ground[gn] = 1
            btrdr_frame = {
                "edges": edges_t,
                "edge_to_idx": edge_to_idx,
                "num_nodes": int(num_nodes),
                "u": u_arr,
                "v": v_arr,
                "k": k_arr,
                "m": m_arr,
                "dist_m": dist_arr,
                "neg_log_prob": neg_log_prob,
                "base_setup": base_setup,
                "boundary_end": boundary_end,
                "is_ground": is_ground,
                "scaled_cache": {},
            }
            cached = (
                edges_t,
                avail_map,
                dist_map,
                omega_map,
                life_frames_map,
                nominal_map,
                desc_map,
                btrdr_frame,
            )
            self._frame_edge_cache[key] = cached

        edges_t, avail_m, dist_m, omega_m, life_frames_m, nom_m, desc_m, btrdr_frame = cached
        # 按帧内偏移校准连续剩余几何寿命，确保同一帧内不同时刻查询精确一致
        step_s = self.geometry_step_seconds
        base_life_offset = frame * step_s - time
        # 按离散剩余帧数提前建表，将上万条边逐一 min/max 浮点计算转为一次列表下标索引
        max_kf = max(life_frames_m.values(), default=0)
        life_by_kf = [
            min(horizon, max(0.0, kf * step_s + base_life_offset))
            for kf in range(max_kf + 1)
        ]
        life_map = {e: life_by_kf[kf] for e, kf in life_frames_m.items()}
        return {
            "edges": edges_t,
            "available": dict(avail_m),
            "distance_m": dict(dist_m),
            "angular_rate_rad_s": dict(omega_m),
            "future_lifetime": life_map,
            "pat_duration_s": dict(nom_m),
            "pat_descriptors": dict(desc_m),
            "btrdr_frame": btrdr_frame,
        }


def make_mega_constellation(
    seed: int = 7,
    parameters: dict | None = None,
    *,
    shared_table_spec: dict[str, Any] | None = None,
):
    """构造 1,584 星 Walker 巨型星座与全球 36 热门 OD 协程网络场景（Phase 3）。"""
    parameters = dict(parameters or {})
    parameters.pop("kind", None)
    allowed = {
        "constellation",
        "stations",
        "pairs",
        "ground_stations_file",
        "traffic_pairs_file",
        "traffic_scale",
        "start_time_offset_s",
        "geometry_step_seconds",
        "precompute_horizon_s",
        "min_elevation_deg",
        "max_gsl_distance_km",
        "max_gsl_links_per_station",
        "gsl_pat_duration",
        "earth_rotation_rate",
        "initial_greenwich_angle_deg",
        "data_range_bits",
        "rate_bps",
        "hotspot_pairs",
        "hotspot_multiplier",
        "flow_classes",
    }
    if set(parameters) - allowed:
        raise ValueError(f"未知 mega_constellation 场景参数：{sorted(set(parameters) - allowed)}")

    root = Path(__file__).resolve().parents[3]

    def _load_rows(field: str, path_field: str, default: str) -> list[dict]:
        if field in parameters:
            return parameters[field]
        path = Path(parameters.get(path_field, default))
        path = path if path.is_absolute() else root / path
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    constellation_defaults = {
        "planes": 72,
        "satellites_per_plane": 22,
        "altitude_km": 550.0,
        "inclination_deg": 53.0,
        "phase_factor": 1,
        "max_isl_distance_km": 4500.0,
        "use_j2": True,
        "atmosphere_margin_km": 50.0,
    }
    constellation_cfg = {**constellation_defaults, **parameters.get("constellation", {})}
    c = ConstellationConfig(**constellation_cfg)

    station_rows = _load_rows(
        "stations", "ground_stations_file", "configs/ground_stations_global.csv"
    )
    stations: list[GroundStation] = []
    by_name: dict[str, GroundStation] = {}
    for row in station_rows:
        name = row["station_name"]
        coords = tuple(
            float(row[k]) for k in ("latitude_deg", "longitude_deg", "altitude_km")
        )
        if name in by_name:
            prev = by_name[name]
            if coords != (prev.latitude_deg, prev.longitude_deg, prev.altitude_km):
                raise ValueError(f"同名地面站坐标不一致：{name}")
            continue
        station = GroundStation(c.satellite_count + len(stations), name, *coords)
        stations.append(station)
        by_name[name] = station
    if not stations:
        raise ValueError("地面站表不能为空")

    traffic_scale = float(parameters.get("traffic_scale", 1.0))
    if not math.isfinite(traffic_scale) or traffic_scale <= 0.0:
        raise ValueError("traffic_scale 必须是正有限数")

    raw_hotspot_pairs = parameters.get("hotspot_pairs")
    hotspot_names: set[str] = set()
    hotspot_ids: set[int] = set()
    if raw_hotspot_pairs is not None:
        if isinstance(raw_hotspot_pairs, (str, bytes, dict)):
            raise ValueError("hotspot_pairs 必须是 OD 名称或 pair_id 列表")
        for item in raw_hotspot_pairs:
            if isinstance(item, int) and not isinstance(item, bool):
                hotspot_ids.add(int(item))
            elif isinstance(item, str) and item.strip():
                hotspot_names.add(item.strip())
            else:
                raise ValueError(f"hotspot_pairs 元素无效：{item!r}")

    hotspot_multiplier = float(parameters.get("hotspot_multiplier", 1.0))
    if not math.isfinite(hotspot_multiplier) or hotspot_multiplier <= 0.0:
        raise ValueError("hotspot_multiplier 必须是正有限数")

    pair_rows = _load_rows(
        "pairs", "traffic_pairs_file", "configs/traffic_pairs_hot36.csv"
    )
    rates: dict[tuple[int, int], float] = {}
    pairs: list[dict] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    for idx, row in enumerate(pair_rows):
        source, target = row["source_station"], row["destination_station"]
        if source not in by_name or target not in by_name or source == target:
            raise ValueError(f"源宿表引用了未定义或相同的站点：{row}")
        if row["pair_name"] in seen_names:
            raise ValueError(f"源宿对名称重复：{row['pair_name']}")
        seen_names.add(row["pair_name"])
        pair_id = int(row.get("pair_id", idx))
        seen_ids.add(pair_id)
        key = (by_name[source].node_id, by_name[target].node_id)
        if key in rates:
            raise ValueError(f"同一有向源宿对不能重复配置：{key}")
        base_rate = float(row["arrival_rate_per_second"])
        is_hotspot = (row["pair_name"] in hotspot_names) or (pair_id in hotspot_ids)
        pair_mult = hotspot_multiplier if is_hotspot else 1.0
        scaled_rate = base_rate * traffic_scale * pair_mult
        rates[key] = scaled_rate
        pairs.append(
            {
                **row,
                "source_node": key[0],
                "destination_node": key[1],
                "base_arrival_rate_per_second": base_rate,
                "hotspot_multiplier": pair_mult,
                "arrival_rate_per_second": scaled_rate,
            }
        )
    missing_hotspot_names = sorted(hotspot_names - seen_names)
    missing_hotspot_ids = sorted(hotspot_ids - seen_ids)
    if missing_hotspot_names or missing_hotspot_ids:
        raise ValueError(
            f"hotspot_pairs 包含未定义的源宿对：names={missing_hotspot_names}, ids={missing_hotspot_ids}"
        )
    if not pairs:
        raise ValueError("热门 OD 源宿表不能为空")

    geom_keys = {
        "geometry_step_seconds",
        "precompute_horizon_s",
        "start_time_offset_s",
        "min_elevation_deg",
        "max_gsl_distance_km",
        "max_gsl_links_per_station",
        "gsl_pat_duration",
        "earth_rotation_rate",
        "initial_greenwich_angle_deg",
    }
    geom_opts = {k: parameters[k] for k in geom_keys if k in parameters}
    geometry = WalkerMegaGeometry(c, stations, **geom_opts, shared_table_spec=shared_table_spec)

    data_range = tuple(float(x) for x in parameters.get("data_range_bits", [15_000_000.0, 45_000_000.0]))
    rate_bps = float(parameters.get("rate_bps", 1_000_000.0))
    flow_classes = parameters.get("flow_classes")
    traffic = PoissonTraffic(
        rates,
        data_range=data_range,
        rate=rate_bps,
        seed=seed,
        flow_classes=flow_classes,
    )
    geometry.traffic_pairs = pairs

    resolved = {
        "kind": "mega_constellation",
        "constellation": asdict(c),
        "stations": [
            {
                "station_name": s.name,
                "latitude_deg": s.latitude_deg,
                "longitude_deg": s.longitude_deg,
                "altitude_km": s.altitude_km,
            }
            for s in stations
        ],
        "pairs": [
            {
                "pair_id": p.get("pair_id", idx),
                "pair_name": p["pair_name"],
                "source_station": p["source_station"],
                "destination_station": p["destination_station"],
                "arrival_rate_per_second": p.get("base_arrival_rate_per_second", p["arrival_rate_per_second"]),
            }
            for idx, p in enumerate(pairs)
        ],
        "traffic_scale": traffic_scale,
        "data_range_bits": list(data_range),
        "rate_bps": rate_bps,
        "geometry_step_seconds": geometry.geometry_step_seconds,
        "precompute_horizon_s": geometry.precompute_horizon_s,
        "start_time_offset_s": geometry.start_time_offset_s,
        "min_elevation_deg": geometry.min_elevation_deg,
        "max_gsl_distance_km": geometry.max_gsl_distance_km,
        "max_gsl_links_per_station": geometry.max_gsl_links_per_station,
        "gsl_pat_duration": geometry.gsl_pat_duration,
        "earth_rotation_rate": geometry.earth_rotation_rate,
        "initial_greenwich_angle_deg": float(parameters.get("initial_greenwich_angle_deg", 0.0)),
    }
    if raw_hotspot_pairs is not None:
        resolved["hotspot_pairs"] = list(raw_hotspot_pairs)
        resolved["hotspot_multiplier"] = hotspot_multiplier
    if flow_classes is not None:
        resolved["flow_classes"] = [dict(c) for c in flow_classes]
    default_env = EnvConfig(
        delta_t=1.0,
        pat_duration=2.0,
        lookahead=300.0,
        max_paths=8,
        max_hops=24,
        switch_protocol="make_before_break",
        allow_rejection=False,
        event_driven=True,
        channel_slots=4,
        relay_processing_s=0.005,
        pat_mode="fou",
        generate_candidates=False,
    )
    return default_env, geometry, traffic, resolved


class SharedWalkerGeometryTable:
    """在主进程构建一份 WalkerMegaGeometry 帧表并放入共享内存供多进程只读零拷贝挂载。"""

    def __init__(
        self,
        raw_config: dict[str, Any],
        *,
        max_start_offset_s: float = 0.0,
        enabled: bool = True,
    ) -> None:
        self._shm: SharedMemory | None = None
        self.spec: dict[str, Any] | None = None
        scenario = dict(raw_config.get("scenario", {}))
        if not enabled or scenario.get("kind") != "mega_constellation":
            return

        base_precompute_s = float(scenario.get("precompute_horizon_s", 900.0))
        base_offset_s = float(scenario.get("start_time_offset_s", 0.0))
        extra_offset_s = max(0.0, float(max_start_offset_s))
        master_params = {
            **scenario,
            "precompute_horizon_s": base_precompute_s + extra_offset_s,
        }
        _, master_geom, _, _ = make_mega_constellation(0, master_params)

        arrays_meta: dict[str, dict[str, Any]] = {}
        cursor = 0
        staged: list[tuple[str, np.ndarray, int]] = []
        for name in WalkerMegaGeometry._SHARED_ARRAY_NAMES:
            arr = np.ascontiguousarray(getattr(master_geom, name))
            cursor = (cursor + 7) & ~7
            arrays_meta[name] = {
                "offset": cursor,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
            staged.append((name, arr, cursor))
            cursor += arr.nbytes

        shm = SharedMemory(create=True, size=max(1, cursor))
        try:
            for _, arr, offset in staged:
                dst = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf, offset=offset)
                dst[:] = arr
                del dst
            self._shm = shm
            self.spec = {
                "shm_name": shm.name,
                "base_offset_s": base_offset_s,
                "geometry_step_seconds": master_geom.geometry_step_seconds,
                "num_frames": master_geom._num_frames,
                "constellation": asdict(master_geom.config),
                "n_gs": len(master_geom.sorted_station_ids),
                "min_elevation_deg": master_geom.min_elevation_deg,
                "max_gsl_distance_km": master_geom.max_gsl_distance_km,
                "max_gsl_links_per_station": master_geom.max_gsl_links_per_station,
                "earth_rotation_rate": master_geom.earth_rotation_rate,
                "initial_greenwich_angle_rad": master_geom.initial_greenwich_angle,
                "arrays": arrays_meta,
            }
        except Exception:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            raise

    def close(self) -> None:
        """在确认全部工作进程已退出或关闭视图后，清理并 unlink 共享内存块。"""
        shm = getattr(self, "_shm", None)
        if shm is None:
            return
        self._shm = None
        self.spec = None
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> SharedWalkerGeometryTable:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
