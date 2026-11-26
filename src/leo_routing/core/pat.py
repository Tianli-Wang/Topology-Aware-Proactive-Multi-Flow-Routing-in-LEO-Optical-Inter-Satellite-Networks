"""各向同性视场不确定度（FOU）下的随机 PAT 建链模型与因果条件统计。

本模块仅使用 Python 标准库，严格对齐论文 v12 大纲第 II-A 节（式(6)）与
第 VI-A 节：
1. 根据姿态误差、位置误差、星间距离及相对视线角速度计算 FOU 角方差；
2. 在建链启动瞬间冻结捕获描述符 D_e^0（单轮扫描概率、失败耗时、最大重试次数）；
3. 采样随机停止时长 T_e^stop 与最终成败标签 J_e，仅供仿真器内部倒计时使用；
4. 仅依据冻结描述符 D_e^0 与已消耗时长 T_e^elapsed，解析计算策略侧可观测的
   条件窗口就绪概率、条件期望剩余时长及 P90 分位数，严格杜绝未来信息泄露。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class FOUPATConfig:
    """FOU–PAT 物理与扫描网格参数（默认对齐论文第 VI-A 节）。"""

    sigma_pos_m: float = 50.0
    sigma_att_rad: float = 100e-6
    tau_servo_s: float = 0.035
    dwell_s: float = 0.005
    max_scans: int = 10
    beam_divergence_rad: float = 150e-6
    coverage_sigma: float = 3.0
    min_grid_points: int = 4
    max_grid_points: int = 400
    gsl_scale: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "sigma_pos_m",
            "sigma_att_rad",
            "tau_servo_s",
            "dwell_s",
            "beam_divergence_rad",
            "coverage_sigma",
            "gsl_scale",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"FOU-PAT 参数 {name} 必须为非负有限数")
        if self.dwell_s <= 0 or self.beam_divergence_rad <= 0 or self.coverage_sigma <= 0 or self.gsl_scale <= 0:
            raise ValueError("dwell_s、beam_divergence_rad、coverage_sigma 与 gsl_scale 必须为正")
        for name in ("max_scans", "min_grid_points", "max_grid_points"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"FOU-PAT 参数 {name} 必须为正整数")
        if self.min_grid_points > self.max_grid_points:
            raise ValueError("min_grid_points 不得大于 max_grid_points")


@dataclass(frozen=True)
class PATDescriptor:
    """建链启动时冻结的随机 PAT 描述符 D_e^0。

    假设单轮最多扫描 max_scans 次；若在第 k 轮扫描中成功捕获，条件耗时
    在 (0, scan_fail_s] 内均匀分布；若全部 max_scans 次扫描均未命中，则
    在 max_scans * scan_fail_s 时刻以 J_e = False 结束并释放资源。
    """

    scan_success_prob: float
    scan_fail_s: float
    max_scans: int
    grid_points: int
    fou_sigma_rad: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scan_success_prob) or not 0.0 < self.scan_success_prob <= 1.0:
            raise ValueError("scan_success_prob 必须位于 (0, 1]")
        if not math.isfinite(self.scan_fail_s) or self.scan_fail_s <= 0.0:
            raise ValueError("scan_fail_s 必须为正有限数")
        if isinstance(self.max_scans, bool) or not isinstance(self.max_scans, int) or self.max_scans < 1:
            raise ValueError("max_scans 必须为正整数")
        if isinstance(self.grid_points, bool) or not isinstance(self.grid_points, int) or self.grid_points < 1:
            raise ValueError("grid_points 必须为正整数")
        if not math.isfinite(self.fou_sigma_rad) or self.fou_sigma_rad < 0.0:
            raise ValueError("fou_sigma_rad 必须为非负有限数")

    def sample(self, rng: random.Random) -> tuple[float, bool]:
        """按冻结描述符抽样一次建链的 (停止时长 T_e^stop, 是否成功 J_e)。"""
        for scan_index in range(self.max_scans):
            if rng.random() < self.scan_success_prob:
                # 命中轮内的条件捕获耗时在 (0, scan_fail_s] 上采样。
                hit_offset = rng.random() * self.scan_fail_s
                return scan_index * self.scan_fail_s + hit_offset, True
        return self.max_scans * self.scan_fail_s, False

    def nominal_mean_s(self) -> float:
        """冷启动成功条件下的平均耗时 E[T_e^stop | J_e = succ]。"""
        p = self.scan_success_prob
        q = 1.0 - p
        total_succ = 1.0 - (q ** self.max_scans)
        if total_succ <= 0.0:
            return self.max_scans * self.scan_fail_s
        weighted = sum(
            (q ** k) * p * (k + 0.5) * self.scan_fail_s
            for k in range(self.max_scans)
        )
        return weighted / total_succ

    def conditional_stats(self, elapsed_s: float, window_s: float) -> tuple[float, float, float]:
        """仅凭冻结描述符与已用时长计算 (窗口内就绪概率, 期望剩余时长, P90 剩余时长)。

        严格在条件事件 {T_e^stop > elapsed_s} 下解析积分，不读取任何真实抽样值。
        """
        elapsed = max(0.0, float(elapsed_s))
        window = max(0.0, float(window_s))
        t_fail = self.scan_fail_s
        max_duration = self.max_scans * t_fail
        if elapsed >= max_duration - 1e-12:
            return 0.0, 0.0, 0.0

        p = self.scan_success_prob
        q = 1.0 - p
        k0 = min(self.max_scans - 1, int(elapsed // t_fail))
        r0 = elapsed - k0 * t_fail

        # 构造条件在 {T_e^stop > elapsed} 下的各分段剩余时间分布。
        # 每个成功分段为 (prob_mass, left_rem, right_rem) 上的均匀分布。
        segments: list[tuple[float, float, float]] = []
        first_mass = (q ** k0) * p * ((t_fail - r0) / t_fail)
        if first_mass > 0.0:
            segments.append((first_mass, 0.0, t_fail - r0))
        for k in range(k0 + 1, self.max_scans):
            mass = (q ** k) * p
            if mass > 0.0:
                left = (k - k0) * t_fail - r0
                right = left + t_fail
                segments.append((mass, left, right))
        fail_mass = q ** self.max_scans
        fail_rem = max_duration - elapsed

        total_mass = sum(seg[0] for seg in segments) + fail_mass
        if total_mass <= 0.0:
            return 0.0, 0.0, 0.0

        # 1. 窗口内成功就绪条件概率 Pr(J_e = succ, T_e^rem < window | T_e^stop > elapsed)
        ready_mass = 0.0
        if window > 0.0:
            for mass, left, right in segments:
                if window >= right:
                    ready_mass += mass
                elif window > left:
                    ready_mass += mass * ((window - left) / (right - left))
        ready_prob = min(1.0, max(0.0, ready_mass / total_mass))

        # 2. 条件期望剩余停止时长 E[T_e^rem | T_e^stop > elapsed]
        expected_sum = sum(mass * 0.5 * (left + right) for mass, left, right in segments)
        expected_sum += fail_mass * fail_rem
        expected_rem = expected_sum / total_mass

        # 3. 条件分布的 P90 剩余时长分位数
        target = 0.9 * total_mass
        acc = 0.0
        p90_rem = fail_rem
        for mass, left, right in segments:
            if acc + mass >= target:
                frac = (target - acc) / mass
                p90_rem = left + frac * (right - left)
                break
            acc += mass
        return ready_prob, expected_rem, p90_rem


class FOUPATModel:
    """基于式(6)视场不确定度（FOU）角方差的随机 PAT 建链工厂。"""

    def __init__(self, config: FOUPATConfig | None = None):
        self.config = config or FOUPATConfig()

    def fou_sigma(
        self,
        distance_m: float,
        angular_rate_rad_s: float,
        *,
        is_gsl: bool = False,
    ) -> float:
        """按式(6)计算 FOU 标准差：sqrt(sigma_att^2 + (sigma_pos/d)^2 + (tau_servo*omega)^2)。"""
        dist = max(float(distance_m), 1.0)
        omega = max(0.0, float(angular_rate_rad_s))
        c = self.config
        var = (
            c.sigma_att_rad ** 2
            + (c.sigma_pos_m / dist) ** 2
            + (c.tau_servo_s * omega) ** 2
        )
        sigma = math.sqrt(var)
        return sigma * c.gsl_scale if is_gsl else sigma

    def descriptor(
        self,
        distance_m: float,
        angular_rate_rad_s: float,
        *,
        is_gsl: bool = False,
    ) -> PATDescriptor:
        """根据当前几何距离与视线角速度生成冻结的 PAT 描述符 D_e^0。"""
        c = self.config
        sigma = self.fou_sigma(distance_m, angular_rate_rad_s, is_gsl=is_gsl)
        # 计算覆盖 coverage_sigma * sigma 圆形不确定区域所需的离散扫描网格点数。
        if sigma <= 0.0:
            grid_points = c.min_grid_points
            k_eff = c.coverage_sigma
        else:
            diameter_over_beam = (2.0 * c.coverage_sigma * sigma) / c.beam_divergence_rad
            raw_points = int(math.ceil(diameter_over_beam ** 2))
            grid_points = max(c.min_grid_points, min(c.max_grid_points, raw_points))
            # 当网格点数受 max_grid_points 上限截断时，实际扫描半径收缩，单轮捕获率随之下降。
            k_eff = min(c.coverage_sigma, math.sqrt(grid_points) * c.beam_divergence_rad / (2.0 * sigma))
        scan_success_prob = min(1.0, max(1e-6, 1.0 - math.exp(-0.5 * (k_eff ** 2))))
        scan_fail_s = grid_points * c.dwell_s
        return PATDescriptor(
            scan_success_prob=scan_success_prob,
            scan_fail_s=scan_fail_s,
            max_scans=c.max_scans,
            grid_points=grid_points,
            fou_sigma_rad=sigma,
        )

    def sample_edge(
        self,
        distance_m: float,
        angular_rate_rad_s: float,
        rng: random.Random,
        *,
        is_gsl: bool = False,
    ) -> tuple[float, bool, PATDescriptor]:
        """冻结描述符并采样一次建链结果，返回 (T_e^stop, J_e, D_e^0)。"""
        desc = self.descriptor(distance_m, angular_rate_rad_s, is_gsl=is_gsl)
        duration_s, success = desc.sample(rng)
        return duration_s, success, desc
