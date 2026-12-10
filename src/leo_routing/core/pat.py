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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache
import math
import os
import random

try:
    from . import pat_fast as _pat_fast
except ImportError:  # pragma: no cover - 未编译 C++ 扩展时自动回退至纯 Python 数值求积
    _pat_fast = None


def has_cpp_pat() -> bool:
    """返回当前环境是否已成功加载 C++17 FOU-PAT 加速扩展。"""
    return _pat_fast is not None

# 5 点高斯–勒让德求积节点与权重（在 [-1, 1] 上对最高 9 次多项式代数精确）。
_GL5_INNER = math.sqrt(5.0 - 2.0 * math.sqrt(10.0 / 7.0)) / 3.0
_GL5_OUTER = math.sqrt(5.0 + 2.0 * math.sqrt(10.0 / 7.0)) / 3.0
_GL5_WEIGHT_INNER = (322.0 + 13.0 * math.sqrt(70.0)) / 900.0
_GL5_WEIGHT_OUTER = (322.0 - 13.0 * math.sqrt(70.0)) / 900.0
_GL5_NODES = (-_GL5_OUTER, -_GL5_INNER, 0.0, _GL5_INNER, _GL5_OUTER)
_GL5_WEIGHTS = (_GL5_WEIGHT_OUTER, _GL5_WEIGHT_INNER, 128.0 / 225.0, _GL5_WEIGHT_INNER, _GL5_WEIGHT_OUTER)


@dataclass(frozen=True)
class ConditionalRemCDF:
    """单跳在条件事件 {T_e^stop > elapsed_s} 下的剩余停止时长精确分布。

    用于路径级并行建链 T_P^ready = max_e T_e^rem 的联合分布计算：
    - segments 保存归一化后的各成功扫描分段 (prob, left, right)，区间内为均匀分布；
    - point_prob / point_rem 表示离散点质量（FOU 耗尽重试失败质量或确定性阶跃）。
    """

    segments: tuple[tuple[float, float, float], ...]
    point_prob: float
    point_rem: float
    max_rem: float
    breakpoints: tuple[float, ...]
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # 预计算哈希值，避免在路径特征缓存查询时重复递归哈希整棵分段元组树
        object.__setattr__(
            self,
            "_cached_hash",
            hash((self.segments, self.point_prob, self.point_rem, self.max_rem, self.breakpoints)),
        )

    def __hash__(self) -> int:
        return self._cached_hash

    @classmethod
    def deterministic(cls, rem_s: float) -> ConditionalRemCDF:
        """构造确定性剩余建链时长的退化阶跃分布。"""
        rem = max(0.0, float(rem_s))
        bps = (0.0, rem) if rem > 0.0 else (0.0,)
        return cls(
            segments=(),
            point_prob=1.0,
            point_rem=rem,
            max_rem=rem,
            breakpoints=bps,
        )

    def cdf(self, t: float) -> float:
        """计算右连续分布函数 F_e(t) = Pr(T_e^rem <= t | T_e^stop > elapsed)。"""
        if t < 0.0:
            return 0.0
        if t >= self.max_rem:
            return 1.0
        acc = 0.0
        for prob, left, right in self.segments:
            if t >= right:
                acc += prob
            elif t > left:
                acc += prob * ((t - left) / (right - left))
        if self.point_prob > 0.0 and t >= self.point_rem:
            acc += self.point_prob
        return min(1.0, max(0.0, acc))

    def window_ready_prob(self, window_s: float) -> float:
        """计算给定可见窗口内成功就绪的条件概率 Pr(J_e = succ, T_e^rem < window)。"""
        window = max(0.0, float(window_s))
        if window <= 0.0 or not self.segments:
            return 0.0
        acc = 0.0
        for prob, left, right in self.segments:
            if window >= right:
                acc += prob
            elif window > left:
                acc += prob * ((window - left) / (right - left))
        return min(1.0, max(0.0, acc))

    def success_before(self, window_s: float):
        """截取成功子分布并归一化，返回成功概率及成功条件分布；无成功质量时返回 None。

        仅用于随机扫描描述符。确定性跳上的点质量代表成功，而随机扫描末端的点质量
        代表失败，调用方必须从链路类型区分二者，不能根据点质量大小猜测语义。
        """
        pieces = []
        for mass, left, right in self.segments:
            end = min(window_s, right)
            if end > left:
                pieces.append((mass * (end - left) / (right - left), left, end))
        total = sum(part[0] for part in pieces)
        if total == 0:
            return 0.0, None
        segments = tuple((mass / total, left, end) for mass, left, end in pieces)
        bounds = tuple(sorted({0.0, *(t for _, left, end in pieces for t in (left, end))}))
        return min(1.0, total), ConditionalRemCDF(segments, 0.0, bounds[-1], bounds[-1], bounds)

    def mean(self) -> float:
        """计算单跳条件期望剩余停止时长 E[T_e^rem | T_e^stop > elapsed]。"""
        expected = sum(prob * 0.5 * (left + right) for prob, left, right in self.segments)
        return expected + self.point_prob * self.point_rem

    def quantile(self, q: float) -> float:
        """解析求解单跳条件剩余停止时长的 q 分位数。"""
        if q <= 0.0:
            return 0.0
        if q >= 1.0:
            return self.max_rem
        acc = 0.0
        for prob, left, right in self.segments:
            if acc + prob >= q:
                frac = (q - acc) / prob
                return left + frac * (right - left)
            acc += prob
        return self.point_rem


def joint_max_mean_and_quantile(
    cdfs: Sequence[ConditionalRemCDF],
    quantile: float = 0.9,
    *,
    cdf_evaluators: dict[ConditionalRemCDF, Callable[[float], float]] | None = None,
) -> tuple[float, float]:
    """根据各独立跳的条件 CDF 乘积求最大就绪时长的期望与分位数。

    同一决策轮内，多条路径常共享物理边和求积节点。可按完整条件分布与求值时刻
    复用单跳 CDF，保留原始分段、求积顺序和二分判定。
    """
    if not cdfs:
        return 0.0, 0.0
    if len(cdfs) == 1:
        return cdfs[0].mean(), cdfs[0].quantile(quantile)
    if all(not c.segments for c in cdfs):
        # 确定性多跳快路径：各跳均无随机弥散，直接取最大剩余时长。
        max_rem = max(c.point_rem for c in cdfs)
        return max_rem, max_rem

    if _pat_fast is not None and os.environ.get("LEO_DISABLE_CPP_PAT") != "1":
        specs = [
            (c.segments, c.point_prob, c.point_rem, c.max_rem, c.breakpoints)
            for c in cdfs
        ]
        return _pat_fast.joint_max_mean_and_quantile_cpp(specs, float(quantile))

    t_max = max(c.max_rem for c in cdfs)
    if t_max <= 0.0:
        return 0.0, 0.0

    # 合并所有跳的分段断点，确保每个子区间 [a, b] 内 F_P(t) 为光滑多项式。
    raw_bps = {0.0, t_max}
    for c in cdfs:
        for bp in c.breakpoints:
            if 0.0 <= bp <= t_max:
                raw_bps.add(bp)
    breakpoints = sorted(raw_bps)

    # 确定性跳在 t < t_det_max 时恒有 F_e(t)=0，因此联合 CDF 在 [0, t_det_max) 恒为 0，
    # 对应尾积分贡献恒等于 t_det_max，可直接跳过该区间的全部求积与二分求值。
    t_det_max = max((c.point_rem for c in cdfs if not c.segments), default=0.0)

    def cdf_evaluator(cdf: ConditionalRemCDF) -> Callable[[float], float]:
        # 每条路径只查一次分布对应的缓存，用轻量 dict 替代 functools.cache 减少调用栈开销。
        if cdf_evaluators is None:
            return cdf.cdf
        evaluate = cdf_evaluators.get(cdf)
        if evaluate is None:
            memo: dict[float, float] = {}
            raw_cdf = cdf.cdf

            def _memo_cdf(t: float) -> float:
                val = memo.get(t)
                if val is None:
                    val = raw_cdf(t)
                    memo[t] = val
                return val

            evaluate = _memo_cdf
            cdf_evaluators[cdf] = evaluate
        return evaluate

    evaluators = tuple(cdf_evaluator(cdf) for cdf in cdfs if cdf.segments)

    def joint_cdf(t: float) -> float:
        if t < t_det_max:
            return 0.0
        prod = 1.0
        for evaluate in evaluators:
            prod *= evaluate(t)
        return prod

    def _gauss_legendre_tail(a: float, b: float) -> float:
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        acc = 0.0
        for node, weight in zip(_GL5_NODES, _GL5_WEIGHTS):
            t_eval = mid + half * node
            acc += weight * (1.0 - joint_cdf(t_eval))
        return half * acc

    # 1. 尾积分 E[T_P^ready] = \int_0^{t_max} (1 - F_P(t)) dt。
    # 5 点高斯–勒让德对 <=9 跳精确；跳数超过 9 时将子区间二等分一次维持极高精度。
    bisect_subinterval = len(cdfs) > 9
    expected_ready = min(t_det_max, t_max)
    for idx in range(len(breakpoints) - 1):
        a = breakpoints[idx]
        b = breakpoints[idx + 1]
        if b <= t_det_max or b - a <= 1e-15:
            continue
        if a < t_det_max:
            a = t_det_max
        if bisect_subinterval:
            m = 0.5 * (a + b)
            expected_ready += _gauss_legendre_tail(a, m) + _gauss_legendre_tail(m, b)
        else:
            expected_ready += _gauss_legendre_tail(a, b)

    # 2. 单调不减联合 CDF 的分位数 inf{t >= 0 : F_P(t) >= quantile}。
    if quantile <= 0.0 or joint_cdf(0.0) >= quantile:
        return expected_ready, 0.0
    if quantile >= 1.0:
        return expected_ready, t_max

    q_ready = t_max
    for idx in range(len(breakpoints) - 1):
        a = breakpoints[idx]
        b = breakpoints[idx + 1]
        if b < t_det_max:
            continue
        if joint_cdf(b) >= quantile:
            if joint_cdf(a) >= quantile:
                q_ready = a
                break
            lo, hi = a, b
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if joint_cdf(mid) >= quantile:
                    hi = mid
                else:
                    lo = mid
            q_ready = hi
            break
    return expected_ready, q_ready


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

    def success_probability(self) -> float:
        """冷启动在重试预算内最终捕获的概率；对极小单轮概率避免 1-q**N 相消。"""
        if self.scan_success_prob == 1.0:
            return 1.0
        return -math.expm1(self.max_scans * math.log1p(-self.scan_success_prob))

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

    def conditional_rem_cdf(self, elapsed_s: float) -> ConditionalRemCDF:
        """构造给定已用时长下剩余停止时长 T_e^rem | {T_e^stop > elapsed_s} 的分段解析分布。"""
        elapsed = max(0.0, float(elapsed_s))
        t_fail = self.scan_fail_s
        max_duration = self.max_scans * t_fail
        if elapsed >= max_duration - 1e-12:
            return ConditionalRemCDF(
                segments=(),
                point_prob=1.0,
                point_rem=0.0,
                max_rem=0.0,
                breakpoints=(0.0,),
            )

        p = self.scan_success_prob
        q = 1.0 - p
        k0 = min(self.max_scans - 1, int(elapsed // t_fail))
        r0 = elapsed - k0 * t_fail

        # 构造条件在 {T_e^stop > elapsed} 下的各分段剩余时间分布。
        # 每个成功分段为 (prob_mass, left_rem, right_rem) 上的均匀分布。
        raw_segments: list[tuple[float, float, float]] = []
        first_mass = (q ** k0) * p * ((t_fail - r0) / t_fail)
        if first_mass > 0.0 and t_fail - r0 > 0.0:
            raw_segments.append((first_mass, 0.0, t_fail - r0))
        for k in range(k0 + 1, self.max_scans):
            mass = (q ** k) * p
            if mass > 0.0:
                left = (k - k0) * t_fail - r0
                right = left + t_fail
                raw_segments.append((mass, left, right))
        fail_mass = q ** self.max_scans
        fail_rem = max(0.0, max_duration - elapsed)

        total_mass = sum(seg[0] for seg in raw_segments) + fail_mass
        if total_mass <= 0.0:
            return ConditionalRemCDF(
                segments=(),
                point_prob=1.0,
                point_rem=0.0,
                max_rem=0.0,
                breakpoints=(0.0,),
            )

        norm_segments = tuple(
            (mass / total_mass, left, right) for mass, left, right in raw_segments
        )
        point_prob = fail_mass / total_mass
        bps = {0.0, fail_rem}
        for _, left, right in norm_segments:
            bps.add(left)
            bps.add(right)
        return ConditionalRemCDF(
            segments=norm_segments,
            point_prob=point_prob,
            point_rem=fail_rem,
            max_rem=fail_rem,
            breakpoints=tuple(sorted(bps)),
        )

    def conditional_stats(self, elapsed_s: float, window_s: float) -> tuple[float, float, float]:
        """仅凭冻结描述符与已用时长计算 (窗口内就绪概率, 期望剩余时长, P90 剩余时长)。

        严格在条件事件 {T_e^stop > elapsed_s} 下解析积分，不读取任何真实抽样值。
        """
        cdf = self.conditional_rem_cdf(elapsed_s)
        return cdf.window_ready_prob(window_s), cdf.mean(), cdf.quantile(0.9)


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
