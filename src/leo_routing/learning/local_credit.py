"""方案 1：逐流局域子团队协同信用分配模块（自身 + 直接竞争邻居）。

本模块在不改变全局团队优化目标的前提下，将单条流在 PPO 更新中接收到的
高方差全网团队优势，与低方差的“局域子团队短期折扣回报残差”按可配置权重混合：
1. 仅使用轮首快照中严格出手前可观测的状态、在建/在服路径与候选路径构造
   竞争邻域 $\\mathcal{N}_e(i)$（包含自身及共享物理边或光终端的直接竞争流）；
2. 在环境物理积分期间已同步精确记账各流连续时间折扣奖励 $r_e(f)$，通过
   $O(T \\cdot |F|)$ 后向递推计算每条流在剩余窗口内的局域子团队回报；
3. 在多轨迹并行更新中采用留一轨迹交叉拟合（leave-one-rollout-out）岭回归，
   扣除严格出手前基线（邻域规模、各状态流数及有效折扣窗口）预测，再按全批
   残差标准差缩放，并与原团队优势按剩余窗口平滑衰减权重混合。
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

from leo_routing.core.models import Snapshot

# 允许的局域邻域构造方法
VALID_LOCAL_CREDIT_MODES = ("self", "terminal_top3", "terminal_all")


def compute_local_neighbors(
    snapshot: Snapshot,
    *,
    mode: str = "terminal_top3",
    max_candidates: int | None = None,
) -> dict[int, frozenset[int]]:
    """基于轮首严格出手前快照，构造每条活跃流的直接竞争邻域（始终包含自身）。

    说明：
    - ``self``：仅包含流自身，用于消融验证“纯个人回报是否会鼓励自私抢占”；
    - ``terminal_top3``：收集每条流现有服务/目标路径及前 3 条候选路径所涉及的物理终端，
      将共享任一终端（共享物理边必共享两端点，故自动覆盖同边共享与端口异向争用）的流
      归入同一直接竞争邻域；
    - ``terminal_all``：收集全部候选路径所涉及的物理终端（若指定 ``max_candidates`` 则截断）。
    """
    if mode not in VALID_LOCAL_CREDIT_MODES:
        raise ValueError(f"未知局域信用邻域模式 {mode!r}，须为 {VALID_LOCAL_CREDIT_MODES}")

    flow_ids = sorted(snapshot.flows)
    if mode == "self":
        return {fid: frozenset((fid,)) for fid in flow_ids}

    k_cap: int | None = 3 if mode == "terminal_top3" else max_candidates
    # 建立“物理终端 -> 涉及该终端的流集合”与“流 -> 涉及终端集合”双向稀疏倒排索引
    term_to_flows: dict[tuple[int, int], set[int]] = defaultdict(set)
    flow_terms: dict[int, set[tuple[int, int]]] = {}

    for fid in flow_ids:
        flow = snapshot.flows[fid]
        terms: set[tuple[int, int]] = set()
        if flow.service_path:
            for edge in flow.service_path:
                terms.update(edge.endpoints)
        if flow.target_path:
            for edge in flow.target_path:
                terms.update(edge.endpoints)
        cands = snapshot.candidates.get(fid, ())
        if k_cap is not None:
            cands = cands[:k_cap]
        for path in cands:
            for edge in path:
                terms.update(edge.endpoints)
        flow_terms[fid] = terms
        for term in terms:
            term_to_flows[term].add(fid)

    neighbors: dict[int, frozenset[int]] = {}
    for fid in flow_ids:
        nbrs = {fid}
        for term in flow_terms[fid]:
            nbrs.update(term_to_flows[term])
        neighbors[fid] = frozenset(nbrs)
    return neighbors


def extract_flow_state_flags(snapshot: Snapshot) -> dict[int, tuple[int, int, int, int]]:
    """提取轮首快照中每条流的紧凑出手前状态标志 ``(is_waiting, is_interrupted, is_serving, has_target)``。"""
    flags: dict[int, tuple[int, int, int, int]] = {}
    for fid, flow in snapshot.flows.items():
        is_serving = 1 if flow.service_path is not None else 0
        is_interrupted = 1 if (flow.service_path is None and flow.ever_served) else 0
        is_waiting = 1 if (flow.service_path is None and not flow.ever_served) else 0
        has_target = 1 if flow.target_path is not None else 0
        flags[fid] = (is_waiting, is_interrupted, is_serving, has_target)
    return flags


def compute_rollout_local_stats(
    step_flow_rewards: Sequence[Mapping[int, float]],
    durations: Sequence[float],
    step_local_neighbors: Sequence[Mapping[int, frozenset[int]]],
    step_flow_states: Sequence[Mapping[int, tuple[int, int, int, int]]],
    active_flow_ids_per_step: Sequence[Sequence[int]],
    *,
    decay_rate: float = 0.05,
) -> tuple[list[float], list[tuple[float, ...]], list[float]]:
    """通过 $O(T \\cdot |F|)$ 后向递推计算每个可训练样本的局域折扣回报、出手前基线特征与剩余窗口。

    注意：
    - 递推仅跨采样窗口内实际发生的事件步（不使用跨片段 bootstrap），因此残差无截断伪值；
    - 邻域成员在出手前时刻 $e$ 冻结，但对其未来剩余窗口内的持续代价求和，从而完整捕获
      当前动作给竞争对手带来的延迟、绕路、等待或中断外部性；
    - 返回的三组列表与 ``active_flow_ids_per_step`` 展平后的可训练样本顺序严格一一对应。
    """
    n_steps = len(durations)
    if not (
        len(step_flow_rewards) == n_steps
        and len(step_local_neighbors) == n_steps
        and len(step_flow_states) == n_steps
        and len(active_flow_ids_per_step) == n_steps
    ):
        raise ValueError("compute_rollout_local_stats 各输入序列长度必须一致")
    if decay_rate < 0.0 or not math.isfinite(decay_rate):
        raise ValueError("decay_rate 必须为有限非负数")
    if n_steps == 0:
        return [], [], []

    # 第 1 步：后向扫描每步每条流的单步折扣后缀回报 suffix[e][f] 与剩余物理时长 tau[e]
    suffix_per_step: list[dict[int, float]] = [{} for _ in range(n_steps)]
    tau_per_step = [0.0] * n_steps
    next_suffix: dict[int, float] = {}
    tau_acc = 0.0
    for step_idx in range(n_steps - 1, -1, -1):
        dt = max(0.0, float(durations[step_idx]))
        tau_acc += dt
        tau_per_step[step_idx] = tau_acc
        gamma = math.exp(-decay_rate * dt) if decay_rate > 0.0 else 1.0
        cur_rewards = step_flow_rewards[step_idx]
        cur_suffix: dict[int, float] = {}
        # 对上一时刻尚存未来回报的流先做物理时间衰减
        if gamma != 0.0:
            for fid, val in next_suffix.items():
                decayed = gamma * val
                if decayed != 0.0:
                    cur_suffix[fid] = decayed
        # 再叠加本事件区间内产生的连续时间折扣奖励（已在 step 内按区间中点/精确积分折算）
        for fid, rew in cur_rewards.items():
            cur_suffix[fid] = cur_suffix.get(fid, 0.0) + float(rew)
        suffix_per_step[step_idx] = cur_suffix
        next_suffix = cur_suffix

    # 第 2 步：按事件顺序展平提取可训练样本的局域回报、严格出手前 10 维特征与剩余时长
    returns: list[float] = []
    features: list[tuple[float, ...]] = []
    horizons: list[float] = []

    for step_idx in range(n_steps):
        active_fids = active_flow_ids_per_step[step_idx]
        if not active_fids:
            continue
        tau_e = tau_per_step[step_idx]
        # 有效折扣时长 D_e = \int_0^{tau_e} exp(-decay_rate * t) dt
        d_e = (-math.expm1(-decay_rate * tau_e) / decay_rate) if decay_rate > 0.0 else tau_e
        cur_suffix = suffix_per_step[step_idx]
        nbr_map = step_local_neighbors[step_idx]
        state_map = step_flow_states[step_idx]

        for fid in active_fids:
            nbrs = nbr_map.get(fid, frozenset((fid,)))
            local_ret = 0.0
            n_wait = 0
            n_int = 0
            n_srv = 0
            n_pat = 0
            for nbr in nbrs:
                local_ret += cur_suffix.get(nbr, 0.0)
                flags = state_map.get(nbr)
                if flags is not None:
                    n_wait += flags[0]
                    n_int += flags[1]
                    n_srv += flags[2]
                    n_pat += flags[3]
            n_nbr = float(len(nbrs))
            w_f = float(n_wait)
            i_f = float(n_int)
            s_f = float(n_srv)
            p_f = float(n_pat)
            # 全部特征仅依赖事件 step_idx 决策前的快照与剩余时长，绝不读取本动作或未来占用
            features.append(
                (
                    1.0,
                    n_nbr,
                    w_f,
                    i_f,
                    s_f,
                    p_f,
                    d_e,
                    w_f * d_e,
                    i_f * d_e,
                    s_f * d_e,
                )
            )
            returns.append(local_ret)
            horizons.append(tau_e)

    return returns, features, horizons


def _solve_ridge(xtx: np.ndarray, xty: np.ndarray, reg_diag: np.ndarray) -> np.ndarray:
    """稳健求解岭回归正规方程；遭遇数值病态时自动回退最小二乘解。"""
    mat = xtx + reg_diag
    try:
        return np.linalg.solve(mat, xty)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(mat, xty, rcond=None)
        return coef


def compute_crossfitted_local_advantages(
    per_rollout_returns: Sequence[Sequence[float]],
    per_rollout_features: Sequence[Sequence[Sequence[float]]],
    per_rollout_horizons: Sequence[Sequence[float]],
    *,
    ridge_alpha: float = 1.0,
    min_horizon_s: float = 2.0,
    local_weight: float = 0.5,
) -> tuple[list[float], list[float], dict[str, float]]:
    """使用留一轨迹交叉拟合（leave-one-rollout-out）岭回归扣除局域基线，返回标准化残差与有效混合权重。

    设计细节：
    - 对轨迹 $w$ 拟合基线参数 $\\psi_{-w}$ 时，仅使用其他轨迹 $w' \\neq w$ 的样本，
      使 $w$ 内同一前缀下的不同候选动作面对完全相同的基线预测与缩放常数，消除样本内拟合泄漏；
    - 仅对非常数特征施加岭正则 $\\alpha$，截距项不惩罚；
    - 全批残差按自身标准差 ``std + 1e-8`` 缩放（不强行减全批均值，以免将自身轨迹样本均值泄露进残差），
      再结合剩余物理窗口 $\\tau_e$ 的平滑衰减因子 $\\min(1, \\tau_e / \\tau_{\\min})$ 输出有效权重。
    """
    if not (
        len(per_rollout_returns) == len(per_rollout_features) == len(per_rollout_horizons)
    ):
        raise ValueError("per_rollout_* 列表长度必须一致")
    if min_horizon_s <= 0.0 or not math.isfinite(min_horizon_s):
        raise ValueError("min_horizon_s 必须为有限正数")
    if not (0.0 <= local_weight <= 1.0) or not math.isfinite(local_weight):
        raise ValueError("local_weight 必须在 [0, 1] 内")
    if ridge_alpha < 0.0 or not math.isfinite(ridge_alpha):
        raise ValueError("ridge_alpha 必须为有限非负数")

    non_empty = [idx for idx, rets in enumerate(per_rollout_returns) if len(rets) > 0]
    if not non_empty:
        return [], [], {
            "local_baseline_r2": 0.0,
            "local_adv_std": 0.0,
            "local_adv_mean": 0.0,
            "mean_nbr_size": 0.0,
            "mean_eff_local_weight": 0.0,
        }

    # 将每条轨迹转为 float64 数组并预先累加其正规方程充分统计量 (X^T X, X^T y)
    feat_dim = len(per_rollout_features[non_empty[0]][0])
    x_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)
    y_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)
    xtx_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)
    xty_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)
    counts = [0] * len(per_rollout_returns)

    xtx_total = np.zeros((feat_dim, feat_dim), dtype=np.float64)
    xty_total = np.zeros((feat_dim,), dtype=np.float64)
    total_samples = 0

    for idx in non_empty:
        x_arr = np.asarray(per_rollout_features[idx], dtype=np.float64)
        y_arr = np.asarray(per_rollout_returns[idx], dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != feat_dim or y_arr.shape != (x_arr.shape[0],):
            raise ValueError(f"轨迹 {idx} 的局域特征或回报形状不合法")
        x_list[idx] = x_arr
        y_list[idx] = y_arr
        xtx = x_arr.T @ x_arr
        xty = x_arr.T @ y_arr
        xtx_list[idx] = xtx
        xty_list[idx] = xty
        counts[idx] = int(y_arr.shape[0])
        xtx_total += xtx
        xty_total += xty
        total_samples += counts[idx]

    # 仅对非常数项加 L2 正则；截距列保留极小稳定性项避免全空矩阵奇异
    reg_diag = np.eye(feat_dim, dtype=np.float64) * float(ridge_alpha)
    reg_diag[0, 0] = 1e-8

    pred_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)
    res_list: list[np.ndarray | None] = [None] * len(per_rollout_returns)

    if len(non_empty) >= 2:
        for idx in non_empty:
            other_cnt = total_samples - counts[idx]
            x_cur = x_list[idx]
            y_cur = y_list[idx]
            assert x_cur is not None and y_cur is not None
            if other_cnt >= 2:
                xtx_other = xtx_total - xtx_list[idx]  # type: ignore[operator]
                xty_other = xty_total - xty_list[idx]  # type: ignore[operator]
                psi = _solve_ridge(xtx_other, xty_other, reg_diag)
                pred = x_cur @ psi
            elif other_cnt == 1:
                # 仅有 1 个外部样本时直接用其均值作为常数预测
                other_y_sum = float(xty_total[0] - xty_list[idx][0])  # type: ignore[index]
                pred = np.full_like(y_cur, other_y_sum)
            else:
                pred = np.zeros_like(y_cur)
            pred_list[idx] = pred
            res_list[idx] = y_cur - pred
    else:
        # 单轨迹（如单进程单元测试）退化为批内岭回归残差
        idx = non_empty[0]
        x_cur = x_list[idx]
        y_cur = y_list[idx]
        assert x_cur is not None and y_cur is not None
        if total_samples >= 2:
            psi = _solve_ridge(xtx_total, xty_total, reg_diag)
            pred = x_cur @ psi
        else:
            pred = np.array([float(y_cur.mean())], dtype=np.float64)
        pred_list[idx] = pred
        res_list[idx] = y_cur - pred

    # 按原始 rollout 顺序拼接并统计基线解释方差 R^2、标准差与平均邻域规模
    y_all = np.concatenate([y_list[idx] for idx in non_empty])  # type: ignore[list-item]
    pred_all = np.concatenate([pred_list[idx] for idx in non_empty])  # type: ignore[list-item]
    res_all = np.concatenate([res_list[idx] for idx in non_empty])  # type: ignore[list-item]
    nbr_all = np.concatenate([x_list[idx][:, 1] for idx in non_empty])  # type: ignore[index]
    horizons_all = np.concatenate(
        [np.asarray(per_rollout_horizons[idx], dtype=np.float64) for idx in non_empty]
    )

    y_var = float(np.var(y_all))
    mse = float(np.mean((y_all - pred_all) ** 2))
    r2 = (1.0 - mse / y_var) if y_var > 1e-12 else 0.0

    res_std = float(np.std(res_all))
    res_mean = float(np.mean(res_all))
    if res_std > 1e-8:
        norm_adv_all = res_all / (res_std + 1e-8)
    else:
        norm_adv_all = res_all

    eff_weights_all = local_weight * np.clip(horizons_all / float(min_horizon_s), 0.0, 1.0)
    diagnostics = {
        "local_baseline_r2": float(r2),
        "local_adv_std": float(res_std),
        "local_adv_mean": float(res_mean),
        "mean_nbr_size": float(np.mean(nbr_all)),
        "mean_eff_local_weight": float(np.mean(eff_weights_all)),
    }
    return norm_adv_all.tolist(), eff_weights_all.tolist(), diagnostics
