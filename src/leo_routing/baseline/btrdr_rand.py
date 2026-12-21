"""论文 v12 工程参考基线：随机顺位动态光星间链路路由（BTRDR-Rand [3]）。

设计对齐论文第 VI-B 节第 1 项：
1. 与全部学习方法共享完全相同的 BTRDR 候选路径池（每流前 8 条绑定物理路径）；
2. 在同一随机排列 sigma_n 下按顺序决策，并实时通过 env.preview_action 执行轮内临时
   端口互斥与链路容量（4 槽位）物理掩码核验，严保零物理约束违例；
3. 对正在建链（target_path）或剩余寿命充足的在服流保持当前安排，其余需要规划的流
   直接选取通过物理掩码的 BTRDR 综合评分最高候选路径，用于度量 RL 策略相对领域规则的净收益。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import random

from leo_routing.core.candidates import (
    btrdr_candidate_snapshot,
    path_node_sequence,
    path_readiness_features,
)
from leo_routing.core.models import Action, Snapshot


def upgrade_saving_seconds(
    remaining_bits: float,
    serving_bps: float,
    candidate_bps: float,
    serving_lifetime_s: float,
    readiness_s: float,
) -> float:
    """给定候选已通过预演，返回预计比保持原路径少用的秒数。

    这是单次决策的局部预测，不读取将来真实捕获结果。旧路在新路就绪前
    继续送数，但最多送到自身窗口结束。即使旧路无法传完也以其当前速率
    外推作参照，不把尚未发生的再次换路或随机失败记入预期收益。
    若原路在就绪前已能传完，升级没有意义，收益定义为零。
    """
    if serving_bps <= 0 or candidate_bps <= 0:
        raise ValueError("在服和候选速率必须为正")
    old_seconds = remaining_bits / serving_bps
    overlap = min(readiness_s, serving_lifetime_s)
    if old_seconds <= overlap:
        return 0.0
    remaining = max(0.0, remaining_bits - serving_bps * overlap)
    return old_seconds - (readiness_s + remaining / candidate_bps)


@dataclass
class BTRDRRandPolicy:
    """随机顺位顺序掩码 BTRDR 工程参考策略（支持 step 与 select_ordered 双接口）。"""

    order_seed: int = 17
    proactive_trigger_s: float = 5.0
    use_lookahead: bool = True
    max_paths: int = 8
    allow_rejection: bool = False
    bw_greedy: bool = False
    # 默认 None 完全保留原有 BTRDR-BW。显式给出零表示只接受严格正收益，
    # 因此不能用布尔真假判断是否开启。每次独立评测都会新建策略实例。
    upgrade_min_saving_s: float | None = None
    # 可选同伴等待代价权重 λ（单位：自身等效秒 / 同伴等待秒）。
    # 默认 None 完全保持原行为；非负数值开启后在提前升级净收益与选路评分中
    # 计入 Theorem 1 对应的同伴预计额外等待 sum_j d_j(p)。
    peer_wait_weight: float | None = None
    early_upgrade_requests: int = field(init=False, default=0)
    early_upgrade_gain_sum_s: float = field(init=False, default=0.0)
    _order_rng: random.Random = field(init=False, repr=False)
    last_round_stats: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.order_seed, bool) or not isinstance(self.order_seed, int):
            raise ValueError("order_seed 必须是整数")
        if not math.isfinite(self.proactive_trigger_s) or self.proactive_trigger_s < 0.0:
            raise ValueError("proactive_trigger_s 必须为非负有限数")
        if not isinstance(self.use_lookahead, bool):
            raise ValueError("use_lookahead 必须是布尔值")
        if isinstance(self.max_paths, bool) or not isinstance(self.max_paths, int) or self.max_paths < 1:
            raise ValueError("max_paths 必须是正整数")
        if not isinstance(self.allow_rejection, bool):
            raise ValueError("allow_rejection 必须是布尔值")
        if not isinstance(self.bw_greedy, bool):
            raise ValueError("bw_greedy 必须是布尔值")
        threshold = self.upgrade_min_saving_s
        if threshold is not None:
            if not self.bw_greedy or not self.use_lookahead:
                raise ValueError("提前升级只适用于具备前瞻的 BTRDR-BW")
            if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold) or threshold < 0):
                raise ValueError("提前升级门槛须为非负有限秒数")
        pw_weight = self.peer_wait_weight
        if pw_weight is not None:
            if not self.bw_greedy or not self.use_lookahead:
                raise ValueError("同伴等待代价罚项只适用于具备前瞻的 BTRDR-BW")
            if (isinstance(pw_weight, bool) or not isinstance(pw_weight, (int, float))
                    or not math.isfinite(pw_weight) or pw_weight < 0):
                raise ValueError("同伴等待代价权重须为非负有限实数")
        self._order_rng = random.Random(int(self.order_seed))

    def _candidate_peer_delays_s(
        self,
        env,
        snap: Snapshot,
        fid: int,
        valid_cands: list[tuple],
        peer_readiness_cache: dict,
    ) -> list[float]:
        """复用学习策略的因果同伴机会成本提取器，返回各合法候选引起的同伴总等待秒数 sum_j d_j(p)。

        延迟导入以避免在未启用 peer_wait_weight 时引入 torch 开销。
        """
        from leo_routing.learning.peer_opp import PEER_OPP_DIM, compute_peer_opp_features

        if not valid_cands:
            return []
        options = [Action.keep(), *(Action.route(path) for path, _ in valid_cands)]
        valid_flags = [True] * len(options)
        feats = compute_peer_opp_features(
            env,
            snap,
            fid,
            options,
            valid_flags,
            readiness_cache=peer_readiness_cache,
            use_lookahead=self.use_lookahead,
            proactive_trigger_s=self.proactive_trigger_s,
            out_dim=PEER_OPP_DIM,
        )
        # 第 1 列存的是 log1p(sum_j d_j(p))，用 expm1 精确还原为秒
        return [max(0.0, math.expm1(float(feats[idx + 1, 1].item()))) for idx in range(len(valid_cands))]

    def _drop_decided_flow(self, snap: Snapshot, fid: int) -> Snapshot:
        """在启用同伴等待代价时，将已做决策（含 KEEP）的流移出未决候选池以对齐顺序因果口径。"""
        if self.peer_wait_weight is None or fid not in snap.candidates:
            return snap
        return replace(
            snap,
            candidates={k: v for k, v in snap.candidates.items() if k != fid},
        )

    def _early_upgrade(
        self,
        env,
        snap,
        fid,
        flow,
        valid,
        serving_rate,
        lifetime,
        cache,
        peer_readiness_cache,
    ):
        """仅在原规则会保持时比较更快的可行路径，返回对应的预留预演。

        依次使用原候选顺序，收益相等时保留先出现者。先检查速率可减少
        就绪分布计算。成功概率为零时就绪特征可能回退到窗口长度，须拒绝。
        若启用正的同伴等待代价权重且至少存在一条原始收益过门槛的候选，
        则改为比较扣减 λ * sum_j d_j(p) 后的净节省秒数。
        计数仅表示下发提前升级指令，不能混同于实际启动的物理链路数量。
        """
        threshold = self.upgrade_min_saving_s
        if threshold is None:
            return None
        eligible: list[tuple[int, object, object, float]] = []
        has_positive_raw = False
        for cand_idx, (path, preview) in enumerate(valid):
            rate = env.path_effective_rate(flow, path)
            if rate <= 1.01 * serving_rate:
                continue
            features = path_readiness_features(
                snap, path, use_lookahead=True, edge_cdf_cache=cache
            )
            ready = features["expected_ready_s"]
            if features["ready_prob"] <= 0 or ready >= features["min_lifetime_s"]:
                continue
            gain = upgrade_saving_seconds(
                flow.remaining_data, serving_rate, rate, lifetime, ready
            )
            eligible.append((cand_idx, path, preview, gain))
            if gain > threshold:
                has_positive_raw = True
        # 短路优化：无任何候选的原始收益超过门槛时，非负同伴罚项只可能更低，无需计算同伴特征
        if not eligible or not has_positive_raw:
            return None
        peer_delays: list[float] | None = None
        pw_weight = self.peer_wait_weight
        if pw_weight is not None and pw_weight > 0.0:
            peer_delays = self._candidate_peer_delays_s(
                env, snap, fid, valid, peer_readiness_cache
            )
        best = None
        best_gain = threshold
        for cand_idx, path, preview, raw_gain in eligible:
            penalty = float(pw_weight) * peer_delays[cand_idx] if peer_delays is not None else 0.0
            net_gain = raw_gain - penalty
            if net_gain > best_gain:
                best_gain = net_gain
                best = path, preview
        if best is not None:
            self.early_upgrade_requests += 1
            self.early_upgrade_gain_sum_s += best_gain
        return best

    def select_ordered(
        self, env, snapshot: Snapshot
    ) -> tuple[tuple[int, ...], dict[int, Action]]:
        """按随机排列顺序选择每条流通过物理掩码的最优 BTRDR 候选路径。"""
        work_snap = snapshot
        if not work_snap.candidates and work_snap.flows:
            work_snap = btrdr_candidate_snapshot(
                work_snap,
                processing_s=env.config.relay_processing_s,
                max_paths=self.max_paths,
                use_lookahead=self.use_lookahead,
                max_hops=env.config.max_hops,
            )

        flow_ids = sorted(work_snap.flows)
        order = tuple(self._order_rng.sample(flow_ids, len(flow_ids)))
        actions: dict[int, Action] = {}

        total_cand = 0
        masked_cand = 0
        only_keep_cnt = 0
        only_kc_cnt = 0
        seq_sum = 0
        edge_cdf_cache: dict = {}
        # 与 edge_cdf_cache 键格式不同，专门供 compute_peer_opp_features 复用轮内路径就绪计算
        peer_readiness_cache: dict = {}

        for fid in order:
            flow = work_snap.flows[fid]
            cands = work_snap.candidates.get(fid, ())
            total_cand += len(cands)
            seq_sum += len(
                {path_node_sequence(flow.source, p) for p in cands if p}
            )

            # 统计物理掩码诊断口径（与 RL 策略评估严格对齐）
            valid_cands = []
            for p in cands:
                nxt = env.preview_action(work_snap, fid, Action.route(p))
                if nxt is not None:
                    valid_cands.append((p, nxt))
                else:
                    masked_cand += 1

            # 仅在逐流诊断时读取当前顺位的真实候选与掩码；不改变候选排序或随机数。
            observer = getattr(self, "candidate_observer", None)
            if observer is not None:
                observer(work_snap, fid, cands, valid_cands)
            if not valid_cands:
                only_kc_cnt += 1
                if flow.target_path is None:
                    only_keep_cnt += 1

            # 已存在在建目标，或在服路径几何寿命充足时，保持当前安排避免不必要重配
            if flow.target_path is not None:
                actions[fid] = Action.keep()
                work_snap = self._drop_decided_flow(work_snap, fid)
                continue
            upgrade = None
            if flow.service_path is not None:
                if not self.use_lookahead:
                    # 无星历前瞻反应式基线：在服路径未断开前严守当前路径，不访问 future_lifetime，避免每秒无意义乱切
                    actions[fid] = Action.keep()
                    work_snap = self._drop_decided_flow(work_snap, fid)
                    continue
                min_life = min(
                    (work_snap.future_lifetime.get(e, 0.0) for e in flow.service_path),
                    default=0.0,
                )
                eff_rate_srv = (
                    env.path_effective_rate(flow, flow.service_path)
                    if hasattr(env, "path_effective_rate")
                    else float(flow.rate)
                )
                rem_tx = flow.remaining_data / max(eff_rate_srv, 1e-6)
                if min_life > self.proactive_trigger_s or rem_tx <= min_life:
                    # 未接入、已有目标、原临期预切三个分支均保持不变。升级
                    # 同样写回下方的预留前缀，后手流不能重复占用最后一个槽位。
                    upgrade = self._early_upgrade(
                        env,
                        work_snap,
                        fid,
                        flow,
                        valid_cands,
                        eff_rate_srv,
                        min_life,
                        edge_cdf_cache,
                        peer_readiness_cache,
                    )
                    if upgrade is None:
                        actions[fid] = Action.keep()
                        work_snap = self._drop_decided_flow(work_snap, fid)
                        continue

            if valid_cands:
                if upgrade is not None:
                    chosen_path, next_snap = upgrade
                elif self.bw_greedy and len(valid_cands) > 1:
                    # 带宽感知贪心基线：在满足物理可行性的 BTRDR 候选中，选择
                    # E[ready_s] + remaining_data / r_eff(p) (+ λ * sum_j d_j(p)) 最小的路径
                    # （同分保留 BTRDR 原排序）
                    peer_delays: list[float] | None = None
                    pw_weight = self.peer_wait_weight
                    if pw_weight is not None and pw_weight > 0.0:
                        peer_delays = self._candidate_peer_delays_s(
                            env, work_snap, fid, valid_cands, peer_readiness_cache
                        )
                    best_idx = 0
                    best_score = math.inf
                    for cand_idx, (cand_path, _) in enumerate(valid_cands):
                        readiness = path_readiness_features(
                            work_snap,
                            cand_path,
                            use_lookahead=self.use_lookahead,
                            edge_cdf_cache=edge_cdf_cache,
                        )
                        eff_r = (
                            env.path_effective_rate(flow, cand_path)
                            if hasattr(env, "path_effective_rate")
                            else float(flow.rate)
                        )
                        penalty = (
                            float(pw_weight) * peer_delays[cand_idx]
                            if peer_delays is not None
                            else 0.0
                        )
                        score = float(readiness["expected_ready_s"]) + (
                            flow.remaining_data / max(eff_r, 1e-6)
                        ) + penalty
                        if score < best_score - 1e-9:
                            best_score = score
                            best_idx = cand_idx
                    chosen_path, next_snap = valid_cands[best_idx]
                else:
                    chosen_path, next_snap = valid_cands[0]
                actions[fid] = Action.route(chosen_path)
                work_snap = replace(
                    next_snap,
                    candidates={
                        k: v for k, v in next_snap.candidates.items() if k != fid
                    },
                )
            else:
                actions[fid] = Action.keep()
                work_snap = self._drop_decided_flow(work_snap, fid)

        self.last_round_stats = {
            "k_flows": len(order),
            "total_candidates": total_cand,
            "masked_candidates": masked_cand,
            "only_keep": only_keep_cnt,
            "only_keep_or_cancel": only_kc_cnt,
            "distinct_node_sequences": seq_sum,
        }
        return order, actions

    def decide(self, env, snapshot: Snapshot) -> tuple[tuple[int, ...], dict[int, Action]]:
        """统一决策接口：返回本轮顺位与动作映射，供即时提交或计算延迟后提交复用。"""
        return self.select_ordered(env, snapshot)

    def step(self, env, snapshot: Snapshot, *, until: float | None = None):
        """统一策略步进接口：生成带物理掩码的 BTRDR-Rand 联合动作并推进环境。"""
        order, actions = self.decide(env, snapshot)
        if until is not None:
            return env.step(actions, order=order, until=until)
        return env.step(actions, order=order)


BASELINE_NAMES: tuple[str, ...] = ("btrdr_rand",)
POLICY_REGISTRY: dict[str, type[BTRDRRandPolicy]] = {"btrdr_rand": BTRDRRandPolicy}


def make_policy(name: str, parameters: dict | None = None) -> BTRDRRandPolicy:
    """按统一名称构造 v12 非学习参考策略实例，并校验参数合法性。"""
    if name not in POLICY_REGISTRY:
        raise ValueError(f"未知非学习基线策略：{name}（当前仅支持 {BASELINE_NAMES}）")
    if parameters is not None and not isinstance(parameters, dict):
        raise TypeError("策略参数必须为字典或 None")
    return POLICY_REGISTRY[name](**(parameters or {}))
