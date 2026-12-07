export type Point = [number, number | null];
type Direction = "up" | "down" | "flat";
type Tone = "positive" | "negative" | "neutral";
type Verdict = { label: string; note: string; tone: Tone };

function median(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

export const metricNotes: Record<string, string> = {
  mean_reward: "训练采样奖励越高越好，泛化表现需结合独立评估。",
  raw_cost_per_physical_s: "同一成本口径和流量设置下，每物理秒的原始成本越低越好。",
  explained_variance: "越接近 1，Critic 对回报波动的解释越充分。",
  value_loss: "反映当前批次的价值误差，受回报尺度和样本难度影响。",
  entropy: "反映策略随机性，也受活跃流数和可用候选动作影响。",
  approx_kl: "反映新旧策略的更新幅度，需结合奖励和评估判断。",
  evaluation_delay: "相同评估条件下，平均端到端时延越低越好。",
};

export function trainingTrend(metric: string, points: Point[]): Verdict {
  const values = points
    .map(([, y]) => y)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  if (values.length < 10)
    return {
      label: "样本不足",
      note: `已记录 ${values.length}/10 个有效 Update`,
      tone: "neutral",
    };
  // 比较相邻的 5+5 个有效 Update。用窗口内中位绝对偏差抑制波动和单轮尖峰。
  const prior = values.slice(-10, -5),
    recent = values.slice(-5);
  const a = median(prior),
    b = median(recent);
  const noise = median([
    ...prior.map((v) => Math.abs(v - a)),
    ...recent.map((v) => Math.abs(v - b)),
  ]);
  const tolerance = Math.max(
    noise,
    0.01 * Math.max(Math.abs(a), Math.abs(b)),
    1e-9,
  );
  const delta = b - a;
  const direction: Direction =
    Math.abs(delta) <= tolerance ? "flat" : delta > 0 ? "up" : "down";
  const labels: Record<string, Record<Direction, string>> = {
    mean_reward: {
      up: "训练奖励改善",
      down: "训练奖励走弱",
      flat: "暂无明确变化",
    },
    raw_cost_per_physical_s: {
      up: "单位时间成本升高",
      down: "单位时间成本降低",
      flat: "暂无明确变化",
    },
    explained_variance: {
      up: "Critic 拟合改善",
      down: "Critic 拟合走弱",
      flat: "暂无明确变化",
    },
    value_loss: {
      up: "价值误差增大",
      down: "价值误差减小",
      flat: "暂无明确变化",
    },
    entropy: { up: "策略更分散", down: "策略更集中", flat: "暂无明确变化" },
    approx_kl: {
      up: "更新幅度增大",
      down: "更新幅度减小",
      flat: "暂无明确变化",
    },
  };
  const directional =
    metric === "mean_reward" || metric === "explained_variance";
  const lowerIsBetter = metric === "raw_cost_per_physical_s";
  // 新增的监控指标可能还没有专用规则，仍应显示趋势方向并保留整页图表。
  const genericLabels = { up: "指标上升", down: "指标下降", flat: "暂无明确变化" };
  const metricLabels = Object.hasOwn(labels, metric) ? labels[metric] : genericLabels;
  return {
    label: metricLabels[direction],
    tone:
      (directional || lowerIsBetter) && direction !== "flat"
        ? direction === (lowerIsBetter ? "down" : "up")
          ? "positive"
          : "negative"
        : "neutral",
    note: `前 5 → 近 5 中位数：${a.toPrecision(4)} → ${b.toPrecision(4)}`,
  };
}

export function delayTrend(
  samples: { update: number; ms: number }[],
  points: Point[],
): Verdict {
  if (samples.length < 2)
    return {
      label: "待可比评估",
      note: points.length
        ? "需要同一评估协议下两个不同训练 Update 的结果。"
        : "独立评估完成后显示时延点。",
      tone: "neutral",
    };
  const [a, b] = samples.slice(-2);
  const delta = b.ms - a.ms;
  // 显示阈值仅过滤小幅波动，两个点的比较不构成显著性检验。
  const flat =
    Math.abs(delta) <= 0.01 * Math.max(Math.abs(a.ms), Math.abs(b.ms));
  return {
    label: flat ? "时延变化较小" : delta < 0 ? "评估时延改善" : "评估时延走弱",
    tone: flat ? "neutral" : delta < 0 ? "positive" : "negative",
    note: `Update ${a.update} → ${b.update}：${a.ms.toPrecision(4)} → ${b.ms.toPrecision(4)} ms`,
  };
}
