import { apiBase } from "./Target";

/** 通用键值字典类型 */
export type Dict = Record<string, any>;

/** 统一封装后端 HTTP 请求，自动解析 FastAPI 错误并返回可读中文信息。 */
export async function api(
  path: string,
  body?: unknown,
  method?: "GET" | "POST" | "DELETE",
) {
  const actualMethod = method ?? (body === undefined ? "GET" : "POST");
  const init: RequestInit = {
    method: actualMethod,
    cache: "no-store",
  };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  const r = await fetch(apiBase + path, init);
  if (!r.ok) {
    const raw = await r.text();
    let msg = raw;
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed?.detail === "string") {
        msg = parsed.detail;
      } else if (Array.isArray(parsed?.detail)) {
        msg = parsed.detail
          .map((item: any) => {
            const loc = Array.isArray(item.loc)
              ? item.loc.filter((x: any) => x !== "body").join(".")
              : "";
            return loc ? `${loc}: ${item.msg}` : item.msg;
          })
          .join("；");
      }
    } catch {
      // 保持原始响应文本作为回退
    }
    throw Error(msg || `HTTP ${r.status}`);
  }
  return r.json();
}

/** 触发浏览器下载指定文本内容为本地文件。 */
export function download(name: string, value: string, mime = "text/plain;charset=utf-8") {
  const u = URL.createObjectURL(new Blob([value], { type: mime }));
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}

/** 将数值或空值格式化为适合面板显示的字符串。 */
export function formatNumber(v: unknown, digits = 5): string {
  return typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString(undefined, { maximumFractionDigits: digits })
    : "N/A";
}

/** 将秒数转换为人类可读的时长格式（如 1h 05m 12s / 3m 20s / 42s）。 */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "N/A";
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const remS = s % 60;
  if (m < 60) return `${m}m ${String(remS).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return `${h}h ${String(remM).padStart(2, "0")}m ${String(remS).padStart(2, "0")}s`;
}

/** 将 Unix 秒级时间戳格式化为本地日期时间字符串。 */
export function formatDateTime(ts: number | null | undefined): string {
  if (!ts || !Number.isFinite(ts)) return "—";
  return new Date(ts * 1000).toLocaleString();
}

/** 将字节数格式化为 MiB/GiB/KiB 可读大小。 */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(2) + " GiB";
  if (bytes >= 1024 ** 2) return (bytes / 1024 ** 2).toFixed(2) + " MiB";
  if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KiB";
  return `${bytes} B`;
}

export type StatusTone = "running" | "queued" | "paused" | "success" | "danger" | "neutral";

/** 任务状态语义映射，保留原始状态码以便排障与自动化验收匹配。 */
export const STATUS_META: Record<
  string,
  { zh: string; tone: StatusTone; pulse?: boolean }
> = {
  QUEUED: { zh: "等待执行", tone: "queued" },
  STARTING: { zh: "启动中", tone: "running", pulse: true },
  RUNNING: { zh: "正在执行", tone: "running", pulse: true },
  PAUSING: { zh: "暂停中", tone: "paused", pulse: true },
  PAUSED: { zh: "已暂停", tone: "paused" },
  STOPPING: { zh: "停止中", tone: "paused", pulse: true },
  FINALIZING: { zh: "收尾落盘", tone: "running", pulse: true },
  COMPLETED: { zh: "已完成", tone: "success" },
  STOPPED: { zh: "已停止", tone: "neutral" },
  FAILED: { zh: "执行失败", tone: "danger" },
};

/** 原生下拉选项不支持徽章，用彩色圆点与中英文状态保证展开和折叠时都可辨认。 */
export function statusOptionLabel(status: string): string {
  const dotByTone: Record<StatusTone, string> = {
    running: "🟢",
    queued: "🟡",
    paused: "🟡",
    success: "🔵",
    danger: "🔴",
    neutral: "⚪",
  };
  const meta = STATUS_META[status];
  return meta ? `${dotByTone[meta.tone]} ${status} ${meta.zh}` : status;
}
/** 运行中相关活跃状态集合 */
export const ACTIVE_STATUSES = new Set([
  "STARTING",
  "RUNNING",
  "PAUSING",
  "PAUSED",
  "STOPPING",
  "FINALIZING",
]);

/** 终态集合 */
export const TERMINAL_STATUSES = new Set(["STOPPED", "FAILED", "COMPLETED"]);

/** 训练实时阶段事件中文说明 */
export const EVENT_LABELS: Record<string, string> = {
  run_started: "进程初始化 / BTRDR 与 BC 预热",
  rollout_started: "正在并行采集 Rollout 轨迹",
  rollout_completed: "Rollout 采集完成，准备构建批次",
  ppo_started: "正在执行 PPO 优化更新",
  epoch_completed: "完成一个 PPO Epoch",
  update_completed: "完成一轮 Update 与边界检查",
  checkpoint_saved: "已保存模型检查点",
  run_paused: "已在安全边界暂停",
  run_resumed: "已恢复训练执行",
  run_completed: "全部训练轮次已完成",
  run_stopped: "任务已按请求安全停止",
  run_failed: "训练进程异常终止",
};

export type MetricCategory = "core" | "policy" | "flow" | "timing";

export const METRIC_CATEGORIES: { key: "all" | MetricCategory; label: string }[] = [
  { key: "all", label: "全部指标" },
  { key: "core", label: "核心回报与误差" },
  { key: "policy", label: "策略梯度与饱和" },
  { key: "flow", label: "流动作与候选路径" },
  { key: "timing", label: "耗时与吞吐性能" },
];

/** 指标中文名称、分类与说明词典 */
export const METRIC_META: Record<
  string,
  { label: string; category: MetricCategory; desc?: string }
> = {
  mean_reward: {
    label: "每决策事件平均训练回报",
    category: "core",
    desc: "每轮所有采样事件步（含训练期切换塑形惩罚）的算术平均回报；受事件步长 Δt 影响",
  },
  raw_cost_per_physical_s: {
    label: "原始成本 / 物理秒",
    category: "core",
    desc: "全批总原始物理成本（waiting + interruption + latency）÷ 总物理秒数，不含训练塑形与步长漂移",
  },
  waiting_per_physical_s: {
    label: "等待成本 / 物理秒",
    category: "core",
    desc: "全批初次等待流秒权重成本 ÷ 总物理秒数",
  },
  interruption_per_physical_s: {
    label: "中断成本 / 物理秒",
    category: "core",
    desc: "全批在服中断流秒权重成本 ÷ 总物理秒数",
  },
  non_exempt_switch_penalty_per_physical_s: {
    label: "非豁免切换惩罚 / 物理秒",
    category: "core",
    desc: "全批非豁免切换训练惩罚 ÷ 总物理秒数",
  },
  explained_variance: { label: "解释方差", category: "core", desc: "Critic 对回报方差的解释度" },
  value_loss: { label: "价值损失", category: "core", desc: "Critic 价值拟合均方误差" },
  actor_loss: { label: "策略损失", category: "core", desc: "PPO Actor 裁剪目标损失" },
  loss: { label: "总损失", category: "core", desc: "Actor 与 Critic 综合损失" },
  bootstrap_value: { label: "末步估计价值", category: "core" },
  entropy: { label: "策略熵", category: "policy", desc: "动作分布随机性程度" },
  approx_kl: { label: "近似 KL 散度", category: "policy", desc: "新旧策略分布偏移幅度" },
  clip_fraction: { label: "裁剪比例", category: "policy", desc: "触发 PPO 比率裁剪的样本比例" },
  actor_tanh_sat_ratio: { label: "Tanh 饱和比例", category: "policy" },
  actor_tanh_mean_abs_u: { label: "Tanh 均值 |u|", category: "policy" },
  joint_log_ratio_abs_mean: { label: "联合对数比率均值", category: "policy" },
  gradient_norm: { label: "总梯度范数", category: "policy" },
  actor_gradient_norm: { label: "Actor 梯度范数", category: "policy" },
  critic_gradient_norm: { label: "Critic 梯度范数", category: "policy" },
  parameter_l2_change: { label: "参数 L2 变化", category: "policy" },
  actor_parameter_l2_change: { label: "Actor 参数 L2 变化", category: "policy" },
  total_invalid: { label: "无效动作次数", category: "flow" },
  mean_k_flows: { label: "平均并发流数", category: "flow" },
  mean_candidates_per_flow: { label: "单流平均候选数", category: "flow" },
  mean_distinct_node_sequences: { label: "不同路径序列数", category: "flow" },
  only_keep_ratio: { label: "仅保持动作比例", category: "flow" },
  only_keep_or_cancel_ratio: { label: "保持或取消比例", category: "flow" },
  masked_candidate_ratio: { label: "被掩码候选比例", category: "flow" },
  batch_total_events: { label: "本批总决策事件数", category: "timing", desc: "所有 worker 本轮采集的事件步总和" },
  batch_total_physical_s: { label: "本批总物理秒数 (s)", category: "timing", desc: "所有 worker 本轮累计推进的物理秒数总和" },
  mean_event_dt_s: { label: "平均事件步长 Δt (s)", category: "timing", desc: "batch_total_physical_s ÷ batch_total_events" },
  rollout_collect_s: { label: "Rollout 耗时 (s)", category: "timing" },
  ppo_update_s: { label: "PPO 更新耗时 (s)", category: "timing" },
  mean_candidate_gen_ms: { label: "候选生成均值 (ms)", category: "timing" },
  mean_round_decode_ms: { label: "单步解码均值 (ms)", category: "timing" },
  peak_vram_mb: { label: "峰值显存 (MiB)", category: "timing" },
  environment_steps_per_second: { label: "采样吞吐 (steps/s)", category: "timing" },
};

/** 主图表下拉默认顺序列表 */
export const METRIC_KEYS = [
  "mean_reward",
  "actor_loss",
  "value_loss",
  "explained_variance",
  "approx_kl",
  "clip_fraction",
  "entropy",
  "actor_tanh_sat_ratio",
  "total_invalid",
  "loss",
  "bootstrap_value",
  "gradient_norm",
  "actor_gradient_norm",
  "critic_gradient_norm",
  "parameter_l2_change",
  "actor_parameter_l2_change",
  "joint_log_ratio_abs_mean",
  "actor_tanh_mean_abs_u",
  "mean_k_flows",
  "mean_candidates_per_flow",
  "mean_distinct_node_sequences",
  "only_keep_ratio",
  "only_keep_or_cancel_ratio",
  "masked_candidate_ratio",
  "rollout_collect_s",
  "ppo_update_s",
  "mean_candidate_gen_ms",
  "mean_round_decode_ms",
  "peak_vram_mb",
  "environment_steps_per_second",
];

/** 新建实验字段中文提示词典 */
export const FIELD_META: Record<string, { zh: string; hint?: string }> = {
  experiment_name: { zh: "实验名称", hint: "用于列表检索与结果目录识别" },
  description: { zh: "实验备注", hint: "记录本次调参假设或对照目的" },
  checkpoint_interval: { zh: "检查点间隔", hint: "每隔多少 Update 保存一次编号模型" },
  eval_interval: { zh: "自动评估间隔", hint: "0 表示关闭；正数将按间隔排队 CPU 短窗评估" },
  log_interval: { zh: "日志输出间隔", hint: "每隔多少 Update 打印一次控制台摘要" },
  gpu_devices: { zh: "GPU 编号列表", hint: "如 0 或 0,1；留空自动选择首个可用设备" },
  num_workers: { zh: "并行 Worker 数", hint: "多进程并行采集 Rollout 轨迹数量" },
  phase_stride_s: { zh: "Phase 步进时间 (s)", hint: "0 表示不启用跨环境起始相位错开" },
  updates: { zh: "总 Update 轮数", hint: "训练外循环总更新次数" },
  epochs: { zh: "PPO Epoch 数", hint: "每轮 Rollout 重复优化次数" },
  rollout_steps: { zh: "单 Worker 采样步数", hint: "每轮每个 Worker 收集的决策步数" },
  seed: { zh: "随机种子", hint: "影响网络初始化与采样序列" },
  torch_num_threads: { zh: "PyTorch 线程数", hint: "CPU 推理与优化器线程限制" },
  device: { zh: "计算设备", hint: "cpu / cuda / auto" },
  arch: { zh: "网络架构", hint: "r3_hetero（异构图）或 r2_attention" },
  ablate_share: { zh: "共享消息传递", hint: "勾选表示开启边共享聚合（GNN Share）" },
  ablate_port: { zh: "端口竞争建模", hint: "勾选表示开启终端端口竞争感知（GNN Port）" },
  compact_graph: { zh: "紧凑构图模式", hint: "auto 根据场景规模自动选择" },
  use_lookahead: { zh: "拓扑前瞻窗口", hint: "开启后注入未来可见链路演化特征" },
  btrdr_candidates: { zh: "BTRDR 候选集", hint: "启用 BTRDR 最短路候选生成" },
  num_minibatches: { zh: "Minibatch 切分数", hint: "每个 Epoch 内将轨迹切分的批数" },
  hidden_dim: { zh: "隐层维度", hint: "GNN 与策略/价值头特征宽度" },
  learning_rate: { zh: "Actor 学习率", hint: "策略网络 Adam 学习率" },
  critic_learning_rate: { zh: "Critic 学习率", hint: "留空与 Actor 学习率保持一致" },
  max_grad_norm: { zh: "梯度裁剪阈值", hint: "防止梯度爆炸的最大 L2 范数" },
  entropy_coefficient: { zh: "熵正则系数", hint: "控制探索随机性权重" },
  gae_lambda: { zh: "GAE λ", hint: "广义优势估计衰减因子" },
  clip_epsilon: { zh: "PPO 裁剪阈值 ε", hint: "限制策略比率偏离幅度" },
  clip_mode: { zh: "裁剪模式", hint: "per_flow 按流裁剪或 joint 联合裁剪" },
  normalize_advantage: { zh: "标准化优势函数", hint: "按批次均值方差归一化优势值" },
  discount_rate: { zh: "连续时间折现率 β", hint: "SMDP 指数折现因子" },
  order_mode: { zh: "流决策顺序", hint: "random / arrival / reverse" },
  order_seed: { zh: "排序随机种子", hint: "order_mode 为 random 时生效" },
  warmup_seconds: { zh: "BTRDR 环境预热 (s)", hint: "首轮采样前先由 BTRDR 填充网络拥塞状态" },
  bc_warmup_steps: { zh: "行为克隆步数", hint: "训练前收集 BTRDR 示教步数；0 表示跳过" },
  bc_epochs: { zh: "行为克隆 Epoch", hint: "Actor 预热拟合示教动作轮数" },
  bc_learning_rate: { zh: "行为克隆学习率", hint: "BC 阶段 Adam 学习率" },
  critic_warmup_updates: { zh: "Critic 预热轮数", hint: "前若干轮冻结 Actor 仅训练价值基线" },
  traffic_scale: { zh: "流量倍率", hint: "统一缩放 OD 对到达率（双流场景无此字段）" },
};
