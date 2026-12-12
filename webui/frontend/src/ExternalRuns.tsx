import { useEffect, useState } from "react";
import { apiBase } from "./Target";
import { MetricGrid } from "./MetricGrid";
import { StatusBadge } from "./components/StudioUI";

export type AnalysisSummaryRow = {
  category: string;
  pop_count?: number;
  freq_pct?: number;
  n?: number;
  pct_best30_gt_thr?: number;
  pct_persistent?: number;
  pct_reversal_among_pos30?: number;
  mean_best_d30?: number;
  mean_best_d60?: number;
  p50_best_d60?: number;
  p90_best_d60?: number;
  max_best_d60?: number;
  v3_dev_pct?: number;
  v3_dev_win_pct?: number;
  v3_dev_lose_pct?: number;
  v3_mean_d60?: number;
};

export type AnalysisSummary = {
  total_decisions?: number;
  num_replayed_states?: number;
  wall_seconds?: number;
  max_self_crn_err?: number;
  rows?: AnalysisSummaryRow[];
  bucket_counts?: Record<string, number>;
};

export type ExternalJob = {
  pid: number | null;
  name: string;
  method: string;
  workers: string | number | null;
  device: string;
  total_updates: number | null;
  output: string;
  metrics: Record<string, number>;
  reward_history: (number | null)[];
  history?: Record<string, number>[];
  evaluations?: [number, number][];
  kind?: "command" | "eval";
  status?: "RUNNING" | "QUEUED" | "COMPLETED" | "FAILED" | "STOPPED";
  completed?: number;
  total?: number | null;
  error?: string;
  training_output?: string;
  eval_summary?: Record<string, string | number | null>[];
  started?: number;
  finished?: number;
  elapsed_seconds?: number;
  queued_seconds?: number;
  execution_started?: number;
  live_children?: number;
  rss_mb?: number;
  script?: string;
  last_message?: string;
  log_tail?: string;
  is_training?: boolean;
  analysis_summary?: AnalysisSummary;
  summary_markdown?: string;
};

/** 兼容 asus-server 尚未更新的任务：不能把等待前置任务的包装进程当作仿真。 */
export function externalJobStatus(job: ExternalJob) {
  const status = job.status ?? (job.pid ? "RUNNING" : "COMPLETED");
  if (status === "RUNNING" && !job.execution_started && job.last_message?.startsWith("排队等待前置任务 ")) {
    return "QUEUED";
  }
  return status;
}

export function isJobRunning(job: ExternalJob): boolean {
  return externalJobStatus(job) === "RUNNING";
}

/** 判断外部任务是否为带有训练曲线或训练配置的 RL 训练任务。 */
export function isTrainingExternalJob(job: ExternalJob): boolean {
  if (!job.kind) return true;
  if (job.kind === "eval") return false;
  return Boolean(
    job.is_training ||
      job.history?.length ||
      job.total_updates ||
      Object.keys(job.metrics || {}).length,
  );
}

/** 将秒数格式化为易读的运行耗时（如 8m 07s 或 1h 02m 15s）。 */
export function formatElapsed(seconds?: number): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(s).padStart(2, "0")}s`;
  if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${s}s`;
}

/** 定时轮询外部命令行启动的 Phase 3 训练任务，供 Dashboard 与 Monitor 共享使用。 */
export function useExternalJobs(includeRecent: boolean) {
  const [jobs, setJobs] = useState<ExternalJob[]>([]),
    [error, setError] = useState("");

  useEffect(() => {
    let live = true,
      timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const r = await fetch(
          apiBase +
            "runs/external/active" +
            (includeRecent ? "?include_recent=true" : ""),
          { cache: "no-store" },
        );
        if (!r.ok) throw Error("外部任务监控暂不可用");
        const rows = await r.json();
        if (live) {
          setJobs(rows);
          setError("");
        }
      } catch (e) {
        if (live) setError(String(e));
      } finally {
        if (live) timer = setTimeout(refresh, 5000);
      }
    }
    refresh();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [includeRecent]);

  return { jobs, error };
}

/** 脚本训练没有 Studio 的生命周期回调，面板只展示训练进程实际写出的指标。 */
export function ExternalRuns({
  monitor = false,
  jobs,
  error,
}: {
  monitor?: boolean;
  jobs: ExternalJob[];
  error?: string;
}) {
  if (!jobs.length && !error) return null;

  return (
    <div className="external-runs-wrap">
      {error && <p role="alert">{error}</p>}
      {jobs.map((j) => {
        const m = j.metrics || {};
        const status = externalJobStatus(j);
        const elapsed = status === "QUEUED" ? (j.queued_seconds ?? j.elapsed_seconds) : j.elapsed_seconds;
        const elapsedLabel = status === "QUEUED" ? "等待时长" : "执行耗时";
        const hasTrainingMetrics = Boolean(
          j.history?.length || j.total_updates || Object.keys(m).length,
        );
        // 独立评估或尚无训练指标的脚本任务按状态/遥测/分析结果卡展示；已关联训练曲线的任务渲染完整监控图。
        if (j.kind && !hasTrainingMetrics) {
          const metaParts = [
            j.kind === "eval" ? "脚本评估" : "脚本仿真",
            j.script,
            j.workers ? `${j.workers} Workers` : null,
            j.pid && status === "RUNNING" ? `PID ${j.pid}` : null,
            elapsed !== undefined ? `${elapsedLabel} ${formatElapsed(elapsed)}` : null,
          ].filter(Boolean);
          const analysisRows = j.analysis_summary?.rows ?? [];
          const fmtNum = (v: unknown, digits = 2) =>
            typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
          return (
            <section key={j.output} className="external-card">
              <div className="section-head">
                <div>
                  <h2>{j.name}</h2>
                  <small>{metaParts.join(" · ")}</small>
                </div>
                <StatusBadge status={status} />
              </div>

              <div className="cards" style={{ marginTop: 10 }}>
                <div>
                  <small>工作进程</small>
                  <strong>
                    {j.workers ?? "—"}
                    {j.live_children !== undefined ? `（活跃 ${j.live_children}）` : ""}
                  </strong>
                </div>
                <div>
                  <small>{elapsedLabel}</small>
                  <strong>{formatElapsed(elapsed)}</strong>
                </div>
                {j.rss_mb !== undefined ? (
                  <div>
                    <small>总内存占用</small>
                    <strong>
                      {j.rss_mb >= 1024
                        ? `${(j.rss_mb / 1024).toFixed(2)} GiB`
                        : `${j.rss_mb.toFixed(0)} MiB`}
                    </strong>
                  </div>
                ) : (
                  <div>
                    <small>任务进度</small>
                    <strong>
                      {j.total ? `${j.completed ?? 0} / ${j.total}` : status}
                    </strong>
                  </div>
                )}
                {j.analysis_summary?.total_decisions !== undefined && (
                  <div>
                    <small>总决策样本</small>
                    <strong>{j.analysis_summary.total_decisions.toLocaleString()}</strong>
                  </div>
                )}
                {j.analysis_summary?.num_replayed_states !== undefined && (
                  <div>
                    <small>反事实回放状态</small>
                    <strong>{j.analysis_summary.num_replayed_states.toLocaleString()}</strong>
                  </div>
                )}
                {j.analysis_summary?.max_self_crn_err !== undefined && (
                  <div>
                    <small>CRN 自洽误差</small>
                    <strong>{j.analysis_summary.max_self_crn_err.toExponential(1)}</strong>
                  </div>
                )}
              </div>

              {j.total ? (
                <>
                  <progress value={j.completed ?? 0} max={j.total} />
                  <p className="muted-note">
                    {j.kind === "eval" ? "轨迹" : "分片 / 进度"} {j.completed ?? 0} / {j.total}
                  </p>
                </>
              ) : null}

              {j.last_message && <p className="muted-note">{j.last_message}</p>}

              {j.eval_summary && j.eval_summary.length > 0 ? (() => {
                const costs = j.eval_summary
                  .map((r) => Number(r.cost_per_physical_second_mean))
                  .filter((v) => Number.isFinite(v));
                const bestCost = costs.length ? Math.min(...costs) : null;
                const maxCost = costs.length ? Math.max(...costs) : null;
                return (
                  <div className="table-scroll" style={{ marginTop: 12 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>方法</th>
                          <th>cost/s</th>
                          <th>相对对比</th>
                          <th>waiting (s)</th>
                          <th>interruption (s)</th>
                          <th>switches</th>
                          <th>compute_delay (s)</th>
                          <th>完成率</th>
                          <th>step_ms</th>
                          <th>n_seeds</th>
                        </tr>
                      </thead>
                      <tbody>
                        {j.eval_summary.map((row) => {
                          const method = String(row.method ?? "");
                          const cost = Number(row.cost_per_physical_second_mean);
                          const isBest =
                            bestCost !== null &&
                            Number.isFinite(cost) &&
                            Math.abs(cost - bestCost) < 1e-9;
                          const pct =
                            maxCost && Number.isFinite(cost) && maxCost > 0
                              ? Math.min(100, (cost / maxCost) * 100)
                              : 0;
                          const comp = row.completion_rate_mean;
                          return (
                            <tr
                              key={method}
                              style={
                                isBest
                                  ? { background: "rgba(34, 197, 94, 0.12)" }
                                  : undefined
                              }
                            >
                              <td>
                                <strong>{method}</strong>
                                {isBest ? " ★" : ""}
                              </td>
                              <td>
                                <strong>{fmtNum(row.cost_per_physical_second_mean, 3)}</strong>
                              </td>
                              <td style={{ minWidth: 110 }}>
                                <div
                                  style={{
                                    height: 8,
                                    borderRadius: 4,
                                    background: "rgba(148, 163, 184, 0.18)",
                                    overflow: "hidden",
                                  }}
                                >
                                  <div
                                    style={{
                                      width: `${pct.toFixed(1)}%`,
                                      height: "100%",
                                      background: isBest ? "#34d399" : "#65d7df",
                                    }}
                                  />
                                </div>
                              </td>
                              <td>{fmtNum(row.waiting_flow_seconds_mean, 1)}</td>
                              <td>{fmtNum(row.interruption_flow_seconds_mean, 1)}</td>
                              <td>{fmtNum(row.switches_mean, 1)}</td>
                              <td>{fmtNum(row.compute_delay_total_s_mean, 1)}</td>
                              <td>
                                {typeof comp === "number" && Number.isFinite(comp)
                                  ? `${(comp * 100).toFixed(2)}%`
                                  : "—"}
                              </td>
                              <td>{fmtNum(row.mean_step_wall_ms_mean, 1)}</td>
                              <td>{row.n_seeds ?? "—"}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                );
              })() : null}

              {analysisRows.length > 0 ? (
                <div className="table-scroll" style={{ marginTop: 12 }}>
                  <table>
                    <thead>
                      <tr>
                        <th>状态类别</th>
                        <th>频率</th>
                        <th>样本 N</th>
                        <th>30s &gt; 0.1</th>
                        <th>60s 持续</th>
                        <th>反转率</th>
                        <th>Mean ΔC60</th>
                        <th>P50 ΔC60</th>
                        <th>P90 ΔC60</th>
                        <th>v3 偏离率</th>
                        <th>v3 胜 / 败</th>
                        <th>v3 均 ΔC60</th>
                      </tr>
                    </thead>
                    <tbody>
                      {analysisRows.map((row) => (
                        <tr key={row.category}>
                          <td>
                            <strong>{row.category}</strong>
                          </td>
                          <td>{fmtNum(row.freq_pct, 2)}%</td>
                          <td>{row.n ?? "—"}</td>
                          <td>{fmtNum(row.pct_best30_gt_thr, 1)}%</td>
                          <td>{fmtNum(row.pct_persistent, 1)}%</td>
                          <td>{fmtNum(row.pct_reversal_among_pos30, 1)}%</td>
                          <td>{fmtNum(row.mean_best_d60, 2)}</td>
                          <td>{fmtNum(row.p50_best_d60, 2)}</td>
                          <td>{fmtNum(row.p90_best_d60, 2)}</td>
                          <td>{fmtNum(row.v3_dev_pct, 1)}%</td>
                          <td>
                            {fmtNum(row.v3_dev_win_pct, 1)}% / {fmtNum(row.v3_dev_lose_pct, 1)}%
                          </td>
                          <td>{fmtNum(row.v3_mean_d60, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : j.summary_markdown ? (
                <pre className="terminal-log" style={{ marginTop: 12 }}>
                  {j.summary_markdown}
                </pre>
              ) : null}

              {j.log_tail && (
                <details className="path-details" open={monitor} style={{ marginTop: 12 }}>
                  <summary>最新输出日志</summary>
                  <pre className="terminal-log">{j.log_tail}</pre>
                </details>
              )}

              {j.error && <p role="alert">{j.error}</p>}
              <details className="path-details">
                <summary>服务器输出目录</summary>
                <pre>
                  {j.output}
                  {j.training_output && j.training_output !== j.output
                    ? `\n数据输出目录: ${j.training_output}`
                    : ""}
                </pre>
              </details>
            </section>
          );
        }
        return (
          <section key={j.output} className="external-card">
            <div className="section-head">
              <div>
                <h2>{j.name} · 脚本训练（只读监控）</h2>
                <small>
                  {j.method} · {j.device || "—"} · {j.workers ?? "—"} Workers ·{" "}
                  {j.pid && status === "RUNNING" ? `PID ${j.pid}` : null}
                  {elapsed !== undefined
                    ? ` · ${elapsedLabel} ${formatElapsed(elapsed)}`
                    : ""}
                </small>
              </div>
              <StatusBadge status={status} />
            </div>
            {j.total_updates && (
              <progress value={m.update ?? 0} max={j.total_updates} />
            )}
            <p className="muted-note">
              Update {m.update ?? "等待首轮"} / {j.total_updates ?? "—"} · 环境步{" "}
              {m.steps?.toLocaleString() ?? "—"}
              {j.rss_mb !== undefined
                ? ` · 内存 ${j.rss_mb >= 1024 ? `${(j.rss_mb / 1024).toFixed(2)} GiB` : `${j.rss_mb.toFixed(0)} MiB`}`
                : ""}
            </p>
            {monitor ? (
              <MetricGrid
                key={j.output}
                rows={j.history ?? []}
                evaluations={j.evaluations ?? []}
              />
            ) : (
              <div className="cards">
                {[
                  "mean_reward",
                  "actor_loss",
                  "value_loss",
                  "approx_kl",
                  "total_invalid",
                  "rollout_collect_s",
                  "ppo_update_s",
                ].map((k) => (
                  <div key={k}>
                    <small>{k}</small>
                    <strong>
                      {m[k]?.toLocaleString(undefined, {
                        maximumFractionDigits: 5,
                      }) ?? "—"}
                    </strong>
                  </div>
                ))}
              </div>
            )}
            {j.log_tail && monitor && (
              <details className="path-details" style={{ marginTop: 12 }}>
                <summary>最新输出日志</summary>
                <pre className="terminal-log">{j.log_tail}</pre>
              </details>
            )}
            {j.error && <p role="alert">{j.error}</p>}
            <details className="path-details">
              <summary>服务器输出目录</summary>
              <pre>
                {j.output}
                {j.training_output && j.training_output !== j.output
                  ? `\n数据输出目录: ${j.training_output}`
                  : ""}
              </pre>
            </details>
          </section>
        );
      })}
    </div>
  );
}
