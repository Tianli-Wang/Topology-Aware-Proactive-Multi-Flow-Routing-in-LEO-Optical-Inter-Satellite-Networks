import { useEffect, useState } from "react";
import { apiBase } from "./Target";
import { MetricGrid } from "./MetricGrid";
import { StatusBadge } from "./components/StudioUI";

export type ExternalJob = {
  pid: number | null;
  name: string;
  method: string;
  workers: string;
  device: string;
  total_updates: number | null;
  output: string;
  metrics: Record<string, number>;
  reward_history: (number | null)[];
  history?: Record<string, number>[];
  evaluations?: [number, number][];
  kind?: "command" | "eval";
  status?: "RUNNING" | "COMPLETED" | "FAILED";
  completed?: number;
  total?: number | null;
  error?: string;
  training_output?: string;
};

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
        const hasTrainingMetrics = Boolean(
          j.history?.length || j.total_updates || Object.keys(m).length,
        );
        // 独立评估或尚无训练指标的脚本任务按简洁状态卡展示；已关联训练曲线的任务渲染完整监控图。
        if (j.kind && !hasTrainingMetrics) {
          return (
            <section key={j.output} className="external-card">
              <div className="section-head">
                <div>
                  <h2>{j.name}</h2>
                  <small>{j.kind === "eval" ? "脚本评估" : "脚本仿真"}</small>
                </div>
                <StatusBadge status={j.status ?? "RUNNING"} />
              </div>
              {j.total ? (
                <>
                  <progress value={j.completed ?? 0} max={j.total} />
                  <p className="muted-note">轨迹 {j.completed ?? 0} / {j.total}</p>
                </>
              ) : null}
              {j.error && <p role="alert">{j.error}</p>}
              <details className="path-details">
                <summary>服务器输出目录</summary>
                <pre>{j.output}</pre>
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
                  {j.method} · {j.device} · {j.workers} Workers ·{" "}
                  {j.pid ? `PID ${j.pid}` : "最近已完成"}
                </small>
              </div>
              <StatusBadge status={j.status ?? (j.pid ? "RUNNING" : "COMPLETED")} />
            </div>
            {j.total_updates && (
              <progress value={m.update ?? 0} max={j.total_updates} />
            )}
            <p className="muted-note">
              Update {m.update ?? "等待首轮"} / {j.total_updates ?? "—"} · 环境步{" "}
              {m.steps?.toLocaleString() ?? "—"}
            </p>
            {monitor ? (
              <MetricGrid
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
            {j.error && <p role="alert">{j.error}</p>}
            <details className="path-details">
              <summary>服务器输出目录</summary>
              <pre>{j.output}</pre>
            </details>
          </section>
        );
      })}
    </div>
  );
}
