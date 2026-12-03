import { useEffect, useState } from "react";
import { apiBase } from "./Target";

type Job = {
  pid: number;
  name: string;
  method: string;
  workers: string;
  device: string;
  total_updates: number | null;
  output: string;
  metrics: Record<string, number>;
  reward_history: (number | null)[];
};

/** 脚本训练没有 Studio 的生命周期回调，面板只展示训练进程实际写出的指标。 */
export function ExternalRuns() {
  const [jobs, setJobs] = useState<Job[]>([]),
    [error, setError] = useState("");
  useEffect(() => {
    let live = true,
      timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const r = await fetch(apiBase + "runs/external/active", {
          cache: "no-store",
        });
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
  }, []);
  return (
    <>
      {error && <p role="alert">{error}</p>}
      {jobs.map((j) => {
        const m = j.metrics;
        return (
          <section key={j.pid}>
            <h2>{j.name} · 脚本训练（只读监控）</h2>
            <p>
              {j.method} · {j.device} · {j.workers} Workers · PID {j.pid}
            </p>
            {j.total_updates && (
              <progress value={m.update ?? 0} max={j.total_updates} />
            )}
            <p>
              Update {m.update ?? "等待首轮"} / {j.total_updates ?? "—"} ·
              环境步 {m.steps?.toLocaleString() ?? "—"}
            </p>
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
            <small>服务器输出目录</small>
            <pre>{j.output}</pre>
          </section>
        );
      })}
    </>
  );
}
