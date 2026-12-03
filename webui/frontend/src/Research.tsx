import { apiBase } from "./Target";
import React, { useEffect, useState } from "react";
import { EvaluationSummary } from "./EvaluationSummary";
type Props = {
  page: string;
  run: any;
  api: (path: string, body?: unknown) => Promise<any>;
};
export function Research({ page, run, api }: Props) {
  const [points, save] = useState<string[]>([]),
    [point, choose] = useState(""),
    [jobs, list] = useState<any[]>([]),
    [seeds, setSeeds] = useState("7"),
    [scale, setScale] = useState(""),
    [templates, setTemplates] = useState<string[]>([]),
    [template, setTemplate] = useState(""),
    [steps, setSteps] = useState(20),
    [message, notify] = useState(""),
    [busy, wait] = useState(false);
  useEffect(() => {
    let live = true;
    choose("");
    save([]);
    notify("");
    api("config/templates")
      .then((t) => {
        if (live) setTemplates(Object.keys(t));
      })
      .catch((e) => notify(String(e)));
    if (run)
      api("runs/" + run.id + "/checkpoints")
        .then((v) => {
          if (live) {
            const names = v
              .map((p: any) => p.name)
              .filter((n: string) => n.startsWith("update-"));
            save(names);
            choose(names.at(-1) || "");
          }
        })
        .catch((e) => notify(String(e)));
    async function refresh() {
      try {
        const rows = await api("evaluations");
        if (live) list(rows);
      } catch (e) {
        if (live) notify(String(e));
      }
    }
    refresh();
    const t = setInterval(refresh, 2500);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, [run?.id, page]);
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    wait(true);
    try {
      const values = seeds.split(",").map((n) => Number(n.trim()));
      if (!values.every(Number.isSafeInteger) || !seeds.trim())
        throw Error("Seed 须为整数");
      if (page === "Ablation Study") {
        // 各变体共享同一配置与种子，仅改变被考察的开关；通过单槽队列串行训练。
        for (const seed of values)
          for (const [name, share, port, look] of [
            ["Full", false, false, true],
            ["Without Share", true, false, true],
            ["Without Port", false, true, true],
            ["Without Lookahead", false, false, false],
          ]) {
            const config = {
              ...run.config,
              parent_run: null,
              parent_checkpoint: null,
              experiment_name: run.name + " · " + name + " · " + seed,
              training: {
                ...run.config.training,
                arch: "r3_hetero",
                seed,
                ablate_share: share,
                ablate_port: port,
                use_lookahead: look,
              },
            };
            const row = await api("runs", config);
            await api("runs/" + row.id + "/start", {});
          }
        notify("消融实验已加入训练队列");
      } else {
        const job = await api("evaluations", {
          run_id: run.id,
          checkpoint: point,
          seeds: values,
          steps,
          traffic_scale: scale ? Number(scale) : null,
          baseline: page === "Baseline Comparison",
          template: template || null,
        });
        notify("已提交评估 " + job.id);
      }
    } catch (e) {
      notify(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <section>
        <h2>{run?.name || "请先选择实验"}</h2>
        {run && (
          <form onSubmit={submit}>
            <div className="tools">
              <label>
                Seeds{" "}
                <input
                  value={seeds}
                  onChange={(e) => setSeeds(e.target.value)}
                />
              </label>
              {page !== "Ablation Study" && (
                <>
                  <select
                    value={point}
                    onChange={(e) => choose(e.target.value)}
                  >
                    {points.map((n) => (
                      <option key={n}>{n}</option>
                    ))}
                  </select>
                  <select
                    value={template}
                    onChange={(e) => setTemplate(e.target.value)}
                  >
                    <option value="">使用本实验场景</option>
                    {templates.map((n) => (
                      <option key={n}>{n}</option>
                    ))}
                  </select>
                  <label>
                    评估步数{" "}
                    <input
                      type="number"
                      min="1"
                      value={steps}
                      onChange={(e) => setSteps(+e.target.value)}
                    />
                  </label>
                  <label>
                    Traffic scale{" "}
                    <input
                      type="number"
                      step="any"
                      placeholder="沿用场景"
                      value={scale}
                      onChange={(e) => setScale(e.target.value)}
                    />
                  </label>
                </>
              )}
              <button
                className="primary"
                disabled={busy || (!point && page !== "Ablation Study")}
              >
                {page === "Ablation Study"
                  ? "启动四组消融训练"
                  : page === "Baseline Comparison"
                    ? "与 BTRDR-Rand 配对评估"
                    : "启动独立评估"}
              </button>
            </div>
          </form>
        )}
        <p>{message}</p>
      </section>
      {page !== "Ablation Study" &&
        jobs
          .filter((j) => j.run_id === run?.id)
          .map((j) => (
            <section key={j.id}>
              <h2>
                {j.status} · {j.id.slice(0, 8)}
              </h2>
              {j.error && <pre>{j.error}</pre>}
              {j.summary && <EvaluationSummary rows={j.summary} />}
              {j.status === "COMPLETED" && (
                <div className="tools">
                  {[
                    "main_perf_report.json",
                    "main_perf_runs.csv",
                    "main_perf_summary.csv",
                  ].map((n) => (
                    <a
                      key={n}
                      href={
                        apiBase + "evaluations/" + run.id + "/" + j.id + "/" + n
                      }
                      download
                    >
                      {n}
                    </a>
                  ))}
                </div>
              )}
            </section>
          ))}
    </>
  );
}
