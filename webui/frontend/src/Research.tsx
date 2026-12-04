import { apiBase } from "./Target";
import React, { useEffect, useState } from "react";
import { EvaluationSummary } from "./EvaluationSummary";
import { EmptyState, StatusBadge } from "./components/StudioUI";
import { formatDateTime } from "./studioApi";

type Props = {
  page: string;
  run: any;
  api: (path: string, body?: unknown) => Promise<any>;
  initialCheckpoint?: string;
};

export function Research({ page, run, api, initialCheckpoint }: Props) {
  const [points, save] = useState<string[]>([]),
    [point, choose] = useState(""),
    [jobs, list] = useState<any[]>([]),
    [seeds, setSeeds] = useState("7"),
    [scale, setScale] = useState(""),
    [templates, setTemplates] = useState<string[]>([]),
    [template, setTemplate] = useState(""),
    [steps, setSteps] = useState(20),
    [message, notify] = useState(""),
    [busy, wait] = useState(false),
    [openLogId, setOpenLogId] = useState(""),
    [evalLogs, setEvalLogs] = useState<Record<string, string>>({});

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

    if (run) {
      api("runs/" + run.id + "/checkpoints")
        .then((v) => {
          if (live) {
            const names = v
              .map((p: any) => p.name)
              .filter((n: string) => n.startsWith("update-"));
            save(names);
            if (initialCheckpoint && names.includes(initialCheckpoint)) {
              choose(initialCheckpoint);
            } else {
              choose(names.at(-1) || "");
            }
          }
        })
        .catch((e) => notify(String(e)));
    }

    async function refresh() {
      try {
        const query = run?.id
          ? "evaluations?run_id=" + encodeURIComponent(run.id)
          : "evaluations";
        const rows = await api(query);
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
  }, [run?.id, page, initialCheckpoint]);

  async function toggleLog(jobId: string) {
    if (openLogId === jobId) {
      setOpenLogId("");
      return;
    }
    setOpenLogId(jobId);
    if (!run?.id) return;
    try {
      const text = await api(`evaluations/${run.id}/${jobId}/log`);
      setEvalLogs((prev) => ({ ...prev, [jobId]: text || "暂无评估日志" }));
    } catch (e) {
      setEvalLogs((prev) => ({ ...prev, [jobId]: String(e) }));
    }
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    wait(true);
    notify("");
    try {
      const values = seeds.split(",").map((n) => Number(n.trim()));
      if (!values.every(Number.isSafeInteger) || !seeds.trim())
        throw Error("Seed 须为整数（多组请用英文逗号分隔）");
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
        notify("消融实验已加入训练队列（共 " + values.length * 4 + " 项）");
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
        notify("已提交评估任务 " + job.id.slice(0, 8));
      }
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e));
    } finally {
      wait(false);
    }
  }

  const runJobs = jobs.filter((j) => j.run_id === run?.id);

  return (
    <>
      <section>
        <div className="section-head">
          <div>
            <h2>{run?.name || "请先选择实验"}</h2>
            <small>
              {page === "Ablation Study"
                ? "基于当前实验参数生成 Full / Without Share / Without Port / Without Lookahead 四组 R3 训练"
                : page === "Baseline Comparison"
                  ? "使用同一到达序列指纹与 BTRDR-Rand 进行严格配对比较"
                  : "对已保存的编号模型执行独立 CPU 短/长窗评估"}
            </small>
          </div>
          {run && <StatusBadge status={run.status} />}
        </div>

        {!run ? (
          <EmptyState
            title="未选择实验"
            description="请在页面顶部下拉框中选定一个已有实验后再发起评估或消融。"
          />
        ) : (
          <>
            {page !== "Ablation Study" && points.length === 0 && (
              <p className="warn-banner">
                该实验当前尚无编号检查点（update-*.pt），请等待训练到达 checkpoint_interval 或先在监控页手动保存检查点。
              </p>
            )}
            <form onSubmit={submit}>
              <div className="tools">
                <label className="inline-field">
                  <span>Seeds（逗号分隔）</span>
                  <input
                    value={seeds}
                    onChange={(e) => setSeeds(e.target.value)}
                  />
                </label>
                {page !== "Ablation Study" && (
                  <>
                    <label className="inline-field">
                      <span>模型检查点</span>
                      <select
                        value={point}
                        onChange={(e) => choose(e.target.value)}
                      >
                        {!points.length && <option value="">无可用检查点</option>}
                        {points.map((n) => (
                          <option key={n}>{n}</option>
                        ))}
                      </select>
                    </label>
                    <label className="inline-field">
                      <span>评估场景模板</span>
                      <select
                        value={template}
                        onChange={(e) => setTemplate(e.target.value)}
                      >
                        <option value="">使用本实验场景</option>
                        {templates.map((n) => (
                          <option key={n}>{n}</option>
                        ))}
                      </select>
                    </label>
                    <label className="inline-field">
                      <span>评估步数</span>
                      <input
                        type="number"
                        min="1"
                        value={steps}
                        onChange={(e) => setSteps(Math.max(1, +e.target.value || 1))}
                      />
                    </label>
                    <label className="inline-field">
                      <span>Traffic scale</span>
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
          </>
        )}
        {message && <p className="muted-note">{message}</p>}
      </section>

      {page !== "Ablation Study" &&
        (runJobs.length ? (
          runJobs.map((j) => (
            <section key={j.id}>
              <div className="section-head">
                <div>
                  <h2>
                    {j.status} · {j.checkpoint || "模型评估"} · {j.id.slice(0, 8)}
                  </h2>
                  <div className="eval-meta-tags">
                    {j.automatic && <span className="pill-tag">自动评估</span>}
                    {j.baseline && <span className="pill-tag">含 BTRDR-Rand</span>}
                    {j.seeds && <span>Seeds: {j.seeds.join(", ")}</span>}
                    {j.steps && <span>Steps: {j.steps}</span>}
                    {j.scenario_kind && <span>场景: {j.scenario_kind}</span>}
                    {j.traffic_scale != null && (
                      <span>Scale: {j.traffic_scale}</span>
                    )}
                    {j.ended && <span>完成: {formatDateTime(j.ended)}</span>}
                  </div>
                </div>
                <StatusBadge status={j.status} />
              </div>
              {j.error && <pre className="error-box">{j.error}</pre>}
              {j.summary && <EvaluationSummary rows={j.summary} />}
              <div className="tools" style={{ marginTop: 12 }}>
                {j.has_log && (
                  <button
                    type="button"
                    className="btn-sm"
                    onClick={() => toggleLog(j.id)}
                  >
                    {openLogId === j.id ? "收起评估日志" : "查看评估日志"}
                  </button>
                )}
                {j.status === "COMPLETED" &&
                  [
                    "main_perf_report.json",
                    "main_perf_runs.csv",
                    "main_perf_summary.csv",
                  ].map((n) => (
                    <a
                      key={n}
                      className="download-pill"
                      href={
                        apiBase + "evaluations/" + run.id + "/" + j.id + "/" + n
                      }
                      download
                    >
                      下载 {n}
                    </a>
                  ))}
              </div>
              {openLogId === j.id && (
                <pre className="terminal-log" style={{ marginTop: 10 }}>
                  {evalLogs[j.id] || "加载中…"}
                </pre>
              )}
            </section>
          ))
        ) : run ? (
          <section>
            <EmptyState
              title="暂无评估记录"
              description="选择上方编号检查点并点击启动，评估任务将在独立 CPU 队列中执行。"
            />
          </section>
        ) : null)}
    </>
  );
}
