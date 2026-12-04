import { Target, apiBase, socketBase, remote } from "./Target";
import { ExternalRuns } from "./ExternalRuns";
import { MetricGrid } from "./MetricGrid";
import { ConfigSection } from "./ConfigSection";
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as echarts from "echarts";
import {
  Activity,
  Blocks,
  ChartLine,
  Cpu,
  Files,
  FlaskConical,
  LayoutDashboard,
  ScrollText,
  Settings,
  SquarePlus,
} from "lucide-react";
import { Research } from "./Research";
import { Resources, Diagnostics } from "./Resources";
import "./studio.css";
import { Button } from "./components/ui/button";

type Dict = Record<string, any>;
const pages = {
  Dashboard: LayoutDashboard,
  "New Experiment": SquarePlus,
  Experiments: FlaskConical,
  "Training Monitor": ChartLine,
  Evaluation: ChartLine,
  "Baseline Comparison": Blocks,
  "Ablation Study": FlaskConical,
  Checkpoints: Files,
  "System Resources": Cpu,
  Logs: ScrollText,
  Settings: Settings,
};
type Page = keyof typeof pages;
async function api(path: string, body?: unknown) {
  const r = await fetch(
    apiBase + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) throw Error(await r.text());
  return r.json();
}
function download(name: string, value: string) {
  const u = URL.createObjectURL(new Blob([value]));
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}
function format(v: any) {
  return typeof v === "number"
    ? v.toLocaleString(undefined, { maximumFractionDigits: 5 })
    : (v ?? "N/A");
}
const metrics =
  "mean_reward actor_loss value_loss explained_variance approx_kl clip_fraction entropy actor_tanh_sat_ratio total_invalid loss bootstrap_value gradient_norm actor_gradient_norm critic_gradient_norm parameter_l2_change actor_parameter_l2_change joint_log_ratio_abs_mean actor_tanh_mean_abs_u mean_k_flows mean_candidates_per_flow mean_distinct_node_sequences only_keep_ratio only_keep_or_cancel_ratio masked_candidate_ratio rollout_collect_s ppo_update_s mean_candidate_gen_ms mean_round_decode_ms peak_vram_mb environment_steps_per_second".split(
    " ",
  );
function Chart({
  rows,
  runs,
  current,
}: {
  rows: Dict[];
  runs: Dict[];
  current: string;
}) {
  const [comparison, setComparison] = useState(""),
    [other, setOther] = useState<Dict[]>([]);
  useEffect(() => {
    let active = true;
    setOther([]);
    if (comparison)
      api("runs/" + comparison + "/metrics")
        .then((v) => {
          if (active)
            setOther(v.filter((r: Dict) => r.event === "update_completed"));
        })
        .catch(() => {
          if (active) setComparison("");
        });
    return () => {
      active = false;
    };
  }, [comparison]);
  const ref = useRef<HTMLDivElement>(null),
    [metric, setMetric] = useState("mean_reward"),
    [axis, setAxis] = useState("update"),
    [smooth, setSmooth] = useState(false);
  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, "dark");
    // 缺失采样保留断点，移动平均仅统计窗口内真实的有限数值。
    const seriesData = (source: Dict[]) =>
      source.map((r, i) => {
        const v = source
          .slice(smooth ? Math.max(0, i - 4) : i, i + 1)
          .map((q) => q.metrics[metric])
          .filter(Number.isFinite);
        return [
          axis === "timestamp" ? r.timestamp * 1000 : r[axis],
          v.length ? v.reduce((a, b) => a + b, 0) / v.length : null,
        ];
      });
    chart.setOption({
      backgroundColor: "transparent",
      color: ["#58d6e2", "#f9b069"],
      tooltip: { trigger: "axis" },
      legend: {},
      grid: { left: 75, right: 25 },
      dataZoom: [{ type: "inside" }, { height: 16 }],
      toolbox: { feature: { saveAsImage: {} } },
      xAxis: { type: axis === "timestamp" ? "time" : "value" },
      yAxis: { type: "value", scale: true },
      series: [
        { name: metric, type: "line", data: seriesData(rows) },
        ...(comparison && comparison !== current
          ? [
              {
                name: comparison.slice(0, 8),
                type: "line",
                data: seriesData(other),
              },
            ]
          : []),
      ],
    });
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(ref.current);
    return () => {
      resize.disconnect();
      chart.dispose();
    };
  }, [rows, metric, axis, smooth, other, comparison, current]);
  return (
    <section>
      <h2>训练曲线</h2>
      <div className="tools">
        <select
          value={comparison}
          onChange={(e) => setComparison(e.target.value)}
        >
          <option value="">选择对比实验</option>
          {runs
            .filter((r) => r.id !== current)
            .map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} · {r.id.slice(0, 8)}
              </option>
            ))}
        </select>
        <button
          onClick={() =>
            download(
              "curve.csv",
              [
                "run_id,update,environment_steps,timestamp," + metric,
                ...[...rows, ...other].map((r) =>
                  [
                    r.run_id,
                    r.update,
                    r.environment_steps,
                    r.timestamp,
                    r.metrics[metric] ?? "",
                  ].join(","),
                ),
              ].join("\n"),
            )
          }
        >
          导出 CSV
        </button>
        <button
          onClick={() => {
            // 在离屏 SVG 渲染器中复用当前坐标轴与图例配置，保留矢量文字和线条。
            if (!ref.current) return;
            const original = echarts.getInstanceByDom(ref.current);
            if (!original) return;
            const vector = echarts.init(document.createElement("div"), "dark", {
              renderer: "svg",
              width: 1000,
              height: 420,
            });
            vector.setOption({ ...original.getOption(), animation: false });
            download("curve.svg", vector.renderToSVGString());
            vector.dispose();
          }}
        >
          导出 SVG
        </button>
        <select value={metric} onChange={(e) => setMetric(e.target.value)}>
          {Array.from(
            new Set([
              ...metrics,
              ...rows.flatMap((r) =>
                Object.keys(r.metrics).filter(
                  (k) => typeof r.metrics[k] === "number",
                ),
              ),
            ]),
          ).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <select value={axis} onChange={(e) => setAxis(e.target.value)}>
          {["update", "environment_steps", "timestamp"].map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <label>
          <input
            type="checkbox"
            checked={smooth}
            onChange={(e) => setSmooth(e.target.checked)}
          />{" "}
          5 轮均值
        </label>
        <button
          onClick={() =>
            download("metrics.json", JSON.stringify(rows, null, 2))
          }
        >
          导出 JSON
        </button>
      </div>
      {!rows.length && <p>等待首个 Update 完成</p>}
      <div ref={ref} style={{ height: 305 }} />
    </section>
  );
}
function Editor({ created }: { created: (id: string) => void }) {
  const [templates, setTemplates] = useState<Dict>({}),
    [templateKey, setTemplateKey] = useState(""),
    [spec, set] = useState<Dict>(),
    [err, error] = useState(""),
    [busy, setBusy] = useState(false);
  useEffect(() => {
    api("config/templates")
      .then((t) => {
        const all = {
          ...t,
          ...JSON.parse(localStorage.getItem("studio.templates") || "{}"),
        };
        setTemplates(all);
        // 旧版后端可能尚未部署 medium，此时仍可打开双流模板。
        const initialKey = t.medium ? "medium" : "v12_gate2_two_flow";
        load(all[initialKey], initialKey);
      })
      .catch((e) => error(String(e)));
  }, []);
  const [jsonKey, reset] = useState(0);
  function load(s: Dict, key = "") {
    set(s);
    setTemplateKey(key);
    reset((n) => n + 1);
    error("");
  }
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!spec) return;
    setBusy(true);
    try {
      const r = await api("runs", spec);
      await api("runs/" + r.id + "/start", {});
      created(r.id);
    } catch (e) {
      error(String(e));
    } finally {
      setBusy(false);
    }
  }
  if (!spec) return <p>{err || "正在读取配置…"}</p>;
  function input(group: string, k: string, v: any) {
    function change(value: any) {
      set((s) =>
        group
          ? { ...s, [group]: { ...s![group], [k]: value } }
          : { ...s, [k]: value },
      );
    }
    const choices: Record<string, string[]> = {
      arch: ["r3_hetero", "r2_attention"],
      clip_mode: ["per_flow", "joint"],
      order_mode: ["random", "arrival", "reverse"],
      device: ["cpu", "cuda", "auto"],
      compact_graph: ["auto", "true", "false"],
    };
    if (choices[k])
      return (
        <label key={k}>
          {k}
          <select
            value={v === null ? "auto" : String(v)}
            onChange={(e) =>
              change(
                k === "compact_graph"
                  ? e.target.value === "auto"
                    ? null
                    : e.target.value === "true"
                  : e.target.value,
              )
            }
          >
            {choices[k].map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
        </label>
      );
    if (k === "ablate_share" || k === "ablate_port")
      return (
        <label key={k}>
          {k === "ablate_share" ? "GNN Share" : "GNN Port"}
          <input
            type="checkbox"
            checked={!v}
            onChange={(e) => change(!e.target.checked)}
          />
        </label>
      );
    // 可空的训练数值保持数字类型，清空时恢复后端的自动设置。
    const nullableNumber =
      group === "training" &&
      [
        "critic_learning_rate",
        "r3_chunk_size",
        "r3_max_demands_per_chunk",
      ].includes(k);
    const numeric = typeof v === "number" || nullableNumber;
    return (
      <label key={k}>
        {k}
        {typeof v === "boolean" ? (
          <input
            type="checkbox"
            checked={v}
            onChange={(e) => change(e.target.checked)}
          />
        ) : (
          <input
            value={v ?? ""}
            type={numeric ? "number" : "text"}
            step="any"
            onChange={(e) => {
              const input = e.currentTarget;
              change(
                numeric
                  ? nullableNumber && input.value === ""
                    ? null
                    : input.valueAsNumber
                  : input.value,
              );
            }}
          />
        )}
      </label>
    );
  }
  return (
    <form onSubmit={submit}>
      <section>
        <div className="tools">
          <select
            aria-label="配置模板"
            value={templateKey}
            onChange={(e) => load(templates[e.target.value], e.target.value)}
          >
            <option disabled value="">
              选择配置模板
            </option>
            {Object.keys(templates).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <label>
            导入 JSON{" "}
            <input
              type="file"
              accept=".json"
              onChange={async (e) => {
                try {
                  const v = JSON.parse(await e.target.files![0].text());
                  if (!v.training || !v.scenario || !v.environment)
                    throw Error("缺少 training、scenario 或 environment");
                  load({ ...spec, ...v });
                } catch (x) {
                  error(String(x));
                }
              }}
            />
          </label>
          <button
            type="button"
            onClick={() =>
              download("config.json", JSON.stringify(spec, null, 2))
            }
          >
            导出配置
          </button>
          <button
            type="button"
            onClick={() => {
              const t = JSON.parse(
                localStorage.getItem("studio.templates") || "{}",
              );
              t[spec.experiment_name] = spec;
              localStorage.setItem("studio.templates", JSON.stringify(t));
              setTemplates({ ...templates, ...t });
            }}
          >
            保存浏览器模板
          </button>
        </div>
      </section>
      {[
        [
          "实验管理",
          [
            "experiment_name",
            "description",
            "checkpoint_interval",
            "eval_interval",
            "log_interval",
            "gpu_devices",
          ],
        ],
        ["训练配置", ["num_workers", "phase_stride_s"]],
      ].map(([title, keys]) => (
        <section key={String(title)}>
          <h2>{title}</h2>
          <div className="fields">
            {(keys as string[]).map((k) => input("", k, spec[k]))}
          </div>
        </section>
      ))}
      {Object.entries({
        Training: [
          "updates",
          "epochs",
          "rollout_steps",
          "seed",
          "torch_num_threads",
          "device",
        ],
        Model: [
          "arch",
          "ablate_share",
          "ablate_port",
          "compact_graph",
          "use_lookahead",
          "btrdr_candidates",
        ],
        PPO: Object.keys(spec.training).filter(
          (k) =>
            ![
              "updates",
              "epochs",
              "rollout_steps",
              "seed",
              "torch_num_threads",
              "device",
              "arch",
              "ablate_share",
              "ablate_port",
              "compact_graph",
              "use_lookahead",
              "btrdr_candidates",
            ].includes(k),
        ),
      }).map(([g, keys]) => (
        <section key={g}>
          <h2>{g}</h2>
          <div className="fields">
            {keys.map((k) => input("training", k, spec.training[k]))}
          </div>
        </section>
      ))}
      {["environment", "scenario", "tags"].map((k) => (
        <ConfigSection
          key={k + jsonKey}
          name={k}
          value={spec[k]}
          onChange={(v) => set({ ...spec, [k]: v })}
        />
      ))}
      <section>
        <p>
          每轮 {spec.num_workers * spec.training.rollout_steps} 步 · 总计{" "}
          {spec.num_workers *
            spec.training.rollout_steps *
            spec.training.updates}{" "}
          环境步 · {spec.training.epochs * spec.training.updates} Epoch
        </p>
        <Button disabled={busy}>创建并启动实验</Button>
      </section>
      {err && <pre>{err}</pre>}
    </form>
  );
}
function App() {
  const [page, nav] = useState<Page>("Dashboard"),
    [runs, setRuns] = useState<Dict[]>([]),
    [id, select] = useState(
      sessionStorage.getItem(
        "studio.run." + (remote ? "asus-server" : "local"),
      ) || "",
    ),
    [events, setEvents] = useState<Dict[]>([]),
    [extra, setExtra] = useState<any>(),
    [err, error] = useState(""),
    [query, search] = useState(""),
    [showArchived, includeArchived] = useState(false),
    [sort, setSort] = useState("created");
  useEffect(() => {
    sessionStorage.setItem(
      "studio.run." + (remote ? "asus-server" : "local"),
      id,
    );
  }, [id]);
  const run = runs.find((r) => r.id === id),
    rows = React.useMemo(
      () => events.filter((e) => e.event === "update_completed"),
      [events],
    );
  const last = rows.at(-1),
    m = last?.metrics ?? {},
    cfg = run?.config;
  useEffect(() => {
    let live = true;
    async function refresh() {
      try {
        const v = await api("runs");
        if (live) {
          setRuns(v);
          select((s) => (v.some((r: Dict) => r.id === s) ? s : v[0]?.id || ""));
        }
      } catch (e) {
        if (live) error(String(e));
      }
    }
    refresh();
    const t = setInterval(refresh, 2000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);
  useEffect(() => {
    setEvents([]);
    if (!id) return;
    let live = true,
      ws: WebSocket,
      t: ReturnType<typeof setTimeout>;
    // 重连先补读历史，再用事件时间戳去重服务端重放的数据。
    async function connect() {
      try {
        const history = await api("runs/" + id + "/metrics");
        if (!live) return;
        setEvents(history);
        const seen = new Set(
          history.map(
            (x: Dict) => x.timestamp + "|" + x.event + "|" + x.update,
          ),
        );
        ws = new WebSocket(
          (location.protocol === "https:" ? "wss://" : "ws://") +
            location.host +
            socketBase +
            "runs/" +
            id,
        );
        ws.onmessage = (e) => {
          const x = JSON.parse(e.data),
            key = x.timestamp + "|" + x.event + "|" + x.update;
          if (!seen.has(key)) {
            seen.add(key);
            setEvents((s) => [...s, x]);
          }
        };
        ws.onclose = () => {
          if (live) t = setTimeout(connect, 1500);
        };
      } catch {
        if (live) t = setTimeout(connect, 2000);
      }
    }
    connect();
    return () => {
      live = false;
      clearTimeout(t);
      ws?.close();
    };
  }, [id]);
  useEffect(() => {
    let live = true;
    setExtra(undefined);
    const route =
      page === "Settings"
        ? "health"
        : page === "System Resources"
          ? "system/resources"
          : id && ["Logs", "Checkpoints"].includes(page)
            ? "runs/" + id + "/" + page.toLowerCase()
            : "";
    if (!route) return;
    async function refresh() {
      try {
        const x = await api(route);
        if (live) setExtra(x);
      } catch (e) {
        if (live) error(String(e));
      }
    }
    refresh();
    const t = setInterval(refresh, 2500);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, [id, page]);
  async function action(a: string) {
    try {
      const r = await api("runs/" + id + "/" + a, {});
      setRuns(await api("runs"));
      select(r.id);
      error("");
    } catch (e) {
      error(String(e));
    }
  }
  const table = (
    <section>
      <h2>实验记录</h2>
      <label>
        <input
          type="checkbox"
          checked={showArchived}
          onChange={(e) => includeArchived(e.target.checked)}
        />{" "}
        包含归档
      </label>
      <select value={sort} onChange={(e) => setSort(e.target.value)}>
        <option value="created">最新创建</option>
        <option value="name">名称排序</option>
      </select>
      <input
        placeholder="搜索名称、状态或标签"
        value={query}
        onChange={(e) => search(e.target.value)}
      />
      <table>
        <thead>
          <tr>
            {["实验名称", "架构", "状态", "开始时间"].map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {runs
            .filter(
              (r) =>
                (showArchived || !r.archived) &&
                [r.name, r.status, ...r.config.tags]
                  .join(" ")
                  .toLowerCase()
                  .includes(query.toLowerCase()),
            )
            .sort((a, b) =>
              sort === "name"
                ? a.name.localeCompare(b.name)
                : b.created - a.created,
            )
            .map((r) => (
              <tr
                key={r.id}
                onClick={() => {
                  select(r.id);
                  nav("Training Monitor");
                }}
              >
                <td>{r.name}</td>
                <td>{r.config.training.arch}</td>
                <td>{r.status}</td>
                <td>
                  {r.started
                    ? new Date(r.started * 1000).toLocaleString()
                    : "—"}
                </td>
              </tr>
            ))}
        </tbody>
      </table>
      {!runs.length && <p>尚无训练记录</p>}
    </section>
  );
  const recent = rows.slice(-5),
    sec = recent.length
      ? recent.reduce(
          (s, r) => s + r.timing.rollout_collect_s + r.timing.ppo_update_s,
          0,
        ) / recent.length
      : null;
  return (
    <>
      <aside>
        <header>
          <Blocks /> RL Training Studio
        </header>
        <small>LEO Optical Network Research Platform</small>
        <nav>
          {Object.entries(pages).map(([name, Icon]) => (
            <button
              key={name}
              className={page === name ? "active" : ""}
              onClick={() => nav(name as Page)}
            >
              <Icon size={17} />
              {name}
            </button>
          ))}
        </nav>
      </aside>
      <main>
        <div className="top">
          <Activity size={15} />
          <span>{run?.status || "无活动任务"}</span>
          <select value={id} onChange={(e) => select(e.target.value)}>
            <option value="">选择实验</option>
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} · {r.id.slice(0, 8)}
              </option>
            ))}
          </select>
          <b>{cfg?.training.device || "—"}</b>
        </div>
        <article>
          <div className="heading">
            <h1>{page}</h1>
            <Button onClick={() => nav("New Experiment")}>＋ 新建实验</Button>
          </div>
          {err && (
            <pre role="alert" onClick={() => error("")}>
              {err}
            </pre>
          )}
          {remote &&
            ["Dashboard", "Experiments", "Training Monitor"].includes(page) && (
              <ExternalRuns monitor={page === "Training Monitor"} />
            )}
          {page === "New Experiment" ? (
            <Editor
              created={(k) => {
                select(k);
                nav("Training Monitor");
              }}
            />
          ) : ["Evaluation", "Baseline Comparison", "Ablation Study"].includes(
              page,
            ) ? (
            <Research page={page} run={run} api={api} />
          ) : page === "Experiments" ? (
            table
          ) : ["Dashboard", "Training Monitor"].includes(page) ? (
            <>
              <section>
                <h2>{run?.name || "当前训练任务"}</h2>
                <p>
                  Epoch{" "}
                  {events.filter((e) => e.event === "epoch_completed").at(-1)
                    ?.metrics.epoch ?? "N/A"}{" "}
                  · {events.at(-1)?.event || "等待训练事件"} ·{" "}
                  {cfg?.training.arch ?? "N/A"}
                </p>
                <progress
                  value={last?.update ?? 0}
                  max={cfg?.training.updates ?? 1}
                />
                <p>
                  {last?.update ?? 0} / {cfg?.training.updates ?? "—"} Updates ·{" "}
                  {last?.environment_steps ?? 0} Environment Steps · Worker{" "}
                  {cfg?.num_workers ?? "—"} × Rollout{" "}
                  {cfg?.training.rollout_steps ?? "—"} · 已运行{" "}
                  {run?.started
                    ? Math.round(
                        (run.ended ?? Date.now() / 1000) - run.started,
                      ) + " s"
                    : "N/A"}{" "}
                  · ETA{" "}
                  {sec && run?.status === "RUNNING"
                    ? Math.round(sec * (cfg.training.updates - last!.update)) +
                      " s"
                    : "N/A"}
                </p>
                {run && (
                  <div className="tools">
                    {Object.entries({
                      start: ["QUEUED"],
                      pause: ["RUNNING"],
                      resume: ["PAUSED"],
                      stop: ["QUEUED", "RUNNING", "PAUSING", "PAUSED"],
                      checkpoint: ["RUNNING", "PAUSED"],
                      "force-stop": ["RUNNING", "STOPPING", "PAUSED"],
                      continue: ["STOPPED", "COMPLETED"],
                      clone: [run.status],
                      archive: ["STOPPED", "COMPLETED", "FAILED"],
                    })
                      .filter(([, states]) => states.includes(run.status))
                      .map(([k]) => (
                        <button
                          key={k}
                          onClick={() => {
                            if (
                              k !== "force-stop" ||
                              confirm("强制结束此训练及其 Worker？")
                            )
                              action(k);
                          }}
                        >
                          {k}
                        </button>
                      ))}
                  </div>
                )}
                {run?.error && <pre>{run.error}</pre>}
              </section>
              {page === "Training Monitor" && run && (
                <MetricGrid
                  key={run.id}
                  rows={rows.map((r) => ({ ...r.metrics, update: r.update }))}
                  runId={run.id}
                />
              )}
              {page === "Dashboard" && (
                <div className="cards">
                  {[
                    ...metrics.slice(0, 9),
                    "environment_steps_per_second",
                    "rollout_collect_s",
                    "ppo_update_s",
                    "peak_vram_mb",
                  ].map((k) => (
                    <div key={k}>
                      <small>{k}</small>
                      <strong>{format(m[k])}</strong>
                    </div>
                  ))}
                </div>
              )}
              <Diagnostics rows={rows} />
              <Chart rows={rows} runs={runs} current={id} />
              {page === "Dashboard" && table}
            </>
          ) : page === "Logs" ? (
            <section>
              <h2>训练进程输出</h2>
              <pre>{(typeof extra === "string" && extra) || "暂无日志"}</pre>
            </section>
          ) : page === "Checkpoints" ? (
            <section>
              <h2>模型文件</h2>
              {Array.isArray(extra) && extra.length ? (
                extra.map((x) => (
                  <p key={x.name}>
                    {x.name} · {(x.bytes / 1048576).toFixed(2)} MiB
                  </p>
                ))
              ) : (
                <p>暂无 Checkpoint</p>
              )}
            </section>
          ) : page === "System Resources" ? (
            <Resources data={extra} />
          ) : (
            <section>
              <h2>{page === "Settings" ? "服务配置" : "设备采样"}</h2>
              <pre>{extra ? JSON.stringify(extra, null, 2) : "正在读取…"}</pre>
              <div className="tools">
                <a
                  href={apiBase + "topology/leoRoutingWebUI.html"}
                  target="_blank"
                  rel="noreferrer"
                >
                  二维拓扑与候选路径
                </a>
                <a
                  href={apiBase + "topology/leoRouting3DWebUI.html"}
                  target="_blank"
                  rel="noreferrer"
                >
                  三维星座与终端资源
                </a>
              </div>
            </section>
          )}
        </article>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <Target>
    <App />
  </Target>,
);
