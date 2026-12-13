import { Target, apiBase, socketBase, remote } from "./Target";
import {
  ExternalRuns,
  externalJobStatus,
  type ExternalJob,
  isJobRunning,
  isTrainingExternalJob,
  useExternalJobs,
} from "./ExternalRuns";
import { MetricGrid } from "./MetricGrid";
import { ExperimentEditor } from "./ExperimentEditor";
import { TrainingChart } from "./TrainingChart";
import { RunHeader } from "./RunHeader";
import { ExperimentsTable } from "./ExperimentsTable";
import { DashboardView } from "./DashboardView";
import { CheckpointsView } from "./CheckpointsView";
import { LogsView } from "./LogsView";
import { SettingsView } from "./SettingsView";
import { StatusBadge, ToastHost, type ToastItem } from "./components/StudioUI";
import { ACTIVE_STATUSES, api, statusOptionLabel, type Dict } from "./studioApi";
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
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

/** 选择器按创建/登记时刻排整张列表，不使用会随状态变化的结束时间。旧记录没有时间时留空并沉底。 */
function registeredAt(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 && value < 8.64e12
    ? value
    : 0;
}

const taskTimeFormatter = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Asia/Shanghai",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

function taskOption(job: ExternalJob) {
  const name = job.kind ? job.name : job.method + " · " + job.output.split("/").slice(-4).join("/");
  const progress = isTrainingExternalJob(job) && job.history?.length
    ? " · " + job.history.length + " 轮"
    : job.total ? " · " + (job.completed ?? 0) + "/" + job.total : "";
  return {
    id: "cli:" + job.output,
    date: registeredAt(job.started),
    status: externalJobStatus(job),
    label: name + progress,
  };
}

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

const STORAGE_SCOPE = remote ? "asus-server" : "local";

function App() {
  const [page, setPage] = useState<Page>(() => {
    const saved = sessionStorage.getItem("studio.page." + STORAGE_SCOPE);
    return saved && Object.hasOwn(pages, saved) ? (saved as Page) : "Dashboard";
  });
  const [runs, setRuns] = useState<Dict[]>([]);
  const [id, select] = useState(
    sessionStorage.getItem("studio.run." + STORAGE_SCOPE) || "",
  );
  const [events, setEvents] = useState<Dict[]>([]);
  const [extra, setExtra] = useState<any>();
  const [err, error] = useState("");
  const [busyAction, setBusyAction] = useState("");
  const [draftSpec, setDraftSpec] = useState<Dict | null>(null);
  const [evalCkpt, setEvalCkpt] = useState("");
  const [cliOutput, selectCli] = useState(
    () => sessionStorage.getItem("studio.cli." + STORAGE_SCOPE) || "",
  );
  const [logAutoRefresh, setLogAutoRefresh] = useState(true);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const toastSeq = useRef(0);
  const runsReqSeq = useRef(0);

  function notify(text: string, tone: "info" | "success" | "error" = "info") {
    const tid = ++toastSeq.current;
    setToasts((prev) => [...prev.slice(-3), { id: tid, tone, text }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== tid));
    }, 4500);
  }

  function nav(next: Page) {
    if (next !== "New Experiment") {
      setDraftSpec(null);
    }
    setPage(next);
  }

  useEffect(() => {
    sessionStorage.setItem("studio.page." + STORAGE_SCOPE, page);
  }, [page]);

  useEffect(() => {
    sessionStorage.setItem("studio.run." + STORAGE_SCOPE, id);
  }, [id]);

  useEffect(() => {
    sessionStorage.setItem("studio.cli." + STORAGE_SCOPE, cliOutput);
  }, [cliOutput]);

  // 监控页与日志页均需展示近期 CLI 任务；其他页面仅拉取运行中外部任务。
  const isMonitorOrLogs = page === "Training Monitor" || page === "Logs";
  const external = useExternalJobs(isMonitorOrLogs);
  const run = runs.find((r) => r.id === id);
  const cliTrainJobs = external.jobs.filter(isTrainingExternalJob);
  // 默认优先选中正在运行的训练任务或正在运行的脚本任务，其次选最近带曲线的训练任务。
  const defaultCliJob =
    cliTrainJobs.find(isJobRunning) ??
    external.jobs.find(isJobRunning) ??
    cliTrainJobs.find(
      (job) => (job.history?.length ?? 0) > 0 || Boolean(job.total_updates),
    ) ??
    cliTrainJobs[0] ??
    external.jobs[0];
  const cliJob = isMonitorOrLogs
    ? external.jobs.find((job) => job.output === cliOutput) ??
      (run ? undefined : defaultCliJob)
    : undefined;
  const taskOptions = [
    ...runs.map((r) => ({
      id: r.id,
      date: registeredAt(r.created),
      status: r.status,
      label: r.name + " · " + r.id.slice(0, 8),
    })),
    ...(isMonitorOrLogs ? external.jobs.map(taskOption) : []),
  ].sort((a, b) => b.date - a.date || a.id.localeCompare(b.id));
  const selectedStatus = cliJob
    ? externalJobStatus(cliJob)
    : run?.status;
  const rows = React.useMemo(
    () => events.filter((e) => e.event === "update_completed"),
    [events],
  );

  // 轮询实验列表；使用单调请求序号丢弃乱序响应，避免覆盖新建实验的乐观选中态。
  useEffect(() => {
    let live = true;
    async function refresh() {
      const seq = ++runsReqSeq.current;
      try {
        const v = await api("runs");
        if (!live || seq !== runsReqSeq.current) return;
        setRuns(v);
        select((s) => (v.some((r: Dict) => r.id === s) ? s : v[0]?.id || ""));
      } catch (e) {
        if (live && seq === runsReqSeq.current) {
          error(String(e));
        }
      }
    }
    refresh();
    const t = setInterval(refresh, 2500);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);

  // 订阅当前选中实验的实时事件流；先拉历史再用精细去重键拼接增量帧。
  useEffect(() => {
    setEvents([]);
    if (!id) return;
    let live = true,
      ws: WebSocket,
      t: ReturnType<typeof setTimeout>;
    const eventKey = (x: Dict) =>
      `${x.timestamp}|${x.event}|${x.update}|${x.metrics?.epoch ?? ""}`;

    async function connect() {
      try {
        const history = await api("runs/" + id + "/metrics");
        if (!live) return;
        setEvents(history);
        const seen = new Set(history.map(eventKey));
        ws = new WebSocket(
          (location.protocol === "https:" ? "wss://" : "ws://") +
            location.host +
            socketBase +
            "runs/" +
            id,
        );
        ws.onmessage = (e) => {
          const x = JSON.parse(e.data);
          const key = eventKey(x);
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

  // 根据所在页面拉取 Settings / Resources / Logs / Checkpoints 数据。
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
    if (page === "Logs" && !logAutoRefresh) {
      api(route)
        .then((x) => {
          if (live) setExtra(x);
        })
        .catch((e) => {
          if (live) error(String(e));
        });
      return () => {
        live = false;
      };
    }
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
  }, [id, page, logAutoRefresh]);

  async function runAction(targetId: string, a: string) {
    setBusyAction(a);
    try {
      const r = await api("runs/" + targetId + "/" + a, {});
      runsReqSeq.current++;
      const list = await api("runs");
      setRuns(list);
      select(r.id);
      error("");
      const actionText: Record<string, string> = {
        start: "已提交启动实验",
        pause: "已发送暂停请求，将在当前 Update 边界暂停",
        resume: "已恢复实验运行",
        stop: "已发送安全停止信号，将在 Update 边界结束",
        "force-stop": "已强制终止实验进程",
        checkpoint: "已请求在 Update 边界保存检查点",
        continue: "已创建近似续训任务",
        clone: "已克隆实验副本",
        archive: "已归档实验",
        unarchive: "已恢复归档实验",
      };
      notify(actionText[a] || `操作 ${a} 成功`, "success");
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      error(msg);
      notify(msg, "error");
    } finally {
      setBusyAction("");
    }
  }

  async function handleDeleteRun(targetRun: Dict) {
    setBusyAction("delete");
    try {
      await api("runs/" + targetRun.id, undefined, "DELETE");
      runsReqSeq.current++;
      const list = await api("runs");
      setRuns(list);
      if (id === targetRun.id) {
        select(list[0]?.id || "");
      }
      notify(`已删除实验「${targetRun.name}」`, "success");
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      error(msg);
      notify(msg, "error");
    } finally {
      setBusyAction("");
    }
  }

  function handleCopyAndEdit(targetRun: Dict) {
    const nextSpec = structuredClone(targetRun.config);
    nextSpec.experiment_name = `${targetRun.name} · 调参`;
    nextSpec.parent_run = null;
    nextSpec.parent_checkpoint = null;
    setDraftSpec(nextSpec);
    setPage("New Experiment");
  }

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      notify(`已复制${label}`, "success");
    } catch {
      notify("剪贴板写入失败，请手动复制", "error");
    }
  }

  const activeRunCount = runs.filter((r) => ACTIVE_STATUSES.has(r.status)).length;

  return (
    <div className="studio-layout">
      <aside>
        <div className="brand-block">
          <header>
            <Blocks size={20} /> RL Training Studio
          </header>
          <small>LEO Optical Network Research Platform</small>
        </div>
        <nav>
          {Object.entries(pages).map(([name, Icon]) => (
            <button
              key={name}
              type="button"
              className={page === name ? "active" : ""}
              onClick={() => nav(name as Page)}
            >
              <Icon size={17} />
              <span>{name}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <small>
            Studio 活跃任务：{activeRunCount} · 脚本任务：{external.jobs.length}
          </small>
        </div>
      </aside>
      <main>
        <div className="top">
          <Activity size={15} />
          {selectedStatus ? (
            <StatusBadge status={selectedStatus} />
          ) : (
            <span className="top-status">无活动任务</span>
          )}
          <select
            aria-label="当前选择实验"
            title="按登记时间从新到旧排列（北京时间）"
            value={cliJob ? "cli:" + cliJob.output : id}
            onChange={(e) => {
              const value = e.target.value;
              if (value.startsWith("cli:")) {
                selectCli(value.slice(4));
              } else {
                selectCli("");
                select(value);
              }
            }}
          >
            <option value="">选择实验（按登记时间，北京时间）</option>
            {taskOptions.map((task) => (
              <option key={task.id} value={task.id}>
                {task.date ? taskTimeFormatter.format(task.date * 1000) : "时间未记录"}
                {" · "}{statusOptionLabel(task.status)}{" · "}{task.label}
              </option>
            ))}
          </select>
          <b className="device-pill">
            {(cliJob ? cliJob.device : run?.config?.training?.device) || "—"}
          </b>
        </div>
        <article>
          <div className="heading">
            <h1>{page}</h1>
            <Button onClick={() => nav("New Experiment")}>＋ 新建实验</Button>
          </div>
          {err && (
            <pre className="error-box" role="alert" onClick={() => error("")}>
              {err}
            </pre>
          )}

          {page === "New Experiment" ? (
            <ExperimentEditor
              initialSpec={draftSpec}
              notify={notify}
              created={(createdRun) => {
                // 乐观插入并递增请求序号，防止旧轮询响应把当前选中重置。
                runsReqSeq.current++;
                setRuns((prev) => [
                  createdRun,
                  ...prev.filter((r) => r.id !== createdRun.id),
                ]);
                select(createdRun.id);
                setDraftSpec(null);
                selectCli("");
                setPage("Training Monitor");
              }}
            />
          ) : ["Evaluation", "Baseline Comparison", "Ablation Study"].includes(
              page,
            ) ? (
            <Research
              page={page}
              run={run}
              api={api}
              initialCheckpoint={evalCkpt}
            />
          ) : page === "Experiments" ? (
            <ExperimentsTable
              runs={runs}
              selectedId={id}
              onSelect={(runId) => {
                select(runId);
                selectCli("");
                nav("Training Monitor");
              }}
              onAction={runAction}
              onDelete={handleDeleteRun}
              onCreateNew={() => nav("New Experiment")}
            />
          ) : page === "Dashboard" ? (
            <DashboardView
              runs={runs}
              selectedRun={run}
              events={events}
              rows={rows}
              externalJobs={external.jobs}
              externalError={external.error}
              busyAction={busyAction}
              onSelectRun={(runId) => {
                select(runId);
                selectCli("");
                nav("Training Monitor");
              }}
              onOpenMonitor={() => nav("Training Monitor")}
              onOpenNew={() => nav("New Experiment")}
              onAction={(a) => id && runAction(id, a)}
              onTableAction={runAction}
              onDelete={handleDeleteRun}
              onCopyAndEdit={handleCopyAndEdit}
              onCopyId={(txt) => copyText(txt, "实验 ID")}
            />
          ) : page === "Training Monitor" ? (
            <>
              {external.error && <p role="alert">{external.error}</p>}
              {cliJob ? (
                <ExternalRuns
                  monitor={true}
                  jobs={[cliJob]}
                />
              ) : (
                <>
                  <RunHeader
                    run={run}
                    events={events}
                    rows={rows}
                    busyAction={busyAction}
                    onAction={(a) => id && runAction(id, a)}
                    onCopyAndEdit={handleCopyAndEdit}
                    onDelete={handleDeleteRun}
                    onCopyId={(txt) => copyText(txt, "实验 ID")}
                  />
                  {run && (
                    <MetricGrid
                      key={run.id}
                      rows={rows.map((r) => ({ ...r.metrics, update: r.update }))}
                      runId={run.id}
                    />
                  )}
                  <Diagnostics rows={rows} />
                  <TrainingChart rows={rows} runs={runs} current={id} />
                </>
              )}
            </>
          ) : page === "Logs" ? (
            <LogsView
              run={run}
              cliJob={cliJob}
              text={extra}
              autoRefresh={logAutoRefresh}
              onToggleAutoRefresh={() => setLogAutoRefresh((v) => !v)}
              onCopy={(txt) => copyText(txt, "日志文本")}
            />
          ) : page === "Checkpoints" ? (
            <CheckpointsView
              run={run}
              items={extra}
              onEvaluate={(ckptName, baseline) => {
                setEvalCkpt(ckptName);
                nav(baseline ? "Baseline Comparison" : "Evaluation");
              }}
            />
          ) : page === "System Resources" ? (
            <Resources data={extra} />
          ) : (
            <SettingsView health={extra} />
          )}
        </article>
      </main>
      <ToastHost
        items={toasts}
        onDismiss={(tid) =>
          setToasts((prev) => prev.filter((item) => item.id !== tid))
        }
      />
    </div>
  );
}

// 页面渲染出错时保留顶部连接状态，提供返回总览的恢复入口。
class PageBoundary extends React.Component<
  { children: React.ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <section className="connection-panel" role="alert">
        <h2>当前页面加载失败</h2>
        <p>可以返回总览，重新加载当前目标的工作台。</p>
        <button className="btn-secondary" onClick={() => {
          // 仅清理当前目标记住的页面，保留实验选择和模板。
          try {
            sessionStorage.removeItem("studio.page." + STORAGE_SCOPE);
          } finally {
            location.reload();
          }
        }}>返回总览</button>
      </section>
    );
  }
}

createRoot(document.getElementById("root")!).render(
  <Target>
    <PageBoundary><App /></PageBoundary>
  </Target>,
);
