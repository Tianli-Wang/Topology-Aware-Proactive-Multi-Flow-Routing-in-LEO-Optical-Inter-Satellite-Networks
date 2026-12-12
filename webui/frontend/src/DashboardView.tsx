import { useEffect, useState } from "react";
import { RunHeader } from "./RunHeader";
import { ExperimentsTable } from "./ExperimentsTable";
import { ExternalRuns, externalJobStatus, isJobRunning, type ExternalJob } from "./ExternalRuns";
import {
  api,
  formatNumber,
  METRIC_META,
  type Dict,
} from "./studioApi";

/**
 * 控制台总览页（Dashboard）。
 * 聚焦全局实验统计、系统轻量负载、当前焦点任务核心指标及实验列表，
 * 详细六图诊断与曲线交互保留在 Training Monitor 页，避免信息重复堆砌。
 */
export function DashboardView({
  runs,
  selectedRun,
  events,
  rows,
  externalJobs,
  externalError,
  busyAction,
  onSelectRun,
  onOpenMonitor,
  onOpenNew,
  onAction,
  onTableAction,
  onDelete,
  onCopyAndEdit,
  onCopyId,
}: {
  runs: Dict[];
  selectedRun: Dict | undefined;
  events: Dict[];
  rows: Dict[];
  externalJobs: ExternalJob[];
  externalError: string;
  busyAction: string;
  onSelectRun: (id: string) => void;
  onOpenMonitor: () => void;
  onOpenNew: () => void;
  onAction: (action: string) => void;
  onTableAction: (runId: string, action: string) => void;
  onDelete: (run: Dict) => void;
  onCopyAndEdit: (run: Dict) => void;
  onCopyId: (id: string) => void;
}) {
  const [sys, setSys] = useState<Dict | null>(null);

  useEffect(() => {
    let live = true;
    const poll = () => {
      api("system/resources")
        .then((res) => {
          if (live) setSys(res);
        })
        .catch(() => {});
    };
    poll();
    const t = setInterval(poll, 5000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);

  // 过渡和暂停状态仍保留在各自的任务卡，但不计为正在执行。
  const runningCount = runs.filter((r) => r.status === "RUNNING").length + externalJobs.filter(isJobRunning).length;
  const queuedCount = runs.filter((r) => r.status === "QUEUED").length + externalJobs.filter((j) => externalJobStatus(j) === "QUEUED").length;
  const completedCount = runs.filter((r) => r.status === "COMPLETED").length;
  const failedOrStoppedCount = runs.filter((r) =>
    ["FAILED", "STOPPED"].includes(r.status),
  ).length;

  const lastMetrics = rows.at(-1)?.metrics ?? {};
  const coreKeys = [
    "mean_reward",
    "explained_variance",
    "value_loss",
    "entropy",
    "approx_kl",
    "environment_steps_per_second",
  ];

  return (
    <>
      <div className="cards">
        <div>
          <small>总实验数</small>
          <strong>{runs.length}</strong>
        </div>
        <div>
          <small>正在执行</small>
          <strong>{runningCount}</strong>
        </div>
        <div>
          <small>等待执行</small>
          <strong>{queuedCount}</strong>
        </div>
        <div>
          <small>已完成</small>
          <strong>{completedCount}</strong>
        </div>
        <div>
          <small>已停止 / 失败</small>
          <strong>{failedOrStoppedCount}</strong>
        </div>
      </div>

      {sys?.memory && (
        <section className="compact-sys-bar">
          <span>
            CPU <strong>{sys.cpu.toFixed(0)}%</strong>
          </span>
          <span>
            内存{" "}
            <strong>
              {(sys.memory.used / 2 ** 30).toFixed(1)} /{" "}
              {(sys.memory.total / 2 ** 30).toFixed(1)} GiB
            </strong>
          </span>
          {sys.gpus?.length ? (
            sys.gpus.map((g: Dict) => (
              <span key={g.index}>
                GPU {g.index} <strong>{g.util}%</strong> ·{" "}
                {Math.round(g.used_mb)}/{Math.round(g.total_mb)} MiB
              </span>
            ))
          ) : (
            <span>GPU：无 NVML 设备</span>
          )}
        </section>
      )}

      {externalJobs.length > 0 && (
        <ExternalRuns
          monitor={false}
          jobs={externalJobs}
          error={externalError}
        />
      )}

      {selectedRun && (
        <>
          <RunHeader
            run={selectedRun}
            events={events}
            rows={rows}
            busyAction={busyAction}
            onAction={onAction}
            onCopyAndEdit={onCopyAndEdit}
            onDelete={onDelete}
            onCopyId={onCopyId}
          />
          <section>
            <div className="section-head">
              <div>
                <h2>最新核心指标快照</h2>
                <small>
                  {rows.length
                    ? `来自第 ${rows.at(-1)?.update} 轮 Update`
                    : "等待首轮 Update 产生指标"}
                </small>
              </div>
              <button
                type="button"
                className="btn-primary"
                onClick={onOpenMonitor}
              >
                进入 Training Monitor 完整诊断 →
              </button>
            </div>
            <div className="cards">
              {coreKeys.map((k) => {
                const v =
                  lastMetrics[k] ??
                  (k === "mean_reward"
                    ? selectedRun.mean_reward
                    : k === "explained_variance"
                      ? selectedRun.explained_variance
                      : undefined);
                return (
                  <div key={k}>
                    <small>{METRIC_META[k]?.label || k}</small>
                    <strong>{formatNumber(v)}</strong>
                  </div>
                );
              })}
            </div>
          </section>
        </>
      )}

      <ExperimentsTable
        runs={runs}
        selectedId={selectedRun?.id || ""}
        onSelect={onSelectRun}
        onAction={onTableAction}
        onDelete={onDelete}
        onCreateNew={onOpenNew}
      />
    </>
  );
}
