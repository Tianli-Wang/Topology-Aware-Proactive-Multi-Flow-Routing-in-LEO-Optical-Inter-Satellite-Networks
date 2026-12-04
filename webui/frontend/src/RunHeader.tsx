import { useEffect, useState } from "react";
import {
  EVENT_LABELS,
  formatDuration,
  type Dict,
} from "./studioApi";
import { StatusBadge } from "./components/StudioUI";

/**
 * 顶部当前实验运行状态、实时计时、ETA 与全生命周期控制卡片。
 * 支持从 run.last_update 在 WS 尚未回放完前先行显示进度，并每秒更新已运行计时。
 */
export function RunHeader({
  run,
  events,
  rows,
  busyAction,
  onAction,
  onCopyAndEdit,
  onDelete,
  onCopyId,
  compact = false,
}: {
  run: Dict | undefined;
  events: Dict[];
  rows: Dict[];
  busyAction: string;
  onAction: (action: string) => void;
  onCopyAndEdit?: (run: Dict) => void;
  onDelete?: (run: Dict) => void;
  onCopyId?: (id: string) => void;
  compact?: boolean;
}) {
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);

  // 仅当任务存在开始时间且尚未结束时每秒刷新一次计时器，避免无意义重绘。
  useEffect(() => {
    if (!run?.started || run?.ended) return;
    const t = setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => clearInterval(t);
  }, [run?.id, run?.started, run?.ended]);

  const cfg = run?.config;
  const lastRow = rows.at(-1);
  const currentUpdate = lastRow?.update ?? run?.last_update ?? 0;
  const totalUpdates = cfg?.training?.updates ?? 1;
  const envSteps = lastRow?.environment_steps ?? run?.environment_steps ?? 0;
  const latestEvent = events.at(-1)?.event ?? run?.last_event;
  const latestEpoch = events.filter((e) => e.event === "epoch_completed").at(-1)
    ?.metrics?.epoch;

  const recent = rows.slice(-5);
  const avgUpdateSec = recent.length
    ? recent.reduce(
        (s, r) =>
          s + (r.timing?.rollout_collect_s ?? 0) + (r.timing?.ppo_update_s ?? 0),
        0,
      ) / recent.length
    : null;

  const elapsedSec = run?.started
    ? Math.max(0, (run.ended ?? nowSec) - run.started)
    : null;
  const etaSec =
    avgUpdateSec && run?.status === "RUNNING" && totalUpdates > currentUpdate
      ? avgUpdateSec * (totalUpdates - currentUpdate)
      : null;

  const progressPct = totalUpdates
    ? Math.min(100, Math.round((currentUpdate / totalUpdates) * 100))
    : 0;

  const actions: {
    key: string;
    label: string;
    states: string[];
    tone?: string;
    disabled?: boolean;
    title?: string;
  }[] = run
    ? [
        { key: "start", label: "启动", states: ["QUEUED"], tone: "primary" },
        { key: "pause", label: "暂停", states: ["RUNNING"] },
        { key: "resume", label: "恢复", states: ["PAUSED"], tone: "primary" },
        {
          key: "stop",
          label: "安全停止",
          states: ["QUEUED", "STARTING", "RUNNING", "PAUSING", "PAUSED"],
        },
        {
          key: "checkpoint",
          label: "保存检查点",
          states: ["RUNNING", "PAUSED"],
        },
        {
          key: "force-stop",
          label: "强制终止",
          states: ["STARTING", "RUNNING", "STOPPING", "PAUSED"],
          tone: "danger",
        },
        {
          key: "continue",
          label: "近似续训",
          states: ["STOPPED", "COMPLETED"],
          disabled: !run.has_numbered_checkpoint,
          title: run.has_numbered_checkpoint
            ? "从最新编号检查点创建近似续训任务"
            : "该实验暂无 update-*.pt 编号检查点",
        },
        { key: "clone", label: "直接克隆", states: [run.status] },
        {
          key: "archive",
          label: "归档",
          states: ["QUEUED", "STOPPED", "COMPLETED", "FAILED"].filter(
            () => !run.archived,
          ),
        },
        {
          key: "unarchive",
          label: "取消归档",
          states: ["QUEUED", "STOPPED", "COMPLETED", "FAILED"].filter(() =>
            Boolean(run.archived),
          ),
        },
      ]
    : [];

  return (
    <section className="run-hero">
      <div className="section-head">
        <div className="run-title-block">
          <div className="run-title-row">
            <h2>{run?.name || "当前训练任务"}</h2>
            {run && <StatusBadge status={run.status} />}
            {run?.archived ? <span className="pill-tag">已归档</span> : null}
          </div>
          <div className="run-meta-row">
            {run && (
              <button
                type="button"
                className="id-chip"
                title="点击复制完整实验 ID"
                onClick={() => onCopyId?.(run.id)}
              >
                ID: {run.id.slice(0, 8)}
              </button>
            )}
            <span>场景：{cfg?.scenario?.kind ?? "—"}</span>
            <span>架构：{cfg?.training?.arch ?? "—"}</span>
            <span>
              资源：{cfg?.training?.device ?? "—"} · {cfg?.num_workers ?? "—"} Worker ×{" "}
              {cfg?.training?.rollout_steps ?? "—"} Steps
            </span>
            {latestEpoch != null && <span>Epoch {latestEpoch}</span>}
          </div>
        </div>
      </div>

      <div className="progress-row">
        <progress value={currentUpdate} max={totalUpdates} />
        <span className="progress-pct">{progressPct}%</span>
      </div>

      <div className="run-stats-bar">
        <span>
          <strong>
            {currentUpdate} / {cfg?.training?.updates ?? "—"}
          </strong>{" "}
          Updates
        </span>
        <span>
          <strong>{envSteps.toLocaleString()}</strong> Environment Steps
        </span>
        <span>
          当前阶段：
          <strong>
            {latestEvent
              ? EVENT_LABELS[latestEvent] || latestEvent
              : run?.status === "QUEUED"
                ? "等待调度队列"
                : "等待训练事件"}
          </strong>
        </span>
        <span>
          已运行：<strong>{formatDuration(elapsedSec)}</strong>
        </span>
        <span>
          预计剩余 (ETA)：<strong>{formatDuration(etaSec)}</strong>
        </span>
      </div>

      {!compact && run && (
        <div className="tools" style={{ marginTop: 14 }}>
          {actions
            .filter((a) => a.states.includes(run.status))
            .map((a) => (
              <button
                key={a.key}
                type="button"
                disabled={Boolean(busyAction) || a.disabled}
                title={a.title}
                className={
                  a.tone === "primary"
                    ? "btn-primary"
                    : a.tone === "danger"
                      ? "btn-danger"
                      : ""
                }
                onClick={() => {
                  if (
                    a.key !== "force-stop" ||
                    confirm("确定强制终止训练主进程及其所有采样 Worker？")
                  ) {
                    onAction(a.key);
                  }
                }}
              >
                {busyAction === a.key ? "处理中…" : a.label}
              </button>
            ))}
          {onCopyAndEdit && (
            <button
              type="button"
              disabled={Boolean(busyAction)}
              onClick={() => onCopyAndEdit(run)}
            >
              复制并编辑配置
            </button>
          )}
          {onDelete &&
            ["QUEUED", "STOPPED", "COMPLETED", "FAILED"].includes(run.status) && (
              <button
                type="button"
                disabled={Boolean(busyAction)}
                className="btn-danger"
                onClick={() => {
                  if (
                    confirm(
                      `确定永久删除实验「${run.name}」及其模型与日志目录？此操作不可恢复。`,
                    )
                  ) {
                    onDelete(run);
                  }
                }}
              >
                删除实验
              </button>
            )}
        </div>
      )}

      {run?.error && (
        <pre className="error-box" style={{ marginTop: 12 }}>
          {run.error}
        </pre>
      )}
    </section>
  );
}
