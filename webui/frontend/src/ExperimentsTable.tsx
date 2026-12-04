import { useState } from "react";
import {
  ACTIVE_STATUSES,
  formatDateTime,
  formatDuration,
  formatNumber,
  type Dict,
} from "./studioApi";
import { EmptyState, StatusBadge } from "./components/StudioUI";

type FilterGroup = "all" | "active" | "completed" | "ended";

/**
 * 增强版实验记录列表。
 * 支持按状态分组筛选、搜索、排序、显示训练进度与最新奖励，并提供行内快捷操作。
 */
export function ExperimentsTable({
  runs,
  selectedId,
  onSelect,
  onAction,
  onDelete,
  onCreateNew,
}: {
  runs: Dict[];
  selectedId: string;
  onSelect: (id: string) => void;
  onAction: (runId: string, action: string) => void;
  onDelete: (run: Dict) => void;
  onCreateNew?: () => void;
}) {
  const [query, setQuery] = useState(""),
    [showArchived, setShowArchived] = useState(false),
    [sort, setSort] = useState("created"),
    [group, setGroup] = useState<FilterGroup>("all");

  const filtered = runs
    .filter((r) => {
      if (!showArchived && r.archived) return false;
      if (group === "active" && !ACTIVE_STATUSES.has(r.status) && r.status !== "QUEUED")
        return false;
      if (group === "completed" && r.status !== "COMPLETED") return false;
      if (group === "ended" && !["STOPPED", "FAILED"].includes(r.status))
        return false;
      const haystack = [
        r.name,
        r.status,
        r.config?.scenario?.kind,
        r.config?.training?.arch,
        ...(r.config?.tags || []),
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(query.trim().toLowerCase());
    })
    .sort((a, b) =>
      sort === "name" ? a.name.localeCompare(b.name) : b.created - a.created,
    );

  return (
    <section>
      <div className="section-head">
        <div>
          <h2>实验记录</h2>
          <small>共 {filtered.length} 条匹配实验（点击任意行进入实时监控）</small>
        </div>
        <div className="tools">
          <div className="pill-tabs">
            {(
              [
                ["all", "全部"],
                ["active", "运行/排队"],
                ["completed", "已完成"],
                ["ended", "停止/失败"],
              ] as [FilterGroup, string][]
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                className={group === k ? "pill active" : "pill"}
                onClick={() => setGroup(k)}
              >
                {label}
              </button>
            ))}
          </div>
          <label className="check-pill">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(e) => setShowArchived(e.target.checked)}
            />
            包含归档
          </label>
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="created">最新创建</option>
            <option value="name">名称排序</option>
          </select>
          <input
            type="search"
            placeholder="搜索名称、状态或标签"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
      </div>

      {!filtered.length ? (
        <EmptyState
          title="暂无符合条件的实验"
          description="可以调整筛选条件，或创建一条新的 MAPPO 训练任务。"
          action={
            onCreateNew && (
              <button type="button" className="btn-primary" onClick={onCreateNew}>
                ＋ 新建实验
              </button>
            )
          }
        />
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>实验名称 / 标签</th>
                <th>场景 / 架构 / 设备</th>
                <th>训练进度</th>
                <th>最新 Reward</th>
                <th>状态</th>
                <th>耗时 / 开始时间</th>
                <th>快捷操作</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => {
                const total = r.total_updates ?? r.config?.training?.updates ?? 1;
                const done = r.last_update ?? 0;
                const pct = total ? Math.min(100, Math.round((done / total) * 100)) : 0;
                const dur = r.started
                  ? (r.ended ?? Date.now() / 1000) - r.started
                  : null;
                return (
                  <tr
                    key={r.id}
                    className={r.id === selectedId ? "row-selected" : ""}
                    onClick={() => onSelect(r.id)}
                  >
                    <td>
                      <div className="cell-title">
                        <strong>{r.name}</strong>
                        <small>{r.id.slice(0, 8)}</small>
                      </div>
                      {(r.config?.tags?.length > 0 || r.archived) && (
                        <div className="cell-tags">
                          {r.archived ? <span className="pill-tag">归档</span> : null}
                          {(r.config?.tags || []).slice(0, 3).map((t: string) => (
                            <span key={t} className="tag-mini">
                              {t}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td>
                      <div>{r.config?.scenario?.kind ?? "—"}</div>
                      <small>
                        {r.config?.training?.arch} · {r.config?.training?.device} ·{" "}
                        {r.config?.num_workers}W
                      </small>
                    </td>
                    <td>
                      <div className="mini-progress">
                        <progress value={done} max={total} />
                        <small>
                          {done}/{total} ({pct}%)
                        </small>
                      </div>
                    </td>
                    <td className="mono-cell">
                      {r.mean_reward != null ? formatNumber(r.mean_reward, 4) : "—"}
                    </td>
                    <td>
                      <StatusBadge status={r.status} />
                    </td>
                    <td>
                      <div>{dur != null ? formatDuration(dur) : "—"}</div>
                      <small>{formatDateTime(r.started)}</small>
                    </td>
                    <td onClick={(e) => e.stopPropagation()}>
                      <div className="row-actions">
                        {r.status === "QUEUED" && (
                          <button
                            type="button"
                            className="btn-sm btn-primary"
                            onClick={() => onAction(r.id, "start")}
                          >
                            启动
                          </button>
                        )}
                        {r.status === "RUNNING" && (
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() => onAction(r.id, "pause")}
                          >
                            暂停
                          </button>
                        )}
                        {r.status === "PAUSED" && (
                          <button
                            type="button"
                            className="btn-sm btn-primary"
                            onClick={() => onAction(r.id, "resume")}
                          >
                            恢复
                          </button>
                        )}
                        {["STOPPED", "COMPLETED", "FAILED", "QUEUED"].includes(
                          r.status,
                        ) && (
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() =>
                              onAction(r.id, r.archived ? "unarchive" : "archive")
                            }
                          >
                            {r.archived ? "恢复" : "归档"}
                          </button>
                        )}
                        {["STOPPED", "COMPLETED", "FAILED", "QUEUED"].includes(
                          r.status,
                        ) && (
                          <button
                            type="button"
                            className="btn-sm btn-danger"
                            onClick={() => {
                              if (
                                confirm(`确认删除实验「${r.name}」及其所有数据？`)
                              ) {
                                onDelete(r);
                              }
                            }}
                          >
                            删除
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
