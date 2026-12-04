import { useEffect, useMemo, useRef, useState } from "react";
import { apiBase } from "./Target";
import { EmptyState } from "./components/StudioUI";
import { type Dict } from "./studioApi";

/** 终端风格训练日志查看器：支持关键词过滤、暂停自动刷新、底部跟随与下载完整日志。 */
export function LogsView({
  run,
  text,
  autoRefresh,
  onToggleAutoRefresh,
  onCopy,
}: {
  run: Dict | undefined;
  text: any;
  autoRefresh: boolean;
  onToggleAutoRefresh: () => void;
  onCopy: (content: string) => void;
}) {
  const [filter, setFilter] = useState(""),
    [followTail, setFollowTail] = useState(true);
  const preRef = useRef<HTMLPreElement>(null);

  const rawText = typeof text === "string" ? text : "";
  const displayed = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q || !rawText) return rawText;
    return rawText
      .split("\n")
      .filter((line) => line.toLowerCase().includes(q))
      .join("\n");
  }, [rawText, filter]);

  useEffect(() => {
    if (followTail && preRef.current) {
      preRef.current.scrollTop = preRef.current.scrollHeight;
    }
  }, [displayed, followTail]);

  if (!run) {
    return (
      <section>
        <EmptyState
          title="未选择实验"
          description="请先在顶部选择一个实验以查看实时训练输出日志。"
        />
      </section>
    );
  }

  return (
    <section>
      <div className="section-head">
        <div>
          <h2>训练进程输出 · {run.name}</h2>
          <small>展示 train.log 最新 64 KiB 内容，支持关键词过滤与全文下载</small>
        </div>
        <div className="tools">
          <input
            type="search"
            placeholder="过滤日志关键词（如 ERROR, Update）"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
          <label className="check-pill">
            <input
              type="checkbox"
              checked={followTail}
              onChange={(e) => setFollowTail(e.target.checked)}
            />
            跟随底部
          </label>
          <button type="button" className="btn-sm" onClick={onToggleAutoRefresh}>
            {autoRefresh ? "暂停轮询" : "恢复轮询"}
          </button>
          <button
            type="button"
            className="btn-sm"
            disabled={!rawText}
            onClick={() => onCopy(rawText)}
          >
            复制当前日志
          </button>
          <a
            className="download-pill"
            href={apiBase + "runs/" + run.id + "/logs/download"}
            download
          >
            下载完整日志
          </a>
        </div>
      </div>
      <pre ref={preRef} className="terminal-log">
        {displayed || (rawText ? "没有匹配关键词的日志行" : "暂无日志输出")}
      </pre>
    </section>
  );
}
