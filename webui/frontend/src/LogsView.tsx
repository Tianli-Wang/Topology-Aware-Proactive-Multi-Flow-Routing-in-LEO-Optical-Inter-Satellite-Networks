import { useEffect, useMemo, useRef, useState } from "react";
import { apiBase } from "./Target";
import { EmptyState } from "./components/StudioUI";
import { type ExternalJob } from "./ExternalRuns";
import { type Dict } from "./studioApi";

/** 终端风格训练日志查看器：支持 Studio 托管实验日志与 CLI 脚本任务日志，支持关键词过滤与底部跟随。 */
export function LogsView({
  run,
  cliJob,
  text,
  autoRefresh,
  onToggleAutoRefresh,
  onCopy,
}: {
  run: Dict | undefined;
  cliJob?: ExternalJob;
  text: any;
  autoRefresh: boolean;
  onToggleAutoRefresh: () => void;
  onCopy: (content: string) => void;
}) {
  const [filter, setFilter] = useState(""),
    [followTail, setFollowTail] = useState(true);
  const preRef = useRef<HTMLPreElement>(null);

  const rawText = run
    ? typeof text === "string"
      ? text
      : ""
    : cliJob?.log_tail || cliJob?.summary_markdown || "";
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

  if (!run && !cliJob) {
    return (
      <section>
        <EmptyState
          title="未选择实验"
          description="请先在顶部选择一个实验以查看实时训练输出日志。"
        />
      </section>
    );
  }

  const isCli = !run && Boolean(cliJob);

  return (
    <section>
      <div className="section-head">
        <div>
          <h2>
            {isCli ? `脚本任务输出 · ${cliJob!.name}` : `训练进程输出 · ${run!.name}`}
          </h2>
          <small>
            {isCli
              ? "展示 studio_jobs/<job>/output.log 最新 60 行（未重定向标准输出的早期任务可能暂无日志）"
              : "展示 train.log 最新 64 KiB 内容，支持关键词过滤与全文下载"}
          </small>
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
          {!isCli && (
            <button type="button" className="btn-sm" onClick={onToggleAutoRefresh}>
              {autoRefresh ? "暂停轮询" : "恢复轮询"}
            </button>
          )}
          <button
            type="button"
            className="btn-sm"
            disabled={!rawText}
            onClick={() => onCopy(rawText)}
          >
            复制当前日志
          </button>
          {!isCli && run && (
            <a
              className="download-pill"
              href={apiBase + "runs/" + run.id + "/logs/download"}
              download
            >
              下载完整日志
            </a>
          )}
        </div>
      </div>
      <pre ref={preRef} className="terminal-log">
        {displayed ||
          (rawText
            ? "没有匹配关键词的日志行"
            : isCli
              ? "该脚本任务暂无 output.log 输出（可能尚未写入或启动时未接入日志镜像）。"
              : "暂无日志输出")}
      </pre>
    </section>
  );
}
