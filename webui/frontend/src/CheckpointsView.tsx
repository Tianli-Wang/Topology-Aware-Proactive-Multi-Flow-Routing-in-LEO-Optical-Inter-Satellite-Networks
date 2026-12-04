import { EmptyState } from "./components/StudioUI";
import { formatBytes, formatDateTime, type Dict } from "./studioApi";

/** 检查点列表视图：标注 latest / best 与最佳代价分，支持一键跳转评估。 */
export function CheckpointsView({
  run,
  items,
  onEvaluate,
}: {
  run: Dict | undefined;
  items: any;
  onEvaluate: (checkpointName: string, baseline: boolean) => void;
}) {
  if (!run) {
    return (
      <section>
        <EmptyState
          title="未选择实验"
          description="请在顶部下拉框中选择一个实验后查看模型检查点。"
        />
      </section>
    );
  }
  const rows: Dict[] = Array.isArray(items) ? items : [];
  return (
    <section>
      <div className="section-head">
        <div>
          <h2>模型检查点 · {run.name}</h2>
          <small>
            {run.best_info
              ? `当前最佳：${run.best_info.checkpoint}（代价 ${Number(run.best_info.score).toPrecision(4)}）`
              : "开启 eval_interval > 0 时会自动按最低单位物理时间代价评选 best.pt"}
          </small>
        </div>
      </div>
      {!rows.length ? (
        <EmptyState
          title="暂无 Checkpoint"
          description="训练到达 checkpoint_interval 或手动点击保存检查点后，将在此列出模型文件。"
        />
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>文件名</th>
                <th>标记</th>
                <th>对应轮次</th>
                <th>文件大小</th>
                <th>修改时间</th>
                <th>快速操作</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((x) => {
                const numbered = typeof x.name === "string" && x.name.startsWith("update-");
                return (
                  <tr key={x.name}>
                    <td className="mono-cell">{x.name}</td>
                    <td>
                      <div className="cell-tags">
                        {x.is_best && (
                          <span className="pill-tag tone-ok">
                            最佳模型
                            {x.best_score != null
                              ? ` (${Number(x.best_score).toPrecision(4)})`
                              : ""}
                          </span>
                        )}
                        {x.is_latest && <span className="pill-tag">最新模型</span>}
                        {!x.is_best && !x.is_latest && <span className="muted-note">存档</span>}
                      </div>
                    </td>
                    <td>{x.update != null ? `Update ${x.update}` : "别名副本"}</td>
                    <td className="mono-cell">{formatBytes(x.bytes)}</td>
                    <td>{formatDateTime(x.modified)}</td>
                    <td>
                      {numbered ? (
                        <div className="row-actions">
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() => onEvaluate(x.name, false)}
                          >
                            独立评估
                          </button>
                          <button
                            type="button"
                            className="btn-sm btn-primary"
                            onClick={() => onEvaluate(x.name, true)}
                          >
                            基线对比
                          </button>
                        </div>
                      ) : (
                        <small>评估需使用 update-*.pt 固定轮次文件</small>
                      )}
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
