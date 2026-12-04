import { useState } from "react";

/** 使用原评估器跨种子聚合的均值和样本标准差。单种子不绘制离散区间。 */
export function EvaluationSummary({ rows }: { rows: Record<string, any>[] }) {
  const [metric, setMetric] = useState("cost_per_physical_second");
  const keys = Object.keys(rows[0] || {})
    .filter((k) => k.endsWith("_mean"))
    .map((k) => k.slice(0, -5));
  const points = rows.map((r) => ({
    name: r.method,
    mean: r[metric + "_mean"],
    sd: r[metric + "_std"],
    n: r.n_seeds,
  }));
  const valid = points.filter((p) => Number.isFinite(p.mean));
  const rawMin = valid.length
    ? Math.min(...valid.map((p) => p.mean - (p.sd ?? 0)))
    : 0;
  const rawMax = valid.length
    ? Math.max(...valid.map((p) => p.mean + (p.sd ?? 0)))
    : 1;
  // 若全部均值非负且下界接近 0 则从 0 起算，否则自适应紧致包络并留出 10% 边距。
  const span = rawMax - rawMin || Math.abs(rawMax) || 1;
  const low = rawMin >= 0 && rawMin < rawMax * 0.25 ? 0 : rawMin - span * 0.1;
  const high = rawMax + span * 0.1;
  const x = (v: number) =>
    145 + (350 * (v - low)) / (high === low ? 1 : high - low);
  const ticks = [low, (low + high) / 2, high];

  return (
    <div className="eval-summary">
      <div className="tools" style={{ marginBottom: 10 }}>
        <label>
          比较指标{" "}
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {keys.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
      </div>
      <svg
        viewBox={`0 0 680 ${48 + points.length * 42}`}
        role="img"
        aria-label="跨种子均值和一个标准差"
        style={{ maxWidth: 820, width: "100%" }}
      >
        {ticks.map((tick, idx) => (
          <g key={idx} transform={`translate(${x(tick)},0)`}>
            <line
              y1="14"
              y2={24 + points.length * 42}
              stroke="#243448"
              strokeDasharray="3 3"
            />
            <text
              y="12"
              fill="#849bb5"
              fontSize="10"
              textAnchor="middle"
            >
              {tick.toPrecision(3)}
            </text>
          </g>
        ))}
        {points.map((p, i) => (
          <g key={p.name} transform={`translate(0,${38 + i * 42})`}>
            <title>
              {p.name} · {p.mean ?? "N/A"} ± {p.sd ?? "N/A"} · n={p.n}
            </title>
            <text fill="#d2e2f7" fontSize="12" y="4">
              {p.name}
            </text>
            {Number.isFinite(p.mean) && (
              <>
                {Number.isFinite(p.sd) && (
                  <rect
                    x={x(p.mean - p.sd)}
                    y="-5"
                    width={Math.max(2, x(p.mean + p.sd) - x(p.mean - p.sd))}
                    height="10"
                    rx="3"
                    fill="#315871"
                  />
                )}
                <circle cx={x(p.mean)} r="5" fill="#61d5da" />
                <text x="515" y="4" fill="#9fb6d0" fontSize="11">
                  {p.mean.toPrecision(4)}
                  {Number.isFinite(p.sd) ? ` ± ${p.sd.toPrecision(3)}` : ""}
                </text>
              </>
            )}
          </g>
        ))}
      </svg>
      <table>
        <thead>
          <tr>
            <th>方法</th>
            <th>Seeds</th>
            <th>均值</th>
            <th>标准差</th>
          </tr>
        </thead>
        <tbody>
          {points.map((p) => (
            <tr key={p.name}>
              <td>{p.name}</td>
              <td>{p.n}</td>
              <td>{p.mean?.toPrecision(5) ?? "N/A"}</td>
              <td>{p.sd?.toPrecision(5) ?? "N/A"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
