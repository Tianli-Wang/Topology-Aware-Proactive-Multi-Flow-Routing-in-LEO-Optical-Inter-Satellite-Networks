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
  const low = Math.min(0, ...valid.map((p) => p.mean - (p.sd ?? 0))),
    high = Math.max(0, ...valid.map((p) => p.mean + (p.sd ?? 0)));
  const x = (v: number) =>
    120 + (460 * (v - low)) / (high === low ? 1 : high - low);
  return (
    <>
      <select value={metric} onChange={(e) => setMetric(e.target.value)}>
        {keys.map((k) => (
          <option key={k}>{k}</option>
        ))}
      </select>
      <svg
        viewBox={`0 0 620 ${35 + points.length * 42}`}
        role="img"
        aria-label="跨种子均值和一个标准差"
        style={{ maxWidth: 760, width: "100%" }}
      >
        {points.map((p, i) => (
          <g key={p.name} transform={`translate(0,${32 + i * 42})`}>
            <title>
              {p.name} · {p.mean ?? "N/A"} ± {p.sd ?? "N/A"} · n={p.n}
            </title>
            <text fill="#bbcbde" y="4">
              {p.name}
            </text>
            {Number.isFinite(p.mean) && (
              <>
                {Number.isFinite(p.sd) && (
                  <rect
                    x={x(p.mean - p.sd)}
                    y="-5"
                    width={x(p.mean + p.sd) - x(p.mean - p.sd)}
                    height="10"
                    fill="#315871"
                  />
                )}
                <circle cx={x(p.mean)} r="5" fill="#61d5da" />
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
    </>
  );
}
