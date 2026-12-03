import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { apiBase } from "./Target";
import {
  delayTrend,
  metricNotes,
  trainingTrend,
  type Point,
} from "./metricTrend";

type Row = Record<string, unknown>;
const primary = [
  ["mean_reward", "Mean Reward"],
  ["explained_variance", "Explained Variance"],
  ["value_loss", "Value Loss"],
  ["entropy", "Entropy"],
  ["approx_kl", "Approx KL"],
];

function Tile({
  title,
  points,
  delay = false,
  empty,
  metric,
  comparable = [],
}: {
  title: string;
  points: Point[];
  delay?: boolean;
  empty?: string;
  metric?: string;
  comparable?: { update: number; ms: number }[];
}) {
  const element = useRef<HTMLDivElement>(null),
    chart = useRef<echarts.ECharts | null>(null);
  const [visible, setVisible] = useState(false);
  // 只为进入视口的图分配 Canvas；已有图只更新数据，避免实时刷新时反复重建。
  useEffect(() => {
    if (!element.current) return;
    const observer = new IntersectionObserver(
      (entries) => setVisible(entries[0].isIntersecting),
      { rootMargin: "160px" },
    );
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!visible || !element.current) return;
    const c = echarts.init(element.current);
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(element.current);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, [visible]);
  useEffect(() => {
    if (!visible) return;
    chart.current?.setOption({
      animation: false,
      grid: { left: 62, right: 16, top: 14, bottom: 42 },
      textStyle: { color: "#adc5df" },
      tooltip: { trigger: "axis", confine: true },
      xAxis: {
        type: delay ? "time" : "value",
        name: delay ? "评估完成时间" : "Update",
        nameLocation: "middle",
        nameGap: 24,
        min: "dataMin",
        max: "dataMax",
        minInterval: delay ? undefined : 1,
      },
      yAxis: {
        type: "value",
        scale: true,
        splitNumber: 3,
        splitLine: { lineStyle: { color: "#293649" } },
      },
      series: [
        {
          type: delay ? "scatter" : "line",
          showSymbol: points.length === 1,
          symbolSize: delay ? 9 : 5,
          data: points,
          itemStyle: { color: delay ? "#f4bb72" : "#65d7df" },
          lineStyle: { width: 2 },
        },
      ],
    });
  }, [visible, points, delay]);
  const last = points.at(-1)?.[1];
  const verdict = metric
    ? delay
      ? delayTrend(comparable, points)
      : trainingTrend(metric, points)
    : null;
  return (
    <div className="metric-tile">
      <header>
        <h3>{title}</h3>
        <b>
          {last != null
            ? last.toLocaleString(undefined, { maximumSignificantDigits: 5 }) +
              (delay ? " ms" : "")
            : "—"}
        </b>
      </header>
      <div className="metric-body">
        <div className="metric-plot" ref={element} />
        {!points.some((p) => p[1] != null) && (
          <span>{empty ?? "等待训练指标"}</span>
        )}
      </div>
      {verdict && (
        <footer className="metric-verdict" title={metricNotes[metric!]}>
          <strong data-tone={verdict.tone}>{verdict.label}</strong>
          <small>{verdict.note}</small>
          <small>{metricNotes[metric!]}</small>
        </footer>
      )}
    </div>
  );
}

export function MetricGrid({
  rows,
  evaluations,
  runId,
}: {
  rows: Row[];
  evaluations?: Point[];
  runId?: string;
}) {
  const [evalRows, setEval] = useState<Point[]>([]),
    [comparable, setComparable] = useState<{ update: number; ms: number }[]>(
      [],
    ),
    [error, setError] = useState(false);
  useEffect(() => {
    setEval([]);
    setComparable([]);
    setError(false);
    if (!runId) return;
    let live = true,
      timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const r = await fetch(apiBase + "evaluations");
        if (!r.ok) throw Error();
        const jobs = await r.json(),
          points: Point[] = [];
        const observations: {
          protocol: string;
          update: number;
          ms: number;
          ended: number;
        }[] = [];
        for (const j of jobs) {
          if (j.run_id !== runId || j.status !== "COMPLETED") continue;
          const value = j.summary?.find(
            (s: Row) => s.method === "MAPPO",
          )?.mean_end_to_end_seconds_mean;
          if (Number.isFinite(value) && Number.isFinite(j.ended)) {
            points.push([j.ended * 1000, value * 1000]);
            if (j.evaluation_protocol && Number.isInteger(j.checkpoint_update))
              observations.push({
                protocol: j.evaluation_protocol,
                update: j.checkpoint_update,
                ms: value * 1000,
                ended: j.ended,
              });
          }
        }
        if (live) {
          // 以最新有效评估的协议为准，并按模型 Update 而非报告完成时间比较。
          observations.sort((a, b) => a.ended - b.ended);
          const protocol = observations.at(-1)?.protocol;
          const byUpdate = new Map(
            observations
              .filter((o) => o.protocol === protocol)
              .map((o) => [o.update, o]),
          );
          setComparable(
            [...byUpdate.values()].sort((a, b) => a.update - b.update),
          );
          setEval(points.sort((a, b) => a[0] - b[0]));
          setError(false);
        }
      } catch {
        if (live) setError(true);
      } finally {
        if (live) timer = setTimeout(refresh, 5000);
      }
    }
    refresh();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [runId]);
  const series = useMemo(() => {
    const keys = new Set(primary.map(([key]) => key));
    for (const row of rows)
      for (const [key, value] of Object.entries(row))
        if (
          Number.isFinite(value) &&
          !["update", "steps", "num_workers", "environment_time"].includes(key)
        )
          keys.add(key);
    return [...keys].map((key) => ({
      key,
      title: primary.find(([k]) => k === key)?.[1] ?? key,
      points: rows
        .filter((r) => Number.isFinite(r.update))
        .map(
          (r) => [r.update, Number.isFinite(r[key]) ? r[key] : null] as Point,
        ),
    }));
  }, [rows]);
  return (
    <>
      <div className="metric-grid" aria-label="核心训练与评估指标">
        {series.slice(0, 5).map((s) => (
          <Tile key={s.key} title={s.title} points={s.points} metric={s.key} />
        ))}
        <Tile
          title="Evaluation E2E Delay"
          points={evaluations ?? evalRows}
          delay
          metric="evaluation_delay"
          comparable={comparable}
          empty={error ? "评估数据读取失败" : "暂无有效的独立评估时延"}
        />
      </div>
      {series.length > 5 && (
        <details open>
          <summary>其他训练指标</summary>
          <div className="metric-grid">
            {series.slice(5).map((s) => (
              <Tile key={s.key} title={s.title} points={s.points} />
            ))}
          </div>
        </details>
      )}
    </>
  );
}
