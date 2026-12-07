import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { apiBase } from "./Target";
import {
  METRIC_CATEGORIES,
  METRIC_META,
  type MetricCategory,
} from "./studioApi";
import {
  delayTrend,
  metricNotes,
  trainingTrend,
  type Point,
} from "./metricTrend";

type Row = Record<string, unknown>;
const primary = [
  ["mean_reward", "每决策事件平均训练回报"],
  ["raw_cost_per_physical_s", "原始成本 / 物理秒"],
  ["explained_variance", "Explained Variance"],
  ["value_loss", "Value Loss"],
  ["entropy", "Entropy"],
  ["approx_kl", "Approx KL"],
];

function BreakdownTile({ rows }: { rows: Row[] }) {
  const element = useRef<HTMLDivElement>(null),
    chart = useRef<echarts.ECharts | null>(null);
  const [visible, setVisible] = useState(false);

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

  const seriesData = useMemo(() => {
    const valid = rows.filter((r) => Number.isFinite(r.update));
    const pick = (key: string) =>
      valid.map(
        (r) =>
          [
            Number(r.update),
            typeof r[key] === "number" && Number.isFinite(r[key]) ? Number(r[key]) : null,
          ] as Point,
      );
    return {
      waiting: pick("waiting_per_physical_s"),
      interruption: pick("interruption_per_physical_s"),
      swPenalty: pick("non_exempt_switch_penalty_per_physical_s"),
    };
  }, [rows]);

  useEffect(() => {
    if (!visible) return;
    chart.current?.setOption({
      animation: false,
      grid: { left: 58, right: 14, top: 28, bottom: 40 },
      textStyle: { color: "#adc5df" },
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: "#0e1726",
        borderColor: "#33445d",
      },
      legend: {
        top: 0,
        textStyle: { color: "#adc5df", fontSize: 11 },
        itemWidth: 12,
        itemHeight: 8,
      },
      xAxis: {
        type: "value",
        name: "Update",
        nameLocation: "middle",
        nameGap: 22,
        min: "dataMin",
        max: "dataMax",
        minInterval: 1,
        axisLine: { lineStyle: { color: "#2d3f55" } },
      },
      yAxis: {
        type: "value",
        scale: true,
        splitNumber: 3,
        splitLine: { lineStyle: { color: "#223042" } },
      },
      series: [
        {
          name: "等待/s",
          type: "line",
          showSymbol: seriesData.waiting.length <= 2,
          data: seriesData.waiting,
          itemStyle: { color: "#65d7df" },
          lineStyle: { width: 2 },
        },
        {
          name: "中断/s",
          type: "line",
          showSymbol: seriesData.interruption.length <= 2,
          data: seriesData.interruption,
          itemStyle: { color: "#f4bb72" },
          lineStyle: { width: 2 },
        },
        {
          name: "非豁免切换/s",
          type: "line",
          showSymbol: seriesData.swPenalty.length <= 2,
          data: seriesData.swPenalty,
          itemStyle: { color: "#fb7185" },
          lineStyle: { width: 2 },
        },
      ],
    });
  }, [visible, seriesData]);

  const lastW = seriesData.waiting.at(-1)?.[1];
  const lastI = seriesData.interruption.at(-1)?.[1];
  const lastS = seriesData.swPenalty.at(-1)?.[1];

  return (
    <div className="metric-card">
      <div className="metric-head">
        <div>
          <h3>物理秒分项成本分解</h3>
          <small>waiting / interruption / non_exempt_switch</small>
        </div>
        <strong className="metric-last">
          {lastW != null ? `${lastW.toFixed(1)} / ${(lastI ?? 0).toFixed(1)} / ${(lastS ?? 0).toFixed(2)}` : "—"}
        </strong>
      </div>
      <div className="metric-body">
        <div className="metric-plot" ref={element} />
      </div>
    </div>
  );
}

function Tile({
  title,
  subtitle,
  points,
  delay = false,
  empty,
  metric,
  comparable = [],
}: {
  title: string;
  subtitle?: string;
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
      grid: { left: 58, right: 14, top: 14, bottom: 40 },
      textStyle: { color: "#adc5df" },
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: "#0e1726",
        borderColor: "#33445d",
      },
      xAxis: {
        type: delay ? "time" : "value",
        name: delay ? "评估完成时间" : "Update",
        nameLocation: "middle",
        nameGap: 22,
        min: "dataMin",
        max: "dataMax",
        minInterval: delay ? undefined : 1,
        axisLine: { lineStyle: { color: "#2d3f55" } },
      },
      yAxis: {
        type: "value",
        scale: true,
        splitNumber: 3,
        splitLine: { lineStyle: { color: "#223042" } },
      },
      series: [
        {
          type: delay ? "scatter" : "line",
          showSymbol: points.length <= 2,
          symbolSize: delay ? 9 : 5,
          data: points,
          itemStyle: { color: delay ? "#f4bb72" : "#65d7df" },
          lineStyle: { width: 2 },
          areaStyle: delay
            ? undefined
            : {
                color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: "rgba(101, 215, 223, 0.22)" },
                  { offset: 1, color: "rgba(101, 215, 223, 0.0)" },
                ]),
              },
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
        <div className="metric-title-wrap">
          <h3>{title}</h3>
          {subtitle && <small className="metric-sub">{subtitle}</small>}
        </div>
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
    [error, setError] = useState(false),
    [category, setCategory] = useState<"all" | MetricCategory>("all"),
    [filterText, setFilterText] = useState("");

  useEffect(() => {
    setEval([]);
    setComparable([]);
    setError(false);
    if (!runId) return;
    let live = true,
      timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        // 按 run_id 精确查询评估任务，避免遍历全量实验评估目录。
        const r = await fetch(
          apiBase + "evaluations?run_id=" + encodeURIComponent(runId!),
          { cache: "no-store" },
        );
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
    return [...keys].map((key) => {
      const meta = METRIC_META[key];
      const primaryTitle = primary.find(([k]) => k === key)?.[1];
      return {
        key,
        title: primaryTitle ?? meta?.label ?? key,
        subtitle: primaryTitle ? meta?.label : key,
        category: meta?.category ?? ("flow" as MetricCategory),
        points: rows
          .filter((r) => Number.isFinite(r.update))
          .map(
            (r) => [r.update, Number.isFinite(r[key]) ? r[key] : null] as Point,
          ),
      };
    });
  }, [rows]);

  const secondary = series.slice(primary.length).filter((s) => {
    const catMatch = category === "all" || s.category === category;
    const q = filterText.trim().toLowerCase();
    const textMatch =
      !q ||
      s.key.toLowerCase().includes(q) ||
      s.title.toLowerCase().includes(q);
    return catMatch && textMatch;
  });

  return (
    <>
      <div className="metric-grid" aria-label="核心训练与评估指标">
        {series.slice(0, primary.length).map((s) => (
          <Tile
            key={s.key}
            title={s.title}
            subtitle={s.subtitle}
            points={s.points}
            metric={s.key}
          />
        ))}
        {rows.some(
          (r) =>
            Number.isFinite(r.waiting_per_physical_s) ||
            Number.isFinite(r.interruption_per_physical_s),
        ) && <BreakdownTile rows={rows} />}
        <Tile
          title="Evaluation E2E Delay"
          subtitle="独立评估端到端时延"
          points={evaluations ?? evalRows}
          delay
          metric="evaluation_delay"
          comparable={comparable}
          empty={error ? "评估数据读取失败" : "暂无有效的独立评估时延"}
        />
      </div>
      {series.length > primary.length && (
        <details className="secondary-metrics">
          <summary>
            <span>展开其他诊断指标（共 {series.length - primary.length} 项）</span>
            <small>默认折叠以保持视野聚焦，点击按类别筛选查看</small>
          </summary>
          <div className="secondary-toolbar">
            <div className="pill-tabs" role="tablist">
              {METRIC_CATEGORIES.map((c) => (
                <button
                  key={c.key}
                  type="button"
                  className={category === c.key ? "pill active" : "pill"}
                  onClick={() => setCategory(c.key)}
                >
                  {c.label}
                </button>
              ))}
            </div>
            <input
              type="search"
              placeholder="筛选指标名称或键…"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
            />
          </div>
          <div className="metric-grid">
            {secondary.map((s) => (
              <Tile
                key={s.key}
                title={s.title}
                subtitle={s.subtitle}
                points={s.points}
              />
            ))}
          </div>
        </details>
      )}
    </>
  );
}
