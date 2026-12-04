import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  api,
  download,
  METRIC_CATEGORIES,
  METRIC_KEYS,
  METRIC_META,
  type Dict,
} from "./studioApi";

/**
 * 交互式训练指标曲线图。
 * 保持单个 ECharts 实例生命周期与组件一致，仅在数据或配置变化时增量 setOption，
 * 并通过 dataZoom 事件记忆缩放区间，避免实时更新时闪屏或丢失视野。
 */
export function TrainingChart({
  rows,
  runs,
  current,
}: {
  rows: Dict[];
  runs: Dict[];
  current: string;
}) {
  const [comparison, setComparison] = useState(""),
    [other, setOther] = useState<Dict[]>([]),
    [metric, setMetric] = useState("mean_reward"),
    [axis, setAxis] = useState("update"),
    [smooth, setSmooth] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const zoomRef = useRef<{ start: number; end: number }>({ start: 0, end: 100 });

  useEffect(() => {
    let active = true;
    setOther([]);
    if (comparison && comparison !== current) {
      api("runs/" + comparison + "/metrics")
        .then((v) => {
          if (active) {
            setOther(v.filter((r: Dict) => r.event === "update_completed"));
          }
        })
        .catch(() => {
          if (active) setComparison("");
        });
    }
    return () => {
      active = false;
    };
  }, [comparison, current]);

  // 当切换横轴类型或对比实验变化时重置缩放范围，避免不同尺度坐标轴沿用旧视窗。
  useEffect(() => {
    zoomRef.current = { start: 0, end: 100 };
  }, [axis, current]);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = echarts.init(containerRef.current, "dark");
    chartRef.current = chart;
    chart.on("dataZoom", () => {
      const opt: any = chart.getOption();
      const dz = opt?.dataZoom?.[0];
      if (dz && typeof dz.start === "number" && typeof dz.end === "number") {
        zoomRef.current = { start: dz.start, end: dz.end };
      }
    });
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(containerRef.current);
    return () => {
      resize.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  const availableMetrics = useMemo(() => {
    const discovered = new Set([
      ...METRIC_KEYS,
      ...rows.flatMap((r) =>
        Object.keys(r.metrics || {}).filter((k) => typeof r.metrics[k] === "number"),
      ),
    ]);
    return [...discovered];
  }, [rows]);

  const currentRunName = runs.find((r) => r.id === current)?.name || "当前实验";
  const compRunName =
    runs.find((r) => r.id === comparison)?.name || comparison.slice(0, 8);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;

    const rawData = (source: Dict[]) =>
      source.map((r) => [
        axis === "timestamp" ? r.timestamp * 1000 : r[axis],
        Number.isFinite(r.metrics?.[metric]) ? r.metrics[metric] : null,
      ]);

    // 缺失采样保留断点，移动平均仅统计窗口内真实的有限数值。
    const smoothData = (source: Dict[]) =>
      source.map((r, i) => {
        const v = source
          .slice(Math.max(0, i - 4), i + 1)
          .map((q) => q.metrics?.[metric])
          .filter(Number.isFinite);
        return [
          axis === "timestamp" ? r.timestamp * 1000 : r[axis],
          v.length ? v.reduce((a, b) => a + b, 0) / v.length : null,
        ];
      });

    const axisLabel =
      axis === "update"
        ? "Update 轮次"
        : axis === "environment_steps"
          ? "环境步数"
          : "时间";
    const metricTitle = METRIC_META[metric]?.label
      ? `${METRIC_META[metric].label} (${metric})`
      : metric;

    const series: echarts.SeriesOption[] = [];
    if (smooth) {
      series.push({
        name: `${currentRunName} · 原始`,
        type: "line",
        data: rawData(rows),
        showSymbol: false,
        lineStyle: { width: 1, opacity: 0.3, color: "#58d6e2" },
        itemStyle: { color: "#58d6e2" },
      });
      series.push({
        name: `${currentRunName} · 5轮均值`,
        type: "line",
        data: smoothData(rows),
        showSymbol: rows.length <= 2,
        lineStyle: { width: 2.2, color: "#58d6e2" },
        itemStyle: { color: "#58d6e2" },
      });
    } else {
      series.push({
        name: `${currentRunName} · ${metricTitle}`,
        type: "line",
        data: rawData(rows),
        showSymbol: rows.length <= 2,
        lineStyle: { width: 2, color: "#58d6e2" },
        itemStyle: { color: "#58d6e2" },
      });
    }

    if (comparison && comparison !== current) {
      series.push({
        name: smooth ? `${compRunName} · 5轮均值` : compRunName,
        type: "line",
        data: smooth ? smoothData(other) : rawData(other),
        showSymbol: other.length <= 2,
        lineStyle: { width: 2, color: "#f9b069" },
        itemStyle: { color: "#f9b069" },
      });
    }

    chart.setOption(
      {
        animation: false,
        backgroundColor: "transparent",
        color: ["#58d6e2", "#f9b069"],
        tooltip: {
          trigger: "axis",
          backgroundColor: "#0e1726",
          borderColor: "#33445d",
        },
        legend: { top: 4, textStyle: { color: "#c2d4eb" } },
        grid: { left: 74, right: 26, top: 42, bottom: 56 },
        dataZoom: [
          { type: "inside", start: zoomRef.current.start, end: zoomRef.current.end },
          {
            type: "slider",
            height: 18,
            bottom: 8,
            start: zoomRef.current.start,
            end: zoomRef.current.end,
          },
        ],
        toolbox: { feature: { saveAsImage: { title: "保存图片" } } },
        xAxis: {
          type: axis === "timestamp" ? "time" : "value",
          name: axisLabel,
          nameLocation: "middle",
          nameGap: 26,
          splitLine: { lineStyle: { color: "#1e2c40" } },
        },
        yAxis: {
          type: "value",
          scale: true,
          splitLine: { lineStyle: { color: "#1e2c40" } },
        },
        series,
      },
      { notMerge: true },
    );
  }, [rows, other, metric, axis, smooth, comparison, current, currentRunName, compRunName]);

  return (
    <section>
      <div className="section-head">
        <div>
          <h2>交互式训练曲线对比</h2>
          <small>支持滚轮/滑块缩放与跨实验同指标对比</small>
        </div>
        <div className="tools">
          <select
            aria-label="对比实验"
            value={comparison}
            onChange={(e) => setComparison(e.target.value)}
          >
            <option value="">选择对比实验</option>
            {runs
              .filter((r) => r.id !== current)
              .map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name} · {r.id.slice(0, 8)}
                </option>
              ))}
          </select>
          <select
            aria-label="纵轴指标"
            value={metric}
            onChange={(e) => setMetric(e.target.value)}
          >
            {METRIC_CATEGORIES.filter((c) => c.key !== "all").map((cat) => {
              const items = availableMetrics.filter(
                (k) => (METRIC_META[k]?.category ?? "flow") === cat.key,
              );
              if (!items.length) return null;
              return (
                <optgroup key={cat.key} label={cat.label}>
                  {items.map((k) => (
                    <option key={k} value={k}>
                      {METRIC_META[k] ? `${METRIC_META[k].label} (${k})` : k}
                    </option>
                  ))}
                </optgroup>
              );
            })}
          </select>
          <select
            aria-label="横轴维度"
            value={axis}
            onChange={(e) => setAxis(e.target.value)}
          >
            <option value="update">横轴: Update</option>
            <option value="environment_steps">横轴: Environment Steps</option>
            <option value="timestamp">横轴: 实际时间</option>
          </select>
          <label className="check-pill">
            <input
              type="checkbox"
              checked={smooth}
              onChange={(e) => setSmooth(e.target.checked)}
            />
            5 轮均值
          </label>
          <button
            type="button"
            className="btn-sm"
            onClick={() =>
              download(
                `curve-${metric}.csv`,
                [
                  "run_id,update,environment_steps,timestamp," + metric,
                  ...[...rows, ...other].map((r) =>
                    [
                      r.run_id,
                      r.update,
                      r.environment_steps,
                      r.timestamp,
                      r.metrics?.[metric] ?? "",
                    ].join(","),
                  ),
                ].join("\n"),
              )
            }
          >
            导出 CSV
          </button>
          <button
            type="button"
            className="btn-sm"
            onClick={() => {
              // 在离屏 SVG 渲染器中复用当前坐标轴与图例配置，保留矢量文字和线条。
              const original = chartRef.current;
              if (!original) return;
              const vector = echarts.init(document.createElement("div"), "dark", {
                renderer: "svg",
                width: 1000,
                height: 420,
              });
              vector.setOption({ ...original.getOption(), animation: false });
              download(`curve-${metric}.svg`, vector.renderToSVGString(), "image/svg+xml");
              vector.dispose();
            }}
          >
            导出 SVG
          </button>
          <button
            type="button"
            className="btn-sm"
            onClick={() =>
              download("metrics.json", JSON.stringify(rows, null, 2), "application/json")
            }
          >
            导出 JSON
          </button>
        </div>
      </div>
      {!rows.length && <p className="muted-note">等待首个 Update 完成后绘制曲线</p>}
      <div ref={containerRef} style={{ height: 340 }} />
    </section>
  );
}
