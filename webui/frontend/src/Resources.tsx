/** 系统指标均来自后端采样。按卡展示整卡显存，进程表单独列出主存 RSS。 */
export function Resources({ data }: { data: any }) {
  if (!data?.memory) return <section>正在读取资源采样…</section>;
  const gib = (n: number) => (n / 2 ** 30).toFixed(1) + " GiB";
  return (
    <>
      <div className="cards">
        {Object.entries({
          CPU: data.cpu + " %",
          系统内存: gib(data.memory.used) + " / " + gib(data.memory.total),
          Swap: gib(data.swap.used),
          磁盘可用: gib(data.disk.free),
        }).map(([label, v]) => (
          <div key={label}>
            <small>{label}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      <section>
        <h2>CPU 各核心</h2>
        <div className="cores">
          {data.cores.map((v: number, i: number) => (
            <label key={i}>
              CPU {i} · {v}% <progress value={v} max={100} />
            </label>
          ))}
        </div>
      </section>
      <section>
        <h2>GPU 设备</h2>
        {!data.gpus.length && <p>未采集到 NVML 设备数据</p>}
        {data.gpus.map((g: any) => (
          <p key={g.index}>
            {g.index} · {g.name} · {g.util}% · 整卡显存 {g.used_mb.toFixed(0)} /{" "}
            {g.total_mb.toFixed(0)} MiB · {g.temperature} °C · {g.watts} W
          </p>
        ))}
      </section>
      <section>
        <h2>训练进程及 Worker</h2>
        <table>
          <thead>
            <tr>
              <th>PID</th>
              <th>角色</th>
              <th>进程显存 (MiB)</th>
              <th>RSS (MiB)</th>
              <th>CPU 时间 (s)</th>
            </tr>
          </thead>
          <tbody>
            {data.processes.map((p: any) => (
              <tr key={p.pid}>
                <td>{p.pid}</td>
                <td>{p.role}</td>
                <td>{p.gpu_memory_mb?.toFixed(1) ?? "N/A"}</td>
                <td>{p.rss_mb.toFixed(1)}</td>
                <td>{p.cpu_seconds.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
export function Diagnostics({ rows }: { rows: any[] }) {
  // 仅报告滑窗中的可观测现象；阈值用于显示，不参与训练决策。
  const tail = rows.slice(-5),
    alerts: string[] = [];
  if (
    tail.length === 5 &&
    tail.every((x) => Math.abs(x.metrics.explained_variance) < 0.02)
  )
    alerts.push("连续五轮 |Explained Variance| < 0.02");
  if (tail.length && tail.at(-1).metrics.actor_tanh_sat_ratio > 0.9)
    alerts.push("最新 Actor tanh 饱和比例超过 90%");
  if (tail.some((x) => x.metrics.approx_kl > 0.1))
    alerts.push("最近五轮内 Approx KL 出现大于 0.1 的观测值");
  if (tail.some((x) => x.metrics.gradient_norm === 0))
    alerts.push("最近五轮内出现零梯度范数");
  return alerts.length ? (
    <section>
      <h2>训练诊断</h2>
      {alerts.map((a) => (
        <p key={a}>{a}</p>
      ))}
      <small>提示阈值仅用于观察，原因需要结合采样分布与优化日志判断。</small>
    </section>
  ) : null;
}
