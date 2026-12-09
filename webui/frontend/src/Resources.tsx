/** 系统指标均来自后端采样。按卡展示整卡显存，进程表单独列出主存 RSS。 */
export function Resources({ data }: { data: any }) {
  if (!data?.memory) return <section>正在读取资源采样…</section>;
  const gib = (n: number) => (n / 2 ** 30).toFixed(1) + " GiB";
  const memPct = Math.round((data.memory.used / (data.memory.total || 1)) * 100);
  const swapPct = data.swap.total
    ? Math.round((data.swap.used / data.swap.total) * 100)
    : 0;
  const diskPct = data.disk.total
    ? Math.round((data.disk.used / data.disk.total) * 100)
    : 0;
  const temp = data.cpu_temp ?? {};
  const packageTemp = typeof temp.package === "number" ? temp.package : null;
  const coreTemps: unknown[] = Array.isArray(temp.cores) ? temp.cores : [];
  const socketTemps: { label: string; value: number }[] = Array.isArray(temp.packages)
    ? temp.packages
    : [];

  return (
    <>
      <div className="cards">
        <div>
          <small>CPU 总利用率</small>
          <strong>{data.cpu.toFixed(1)} %</strong>
          <progress value={data.cpu} max={100} />
        </div>
        <div>
          <small>
            CPU 温度
            {temp.source && temp.source !== "unavailable" ? ` · ${temp.source}` : ""}
          </small>
          <strong>{packageTemp === null ? "不可用" : `${packageTemp.toFixed(1)} °C`}</strong>
          {socketTemps.length ? (
            <small>
              {socketTemps
                .map((p) => `${p.label.replace(/\s*temperature$/i, "")} ${p.value.toFixed(1)} °C`)
                .join(" · ")}
            </small>
          ) : null}
          {packageTemp === null ? (
            <p className="muted-note">当前主机未提供 CPU 温度传感器</p>
          ) : (
            <progress value={Math.min(100, Math.max(0, packageTemp))} max={100} />
          )}
        </div>
        <div>
          <small>系统内存 ({memPct}%)</small>
          <strong>
            {gib(data.memory.used)} / {gib(data.memory.total)}
          </strong>
          <progress value={memPct} max={100} />
        </div>
        <div>
          <small>Swap 交换分区 ({swapPct}%)</small>
          <strong>
            {gib(data.swap.used)} / {gib(data.swap.total)}
          </strong>
          <progress value={swapPct} max={100} />
        </div>
        <div>
          <small>磁盘可用（已用 {diskPct}%）</small>
          <strong>{gib(data.disk.free)}</strong>
          <progress value={diskPct} max={100} />
        </div>
      </div>

      <section>
        <div className="section-head">
          <h2>GPU 设备</h2>
          <small>{data.gpus.length ? `共 ${data.gpus.length} 块 NVML 设备` : "无 NVML GPU"}</small>
        </div>
        {!data.gpus.length && (
          <p className="muted-note">未采集到 NVML 设备数据（当前主机仅使用 CPU 或未安装 pynvml）</p>
        )}
        <div className="gpu-grid">
          {data.gpus.map((g: any) => {
            const vramPct = Math.round((g.used_mb / (g.total_mb || 1)) * 100);
            const procCount = g.compute_processes?.length ?? 0;
            return (
              <div key={g.index} className="gpu-card">
                <div className="section-head">
                  <strong>
                    GPU {g.index} · {g.name}
                  </strong>
                  <span className={`pill-tag ${procCount === 0 && g.used_mb <= 256 ? "tone-ok" : ""}`}>
                    {procCount === 0 && g.used_mb <= 256 ? "空闲可用" : `${procCount} 个计算进程`}
                  </span>
                </div>
                <div className="gpu-bars">
                  <label>
                    计算利用率 {g.util}%
                    <progress value={g.util} max={100} />
                  </label>
                  <label>
                    整卡显存 {g.used_mb.toFixed(0)} / {g.total_mb.toFixed(0)} MiB ({vramPct}%)
                    <progress value={vramPct} max={100} />
                  </label>
                </div>
                <div className="gpu-foot">
                  <span>温度 {g.temperature} °C</span>
                  <span>功耗 {g.watts.toFixed(1)} W</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <section>
        <div className="section-head">
          <h2>CPU 各核心负载</h2>
          <small>
            共 {data.cores.length} 逻辑核心
            {coreTemps.length ? ` · 已采集 ${coreTemps.length} 路温度` : ""}
          </small>
        </div>
        <div className="cores">
          {data.cores.map((v: number, i: number) => (
            <label key={i} className="core-cell">
              <span>
                CPU {i} <b>{v.toFixed(0)}%</b>
                {typeof coreTemps[i] === "number" ? (
                  <b> · {(coreTemps[i] as number).toFixed(1)} °C</b>
                ) : null}
              </span>
              <progress value={v} max={100} />
            </label>
          ))}
        </div>
      </section>

      <section>
        <h2>训练进程及 Worker</h2>
        {!data.processes.length ? (
          <p className="muted-note">当前无 Studio 托管的活跃训练进程</p>
        ) : (
          <div className="table-scroll">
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
                    <td className="mono-cell">{p.pid}</td>
                    <td>{p.role}</td>
                    <td className="mono-cell">{p.gpu_memory_mb?.toFixed(1) ?? "N/A"}</td>
                    <td className="mono-cell">{p.rss_mb.toFixed(1)}</td>
                    <td className="mono-cell">{p.cpu_seconds.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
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
    alerts.push("连续五轮 |Explained Variance| < 0.02，Critic 尚未充分解释回报方差");
  if (tail.length && tail.at(-1).metrics.actor_tanh_sat_ratio > 0.9)
    alerts.push("最新 Actor tanh 饱和比例超过 90%，需关注梯度与策略探索空间");
  if (tail.some((x) => x.metrics.approx_kl > 0.1))
    alerts.push("最近五轮内 Approx KL 出现大于 0.1 的观测值，策略单步变动偏大");
  if (tail.some((x) => x.metrics.gradient_norm === 0))
    alerts.push("最近五轮内出现零梯度范数，请排查优势方差或批次有效样本数");
  return alerts.length ? (
    <section className="diag-box">
      <h2>训练诊断提示</h2>
      <ul>
        {alerts.map((a) => (
          <li key={a}>{a}</li>
        ))}
      </ul>
      <small>提示阈值仅用于观察，原因需要结合采样分布与优化日志判断。</small>
    </section>
  ) : null;
}
