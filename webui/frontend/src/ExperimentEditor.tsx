import React, { useEffect, useState } from "react";
import { ConfigSection } from "./ConfigSection";
import { Button } from "./components/ui/button";
import { api, download, FIELD_META, type Dict } from "./studioApi";

/** 可空数值/普通数值文本草稿输入框，确保输入小数或清空时不出现 NaN。 */
function EditorNumberInput({
  fieldKey,
  value,
  nullable = false,
  onCommit,
}: {
  fieldKey: string;
  value: number | null;
  nullable?: boolean;
  onCommit: (next: number | null) => void;
}) {
  const toText = (v: number | null) =>
    v === null || v === undefined ? "" : Number.isFinite(v) ? String(v) : "";
  const [draft, setDraft] = useState(toText(value));
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    setDraft(toText(value));
    setInvalid(false);
  }, [value]);

  return (
    <input
      aria-label={fieldKey}
      type="text"
      inputMode="decimal"
      placeholder={nullable ? "留空跟随 Actor 学习率" : undefined}
      className={invalid ? "input-invalid" : ""}
      value={draft}
      onChange={(e) => {
        const text = e.target.value;
        setDraft(text);
        if (text.trim() === "") {
          if (nullable) {
            setInvalid(false);
            e.target.setCustomValidity("");
            onCommit(null);
          } else {
            setInvalid(true);
            e.target.setCustomValidity("请输入有效数值");
          }
          return;
        }
        if (text === "-" || text.endsWith(".")) {
          setInvalid(true);
          e.target.setCustomValidity("请输入完整数值");
          return;
        }
        const n = Number(text);
        if (Number.isFinite(n)) {
          setInvalid(false);
          e.target.setCustomValidity("");
          onCommit(n);
        } else {
          setInvalid(true);
          e.target.setCustomValidity("请输入有效数值");
        }
      }}
      onBlur={() => {
        if (invalid) {
          setDraft(toText(value));
          setInvalid(false);
        }
      }}
    />
  );
}

/**
 * 新建实验配置表单。
 * 保持核心训练/场景参数默认展开，PPO/Model/Environment/Scenario 高级参数可按需展开，
 * 并严格维持 Playwright 验收所需的 `aria-label` 与 `<label>` DOM 文本顺序。
 */
export function ExperimentEditor({
  initialSpec,
  created,
  notify,
}: {
  initialSpec?: Dict | null;
  created: (run: Dict, autoStart: boolean) => void;
  notify: (text: string, tone?: "info" | "success" | "error") => void;
}) {
  const [templates, setTemplates] = useState<Dict>({}),
    [localKeys, setLocalKeys] = useState<string[]>([]),
    [templateKey, setTemplateKey] = useState(""),
    [spec, set] = useState<Dict>(),
    [err, error] = useState(""),
    [busy, setBusy] = useState(false),
    [gpus, setGpus] = useState<Dict[]>([]),
    [showAdvanced, setShowAdvanced] = useState(false),
    [jsonKey, reset] = useState(0);

  function load(s: Dict, key = "") {
    set(structuredClone(s));
    setTemplateKey(key);
    reset((n) => n + 1);
    error("");
  }

  useEffect(() => {
    const savedLocal = JSON.parse(localStorage.getItem("studio.templates") || "{}");
    setLocalKeys(Object.keys(savedLocal));
    api("config/templates")
      .then((t) => {
        const all = { ...t, ...savedLocal };
        setTemplates(all);
        if (initialSpec) {
          load(initialSpec, "");
        } else {
          // 旧版后端可能尚未部署 medium，此时仍可打开双流模板。
          const initialKey = t.medium ? "medium" : "v12_gate2_two_flow";
          load(all[initialKey], initialKey);
        }
      })
      .catch((e) => error(String(e)));

    // 异步采样一次 GPU 列表，用于辅助填写 gpu_devices，不阻塞表单加载。
    api("system/resources")
      .then((res) => setGpus(Array.isArray(res?.gpus) ? res.gpus : []))
      .catch(() => {});
  }, [initialSpec]);

  async function submitForm(autoStart: boolean) {
    if (!spec) return;
    setBusy(true);
    error("");
    try {
      const r = await api("runs", spec);
      if (autoStart) {
        await api("runs/" + r.id + "/start", {});
      }
      const latest = await api("runs/" + r.id);
      notify(
        autoStart ? `已创建并提交启动：${latest.name}` : `已创建排队任务：${latest.name}`,
        "success",
      );
      created(latest, autoStart);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      error(msg);
      notify(msg, "error");
    } finally {
      setBusy(false);
    }
  }

  if (!spec) return <p className="muted-note">{err || "正在读取配置模板…"}</p>;

  function input(group: string, k: string, v: any) {
    function change(value: any) {
      set((s) =>
        group
          ? { ...s, [group]: { ...s![group], [k]: value } }
          : { ...s, [k]: value },
      );
    }
    const meta = FIELD_META[k];
    const choices: Record<string, string[]> = {
      arch: ["r3_hetero", "r2_attention"],
      clip_mode: ["per_flow", "joint"],
      order_mode: ["random", "arrival", "reverse"],
      device: ["cpu", "cuda", "auto"],
      compact_graph: ["auto", "true", "false"],
    };
    if (choices[k])
      return (
        <label key={k} className="field-item" title={meta?.hint}>
          {/* 保持 code 在 DOM 首位，兼容 Playwright `hasText: /^device/` 匹配 */}
          <code className="field-key">{k}</code>
          {meta && <span className="field-zh">{meta.zh}</span>}
          <select
            aria-label={k}
            value={v === null ? "auto" : String(v)}
            onChange={(e) =>
              change(
                k === "compact_graph"
                  ? e.target.value === "auto"
                    ? null
                    : e.target.value === "true"
                  : e.target.value,
              )
            }
          >
            {choices[k].map((item) => (
              <option key={item}>{item}</option>
            ))}
          </select>
        </label>
      );

    if (k === "ablate_share" || k === "ablate_port")
      return (
        <label key={k} className="field-item field-check" title={meta?.hint}>
          <code className="field-key">
            {k === "ablate_share" ? "GNN Share" : "GNN Port"}
          </code>
          {meta && <span className="field-zh">{meta.zh}</span>}
          <input
            aria-label={k}
            type="checkbox"
            checked={!v}
            onChange={(e) => change(!e.target.checked)}
          />
        </label>
      );

    if (typeof v === "boolean")
      return (
        <label key={k} className="field-item field-check" title={meta?.hint}>
          <code className="field-key">{k}</code>
          {meta && <span className="field-zh">{meta.zh}</span>}
          <input
            aria-label={k}
            type="checkbox"
            checked={v}
            onChange={(e) => change(e.target.checked)}
          />
        </label>
      );

    const isNullableNum = k === "critic_learning_rate";
    const isNumber = typeof v === "number" || isNullableNum;

    return (
      <label
        key={k}
        className={`field-item ${k === "description" || k === "experiment_name" ? "field-span2" : ""}`}
        title={meta?.hint}
      >
        <code className="field-key">{k}</code>
        {meta && <span className="field-zh">{meta.zh}</span>}
        {isNumber ? (
          <EditorNumberInput
            fieldKey={k}
            value={v}
            nullable={isNullableNum}
            onCommit={change}
          />
        ) : (
          <input
            aria-label={k}
            value={v ?? ""}
            type="text"
            placeholder={k === "gpu_devices" ? "如 0 或 0,1，留空自动" : undefined}
            onChange={(e) => change(e.target.value)}
          />
        )}
      </label>
    );
  }

  const totalSteps =
    spec.num_workers * spec.training.rollout_steps * spec.training.updates;
  const hasWarmup =
    (spec.training.warmup_seconds ?? 0) > 0 ||
    (spec.training.bc_warmup_steps ?? 0) > 0 ||
    (spec.training.critic_warmup_updates ?? 0) > 0;

  return (
    <form
      className="editor-form"
      onSubmit={(e) => {
        e.preventDefault();
        submitForm(true);
      }}
    >
      <section className="template-bar">
        <div className="section-head">
          <div>
            <h2>模板与配置导入</h2>
            <small>选择预设实验模板，或导入/保存浏览器本地自定义配置</small>
          </div>
          <div className="tools">
            <select
              aria-label="配置模板"
              value={templateKey}
              onChange={(e) => load(templates[e.target.value], e.target.value)}
            >
              <option disabled value="">
                选择配置模板
              </option>
              {Object.keys(templates).map((k) => (
                <option key={k} value={k}>
                  {localKeys.includes(k) ? `[本地] ${k}` : k}
                </option>
              ))}
            </select>
            {localKeys.includes(templateKey) && (
              <button
                type="button"
                className="btn-danger btn-sm"
                onClick={() => {
                  const saved = JSON.parse(
                    localStorage.getItem("studio.templates") || "{}",
                  );
                  delete saved[templateKey];
                  localStorage.setItem("studio.templates", JSON.stringify(saved));
                  const nextTemplates = { ...templates };
                  delete nextTemplates[templateKey];
                  setTemplates(nextTemplates);
                  setLocalKeys(Object.keys(saved));
                  setTemplateKey("");
                  notify(`已删除本地模板 ${templateKey}`, "info");
                }}
              >
                删除本地模板
              </button>
            )}
            <label className="file-btn">
              导入 JSON
              <input
                type="file"
                accept=".json"
                onChange={async (e) => {
                  try {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const v = JSON.parse(await file.text());
                    if (!v.training || !v.scenario || !v.environment)
                      throw Error("缺少 training、scenario 或 environment");
                    load({ ...spec, ...v });
                    notify(`已导入配置文件 ${file.name}`, "success");
                  } catch (x) {
                    error(String(x));
                  }
                }}
              />
            </label>
            <button
              type="button"
              onClick={() =>
                download(
                  `${spec.experiment_name || "config"}.json`,
                  JSON.stringify(spec, null, 2),
                  "application/json",
                )
              }
            >
              导出配置
            </button>
            <button
              type="button"
              onClick={() => {
                const name = spec.experiment_name?.trim();
                if (!name) {
                  notify("请先填写 experiment_name 再保存模板", "error");
                  return;
                }
                const t = JSON.parse(
                  localStorage.getItem("studio.templates") || "{}",
                );
                t[name] = spec;
                localStorage.setItem("studio.templates", JSON.stringify(t));
                setTemplates({ ...templates, ...t });
                setLocalKeys(Object.keys(t));
                setTemplateKey(name);
                notify(`已保存浏览器模板「${name}」`, "success");
              }}
            >
              保存浏览器模板
            </button>
          </div>
        </div>
      </section>

      <section>
        <div className="section-head">
          <div>
            <h2>核心实验参数</h2>
            <small>
              当前场景：{spec.scenario?.kind ?? "unknown"}
              {gpus.length > 0 &&
                ` · 检测到 ${gpus.length} 块 GPU（空闲判据：无计算进程且显存 ≤ 256 MiB）`}
            </small>
          </div>
        </div>
        <div className="fields">
          {input("", "experiment_name", spec.experiment_name)}
          {input("", "description", spec.description)}
          {input("training", "device", spec.training.device)}
          {input("", "gpu_devices", spec.gpu_devices)}
          {input("", "num_workers", spec.num_workers)}
          {input("training", "updates", spec.training.updates)}
          {input("training", "rollout_steps", spec.training.rollout_steps)}
          {input("training", "epochs", spec.training.epochs)}
          {input("training", "seed", spec.training.seed)}
          {input("", "checkpoint_interval", spec.checkpoint_interval)}
          {input("", "eval_interval", spec.eval_interval)}
          {input("", "log_interval", spec.log_interval)}
          {"traffic_scale" in (spec.scenario || {}) && (
            <label className="field-item" title={FIELD_META.traffic_scale?.hint}>
              <code className="field-key">traffic_scale</code>
              <span className="field-zh">{FIELD_META.traffic_scale.zh}</span>
              <EditorNumberInput
                fieldKey="traffic_scale_quick"
                value={spec.scenario.traffic_scale}
                onCommit={(next) =>
                  set((s) => ({
                    ...s,
                    scenario: { ...s!.scenario, traffic_scale: next },
                  }))
                }
              />
            </label>
          )}
        </div>
        {gpus.length > 0 && spec.training.device !== "cpu" && (
          <div className="gpu-chips">
            {gpus.map((g) => {
              const busyGpu =
                g.used_mb > 256 || (g.compute_processes?.length ?? 0) > 0;
              return (
                <button
                  key={g.index}
                  type="button"
                  className={`gpu-chip ${busyGpu ? "is-busy" : "is-free"}`}
                  onClick={() =>
                    set((s) => ({ ...s, gpu_devices: String(g.index) }))
                  }
                >
                  GPU {g.index} · {g.name} · {Math.round(g.used_mb)}/
                  {Math.round(g.total_mb)} MiB ({busyGpu ? "占用" : "空闲"})
                </button>
              );
            })}
          </div>
        )}
        <div style={{ marginTop: 14 }}>
          <ConfigSection
            key={"tags" + jsonKey}
            name="tags"
            value={spec.tags}
            onChange={(v) => set({ ...spec, tags: v })}
          />
        </div>
      </section>

      <section className="advanced-wrapper">
        <div className="section-head">
          <div>
            <h2>高级网络、PPO 与环境场景配置</h2>
            <small>包含 GNN 消融开关、Warmup/BC 预热、环境与星座 JSON 参数</small>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowAdvanced((v) => !v)}
          >
            {showAdvanced ? "收起高级参数" : "展开高级参数"}
          </button>
        </div>

        {showAdvanced && (
          <div className="advanced-stack">
            <div className="nested-card">
              <h3>采样与系统线程</h3>
              <div className="fields">
                {input("", "phase_stride_s", spec.phase_stride_s)}
                {input("training", "torch_num_threads", spec.training.torch_num_threads)}
              </div>
            </div>
            <div className="nested-card">
              <h3>模型与异构消息传递 (Model)</h3>
              <div className="fields">
                {[
                  "arch",
                  "ablate_share",
                  "ablate_port",
                  "compact_graph",
                  "use_lookahead",
                  "btrdr_candidates",
                ].map((k) => input("training", k, spec.training[k]))}
              </div>
            </div>
            <div className="nested-card">
              <h3>PPO 优化器与预热策略</h3>
              <div className="fields">
                {Object.keys(spec.training)
                  .filter(
                    (k) =>
                      ![
                        "updates",
                        "epochs",
                        "rollout_steps",
                        "seed",
                        "torch_num_threads",
                        "device",
                        "arch",
                        "ablate_share",
                        "ablate_port",
                        "compact_graph",
                        "use_lookahead",
                        "btrdr_candidates",
                      ].includes(k),
                  )
                  .map((k) => input("training", k, spec.training[k]))}
              </div>
            </div>
            {["environment", "scenario"].map((k) => (
              <ConfigSection
                key={k + jsonKey}
                name={k}
                value={spec[k]}
                onChange={(v) => set({ ...spec, [k]: v })}
              />
            ))}
          </div>
        )}
      </section>

      <section className="submit-bar">
        <div className="submit-summary">
          <strong>
            每轮 {spec.num_workers * spec.training.rollout_steps} 步 · 总计{" "}
            {totalSteps.toLocaleString()} 环境步 ·{" "}
            {spec.training.epochs * spec.training.updates} Epoch
          </strong>
          {hasWarmup && (
            <small>
              当前配置启用了预热（BTRDR {spec.training.warmup_seconds}s / BC{" "}
              {spec.training.bc_warmup_steps} 步 / Critic{" "}
              {spec.training.critic_warmup_updates} 轮），首轮 Update 启动耗时较长。
            </small>
          )}
        </div>
        <div className="tools">
          <button
            type="button"
            disabled={busy}
            onClick={() => submitForm(false)}
          >
            仅创建排队
          </button>
          <Button disabled={busy}>创建并启动实验</Button>
        </div>
      </section>
      {err && <pre className="error-box">{err}</pre>}
    </form>
  );
}
