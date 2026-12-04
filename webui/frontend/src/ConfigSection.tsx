import React, { useEffect, useState } from "react";
import { FIELD_META } from "./studioApi";

type Props = { name: string; value: any; onChange: (v: any) => void };

/** 受控数字输入组件：防止清空或输入小数点/负号中间态时写入 NaN 污染配置。 */
function NumericDraftInput({
  label,
  value,
  onCommit,
}: {
  label: string;
  value: number;
  onCommit: (next: number) => void;
}) {
  const [draft, setDraft] = useState(Number.isFinite(value) ? String(value) : "");
  const [invalid, setInvalid] = useState(false);

  useEffect(() => {
    setDraft(Number.isFinite(value) ? String(value) : "");
    setInvalid(false);
  }, [value]);

  return (
    <input
      aria-label={label}
      type="text"
      inputMode="decimal"
      className={invalid ? "input-invalid" : ""}
      value={draft}
      onChange={(e) => {
        const text = e.target.value;
        setDraft(text);
        if (text.trim() === "" || text === "-" || text.endsWith(".")) {
          setInvalid(true);
          e.target.setCustomValidity("请输入有效数值");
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
          setDraft(Number.isFinite(value) ? String(value) : "");
          setInvalid(false);
        }
      }}
    />
  );
}

/** 可视化标签编辑器：支持回车或逗号添加标签、一键移除。 */
export function TagsEditor({
  value,
  onChange,
}: {
  value: string[];
  onChange: (next: string[]) => void;
}) {
  const [draft, setDraft] = useState("");
  const list = Array.isArray(value) ? value : [];

  function addTag(raw: string) {
    const tokens = raw
      .split(/[,，\n]/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!tokens.length) return;
    const next = Array.from(new Set([...list, ...tokens]));
    onChange(next);
    setDraft("");
  }

  return (
    <div className="tags-editor">
      <div className="tags-list">
        {list.map((tag) => (
          <span key={tag} className="tag-chip">
            {tag}
            <button
              type="button"
              aria-label={`移除标签 ${tag}`}
              onClick={() => onChange(list.filter((t) => t !== tag))}
            >
              ×
            </button>
          </span>
        ))}
        {!list.length && <small>暂无标签</small>}
      </div>
      <div className="tags-input-row">
        <input
          type="text"
          aria-label="新增实验标签"
          placeholder="输入标签后按回车添加（如 baseline, medium）"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === ",") {
              e.preventDefault();
              addTag(draft);
            }
          }}
        />
        <button
          type="button"
          className="btn-secondary btn-sm"
          onClick={() => addTag(draft)}
        >
          添加标签
        </button>
      </div>
    </div>
  );
}

/** 简单字段通过表单编辑，站点、业务对与 FOU 分布等嵌套数据可切换原始 JSON。 */
export function ConfigSection({ name, value, onChange }: Props) {
  const [raw, setRaw] = useState(false),
    [message, setMessage] = useState("");

  if (name === "tags") {
    return (
      <div className="nested-card">
        <div className="section-head">
          <div>
            <h3>实验标签 (tags)</h3>
            <small>用于实验列表中快速检索与分组</small>
          </div>
          <button
            type="button"
            className="btn-sm"
            onClick={() => {
              setRaw(!raw);
              setMessage("");
            }}
          >
            {raw ? "标签视图" : "编辑 JSON"}
          </button>
        </div>
        {raw ? (
          <textarea
            defaultValue={JSON.stringify(value, null, 2)}
            onChange={(e) => {
              try {
                const data = JSON.parse(e.target.value);
                if (!Array.isArray(data)) throw Error();
                onChange(data);
                e.target.setCustomValidity("");
                setMessage("");
              } catch {
                e.target.setCustomValidity("标签必须为 JSON 字符串数组");
                setMessage("标签必须为 JSON 字符串数组");
              }
            }}
          />
        ) : (
          <TagsEditor value={value} onChange={onChange} />
        )}
        {message && <p className="error-text">{message}</p>}
      </div>
    );
  }

  function fields(
    obj: Record<string, any>,
    update: (v: any) => void,
  ): React.ReactNode {
    return (
      <div className="fields">
        {Object.entries(obj).map(([key, v]) => {
          const change = (next: any) => update({ ...obj, [key]: next });
          const meta = FIELD_META[key];
          // 嵌套对象跨越整行宽度，彻底解决在多列网格中被压缩成窄列的问题。
          if (v !== null && typeof v === "object" && !Array.isArray(v))
            return (
              <fieldset key={key} className="nested-fieldset">
                <legend>{meta ? `${meta.zh} (${key})` : key}</legend>
                {fields(v, change)}
              </fieldset>
            );
          if (Array.isArray(v) || v === null)
            return (
              <label key={key} className="field-item field-wide" title={meta?.hint}>
                <code className="field-key">{key}</code>
                {meta && <span className="field-zh">{meta.zh}</span>}
                <textarea
                  aria-label={key}
                  className="compact-json"
                  defaultValue={JSON.stringify(v)}
                  onChange={(e) => {
                    try {
                      change(JSON.parse(e.target.value));
                      e.target.setCustomValidity("");
                    } catch {
                      e.target.setCustomValidity("JSON 格式错误");
                    }
                  }}
                />
              </label>
            );
          return (
            <label
              key={key}
              className={`field-item ${typeof v === "boolean" ? "field-check" : ""}`}
              title={meta?.hint}
            >
              <code className="field-key">{key}</code>
              {meta && <span className="field-zh">{meta.zh}</span>}
              {typeof v === "boolean" ? (
                <input
                  aria-label={key}
                  type="checkbox"
                  checked={v}
                  onChange={(e) => change(e.target.checked)}
                />
              ) : typeof v === "number" ? (
                <NumericDraftInput label={key} value={v} onCommit={change} />
              ) : (
                <input
                  aria-label={key}
                  type="text"
                  value={v ?? ""}
                  onChange={(e) => change(e.target.value)}
                />
              )}
            </label>
          );
        })}
      </div>
    );
  }

  return (
    <div className="nested-card">
      <div className="section-head">
        <div>
          <h3>{name === "environment" ? "环境动力学参数 (environment)" : "星座与流量场景 (scenario)"}</h3>
          <small>{name === "environment" ? "PAT、时隙、前瞻与奖励权重" : "星座规模、地面站与业务对配置"}</small>
        </div>
        <button
          type="button"
          className="btn-sm"
          onClick={() => {
            setRaw(!raw);
            setMessage("");
          }}
        >
          {raw ? "字段表单" : "编辑 JSON"}
        </button>
      </div>
      {raw ? (
        <textarea
          defaultValue={JSON.stringify(value, null, 2)}
          onChange={(e) => {
            try {
              const data = JSON.parse(e.target.value);
              if (!data || typeof data !== "object" || Array.isArray(data))
                throw Error();
              onChange(data);
              e.target.setCustomValidity("");
              setMessage("");
            } catch {
              e.target.setCustomValidity("配置格式无效");
              setMessage("配置格式无效");
            }
          }}
        />
      ) : (
        fields(value, onChange)
      )}
      {message && <p className="error-text">{message}</p>}
    </div>
  );
}
