import React, { useState } from "react";
type Props = { name: string; value: any; onChange: (v: any) => void };

/** 简单字段通过表单编辑，站点、业务对与 FOU 分布等嵌套数据可切换原始 JSON。 */
export function ConfigSection({ name, value, onChange }: Props) {
  const [raw, setRaw] = useState(name === "tags"),
    [message, setMessage] = useState("");
  function fields(
    obj: Record<string, any>,
    update: (v: any) => void,
  ): React.ReactNode {
    return (
      <div className="fields">
        {Object.entries(obj).map(([key, v]) => {
          const change = (next: any) => update({ ...obj, [key]: next });
          if (v !== null && typeof v === "object" && !Array.isArray(v))
            return (
              <fieldset key={key}>
                <legend>{key}</legend>
                {fields(v, change)}
              </fieldset>
            );
          if (Array.isArray(v) || v === null)
            return (
              <label key={key}>
                {key}
                <textarea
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
            <label key={key}>
              {key}
              {typeof v === "boolean" ? (
                <input
                  type="checkbox"
                  checked={v}
                  onChange={(e) => change(e.target.checked)}
                />
              ) : (
                <input
                  type={typeof v === "number" ? "number" : "text"}
                  step="any"
                  value={v}
                  onChange={(e) =>
                    change(
                      typeof v === "number"
                        ? e.target.valueAsNumber
                        : e.target.value,
                    )
                  }
                />
              )}
            </label>
          );
        })}
      </div>
    );
  }
  return (
    <section>
      <div className="heading">
        <h2>{name}</h2>
        {name !== "tags" && (
          <button
            type="button"
            onClick={() => {
              setRaw(!raw);
              setMessage("");
            }}
          >
            {raw ? "字段表单" : "编辑 JSON"}
          </button>
        )}
      </div>
      {raw ? (
        <textarea
          defaultValue={JSON.stringify(value, null, 2)}
          onChange={(e) => {
            try {
              const data = JSON.parse(e.target.value);
              if (
                name === "tags"
                  ? !Array.isArray(data)
                  : !data || typeof data !== "object" || Array.isArray(data)
              )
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
      {message && <p>{message}</p>}
    </section>
  );
}
