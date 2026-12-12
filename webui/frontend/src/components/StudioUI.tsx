import React from "react";
import { STATUS_META, type StatusTone } from "../studioApi";

/** 统一状态徽章：内部包含精确的原始状态码文本，兼容视觉展示与自动化选择器。 */
export function StatusBadge({
  status,
  showZh = true,
}: {
  status?: string | null;
  showZh?: boolean;
}) {
  const code = status || "IDLE";
  const meta = STATUS_META[code] ?? { zh: code, tone: "neutral" as StatusTone };
  return (
    <span className={`status-badge tone-${meta.tone}`}>
      <i className={meta.pulse ? "status-dot status-dot-pulse" : "status-dot"} aria-hidden="true" />
      <span className="status-code">{code}</span>
      {showZh && status && <span className="status-zh">{meta.zh}</span>}
    </span>
  );
}

/** 单条通知数据结构 */
export type ToastItem = {
  id: number;
  tone: "info" | "success" | "error";
  text: string;
};

/** 右下角轻量 Toast 消息栈，替代阻塞式 alert/底部静默文字。 */
export function ToastHost({
  items,
  onDismiss,
}: {
  items: ToastItem[];
  onDismiss: (id: number) => void;
}) {
  if (!items.length) return null;
  return (
    <div className="toast-host" aria-live="polite">
      {items.map((item) => (
        <div
          key={item.id}
          className={`toast-item toast-${item.tone}`}
          role={item.tone === "error" ? "alert" : "status"}
        >
          <span>{item.text}</span>
          <button
            type="button"
            className="toast-close"
            onClick={() => onDismiss(item.id)}
            aria-label="关闭通知"
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}

/** 可复用的空状态提示块 */
export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="empty-state">
      <strong>{title}</strong>
      {description && <p>{description}</p>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  );
}
