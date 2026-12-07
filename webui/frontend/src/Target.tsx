import React, { useEffect, useRef, useState } from "react";

// 每个标签页用 URL 固定目标。切换时重新装载页面，避免旧订阅或表单落到其他机器。
const target = new URLSearchParams(location.search).get("target");
export const remote = target === "asus-server";
export const apiBase = remote ? "/api/ssh/remote/" : "/api/";
export const socketBase = remote ? "/ws/ssh/remote/" : "/ws/";

/**
 * 顶部运行目标控制条与连接状态守卫。
 * 一旦建连成功过，发生 SSH 瞬断时保留主页面与未提交表单，仅展示顶部重连提示条。
 */
export function Target({ children }: { children: React.ReactNode }) {
  const [connected, setConnected] = useState(!remote),
    [hasConnectedOnce, setHasConnectedOnce] = useState(!remote),
    [status, setStatus] = useState(remote ? "正在连接 SSH" : "本机"),
    [retry, attempt] = useState(0);
  const connectedOnceRef = useRef(!remote);

  useEffect(() => {
    if (!remote) return;
    let active = true,
      timer: ReturnType<typeof setTimeout>;
    async function check(first: boolean) {
      try {
        const res = await fetch(
          first ? "/api/ssh/connect" : "/api/ssh/status",
          { method: first ? "POST" : "GET", cache: "no-store" },
        );
        const info = await res.json();
        if (!res.ok || !info.connected)
          throw Error(info.detail || "SSH 已断开");
        if (active) {
          connectedOnceRef.current = true;
          setHasConnectedOnce(true);
          setConnected(true);
          setStatus("SSH 已连接");
          timer = setTimeout(() => check(false), 3000);
        }
      } catch (e) {
        if (active) {
          setConnected(false);
          setStatus(e instanceof Error ? e.message : "连接失败");
          timer = setTimeout(() => check(true), 5000);
        }
      }
    }
    check(!connectedOnceRef.current);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [retry]);

  return (
    <div className="app-shell">
      <div className="target-bar">
        <div className="target-left">
          <span className="target-brand">LEO Routing Studio</span>
          <label className="target-select">
            运行目标{" "}
            <select
              aria-label="运行目标"
              value={remote ? "asus-server" : "local"}
              onChange={(e) => {
                const url = new URL(location.href);
                url.searchParams.set("target", e.target.value);
                location.assign(url);
              }}
            >
              <option value="local">本机</option>
              <option value="asus-server">asus-server</option>
            </select>
          </label>
        </div>
        <div className="target-right">
          <span
            className={`target-status ${connected ? "is-ok" : "is-warn"}`}
            role="status"
          >
            {status}
          </span>
          {remote && !connected && (
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => attempt((n) => n + 1)}
            >
              重新连接
            </button>
          )}
        </div>
      </div>
      {target && target !== "local" && !remote && (
        <div className="ssh-banner" role="alert">
          地址中的运行目标无效。<a href="/?target=asus-server">打开服务器工作台</a>
        </div>
      )}
      {remote && !connected && hasConnectedOnce && (
        <div className="ssh-banner" role="alert">
          <span>
            服务器 SSH 隧道暂时断开（{status}），当前页面编辑内容已保留，系统正在自动重试。
          </span>
          <button
            type="button"
            className="btn-secondary btn-sm"
            onClick={() => attempt((n) => n + 1)}
          >
            立即重连
          </button>
        </div>
      )}
      {hasConnectedOnce ? (
        children
      ) : (
        <section className="connection-panel">
          <h2>服务器控制台</h2>
          <p>正在建立到 asus-server 的安全 SSH 转发隧道，连接成功后可查看实验并控制训练。</p>
        </section>
      )}
    </div>
  );
}
