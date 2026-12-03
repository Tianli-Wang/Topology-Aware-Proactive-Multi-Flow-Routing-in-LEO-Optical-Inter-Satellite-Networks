import React, { useEffect, useState } from "react";

// 每个标签页用 URL 固定目标。切换时重新装载页面，避免旧订阅或表单落到其他机器。
export const remote =
  new URLSearchParams(location.search).get("target") === "asus-server";
export const apiBase = remote ? "/api/ssh/remote/" : "/api/";
export const socketBase = remote ? "/ws/ssh/remote/" : "/ws/";

export function Target({ children }: { children: React.ReactNode }) {
  const [connected, setConnected] = useState(!remote),
    [status, setStatus] = useState(remote ? "正在连接 SSH" : "本机"),
    [retry, attempt] = useState(0);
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
          setConnected(true);
          setStatus("SSH 已连接");
          timer = setTimeout(() => check(false), 3000);
        }
      } catch (e) {
        if (active) {
          setConnected(false);
          setStatus(e instanceof Error ? e.message : "连接失败");
          timer = setTimeout(() => check(true), 8000);
        }
      }
    }
    check(true);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [retry]);
  return (
    <>
      <div className="target-bar">
        <label>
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
        <span role="status">{status}</span>
        {remote && !connected && (
          <button onClick={() => attempt((n) => n + 1)}>重新连接</button>
        )}
      </div>
      {connected ? (
        children
      ) : (
        <section className="connection-panel">
          <h2>服务器控制台</h2>
          <p>连接成功后可查看服务器实验并控制训练。</p>
        </section>
      )}
    </>
  );
}
