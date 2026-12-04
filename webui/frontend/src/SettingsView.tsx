import { apiBase, remote } from "./Target";

/** 服务信息与 2D/3D 拓扑可视化入口页面。 */
export function SettingsView({ health }: { health: any }) {
  return (
    <>
      <section>
        <div className="section-head">
          <div>
            <h2>运行环境与服务状态</h2>
            <small>当前工作台连接的训练服务实例参数</small>
          </div>
        </div>
        {!health ? (
          <p className="muted-note">正在读取服务配置…</p>
        ) : (
          <div className="cards">
            <div>
              <small>服务目标</small>
              <strong>{remote ? "asus-server (SSH 转发)" : "本机实例"}</strong>
            </div>
            <div>
              <small>健康状态</small>
              <strong>{health.status}</strong>
            </div>
            <div>
              <small>最大并发训练槽位</small>
              <strong>{health.max_active}</strong>
            </div>
            <div>
              <small>数据根目录</small>
              <strong className="path-strong">{health.data_directory}</strong>
            </div>
          </div>
        )}
      </section>

      <section>
        <div className="section-head">
          <div>
            <h2>星座与路由拓扑可视化器</h2>
            <small>独立打开 2D 候选路径或 3D 星座资源交互式查看器，导入兼容仿真日志进行回放</small>
          </div>
        </div>
        <div className="viz-grid">
          <a
            className="viz-card"
            href={apiBase + "topology/leoRoutingWebUI.html"}
            target="_blank"
            rel="noreferrer"
          >
            <strong>二维拓扑与候选路径查看器</strong>
            <small>查看地站业务对、星间链路状态与 BTRDR / RL 候选路径回放</small>
          </a>
          <a
            className="viz-card"
            href={apiBase + "topology/leoRouting3DWebUI.html"}
            target="_blank"
            rel="noreferrer"
          >
            <strong>三维星座与终端资源查看器</strong>
            <small>以三维球面轨道视角检查卫星几何演化、激光终端占用与切换过程</small>
          </a>
        </div>
      </section>
    </>
  );
}
