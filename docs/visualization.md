# 当前项目路径展示工具

工具位于子仓库 `external/Satellate-2D-visualization`。`leoRoutingWebUI.html` 直接复制 `starLinkMultiFlowWebUI.html`，保留原页面 CSS、布局、地图、平移缩放、流颜色与显隐、方法切换和跨方法路径叠加。原文件不修改。

三维版本为 `leoRouting3DWebUI.html`，沿用相同的侧栏、数据接口和回放控制，将画布换为三维地球、卫星和实际空间链路。两种页面使用同一份 `leo_routing_adapter.js`，无需转换实验日志。

新增文件：

- `leoRoutingWebUI.html`：原页面副本，仅调整数据入口文案、零基卫星编号并加载适配脚本。
- `leoRouting3DWebUI.html`：三维地球入口，复用二维页面的实验、流和方法控制。
- `leo_routing_3d_math.js` / `leo_routing_3d.js`：三维坐标和绘制实现，使用浏览器内置 WebGL，无需下载第三方库。
- `leo_routing_adapter.js`：将当前项目 config.json / steps.jsonl 转为原页面的数据结构；从场景配置计算本项目轨道位置。
- `export_leo_routes.py`：将实验日志、页面、适配脚本与地图打包成一个离线 HTML。
- `serve_leo_routing.py`：沿用原服务器目录浏览协议，文件筛选改为 config.json / steps.jsonl，仅监听本机并限制在指定数据根目录。

## 直接使用页面

双击子仓库中的 `leoRoutingWebUI.html`。在原来的目录载入区域选择本项目运行目录（或 compare 根目录），也可同时拖入同一次运行的 `config.json` 和 `steps.jsonl`。两份文件都必须存在。每次加载可追加不同策略，复用原版的方法切换与叠加对比操作。

三维页面直接双击 `leoRouting3DWebUI.html`，加载目录的步骤相同。拖动旋转观察地球与星座，滚轮调整观察距离；回放、服务/目标路径切换、流显隐、颜色与跨方法对比仍通过原侧栏控制。页面的地球纹理已内嵌，直接打开本地文件也无需在线地图服务。

三维视图区可开关轨道轨迹、经纬网、节点名和背面透视；默认由地球遮挡背面卫星与路径。自动旋转仅调整视角，不推进时间。搜索卫星会把它转到正面，“定位当前路径”会转向第一条可见路径，“复位视角”恢复初始观察方向和距离。浏览器需支持 WebGL。

城市从配置自动读取；与原模板相同，需要勾选“显示地面站”才显示城市及接入虚线。路径字段下拉框可切换服务路径或待建目标；目标不表示已服务。搜索使用当前项目零基编号，例如 `0` 或 `SAT-000`。

开始/结束时间改为相对仿真秒；播放和时间轴操作保留原版。每个时刻使用不晚于它的最近步末快照，不将已完成流的末条路径延续至之后快照。

## 导出带数据的离线页面

在主项目根目录运行子仓库的导出脚本：

```powershell
# 将已有结果打包成三维页面；省略 --output 时写入首个目录的 routes_3d.html。
python external/Satellate-2D-visualization/export_leo_routes.py --run outputs/path_demo --view 3d

# compare 根目录会自动发现各策略 / seed_* 运行，打包后可在侧栏切换或叠加。
python external/Satellate-2D-visualization/export_leo_routes.py --run outputs/path_compare_demo --view 3d --output outputs/comparison_3d.html

# 二维导出复用同一入口。
python external/Satellate-2D-visualization/export_leo_routes.py --run outputs/path_demo --view 2d --output outputs/path_demo/routes_2d.html
```

导出的 HTML 内嵌日志、脚本和地图，可独立分享及离线打开，也保留继续载入其他实验的入口。输出文件必须不存在，避免覆盖已有展示。脚本会从本项目 `src` 定位几何实现，因此在当前子模块目录结构下，无需额外设置 `PYTHONPATH` 或安装三维库。

## 使用原版的服务器目录浏览

在主项目根目录运行：

```powershell
python external/Satellate-2D-visualization/serve_leo_routing.py --data-root outputs --port 8000
```

打开 `http://127.0.0.1:8000/leoRoutingWebUI.html`，使用页面的“浏览”和“载入服务器目录”。Ctrl+C 关闭服务器。

三维页面地址为 `http://127.0.0.1:8000/leoRouting3DWebUI.html`，共享同一服务器与允许访问的数据根目录。

## 数据解释

兼容 simulate/evaluate 的 `flows` 与 compare 的 `flows_after`。路径四元组 `[i,k,j,m]` 按源到宿重新定向，城市和卫星使用 config.json 的实际编号；不使用旧 STK 的 1584 星参数或历元。两种路径共用原版绘制规则：星间实线，地面接入虚线，不能凭虚线判定 PAT 状态。

三维视图采用当前项目的 ECEF 坐标和实际轨道高度，路径连接各端点的空间位置；相机旋转只改变观察方向，不改变仿真几何、路由或终端状态。

每帧只含步末仍未完成的流，区间内已完成或退出的流不会出现；日志没有逐链路 PAT 剩余量。训练日志缺少逐流状态时不支持。跨方法叠加需使用一致的星座、城市和地球自转配置；不同随机种子的同一流 ID 不必代表相同任务。
