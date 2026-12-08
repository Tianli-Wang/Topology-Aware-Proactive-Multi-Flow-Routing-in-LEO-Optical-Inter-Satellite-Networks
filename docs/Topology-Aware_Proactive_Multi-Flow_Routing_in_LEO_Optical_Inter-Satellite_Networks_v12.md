# 低轨光学星间网络中的拓扑感知主动多流路由

*Topology-Aware Proactive Multi-Flow Routing in LEO Optical Inter-Satellite Networks*

> **技术实施方案—** 本研究以连续时间事件驱动仿真器为底座，结合含 $J_2$ 摄动的解析星历传播与各向同性视场不确定度（FOU）随机 PAT 模型，在统一物理约束（终端异向互斥、链路并发容量预留与先建后拆并集占用）下推进多流并发演化。每轮事件结算后，先通过 BTRDR 混合 max–sum 状态扩展 A* 为各活跃流生成前 8 条端口绑定候选路径，并由多跳独立条件分布乘积 $F_P(t)=\prod_{e\in\mathcal B_P}F_e(t)$ 精确计算路径就绪概率、期望就绪时长与 P90 分位数；随后将流、候选路径、物理边与终端组织为四层异构图，经按有效邻居数均值聚合的“同边共享 $m^{\rm share}$”与跨端点对称聚合的“端口争用 $m^{\rm port}$”双通路消息，并配对对数竞争流计数 $\log(1+n^{\rm share})$ 与 $\log(1+n^{\rm port})$、各级层归一化与路径残差读出编码跨流上下文（Hetero-MAPPO）。在线推理阶段，共享参数 Actor 按每轮均匀随机抽取的流顺位，通过含无仿射层归一化的抗饱和加性注意力打分头在物理可行性掩码内逐流选择新路径、保持或取消，并实时刷新临时资源记录，全部选完后整批核验提交以确保零物理违例；训练阶段由独立编码轮首全网图的集中式 Critic 配合连续物理时间指数折扣回报、连续时间 GAE、独立优化器与逐流裁剪 PPO 完成优化，并按“最小仿真记账核验 → 两流解析边界与消息消融验收 → 全星座多基线配对对比”分阶段验证。

![](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20558%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%228%22%20y%3D%228%22%20width%3D%22324%22%20height%3D%2276%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.6%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3E%E5%A4%96%E7%94%9F%E7%89%A9%E7%90%86%E7%8E%AF%E5%A2%83%3C%2Ftext%3E%3Crect%20x%3D%2217%22%20y%3D%2237%22%20width%3D%2296%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%2257%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EJ%E2%82%82%20%E6%98%9F%E5%8E%86%E4%BC%A0%E6%92%AD%3C%2Ftext%3E%3Crect%20x%3D%22122%22%20y%3D%2237%22%20width%3D%2296%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2257%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E9%9A%8F%E6%9C%BA%E4%B8%9A%E5%8A%A1%E5%88%B0%E8%BE%BE%3C%2Ftext%3E%3Crect%20x%3D%22227%22%20y%3D%2237%22%20width%3D%2296%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%2F%3E%3Ctext%20x%3D%22275%22%20y%3D%2257%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EFOU%E2%80%93PAT%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2084%20V100%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Cpath%20d%3D%22M166%2096%20L170%20102%20L174%2096%22%20fill%3D%22none%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Crect%20x%3D%2230%22%20y%3D%22103%22%20width%3D%22280%22%20height%3D%2254%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22124%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E8%BF%9E%E7%BB%AD%E6%97%B6%E9%97%B4%E4%BA%8B%E4%BB%B6%E9%A9%B1%E5%8A%A8%E4%BB%BF%E7%9C%9F%E5%99%A8%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22143%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E7%BB%88%E7%AB%AF%E4%BA%92%E6%96%A5%20%C2%B7%20%E5%AE%B9%E9%87%8F%E9%A2%84%E7%95%99%20%C2%B7%20MBB%20%C2%B7%20%E7%8A%B6%E6%80%81%E7%BB%93%E7%AE%97%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20157%20V175%20M166%20170%20L170%20176%20L174%20170%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%2230%22%20y%3D%22178%22%20width%3D%22280%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22197%22%20text-anchor%3D%22middle%22%20font-weight%3D%22bold%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EBTRDR%20%E7%8A%B6%E6%80%81%E6%89%A9%E5%B1%95%20A*%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22214%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3ETop-8%20%E7%AB%AF%E5%8F%A3%E7%BB%91%E5%AE%9A%E5%80%99%E9%80%89%E8%B7%AF%E5%BE%84%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20226%20V243%20M166%20238%20L170%20244%20L174%20238%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%22246%22%20width%3D%22324%22%20height%3D%22139%22%20rx%3D%227%22%20fill%3D%22%236366f1%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%23818cf8%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22264%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3EHetero-MAPPO%20%E5%BC%82%E6%9E%84%E5%9B%BE%E7%BC%96%E7%A0%81%3C%2Ftext%3E%3Crect%20x%3D%2217%22%20y%3D%22277%22%20width%3D%2272%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%23818cf8%22%20fill-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%2253%22%20y%3D%22295%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E4%B8%9A%E5%8A%A1%E6%B5%81%3C%2Ftext%3E%3Cpath%20d%3D%22M89%20291%20H95%22%20stroke%3D%22%23818cf8%22%2F%3E%3Crect%20x%3D%2295%22%20y%3D%22277%22%20width%3D%2272%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%23818cf8%22%20fill-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%22131%22%20y%3D%22295%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%80%99%E9%80%89%E8%B7%AF%E5%BE%84%3C%2Ftext%3E%3Cpath%20d%3D%22M167%20291%20H173%22%20stroke%3D%22%23818cf8%22%2F%3E%3Crect%20x%3D%22173%22%20y%3D%22277%22%20width%3D%2272%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%23818cf8%22%20fill-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%22209%22%20y%3D%22295%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%89%A9%E7%90%86%E8%BE%B9%3C%2Ftext%3E%3Cpath%20d%3D%22M245%20291%20H251%22%20stroke%3D%22%23818cf8%22%2F%3E%3Crect%20x%3D%22251%22%20y%3D%22277%22%20width%3D%2272%22%20height%3D%2228%22%20rx%3D%224%22%20fill%3D%22%23818cf8%22%20fill-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%22287%22%20y%3D%22295%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%BF%80%E5%85%89%E7%BB%88%E7%AB%AF%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20306%20V317%20H91%20V325%20M170%20317%20H249%20V325%22%20fill%3D%22none%22%20stroke%3D%22%23818cf8%22%2F%3E%3Crect%20x%3D%2220%22%20y%3D%22325%22%20width%3D%22142%22%20height%3D%2247%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%2291%22%20y%3D%22344%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22%2316a34a%22%3E%E5%90%8C%E8%BE%B9%E5%85%B1%E4%BA%AB%E6%B6%88%E6%81%AF%3C%2Ftext%3E%3Ctext%20x%3D%2291%22%20y%3D%22360%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3EPAT%20%E5%A4%8D%E7%94%A8%E4%B8%8E%E5%AE%B9%E9%87%8F%E9%9C%80%E6%B1%82%3C%2Ftext%3E%3Crect%20x%3D%22178%22%20y%3D%22325%22%20width%3D%22142%22%20height%3D%2247%22%20rx%3D%225%22%20fill%3D%22%23ea580c%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%23ea580c%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22249%22%20y%3D%22344%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22%23ea580c%22%3E%E7%AB%AF%E5%8F%A3%E4%BA%89%E7%94%A8%E6%B6%88%E6%81%AF%3C%2Ftext%3E%3Ctext%20x%3D%22249%22%20y%3D%22360%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%BC%82%E5%90%91%E4%BA%92%E6%96%A5%E4%B8%8E%E5%A4%87%E8%B7%AF%E4%BB%A3%E4%BB%B7%3C%2Ftext%3E%3Cpath%20d%3D%22M91%20372%20V394%20H249%20V372%20M91%20394%20V409%20M249%20394%20V409%22%20fill%3D%22none%22%20stroke%3D%22currentColor%22%20opacity%3D%22.45%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%22409%22%20width%3D%22157%22%20height%3D%2272%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%2286%22%20y%3D%22428%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3E%E5%85%B1%E4%BA%AB%20Actor%3C%2Ftext%3E%3Ctext%20x%3D%2286%22%20y%3D%22447%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E9%9A%8F%E6%9C%BA%E6%8E%92%E5%88%97%20%C2%B7%20%E9%80%90%E6%B5%81%E9%80%89%E8%B7%AF%3C%2Ftext%3E%3Ctext%20x%3D%2286%22%20y%3D%22464%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%89%A9%E7%90%86%E6%8E%A9%E7%A0%81%20%C2%B7%20%E4%B8%B4%E6%97%B6%E8%B5%84%E6%BA%90%E5%88%B7%E6%96%B0%3C%2Ftext%3E%3Crect%20x%3D%22175%22%20y%3D%22409%22%20width%3D%22157%22%20height%3D%2272%22%20rx%3D%226%22%20stroke%3D%22%23818cf8%22%20fill%3D%22%23818cf8%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22253%22%20y%3D%22428%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3E%E9%9B%86%E4%B8%AD%E5%BC%8F%20Critic%3C%2Ftext%3E%3Ctext%20x%3D%22253%22%20y%3D%22447%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E8%BF%9E%E7%BB%AD%E6%97%B6%E9%97%B4%E6%8A%98%E6%89%A3%E4%B8%8E%20GAE%3C%2Ftext%3E%3Ctext%20x%3D%22253%22%20y%3D%22464%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%9B%A2%E9%98%9F%E4%BC%98%E5%8A%BF%20%C2%B7%20PPO%20%E6%9B%B4%E6%96%B0%3C%2Ftext%3E%3Cpath%20d%3D%22M86%20481%20V501%20M82%20496%20L86%20502%20L90%20496%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%22504%22%20width%3D%22157%22%20height%3D%2243%22%20rx%3D%225%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2286%22%20y%3D%22522%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3E%E8%81%94%E5%90%88%E6%A0%B8%E9%AA%8C%E4%B8%8E%E6%95%B4%E6%89%B9%E6%8F%90%E4%BA%A4%3C%2Ftext%3E%3Ctext%20x%3D%2286%22%20y%3D%22537%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%B9%B6%E8%A1%8C%20PAT%20%2F%20%E8%B7%AF%E5%BE%84%E5%88%87%E6%8D%A2%3C%2Ftext%3E%3Cpath%20d%3D%22M253%20481%20V525%20H169%20M174%20521%20L168%20525%20L174%20529%22%20stroke%3D%22%23818cf8%22%20stroke-dasharray%3D%224%203%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22253%22%20y%3D%22516%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E8%AE%AD%E7%BB%83%E5%8F%8D%E9%A6%88%3C%2Ftext%3E%3Cpath%20d%3D%22M8%20525%20H2%20V130%20H27%22%20stroke%3D%22%230d9488%22%20stroke-dasharray%3D%224%203%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M23%20126%20L28%20130%20L23%20134%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3C%2Fsvg%3E)

**摘要—** 低轨光学星间链路的几何可见窗口可由轨道星历提前推演，而随机到达的业务流会持续重塑多流对激光终端与链路并发容量的竞争格局。为此，本文建立连续时间事件驱动多流路由模型，统一刻画激光终端异向互斥、星内光电光（OEO）中继、链路并发容量与“先建后拆（MBB）”主动切换机制，并从解析层面推导同边复用改善端到端路径就绪以及终端争用诱发选路翻转的边界条件。在此基础上，提出基于异构图的流级多智能体近端策略优化方法（GNN–MAPPO）：通过“同边共享”与“端口争用”两条解耦消息通路分别表征正向容量复用与负向异向冲突；在线执行阶段，共享参数策略在每轮均匀随机抽取的行动排列下，综合候选路径星历窗口、邻域消息与轮内临时资源占用依次选路，并由环境核验全部物理约束后整批提交；训练阶段则采用集中式价值网络基于全网团队回报在连续物理时间尺度上评估长期价值。仿真评估方案在配对随机业务轨迹下系统对比全网综合成本率、接入等待、服务中断与传输时延，并通过两流决策翻转曲线与消息消融实验检验策略的复用协同及主动让路行为。

**索引词—** 图神经网络（graph neural networks），多智能体强化学习（multi-agent reinforcement learning），低轨卫星网络（low Earth orbit satellite networks），光学星间链路（optical inter-satellite links），主动多流路由（proactive multi-flow routing）。

## I. 引言

### A. 研究背景与问题提出

跨地域地面站点可以通过低轨光学星间链路（Optical Inter-Satellite Links, O-ISLs）传输批量数据。然而，窄光束激光终端在建链前必须完成对准、捕获与跟踪，且同一终端在同一时刻只能锁定一个对端。当星历几何随时间演化、业务请求随机到达时，上述物理约束直接决定候选路径何时可用，以及多条并发会话如何分配有限资源：

1. **拓扑几何可前瞻，业务请求随机到达**：给定轨道星历与几何遮挡约束，可以提前推演星间链路的可用可见窗口；但跨地域源宿对（OD）的业务请求随机到达，同一时段内的并发请求数与 OD 构成持续变化。新到达请求与尚未完成的在服会话共同构成并发负载，使相同几何窗口下的链路剩余容量与终端竞争随业务过程动态演化。
2. **建链耗时同时影响首次接入与切换中断**：指向、捕获与跟踪（Pointing, Acquisition, and Tracking, PAT）过程受姿态扰动、星历位置误差及扫描机制影响，耗时具有随机性。首次接入时的冷启动建链会拉长排队等待；若等到旧路失效后才启动新路建链，则会延长在服会话的服务中断。
3. **终端指向互斥，链路容量可复用**：同一激光终端在同一时刻至多对准一个对端；而物理链路一旦进入 ACTIVE 状态，便可通过波分复用（WDM）等方式承载多条并发会话。由于并发流需先经前序 ISL 或星地链路（GSL）到达卫星，再经星内无阻塞光电光（OEO）交换转发至出射终端，同边共享的实际收益还取决于入射终端可用性、前序链路及路径其余各跳的就绪进度。
4. **“先建后拆”在服务连续性与终端占用之间的权衡**：在旧路失效前提前启动新路建链，有助于缩短在服会话的切换中断；但过渡期间，新旧两条路径所经过的物理链路需按并集同时锁定终端与容量。若新路过早占用关键终端，已排队的会话及随后到达的请求便可能因同一终端的异向竞争而被迫延迟接入。

**研究立足点。** 一条路径的全网价值取决于其他流如何使用沿途资源。复用已有空闲槽位的在役链路，可以省去该跳的建链等待；占用某个终端，则可能阻断另一条流唯一可行的备路。因此，即使本流各条候选路径的物理条件保持不变，其他流对关键资源的依赖程度也可能改变本流应当选择的路径。

**核心研究问题。** 星历给出当前路径还能服务多久，PAT 决定备路何时可能就绪，跨流关系决定此时建链会帮助或影响哪些会话。在这些决策时可观测的信息下，逐流策略能否学会何时保持、何时提前切换、切到哪条路径，从而兼顾本流的服务连续性与其他流的接入和恢复，降低全网综合成本？

### B. 两流算例与决策翻转

为了直观揭示上述多维物理约束对多流路由决策的微观机理，考虑一个由流 A 与流 B 构成的最小可检验两流并发场景：

- **场景设定**：流 A 正在一条旧链路上提供服务，星历预警该旧路即将在 $L$ 秒后因几何遮挡而失效。流 A 计划在失效前执行“先建后拆”主动切换：其首选候选路径需要调用卫星 $i$ 的出射激光终端与卫星 $j$ 建立新链路（冷启动需经历时长为 $r$ 的 PAT），若改走其他不冲突的备用路径则需额外多花 $\delta$ 秒就绪；与此同时，流 B 在时刻零到达网络，寻求端到端传输路径。
- **物理效应 1：同边共享（Link Sharing）的收益**：若流 B 的路径同样经卫星 $i$ 转发至卫星 $j$（且卫星 $i$ 上存在可用输入终端接收流 B 的前序流量），只要 $i$–$j$ 边仍有剩余并发容量，流 B 就可直接并入流 A 已启动的 PAT 进程。两流共用同一次 PAT，避免重复冷启动建链。不过，流 B 能否真正更早接入，还取决于该边已完成的建链进度以及路径其余各跳何时就绪；若两流在冷启动时刻同时加入，同边共享仍需共同等待完整的 PAT 耗时。
- **物理效应 2：异向竞争（Port Contention）的代价**：若流 B 必须使用卫星 $i$ 上的同一物理终端指向另一颗邻星 $k$（即异向竞争），由于终端指向互斥，流 A 与流 B 无法并发建链。此时流 A 若执意提前占用该终端建链，流 B 只能等待终端释放（假设从 B 作出选择起还需等待 $q$ 秒），或改走额外多等 $d$ 秒的不冲突备路，从而在网络中积累额外的接入等待时间。
- **物理效应 3：备路代价（Context-aware Back-off）驱动的决策翻转**：流 A 是否应当坚持首选路径，本质上取决于自身绕行代价 $\delta$ 与流 B 避让代价之间的权衡：
  - *情形 I（B 拥有低代价备路，$d < \delta$）*：若流 B 存在一条绕开卫星 $i$ 且仅额外增加极小延迟（如 $1\text{ s}$）的备路，而流 A 绕行代价更大，则流 A 坚持首选可确保自身平滑切换，全网仅付出流 B 极小的绕行代价；
  - *情形 II（B 无备路或备路代价过高，$d > \delta$ 且 $q > \delta$）*：若流 B 除经卫星 $i$ 之外无其他低代价备路（无备路时记 $d = +\infty$），流 A 强行提前占用端口将导致流 B 承受漫长阻塞；此时流 A 主动绕行避让（自身多花 $\delta$ 秒，却为 B 省去 $\min(q, d)$ 秒等待），反而能显著降低两流总等待流秒。

这一最小算例表明：**单流孤立的“贪心”策略无法实现全局最优；高效的多流主动路由不仅需要星历前瞻能力，更必须在图结构中显式感知跨流间的同边复用机会、端口争用关系以及竞争流的备路代价上下文。**

从定量角度看，当流 B 已到达时，流 A 坚持首选相对于主动绕行的两流总等待差为 $\Delta J_{\rm wait} = -\delta + \min(q, d)$（异向竞争情形）：其中 $-\delta$ 表示 A 坚持首选为自身省下的绕行时间，$\min(q, d)$ 则表示 B 因端口被占而在“原地等待终端释放（$q$）”与“改走备路（$d$）”之间择小者所付出的额外等待。因此，只要终端释放等待时间满足 $q > \delta$，随着流 B 备路代价 $d$ 增大，系统会在 $d = \delta$ 处穿过 $\Delta J_{\rm wait}=0$ 的决策翻转边界；第 VI-D 节的两流解析边界核验（TF-Verify）与双通路消息消融与决策翻转实验（Msg-Abl）据此检验 Actor 的实际选路能否随备路代价跨越这一解析边界。若流 B 在流 A 作出决定之后才随机到达，则固定首步观测，通过多条配对后续业务轨迹统计动作的期望成本（见第 VI-D 节两流解析边界核验（TF-Verify））。

此外，在多跳并行建链下，同一条物理边对不同流的作用并不对称：边 $e$ 对流 A 可能比路径其余各跳更早就绪，对流 B 却可能是决定何时接入的瓶颈跳。若流 B 其余各跳即将就绪而关键终端正被流 A 占用，只要流 B 可复用同一条有剩余容量的边，便可借助该边尽快接入；反之，若流 B 必须将该终端改指另一颗卫星，则需等待终端释放后重新建链。第 III-E 节将给出多跳路径就绪差的解析表达，并界定单边复用何时才能真正转化为端到端等待节省。

![同一物理边的复用与同一终端的异向争用](figures/link-reuse-and-terminal-contention.png)

**图 1. 同边复用与终端异向争用。** （a）A 和 B 使用同一条物理边，可共用一次 PAT，但各占一个容量单位。（b）A 已占用终端指向卫星 $j$，B 若要同时用该终端指向卫星 $k$，必须等待终端释放或改选备路。图中仅画出涉及争用的局部链路，两流的完整端到端路径可以不同。

### C. 相关工作与本文定位

**时变拓扑路由。** 时间扩展图、拓扑快照与接触图等方法为刻画可预测的星座连通性提供了基础框架。Zhang 与 Yeung [1] 通过分层路由与链路状态度量降低了低轨网络中的路径频繁切换。然而，应用于全光星间网络时，路由决策还必须把“从几何可见到实际可通信”之间的随机 PAT 建链过程，以及终端在该过程中被占用的物理时长纳入考量。

**按需建立光星间链路。** Bhattacharjee 等 [2] 将建链延迟显式引入选路目标，评估了动态建链带来的时延与计算开销权衡；前期工作 [3] 进一步关注按需建链下的端到端时延风险。在此基础上，本文重点解决多流并发与主动切换耦合的新问题：随机到达的多条流如何共享已有建链进度，以及提前切换时如何权衡不同方向对同一激光终端的竞争。

**图学习与多智能体路由。** Gu 等 [4] 利用图神经网络估计链路对偶价格，联合优化连接建立、路由与速率分配；Ran 等 [5] 提出的 GraphPR 将邻星消息与当前分组特征融合，由卫星逐跳选择下一跳；Adekambi 等 [6] 将轨道稳定性及轨道内外图表示引入联合计算与转发决策。本文借鉴邻域消息聚合与轨道几何表征思路，但将智能体粒度提升为**业务会话级**：每条流的决策直接作用于整条端口绑定路径，因此即便两条流的源卫星相距甚远，只要其候选路径共享物理边或争用同一终端，就会在异构图中直接成为决策邻居。

训练框架采用 Yu 等 [7] 的参数共享 Actor 与集中式 Critic 范式，并针对激光终端硬互斥约束引入轮内逐流顺序更新；同时借鉴 Wen 等 [8] 与 Kool 等 [9] 的序列建模与动作掩码构造思路，设计第 VI 节中的集中式联合策略对照。

### D. 本文主要贡献与结构安排

针对上述物理耦合与多流协同挑战，本文的主要贡献概括如下：

1. **建立事件驱动的低轨光学多流路由模型**：将星历几何演化、随机业务到达、激光终端异向互斥、星内光电光中继、随机 PAT 进度与链路并发容量统一纳入连续时间半马尔可夫决策框架；通过局部解析推导，分别刻画同边复用缩短端到端等待的条件、双流端口争用下的决策翻转边界，以及先建后拆提前切换对中断时长的缩减收益。
2. **设计面向全网服务成本的逐流策略。** 异构图通过同边共享与异向端口争用两条消息通路，将复用机会、竞争流的备路选择及其代价编码到本流的候选路径表示中。MAPPO 用全网接入等待、服务中断与传输时延构成的团队回报训练共享 Actor，由集中式 Critic 估计长期价值。在线执行时，Actor 依据当时可获得的图消息、几何前瞻与资源掩码逐流选路；一次让路能否降低全网成本，取决于它为其他流节省的代价是否超过本流的绕行代价。
3. **设计端到端对比与微观机制可归因实验**：在配对随机业务轨迹上系统比较全网综合成本率与各分项服务质量，并在统一候选池与物理约束下对比并行提案、集中联合选路与流级顺序选路架构；围绕两流解析翻转边界扫描竞争流备路代价，结合绕行概率统计、固定首流顺位诊断与消息消融实验，直接验证策略的主动让路与协同复用行为。

全文结构安排如下：第 II 节建立物理系统与事件驱动仿真模型；第 III 节构建 SMDP 决策框架并推导局部解析收益与翻转边界；第 IV 节与第 V 节分别阐述异构图策略架构与连续物理时间策略优化方法；第 VI 节给出仿真评估与验收设计；第 VII 节总结研究结论与系统适用边界。

## II. 系统模型

全文以 $\tau$ 表示任意连续物理时刻，以 $t_n$ 表示第 $n$ 次离散决策触发时刻；跨节使用的时长一般记为 $T$，相邻决策物理间隔记为 $\Delta t_n = t_{n+1} - t_n$。当需要在多个时刻对比同一状态量时显式写出时间参数 $\tau$，在单个决策快照内则可省略。

### A. 终端、链路与几何拓扑

**节点与终端配置。** 网络由卫星集合 $\mathcal V$ 与地面站集合 $\mathcal G$ 构成。每颗卫星默认配备 4 个星间（ISL）终端和 1 个独立的星地（GSL）终端，每个地面站默认配备 1 个 GSL 终端。所有激光终端均支持全双工通信，但同一时刻至多锁定一个对端；星内采用无阻塞光电光（OEO）交换，允许在满足终端约束的前提下任意交叉转发。

**物理切换前置条件。** 由于地面站仅配备单个 GSL 终端，必须先释放原有连接才能重新对准新卫星；而具备富余可用 ISL 终端的星间路径，则可在维持旧路传输的同时并行建立新路。

将两端完成端口绑定的无向物理边定义为一对激光终端的配对：

$$
e=(i,k;\,j,m),\qquad i<j,
\tag{1}
$$

其中，$i,j\in\mathcal V\cup\mathcal G$ 为链路两端的卫星或地面站，$k$ 与 $m$ 分别为节点 $i$、$j$ 上的终端编号（取值上限分别为 $K_i$ 与 $K_j$），限定 $i<j$ 以对无向边去重；两端须为匹配的 ISL–ISL 或 GSL–GSL 接口，所有合法候选物理边构成集合 $\mathcal L$。

任意物理边 $e$ 的离散通信状态记为 $q_e\in\{\mathrm{OFF},\mathrm{PAT},\mathrm{ACTIVE}\}$：$\mathrm{OFF}$ 表示边未建立且不占用终端；$\mathrm{PAT}$ 表示两端已锁定对准方向并正在进行扫描捕获（已占用终端，尚不能传数）；$\mathrm{ACTIVE}$ 表示进入闭环跟踪并可实际承载数据。相应定义端口占用指示量 $u_e$ 与物理链路激活指示量 $x_e$：

$$
u_e=\mathbf 1\{q_e\neq\mathrm{OFF}\},\qquad x_e=\mathbf 1\{q_e=\mathrm{ACTIVE}\},
\tag{2}
$$

其中 $\mathbf 1\{\cdot\}$ 为指示函数。

令 $\mathcal L_{i,k}$ 为以节点 $i$ 的第 $k$ 号终端为端点的全部候选物理边集合，$\chi_e(\tau)\in\{0,1\}$ 为时刻 $\tau$ 由星历与光机视场约束确定的几何可见性指示量。终端指向互斥与几何可见性构成如下刚性物理约束：

$$
\sum_{e\in\mathcal L_{i,k}}u_e(\tau)\le 1,\quad \forall i,k,\tau;
\tag{3}
$$

$$
u_e(\tau)\le \chi_e(\tau),\quad \forall e,\tau.
\tag{4}
$$

前式限制每个终端 $(i,k)$ 在任意时刻 $\tau$ 至多被一条物理边占用，后式要求终端占用 $u_e(\tau)$ 仅能发生在两端几何可见（$\chi_e(\tau)=1$）之时。未来的几何可见性 $\chi_e(\tau)$ 由外生星历确定性推演，而未来的终端占用 $u_e(\tau)$ 则由路由策略决策决定。

记 $\mathbf r_i(\tau)$ 为节点 $i$ 在时刻 $\tau$ 的地心空间坐标，两节点间距为 $d_{ij}(\tau)=\|\mathbf r_j(\tau)-\mathbf r_i(\tau)\|$，相对视线单位向量为 $\mathbf n_{ij}=(\mathbf r_j-\mathbf r_i)/d_{ij}$，视线相对角速度为 $\omega_e=\|\dot{\mathbf n}_{ij}\|$。对于星间链路（ISL），视线光路距地心最近径向距离 $d_{ij}^{\rm clr}(\tau)$ 与几何可见性 $\chi_e(\tau)$ 综合考量空间距离上限 $d_e^{\max}$、地球及其大气层遮挡阈值 $R_{\rm clr} = R_{\rm E} + h_{\rm margin}$ 以及终端指向视场锥角范围 $\mathcal A_{ik}(\tau)$：

$$
\begin{aligned}
d_{ij}^{\rm clr}(\tau)&=\min_{\alpha\in[0,1]}
       \|(1-\alpha)\mathbf r_i(\tau)+\alpha\mathbf r_j(\tau)\|,\\
\chi_e(\tau)&=\mathbf1\{d_{ij}(\tau)\le d_e^{\max}\}
 \mathbf1\{d_{ij}^{\rm clr}(\tau)>R_{\rm clr}\}
 \mathbf1\{\mathbf n_{ij}(\tau)\in\mathcal A_{ik}(\tau),\
             -\mathbf n_{ij}(\tau)\in\mathcal A_{jm}(\tau)\},
\end{aligned}\tag{5}
$$

其中 $\alpha\in[0,1]$ 为视线线段上的插值参数；式(5)中的三个指示项分别对应通信距离衰减上限、地球及其大气层遮挡安全余量，以及两端终端光机转台的视场锥角约束。星地链路（GSL）则另外采用仰角门限 $\epsilon_g^{\min}$ 判定地平线遮挡。由 $\chi_e(\tau)=1$ 的边构成几何候选图 $\mathcal G_\chi(\tau)$，由 $x_e(\tau)=1$ 的边构成当前承载图 $\mathcal G_x(\tau)$；边 $e$ 在当前连续几何可见窗口内的剩余可用时长定义为 $T_e^{\rm vis}(\tau)=\inf\{u\ge0:\chi_e(\tau+u)=0\}$。

**链路并发容量与随机 PAT 建链模型。** 物理链路转入 $\mathrm{ACTIVE}$ 后，可通过波分复用（WDM）等方式承载多条并发流，边 $e$ 的最大并发流数记为 $C_e$（在传流与在建目标预留容量均计入占用）。建立光链路需经历随机 PAT 过程；本文采用[各向同性视场不确定度（FOU）模型](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FPAT-FOU) [10]，其角方差为：

$$
\sigma^2_{{\rm FOU},e}=\sigma_{\rm att}^2+\Big(\frac{\sigma_{\rm pos}}{d_e}\Big)^2+(\tau_{\rm servo}\,\omega_e)^2,
\tag{6}
$$

其中 $\sigma_{\rm att}$ 与 $\sigma_{\rm pos}$ 分别为姿态角误差与位置误差标准差，$d_e=d_{ij}$ 为星间距离，$\tau_{\rm servo}$ 为转台伺服响应时滞，$\omega_e=\|\dot{\mathbf n}_{ij}\|$ 为视线角速度。式(6)右端三项依次刻画了平台静态姿态抖动、星历位置误差投影到视线角上的不确定度（随距离增大而衰减），以及卫星高速相对运动与转台伺服滞后耦合产生的动态跟踪误差。

扫描网格包含 $M_e$ 个点，第 $i$ 个扫描点的命中概率为 $p_{e,i}$，则单次完整扫描的捕获成功概率为 $p_e^{\rm scan}=1-\prod_{i=1}^{M_e}(1-p_{e,i})$；若该轮扫描失败，固定耗时为 $T_e^{\rm scan,fail}=M_eT_{\rm dwell}$（$T_{\rm dwell}$ 为单点驻留时间），成功扫描的条件耗时分布记为 $F_e^{\rm succ}$。由于单次 PAT 历时远小于轨道几何显著演化尺度，每次建链启动时冻结描述符 $\mathcal D_e^0$（包含启动时刻的 $p_e^{\rm scan}$、$T_e^{\rm scan,fail}$、$F_e^{\rm succ}$ 及扫描次数上限 $K_{\max}$，含首次扫描），并以 $T_e^{\rm stop}$ 和 $J_e\in\{\mathrm{succ},\mathrm{fail}\}$ 分别记录仿真采样得到的实际停止时长与最终捕获结果。

**建链执行与中止。** 仿真器内部维护以采样值 $T_e^{\rm stop}$ 为初值的倒计时。当倒计时归零、链路仍处于可见窗口且 $J_e=\mathrm{succ}$ 时，链路立即转入 $\mathrm{ACTIVE}$；若中途丧失几何可见性或已无任何在网会话引用该边，则立即终止建链并释放两端终端。

**在线可观测量（因果信息边界）。** 为避免“未来信息泄露”并保证在线策略的因果可行性，控制器无法读取仿真器内部预采样的真实停止时长 $T_e^{\rm stop}$ 与成败标签 $J_e$，而只能观测启动时冻结的描述符 $\mathcal D_e^0$ 及已用时长 $T_e^{\rm elapsed}=\tau-\tau_e^{\rm PAT,start}$（$\tau_e^{\rm PAT,start}$ 为本轮 PAT 启动时刻），并据此利用条件分布 $\operatorname{Law}(T_e^{\rm rem},J_e\mid T_e^{\rm stop}>T_e^{\rm elapsed},\mathcal D_e^0)$ 估计剩余建链时间 $T_e^{\rm rem}=T_e^{\rm stop}-T_e^{\rm elapsed}$；真实停止时刻与成败仅在对应物理事件发生时由仿真器揭示。

**端口绑定路径表示。** 候选路径以绑定到具体激光终端的物理边序列表示。与仅关注卫星节点序列的传统拓扑路由不同，端口绑定表示允许同一节点序列对应多种终端配对方案（整个候选池保留评分最优的前八条不同物理边序列），从而在候选层显式区分同边复用与异向终端争用。候选生成与执行核验分别见第 II-C 与 II-E 节。

### B. 随机业务到达与并发会话

**请求到达过程。** 记全网允许的源宿对（OD）集合为 $\mathcal D$。在恒定总到达率 $\lambda>0$ 下，相邻请求到达间隔 $\tau_f^{\rm arr}-\tau_{f-1}^{\rm arr}$ 服从独立同分布指数分布，每次到达以概率 $p_{sd}$ 独立抽取源宿对 $(s_f,d_f)$（满足 $\sum_{(s,d)\in\mathcal D}p_{sd}=1$），则长度为 $|I|$ 的时间区间 $I$ 内源宿对 $(s,d)$ 的新请求到达计数 $N_{sd}(I)$ 服从泊松分布：

$$
\begin{aligned}
\tau_f^{\rm arr}-\tau_{f-1}^{\rm arr}&\overset{\rm iid}{\sim}\operatorname{Exp}(\lambda),\\
\Pr[(s_f,d_f)=(s,d)]&=p_{sd},\\
N_{sd}(I)&\sim\operatorname{Poisson}\bigl(\lambda p_{sd}|I|\bigr),
\end{aligned}\tag{7}
$$

其中 $\tau_f^{\rm arr}$ 为第 $f$ 条请求的到达时刻。对于非平稳或突发流量场景，可预置时变到达率 $\lambda(\tau)$，此时区间 $I$ 内该 OD 对的期望到达数为 $\int_I\lambda(u)p_{sd}\,\mathrm du$。

**服务进度与在网并发。** 每个业务会话携带四元组 $(s_f,d_f,B_f,v_f)$，分别表示源宿节点、初始数据总量与有效传输速率（持续无中断传输需 $B_f/v_f$ 秒，$B_f$ 与 $v_f$ 采用一致的数据量单位）。当获配路径各跳均处于 $\mathrm{ACTIVE}$ 且会话处于服务集合 $\mathcal F^{\rm srv}(\tau)$ 时，剩余待传数据量 $b_f(\tau)$ 以瞬时有效速率 $r_f(\tau)$ 线性减少（记 $[x]^+=\max\{x,0\}$）：

$$
b_f(\tau)=\left[B_f-\int_{\tau_f^{\rm arr}}^{\tau}r_f(u)\,\mathrm du\right]^+,\qquad
r_f(\tau)=v_f\,\mathbf 1\{f\in\mathcal F^{\rm srv}(\tau)\}.
\tag{8}
$$

会话在剩余数据首次归零时完成离网，记离网时刻为 $\tau_f^{\rm fin}=\inf\{\tau\ge\tau_f^{\rm arr}:b_f(\tau)=0\}$。由此定义时刻 $\tau$ 全网处于生命周期内的活跃在网流集合 $\mathcal F(\tau)$（包括接入等待、正常传输与中断待恢复的会话）及瞬时并发总数 $N_{\rm on}(\tau)$：

$$
\mathcal F(\tau)=\{f:\tau_f^{\rm arr}\le\tau<\tau_f^{\rm fin}\},\qquad
N_{\rm on}(\tau)=|\mathcal F(\tau)| .
\tag{9}
$$

即便各策略面对完全相同的外生请求到达时刻与数据量，不同的路由选择也会改变各流的接入等待、切换中断与离网时刻，从而动态改变全网的瞬时并发数 $N_{\rm on}(\tau)$。图 2 以同一组请求轨迹展示了不同选路策略如何改变在网并发。

![随机业务到达和两种策略下的在网并发](figures/traffic-arrivals-and-concurrency.png)

**图 2. 同一业务轨迹在两种策略下的会话时间轴。** 实心圆和空心圆分别表示到达与完成；青色表示传输，琥珀色表示接入等待。

- **到达**：A、B、C 分别在第 1、3.5 和 6 秒到达，两组对比中的到达时刻与会话属性完全相同。
- **选路**：A 到达时有两条候选路：第一条传播时延更短，但含一跳 $\mathrm{OFF}$ 边（终端空闲，冷启动 PAT 需 3 秒就绪）；第二条传播时延略长，但一条背景流已将各跳保持为 $\mathrm{ACTIVE}$ 且仍有剩余容量（该背景流在第 2 秒完成，图中略去）。为单独观察 A 的接入等待，示例设定 B 和 C 的路径不占用 A 两条候选路的终端或容量。
- **服务**：策略甲仅按传播时延选第一条路，A 在第 1 秒发起 PAT、第 4 秒就绪并开始传输，第 8 秒完成；策略乙优先利用现成链路选第二条路，A 到达即传、第 5 秒完成（两组均连续传输 4 秒）。
- **并发计数**：至第 6.5 秒时，策略甲下 A、B 在传且 C 在等待，$N_{\rm on}(6.5)=3$；而策略乙下 A 已提前离网，仅 B、C 在网，$N_{\rm on}(6.5)=2$。

**在线观测与配对实验口径。** 在线策略仅能读取已到达会话、当前资源状态及获准前瞻的星历窗口（例如图中的流 C 直到第 6 秒到达后才进入决策视野）；各方法在配对测试中共享完全相同的外生请求轨迹，而等待与离网时刻则随各自调度决策内生演化。

### C. 候选路径生成、就绪时间与先建后拆主动切换

每轮决策在抽取排列前，先基于结算后的共同网络快照，为每条已到达且未完成的活跃流 $f\in\mathcal F_n=\mathcal F(t_n)$ 生成有界候选路径池：

$$
\mathcal P_{f,n}=\{\widetilde P^1_{f,n},\ldots,\widetilde P^{J_{f,n}}_{f,n}\},
\tag{10}
$$

其中 $J_{f,n}=|\mathcal P_{f,n}|$ 满足 $0\le J_{f,n}\le J_{\max}$（每流新路径预算初值取 $J_{\max}=8$）。搜索保证路径源宿正确、无环、各跳当前几何可见，且同一路径内部不存在终端指向冲突（即各终端满足 $\sum_{e\in\mathcal L_{i,k}} u_e\le 1$）。

**BTRDR 候选评分与前八条路径搜索。** 候选路径沿用文献 [3] 的 [BTRDR 混合 max–sum 代价](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FBTRDR-AStar)，在当前几何可见的端口绑定图上取评分最小的前八条无环物理路径。令 $a_{e,n}$ 为传播时延、逐跳处理时延与捕获风险惩罚之和，$b_{e,n}$ 为瓶颈建链代价与剩余可见寿命惩罚之和，路径分数定义为：

$$
C^{\rm BTRDR}_n(\widetilde P)=\sum_{e\in\widetilde P} a_{e,n}
+\max_{e\in\widetilde P} b_{e,n},
\qquad
\begin{aligned}
a_{e,n}&=d_e(t_n)/c_{\rm L}+T^{\rm proc}-\beta_r\ln p_{e,n}^{\rm acq},\\
b_{e,n}&=\beta_s\,\widehat T^{\rm PAT}_{e,n}+\beta_l/T_e^{\rm vis}(t_n).
\end{aligned}
\tag{11}
$$

其中，$p_{e,n}^{\rm acq}$ 为待建边可观测的一轮捕获概率（可复用 $\mathrm{ACTIVE}$ 边取 $p_{e,n}^{\rm acq}=1$、$\widehat T^{\rm PAT}_{e,n}=0$ 并保留寿命惩罚；$\mathrm{PAT}$ 边取条件剩余时间估计与已知捕获描述符；$\mathrm{OFF}$ 边取冷启动扫描均值与捕获概率；几何不可见、剩余窗口为零或捕获概率为零的边直接排除）。式(11)采用“加和 + 最大值”的混合代价结构具有明确的物理含义：加和项 $\sum a_{e,n}$ 对应端到端逐跳累积的传播与处理时延，以及将各跳独立捕获概率乘积取负对数后转化的加性风险惩罚；最大值项 $\max b_{e,n}$ 则刻画了多跳并行建链下的“木桶效应”（路径就绪受制于最慢一跳的 PAT 耗时）以及最短剩余可见窗口寿命瓶颈。秒制原型权重取 $\beta_s=1$、$\beta_r=1\,\mathrm{s}$、$\beta_l=1\,\mathrm{s}^2$；名义 PAT 原型未提供捕获概率时风险项取零，正式随机 PAT 实验则输入可观测捕获概率。

搜索算法将 BTRDR 的状态扩展 A* 扩展为依次输出前八条不同物理边序列：搜索状态跟踪当前节点、已访问节点、端口使用与累计瓶颈代价，以反向加和距离作为剩余代价下界，并在弹出目标状态时按分数升序收集候选（分数相同时优先选择当前异向终端冲突更少者，其余平局按固定端口边遍历顺序打破）。当前在服路径和在建目标由“保持”与“取消”动作表达，不计入这八条新路径；可用路径不足八条时按实际数目返回。

**候选池冻结与轮内动态掩码。** 生成阶段刻意保留结构合法但暂时与其他会话占用冲突的路径，其核心动机是为异构图保留跨流“潜在需求可见性”：先行动的流借此能够通过图消息感知后行动流对关键终端的迫切需求，从而具备主动让路或撤销冲突目标的信息基础。轮内固定候选路径的身份与编号，仅在每条流行动后刷新资源特征及可行动作掩码。例如，流 B 的某候选路径若使用流 A 当前占用的终端，只要流 A 先取消该在建目标并释放终端，该路径在轮到流 B 行动时即可通过掩码；若流 B 的所有新路径均被屏蔽，流 B 仍可保持现状或取消自身已有的在建目标。需注意，只有绑定至同一物理边的流才可共享该边，流 $f$ 在边 $e$ 上的实际服务满足 $y_{f,e}(\tau)\le x_e(\tau)$。

**先建后拆（MBB）与并发资源并集。** 为尽可能消除动态拓扑断链造成的业务中断，系统默认采用“先建后拆（Make-Before-Break, MBB）”主动切换协议。在切换过渡期间，流 $f$ 的旧服务路径 $\widetilde P_f^{\rm srv}$ 与并行建链中的新目标路径 $\widetilde P_f^{\rm tar}$ 共同维持对激光终端的占用，全网实际锁定的物理边集合 $\mathcal L^{\rm req}$ 按两者并集核算（若新旧路径共享同一物理边，该边只计一次终端占用）：

$$
\mathcal L^{\rm req}=\bigcup_{f\in\mathcal F_n}\big(\widetilde P_f^{\rm srv}\cup\widetilde P_f^{\rm tar}\big).
\tag{12}
$$

**路径级随机就绪时间与窗口就绪概率。** 对已完成端口绑定并通过终端互斥与容量检查的路径 $\widetilde P$（为简化记号，下文在上下标中将 $\widetilde P$ 简记为 $P$），记其上尚未激活的物理边集合为 $\mathcal B_P$，整条路径在当前连续可见窗口内的最早失效时长为 $T_P^{\rm vis}(\tau)=\min_{e\in\widetilde P}T_e^{\rm vis}(\tau)$（当前快照下省略 $\tau$）。在当前时刻起算的尺度下，定义路径全部未激活跳的瓶颈剩余停止时长 $T_P^{\rm ready}$ 与窗口内成功就绪事件 $G_P$（约定 $\max\varnothing=0$）：

$$
T_P^{\rm ready}=\max_{e\in\mathcal B_P}T_e^{\rm rem},\qquad
G_P=\{\forall e\in\mathcal B_P,\ J_e=\mathrm{succ}\}\cap\{T_P^{\rm ready}<T_P^{\rm vis}\},\qquad \max\varnothing=0.
\tag{13}
$$

由于各跳并行执行 PAT，整条路径的就绪取决于最后完成建链的那一跳，且所有未激活跳必须在路径最早几何失效时刻 $T_P^{\rm vis}$ 之前均捕获成功。在各跳捕获过程条件独立的设定下，给定当前状态与策略可读的建链信息 $\mathcal I_e^{\rm PAT}=(\mathcal D_e^0,T_e^{\rm elapsed})$，路径 $\widetilde P$ 在当前可见窗口内全跳成功就绪的条件概率 $p_P$ 可解析计算为：

$$
p_P=\Pr(G_P\mid S_n,\widetilde P)=\prod_{e\in\mathcal B_P}\Pr(J_e=\mathrm{succ},T_e^{\rm rem}<T_P^{\rm vis}\mid\mathcal I_e^{\rm PAT}).
\tag{14}
$$

当所有跳均已激活（$\mathcal B_P=\varnothing$）时，$p_P=1$ 且 $T_P^{\rm ready}=0$；若任一跳扫描重试耗尽或提前失去可见性，则立即撤销对应目标路径并释放不再被引用的资源（若旧路仍可用，则继续沿旧路传输）。在各非激活跳条件独立并行建链下，路径剩余停止时长 $T_P^{\rm ready}=\max_{e\in\mathcal B_P}T_e^{\rm rem}$ 的精确条件分布函数为单跳条件分布函数之积 $F_P(t)=\prod_{e\in\mathcal B_P}F_e(t)$（包含每跳在条件事件 $\{T_e^{\rm stop}>T_e^{\rm elapsed}\}$ 下的全部分段扫描质量与末端失败点质量）；由此直接给出路径级条件期望 $\mathbb E[T_P^{\rm ready}\mid\mathcal I_P^{\rm PAT}]=\int_0^{T_P^{\max}}(1-F_P(t))\,\mathrm dt$ 与 P90 分位数 $Q_{0.9}(T_P^{\rm ready})=\inf\{t\ge 0:F_P(t)\ge 0.9\}$，避免在多跳随机 PAT 下通过“先算逐跳期望/P90 再取最大值”引入系统性乐观低估。

### D. 事件驱动决策与状态流转

系统采用基于连续物理时间的事件驱动架构，并叠加固定周期 $T_{\rm chk}=1\text{ s}$ 作为心跳检查基准（为“先建后拆”提供周期性的提前触发窗口，防止在长时间无突发物理事件时错过最佳提前建链时机）。策略会在以下物理事件发生时被触发调用：周期心跳检查到达、新业务请求到达、在服链路失效引发中断，以及物理事件释放终端或链路容量（流完成离网、切换后释放旧路、建链失败均可能触发资源释放）。若某次 PAT 成功仅使链路进入 $\mathrm{ACTIVE}$，环境立即更新链路状态；若在建目标路径已具备传输条件，环境同样立即启用该路径开始传输，策略则留待下一次触发事件再运行。相邻决策时刻的物理间隔记为 $\Delta t_n=t_{n+1}-t_n$。

在每个决策时刻 $t_n$，系统严格按照以下四步因果序执行状态结算与决策推进：

1. **服务与成本积分结算**：按上一决策区间 $[t_{n-1},t_n)$ 的服务状态积分结算数据交付量与系统成本，判定已传输完毕的离网流（$b_f=0$）并移除其对终端及链路容量的全部占用。
2. **几何演化与故障处理**：依当前时刻星历核验链路可见性。若在服路径失效，未完成的流转入中断状态并解除旧路资源占用（若已有在建目标路径则继续建链）；若某跳 PAT 重试耗尽或失去可见性，则撤销所有依赖该跳的目标路径，释放不再被其他路径引用的终端和容量。随后登记同刻到达的新请求。
3. **目标路径就绪后自动切换**：当目标路径各跳均进入 $\mathrm{ACTIVE}$ 且持有容量预留时，在同一事件时刻将业务切换至新路并释放旧路多余资源；若为首次接入，则即刻开始传输并累计交付数据。
4. **逐流选路并整批执行**：基于结算后的共同快照为各流生成候选池，按本轮独立均匀抽取的排列依次行动并实时更新临时资源记录（轮内所有生成步保持在同一物理时刻 $t_n$）；全部流选择完毕后，环境核验最终联合分配，统一预留资源并并行启动所需 PAT。

![决策时刻的四步结算及轮内顺序选路](figures/event-settlement-and-sequential-routing.png)

**图 3. 一次决策的事件结算与逐流选路。** 上半部分对应第 II-D 节的四步结算顺序，下半部分展开第 4 步。假设本轮 A 排在 B 前面，B 按 A 更新后的临时资源记录和图消息选路，全部流选完后整批提交；图中箭头表示轮内处理顺序，各步均发生于同一物理时刻 $t_n$。

### E. 流智能体的行动顺序与可行性核验

**确定本轮顺序。** 在时刻 $t_n$ 完成第 II-D 节前三步结算及新请求登记后，设当前活跃且未完成的在网流集合为 $\mathcal F_n$（共有 $K_n=|\mathcal F_n|$ 条流，若 $\mathcal F_n=\varnothing$ 则执行空分配）。每条流视为一个智能体，每轮独立从 $\mathcal F_n$ 的全排列中均匀抽取行动顺序 $\sigma_n\sim\mathrm{Unif}(\mathfrak S(\mathcal F_n))$，记第 $k$ 个行动的流为 $f_{n,k}=\sigma_n(k)$。采用“轮内逐流顺序决策 + 均匀随机排列”的设计旨在同时克服两类缺陷：一方面，相较于各流基于同一快照并行提案，逐流实时刷新临时占用可在策略生成阶段直接杜绝激光终端异向互斥冲突，无需事后引入启发式仲裁器；另一方面，相较于固定按到达先后或流编号排序，每轮独立均匀抽样使各流处于任一顺位的先验概率均等，从机制上避免了排位靠后流的长期饥饿。同时，已登记的请求即便排在后面，其候选路径也会在轮初入池，从而为先行动的流提供潜在资源需求信息。

**核验并记录逐流动作。** 轮初先将现有在传路径、在建目标及容量预留写入临时资源记录。轮到流 $f_{n,k}$ 行动时，共享 Actor 可从可行集合中选择一条端口绑定候选路径、保持当前安排（$\mathsf h$，涵盖继续等待、继续沿原路传输或继续建原目标；选中与当前安排相同的动作亦归为保持），或在已有在建目标时取消该目标（$\mathsf c$）。

每一步的动作掩码均依据当前临时资源记录严格核验四项物理约束：终端异向互斥（$\sum_{e\in\mathcal L_{i,k}}u_e\le 1$）、几何可见性（$u_e\le\chi_e$）、先建后拆资源并集（$\mathcal L^{\rm req}=\bigcup_f(\widetilde P_f^{\rm srv}\cup\widetilde P_f^{\rm tar})$）以及链路并发容量上限（占槽流数 $\le C_e$）。Actor 结合路径分数、业务紧迫性与预期代价在通过掩码的可行动作间取舍：选定新路则更新在建目标并按 MBB 保留旧服务路径；取消目标则移除该目标的资源引用，但仍被其他在服或在建路径引用的终端与容量继续保留占用。每次写入后按第 IV-D 节刷新相关特征与消息，供后续流决策使用。

**两流争用示例。** 假设流 A 先选并占用卫星 $i$ 上的某终端指向 $j$。轮到流 B 时，若流 B 需同一终端改指 $k$，对应候选会被掩码屏蔽；但若流 B 复用同一物理边 $i$–$j$ 且尚有剩余容量，则仍可通过掩码。反过来，若 A 行动时两条路径都可行，A 可借助终端争用消息 $m^{\rm port}$ 感知 B 的备路代价，进而自主决定是否主动绕行以将终端让给 B。不过，若 B 排在 A 之后且直到 B 行动时才取消目标并释放 A 所需的资源，A 需等到下一次决策时刻才能利用该资源。第 VI 节据此对比随机排列与固定到达顺序。

**整批提交。** 轮内所有生成步均发生在同一物理时刻 $t_n$。设第 $k$ 步采样的动作为 $u_{n,k}$，整轮动作序列 $u_n=(u_{n,1},\ldots,u_{n,K_n})$ 经确定性译码得到全网联合分配 $A_n=\mathcal D(S_n,u_n)$。由于从可行初态出发且每步掩码均严格维持约束，环境对最终联合分配核验无误后即整批提交执行，物理时间随之推进至下一事件时刻。

### F. 链路并发容量约束

每条物理边 $e$ 的链路并发容量为 $C_e$（基准实验取 $C_e=C_{\max}$），系统采用“提交即预留”记账规则。记流 $f$ 在时刻 $\tau$ 是否正在边 $e$ 上实际传输为 $y_{f,e}(\tau)\in\{0,1\}$，是否已为在建目标预留该边容量为 $\tilde y_{f,e}(\tau)\in\{0,1\}$，则任一物理时刻边 $e$ 的在传与预留总占用流数须满足：

$$
\sum_{f\in\mathcal F(\tau)}\max\{y_{f,e}(\tau),\tilde y_{f,e}(\tau)\}\le C_e\,u_e(\tau),\qquad \forall e,\tau,
\tag{15}
$$

其中 $u_e(\tau)$ 指示边 $e$ 是否占用两端终端；实际在传流数为 $N_e^{\rm srv}(\tau)=\sum_{f\in\mathcal F(\tau)}y_{f,e}(\tau)$，计入预留的总占用量为 $N_e^{\rm used}(\tau)=\sum_{f\in\mathcal F(\tau)}\max\{y_{f,e}(\tau),\tilde y_{f,e}(\tau)\}$。若同一条流在同一条边上既在服务又持有目标路径预留，只计为一个容量单位；已占用两端终端的边，其剩余可用容量为 $C_e-N_e^{\rm used}(\tau)$。轮内逐流核验与整批提交严格采用同一计数规则。

![链路三态与并发容量计数示例](figures/link-states-and-capacity-accounting.png)

**图 4. 物理链路状态与容量计数。** （a）OFF 链路的在传量与预留量均为零；PAT 阶段可预留容量，进入 ACTIVE 后方可传输。（b）示例链路并发容量 $C_e=4$：A 正在传输，B 已为途经该边的目标路径预留容量，C 的在服路径与目标路径均经过该边（只计一次），三条流共占用 3 个容量单位。

### G. 星历传播与几何相位

低轨卫星网络的拓扑演化由空间开普勒轨道动力学与摄动模型严格决定。为了在有限星历采样数据与无限期稳态控制分析之间建立精确映射，系统采取以下轨道建模：
- **[高精度解析轨道传播](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FWalker-J2-Ephemeris)**：综合考虑地球引力中心场与 $J_2$ 摄动项，精确推演任意连续物理时刻 $\tau$ 的卫星三维空间坐标，彻底消除离散时间快照线性插值引入的几何误差。
- **几何相位表示**：以几何相位向量 $Z_n$ 记录卫星相对轨道相位、轨道面方位与地转角，刻画星座拓扑随时间演化的循环结构；平均成本稳态分析所需的遍历条件见第 III-C 节。

## III. 半马尔可夫决策模型

由于光通信建链耗时、拓扑可见窗口与业务传输过程跨越连续物理时间，且路由控制由离散物理事件异步触发，我们将低轨全光多流主动路由问题形式化为[连续时间半马尔可夫决策过程（Semi-Markov Decision Process, SMDP）](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FSMDP) [11]。

### A. 状态、动作与转移

在事件驱动仿真中，决策间隔长度随物理事件变化：例如第 1 秒有新请求到达，第 1.3 秒有会话完成，直到第 2 秒才触发周期心跳检查，两次相邻决策间隔分别为 0.3 秒和 0.7 秒。SMDP 通过联合转移同时刻画“下一次决策时看到的网络状态”与“到达该时刻所经过的物理时间”。

在第 $n$ 个决策时刻 $t_n$，全网信息状态 $S_n$ 定义为融合几何、信道、业务与前瞻信息的八元组：

$$
S_n=\big(Z_n,\ T_n^{\rm chk,rem},\ \Gamma_n^H,\ \mathcal Q_n,\ \mathcal F_n,\ \mathbf P_n^{\rm srv},\ \mathbf P_n^{\rm tar},\ \Theta_n\big).
\tag{16}
$$

各分量定义如下：
- **$Z_n$**：外生几何拓扑相位状态，显式封装相对轨道相位角与地转角，用于表征星座拓扑的周期演化。
- **$T_n^{\rm chk,rem} \in [0, T_{\rm chk}]$**：距下一次固定周期心跳检查（默认 $T_{\rm chk}=1\text{ s}$）的剩余物理时间。
- **$\Gamma_n^H$**：从当前时刻向前瞻窗口 $H$ 秒推演的时变拓扑几何可见性 $\chi_e$、星间距离变化率及由此导出的候选链路 PAT 描述符序列。
- **$\mathcal Q_n$**：底层物理资源状态，封装终端指向与配对状态、各物理边离散三态 $q_e\in\{\mathrm{OFF},\mathrm{PAT},\mathrm{ACTIVE}\}$、在传流数 $N_e^{\rm srv}$、计入预留的总占用量 $N_e^{\rm used}$，以及正在进行 PAT 的已耗时 $T_e^{\rm elapsed}$ 与启动时冻结的捕获描述符 $\mathcal D_e^0$。
- **$\mathcal F_n = \mathcal F(t_n)$**：当前时刻处于生命周期内的活跃在网流集合，每条流包含源宿 $(s_f,d_f)$、初始数据量 $B_f$、剩余待传量 $b_f(t_n)$、标称速率 $v_f$ 及离散服务状态（等待接入、正常传输或中断挂起）。
- **$\mathbf P_n^{\rm srv}=(\widetilde P_f^{\rm srv})_{f\in\mathcal F_n}$**：各流当前的在服传输路径（端口绑定物理边序列）；处于等待接入或中断状态的流该项为空。
- **$\mathbf P_n^{\rm tar}=(\widetilde P_f^{\rm tar})_{f\in\mathcal F_n}$**：各流已提交并完成容量预留、正在等待就绪的目标路径；无在建目标时为空。先建后拆期间，流仍沿 $\widetilde P_f^{\rm srv}$ 传输并等待 $\widetilde P_f^{\rm tar}$ 就绪；切换完成后 $\widetilde P_f^{\rm tar}$ 成为新的在服路径并清空原目标记录。
- **$\Theta_n$**：外生业务到达规则参数（到达率 $\lambda$ 与源宿对分布 $p_{sd}$）。环境据此随机生成请求到达时刻与源宿，而新请求仅在到达之后才进入 Actor 的在线观测。

给定当前状态 $S_n=s$ 及各流按随机排列依次采样的动作序列 $u_n$，环境执行确定性译码得到的全网联合分配 $A_n=\mathcal D(S_n,u_n)$。下一决策状态 $S_{n+1}$ 与所经物理时间 $\Delta t_n$ 服从联合转移核 $K(\cdot,\cdot\mid s,A)$：

$$
(S_{n+1},\Delta t_n)\mid (S_n=s,A_n=A)\ \sim\ K(\mathrm ds',\mathrm d(\Delta t)\mid s,A),\qquad A=\mathcal D(s,u_n).
\tag{17}
$$

给定同一状态 $s$ 与同一联合分配 $A$，后续物理演化由两者共同确定：例如执行 $A$ 后若在 $0.3\text{ s}$ 时到达新请求（此前无其他触发事件），则 $\Delta t_n=0.3\text{ s}$ 且新流进入 $S_{n+1}$；若直到 $0.7\text{ s}$ 后的心跳检查才触发下次决策，则 $\Delta t_n=0.7\text{ s}$ 且 $S_{n+1}$ 记录期间已结算的传输进度与链路状态。在线策略仅使用 $S_n$ 中的可观测信息，不预知未到达请求及未揭示的 PAT 结果。

### B. 物理时延、系统成本与无重复计费原则

系统等待与中断成本均按“在网流数 × 物理时间”（即流秒）连续累计：例如一条流等待 2 秒、另一条流同时等待 1 秒，即使等待区间重叠，仍合计为 3 流秒；服务中断亦按相同口径累计并单独赋权。采用流秒时间积分具有两重优势：一方面，由排队论中的 Little 定律可知，稳态下的单位时间累计等待流秒与单流平均等待时长成正比；另一方面，该指标在多流并发场景下天然满足跨流线性可加性，便于在事件驱动区间内精确结算。

对于在时刻 $\tau$ 处于正常传输状态的业务流 $f\in\mathcal F^{\rm srv}(\tau)$，其端到端瞬时传输时延由空间光传播时延与逐跳星载 OEO 再生处理时延共同决定：

$$
\mathrm{Lat}_f(\tau)=\sum_{e\in\mathcal E_f^{\rm srv}(\tau)}\Big[\frac{d_e(\tau)}{c_{\rm L}}+T^{\rm proc}\Big],
\tag{18}
$$

其中：
- $\mathcal E_f^{\rm srv}(\tau)$ 为流 $f$ 在时刻 $\tau$ 获配在服路径上的有序物理链路集合；
- $d_e(\tau) = \|\mathbf r_j(\tau) - \mathbf r_i(\tau)\|$ 为物理边 $e$ 两端在时刻 $\tau$ 的瞬时空间欧氏距离，$c_{\rm L}\approx 2.9979\times 10^8\ \mathrm{m/s}$ 为真空光速；
- $T^{\rm proc}$ 为星载 OEO 节点的逐跳中继再生与交换固定处理时延（默认取 $5\ \mathrm{ms}$）。当路径跳数较多时，累积的逐跳处理时延与长跨度空间传播时延处于同一可比量级，从而在路径跳数与空间几何距离之间形成直接权衡。

在决策区间 $I_n=[t_n,t_{n+1})$ 内，单阶段连续时间系统综合成本 $c_n$ 定义为等待、中断与归一化传输时延的时间积分，加上该轮实际执行切换与建链动作的固定硬件开销：

$$
c_n=\int_{I_n}\Big[w_wW(\tau)+w_oO(\tau)+w_d\!\!\sum_{f\in\mathcal F^{\rm srv}(\tau)}\!\!\frac{\mathrm{Lat}_f(\tau)}{\mathrm{Lat}_{\rm ref}}\Big]\mathrm d\tau
+w_sN_n^{\rm sw}+w_pN_n^{\rm start}.
\tag{19}
$$

各符号含义及标定原则如下：
- **$W(\tau), O(\tau)$**：分别为时刻 $\tau$ 全网处于等待接入排队状态的会话数 $\sum_{f\in\mathcal F(\tau)}\mathbf 1\{f\text{ 等待接入}\}$ 与因链路失效中断挂起的会话数 $\sum_{f\in\mathcal F(\tau)}\mathbf 1\{f\text{ 中断挂起}\}$；
- **$\mathrm{Lat}_{\rm ref}$**：标称基准参考时延归一化常数；
- **$w_w, w_o, w_d$**：权重系数采用“等效等待流秒”标定，默认固定等待权重 $w_w \equiv 1$、中断权重 $w_o \ge w_w$，并依据端到端时延容忍度校准时延权重 $w_d \ge 0$；
- **$N_n^{\rm sw}, N_n^{\rm start}$ 与 $w_s, w_p$**：分别为时刻 $t_n$ 实际触发主动切换的流数与新启动 PAT 的物理边数。**无重复计费原则**：由于切换导致的等待与中断已充分计入 $W(\tau)$ 与 $O(\tau)$ 的时间积分，$w_s,w_p \ge 0$ 仅用于刻画积分之外的纯硬件动作损耗（如激光器开关能耗或转台机动损耗）；主线基准实验一律取 $w_s=w_p=0$，避免与连续积分项重复计费。

### C. 长期优化目标与遍历稳态条件

系统的长期优化目标定义为最小化全网单位物理时间的期望平均成本率 $J_c(\pi)$：

$$
J_c(\pi)=\limsup_{N\to\infty}\frac{1}{\mathbb E_\pi[t_N-t_0]}\;\mathbb E_\pi\Big[\sum_{n=0}^{N-1}c_n\Big],\qquad \min_\pi J_c(\pi),
\tag{20}
$$

其中 $N$ 为离散决策步数，$t_N - t_0 = \sum_{n=0}^{N-1} \Delta t_n$ 为累计物理历时，$\mathbb E_\pi[\cdot]$ 表示在策略 $\pi$ 与转移核 $K$ 诱导测度下的期望，$\limsup$ 为上极限算子。

对平均成本率进行稳态遍历分析的前提是网络具备消化注入业务的能力（即系统平均积压成本有界）。在动态星间网络中，单边并发容量 $C_e$、有限可见窗口以及多跳端口竞争均会压缩网络实际承载上限；若平均到达负载超出拓扑实际服务容量上限，积压成本将发散，此时系统改用有限物理观测时域 $T_{\rm obs}$ 内的累积成本率 $J_{c,T_{\rm obs}}$ 进行评估。

### D. Bellman 方程与主动切换准则

提前建链可能在当前阶段增加其他流的端口等待，也可能减少在服流在旧路失效后的业务中断。[Bellman 方程](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FBellman) 将“当前物理区间的实际超额成本”与“下一状态的长期差分价值”纳入同一尺度权衡。

令 $\mathcal A(s)=\{\mathcal D(s,u):u\text{ 为可生成序列}\}$ 为状态 $s$ 下可行的全网联合分配集合，记单步期望成本为 $\bar c(s,A)=\mathbb E[c_n\mid S_n=s,A_n=A]$，期望决策持时为 $\overline{\Delta t}(s,A)=\mathbb E[\Delta t_n\mid S_n=s,A_n=A]$。记全局最优长期平均成本率为 $J_c^\star = \min_\pi J_c(\pi)$，对应的最优差分价值函数（Differential Value Function）$V_c^\star(s)$ 满足连续时间 SMDP 平均成本 Bellman 最优性方程：

$$
V_c^\star(s)=\min_{A\in\mathcal A(s)}\Big\{\bar c(s,A)-J_c^\star\overline{\Delta t}(s,A)+\mathbb E\big[V_c^\star(S')\mid s,A\big]\Big\}.
\tag{21}
$$

其中，$V_c^\star(s)$ 刻画从状态 $s$ 出发相对于稳态平均水准的长期相对成本，$-J_c^\star\overline{\Delta t}(s,A)$ 则扣除了本步期望持时对应的稳态基准成本（即“时间机会成本”）。由于在连续时间 SMDP 中不同联合分配往往诱导不同的期望决策间隔 $\overline{\Delta t}(s,A)$，扣除该基准项才能将跨度不同的动作置于同一平均成本率尺度下进行公平比较。此处全状态最优值作为同一执行协议下的理论参照，局部观测策略的可达性能另由实验评估。

考虑某条流面临“维持在服旧路”与“启动提前主动切换”的抉择，分别记对应的两种全网联合分配为 $A^{\rm keep}$ 与 $A^{\rm sw}$，并定义三项差值：

- **即时成本差**：$\Delta c=\bar c(s,A^{\rm sw})-\bar c(s,A^{\rm keep})$，表示切换相对保持在本阶段多付出的期望即时成本；
- **期望持时差**：$\Delta t_{\rm sw}=\overline{\Delta t}(s,A^{\rm sw})-\overline{\Delta t}(s,A^{\rm keep})$，表示两种分配下距下一次决策事件的期望物理间隔差；
- **后续差分价值改善量**：$\Delta V=\mathbb E[V_c^\star(S')\mid s,A^{\rm keep}]-\mathbb E[V_c^\star(S')\mid s,A^{\rm sw}]$，表示切换后进入更优后续状态所省下的未来相对成本（因 $V_c^\star$ 衡量相对成本、越小越好，故取 $\text{keep}-\text{sw}$）。

根据 Bellman 最优性原理，将式(21)中 $A^{\rm sw}$ 与 $A^{\rm keep}$ 的单步代价作差并移项，可得**启动主动切换严格优于维持现状的充分必要条件：**

$$
\boxed{\Delta c-J_c^\star\Delta t_{\rm sw}<\Delta V.}
\tag{22}
$$

式(22)在全网联合分配层面给出了“先建后拆”跨期权衡的精确解读：

- **为何减去 $J_c^\star\Delta t_{\rm sw}$**：不同动作可能诱发不同的期望决策间隔（$\Delta t_{\rm sw}\neq 0$），步长更长的动作即使按最优稳态速率运行也会自然累计更多成本。扣除 $J_c^\star\Delta t_{\rm sw}$ 即扣除了因步长差异产生的稳态基准成本（时间机会成本），使比较聚焦于超出稳态水准的**净超额成本**；当两动作不改变下一事件期望间隔（$\Delta t_{\rm sw}=0$）时，式(22)退化为 $\Delta c < \Delta V$。
- **跨期决策直觉**：即使提前建链在当前阶段因锁定额外终端而推高了即时成本（$\Delta c > 0$），只要其通过避免未来断链中断或促成同边复用所换取的长期价值改善 $\Delta V$ 超过经持时校正后的净超额成本，主动切换便严格占优。

### E. 复用、争用与主动切换的局部分析

为了揭示图神经网络策略与传统单流启发式规则的本质差异，本节在微观层面分四步推导[单边复用、多跳并行复用、异向端口争用翻转及先建后拆时间收益](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FMBB-and-Contention)的解析表达式。

#### 1) 单链路首达复用等待节省（Link-Level Reuse）

固定当前网络分配，设已有流正在使用或正在建立物理边 $e$。此时若有一条新流到达且其路径其余各跳均已就绪，该流即可直接复用边 $e$ 的既有建链进度。记边 $e$ 冷启动建链的固定基准时长为 $\eta_e$，当前时刻距该边就绪仅剩 $r_e\in[0,\eta_e]$（若边已处于 $\mathrm{ACTIVE}$ 则 $r_e=0$）。

- **单次到达的等待减少量**：若新流在距离当前时刻 $u\ge 0$ 后到达，其等待节省为 $\eta_e-(r_e-u)^+$：
  - 当 $u\ge r_e$ 时，新流到达时边 $e$ 已就绪，可完整省去冷启动时长 $\eta_e$；
  - 当 $u<r_e$ 时，新流只需等待剩余的 $r_e-u$，省去 $\eta_e-(r_e-u)$。
- **确定性 PAT 下的期望节省**：设首条可复用新流的到达间隔 $T_1\sim\operatorname{Exp}(\bar\lambda_e)$（$\bar\lambda_e>0$），有效持续可见窗口为 $W=W_e^{\rm eff}=\min\{U_e^{\rm ref},(h_e-\eta_e)^+\}$（其中 $U_e^{\rm ref}$ 为现有在服流持续占用边 $e$ 的参考时长，$h_e=\min\{T_e^{\rm vis},H\}$ 为剩余可见时长与前瞻窗口的交集），并记截断分界点 $m=\min\{W,r_e\}$。对 $u\in[0,W]$ 积分可得边 $e$ 为首达流提供的期望等待节省：

$$
S_e^{(1)}=\int_0^W [\eta_e-(r_e-u)^+]\,\bar\lambda_e e^{-\bar\lambda_e u}\,\mathrm du
=(\eta_e-r_e)(1-e^{-\bar\lambda_e W})+\frac{1-e^{-\bar\lambda_e m}}{\bar\lambda_e}-m e^{-\bar\lambda_e W}.
\tag{23}
$$

> **物理直觉**：式(23)表明单边复用收益随剩余建链时间 $r_e$ 减小、有效复用窗口 $W$ 延长及潜在到达率 $\bar\lambda_e$ 提高而单调增大。特别地，当链路已激活（$r_e=0\Rightarrow m=0$）时，式(23)退化为 $\eta_e(1-e^{-\bar\lambda_e W})$，即“冷启动时长 × 窗口内至少到达一条可复用流的概率”。

- **随机 PAT 下的推广**：当建链耗时 $T_e^{\rm stop}$ 与成败标记 $J_e$ 均随机时，记 $T_e^{\rm cold}(u)$ 为在时刻 $u$ 假想冷启动的停止时长，$T_e^{\rm rem}=T_e^{\rm stop}-T_e^{\rm elapsed}$ 为保有分支的剩余建链时长，$f_{T_1}(u\mid S_n)$ 为首流到达条件密度。仅在两分支均能在窗口内成功就绪的可比事件集合 $\mathcal E_e(u) = \{u < U_e^{\rm ref},\, J_e^{\rm keep}=J_e^{\rm cold}(u)=\mathrm{succ},\, \max(u,T_e^{\rm rem})<h_e,\, u+T_e^{\rm cold}(u)<h_e\}$ 上取条件期望，式(23)即严格推广为：

$$
S_e^{(1)}=\int_0^{h_e}\mathbb E\left[\mathbf 1_{\mathcal E_e(u)}\big(T_e^{\rm cold}(u)-(T_e^{\rm rem}-u)^+\big)\mid T_1=u,\ S_n\right] f_{T_1}(u\mid S_n)\,\mathrm du.
\tag{24}
$$

#### 2) 并行建链下的端到端路径级复用收益

将单链路分析推广至多跳端到端路径。设新流 B 所选路径包含待建边 $e$，路径其余各跳的最晚就绪时间为 $M$，B 到达时边 $e$ 的剩余建链时长为 $r_{B,e}$。由于路径各跳并行建链，冷启动等待 $T_B^{\rm cold}$、复用等待 $T_B^{\rm reuse}$ 与端到端净节省 $\Delta T_B$ 分别为：

$$
\begin{aligned}
T_B^{\rm cold}&=\max\{\eta_e,M\},\qquad T_B^{\rm reuse}=\max\{r_{B,e},M\},\\
\Delta T_B&=\max\{\eta_e,M\}-\max\{r_{B,e},M\}.
\end{aligned}
\tag{25}
$$

- **何时缩短端到端等待（木桶效应）**：由式(25)可知，$\Delta T_B>0$ 当且仅当 $\eta_e>M$ 且 $r_{B,e}<\eta_e$。换言之，**局部边复用并不必然带来端到端加速**——一旦其余各跳的瓶颈耗时满足 $M\ge\eta_e$，复用边 $e$ 虽可免去该跳重复建链开销，但整条路径的就绪时刻已被其他慢跳锁定，端到端等待并不会缩短。

进一步，考虑流 B 所需的关键终端正被流 A 独占的情形。在其余各跳瓶颈同为 $M$ 时，对比两种策略的端到端等待：
- **同边共享**：复用流 A 所在边 $e$，需等待边就绪（$r_{B,e}$）与边上释放出空闲容量槽（$T_{\rm slot}^{\rm wait}$）；
- **异向改指**：强行让该终端改指新邻星，需串行等待终端释放（$T_{\rm port}^{\rm wait}$）并重新冷启动新边（$\eta_{\rm new}$）。

两者耗时及净节省量满足：

$$
\begin{aligned}
T_B^{\rm share}&=\max\{M,T_{\rm slot}^{\rm wait},r_{B,e}\},\\
T_B^{\rm repoint}&=\max\{M,T_{\rm port}^{\rm wait}+\eta_{\rm new}\},\\
\Delta T_B^{\rm port}&=T_B^{\rm repoint}-T_B^{\rm share},
\end{aligned}
\tag{26}
$$

其中 $\Delta T_B^{\rm port}>0$ 表示同边共享更快就绪。可见，异向改指需串行叠加 $T_{\rm port}^{\rm wait}+\eta_{\rm new}$ 且易引发额外冲突，而同边共享只需取 $T_{\rm slot}^{\rm wait}$ 与 $r_{B,e}$ 的较大者，在端口紧缺场景下具有显著时间优势。

#### 3) 跨流异向端口争用与备路代价驱动的决策翻转

考虑在网流 A 与新到达流 B 竞争卫星 $i$ 的同一物理终端：
- **流 A 的选择**：走首选路径需 $r$ 秒就绪，且从 B 作出选择起还将占用该终端 $q>0$ 秒；若改走不冲突备路则需 $r+\delta$ 秒就绪（额外代价 $\delta>0$）。
- **流 B 的应对**：若端口被 A 占用，B 要么原地等待终端释放（多等 $q$ 秒），要么改走不冲突备路（多等 $d>0$ 秒，无备路时记 $d=+\infty$）。

在可见窗口充足且冷启动对称条件下，流 A 坚持首选相对于主动绕行给两流造成的总接入等待差 $\Delta J_{\rm wait}=J_{\rm wait}(A^{\rm A-首选})-J_{\rm wait}(A^{\rm A-绕行})$（单位：流秒）为：

$$
\Delta J_{\rm wait}=-\delta+\begin{cases}
0, & \text{同边共享}\,(i-j),\\
\min(q,d), & \text{异向竞争}\,(i-j\text{ 与 }i-k).
\end{cases}
\tag{27}
$$

式(27)的同边分支假设 A、B 的新增需求可同时容纳；异向分支假设两条边竞争同一终端。在这些条件下：
- **同边共享**：两流在该边的槽位需求均得到满足，$\Delta J_{\rm wait}=-\delta<0$，流 A 坚持首选恒净省 $\delta$ 流秒；
- **异向竞争**：当 $\min(q,d)>\delta$（$\Delta J_{\rm wait}>0$）时 A 主动绕行更优；当 $\min(q,d)<\delta$（$\Delta J_{\rm wait}<0$）时 A 坚持首选更优；相等时无差异。
- **严格翻转条件**：仅当 $q>\delta$ 时，随 B 的备路代价 $d$ 增大才会在 **$d=\delta$** 处发生严格决策翻转；若 $q\le\delta$，则即便 B 无备路，其原地等待端口的代价也不超过 A 的绕行代价，A 始终无需让路。这一解析边界为第 VI-D 节的两流解析边界核验（TF-Verify）与双通路消息消融与决策翻转实验（Msg-Abl）提供了精确标尺。

#### 4) 先建后拆提前主动切换的时间收益

设在服旧路仍可持续工作 $L$ 秒，新路建链耗时为 $r$ 秒：
- **断后重建（被动切换）**：等到旧路失效后才启动建链，业务中断持续 $r$ 秒；
- **先建后拆（主动切换）**：提前 $L$ 秒并行启动新路建链，中断时长降至 $[r-L]^+$，直接缩减 **$\min(r,L)$ 秒**中断。

另一方面，提前建链会更早锁定新路激光终端，可能延长已排队或后续到达流的接入等待；这部分跨流机会成本已统一纳入式(22)主动切换准则的后续差分价值项 $\mathbb E[V_c^\star(S')\mid s,A]$ 中进行联合权衡。

## IV. 基于异构图消息的流级 MAPPO

在[流级异构图 GNN–MAPPO](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FGNN-MAPPO)架构下，每条业务流在其入口节点调用同一套共享参数的 Actor。单次调用决定该流此刻选择哪条候选路径、维持当前安排，还是撤销在建目标；多条流共享资源产生的长期跨流连锁效应，则由训练阶段的集中式 Critic 基于全网状态统一评价。

![双通路异构图、逐流执行与集中训练](figures/flow-level-gnn-mappo-framework.png)

**图 5. 流级 GNN–MAPPO 的在线执行与集中训练。** 上半部分显示当前流从同边共享消息与异向争用消息汇聚邻域信息，并由共享 Actor 在物理掩码下选择动作；每次选择后刷新临时资源记录与图消息，全部流选完后整批提交。下半部分显示 Critic 基于轮首全网图估计连续折扣价值，结合团队回报与实际物理间隔计算优势并执行逐流 PPO 更新；在线选路仅需共享 Actor，Critic 仅参与训练。

### A. 流的局部观测与联合策略

记 $o_{n,k}$ 为流 $f_{n,k}$ 行动前的局部观测，涵盖自身业务状态、各候选路径的星历可见窗口、沿途终端与链路容量状态，以及通过共享边或争用终端传回的其他流需求摘要。该邻域按候选资源相交定义，可跨越多个物理跳，并由轮初快照及前 $k-1$ 条流写入的临时记录共同确定。联合动作序列 $u_n=(u_{n,1},\ldots,u_{n,K_n})$ 的条件概率按实际执行顺序分解为：

$$
\pi_\vartheta(u_n\mid S_n,\sigma_n)=
\prod_{k=1}^{K_n}\pi_\vartheta(u_{n,k}\mid o_{n,k}),
\tag{28}
$$

其中 $\vartheta$ 为共享策略参数。给定状态 $S_n$，均匀排列概率 $1/K_n!$ 与 $\vartheta$ 无关，因此联合概率 $\pi_\vartheta(\sigma_n,u_n\mid S_n)=\pi_\vartheta(u_n\mid S_n,\sigma_n)/K_n!$ 与条件概率对 $\vartheta$ 的对数梯度完全一致。由于先行动流的选择会直接改变后续流的观测与可行掩码，给定同一初始快照时，轮内动作之间通常存在耦合；同时，未来未到达请求与未揭示的 PAT 随机结果均不进入在线观测。

### B. 拓扑感知异构图表示 $\mathcal H_n$

为了显式捕捉多流并发在物理网络中的空间重叠与端口竞争关系，我们在每个决策时刻基于[图神经网络（GNN）](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FGNN)构建异构拓扑信息图 $\mathcal H_n$：
- **异构节点集合**：包含当前未完成的业务流节点 $f\in\mathcal F_n$、各流对应的候选绑定路径节点 $(f,\nu)$、当前处于 $\mathrm{ACTIVE}$ 或 $\mathrm{PAT}$ 状态的物理边节点 $e$、候选路径涉及的其他潜在物理边节点，以及星载与地面激光终端硬件节点 $(i,k)$。
- **异构拓扑关系边**：显式建模三类双向关联——“流—候选路径”归属关系、“路径—物理边”构成关系、“物理边—激光终端”端口绑定关系。在该图结构中，不同流的候选路径途经同一物理边即天然构成**潜在容量复用关联**；不同物理边连接至同一终端则天然构成**潜在异向指向冲突关联**。

### C. 多层次实体特征编码

异构图各层级实体及“路径—物理边”关联边的输入物理特征定义如下：
- **流级特征 $\mathbf x_f$（15 维）**：包括剩余待传工作比例 $b_f/B_f$、标称速率缩放对数、理想无中断剩余传输时长对数、已在网逗留时长对数、当前离散服务状态独热标志（初次等待/在传/中断等待）、是否存在在建目标路径标志、源宿两端当前可用物理边比例；在开启星历前瞻（`use_lookahead=True`）时，进一步包含在服路径与在建目标路径各自的最短剩余几何寿命归一化值，以及在建目标路径在可见窗口内的联合就绪概率、条件期望就绪时长对数与 P90 分位数对数（无对应路径或关闭前瞻时相关前瞻维均置零）。
- **路径特征 $\mathbf x_{fP}$（14 维）与关联边特征 $\mathbf x_{fP,e}$（4 维）**：$\mathbf x_{fP}$ 记录归一化跳数、归一化总物理距离、传播与逐跳光电光（OEO）中继处理总时延 $\mathrm{Lat}_f$、ACTIVE/PAT/OFF 状态链路占比、瓶颈边最小剩余并发槽位占比 $\min_{e\in P}(C_e-N_e^{\rm used})^+/C_e$、整条路径是否全为 ACTIVE 的即刻可传标志，以及与当前在服路径、在建目标路径是否共享至少一条物理边的重叠标志；在允许星历前瞻的设置下，进一步加入由联合分布函数 $F_P(t)=\prod_{e\in\mathcal B_P}F_e(t)$ 精确积分和求逆得到的路径在可见窗口内全跳就绪联合条件概率 $p_P$、条件期望与 P90 联合就绪时长对数及瓶颈剩余几何寿命归一化值（已全路 ACTIVE 时就绪时长编码为 0，关闭前瞻时前瞻特征置零）。“路径—物理边”关联边特征 $\mathbf x_{fP,e}$ 则记录边 $e$ 在路径 $P$ 中的起止相对位置、单跳权重倒数与首尾端跳标志。
- **链路级特征 $\mathbf x_e$（14 维）**：包括物理边 OFF/PAT/ACTIVE 离散三态独热标志、正在进行 PAT 的已消耗时间对数 $\log(1+T_e^{\rm elapsed})$、按前瞻窗口归一化的剩余 PAT 时长与启动冻结的一轮扫描捕获成功概率 $p_e^{\rm scan}$、归一化空间欧氏距离与视线相对角速度对数 $\log(1+1000\,\omega_e)$、实际在传槽位占比 $N_e^{\rm srv}/C_e$、计入预留的总占用槽位占比 $N_e^{\rm used}/C_e$、剩余可用槽位占比 $(C_e-N_e^{\rm used})^+/C_e$、归一化未来连续可见寿命（关闭前瞻时置零）、当前几何可用标志以及星地链路（GSL）标志。
- **终端级特征 $\mathbf x_t$（5 维）**：包括终端是否被非 OFF（PAT 或 ACTIVE）链路占用的互斥标志、所属节点是否为地面站标志、是否为卫星对地星地链路（GSL）专用终端标志，以及终端槽位编号 $k$ 的周期编码 $(\sin(2\pi k/8),\cos(2\pi k/8))$（物理链路的视线相对角速度 $\omega_e$ 已统一编码于上述链路级特征 $\mathbf x_e$ 中）。

### D. 解耦共享与争用的双向消息传递机制

![流、候选路径、物理边和终端的异构图](figures/heterogeneous-graph-and-message-relations.png)

**图 6. 双通路消息对应的异构图关系。** A 与 B 的候选路径均经过物理边 $e$，沿同边关系汇聚复用与容量需求得到 $m^{\rm share}$；C 的首选路径经过与 $e$ 共用终端 $t$ 的异向边 $e'$，形成异向争用，C 的备路使用另一终端，相关备路信息随 $m^{\rm port}$ 传给相关流以供决策是否主动让路。图中仅保留说明两类消息所需的局部路径与端口关系。

**双通路解耦动机。** 沿用前文两流争用示例的直觉：若流 B 与流 A 共用 $i$–$j$ 物理边，B 需感知该边当前是否已建好及剩余并发容量；若流 B 需同一终端改指邻星 $k$，则需感知谁在占用该终端以及对方是否拥有低代价备路。两条通路按物理关系划分。同边消息汇聚其他流对同一链路的需求：槽位充足时，多流可共享 PAT 进度；仅余一槽时，先行流占槽会使后序流失去同边选项，其代价取决于后序流的备路或等待时间。异向端口消息描述不同链路对同一终端指向的竞争。第 VI-D 节分别检验这些关系能否改变动作及系统成本。

**[跨流双通路消息聚合](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FGNN-Message-Passing-DeepDive)。** 记有候选路径经过物理边 $e$ 的流集合为 $\mathcal F_e$，流 $g$ 经过边 $e$ 的去重需求向量为 $\mathbf z_{g,e}$（由下文式(30)生成）。流 $f$ 候选路径所经物理边 $e$ 上的**同边共享消息 $m^{\rm share}_{f,e}$** 与**异向端口争用消息 $m^{\rm port}_{f,e}$** 分别按两条独立通路聚合：

$$
\begin{aligned}
m^{\rm share}_{f,e}
 &= \operatorname{Agg}_{g\in\mathcal F_e,\ g\ne f}
       \phi_s(\mathbf z_{g,e},\mathbf x_e),\\
m^{\rm port}_{f,e}
 &= \operatorname{Agg}_{t\in e}\,
    \operatorname{Agg}_{e'\ni t,\ e'\ne e}\
    \operatorname{Agg}_{g\in\mathcal F_{e'},\ g\ne f}
       \phi_c(\mathbf z_{g,e'},\mathbf x_{e'},\mathbf x_t),
\end{aligned} \tag{29}
$$

其中 $\phi_s$ 与 $\phi_c$ 为两路各自的多层感知机（MLP），$\operatorname{Agg}$ 为**置换不变聚合算子**（在默认实现中采用按有效邻居数归一化的均值聚合：存在共享流或争用邻居时除以有效邻居数以抑制多流叠加造成的幅度膨胀，无邻居或启用对应消融开关时严格置零，从而兼具尺度稳定性与邻居排列不变性）：

- **同边共享通路 $m^{\rm share}_{f,e}$**：聚合所有同样经过边 $e$ 的其他流（$g\in\mathcal F_e, g\ne f$）的需求与该边状态 $\mathbf x_e$，向流 $f$ 反馈同向复用机会与容量拥挤程度；
- **异向端口争用通路 $m^{\rm port}_{f,e}$**：按“异向边上的竞争流 $g$ $\to$ 共用终端 $t$ 的异向边 $e'$（$e'\ni t, e'\ne e$）$\to$ 边 $e$ 的两端终端 $t\in e$”三层嵌套聚合，向流 $f$ 反馈哪些异向流正在竞争同一终端及其紧迫程度与备路代价。在实现口径上，尽管无向物理边按式(1)的 $i<j$ 规范顺序存储两端点，聚合仍在展开后的统一终端关联表上跨两端点对称执行，确保两条边哪怕将同一争用终端置于不同端点列位也能无漏传递，从而对任意卫星编号重排保持严格不变。

**前向表征更新与信息闭环。** 整个异构图的前向计算严格遵循 **$\mathbf h_f \to \mathbf z_{g,e} \to \text{式(29)双通路消息} \to \mathbf h_{fP}$** 的顺序推进，依次更新流级表征 $\mathbf h_f$、单边需求向量 $\mathbf z_{g,e}$ 与最终候选路径表征 $\mathbf h_{fP}$（初始路径表征 $\mathbf h^{(0)}_{fP}$ 经 MLP 与层归一化 $\operatorname{LN}$ 生成，各级投影及 $\phi_r$ 输出均配套 $\operatorname{LN}$，最终路径读出采用残差连接以稳定深层表征尺度）：

$$
\begin{aligned}
\mathbf h_f&=\operatorname{LN}\!\left(\phi_f\!\left([\mathbf x_f;\operatorname{Pool}_{P\in\mathcal P_f}\mathbf h^{(0)}_{fP}]\right)\right),\\
\mathbf z_{g,e}&=\operatorname{LN}\!\left(\operatorname{Pool}_{P\in\mathcal P_g:\,e\in P}\phi_z([\mathbf h^{(0)}_{gP};\mathbf h_g;\mathbf x_e;\mathbf x_{gP,e}])\right),\\
\mathbf h_{fP}&=\operatorname{LN}\!\left(\mathbf h^{(0)}_{fP}+\phi_p\!\left([\mathbf h^{(0)}_{fP};\mathbf h_f;\operatorname{Pool}_{e\in P}\operatorname{LN}(\phi_r([\mathbf x_e;m^{\rm share}_{f,e};m^{\rm port}_{f,e};\log(1+n^{\rm share}_{f,e});\log(1+n^{\rm port}_{f,e})]))]\right)\right),
\end{aligned}\tag{30}
$$

其中 $\mathcal P_f$ 为流 $f$ 本轮候选路径集合，$\mathbf h^{(0)}_{fP}$ 为候选 $P$ 的初始归一化表征，$\mathbf x_{gP,e}$ 为边 $e$ 在路径 $P$ 中的位置及跳数特征，$[\cdot;\cdot]$ 表示向量拼接，$\phi_f,\phi_z,\phi_p,\phi_r$ 为可学习投影网络；$\operatorname{Pool}$ 与 $\operatorname{Agg}$ 同为置换不变汇聚算子，正文以 $\operatorname{Pool}$ 区分流内集合池化（候选路径或沿途边），以 $\operatorname{Agg}$ 标识跨流消息聚合。式(30)三行分别承担以下功能：

1. **流级表征 $\mathbf h_f$（感知自身退路）**：将业务特征 $\mathbf x_f$ 与全部候选路径初始表征池化拼接并经 $\operatorname{LN}$ 归一化，使流节点掌握自身候选池的整体质量与绕行备路代价；
2. **单边需求向量 $\mathbf z_{g,e}$（去重需求并打包备路上下文）**：对流 $g$ 经过边 $e$ 的全部候选先做池化合并并归一化，避免因某流经边 $e$ 的候选条数偏多而虚增需求权重；同时将 $\mathbf h_g$ 注入 $\mathbf z_{g,e}$，使后续经式(29)传出的 $m^{\rm port}_{f,e}$ 不仅告知“谁在竞争端口”，还传递“竞争者是否具备低代价备路”；
3. **最终路径表征 $\mathbf h_{fP}$（融合均值上下文与对数竞争规模）**：单纯按有效邻居数做均值聚合虽然保证了输出幅值稳定，却无法区分“仅有 $1$ 个竞争对手”与“存在多个同质竞争对手”的拥挤差异；为此，式(30)第三行在 $\phi_r$ 输入端显式拼入两路**对数独立竞争流计数** $\log(1+n^{\rm share}_{f,e})$ 与 $\log(1+n^{\rm port}_{f,e})$：
   $$n^{\rm share}_{f,e}=\lvert\{g\in\mathcal F_e:g\neq f\}\rvert,\qquad n^{\rm port}_{f,e}=\left\lvert\left\{\,g\in\mathcal F\setminus\{f\}\;\middle|\;\exists\, t\in e,\;\exists\, e'\ni t,\; e'\neq e,\; g\in\mathcal F_{e'}\,\right\}\right\rvert.$$
   其中 $n^{\rm share}_{f,e}$ 统计共享边 $e$ 的其他独立流数；$n^{\rm port}_{f,e}$ 则跨边 $e$ 两端终端 $t\in e$ 与全部异向边 $e'\neq e$ 按竞争流 $g\neq f$ 严格去重。两项计数均刻画当前快照下候选路径所对应的**潜在候选竞争/共享规模**（区别于物理边特征 $\mathbf x_e$ 中已提交的槽位占用量）；在 $m^{\rm port}_{f,e}$ 均值聚合中，分母仍保持有效 $\phi_c$ 消息条目数，而独立竞争流基数单独按不同业务流计数。对数缩放使其随竞争流数按 $O(\log n)$ 增长，兼顾竞争规模区分与相对平缓的数值增长幅度（并非严格 $O(1)$ 有界或绝对保证不饱和）。当启用对应消息消融开关（`ablate_share` 或 `ablate_port`）时，耦合的对数计数通道随同对应消息向量一并置零，同时保留原始 $\mathbf x_e$、$\mathbf x_t$ 与物理可行性掩码，确保消融归因干净；不含这两列对数计数的 $\phi_r$ 历史模型检查点可通过在 $\phi_r$ 首层权重末尾补零 2 列实现前向数值等价迁移。最后经 $\phi_r$ 与 $\operatorname{LN}$ 提取沿途资源上下文并池化，以残差连接回融至 $\mathbf h^{(0)}_{fP}$，送入式(31)供 Actor 打分决策。

**双通路解耦与 $m^{\rm port}_{f,e}$ 跨层路径图解。** 结合式(29)与式(30)，图 7–图 10 以“业务流—候选路径—物理边—激光终端”四层框线图及特征融合框图拆解两条消息为何采用截然不同的拓扑路径以及如何在边级完成汇总：
- **同边直连 vs. 终端拐弯**：同边共享 $m^{\rm share}_{f,e}$ 直接在当前物理边 $e$ 上汇总同向流 $g_1$ 的需求；而硬件指向互斥发生在激光终端 $t$ 上，因此异向争用 $m^{\rm port}_{f,e}$ 必须沿“边 $e \leftrightarrow$ 共用终端 $t \leftrightarrow$ 异向边 $e' \leftrightarrow$ 竞争流 $g_2$”跨层迂回。其中显式经过终端 $t$ 既引入了端口物理状态 $\mathbf x_t$，又在 $t$ 处通过条件 $e'\neq e$ 将“同边队友”与“异向对手”彻底剥离；继续连向异向边 $e'$ 与竞争流 $g_2$，则使边 $e$ 不仅看见对手边的占用状态 $\mathbf x_{e'}$，还通过 $\mathbf z_{g_2,e'}$ 携带竞争流的全局备路代价 $\mathbf h_{g_2}$。
- **索引顺序与前向流向的一体两面**：式(29)第二行从外到内的三重聚合 $\operatorname{Agg}_{t\in e}\operatorname{Agg}_{e'\ni t, e'\ne e}\operatorname{Agg}_{g_2\in\mathcal F_{e'}, g_2\ne f}$ 对应站在边 $e$ 上“由近及远寻找端口对手”的索引顺序（图 8）；而实际前向传播时，信息沿相反方向逐层压缩回流（图 9），汇总为边 $e$ 的两条均值消息与对应对数竞争流计数后，在 $\phi_r$ 中同原始边特征 $\mathbf x_e$ 拼接融合并输出流相关资源上下文（图 10），最终回融进候选路径表征 $\mathbf h_{fP}$，使流 $f$ 能按路径粒度区分“走某条路会撞车”与“改走绕行路可避让”。

![双通路解耦总览：同边共享与端口异向争用](figures/dual-pathway-wireframe-overview.png)

**图 7. 双通路解耦结构总览（$m^{\rm share}_{f,e}$ vs. $m^{\rm port}_{f,e}$）。** 同边共享通路（绿色）沿 `g₁ → P_{g₁} → e` 在当前边直接汇聚同向复用需求；端口争用通路（橙色）则必须经物理互斥拐点 `终端 t` 转向异向边 `e' ≠ e` 并读取竞争流 `g₂` 的备路上下文，两类语义在结构上严格分离后一同回融至候选路径表征 `h_{fP}`。

![m^port 公式索引视角：边 e 到终端 t 到异向边 e' 到竞争流 g2](figures/dual-pathway-wireframe-query.png)

**图 8. $m^{\rm port}_{f,e}$ 的公式索引顺序（由外向内定位对手）。** 站在流 $f$ 正在评估的物理边 $e$ 视角：① 先定位两端激光终端 $t \in e$ 并读取硬件状态 $\mathbf x_t$；② 在共用终端 $t$ 的链路中剔除自身（$e' \neq e$），仅保留指向其他邻星的异向竞争边 $e'$；③ 顺着 $e'$ 索引使用该异向边的其他业务流 $g_2 \neq f$，获取其带有备路信息的去重需求。

![m^port 前向聚合视角：竞争流 g2 到异向边 e' 到终端 t 到边 e 再到路径 Pf](figures/dual-pathway-wireframe-forward.png)

**图 9. $m^{\rm port}_{f,e}$ 的前向计算与消息回流方向（由内向外聚合）。** ① 竞争流 $g_2$ 先将自身备路表征 $\mathbf h_{g_2}$ 压入边级需求向量 $\mathbf z_{g_2,e'}$；② 携带异向边状态 $\mathbf x_{e'}$ 经共用终端 $t(\mathbf x_t)$ 完成 $\phi_c$ 编码；③ 汇聚为边 $e$ 上的端口争用消息 $m^{\rm port}_{f,e}$；④ 经式(30)第三行回融为路径表征 $\mathbf h_{fP}$，为共享 Actor 的主动让路或绕行决策提供依据。

![双通路均值消息与对数竞争规模融合结构](figures/dual-pathway-log-count-fusion.svg)

**图 10. 边级双通路均值消息与对数竞争规模融合结构（式(30)中 $\phi_r$ 的输入拼接）。** 站在当前流 $f$ 与候选物理边 $e$ 的视角，同边共享通路提供均值上下文 $m^{\rm share}_{f,e}$ 与独立共享流对数计数 $\log(1+n^{\rm share}_{f,e})$，端口争用通路提供均值上下文 $m^{\rm port}_{f,e}$ 与严格去重的异向竞争流对数计数 $\log(1+n^{\rm port}_{f,e})$，两者与原始边特征 $\mathbf x_e$ 拼接后经资源特征更新网络 $\phi_r$ 与层归一化输出面向当前流的资源上下文特征。

**轮内图刷新与首版重算策略。** 轮内每条流行动后，均按临时资源记录即时刷新受影响终端的指向占用、物理边的剩余容量与占用状态，以及相关候选路径特征，构成当前步异构图 $\mathcal H_{n,k}$；已行动流仅传播其实际选定保留的服务与目标占用，其余备选路径不再计为待选需求，各入口仅接收与自身候选相连的消息。首版实现基于更新后的快照完整重算图与双通路消息，用于训练、推理与回放核验（增量局部重算留作后续优化，并以全图结果作为校验基准），同时按参与流数 $K_n$ 分组记录构图、Actor 前向与单次 PPO 前后向耗时。

### E. 单流可行动作与掩码采样

当按随机排列轮到流 $f=f_{n,k}$ 行动时，共享 Actor 基于当前步异构图 $\mathcal H_{n,k}$ 输出的流表征 $\mathbf h_{f,n,k}$ 与各候选路径表征 $\mathbf h_{fP,n,k}$，通过“**[动作打分 - 物理掩码归一化 - 采样](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FAction-Masking-and-Scoring)并刷新临时状态**”三步完成单流选路。

**1) 候选路径与控制动作打分。** 流 $f$ 的动作空间由候选池中的端口绑定路径 $P\in\mathcal P_{f,n}$ 以及两类控制动作（保持当前安排 $\mathsf h$、取消已有在建目标 $\mathsf c$）共同构成：
- **候选路径打分**：先考察图 11 所示的基础加性注意力打分原型（以默认隐维 $d_h=32$ 为例），其将流表征 $\mathbf h_{f,n,k}$ 与候选路径表征 $\mathbf h_{fP,n,k}$ 分别经线性投影 $\mathbf W_{\rm flow}$、$\mathbf W_{\rm path}$ 相加得到融合向量 $\mathbf u$，再经 $\tanh(\cdot)$ 激活与线性权重 $\mathbf w_a^\top$ 输出标量得分。然而在多流训练中，随着策略置信度上升，未约束的融合向量模长 $|\mathbf u|$ 会持续膨胀并推动大量激活单元进入 $\tanh$ 饱和区（$\tanh'<0.01$），从而截断回传至双通路编码器的梯度、削弱跨流对备路代价 $d$ 的敏感度。为此，实际打分头引入图 12 所示的抗饱和归一化结构：

$$
z_{n,k}(P)=\mathbf w_a^\top\tanh\!\left(
\operatorname{LN}_{\rm no\text{-}affine}\!\left(
\mathbf W_{\rm flow}\operatorname{LN}(\mathbf h_{f,n,k})
+\mathbf W_{\rm path}\operatorname{LN}(\mathbf h_{fP,n,k})
\right)\right),
\tag{31}
$$

![基础加性注意力候选路径打分结构](figures/actor-additive-scoring-basic.svg)

**图 11. 基础加性注意力候选路径打分结构（以默认隐维 $d_h=32$ 为例）。** 流嵌入与候选路径嵌入分别通过 $\mathbf W_{\rm flow}$ 与 $\mathbf W_{\rm path}$ 投影并逐维相加为 32 维融合向量 $\mathbf u$，再经 $\tanh\to\mathbf w_a^\top$ 映射为路径标量得分；若缺少归一化约束，训练后期 $|\mathbf u|$ 易膨胀引发 $\tanh$ 梯度饱和。

![抗饱和归一化路径打分头结构](figures/actor-scoring-antisoft-layernorm.svg)

**图 12. 抗饱和归一化路径打分头结构（式(31)）。** 在进入 $\mathbf W_{\rm flow}$ 与 $\mathbf W_{\rm path}$ 前分别施加层归一化 $\operatorname{LN}(\cdot)$，并在叠加后施加无仿射缩放参数的 $\operatorname{LN}_{\rm no\text{-}affine}$（代码 `elementwise_affine=False`）锁定 $\tanh$ 输入幅值，再交由末端可学习无偏置线性层 $\mathbf w_a$ 输出路径对数几率（Logit）。

其中 $\operatorname{LN}(\cdot)$ 先对流/路径表征做层归一化，$\mathbf W_{\rm flow}$ 保留偏置项而 $\mathbf W_{\rm path}$ 与 $\mathbf w_a$ 采用无偏置线性映射；相加后施加无仿射缩放参数的标准化 $\operatorname{LN}_{\rm no\text{-}affine}(\mathbf u)$，将进入 $\tanh$ 的激活幅值稳定在非饱和线性区间（$|\mathbf u|\sim O(1)$，避免 $\tanh$ 单元饱和与跨流梯度截断），同时保留末端可学习权重 $\mathbf w_a$ 自由放大动作对数几率差值的表达能力（图 11 与图 12 分别对照改进前后的结构）；该结构天然适配不同流候选路径数量 $J_{f,n}$ 变化的情形。
- **控制动作打分**：保持 $\mathsf h$ 与取消 $\mathsf c$ 不对应具体新路径，因此分别由作用在归一化流表征 $\operatorname{LN}(\mathbf h_{f,n,k})$ 上的两个独立 MLP 输出头直接给出标量得分 $z_{n,k}(\mathsf h)$ 与 $z_{n,k}(\mathsf c)$。

**2) 物理掩码与 Softmax 采样。** 记 $\mathcal U_{n,k}$ 为在当前临时资源记录下通过全部物理约束（终端异向互斥、几何可见性、MBB 资源并集及链路并发容量上限）的可行动作集合（包含可行候选路径、始终可行的保持 $\mathsf h$，以及仅在存在在建目标时开放的取消 $\mathsf c$）。Actor 仅在可行集合 $\mathcal U_{n,k}$ 内执行 Softmax 归一化得到条件动作概率分布：

$$
\pi_\vartheta(u_{n,k}=v\mid o_{n,k})=
\frac{\mathbf 1\{v\in\mathcal U_{n,k}\}\exp z_{n,k}(v)}
{\sum_{v'\in\mathcal U_{n,k}}\exp z_{n,k}(v')}.
\tag{32}
$$

其中指示函数 $\mathbf 1\{v\in\mathcal U_{n,k}\}$ 将所有违背物理约束的动作概率严格置零，从策略采样层面确保零约束违例。

**3) 兜底可行性与轮内推进。** 由于保持动作 $\mathsf h$ 始终在 $\mathcal U_{n,k}$ 中，可行动作集合永不为空；即使某流当前所有新路径均被屏蔽且无在建目标可取消（即仅剩 $\mathsf h$ 可选），采样仍可正常推进至下一条流（此时 $\pi_\vartheta(\mathsf h\mid o_{n,k})=1$，该步对 Actor 得分参数产生的策略梯度为零，不会引入噪声更新）。完成采样后，环境立即将选定动作写入临时资源记录并刷新受影响的图特征与双通路消息，随后移交排列中的下一条流 $f_{n,k+1}$ 决策。

### F. 集中训练与逐流在线执行

本方法遵循 [MAPPO](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FMAPPO) 的“集中式训练、逐流在线执行（CTDE）”范式：在线推理仅依赖共享参数的 Actor 与局部资源邻域消息，而集中式 Critic 仅在训练阶段接入全网状态以引导长期跨流协同。

**1) 逐流在线协同执行（推理阶段）。** 在线部署无需调用 Critic，各业务流入口按以下机制协同完成本轮决策：
- **参数共享与局部观测**：所有流入口持有相同的共享 Actor 参数副本，仅向自身候选路径沿途的资源节点获取链路/终端状态及关联流需求摘要，即可构建局部观测并选路；
- **轮内排列同步**：各入口既可依据同步伪随机种子与统一的在网活跃流编号列表在本地生成一致排列 $\sigma_n$，也可直接接收控制面广播的本轮排列；
- **有序读写与整批核验**：在仿真环境中，通过统一临时资源记录实现轮内逐流有序读写与最终联合核验（该记录服务仅维护物理占用一致性，不替代策略推理，其落地依赖同一轮内的消息交换与同步）。

**2) 集中式 Critic（训练阶段）。** Critic 仅参与训练阶段的价值估计与优势计算，其核心设计包括三点：
- **轮首读图与降方差基线**：Critic 在随机排列 $\sigma_n$ 抽取**之前**读取轮首全网图 $\mathcal H_{n,0}$ 与全网状态 $S_n$。由此得到的价值估计 $V_\varphi^\beta(S_n)$ 自然对该状态下的均匀随机排列取期望，既避免了单次随机顺位引入的估值噪声，又为同轮所有流提供了统一的、与具体动作无关的状态基线，有效降低策略梯度方差；
- **跨流连锁效应的信用分配**：先行动流的选路会改变终端指向与链路剩余容量，进而影响同轮后续流及未来随机到达流的等待、绕行或复用；这些跨时空连锁后果统一体现在真实物理团队回报中，并通过 Critic 计算的优势反馈给共享 Actor；
- **独立编码与尺度稳健输出**：网络结构上，Critic 复用 Actor 的原始节点特征定义，但采用**独立参数**的图编码器（防止策略梯度与价值拟合梯度相互干扰）；随后分别对流节点与物理边节点做全局均值池化（某类节点为空时取零向量，以自然适配动态变化的活跃流数），再拼接全局节点表征以及对数压缩的全网负载统计量 $\log(1+|\mathcal F_n|)$、$\log(1+W(t_n))$、$\log(1+O(t_n))$（避免在网流数波动导致输入尺度剧烈变化），最终经 MLP 输出标量价值 $V_\varphi^\beta(S_n)$。

## V. 连续时间策略优化

本节阐述训练阶段如何基于真实物理时间尺度评价路由决策、构造优势估计并更新 [Actor 与 Critic](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FRL-Foundations-and-Policy-Gradient)。

### A. 连续物理时间折扣回报与时间一致性

由于相邻决策物理间隔 $\Delta t_n=t_{n+1}-t_n$ 随事件异步变化，若沿用常规离散强化学习对每个事件步施以固定常数折扣 $\gamma$，则同一段物理历时在事件密集时会受到更强衰减，甚至使心跳周期 $T_{\rm chk}$ 的调整直接扭曲价值函数与最优策略。为此，引入物理时间连续指数折扣率 $\beta > 0$（单位：$\mathrm{s}^{-1}$）。在决策区间 $I_n=[t_n,t_{n+1})$ 内，单阶段连续折扣奖励 $R_n^\beta$ 与从初始状态分布 $\nu$ 出发的全周期期望连续折扣回报 $G_\beta(\pi;\nu)$ 定义为：

$$
\begin{aligned}
R_n^\beta&=-\int_0^{\Delta t_n}e^{-\beta u}g_c(t_n+u)\,\mathrm du-\sum_{j\in\mathcal E_n}e^{-\beta(\tau_j-t_n)}\kappa_j,\\
G_\beta(\pi;\nu)&=\mathbb E_{S_0\sim\nu,\,\pi}\!\left[\sum_{n\ge0}e^{-\beta(t_n-t_0)}R_n^\beta\right],
\end{aligned}
\tag{33}
$$

其中 $g_c(\tau) = w_w W(\tau) + w_o O(\tau) + w_d \sum_{f\in\mathcal F^{\rm srv}(\tau)} \frac{\mathrm{Lat}_f(\tau)}{\mathrm{Lat}_{\rm ref}}$ 为由等待、中断与归一化时延构成的瞬时连续成本率；$\mathcal E_n$ 为区间内的离散计费事件集合，$\tau_j$ 与 $\kappa_j$ 分别为第 $j$ 个事件的发生时刻与即时成本（主线基准实验取硬件动作成本为 0）；$t_n-t_0$ 为自初始时刻起已经历的累计物理时间。

这一指数折扣形式保证了**步频时间一致性**：对于任意给定的物理状态轨迹，在其中插入任意纯观察检查点（不改变动作与轨迹）均不会改变整段轨迹的累积折扣回报，从而严格消除离散决策触发步频对优化目标的干扰。此外，在有限单区间内，当 $\beta\to 0$ 时 $R_n^\beta$ 收敛于未折扣负成本 $-c_n$。

### B. 连续时间广义优势估计

基于旧参数 Critic 的连续折扣价值估计 $V_{\varphi_{\rm old}}^\beta(S_n)$，连续物理时间尺度下的单步时序差分（TD）残差 $\delta_n^\beta$ 与从 $n_0$ 开始、长度为 $N_{\rm roll}$ 的训练片段上的[连续时间广义优势估计（GAE）](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FGAE) [12] 分别定义为：

$$
\delta_n^{\beta}=R_n^\beta+e^{-\beta \Delta t_n}V_{\varphi_{\rm old}}^\beta(S_{n+1})-V_{\varphi_{\rm old}}^\beta(S_n),
\tag{34}
$$

$$
\widehat A_n^\beta=\sum_{j=0}^{n_0+N_{\rm roll}-1-n}(\lambda_{\rm GAE})^j e^{-\beta(t_{n+j}-t_n)}\delta^{\beta}_{n+j},
\tag{35}
$$

其中 $e^{-\beta \Delta t_n}$ 为跨越相邻事件间隔 $\Delta t_n$ 的物理时间折现因子，$e^{-\beta(t_{n+j}-t_n)}$ 为从 $t_n$ 到 $t_{n+j}$ 按物理秒连续累积的折现项，$\lambda_{\rm GAE}\in[0,1]$ 用于权衡偏差与方差。

**片段截断与 Bootstrap 边界处理。** 一段训练 rollout 结束时全网通常仍在运行（单条流完成仅是全网状态转移，并非系统终止）。此时必须利用片段末下一状态的旧 Critic 估值 $V_{\varphi_{\rm old}}^\beta(S_{n_0+N_{\rm roll}})$ 补全后续回报估计（bootstrap）；仅当系统真正终止时才将末端后续价值置零。

### C. 流智能体的 MAPPO 更新

训练采用 [PPO](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FPPO) [13] 进行策略迭代。采样阶段按当轮排列 $\sigma_n$ 依次记录五元组 $(f_{n,k},o_{n,k},\mathcal U_{n,k},u_{n,k},\log\pi_{\vartheta_{\rm old}})$；参数更新时固定采样时的排列、资源快照、原始邻域特征与可行掩码，仅用当前参数 $\vartheta$ 重新计算异构图嵌入并求取新旧条件概率比：

$$
\rho_{n,k}(\vartheta)=
\frac{\pi_\vartheta(u_{n,k}\mid o_{n,k})}
{\pi_{\vartheta_{\rm old}}(u_{n,k}\mid o_{n,k})}.
\tag{36}
$$

由于同轮各流的生成步均发生于同一物理时刻 $t_n$（步间物理时间为零，折扣因子为 1），同一轮的所有流智能体共享团队优势 $\widehat A_n^\beta$。主训练采用逐流裁剪的 PPO 代理目标（其中 $\langle\cdot\rangle_{\rm old}$ 表示对旧策略采集决策事件取经验平均，$\epsilon$ 为裁剪阈值）：

$$
L_{\rm actor}(\vartheta)=
\left\langle\sum_{k=1}^{K_n}
\min\!\left\{\rho_{n,k}(\vartheta)\widehat A_n^\beta,\,
\operatorname{clip}(\rho_{n,k}(\vartheta),1-\epsilon,1+\epsilon)
\widehat A_n^\beta\right\}\right\rangle_{\rm old}.
\tag{37}
$$

式(37)的设计包含两项关键考量：其一，在事件内部对 $k=1,\dots,K_n$ **求和而非取均值**，是因为联合序列策略 $\pi_\vartheta(u_n\mid S_n,\sigma_n)=\prod_{k=1}^{K_n}\pi_\vartheta(u_{n,k}\mid o_{n,k})$ 的对数概率等于各生成步对数概率之和；在旧参数点 $\vartheta=\vartheta_{\rm old}$ 处，求和形式与整条序列的精确得分梯度完全一致（若额外除以 $K_n$，则会使不同活跃流数的事件获得不一致的梯度权重）。其二，采用**逐流裁剪而非整轮联合概率比 $\prod_{k=1}^{K_n}\rho_{n,k}$ 裁剪**，是为了避免在并发流数 $K_n$ 较大时多个概率比连乘剧烈偏离 $1$ 而频繁触发截断，从而在保留旧参数点一致梯度方向的同时提升样本利用率与训练稳定性。离开旧参数点后，逐流裁剪与整轮联合概率比裁剪属于两种不同的代理目标；同时，均匀事件采样未显式乘以从 $t_0$ 到 $t_n$ 的折扣权重，因此该目标主要用于实验训练对比，精确梯度与收敛性质留待另行分析。对照训练将同步实现整轮概率比裁剪，并按参与流数 $K_n$ 分组统计[逐流裁剪触发率与整轮对数概率比](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FRL-Training-Diagnostics-and-Baselines)；此外，无在网流（$K_n=0$）的空闲事件对 Actor 梯度为零，但 Critic 仍按真实事件间隔参与价值更新。

Critic 则基于轮首状态 $S_n$ 拟合结合旧估值与未标准化团队优势构造的目标值 $\widehat V_n$：

$$
L_{\rm critic}(\varphi)=\left\langle\big(V_\varphi^\beta(S_n)-\widehat V_n\big)^2\right\rangle_{\rm old},\qquad
\widehat V_n=V_{\varphi_{\rm old}}^\beta(S_n)+\widehat A_n^\beta.
\tag{38}
$$

在优化器与训练口径上，遵循四项经仿真核验的设计准则：（1）**独立优化器与梯度裁剪**：通过 `split_actor_critic_params` 将参数严格拆分为策略组与价值组，分别为共享 Actor 与集中式 Critic 配置独立的 Adam 优化器与独立梯度裁剪阈值，防止价值拟合阶段的梯度波动干扰策略更新；（2）**训练–评估决策时钟对齐**：训练与评估统一保持相同的周期心跳步长（$T_{\rm chk}=1\ \mathrm{s}$），确保 `KEEP` 动作的步内惩罚与再决策频次一致；（3）**分场景独立优势标准化与顺位基线开关**：在多参数/多场景并行环境联合训练中按单环境独立标准化团队优势（`normalize_per_env=True`），避免不同难度场景的回报尺度相互掩盖；针对随机排列的顺位专属价值基线（`prefix_baseline`）保留为可选诊断开关（默认关闭）；（4）**饱和度与决策敏感度在线监控**：在常规解释方差与策略熵之外，同步追踪打分头 $\tanh$ 前激活幅值 $|\mathbf u|$、饱和单元比例（$\tanh'<0.01$）及关键对照敏锐度，及时识别梯度截断卡死。

### D. 长期平均奖励对照

为在非均匀事件步频下评估连续物理时间折扣目标与经典平均奖励目标的训练差异（见第 VI-D 节连续时间折扣与平均奖励目标对比（Obj-Comp）），本节构建[长期平均奖励对照分支](obsidian://open?vault=PhD&file=Papers%2FTopology-Aware%20Proactive%20Multi-Flow%20Routing%20in%20LEO%20Optical%20Inter-Satellite%20Networks%2Fdocs%2Fsubdocs%2FAverage-Reward-RL) [14]–[16]。在该分支中，策略采样动作序列 $u$ 而环境仅受其译码联合分配 $A=\mathcal D(s,u)$ 影响；在平稳遍历条件下，记决策时刻平稳状态分布为 $d^\pi$，平均决策持时为 $m_\pi=\mathbb E_{d^\pi,\pi}[\overline{\Delta t}(S,\mathcal D(S,u))]>0$。

设单位物理时间的长期平均奖励率为 $J_R$（取负成本口径 $R_n=-c_n$），则固定策略 $\pi$ 的差分价值函数 $V_R^\pi(s)$（以 $\mathbb E_{d^\pi}[V_R^\pi]=0$ 固定零点）满足：

$$
V_R^\pi(s)=\mathbb E_{\sigma\sim\mathrm{Unif}(\mathfrak{S}(\mathcal F(s))),\,u\sim\pi(\cdot\mid s,\sigma)}\!\left[
-\bar c(s,A)-J_R\overline{\Delta t}(s,A)+
\mathbb E[V_R^\pi(S')\mid s,A]
\right],\qquad A=\mathcal D(s,u),
\tag{39}
$$

其中 $\mathcal F(s)$ 为状态 $s$ 下的活跃未完成流集合。令该式右端方括号内的单步备份减去 $V_R^\pi(s)$ 作为优势函数 $A_R^\pi(s,A) = -\bar c(s,A)-J_R\overline{\Delta t}(s,A)+\mathbb E[V_R^\pi(S')\mid s,A]-V_R^\pi(s)$，则长期平均奖励率相对于策略参数 $\vartheta$ 的解析策略梯度按平均持时 $m_{\pi_\vartheta}$ 做时间尺度换算并对各生成步对数概率求和：

$$
\nabla_\vartheta J_R(\pi_\vartheta)=
m_{\pi_\vartheta}^{-1}
\,\mathbb E_{S\sim d^{\pi_\vartheta},\,\sigma\sim\mathrm{Unif}(\mathfrak{S}(\mathcal F(S))),\,u\sim\pi_\vartheta(\cdot\mid S,\sigma)}
\left[A_R^{\pi_\vartheta}(S,\mathcal D(S,u))
\sum_{k=1}^{K(u)}\nabla_\vartheta\log\pi_\vartheta(u_k\mid o_k)\right],
\tag{40}
$$

其中 $K(u)$ 为本轮参与流数，$o_k$ 为第 $k$ 条流行动前的局部观测。需注意，尽管物理演化仅由译码后的联合分配决定，策略梯度仍须对生成该分配时实际采样的生成步对数概率求和。平均奖励分支仅用于连续时间折扣与平均奖励目标对比（Obj-Comp）及稳态分析，主线训练仍采用连续物理时间折扣目标，且所有测试统一报告有限物理观测时域 $T_{\rm obs}$ 内的服务指标。

## VI. 仿真评估设计

仿真实验首先在配对的外生随机请求轨迹下比较各策略的全网综合成本、接入等待与服务中断；随后通过消息消融与星历前瞻消融，检验性能增益的微观来源；运行正式实验前，先通过本节末的手算验收用例核验物理仿真器的记账一致性。

### A. 星座场景与仿真参数配置

- **星座与星地接入口径**：采用 72 个轨道面、每面 22 颗卫星共 1,584 星的 Walker 星座（轨道高度 550 km、倾角 53°，参照 Starlink Phase 1 第一轨道壳层）。每星配备 4 个光 ISL 终端和 1 个独立 GSL 终端；为聚焦星间光学链路的 PAT 复用与终端互斥，主实验将星地链路（GSL）抽象为“出现在视野内即可连接”（`gsl_pat_duration = 0`，地面站配备充足多波束网关终端），使随机 PAT 与终端争用纯粹发生于星间光链路。
- **热门 OD 业务与拉长会话负载**：在 20 余座全球枢纽地面站中选取 **30–40 组热门跨洲际及区域核心走廊源宿对（OD）**，按总到达率与走廊权重 $p_{sd}$ 以指数到达间隔生成并发随机会话；同时拉长单流待传工作量区间（`data_range` 对应理想持续传输时长约 **15–45 s**），使多条甚至全部热门 OD 在星间主干长期交汇并跨越几何可见窗口，按低、中、高三档总到达强度标定轻量竞争、多流协同与重度拥塞工作区。
- **PAT 参数**：采用各向同性 FOU 统计模型，设定位置误差 $\sigma_{\rm pos}=50\text{ m}$、姿态抖动 $\sigma_{\rm att}=100\ \mu\mathrm{rad}$、伺服响应时滞 $\tau_{\rm servo}=0.035\text{ s}$、单点驻留时间 $T_{\rm dwell}=5\text{ ms}$，单次 PAT 最多扫描 $K_{\max}=10$ 次（含首次扫描）。
- **链路并发容量**：每条物理边的并发容量默认取 $C_e=C_{\max}=4$（单位：流）。
- **会话工作量标定**：取最短时延参考路径 $P_{\rm ref}$，令 $T_{\rm ref}=\max_{e\in P_{\rm ref}}\bar T_e^{\rm PAT,succ}$，其中 $\bar T_e^{\rm PAT,succ}=\mathbb E[T_e^{\rm stop}\mid J_e=\mathrm{succ}]$ 为边 $e$ 从冷启动到成功捕获的条件平均耗时（按参考快照下冻结的 PAT 分布计算；失败样本通过故障事件进入仿真统计）。会话工作量以归一化比值 $x_f=(B_f/v_f)/T_{\rm ref}$ 标定。
- **配对实验口径**：到达率 $\lambda$ 分为低、中、高三档，每档采用多条独立外生业务轨迹。同一对比场景下，各策略共享配对的初始几何相位与外生随机输入（随机业务综合性能对比（Main-Perf）与业务分布外泛化测试（OOD-Gen）均为排列抽样、业务到达与 PAT 采样分配独立随机流）。各学习方法在同一业务轨迹上共用多组排列种子，先对排列种子取均值再比较轨迹级差值（注：当不同策略导致事件或活跃流集合分化后，同一种子对应的实际排列可能不同）。

**业务泛化的三组测试。** 在测试前冻结已训练的策略参数。在同一测试场景内，各对比方法复用完全相同的外生请求实现；观测窗口内的会话完成、资源释放与实际并发数则随各自路由决策内生演化。表 I 列出三组泛化测试的控制变量。

**表 I**

**随机业务测试场景与控制变量**

| 测试 | 固定量 | 改变量与判读 |
| :--- | :--- | :--- |
| 同分布独立实现 | 训练所用的到达率 $\lambda$、OD 构成及会话大小分布 | 换用独立到达种子与留出轨迹，检验策略对同类业务新实现的泛化有效性 |
| 到达率迁移 | OD 概率 $p_{sd}$、会话大小与物理参数 | 改变 $\lambda$，标明测试档位是否超出训练范围，报告实际并发、$J_{c,T_{\rm obs}}$ 与期末积压 |
| OD 构成迁移 | 到达率 $\lambda$、会话大小与物理参数 | 仅改变 $p_{sd}$，对照偏向同边复用与偏向异向竞争的业务构成，报告等待、中断与关系机会数 |

OD 构成迁移对照采用相同的到达时刻与会话大小抽样，仅按不同的 $p_{sd}$ 分布重新生成源宿，并在跨场景中报告同一冻结策略相对共同基线的收益变化（针对同一初态与首步观测，另可用配对执行估计两种分布下的动作成本差）；网络随后按真实到达事件继续推进决策。

### B. 对比基线算法库

围绕“显式建模谁和谁争用光终端、谁可共享链路以及谁绕行更贵能带来多少系统收益”这一核心问题，随机业务综合性能对比（Main-Perf）主表采用 **3 个强化学习（RL）基线 + 1 个领域工程参考 + 本文方法（Hetero-MAPPO）** 的五方对比架构（若算力预算有限而优先运行两个 RL 对手，则保留优先级 1 的 **Attn-MAPPO** 与优先级 2 的 **DGA-IES**）。全部方法统一接入第 II-C 节相同的 BTRDR 候选池（前八条绑定路径）、相同随机排列 $\sigma_n$ 下的轮内临时资源更新、统一物理可行性掩码及连续物理时间成本口径（`ISASR` 与旧版单流规则变体移出主表）：

1. **随机顺位动态光星间链路路由（BTRDR-Rand [3]，工程参考行）**：在完全相同的 BTRDR 候选池与同随机顺位 $\sigma_n$ 下，取通过当前物理掩码后综合评分 $C_n^{\rm BTRDR}$ 排名首位的绑定路径；用于剥离候选池质量与顺位差异，作为衡量最强 RL 策略相对本场景领域规则净收益的工程参照。
2. **无关系注意力 MAPPO（Attn-MAPPO，RL 基线 1 / 最重要受控对照）**：与 Hetero-MAPPO 共享完全一致的原始可观测特征、候选池、随机顺位、动作掩码、各级层归一化 $\operatorname{LN}$、路径残差读出、$\operatorname{LN}_{\rm no\text{-}affine}$ 抗饱和打分头、连续时间团队奖励与训练预算，仅将带独立对数竞争计数的异构双通路消息替换为不区分关系类型的统一缩放点积注意力，直接度量异构关系建模与竞争规模计数的净贡献。
3. **深层图注意力增量演化路由（DGA-IES [17]，光链路适配版，RL 基线 2）**：保留 Rao 等 [17] 在动态 LEO 网络中提取拓扑演化的深层图注意力（DGA）表示及基于群体扰动与连续时间团队回报的增量演化强化学习（IES）框架，将其端到端输出路径并适配至本文候选池、物理可行掩码与连续成本评估，衡量本文方法与近年卫星图学习路由整体方案的系统表现差异。
4. **链路状态图 DQN 路由（GRouting [18]，光链路适配版，RL 基线 3）**：保留 Wang 等 [18] 基于实时链路状态编码的图神经网络表示与针对各流 $K$ 条完整候选路径估计动作价值 $Q(s,a)$ 的 Graph-DQN（算法 2）框架，接入连续物理时间折扣目标 $\gamma_n = e^{-\beta\Delta t_n}$ 与可行掩码内 $\epsilon$-greedy / 贪心选路，提供价值学习路线下的多流竞争性能参照。
5. **双通路异构图 GNN–MAPPO（Hetero-MAPPO，本文方法）**：按第 IV 节机制分别编码同边共享消息 $m^{\rm share}$ 与异向终端争用消息 $m^{\rm port}$，采用按有效邻居数归一化聚合与按流去重的对数候选竞争计数 $\log(1+n^{\rm share}_{f,e}),\log(1+n^{\rm port}_{f,e})$，并配套各级层归一化 $\operatorname{LN}$、路径残差读出 $\operatorname{LN}(\mathbf h^{(0)}_{fP}+\phi_p(\cdot))$ 及 $\tanh$ 前无仿射标准化 $\operatorname{LN}_{\rm no\text{-}affine}$ 抗饱和打分头的流级协同策略。

### C. 核心评估指标体系

在固定物理观测时长 $T_{\rm obs}$ 内，采集并统计以下核心评估指标：
- **系统综合成本率 $J_{c,T_{\rm obs}}$ 与完整轨迹累计成本**：按单阶段真实成本 $c_n$（代码 `step_result.cost`）在观测窗口 $T_{\rm obs}$ 内直接累加得到累计成本（不得以按决策步数平均的 `mean_cost` 乘以总时长近似推算），并除以观测时长 $T_{\rm obs}$ 给出系统综合成本率；同步单列已完成回合数与截尾回合数以防止未完成轨迹混淆均值解释。
- **细分服务质量指标**：
  - **接入排队等待总流秒 $\int W(\tau)\mathrm d\tau$**：所有会话在网排队等待建链或因端口冲突挂起的累积物理流秒；
  - **服务中断总流秒 $\int O(\tau)\mathrm d\tau$**：已接入会话在传输中途因拓扑断链造成的累积中断挂起流秒；
  - **会话完成率与平均交付时长**：观测窗内完成传输的流比例及端到端在网生命周期均值。
- **物理资源利用效率**：
  - **实际传输利用率 $U_{\rm tx}$**：全网已激活链路的实际在传流数对时间积分，与全网激活/占用链路并发容量时间积分之比；
  - **总容量占用率 $U_{\rm used}$**：计入目标路径预留的容量占用量对时间积分，除以同一统计范围内链路并发容量的时间积分。
- **可行性与计算开销**：统计整批执行的物理约束违例次数（验收硬指标恒为 0）；按实际行动流统计被物理掩码屏蔽的合法候选动作占比；报告平均参与流数 $\overline K$、单次决策耗时及按 $K_n$ 分组的耗时分布；另记录逐流候选数、不同卫星节点序列数、仅保持/取消可用的比例、候选生成耗时，以及热点终端场景下计数算子耗时与合批 `num_flows × num_terms` 索引表的峰值内存/显存占用，以评估巨型星座扩展性（两流解析边界核验（TF-Verify）与双通路消息消融与决策翻转实验（Msg-Abl）前须先核实解析算例所需的首选与备路均已进入候选池）。

### D. 对照实验与机制检验

在第 I-B 节的两流算例中，固定 A 先行动，并保持 A 的候选路径、几何窗口、PAT 条件和可行性掩码相同。只改变 B 的备路代价，观察 A 是否随之从占用首选端口转为绕行。将动作变化与两流总等待的解析翻转边界对照，再检验移除端口争用消息后这种响应是否减弱。同边复用则在共享场景中单独检验，观察共享消息是否帮助策略利用在役链路的剩余槽位。表 II 给出相应的配对设置与消融判据。

**表 II**

**对照实验与机制检验**

| 实验模块 | 验证目标 | 对照设置与分析机制 |
| :--- | :--- | :--- |
| **两流解析边界核验（TF-Verify）** | **检验等待翻转边界与基准代价** | 以两流累计等待翻转边界 $d=\delta$（$q>\delta$）为标尺，比较 B 的备路代价 $d$ 改变时 A 实际执行的选路；用配对后续轨迹估计首个动作的期望成本，并核对慢跳瓶颈 $\max\{\eta_e,M\}$、剩余容量等待 $T_{\rm slot}^{\rm wait}$ 与终端释放等待 $T_{\rm port}^{\rm wait}$。 |
| **随机业务综合性能对比（Main-Perf）** | **全面评估成本率与服务质量** | 在低、中、高三档随机并发负载与热门 OD 配对轨迹下，主表对比 **Hetero-MAPPO** 与三个 RL 基线（**Attn-MAPPO**、**DGA-IES**、**GRouting**）及工程参考 **BTRDR-Rand** 的系统综合成本率、等待流秒、中断流秒、完成率与计算耗时；并与两流机理三线图联动解释主表净收益来源；另设计入计算延迟的对照（按 $K_n$ 步整轮解码耗时推迟执行，期间继续结算物理事件，若资源变化使动作失效则重新调用策略）。 |
| **业务分布外泛化测试（OOD-Gen）** | **检验策略适用范围与迁移能力** | 冻结策略参数后，分别开展同分布新轨迹、固定 OD 比例改变到达率 $\lambda$、固定 $\lambda$ 改变 OD 比例 $p_{sd}$ 三组测试，以配对成本和实际并发检验策略适用边界。 |
| **并发容量与负载相图分析（Cap-Phase）** | **定位终端与容量瓶颈相变边界** | 扫描链路并发容量 $C_{\max}\in\{2,4,8\}$ 与业务负载强度，定位网络性能瓶颈由“终端指向互斥支配”向“链路容量饱和支配”迁移的临界物理相变边界。 |
| **执行协议与顺位敏感性对比（Proto-Order）** | **比较决策架构与顺序协议收益** | 对齐候选生成、物理约束、业务轨迹与训练预算，对比 **双通路异构图 GNN–MAPPO（Hetero-MAPPO）**（主方法，均匀随机排列）、**固定到达顺序（Seq-Arrival）**、**同快照并行提案与贪心仲裁（Parallel-Arb）** 与 **集中式联合选路（Cent-Joint）**；报告顺位分布、分顺位等待、违例数、成本率与整轮耗时，并单独对照逐流裁剪与 **整轮联合概率比裁剪（Joint-Clip）**。 |
| **双通路消息消融与决策翻转实验（Msg-Abl）** | **归因复用共享、端口争用与竞争规模计数** | 分别训练 **去除同边共享消息（w/o $m^{\rm share}$）** 与 **去除异向争用消息（w/o $m^{\rm port}$）** 的消融分支，并与 **Attn-MAPPO** 联合构成核心两流三线翻转对照（**Hetero-MAPPO**、**Attn-MAPPO**、**w/o $m^{\rm port}$**）；取 $\delta=2\text{ s}$、$q=6\text{ s}$ 并扫描 $d\in\{0.5,1,2,3,5,8\}\text{ s}$，在多组随机种子（如 5 种子）下固定 A 先手绘制 A 绕行概率曲线并同步检查低代价区 $d<2\text{ s}$ 的双重验收线（$P(\text{A绕行})<0.25$ 且 $P(\text{A首选})>0.75$，排除高 `KEEP` 假阳性）与高代价区 $d>2\text{ s}$ 阈值（$P(\text{A绕行})>0.75$）及零违例零截尾，全程记录 $|\mathbf u|$、饱和率（$\tanh'<0.01$）与敏感度 $D$；保持同初态统计固定 A 先选（主动绕行）与固定 B 先选（掩码迫使绕行）比例。因纯 `contention` 初始态不存在共用物理边（$m^{\rm share}\equiv\mathbf 0$），`w/o m^share` 的因果归因以同边共享（`share`）配对场景为直接判据；因两流场景竞争规模恒为 $k=1$，另增设受控多流（$k=1$ vs. $k=9$ 同质竞争流）计数效用对照，单独核验 $\log(1+n^{\rm port}_{f,e})$ 对竞争规模的因果利用。 |
| **星历前瞻消融实验（LA-Abl）** | **量化星历前瞻的主动防中断收益** | 对比赋予未来可见窗口前瞻特征的完整模型与 **屏蔽星历前瞻（w/o Lookahead）** 分支，统计其在在服链路失效前提前发起建链的比例与及时就绪率。 |
| **连续时间折扣与平均奖励目标对比（Obj-Comp）** | **检验连续物理时间优化稳定性** | 对比连续物理时间折扣目标 $G_\beta(\pi;\nu)$ 与经典平均奖励差分价值目标 $V_R^\pi(s)$（**Avg-Reward**）在非均匀事件步频下的训练稳定性与收敛质量。 |
| **异构拓扑与参数失配鲁棒性测试（Rob-Test）** | **评估硬件异构与模型偏差适应性** | 评估策略在主干/边缘异构容量分布、单地面终端向多地面终端扩展，以及 PAT 机械转台参数存在估计偏差时的泛化鲁棒性。 |

#### 已完成的机制验证与 heavy 场景结果

**同边复用与末余槽位。** 在同一条四槽物理边上固定 A 先行、A 的绕行等待为 4 s，以及三条背景流的数量和业务量；通过改变背景流所走的链路控制焦点边的占用。只干预 A 的首步动作，后续沿用 BTRDR。表中数值为 A、B 两流直至传完的总等待（流秒）。

| 焦点边初态 | A 占槽时 B 的替代条件 | A 选焦点边 | A 绕行 | A 本轮等待 |
|---|---|---:|---:|---:|
| 未建链，4 个空槽 | 三种替代条件结果一致 | 4 | 6 | 4 |
| 已激活，2 个空槽 | 三种替代条件结果一致 | 0 | 4 | 1 |
| 已激活，1 个空槽 | B 走备路等 3 s | 3 | 4 | 5 |
| 已激活，1 个空槽 | B 走备路等 7 s | 7 | 4 | 5 |
| 已激活，1 个空槽 | B 无备路，等 A 释放需 12 s | 12 | 4 | 5 |

冷启动时，两条流同轮使用焦点边，只启动一次 PAT；链路已激活且有两个空槽时，两流可立即服务。只剩一槽时，最优首步随 B 的备选条件翻转。三个冻结初始化在剩两槽时均选复用；剩一槽时，一个始终等待、两个始终占槽，均未随 B 的替代代价转为绕行。推理时关闭同边消息后，三个初始化均占槽。该消融检验已训练策略对消息的依赖，表 II 中独立训练消融模型的实验另行报告。[动作成本与 PAT 记录](../outputs/same_edge_warm_last_slot_v1/conditions.json)；[逐初始化动作](../outputs/same_edge_warm_last_slot_v1/policies.csv)。

**真实轨迹中的后序流干预。** 在 heavy 种子 108 中，固定焦点流的路径、资源状态与顺序前缀，只移除后序流本轮经过争用链路的候选。以下收益为相对基线首步的 60 s 整网成本节省，正值表示改善，均在相同的 8 个测试未来上配对计算。流 318 暂缓接入时，若流 294 仍可使用争用链路，平均收益为 +36.54；移除 294 的这些候选后降至 −8.27。完整图给暂缓动作的平均概率仅由 12.59% 变为 12.55%。流 404 改选短备路时，移除流 388 的争用候选后，平均收益由 +92.46 降至 +78.86。前一案例中让路收益随对方需求改变符号，后一案例中的短备路在两种条件下均有收益。两例均涉及法兰克福至孟买与纽约至法兰克福两条 OD，向其他 OD 关系推广仍需检验。[逐案例配对结果](../outputs/heavy_peer_intervention_v1/policy_summary.csv)。

**多未来选取与候选覆盖。** 从 1,532 个关键状态中分层抽取 60 个，覆盖 8 个流量种子。每个状态用 8 个独立未来选取动作，另用 8 个未来评价；同一未来内各动作共享业务到达和 PAT 随机输入。按原始状态层大小加权，在原回放动作集合（基线、保持及前三条合法候选路）上，多未来选取相对 BTRDR 的平均 60 s 成本节省为 +5.67，近似 95% 区间为 [−0.15, +11.49]；三个冻结初始化平均为 −0.35，区间为 [−0.86, +0.16]。两者的配对差为 +6.02，区间为 [+0.21, +11.83]。多未来选取使用额外仿真信息，用于估计给定状态中的动作选择空间。26 个状态还存在原回放集合以外的合法候选，补评 51 个状态–动作对后，全候选池选取的平均收益为 +5.99，对原集合的配对增益为 +0.32，区间为 [−0.55, +1.18]。这些结果衡量一次偏离后由基线接管的效果；持续部署策略的表现仍以 600 s 闭环成本率 $J_{c,T}$ 检验。[多未来验证](../outputs/heavy_cf_extended_states_v2/summary.json)；[候选池覆盖验证](../outputs/heavy_cf_all_legal_v1/summary.json)。

### E. 仿真环境核验与开发顺序

在训练任何策略前，先以确定性 PAT 验证两种强制行动顺位，再用多组排列种子运行表 III 全部七项验收用例，要求终端互斥、链路容量、几何可见性与切换资源违例次数严格为 0，并逐事件记录物理时刻、Actor 调用、终端配对、容量占用、剩余数据及区间成本。

**表 III**

**最小仿真环境的验收用例**

| 检查项 | 可直接核对的结果 |
| :--- | :--- |
| 同边共享 | 两流绑定同一共享物理边且有剩余容量时，仅在**该共享物理边**上启动一次 PAT（逐边记账 `edge_pat_starts == 1`，区分于含其余零耗时接入边的全网总启动计数），且两流同时引用该边时占两个并发容量单位 |
| 异向竞争 | 两条异向边在任一物理时刻均不能同时占用同一终端 |
| 并行瓶颈 | 其余跳瓶颈 $M=10\text{ s}$、冷启动 $\eta_e=8\text{ s}$、复用余时 $r_{B,e}=2\text{ s}$ 时，端到端复用净节省 $\Delta T_B = \max\{8,10\}-\max\{2,10\}=0$ |
| 等端口与冷启动 | 在其余跳 $M=1\text{ s}$、等端口 $T_{\rm port}^{\rm wait}=6\text{ s}$、冷启动 $\eta_{\rm new}=4\text{ s}$ 的算例下，同边共享等待 $T_B^{\rm share}$ 与异向改指等待 $T_B^{\rm repoint}$ 分别给出 1 秒与 10 秒 |
| 未调用 Actor 的就绪事件 | 目标路径在两次决策之间就绪时，从实际就绪时刻起立即切换并累计交付与成本 |
| 同终端异向冲突 | 先选一条边后，要求同一终端转向的候选被掩码屏蔽，仍有剩余容量的同边共享候选保持可选 |
| 取消在建目标 | 在临时记录中撤销目标后，无其他引用的终端与链路容量立即可供轮内后续流使用；实际物理资源随整批动作提交而更新 |

完成上述确定性核验后，依次接入随机 PAT（验证重试耗尽与同刻失效）、动态图更新、逐流采样、集中式 Critic 与连续时间 MAPPO（旧并行提案与贪心仲裁器保留用于执行协议与顺位敏感性对比（Proto-Order）实验）。

**分批接入与验收顺序。** 第一批依次接入 **随机顺位动态光星间链路路由（BTRDR-Rand）**、**双通路异构图 GNN–MAPPO（Hetero-MAPPO）** 与 **无关系注意力 MAPPO（Attn-MAPPO）**，完成表 III 物理记账验收、两流解析边界核验（TF-Verify）、两流三线决策翻转对照（`Hetero-MAPPO` / `Attn-MAPPO` / `w/o m^port`）、多流计数效用检验，以及 1,584 星热门 OD 下的随机业务综合性能对比（Main-Perf）初测与耗时显存摸底；第二批按优先级依次接入光链路适配版的 **深层图注意力增量演化路由（DGA-IES）**、**链路状态图 DQN 路由（GRouting）** 及执行协议对照分支（**固定到达顺序（Seq-Arrival）**、**同快照并行提案与贪心仲裁（Parallel-Arb）**、**集中式联合选路（Cent-Joint）**），共同完成主表完整配对实验与执行协议顺位敏感性对比（Proto-Order）。

## VII. 结论与局限

本文围绕低轨光学星间网络中“星历几何可前瞻”与“多流并发随机竞争”的深层耦合问题，建立了连续时间事件驱动多流路由模型，并从微观解析层面推导了多跳并行建链下的同边复用收益边界与终端异向争用诱发的决策翻转条件。在此基础上，提出的流级异构图 GNN–MAPPO 方法通过“同边共享”与“端口争用”双通路消息分别聚合同边需求与异向终端需求，在轮内随机排列与物理可行性掩码约束下为逐流决策提供跨流信息；训练阶段结合连续物理时间折扣回报与集中式价值网络实现步频一致的长期信用分配，在线执行阶段则由环境核验全部物理约束后整批提交。第 VI 节通过配对随机业务轨迹、两流决策翻转曲线与消息消融实验，系统构建了对接入等待、服务中断与传输时延的验证体系。

本文研究仍存在以下四方面系统边界与未来工作方向：

1. **控制消息同步与星上信令开销**：在线执行假设各流入口能够及时获取资源邻域消息及轮内临时占用更新（保持同步一致）。尽管第 VI-D 节随机业务综合性能对比（Main-Perf）单列了计入整轮计算延迟的对照，但星间控制面消息自身的传播时延、排队抖动与丢包对分布式顺序选路的影响仍有待进一步量化评估。
2. **星地接入简化假设与天气空间相关性**：为聚焦星间光链路的 PAT 复用与终端互斥竞争，本文主实验将地面网关站处的星地链路（GSL）简化为“出现在视野内即可零耗时连接”；实际部署中，光学星地链路受云层遮挡与大气湍流影响还会产生随机衰落，未来可将星地激光/微波异构双模混合接入与多波束调度一并纳入联合决策空间以提升天地互联可用性。
3. **星载算力受限与超大规模星历推演及局部图推理扩展**：在数千颗卫星构成的巨型星座中，全局在线实时推演任意两星间的相对角速度与 FOU 积分会带来可观算力开销。工程上已通过地面/帧级星历几何预计算、局部紧凑子图抽取（仅保留活跃、在建及候选相关资源）以及 `ft_sum` 稀疏键去重聚合显著压低计算与显存瓶颈（1,584 星 CUDA 并发合批训练峰值显存可控制在约 `100–154 MB`）；未来可进一步结合分簇分布式星群架构在星上独立开展局部图推理，兼顾协同收益与计算开销。
4. **细粒度速率自适应与流内拥塞控制**：本文聚焦于会话级的链路并发容量分配；在更细粒度的时间尺度上，链路内队列调度、拥塞控制与弹性速率自适应（Rate Adaptation）将与端到端路由形成跨层耦合，值得在未来网络架构中开展联合优化。

## 附录

### 主要符号

为了便于读者查阅，本节将全文核心数学符号按物理与系统功能划分为五大模块，详细汇总于表 IV–VIII。

**表 IV**

**时空几何、卫星终端与时变拓扑参数**

| 符号 | 物理含义与数学定义 | 典型量纲 / 取值范围 |
| :--- | :--- | :--- |
| $\tau$ | 连续物理时间变量 | $\mathrm{s}$ |
| $t_n$ | 第 $n$ 个离散决策事件触发时刻 | $\mathrm{s},\ t_0 < t_1 < \dots < t_n$ |
| $\Delta t_n$ | 相邻两次离散决策事件之间的连续物理时间间隔（$\Delta t_n = t_{n+1} - t_n$） | $\mathrm{s},\ \Delta t_n > 0$ |
| $T_{\rm chk}$ | 心跳检查周期 | $\mathrm{s}$（默认取 1 s） |
| $T_n^{\rm chk,rem}$ | 第 $n$ 次决策时距下一次心跳的剩余时长 | $\mathrm{s}$ |
| $H$ | 外生星历轨道几何前瞻时间窗口跨度 | $\mathrm{s}$（默认取 300 s） |
| $T_{\rm obs}$ | 仿真评估的物理观测总历时 | $\mathrm{s}$（默认取 600 s） |
| $e = (i,k; j,m)$ | 绑定节点 $i$ 的终端 $k$ 与节点 $j$ 的终端 $m$ 的无向物理边，取 $i<j$ 去重 | 拓扑图边元素 |
| $\chi_e(\tau)$ | 物理边 $e$ 在时刻 $\tau$ 的几何视距可见性指示函数（视距无遮挡且在仰角范围内为 1） | $\{0, 1\}$ |
| $q_e(\tau)$ | 物理边 $e$ 在时刻 $\tau$ 的离散通信状态 | $\{\mathrm{OFF}, \mathrm{PAT}, \mathrm{ACTIVE}\}$ |
| $u_e(\tau)$ | 物理边 $e$ 两端激光终端硬件是否被占用的指示变量（式(2)） | $\{0, 1\}$ |
| $x_e(\tau)$ | 边 $e$ 处于 ACTIVE 状态的指示量（式(2)） | $\{0,1\}$ |
| $d_e(\tau)$ | 物理边 $e$ 两端卫星在时刻 $\tau$ 的瞬时空间欧氏几何距离 | $\mathrm{m}$ 或 $\mathrm{km}$ |
| $\omega_e(\tau)$ | 物理边 $e$ 两端卫星之间的瞬时相对视线旋转角速度 | $\mathrm{rad/s}$ |
| $T_e^{\rm vis}(\tau)$ | 物理边 $e$ 在当前连续几何可见窗口内的剩余可用时长 | $\mathrm{s}$ |
| $d_{ij}^{\rm clr}$ | 卫星 $i$ 与卫星 $j$ 视线光路距离地心的瞬时最近点径向距离（式(5)） | $\mathrm{km}$ |
| $R_{\rm clr}$ | 视线光路免受地球及其大气层遮挡的安全临界半径阈值（$R_{\rm E} + h_{\rm margin}$） | $\mathrm{km}$ |
| $T_P^{\rm vis}(\tau)$ | 候选路径 $P$ 各跳剩余可见时长的最小值（式(13)前的定义） | $\mathrm{s}$ |

**表 V**

**光对准捕获跟踪（PAT）建链与随机捕获参数**

| 符号 | 物理含义与数学定义 | 典型量纲 / 取值范围 |
| :--- | :--- | :--- |
| $\bar T_e^{\rm PAT,succ}$ | 从冷启动到成功捕获的条件平均时长 $\mathbb E[T_e^{\rm stop}\mid J_e=\mathrm{succ}]$ | $\mathrm{s}$ |
| $K_{\max}$ | 一次 PAT 允许的扫描次数上限，含首次扫描 | 正整数（默认取 10） |
| $p_e^{\rm scan}$ | 一次完整扫描的捕获成功概率，在发起 PAT 时冻结 | $[0,1]$ |
| $F_e^{\rm succ}$ | 单次扫描成功时的条件耗时分布 | 概率分布 |
| $T_e^{\rm scan,fail}$ | 一次失败扫描的耗时 $M_eT_{\rm dwell}$。所有 $K_{\max}$ 次扫描均失败时，总停止时长为 $K_{\max}T_e^{\rm scan,fail}$ | $\mathrm{s}$ |
| $T_e^{\rm stop}$ | 从 PAT 启动到成功捕获或尝试耗尽的随机时长 | $\mathrm{s}$ |
| $J_e$ | 物理边建链最终结果的二值指示标签（$\mathrm{succ}$ 表示成功，$\mathrm{fail}$ 表示失败） | $\{\mathrm{succ}, \mathrm{fail}\}$ |
| $\tau_e^{\rm PAT,start}$ | 当前一轮 PAT 的启动时刻 | $\mathrm{s}$ |
| $T_e^{\rm elapsed}$ | 当前 PAT 已用时长 $\tau-\tau_e^{\rm PAT,start}$ | $\mathrm{s}$ |
| $T_e^{\rm rem}$ | 持续建链时的随机剩余时长 $T_e^{\rm stop}-T_e^{\rm elapsed}$，实际值由仿真器掌握 | $\mathrm{s}$ |
| $T_P^{\rm ready}$ | 候选路径在并行建链下的最大剩余停止时长（式(13)），所有跳成功时即为路径就绪时长 | $\mathrm{s}$ |
| $G_P$ | 路径 $P$ 在其有效可见窗口 $T_P^{\rm vis}$ 内全跳顺利完成建链且均无失败的成功就绪事件 | 随机事件集合 |
| $p_P$ | 路径 $P$ 在有效几何窗口内全跳建链成功的联合就绪概率（式(14)） | $[0, 1]$ |

**表 VI**

**业务到达、在网会话与链路并发容量**

| 符号 | 物理含义与数学定义 | 典型量纲 / 取值范围 |
| :--- | :--- | :--- |
| $N_{sd}(I)$ | 在连续物理时间区间 $I$ 内源宿对为 $(s,d)$ 的新业务请求累积到达计数（式(7)） | $\mathbb N$ |
| $\lvert I\rvert$ | 区间长度 | $\mathrm{s}$ |
| $\lambda$ | 全网总业务请求标称泊松到达率 | $\mathrm{s}^{-1}$ |
| $p_{sd}$ | 到达请求选择源宿对 $(s,d)$ 的概率，$\sum_{(s,d)}p_{sd}=1$ | $[0,1]$ |
| $\tau_f^{\rm arr}$ | 第 $f$ 个业务会话到达网络的绝对物理时间戳 | $\mathrm{s}$ |
| $\tau_f^{\rm fin}$ | 会话剩余数据首次归零的完成时刻 | $\mathrm{s}$ |
| $s_f, d_f$ | 会话 $f$ 的源与宿节点，可为卫星或地面站 | 节点索引 |
| $B_f$ | 业务会话 $f$ 初始申请传输的标称数据体量总需求 | $\mathrm{Gbit}$ 或 $\mathrm{Mbit}$ |
| $b_f(\tau)$ | 业务会话 $f$ 在时刻 $\tau$ 剩余待传输的净荷数据量 | $\mathrm{Gbit}$ 或 $\mathrm{Mbit}$ |
| $v_f$ | 会话 $f$ 正在服务时的标称传输速率 | $\mathrm{bit/s}$ |
| $r_f(\tau)$ | 会话 $f$ 的实际传输速率，等待或中断时为 0（式(8)） | $\mathrm{bit/s}$ |
| $\mathcal F(\tau)$ | 时刻 $\tau$ 全网处于生命周期内的活跃在网流集合（含等待、在传与挂起流） | 集合 |
| $\mathcal F_n$ | 决策时刻 $t_n$ 全网活跃在网流集合（$\mathcal F_n = \mathcal F(t_n)$） | 集合 |
| $N_{\rm on}(\tau)$ | 在网会话数 $\lvert\mathcal F(\tau)\rvert$，含等待、在传与中断待恢复的会话 | 非负整数 |
| $y_{f,e}(\tau)$ | 业务流 $f$ 在时刻 $\tau$ 是否正在实际使用物理边 $e$ 传输数据的指示变量 | $\{0, 1\}$ |
| $\tilde y_{f,e}(\tau)$ | 业务流 $f$ 是否已将物理边 $e$ 预留为其建链目标路径跳的指示变量 | $\{0, 1\}$ |
| $N_e^{\rm srv}(\tau)$ | 边 $e$ 的实际在传流数 $\sum_f y_{f,e}(\tau)$（式(15)后的定义） | 非负整数，$N_e^{\rm srv}\le C_e$ |
| $N_e^{\rm used}(\tau)$ | 边 $e$ 计入目标路径预留的容量占用量 $\sum_f\max\{y_{f,e}(\tau),\tilde y_{f,e}(\tau)\}$（式(15)） | 非负整数，$N_e^{\rm used}\le C_e$ |
| $C_e$ | 边 $e$ 的链路并发容量（以流数计） | 正整数（默认取 4） |

**表 VII**

**半马尔可夫决策过程、系统成本与解析界**

| 符号 | 物理含义与数学定义 | 典型量纲 / 取值范围 |
| :--- | :--- | :--- |
| $S_n$ | 决策时刻 $t_n$ 的全网信息状态元组（式(16)） | 状态空间 $\mathcal S$ |
| $u_n$ | 第 $n$ 次决策采样的联合动作序列（式(28)） | 动作序列 |
| $u_{n,k},u_{n,<k}$ | 第 $k$ 条流的动作与此前各流的动作 | 路径、保持或取消 |
| $A_n=\mathcal D(S_n,u_n)$ | 确定性译码后的联合分配，供环境整批执行 | 可行分配 |
| $\mathcal U_{n,k}$ | 第 $k$ 步的可选动作集合（式(32)） | 集合 |
| $\sigma_n$ | 从全排列集合 $\mathfrak{S}(\mathcal F_n)$ 均匀抽取的本轮行动排列 | 流编号排列 |
| $K_n,f_{n,k},o_{n,k}$ | 本轮参与流数、按随机排列 $\sigma_n$ 行动的第 $k$ 条流及其局部观测 | 非负整数、流标识、局部特征与掩码 |
| $\mathcal P_{f,n},J_{f,n},J_{\max}$ | 流 $f$ 在本轮的物理候选路径池、池内路径数及每流预算（式(10)） | 路径集合、非负整数、正整数 |
| $\mathsf h,\mathsf c$ | 保持当前安排、取消在建目标 | 控制动作 |
| $\mathrm{Lat}_f(\tau)$ | 业务流 $f$ 在时刻 $\tau$ 经历的瞬时端到端传输总时延（式(18)） | $\mathrm{s}$ 或 $\mathrm{ms}$ |
| $T^{\rm proc}$ | 星载光电光（OEO）交换节点的逐跳中继再生处理固定时延 | $\mathrm{ms}$（默认取 5 ms） |
| $c_{\rm L}$ | 真空中光速常数 | $\approx 2.9979 \times 10^8\ \mathrm{m/s}$ |
| $W(\tau)$ | 时刻 $\tau$ 全网处于等待接入排队状态的会话总数 | $\mathbb N$ |
| $O(\tau)$ | 时刻 $\tau$ 全网因拓扑链路失效而中断挂起的会话总数 | $\mathbb N$ |
| $g_c(\tau)$ | 时刻 $\tau$ 全网由等待、中断与时延构成的瞬时连续物理成本率（式(19)、(33)） | 负效用流秒率 |
| $c_n$ | 在第 $n$ 个决策阶段 $[t_n, t_{n+1})$ 内累积的系统综合物理成本（式(19)） | 等效秒 |
| $w_w, w_o, w_d$ | 等待流秒权重（$\equiv 1$）、中断流秒惩罚权重（$\ge 1$）与归一化时延权重 | 标量系数 |
| $w_s, w_p$ | 主动切换物理动作开销权重与启动建链动作开销权重（基准实验中设为 0） | 标量系数 |
| $J_c(\pi), J_c^\star$ | 策略 $\pi$ 的长期期望时间平均成本率（式(20)）与全网全局最优平均成本率标量 | 等效秒 / 秒 |
| $V_c^\star(s)$ | 最优平均成本 Bellman 方程下的相对差分价值函数（式(21)） | 标量场 |
| $\Delta c, \Delta t_{\rm sw}, \Delta V$ | 主动切换相对保持的即时成本差、期望持时差和后续价值改善（式(22)） | 等效秒、秒、等效秒 |
| $\eta_e, r_e, r_{B,e}$ | 边 $e$ 冷启动建链时长、当前剩余建链时长、新流 B 到达起算的剩余时长 | $\mathrm{s}$ |
| $W_e^{\rm eff}, U_e^{\rm ref}$ | 物理边 $e$ 允许两流复用的有效持续可见窗口长度、在服流参考持续占用时长 | $\mathrm{s}$ |
| $S_e^{(1)}$ | 物理边 $e$ 为首条可复用新流带来的期望等待时间节省（式(23)、(24)） | $\mathrm{s}$（流秒） |
| $T_{\rm slot}^{\rm wait}, T_{\rm port}^{\rm wait}$ | 边 $e$ 出现剩余容量的等待时间、关键终端从旧连接中释放的排队等待时间 | $\mathrm{s}$ |
| $J_{\rm wait}(A)$ | 联合分配 $A$ 下两流的累计接入等待（式(27)后的定义） | 流秒 |
| $\Delta J_{\rm wait}, \delta, q, d$ | 式(27)中的两流累计等待差、A 绕行的额外等待、B 等待端口释放的时长、B 绕行的额外等待 | 流秒、秒、秒、秒 |

**表 VIII**

**异构图神经网络、连续折扣与强化学习训练参数**

| 符号 | 物理含义与数学定义 | 典型量纲 / 取值范围 |
| :--- | :--- | :--- |
| $\mathcal H_{n,k}$ | 按第 $k$ 步临时资源记录更新后的全网异构图 | 图结构 |
| $\mathbf x_f, \mathbf x_{fP}$ | 流级物理特征向量、候选路径级物理特征向量 | $\mathbb R^{d_f},\ \mathbb R^{d_p}$ |
| $\mathbf x_e, \mathbf x_t$ | 物理边实体特征向量、激光终端硬件状态特征向量 | $\mathbb R^{d_e},\ \mathbb R^{d_t}$ |
| $m^{\rm share}_{f,e}$ | 物理边 $e$ 沿同向复用通路传递给流 $f$ 的正向共享聚合消息向量（式(29)） | 隐空间向量 |
| $m^{\rm port}_{f,e}$ | 物理边 $e$ 两端激光终端沿异向关联传递给流 $f$ 的负向竞争聚合消息向量（式(29)） | 隐空间向量 |
| $n^{\rm share}_{f,e}, n^{\rm port}_{f,e}$ | 边 $e$ 上除流 $f$ 外的独立同边共享流数，以及跨边 $e$ 两端终端与异向边按流严格去重后的独立异向竞争流数（以 $\log(1+\cdot)$ 注入式(30)的 $\phi_r$） | 非负整数 |
| $\mathbf z_{g,e}$ | 流 $g$ 经过物理边 $e$ 的候选路径需求池化嵌入向量（消除候选路数不对称） | 隐空间向量 |
| $\mathbf h_f, \mathbf h_{fP}$ | 流 $f$ 吸收自身备路后的流级高阶表征、候选路径吸收共享/竞争消息后的最终表征（式(30)） | 隐空间向量 |
| $z_{n,k}(v)$ | 第 $k$ 步给本流候选动作 $v$ 的标量分数（式(31)、(32)） | $\mathbb R$ |
| $\beta$ | 连续物理时间指数折扣率常数（$\beta > 0$），保证离散步频不变性 | $\mathrm{s}^{-1}$（默认取 0.01） |
| $R_n^\beta$ | 阶段 $[t_n, t_{n+1})$ 内累积的连续物理时间折扣奖励（式(33)） | 负等效秒 |
| $G_\beta(\pi; \nu)$ | 策略 $\pi$ 在初始状态分布 $\nu$ 下的全周期期望连续折扣累积回报（式(33)） | 负等效秒 |
| $\delta_n^\beta$ | 基于连续时间折扣 Bellman 算子计算得到的时序差分残差（式(34)） | 标量 |
| $\widehat A_n^\beta$ | 第 $n$ 个决策时刻对应的连续时间广义优势估计值（式(35)） | 标量 |
| $n_0, N_{\rm roll}$ | 采样片段起始步与片段包含的决策步数 | 步编号、步数 |
| $\lambda_{\rm GAE}$ | 广义优势估计（GAE）的指数加权衰减超参数 | $[0, 1]$（默认取 0.95） |
| $\rho_{n,k}(\vartheta)$ | 新旧策略在同一流的局部观测与掩码下采样本步动作的条件概率比（式(36)） | 正实数 |
| $L_{\rm actor}(\vartheta)$ | 带 PPO 裁剪因子的共享 Actor 的逐流裁剪代理目标（式(37)） | 标量目标 |
| $\epsilon$ | PPO 概率比截断超参数 | $(0, 1)$（默认取 0.2） |
| $V_\varphi^\beta(S_n)$ | 由 Critic 价值网络参数 $\varphi$ 拟合的状态连续折扣价值预测 | 标量 |
| $\widehat V_n$ | 结合旧 Critic 价值与 GAE 优势计算得出的未标准化回报拟合目标（式(38)） | 标量目标 |
| $L_{\rm critic}(\varphi)$ | Critic 价值网络的均方 Bellman 误差损失函数（式(38)） | 标量损失 |
| $J_R$ | 系统在平均奖励准则下的长期稳态平均奖励率标量（式(39)） | 标量率 |
| $V_R^\pi(s)$ | 策略 $\pi$ 在平均奖励准则下的状态差分价值函数（式(39)） | 标量场 |
| $m_\pi$ | 稳态条件下策略诱导的单决策步平均物理持续时长常数 | $\mathrm{s},\ m_\pi > 0$ |
| $d^\pi$ | 嵌入马尔可夫链在系统状态空间上的遍历平稳概率分布测度 | 概率测度 |
| $\nabla_\vartheta J_R(\pi_\vartheta)$ | 长期平均奖励率相对于策略参数 $\vartheta$ 的解析策略梯度向量（式(40)） | 梯度向量 |

## 参考文献

- **[1]** S. Zhang and K. L. Yeung, “Scalable routing in low-earth orbit satellite constellations: Architecture and algorithms,” *Comput. Commun.*, vol. 188, pp. 26–38, 2022. [doi: 10.1016/j.comcom.2022.02.015](https://doi.org/10.1016/j.comcom.2022.02.015)
- **[2]** D. Bhattacharjee *et al.*, “On-demand routing in LEO mega-constellations with dynamic laser inter-satellite links,” *IEEE Trans. Aerosp. Electron. Syst.*, vol. 60, no. 5, pp. 7089–7105, Oct. 2024. [doi: 10.1109/TAES.2024.3415571](https://doi.org/10.1109/TAES.2024.3415571)
- **[3]** T. Wang, F. Yu, K. Zhang, R. Li, and Z. Yao, “Risk-aware routing for end-to-end delay QoS in on-demand laser inter-satellite link networks,” manuscript submitted for publication.
- **[4]** Z. Gu, J. Choi, T. Q. S. Quek, and J. Park, “Duality-guided graph learning for real-time joint connectivity and routing in LEO mega-constellations,” arXiv:2601.21921, 2026. [Online](https://arxiv.org/abs/2601.21921)
- **[5]** Y. Ran, Y. Ding, S. Chen, J. Lei, and J. Luo, “Fully-distributed dynamic packet routing for LEO satellite networks: A GNN-enhanced multi-agent reinforcement learning approach,” *IEEE Trans. Veh. Technol.*, vol. 74, no. 3, pp. 5229–5234, 2025. [IEEE](https://doi.org/10.1109/TVT.2024.3499933)
- **[6]** Adekambi *et al.*, “Graph neural networks and multi-agent reinforcement learning for joint computing and routing in LEO satellite networks,” in *Proc. ICCWAMTIP*, 2026. [IEEE](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769220)
- **[7]** C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, and Y. Wu, “The surprising effectiveness of PPO in cooperative multi-agent games,” in *Adv. Neural Inf. Process. Syst.*, vol. 35, 2022. [Proceedings](https://proceedings.neurips.cc/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html)
- **[8]** M. Wen, J. G. Kuba, R. Lin, W. Zhang, Y. Wen, J. Wang, and Y. Yang, “Multi-agent reinforcement learning is a sequence modeling problem,” in *Adv. Neural Inf. Process. Syst.*, vol. 35, pp. 16509–16521, 2022. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/69413f87e5a34897cd010ca698097d0a-Abstract-Conference.html)
- **[9]** W. Kool, H. van Hoof, and M. Welling, “Attention, learn to solve routing problems!” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Proceedings](https://openreview.net/forum?id=ByxBFsRqYm)
- **[10]** T. Wang, F. Yu, R. Li, K. Zhang, and Z. Yao, “Probability descent-based equivalent spot scanning for satellite laser acquisition in elliptical field of uncertainty,” *IEEE Trans. Aerosp. Electron. Syst.*, vol. 61, no. 6, pp. 16837–16852, Dec. 2025.
- **[11]** R. S. Sutton, D. Precup, and S. Singh, “Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning,” *Artif. Intell.*, vol. 112, no. 1–2, pp. 181–211, 1999. [doi: 10.1016/S0004-3702(99)00052-1](https://doi.org/10.1016/S0004-3702(99)00052-1)
- **[12]** J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016. [Online](https://arxiv.org/abs/1506.02438)
- **[13]** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017. [Online](https://arxiv.org/abs/1707.06347)
- **[14]** Y. Zhang and K. W. Ross, “On-policy deep reinforcement learning for the average-reward criterion,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2021, pp. 12535–12545. [Proceedings](https://proceedings.mlr.press/v139/zhang21q.html)
- **[15]** R. S. Sutton, D. A. McAllester, S. P. Singh, and Y. Mansour, “Policy gradient methods for reinforcement learning with function approximation,” in *Adv. Neural Inf. Process. Syst.*, vol. 12, 2000. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf)
- **[16]** C. Nota and P. S. Thomas, “Is the policy gradient a gradient?” in *Proc. Int. Conf. Auton. Agents Multiagent Syst. (AAMAS)*, 2020. [Online](https://arxiv.org/abs/1906.07073)
- **[17]** Z. Rao, Z. Zhu, D. Niyato, and Y. Cheng, “Dynamic LEO satellite routing approach based on deep graph attention and incremental evolutionary reinforcement learning,” IEEE Xplore doc. 11153769. [IEEE](https://ieeexplore.ieee.org/abstract/document/11153769/)
- **[18]** H. Wang, Y. Ran, L. Zhao, T. Zhang *et al.*, “GRouting: Dynamic routing for LEO satellite networks with graph-based deep reinforcement learning,” in *Proc. 4th Int. Conf. Hot Inf.-Centric Netw. (HotICN)*, Nov. 2021. [PDF](https://jiangtaoluo.github.io/HomePage/data/conf/2021-GRouting-HotICN.pdf)

> [!note]- 工作稿版本记录（保留历史编号）
>
> #### v12 的更新
>
> 候选生成统一为按 BTRDR 分数搜索前八条绑定物理路径。首版用完整图重算；集中 Critic 使用独立图编码器和按节点类型的全局均值池化。
>
> E1 精简为 B1、B4、B7、B10、R2 五个核心基线与 R3。E4 保留四组架构对照；第 VI-E 节记录两批开发与验收顺序。
>
> 当前正文的公式按首次列出顺序编号，引文按首次引用顺序编号。连续时间折扣对照与异构鲁棒性实验依次记为 E6 和 E7。
>
> 主方法改为每轮均匀随机排列，明确光终端硬互斥与逐流可行性核验，补全排列条件概率和回放口径，扩展 E4 顺序敏感性消融。v11 可在 Git 提交 `db71731` 查阅。
>
> **2026-11-27 工程与模型口径对齐修订：**
> 1. **R3 端口争用消息跨端点对称聚合**：将 `m^port` 聚合改为在统一终端关联表上跨边两端点对称容斥求和，消除无向边 $i<j$ 存储顺序引起的跨列争用漏传，恢复对卫星编号重排的置换不变性。
> 2. **多跳路径级就绪统计联合 CDF 校准**：将策略输入的路径条件期望与 P90 就绪时长由“逐跳均值/P90 取最大值”修正为由联合分布函数 $F_P(t)=\prod_{e\in\mathcal B_P}F_e(t)$ 精确积分与求逆，消除随机 PAT 下的多跳乐观低估。
> 3. **两流 Gate 2 场景稳态与主动切换完善**：解除 `TwoFlowGeometry` 与 `configs/v12_gate2_two_flow.json` 的 $1000\text{ s}$ 几何截断以支持连续长程训练，严格校验 `hold_q_s > primary_pat_s` 保证 $-\delta+\min(q,d)$ 精确解析可验，并补充对应第 I-B 节的 `handover_contention` 主动切换模式。
>
> **2026-11-30 术语与实验命名规范化修订：**
> - 清除正文与开发检查表中的跳号及开发期代号（`B1/B4/B7/B10`、`R2/R3`、`E0–E7`、`v9-Parallel/v10-Centralized`），统一采用“中文名（英文缩写）”格式表述各对比方法与实验模块（如 `双通路异构图 GNN–MAPPO（Hetero-MAPPO）`、`两流解析边界核验（TF-Verify）`、`随机业务综合性能对比（Main-Perf）` 等）；历史 `<details>` 版本记录保持原貌以便追溯。
>
> **2026-12-01 双通路对数计数、抗饱和打分与配图同步修订：**
> - **新增三张结构配图并规范图序**：将新引入的边级融合图与两张 Actor 打分头结构图提取清理至 `docs/figures/`，依次编为 **图 10**（`dual-pathway-log-count-fusion.svg`）、**图 11**（`actor-additive-scoring-basic.svg`）与 **图 12**（`actor-scoring-antisoft-layernorm.svg`），并在第 IV-D/E 节正文中补齐对照阐释与交叉引用。
> - **异构图特征与编码器代码对齐**：按 `graph.py` 与 `hetero_model.py` 更新第 IV-C 节实体特征说明（15 维流特征 $\mathbf x_f$、14 维路径特征 $\mathbf x_{fP}$、4 维关联边特征 $\mathbf x_{fP,e}$、14 维物理边特征 $\mathbf x_e$ 与 5 维终端特征 $\mathbf x_t$，明确角速度 $\omega_e$ 归属于 $\mathbf x_e$）；同步修订式(30)以纳入均值聚合后的对数独立竞争流计数 $\log(1+n^{\rm share}_{f,e})$、$\log(1+n^{\rm port}_{f,e})$、各级 $\operatorname{LN}$ 与路径残差读出，并在第 V-C 节补充 Actor/Critic 独立优化器与梯度裁剪口径、更新附录表 VIII 符号及检查表中已清理 `legacy_homo` 与历史检查点迁移的说明。
>
> #### v11 的更新（2026-11-24）
>
> 主方法调整为资源邻域观测下的流级 GNN–MAPPO，统一逐流动作、团队训练和顺序敏感性实验。v10 集中式联合策略保留为 E4 对照，其大纲可在 Git 提交 `21c1b0a` 查阅。
>
> #### v10 的更新（2026-11-24）
>
> - 将公共协调器移出主方法，由共享 Actor 逐步生成最终执行的联合动作。环境核验物理约束后整批执行，旧协调器作为 E4 对照保留。
> - 重写联合序列的概率、逐步 PPO 裁剪及平均奖励梯度，补充非交互组的规范顺序、掩码诊断和解码耗时对照。
> - 增加强非学习对照 B10，补充 E5a 备路代价翻转曲线和取消后资源释放验收。v9 可在 Git 提交 `93bf45d` 中查阅。
> - 为便于与 v9 对照，主稿保留既有式号，原式(14)删除。
>
> #### v9 的更新（2026-11-24）
>
> - 按 IEEE 期刊论文组织摘要、索引词、正文、附录与参考文献。重编式号与引文编号，保留实验设计和模型设定。
> - 将随机业务生成并入系统模型，采用随机到达、随机请求数量和由服务过程形成的并发。训练利用后续到达产生的团队回报，在线按当前会话、资源状态和获准星历窗口决策。
> - 补充并行建链下的路径级复用分析、端口释放与 PAT 等待公式，以及同分布、到达率变化和 OD 构成变化的测试。
> - 明确物理事件与策略调用的区分、PAT 观测边界、协调器字典序、槽位记账、逐流 PPO 和片段截断处理。最小环境按第 6.5 节验收。
> - 上一版 v8 可在 Git 提交 `6385117` 中查阅。
>
> #### v8 的更新
>
> §2.2 将业务写为随机会话生成过程。到达时刻和 OD 由同一随机过程采样，窗口计数和在网并发由过程实现产生。性能和机制检验采用已到达流与获准星历窗口。
>
> 以 v7 为底稿，保留其随机 PAT、事件协议、需求信息层级和折扣 SMDP。合并稿的研究定位、具体可见性条件、两流让路算例、双通路 Actor、主动规则基线与可归因实验并入对应章节。容量继续以给定的并发会话上限进入物理约束。v7、SCI v2 和合并稿可在 Git 提交 `2c63cd0` 的 `docs/` 目录中查阅。
>
> #### v7 相对 v6 的调整（2026-11-21）
>
> | 修改 | 对应位置 |
> | --- | --- |
> | 以停止时间和终止标记处理 PAT 成功与重试耗尽，在转移核中纳入到达及 PAT 随机性 | 2.1、2.3、3.1、D0 |
> | 区间内按事件发生时间折扣，区分折扣与差分 Critic 和 PPO 采样代理 | 3.4、4.6、5.5 |
> | 明确确定性首达节省和随机持有条件下的双分支比较，Erlang-B 用作可校准的容量评分 | D1、D1′、D3、E3 |
> | 区分求解方式差异与高阶需求信息，以配对干预解释容量敏感性 | 6.2、E2、E3 |
> | 加入首步符号检验、工作量漂移、有限时域评价及两种槽秒利用率 | 3.3、7.1、7.3–7.4 |
>
> #### v6 相对 v5 的调整
>
> | v5 | v6 | 位置 |
> | --- | --- | --- |
> | 式（17）含 $w_s\approx w_o\times$ 中断秒、$w_p\approx$ 机会成本 $\times T^{\rm att}$ | 只计实现的等待、中断与时延；$w_s,w_p$ 仅表示物理开销，主实验取 0 | 3.2 |
> | 式（16）仅传播时延 | 增加逐跳处理时延 $C^{\rm proc}$ | 3.2 |
> | 应用叙述为 DC 同步与 AI 权重；$B_f/v_f$ 取 $T^{\rm att}$ 的 1–10 倍；“数十秒”“数分钟” | 机制区声明；会话时长比为显式因素；M0 前置统计；E0 在尺度因子 1 处不翻则停 | 第 0 节，7.1 |
> | C2 为“刻画耦合” | 降为局部首达近似与失效区，指标质量以边际价值回归检验 | 第 0 节，3.5 |
> | D3 的“轻载近似凸”预测 | 按 $C_{\max}$ 的数值表；不沿路径相乘；只作特征 | 3.5 |
> | PAT 目标不可撤销 | 允许取消且不加显式罚 | 2.5，第 8 节 |
> | 提交即占槽为唯一协议 | 预留时点作为因素（E0、E4） | 2.6，7.1 |
> | 控制器侧残留 $\sigma_e,\eta_e$ | 明确为仿真器侧实现量；D1 标为确定性特例；描述符在 PAT 启动时冻结 | 2.1，2.3，3.5 |
> | E2 的信息组未规定相位与日周期 | 日周期公开，$g=0$ 不给相位，$H$ 三档 | 3.5，7.4 |
> | H3 不可证伪 | 预先指定 H3a–c，阻塞流秒按来源分解 | 7.3，7.4 |
> | 跨 OD 相关仅一句话 | 共享潜在状态为显式因素 | 6.1，7.1 |
> | 基线口径；B4 无定义 | B7、B9 两列；B2–B5 待补定义；复用 CSPF、DBR、ISASR；ISASR 参数来源写死 | 7.2 |
> | 规划器 1.3 s 仅在风险表 | E1 并列一行含计算延迟的对照 | 2.4，7.4 |
> | 平均奖励为主目标 | 折扣 SMDP 为主，平均奖励留 E8 | 第 5 节 |
> | 协调器规则有两套说法 | 统一成一个算法（基准、顺位让位、组合改进） | 2.5 |
> | 并发度未标定；种子数 10 | M0 统计共享边比例；试点定 $n$ | 7.1 |
> | 规模与 GSL 主张偏强 | 主张收窄为区域子网验证；GSL 与天气写成局限 | 2.1，第 8 节 |
>
> #### v5 相对 v4 的调整
>
> | v4 | v5 | 位置 |
> | --- | --- | --- |
> | PAT 时长为统一参数 $\eta_e$（5–30 s） | 采用 BTRDR 的 PAT 模型：描述符由星历确定，实现随机（重试、并行瓶颈）；状态改记 PAT 已用时，$\sigma_e$ 为仿真器侧倒计时 | 2.1，2.3，3.1，4.3 |
> | 式（D1）仅适用于确定性 PAT | 新增随机 PAT 推广（式 D1′） | 3.5 |
> | 容量只以决策时刻的指示函数门控 | 以 Erlang 阻塞门控（式 D3）刻画，并给出区间性预测 | 3.5 |
> | 槽位语义未定义 | 提交即预留、新旧同占、取消即释放、再生中继假设 | 2.6 |
> | 假设写成结论；机制翻转实验无编号 | 改为待检验假设 H3；新增 E0 | 第 0 节，7.4 |
> | B 系列缺 ISASR；BTRDR 仅列为可选 | 增加 B9 ISASR，B7 明确为单流算法逐流应用 | 7.2 |
> | 应用叙述含 5–30 s 与“GB 级”、时延敏感的金融专线 | 按 $T^{\rm att}_e$ 标定数据量；删去金融专线并声明不建模小包业务 | 第 0 节，7.1 |
> | 星历延拓待确认 | 确认 $\Delta t=5$ s、$N=721$（约 0.63 个轨道周期），复用 BTRDR 的 Walker 外推 | 2.7 |
>
> #### v4 相对 v3 的重大调整
>
> | v3 | v4 | 位置 |
> | --- | --- | --- |
> | 仅抽象提及低轨网络，缺乏具象应用驱动 | 明确锚定“全球跨洋高价值专线与分布式 DC 即时同步天基光骨干网”，流大小与 PAT 耗时同量级 | 第 0 节，第 1 节 |
> | 主模型假设链路容量充足；$C_{\max}$ 仅作敏感性扩展（2.6 节） | **信道容量 $C_{\max}$ 提升为主线模型与核心物理约束**，采用流级波道独占；协调器同步仲裁终端互斥与容量 | 第 0 节，2.1，2.2，2.5，2.6 节 |
> | 复用收益为无界线性模型 | 引入容量饱和衰减机理，突发流量（MMPP）预测直接绑定“防容量击穿” | 第 3.5 节 |
> | 异构图仅记录使用流数 | 链路增加占用信道 $k_e$、剩余信道与饱和度；路径增加瓶颈可用信道 | 第 4.3 节 |
> | E3 仅扫描负载强度与 PAT 比例 | **E3 升级为“负载-容量-可见寿命”多维物理相图**，检验终端瓶颈与信道瓶颈之间是否存在相变 | 第 7.4 节 |
> | 风险清单存在“无容量假设被质疑” | **勾销此风险项**，改为验证异构与极端容量退化稳健性（E9） | 第 8 节 |
>
> #### v3 相对 v2 的调整
>
> | v2 | v3 | 位置 |
> | --- | --- | --- |
> | 主命题：PAT 与终端竞争下的主动多流路由 | 主命题：星历确定性与并发业务随机性的联合优化；PAT 与终端竞争是二者的耦合机制 | 第 0 节 |
> | 协议与协调器为独立贡献（C2） | 降为 C3 中的实现机制 | 第 0 节，2.5 |
> | 需求预测为扩展 | 业务不确定性建模与需求信息层级进入主线 | 第 6 节 |
> | — | 新增确定性—随机性分解、链路复用价值（式 D1）与信息价值指标（式 D2） | 3.5 |
> | — | 新增 Reuse-Index 基线；B6 拆为几何前瞻/点预测/情景三档 | 7.2 |
> | E1–E4 为主线 | E1–E5 为主线，新增信息消融矩阵（E2）与相图（E3），触发/周期降为扩展（E6）；实验编号相应后移 | 7.4 |
> | M1 先建环境与基线 | M1 先检验几何窗口与 OD 构成能否翻转首步选路，再用同一规划器做 E2 四格配对 | 第 7、8 节 |
>
> #### v2 相对原稿
>
> | 评审问题 | 本稿处理 | 位置 |
> | --- | --- | --- |
> | 缺 RL 基线、前瞻基线与 oracle | 新增 R1、R2、B6a–c、O1 | 7.2，E1、E5 |
> | 贡献打包过满 | 主线收为 C1–C3，其余列扩展 | 第 0 节 |
> | 平均奖励稳态与数据冲突 | 星历延拓与相位状态；多相位检验 | 2.7，3.3 |
> | 联合概率比方差 | 默认逐流，联合列消融；增加折扣对照 | 5.4，5.5，E8 |
> | 预测强度、潜在调制与实际到达容易混淆 | 明确按历史条件预测和到达时揭示的时序，分别比较条件均值、条件分布与预知样本的 O1 | 第 2.2、6、7 节 |
> | 成本权重无标定 | 等效秒量纲、范围、校准/测试分离；删去 $\kappa_n$ 与拒绝项 | 3.2 |
> | 协议并存、触发不一致、PAT 不可撤销 | 固定先建后拆；释放事件统一为触发；列为局限 | 2.3，2.4，第 8 节 |
> | 协调器字典序规则与成本不一致 | 改为按 $w_o,w_w$ 加权的获配数 | 2.5 |
> | 符号冲突与稿面残留 | 统一符号；删去重复公式与内部批注 | 第 9 节，第 8 节 |

## 开发与实验检查表

> [!info] 当前进度（2026-12-02，Phase 3 全套代码与 CUDA 多进程验证完成）
> Phase 0、Phase 1（Gate 1）与 Phase 2（Gate 2，`Hetero-MAPPO` / `Attn-MAPPO` / `w/o m^port` 5 种子两流三线对比及计数效用对照）已全面通过验收。Phase 3 全部代码、千星向量化几何与并行引擎、`Main-Perf` 五方基线及计算时延对照、`Proto-Order` 四组协议对照已开发完成并通过本地 CUDA + 多进程测试，待迁移至高性能服务器运行完整 5 种子 × 3 档负载正式实验。

本计划以当前大纲、单一 BTRDR 候选生成器和三个 RL 基线（Attn-MAPPO、DGA-IES、GRouting）、一个工程参考（BTRDR-Rand）加双通路异构图 GNN–MAPPO（Hetero-MAPPO）的实验配置为准。各阶段按验收节点（Gate）推进。

### Phase 0 文档同步与接口冻结

- [x] 核对第 VI-B 节。主实验采用 **随机顺位动态光星间链路路由（BTRDR-Rand）**（工程参考）、**无关系注意力 MAPPO（Attn-MAPPO）**（`arch="r2_attention"`，优先级 1）、**深层图注意力增量演化路由（DGA-IES [17]，光链路适配版）**（优先级 2）、**链路状态图 DQN 路由（GRouting [18]，光链路适配版）**（优先级 3）和 **双通路异构图 GNN–MAPPO（Hetero-MAPPO）**（`arch="r3_hetero"`）；历史同构图原型（`legacy_homo`）、`ISASR` 及旧版规则变体移出主表，学习模块全面统一至 v12 异构图与统一物理掩码框架。执行协议对照采用 **Hetero-MAPPO**、**固定到达顺序（Seq-Arrival）**（`order_mode="arrival"`）、**同快照并行提案与贪心仲裁（Parallel-Arb）** 与 **集中式联合选路（Cent-Joint）**。
- [x] 定义核心数据结构与全局配置，覆盖卫星和地面站终端状态、物理边三态（OFF、PAT、ACTIVE）、活跃流及临时资源记录（Ledger）。统一随机流接口，分别管理业务到达、PAT 采样和排列抽样。

### Phase 1 最小事件驱动仿真器与单元测试（Gate 1）

- [x] 实现连续时间事件队列，支持心跳检查（$T_{\rm chk}=1\ \mathrm{s}$）、新流到达、会话完成、PAT 结束和几何断链失效，按第 II-D 节的四步因果序结算。
- [x] 实现资源记账与物理掩码，覆盖先建后拆并集核算（式(12)）、提交即预留的容量检查（式(15)）、终端异向互斥（式(3)）和几何可见性（式(4)）。
- [x] 用确定性 PAT 跑通表 III 全部七项手算用例。
    - [x] 同边共享仅启动一次 PAT，每流各占一个容量单位。
    - [x] 异向竞争满足终端硬互斥，物理约束违例次数为零。
    - [x] 并行瓶颈条件下复用的端到端收益为零（式(25)）。
    - [x] 核对等待端口释放后冷启动与同边复用的就绪耗时（式(26)）。
    - [x] 两次决策间自动就绪，从实际就绪时刻累计成本和交付数据。
    - [x] 掩码屏蔽同终端异向候选，放行有剩余容量的同边候选。
    - [x] 轮内取消在建目标后，无其他引用的资源立即对后续流可用。
- [x] 接入随机 PAT，采用式(6)的 FOU 模型、冻结描述符 $\mathcal D_e^0$ 和最大扫描次数 $K_{\max}=10$，验证重试耗尽与同刻失效的撤销逻辑。

### Phase 2 BTRDR 生成器、GNN–MAPPO 与机制验收（Gate 2）

- [x] 实现单一 BTRDR 候选路径生成器，按式(11)用状态扩展 A* 搜索得分最低的前八条绑定物理路径，沿用式(11)的评分项（已支持星历前瞻消融实验（LA-Abl）关闭前瞻时的候选前瞻隔离 `use_lookahead=False`）。
- [x] 记录每轮逐流的不同卫星节点序列数、仅保持或取消可用的比例，以及两流解析边界核验（TF-Verify）与双通路消息消融与决策翻转实验（Msg-Abl）所需的首选与备路是否入池（已实现 `mean_candidates_per_flow`、`mean_distinct_node_sequences`、`only_keep_or_cancel_ratio`、`mean_candidate_gen_ms` 及 `actor_tanh_mean_abs_u` / `actor_tanh_sat_ratio` / `a_first_d_sensitivity` 全流程日志）。
- [x] 实现 **双通路异构图 GNN–MAPPO（Hetero-MAPPO）**（代码 `arch="r3_hetero"`）。
    - [x] 构建异构图 $\mathcal H_{n,k}$。首版完整重算图和双通路消息 $m^{\rm share}$、$m^{\rm port}$（式(29)–(30)），采用按有效邻居数归一化聚合、独立竞争流对数计数特征 $\log(1+n^{\rm share}_{f,e})$、$\log(1+n^{\rm port}_{f,e})$（$n^{\rm port}$ 跨边跨端按流严格去重）、各级 LayerNorm 与路径残差 $\operatorname{LN}(\mathbf h^{(0)}_{fP}+\phi_p(\cdot))$，验证跨端点列位的端口争用传播与卫星编号置换不变性（已补齐 15 维流特征含在服/在建路径状态，并兼容旧 10 维流特征及无对数计数 $\phi_r$ 历史检查点无损迁移）。
    - [x] 验证多跳异构 FOU-PAT 路径级特征（$p_P$、条件期望与 P90 就绪时长）同联合 CDF $F_P(t)=\prod_e F_e(t)$ 及蒙特卡洛抽样的一致性。
    - [x] 实现共享 Actor 的抗饱和打分与掩码采样（式(31)–(32)），在 $\tanh$ 前施加 $\operatorname{LN}_{\rm no\text{-}affine}$ 防止打分饱和，并配套每轮均匀随机排列 $\sigma_n$。
    - [x] 实现集中式 Critic，独立编码轮首全网图 $\mathcal H_{n,0}$，分别对流节点和边节点做均值池化，再拼接全局统计量（Actor/Critic 采用独立 Adam 优化器与独立梯度裁剪）。
    - [x] 实现连续物理时间折扣回报、GAE 与逐流 PPO 更新（式(33)–(38)），统一训练与评估的 $1\ \mathrm{s}$ 决策时钟。
- [x] 运行 **两流解析边界核验（TF-Verify）** 与 **双通路消息消融与决策翻转实验（Msg-Abl）**。确认两流稳态夹具支持无限视野长程训练、$-\delta+\min(q,d)$ 精确等待差校验、`share` 单边共享仅启动一次 PAT 占两槽位与 `handover_contention` 主动切换校验（`tf_verify_passed = true`、最大解析误差为 0、违例数为 0）；取 $\delta=2\ \mathrm{s}$、$q=6\ \mathrm{s}$ 并扫描 $d\in\{0.5,1,2,3,5,8\}\,\mathrm{s}$，完成 5 组随机种子（`7, 17, 42, 73, 101`）下 **Hetero-MAPPO** 与 **去除异向争用消息（w/o $m^{\rm port}$）**（`ablate_port=True`）并发验证。
- [x] **Gate 2 验收**：抗饱和与对数计数改造后全部 10 次两流回归运行末轮饱和比例均保持 `sat_ratio = 0.00`（平均 $|\mathbf u|=0.86\text{--}0.88$，零物理违例与零截尾）。`Hetero-MAPPO` 在 **4/5** 种子（`7, 17, 73, 101`）严格通过 Gate 2 硬阈值，且全部 5 个种子均学出跨 $d=2\ \mathrm{s}$ 的强单调翻转（跨 $d$ 极差 `0.8291–0.9767`、平均敏感度 $D=6.93$，$d=0.5\ \mathrm{s}$ 时 $P(\text{A绕行})\le 0.0236$、$d\ge 5\ \mathrm{s}$ 时达 `0.8332–0.9938`；唯一未达严格线的种子 `42` 在 $d=1.0\ \mathrm{s}$ 为 `0.3046` 且贪心动作已选首选）；`w/o m^port` 在 5/5 种子上跨 $d$ 极差均严格为 `0.0000`、$D=0.00$，因果归因通过（详见 `outputs/gate2_multiseed_cnt_20261201/multiseed_report.json`）。另在受控多流（$k=1$ vs $k=9$ 同质竞争流）实验中，启用计数模型将目标流让路概率从 `0.0436` 提升至 `0.9955`（平均等待 `1.5377 s`），而计数置零退化为恒定 `0.9990`（`2.0032 s`）；30/50 流热点单图计数耗时 `0.49–0.57 ms`、32 图合批（`992` 流）CPU 计数 `2.59 ms`、CUDA 峰值显存 `157.80 MB`。

### Phase 3 全星座接入与主线对照实验（Gate 3）

- [x] 接入 1,584 星 Walker 星座（72 个轨道面、每面 22 星，550 km，53°）、含 $J_2$ 摄动的解析轨道传播、星地视野内即连简化口径（`gsl_pat_duration = 0`）、**24 全球枢纽站与 36 组热门跨洲际及区域走廊 OD**、拉长的单流负载（`15–45 s`）及低、中、高三档泊松并发到达流，并完成 1,584 星基准压测与 CUDA 显存摸底（详见 `mega_constellation.py` 与 `configs/v12_phase3_mega_{light,medium,heavy}.json`：建表 `0.45 s`，紧凑子图压降 ~60×，4 进程加速 `3.64×`，CUDA 显存峰值 `32–154 MB`）。
- [x] 补跑 **Attn-MAPPO**（`arch="r2_attention"`）5 种子两流 Gate 2 对照，形成 `Hetero-MAPPO`、`Attn-MAPPO`、`w/o m^port` 两流机理三线翻转对比数据（详见 `outputs/gate2_multiseed_attn_20261201/three_curve_comparison.csv`，4/5 种子严格通过且全程 `sat=0`），待 Phase 5 绘制矢量图联动主表。
- [ ] 在服务器上完成第一批同池基线 **BTRDR-Rand**（工程参考）与 **Attn-MAPPO**（RL 优先级 1）1,584 星热门 OD 场景完整 **Main-Perf** 正式对比（`BTRDR-Rand`、`ft_sum` 稀疏键聚合、`compact_edges` 紧凑图、`spawn` 并行训练与配对评估均已完成代码接入并通过本地 4 进程 CUDA `smoke` 零违例验证；待服务器运行三档 × 5 种子正式预算）。
- [ ] 在服务器上完成光链路适配版 **DGA-IES**（RL 优先级 2）与 **GRouting**（RL 优先级 3）在三档负载与热门 OD 下的 **Main-Perf** 五方完整配对比较及计入计算时延的对照（`DGA-IES`、`GRouting` 与 `advance_for_compute_delay` / `validate_deferred_actions` 计算延迟重规划对照代码已全部完成并经本地测试通过；待服务器运行完整训练与 600 s 评估）。
- [ ] 在服务器上完成 **执行协议与顺位敏感性对比（Proto-Order）** 正式实验，对比 **Hetero-MAPPO**、**固定到达顺序（Seq-Arrival）**（`order_mode="arrival"`）、**同快照并行提案与贪心仲裁（Parallel-Arb）**、**集中式联合选路（Cent-Joint）** 及 **整轮联合概率比裁剪（Joint-Clip）**（`clip_mode="joint"`）（全部四组协议代码、分顺位等待遥测 `early/mid/late_rank_wait_s` 与 CUDA 本地 `proto-smoke` 已全部实现并通过验证；待服务器正式实验）。

### Phase 4 泛化、相图与扩展消融

- [ ] **业务分布外泛化测试（OOD-Gen）**：冻结模型参数，分别测试同分布新轨迹、到达率 $\lambda$ 迁移和 OD 构成 $p_{sd}$ 迁移。
- [ ] **并发容量与负载相图分析（Cap-Phase）**：扫描 $C_{\max}\in\{2,4,8\}$ 和负载强度，识别终端互斥主导与链路容量饱和主导的区域及其边界。
- [ ] **星历前瞻消融实验（LA-Abl）**：对比完整模型与 **屏蔽星历前瞻（w/o Lookahead）**（`use_lookahead=False`）的提前建链比例和及时就绪率（`use_lookahead=False` 在图特征与候选生成两侧的前瞻隔离已通过单测，待跑正式实验）。
- [ ] **连续时间折扣与平均奖励目标对比（Obj-Comp）**：比较连续时间折扣目标（式(33)）与平均奖励差分价值目标（**Avg-Reward**，式(39)–(40)）。
- [ ] **异构拓扑与参数失配鲁棒性测试（Rob-Test）**：测试主干与边缘容量异构、多地面终端扩展和 PAT 参数估计偏差。

### Phase 5 数据汇总与论文排版

- [ ] 导出各实验的统计表与矢量图，包括翻转曲线、成本分解柱状图、相图热力图和分箱耗时图。
- [ ] 转入 LaTeX 后，复核公式、图表与正文交叉引用。
