# 光链路对准捕获跟踪（PAT）与视场不确定度（FOU）统计建模

本文拆解低轨光学星间链路（O-ISLs）中**对准、捕获与跟踪（Pointing, Acquisition, and Tracking, PAT）**的物理成因、**各向同性视场不确定度（Field of Uncertainty, FOU）**模型、随机多轮扫描停止时间建模，以及在线控制器必须遵守的**因果信息边界**。

> [!NOTE]
> **一句话理解 PAT 与 FOU**
> 卫星激光通信的波束极窄（微弧度量级，好比在数千公里外用手电筒照中一枚硬币）。建链前终端必须先在不确定区域（FOU）内逐点扫描捕获对端光束；**轨道位置误差、平台姿态抖动和星间高速相对转动**决定了不确定区域有多大，从而直接决定了建链耗时的随机分布与失败风险。
>
> **关联大纲**：[v12 论文大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 第 II-A、II-C、VI-A 节。

---

## 一、为什么激光星间链路不能“看见就通”？

在传统微波通信中，天线波束较宽，只要两颗卫星几何可见就能快速建立连接；但在自由空间光通信（FSO）中，几何可见（$\chi_e(\tau) = 1$）与可实际传数（$q_e(\tau) = \mathrm{ACTIVE}$）之间横亘着耗时数秒至数十秒的 **PAT 物理过程**：

1. **指向（Pointing）**：根据星历计算对端卫星的预测方位，驱动粗/精光学转台指向目标方向；
2. **捕获（Acquisition）**：由于星历位置偏差、平台微振动与转台动态滞后，初始指向通常偏离真实对端，必须在不确定区域（FOU）内按网格逐点扫描并等待信标光命中；
3. **跟踪（Tracking）**：一旦捕获成功，转入闭环精跟踪（链路进入 $\mathrm{ACTIVE}$），此后只要几何不断链即可持续传输数据。

在大纲第 II-A 节中，每条物理边的离散三态转换严格遵循：

$$
\mathrm{OFF} \xrightarrow{\text{锁定两端终端、启动扫描}} \mathrm{PAT} \xrightarrow{\text{捕获成功且仍可见}} \mathrm{ACTIVE}.
$$

**关键物理约束**：处于 $\mathrm{PAT}$ 状态时，两端激光终端已经被硬件锁定（$u_e = 1$），但尚不能传数（$x_e = 0$）。这就是冷启动建链会同时引发“接入排队等待”与“占用关键端口阻碍其他流”的物理根源。

---

## 二、视场不确定度（FOU）角方差模型（式(6)）

大纲式(6)采用各向同性 FOU 模型，将初始指向误差的角方差建模为三项独立随机误差的方差叠加：

$$
\sigma^2_{{\rm FOU},e} = \sigma_{\rm att}^2 + \Big(\frac{\sigma_{\rm pos}}{d_e}\Big)^2 + (\tau_{\rm servo}\,\omega_e)^2.
$$

### 三项误差的物理含义与数量级对比

按大纲第 VI-A 节的默认参数（$\sigma_{\rm att} = 100\ \mu\mathrm{rad}$、$\sigma_{\rm pos} = 50\text{ m}$、$\tau_{\rm servo} = 0.035\text{ s}$），以典型星间距离 $d_e = 1000\text{ km} = 10^6\text{ m}$ 为例做量级估算：

| 误差来源 | 数学项 | 物理机制 | 典型量级示例（$d_e = 1000\text{ km}$） |
| :--- | :--- | :--- | :--- |
| **姿态角抖动** | $\sigma_{\rm att}^2$ | 卫星本体微振动、星敏感器定姿与转台基准误差 | $100\ \mu\mathrm{rad}$ |
| **位置投影误差** | $(\sigma_{\rm pos}/d_e)^2$ | 星历/定轨三维位置偏差投影到视线张角上；**距离越远，张角反而越小** | $50 / 10^6 = 50\ \mu\mathrm{rad}$ |
| **动态伺服滞后** | $(\tau_{\rm servo}\,\omega_e)^2$ | 卫星高速相对转动（角速度 $\omega_e = \|\dot{\mathbf n}_{ij}\|$）与转台伺服响应时滞耦合产生的滞后角 | 若 $\omega_e = 5\ \mathrm{mrad/s}$，则 $0.035 \times 5000 = 175\ \mu\mathrm{rad}$ |

> [!TIP]
> **为什么异轨链路往往比同轨链路更难建链？**
> 同轨前后相邻卫星的相对视线角速度 $\omega_e$ 极小，FOU 主要由静态姿态抖动 $\sigma_{\rm att}$ 主导，建链快且稳定；而**异轨斜交或反向链路**的 $\omega_e$ 极大，动态伺服滞后项 $(\tau_{\rm servo}\,\omega_e)^2$ 迅速放大 FOU，导致扫描网格点数 $M_e$ 激增、单轮扫描时间拉长且捕获失败风险明显升高。

---

## 三、随机网格扫描、重试耗尽与“启动冻结描述符”

### 1. 多轮网格扫描的概率结构

给定 FOU 角方差后，扫描网格包含 $M_e$ 个离散扫描点，第 $i$ 个扫描点的命中概率为 $p_{e,i}$，单点驻留时间为 $T_{\rm dwell}$（大纲第 VI-A 节默认取 $5\text{ ms}$）：
* **单轮完整扫描的捕获成功概率**：
  $$p_e^{\rm scan} = 1 - \prod_{i=1}^{M_e}(1 - p_{e,i}).$$
* **单轮扫描失败的固定耗时**：完整扫完所有 $M_e$ 个网格点仍未命中，耗时为 $T_e^{\rm scan,fail} = M_e T_{\rm dwell}$。
* **单轮成功的条件耗时分布**：记为 $F_e^{\rm succ}$，支撑集位于 $(0, T_e^{\rm scan,fail}]$（越早扫中耗时越短）。
* **最多重试 $K_{\max}$ 次（含首次，默认 $K_{\max} = 10$）**：
  * 第 $k$ 轮捕获成功（$1 \le k \le K_{\max}$）的概率为 $(1 - p_e^{\rm scan})^{k-1} p_e^{\rm scan}$，此时总耗时为 $(k-1) T_e^{\rm scan,fail} + T_{\rm succ}$（其中 $T_{\rm succ} \sim F_e^{\rm succ}$）；
  * 全部 $K_{\max}$ 轮均失败的概率为 $(1 - p_e^{\rm scan})^{K_{\max}}$，此时标记 $J_e = \mathrm{fail}$，总停止时长为 $T_e^{\rm stop} = K_{\max} T_e^{\rm scan,fail}$，系统触发建链失败事件并撤销依赖该跳的目标路径。

### 2. 为什么要“启动时冻结描述符 $\mathcal D_e^0$”？

虽然低轨卫星始终处于高速运动中，但一次 PAT 通常历时数秒，远小于轨道几何显著演化的分钟级时间尺度。在发起 PAT 的瞬间冻结描述符 $\mathcal D_e^0 = (p_e^{\rm scan}, T_e^{\rm scan,fail}, F_e^{\rm succ}, K_{\max})$ 具有两重优势：
1. **仿真器可高效推进**：建链启动瞬间即可按 $\mathcal D_e^0$ 独立采样 $(T_e^{\rm stop}, J_e)$，并将结束倒计时直接推入连续时间事件队列；
2. **统计口径严格对齐**：在线控制器与仿真器拥有完全一致的先验分布，能够解析计算条件剩余建链时间分布与路径窗口就绪概率。

---

## 四、因果信息边界：为什么控制器只能看 $T_e^{\rm elapsed}$？

仿真器内部在启动 PAT 时已经采出了真实的停止时长 $T_e^{\rm stop}$ 与成败标签 $J_e$（用于内部倒计时触发事件）。但**在线路由策略（Actor）绝对禁止读取 $T_e^{\rm stop}$ 与 $J_e$**——否则相当于“偷看未来结果”。

在线控制器唯一合法观测的信息 $\mathcal I_e^{\rm PAT} = (\mathcal D_e^0, T_e^{\rm elapsed})$ 包含：
1. 启动时冻结的统计描述符 $\mathcal D_e^0$；
2. 当前已持续扫描的物理时长 $T_e^{\rm elapsed} = \tau - \tau_e^{\rm PAT,start}$。

由于截至时刻 $\tau$ 该边仍处于 $\mathrm{PAT}$ 状态，控制器已知一个确定性事实——**$T_e^{\rm stop} > T_e^{\rm elapsed}$**。据此，控制器通过条件后验分布：

$$
\operatorname{Law}\!\left(T_e^{\rm rem},\ J_e \mid T_e^{\rm stop} > T_e^{\rm elapsed},\ \mathcal D_e^0\right),
\qquad T_e^{\rm rem} = T_e^{\rm stop} - T_e^{\rm elapsed}
$$

来推断条件剩余建链期望耗时、P90 分位数以及在可见窗口内成功就绪的条件概率。

> **直觉算例（为什么 PAT 不具有无记忆性？）**
> 假设单轮失败耗时 $T_e^{\rm scan,fail} = 2\text{ s}$、最大扫描次数 $K_{\max} = 2$（即最多扫描 $4\text{ s}$）。如果某条边已经持续扫描了 $T_e^{\rm elapsed} = 3.5\text{ s}$ 仍未激活，控制器即可推断它已处于第 2 轮（最后一轮）扫描的尾声，剩余耗时至多只有 $0.5\text{ s}$——它要么在未来 $0.5\text{ s}$ 内成功激活，要么重试耗尽而彻底失败。这种强时间依赖性违背无记忆性，正是大纲必须在 SMDP 状态 $\mathcal Q_n$ 中显式记录 $T_e^{\rm elapsed}$ 的根本原因。

---

## 五、多跳并行建链与路径窗口就绪概率（式(13)–(14)）

对一条包含未激活物理边集合 $\mathcal B_P$ 的端口绑定候选路径 $\widetilde P$，各跳端到端位于不同物理边上，因此可**并行同时启动 PAT**。整条路径能否在断链前成功通车受限于两重约束：

1. **木桶效应（最慢一跳决定就绪时刻）**：
   $$T_P^{\rm ready} = \max_{e \in \mathcal B_P} T_e^{\rm rem}.$$
2. **窗口寿命上限（全跳必须在路径断链前捕获成功）**：
   路径最早几何失效时长为 $T_P^{\rm vis} = \min_{e \in \widetilde P} T_e^{\rm vis}$，窗口内成功就绪事件定义为：
   $$G_P = \{\forall e \in \mathcal B_P,\ J_e = \mathrm{succ}\} \cap \{T_P^{\rm ready} < T_P^{\rm vis}\}.$$

在各跳捕获过程条件独立的设定下，最大值小于 $T_P^{\rm vis}$ 等价于所有未激活边均小于 $T_P^{\rm vis}$，因此路径级条件就绪概率可解析分解为各跳条件概率的乘积（大纲式(14)）：

$$
p_P = \Pr(G_P \mid S_n, \widetilde P) = \prod_{e \in \mathcal B_P} \Pr\!\left(J_e = \mathrm{succ},\ T_e^{\rm rem} < T_P^{\rm vis} \mid \mathcal I_e^{\rm PAT}\right).
$$

当所有跳均已激活（$\mathcal B_P = \varnothing$）时，$p_P = 1$ 且 $T_P^{\rm ready} = 0$。该概率与条件就绪时长（均值、P90 分位数）共同作为星历前瞻特征进入异构图的路径特征 $\mathbf x_{fP}$，也是 B4 规则基线的排序依据。
