# Bellman 方程在主动多流路由中的含义

Bellman 方程的核心思想，是将“从当前状态出发的长期价值”拆解为两部分：
1. **即时阶段回报（或成本）**：从当前决策到下一次决策之前实际发生的等待、中断、传输时延与物理动作开销；
2. **后续延续价值**：下一状态所承载的长期影响，体现当前资源分配留给后续网络的物理遗产（如哪些链路已完成 PAT、哪些激光终端已被占用、各流还剩多少待传数据）。

> [!NOTE]
> **本文定位**
> 本文为 [v12 大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 的配套推导与阅读笔记，将全部关键公式直接展开说明（文中具体数值均为教学演算示例），涵盖三条主线：
> - **长期平均成本最优框架**：用于稳态理论分析与主动切换边界推导；
> - **连续物理时间折扣框架**：用于主线 MAPPO 训练与 GAE 优势估计；
> - **固定策略平均奖励框架**：用于 E6 平均奖励对照实验。

---

## 一、标准离散时间 Bellman 方程

先从等步长的离散时间 MDP 出发，建立 Bellman 递推的基本直觉。

### 1. 策略评价：给定策略时，为什么可以只向前看一步？

令 $S_n$、$A_n$、$r_n$ 分别为第 $n$ 步的状态、动作和实际奖励，$\gamma \in [0, 1)$ 为每步折扣因子。将无限步累计折扣回报的首项拆出：

$$
G_n = \sum_{j=0}^{\infty} \gamma^j r_{n+j} = r_n + \gamma G_{n+1}.
$$

在固定策略 $\pi$ 下，由于 **Markov 性**（当前状态已包含决定未来转移所需的全部信息），一旦给定下一状态 $S_{n+1} = s'$，未来回报的条件期望就等于价值函数 $V^\pi(s')$。令单步期望奖励为 $r(s, a) = \mathbb{E}[r_n \mid S_n = s, A_n = a]$，对当前动作选择和环境转移分别取期望，即得 **Bellman 期望方程**：

$$
V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)} \left[ r(s, a) + \gamma\, \mathbb{E}_{S' \sim P(\cdot \mid s, a)}[V^\pi(S')] \right].
$$

* **外层期望**对策略 $\pi(\cdot \mid s)$ 可能采样的动作求平均；
* **内层期望**对同一动作下环境转移 $P(\cdot \mid s, a)$ 可能产生的下一状态求平均；
* **Critic 的角色**：用采样轨迹逼近上述期望关系。同一个动作单次执行后可能得到极好或极坏的观测结果，这两种结果都是对同一个条件期望的随机采样。

### 2. 最优控制：寻找最优策略时，为什么把动作期望换成最大值？

若当前动作可以自由择优，且从下一状态起也持续按最优策略执行，则最优价值函数满足 **Bellman 最优性方程**：

$$
V^\star(s) = \max_{a \in \mathcal{A}(s)} \left\{ r(s, a) + \gamma\, \mathbb{E}[V^\star(S') \mid s, a] \right\}.
$$

* **为什么 $\max$ 在内层期望 $\mathbb{E}$ 之外？** 因为智能体必须在知道随机转移结果**之前**先选定动作。
* **解的性质与对偶**：在状态与动作有限、奖励有界的折扣 MDP 中，该方程存在唯一价值解，选取达到最大值的动作即可构造最优策略；若改为正成本建模，只需将最大化奖励替换为最小化成本。
* **星间路由对应**：决策时刻必须先提交全网联合分配 $A_n$，随后环境才会揭示下一段时间内到达的新业务请求、PAT 捕获成败及链路几何演化结果。

---

## 二、为什么星间网络需要区分事件步与物理时间？

在事件驱动的星间网络仿真中，第 $n$ 轮决策从时刻 $t_n$ 开始、在 $t_{n+1}$ 结束，所经历的物理持时为 $\Delta t_n = t_{n+1} - t_n$ 秒。新流到达、PAT 建链结束或几何可见性变化等物理事件，都会异步触发下一次决策。

**SMDP（半马尔可夫决策过程）** 在给定 $(S_n, A_n)$ 后，同时刻画“下一状态 $S_{n+1}$”与“持时 $\Delta t_n$”的联合转移。需特别注意时间尺度的区分：
* **轮内多流顺序生成**：同一轮内，活跃流按随机排列依次生成动作并译码为联合分配，**这些生成步骤均发生在同一物理时刻 $t_n$**；
* **跨轮环境推进**：联合分配提交后，物理时间才随环境演化向前推进 $\Delta t_n$ 秒。

由于相邻决策间隔 $\Delta t_n$ 长短不一，回报折扣与长期平均指标都**必须绑定到真实物理时间**，而非事件步数：

1. **折扣回报必须按物理秒衰减**
   若按“每事件步固定乘 $0.9$”衰减，同样经过 $2$ 秒，跨 $1$ 个事件区间的折扣为 $0.9$，跨 $2$ 个事件区间却变成 $0.81$。改用连续时间指数折扣 $e^{-\beta \Delta t_n}$ 后，无论中间经过多少次决策，跨越 $2$ 秒的累计折扣恒为 $e^{-2\beta}$。
2. **平均成本必须按总物理时间核算**
   假设连续两段区间的“成本与持时”分别为 $(3, 1\text{ s})$ 和 $(4, 4\text{ s})$：
   * 按总物理时间平均：$(3 + 4) / (1 + 4) = \mathbf{1.4}$ **成本单位/秒**；
   * 若误按事件步数平均：$(3 + 4) / 2 = 3.5$（每事件平均成本）；
   * 若误按区间成本率等权平均：$(3/1 + 4/4) / 2 = 2.0$（忽略了第 2 段持续更久）。

**单阶段成本与量纲对齐**：在决策区间 $I_n = [t_n, t_{n+1})$ 内，单阶段系统综合成本 $c_n$ 将等待流数 $W(\tau)$、中断流数 $O(\tau)$ 与在服流归一化传输时延 $\mathrm{Lat}_f(\tau)/\mathrm{Lat}_{\rm ref}$ 按物理时间积分，再叠加本轮触发的主动切换次数 $N_n^{\rm sw}$ 与新启动 PAT 边数 $N_n^{\rm start}$ 的固定动作开销：

$$
c_n = \int_{I_n} \Big[ w_w W(\tau) + w_o O(\tau) + w_d \sum_{f \in \mathcal{F}^{\rm srv}(\tau)} \frac{\mathrm{Lat}_f(\tau)}{\mathrm{Lat}_{\rm ref}} \Big] \mathrm{d}\tau + w_s N_n^{\rm sw} + w_p N_n^{\rm start}.
$$

其中 $w_w, w_o, w_d, w_s, w_p$ 为对应权重。量纲上，$c_n$ 与价值函数以**加权成本单位**计，$\Delta t_n$ 以**秒**计，长期平均成本率 $J_c$ 以**加权成本单位/秒**计，因此 $J_c \Delta t_n$ 与 $c_n$ 量纲一致、可直接相减。当稳态成本率为正时，累计总成本随时间单调增长，此时用“平均成本率 $J_c$”刻画长期运行基准，用“差分价值”刻画当前状态相对该基准带来的后续净影响。

---

## 三、本课题中的三套 Bellman 方程

### 1. 平均成本最优方程与主动切换

#### （1）从平均成本率到差分价值

在无限物理时间演化下，系统的长期优化目标是最小化单位物理时间的期望平均成本率 $J_c(\pi)$：

$$
J_c(\pi) = \limsup_{N \to \infty} \frac{1}{\mathbb{E}_\pi[t_N - t_0]}\, \mathbb{E}_\pi\!\left[\sum_{n=0}^{N-1} c_n\right], \qquad \min_\pi J_c(\pi).
$$

设固定策略 $\pi$ 诱导的决策时刻状态链存在平稳分布 $d^\pi$，单步成本与持时的平稳期望均有限，且平均决策持时 $m_\pi = \mathbb{E}_{d^\pi, \pi}[\overline{\Delta t}(S, A)] > 0$。在遍历条件下，上述平均成本率可写为稳态单步期望之比：

$$
J_c(\pi) = \frac{\mathbb{E}_{d^\pi, \pi}[\bar{c}(S, A)]}{\mathbb{E}_{d^\pi, \pi}[\overline{\Delta t}(S, A)]}, \qquad
\bar{c}(s, A) = \mathbb{E}[c_n \mid s, A], \quad
\overline{\Delta t}(s, A) = \mathbb{E}[\Delta t_n \mid s, A].
$$

将分母移至等式左侧，可知平稳分布下每个决策区间的**期望超额成本**为零：

$$
\mathbb{E}[c_n - J_c(\pi)\Delta t_n] = 0.
$$

> **直观例子**：若系统稳态基准为 $2$ 成本单位/秒，一段持续 $3$ 秒的区间实际花费 $8$ 单位，则该段比稳态基准多花了 $8 - 2 \times 3 = 2$ 单位。持时越长，区间内允许扣除的基准成本额度也越高。

记 $h_c^\pi(s)$ 为固定策略 $\pi$ 的**差分成本价值（Differential Cost / Differential Value）**，它刻画**从状态 $s$ 出发，在扣除稳态平均基准成本 $J_c(\pi)\Delta t_n$ 后，系统预计还会多承担（或少承担）的长期相对成本**。在遍历且可积条件下（当嵌入式状态链依分布收敛至平稳分布 $d^\pi$ 并取零点归一化 $\mathbb{E}_{d^\pi}[h_c^\pi] = 0$ 时），$h_c^\pi(s)$ 可直接定义为从 $s$ 出发的长期期望累计超额成本：

$$
h_c^\pi(s) = \lim_{N \to \infty} \mathbb{E}_\pi\!\left[ \sum_{n=0}^{N-1} \big(c_n - J_c(\pi)\Delta t_n\big) \,\middle|\, S_0 = s \right].
$$

更一般地（无需依赖逐点极限收敛，在任意满足可积求解的平稳链上），$h_c^\pi(s)$ 由以下**一步差分 Bellman 方程（Poisson 方程）**定义（在相差一个全局常数的意义下）：

$$
h_c^\pi(s) = \mathbb{E}_\pi\!\left[ c_0 - J_c(\pi)\Delta t_0 + h_c^\pi(S_1) \,\middle|\, S_0 = s \right]
= \mathbb{E}_{A \sim \pi(\cdot \mid s)}\!\left[ \bar{c}(s, A) - J_c(\pi)\overline{\Delta t}(s, A) + \mathbb{E}[h_c^\pi(S') \mid s, A] \right].
$$

> **为什么称为“差分”成本？**
> 一方面，每一步都先减去了稳态基准 $J_c(\pi)\Delta t_n$，只保留相对稳态水准的“差额”；另一方面，将 $h_c^\pi$ 整体加上任意常数 $C$ 时上述一步方程左右两边同时增加 $C$ 仍然成立，真正唯一并决定决策的只是不同状态之间的**差值** $h_c^\pi(s_1) - h_c^\pi(s_2)$（若需固定具体数值，可附加零点条件如 $\mathbb{E}_{d^\pi}[h_c^\pi] = 0$）。

对上述一步方程反复递推 $N$ 次，可得任意有限步的恒等式：

$$
h_c^\pi(s) - \mathbb{E}_\pi[h_c^\pi(S_N) \mid S_0 = s] = \mathbb{E}_\pi\!\left[ \sum_{n=0}^{N-1} \big(c_n - J_c(\pi)\Delta t_n\big) \,\middle|\, S_0 = s \right].
$$

等式右端表示从初始状态 $s$ 出发、经历 $N$ 个事件区间所累积的期望超额成本；当末端期望 $\mathbb{E}_\pi[h_c^\pi(S_N) \mid S_0 = s]$ 在 $N \to \infty$ 时收敛至 $\mathbb{E}_{d^\pi}[h_c^\pi] = 0$ 时，上式就退化为开头给出的长期累计超额成本定义。

#### （2）从策略评价到理论最优

在平均成本最优性方程存在适当解、且最小值可由可行策略达到的条件下，最优长期平均成本率 $J_c^\star = \min_\pi J_c(\pi)$ 与最优差分价值函数 $V_c^\star(s)$ 满足连续时间 SMDP 平均成本 Bellman 最优性方程：

$$
V_c^\star(s) = \min_{A \in \mathcal{A}(s)} Q_c^\star(s, A), \qquad
Q_c^\star(s, A) = \bar{c}(s, A) - J_c^\star \overline{\Delta t}(s, A) + \mathbb{E}[V_c^\star(S') \mid s, A].
$$

其中 $Q_c^\star(s, A)$ 表示第一轮执行联合分配 $A$、此后按最优策略运行时的差分成本。各项含义如下：
* **$\mathcal{A}(s)$**：状态 $s$ 下经逐流动作序列译码可得的可行联合分配集合，受终端异向互斥、路径可见性及其他流的占用约束；
* **$\bar{c}(s, A) - J_c^\star \overline{\Delta t}(s, A)$**：本阶段的期望超额成本（扣除该持时对应的稳态基准成本）；
* **$\mathbb{E}[V_c^\star(S') \mid s, A]$**：当前分配延续到区间结束后的影响。例如提前发起 PAT，到下一次决策时可能刚好建链完成，也可能虽未完成但缩短了剩余建链耗时；同时，终端占用可能延续到下一轮并影响后续业务流。

> [!IMPORTANT]
> **理论参照的适用边界**
> 上述最优性方程在同一执行协议下提供全状态最优理论参照，其严格成立依赖系统稳态、成本可积及对应的最优性条件。仅凭“业务未超过名义容量”不足以保证这些条件；若过载导致积压成本发散，则需改用有限时域累积成本率 $J_{c, T_{\rm obs}}$ 评估性能。

#### （3）主动切换准则的推导

在同一状态 $s$ 下，比较两个**可行的全网联合分配**：$A^{\rm keep}$ 表示考察流维持旧路，$A^{\rm sw}$ 表示该流启动提前切换（其余流的成本与资源连锁反应也包含在各自的全网分配中）。按如下方向定义三个增量（成本与持时取 `sw - keep`，未来价值改善取 `keep - sw`）：

$$
\begin{aligned}
\Delta c &= \bar{c}(s, A^{\rm sw}) - \bar{c}(s, A^{\rm keep}), \\
\Delta t_{\rm sw} &= \overline{\Delta t}(s, A^{\rm sw}) - \overline{\Delta t}(s, A^{\rm keep}), \\
\Delta V &= \mathbb{E}[V_c^\star(S') \mid s, A^{\rm keep}] - \mathbb{E}[V_c^\star(S') \mid s, A^{\rm sw}].
\end{aligned}
$$

将差值代入 $Q_c^\star(s, A^{\rm sw}) - Q_c^\star(s, A^{\rm keep}) = \Delta c - J_c^\star \Delta t_{\rm sw} - \Delta V$，立即得到**主动切换的充要判据**：

$$
A^{\rm sw} \text{ 严格优于 } A^{\rm keep}
\quad\Longleftrightarrow\quad
\Delta c - J_c^\star \Delta t_{\rm sw} < \Delta V.
$$

* **判据直觉**：左边 $\Delta c - J_c^\star \Delta t_{\rm sw}$ 是切换多付出的**本阶段净超额成本**，右边 $\Delta V$ 是切换换来的**下一状态差分成本降幅**。当两种分配期望持时相同（$\Delta t_{\rm sw} = 0$）时，准则退化为 $\Delta c < \Delta V$；两边相等时两者无差异。若当前还存在其他可行联合分配，需一并纳入 $\min_{A \in \mathcal{A}(s)} Q_c^\star(s, A)$ 中比较。

**教学演算示例**：设旧路即将失效，若提前为流 $f$ 建替代链路，会占用另一条流想用的终端。取稳态基准 $J_c^\star = 2$ 成本单位/秒，假设两分配的期望值如下：

| 联合分配 | 本区间期望成本 $\bar{c}$ | 期望持时 $\overline{\Delta t}$（秒） | 下一状态期望差分成本 | $Q_c^\star = \bar{c} - J_c^\star\overline{\Delta t} + \mathbb{E}[V_c^\star(S')]$ |
|---|---:|---:|---:|---:|
| 保持旧路 ($A^{\rm keep}$) | 3 | 1 | 7 | $3 - 2\times 1 + 7 = \mathbf{8}$ |
| 提前切换 ($A^{\rm sw}$) | 7 | 2 | 3 | $7 - 2\times 2 + 3 = \mathbf{6}$ |

* **判据验证**：切换在本区间看似多花了 $\Delta c = 4$ 单位，但其中 $2$ 单位对应“多经历了 $\Delta t_{\rm sw} = 1$ 秒的稳态基准成本”。扣除基准后，本阶段净超额成本仅增加 $4 - 2\times 1 = 2$，而未来差分成本下降了 $\Delta V = 7 - 3 = 4$（$2 < 4$），故提前切换更优；反之，若未来改善仅有 $1$，则保持旧路更优。
* **从理论到在线计算**：由于 $\Delta V$ 取决于全网未来的随机转移与后续策略，上述不等式给出的是两个全网分配的理论价值判据。若要将其转化为“旧路还剩几秒就触发切换”的在线规则，仍需借助显式近似模型或学习得到的价值/策略估计。

---

### 2. 连续时间折扣、TD 残差与 GAE

#### （1）区间内折扣与跨区间折扣

在连续时间折扣准则下，引入物理时间折扣率 $\beta > 0$（单位：$\mathrm{s}^{-1}$）。从决策时刻 $t_n$ 出发，区间内距 $t_n$ 经过 $u$ 秒的成本按 $e^{-\beta u}$ 连续衰减；区间结束后的所有未来价值从 $t_{n+1}$ 起算，折回 $t_n$ 时整体乘以跨区间折扣因子 $\gamma_n = e^{-\beta \Delta t_n}$。

记瞬时连续成本率为 $g_c(\tau) = w_w W(\tau) + w_o O(\tau) + w_d \sum_{f\in\mathcal{F}^{\rm srv}(\tau)} \frac{\mathrm{Lat}_f(\tau)}{\mathrm{Lat}_{\rm ref}}$，离散计费事件集合 $\mathcal{E}_n$ 中第 $j$ 个事件在时刻 $\tau_j$ 发生、即时成本为 $\kappa_j$，则单阶段连续折扣奖励 $R_n^\beta$ 与从初始状态分布 $\nu$ 出发的总期望折扣回报 $G_\beta(\pi; \nu)$ 定义为：

$$
R_n^\beta = -\int_0^{\Delta t_n} e^{-\beta u} g_c(t_n + u)\,\mathrm{d}u - \sum_{j \in \mathcal{E}_n} e^{-\beta(\tau_j - t_n)} \kappa_j, \qquad
G_\beta(\pi; \nu) = \mathbb{E}_{S_0 \sim \nu,\, \pi}\!\left[\sum_{n \ge 0} e^{-\beta(t_n - t_0)} R_n^\beta\right].
$$

* **逐项拆解**：
  * **负号转换方向**：强化学习默认**最大化奖励**，而网络指标 $g_c$ 与 $\kappa_j$ 均为正**成本**，取负号即把“最小化成本”等价转化为“最大化奖励”。
  * **区间内折现（$R_n^\beta$）**：第一项将区间 $[t_n, t_{n+1})$ 内经过 $u$ 秒时承受的瞬时成本率 $g_c(t_n+u)$ 按 $e^{-\beta u}$ 连续折现回该段起点 $t_n$；第二项将区间内离散计费事件 $\mathcal{E}_n$ 的一次性成本 $\kappa_j$ 按 $e^{-\beta(\tau_j - t_n)}$ 折现回 $t_n$（主线基准实验中不计硬件固定开销，该项为 $0$）。
  * **跨区间折现（$G_\beta$）**：$R_n^\beta$ 仅折算到了第 $n$ 段的起点 $t_n$；为评估从最初始时刻 $t_0$ 出发的总期望回报，$G_\beta(\pi;\nu)$ 再将各段的 $R_n^\beta$ 乘以 $e^{-\beta(t_n - t_0)}$ 统一折现回 $t_0$，并对初始分布 $\nu$、策略动作与环境随机性取期望。
* **为什么能做到步频不变？** 利用指数函数的可乘性 $e^{-\beta(t_n - t_0)} e^{-\beta u} = e^{-\beta(t_n + u - t_0)}$，$G_\beta$ 中的连续成本求和可直接合并为整条时间轴上的连续折现积分：
  $$
  \sum_{n \ge 0} e^{-\beta(t_n - t_0)} \int_0^{\Delta t_n} e^{-\beta u} g_c(t_n + u)\,\mathrm{d}u
  = \int_{t_0}^{\infty} e^{-\beta(\tau - t_0)} g_c(\tau)\,\mathrm{d}\tau.
  $$
  无论中途插入多少个不改变动作的纯观测点（把时间轴切分得更细），只要物理轨迹 $g_c(\tau)$ 不变，总折扣回报就严格保持一致，不会像固定步折扣 $\gamma^n$ 那样因事件密集而过度衰减。

由回报递推关系 $G_n^\beta = R_n^\beta + \gamma_n G_{n+1}^\beta$，可得连续时间折扣 Bellman 期望方程：

$$
V_\beta^\pi(s) = \mathbb{E}_\pi\!\left[ R_n^\beta + \gamma_n V_\beta^\pi(S_{n+1}) \,\middle|\, S_n = s \right].
$$

使用该方程时需注意三点细节：
1. **$\gamma_n$ 与 $S_{n+1}$ 存在相关性**：例如较早触发下一轮的事件可能恰好是“新流到达”，此时 $\Delta t_n$ 较短且 $S_{n+1}$ 恰好增加了一条待服务流。因此求期望时必须对乘积 $\gamma_n V_\beta^\pi(S_{n+1})$ 联合计算，不能拆成两个期望相乘。
2. **步频不变性的前提**：在固定物理轨迹上插入纯观测点（不改变动作与轨迹），指数折扣的可乘性保证总折扣回报 $G_\beta(\pi; \nu)$ 严格不变；但若新增的决策机会改变了实际动作或物理轨迹，总回报随之改变。
3. **$\beta \to 0$ 极限的边界**：在有限单区间内，当 $\beta \to 0$ 时确有 $R_n^\beta \to -c_n$；但单区间收敛本身并不足以推出“无限时域折扣目标”与“平均成本目标”全局等价。

#### （2）TD 残差 $\delta_n^\beta$ 是什么？

利用旧参数 Critic $V_{\varphi_{\rm old}}^\beta$，对一条已采样的转移 $(S_n, R_n^\beta, \Delta t_n, S_{n+1})$ 计算一次 Bellman 价值备份，再减去旧 Critic 对当前状态的预测，即得连续时间 TD 残差：

$$
\delta_n^\beta = \underbrace{R_n^\beta + \gamma_n V_{\varphi_{\rm old}}^\beta(S_{n+1})}_{\text{本次采样给出的价值备份}} - V_{\varphi_{\rm old}}^\beta(S_n).
$$

> **数值示例**：设 $R_n^\beta = -3$、$\gamma_n = 0.9$，下一状态估值 $V_{\varphi_{\rm old}}^\beta(S_{n+1}) = -4$，当前估值 $V_{\varphi_{\rm old}}^\beta(S_n) = -8$。则采样备份为 $-3 + 0.9\times(-4) = -6.6$，TD 残差为 $\delta_n^\beta = -6.6 - (-8) = +1.4$。在负成本奖励体系下，$-6.6$ 比原预期 $-8$ 损失更小，因此残差为正。

单次 TD 残差的正负往往同时混合了三类信号：**所选动作的好坏**、**环境随机性**以及 **Critic 自身的估值误差**。当 Critic 完全等于真实价值 $V_\beta^\pi$ 时：
* 给定状态 $S_n$，对策略动作与环境随机性取平均后，TD 残差期望为零；
* 进一步固定当前动作后，TD 残差的条件期望就是该动作相对于策略平均表现的**真实优势**。

#### （3）用 GAE 传回较晚出现的结果与 MAPPO 更新

主动多流路由往往存在**跨事件步的信用延迟**：例如提前建链的终端占用代价在当前区间即刻发生，而避免链路中断的收益则要隔几个事件后才兑现。若一段训练 rollout 从 $n_0$ 开始、包含 $N_{\rm roll}$ 个转移（末状态索引为 $M = n_0 + N_{\rm roll}$），连续时间 GAE 通过对后续各步 TD 残差按“物理时间折扣 × $\lambda_{\rm GAE}$ 衰减”加权求和，将远期结果传回当前优势估计：

$$
\widehat{A}_n^\beta = \sum_{j=0}^{M-1-n} (\lambda_{\rm GAE})^j e^{-\beta(t_{n+j}-t_n)} \delta_{n+j}^\beta
= \delta_n^\beta + \lambda_{\rm GAE}\gamma_n \delta_{n+1}^\beta + \lambda_{\rm GAE}^2 \gamma_n \gamma_{n+1} \delta_{n+2}^\beta + \cdots
$$

工程实现时，只需从边界 $\widehat{A}_M^\beta = 0$ 出发，按如下递推式由后往前计算：

$$
\widehat{A}_n^\beta = \delta_n^\beta + \lambda_{\rm GAE}\gamma_n \widehat{A}_{n+1}^\beta, \qquad n = M-1, \dots, n_0.
$$

* **片段边界与 Bootstrap**：边界处的 $\widehat{A}_M^\beta = 0$ 仅表示片段之后没有已采集的 TD 残差。只要全网仍在运行，最后一步的 $\delta_{M-1}^\beta$ 依然包含 $\gamma_{M-1} V_{\varphi_{\rm old}}^\beta(S_M)$，即用旧 Critic 估值补上片段之后的预期回报（**bootstrap**）；只有系统真实终止时才将后续价值置零——**单条流传输完成只是全网状态转移，不是系统终止**。
* **$\lambda_{\rm GAE}$ 的调节作用**：$\lambda_{\rm GAE} = 0$ 时退化为单步 TD 残差 $\delta_n^\beta$；$\lambda_{\rm GAE} = 1$ 时中间各项价值彼此抵消，等价于“带末端 bootstrap 的多步折扣回报”减去当前状态估值 $V_{\varphi_{\rm old}}^\beta(S_n)$。
* **观测点对 GAE 的影响**：上式中 $\gamma_n = e^{-\beta\Delta t_n}$ 按物理秒衰减，但 $\lambda_{\rm GAE}$ 每经过一个事件乘一次。因此，插入纯观测点虽能严格保持总折扣回报 $G_\beta(\pi; \nu)$ 不变，却会改变 $\lambda_{\rm GAE} < 1$ 时的 GAE 衰减权重。

**Actor 与 Critic 的 MAPPO 更新**：同一轮内的 $K_n$ 条流处于同一物理时刻 $t_n$（步间物理时间为零），因此共享同一个团队优势 $\widehat{A}_n^\beta$。Actor 采用逐流概率比 $\rho_{n,k}(\vartheta)$ 进行裁剪代理更新，Critic 则拟合加上团队优势后的价值目标 $\widehat{V}_n$（其中 $\langle \cdot \rangle_{\rm old}$ 表示对旧策略采集的事件取经验平均，$\epsilon$ 为裁剪阈值）：

$$
\rho_{n,k}(\vartheta) = \frac{\pi_\vartheta(u_{n,k} \mid o_{n,k})}{\pi_{\vartheta_{\rm old}}(u_{n,k} \mid o_{n,k})}, \qquad
L_{\rm actor}(\vartheta) = \left\langle \sum_{k=1}^{K_n} \min\!\left\{ \rho_{n,k}(\vartheta)\widehat{A}_n^\beta,\; \operatorname{clip}\big(\rho_{n,k}(\vartheta), 1-\epsilon, 1+\epsilon\big)\widehat{A}_n^\beta \right\} \right\rangle_{\rm old},
$$

$$
L_{\rm critic}(\varphi) = \left\langle \big(V_\varphi^\beta(S_n) - \widehat{V}_n\big)^2 \right\rangle_{\rm old}, \qquad
\widehat{V}_n = V_{\varphi_{\rm old}}^\beta(S_n) + \widehat{A}_n^\beta.
$$

需注意，共享团队优势反映的是联合分配的整体表现，单条流的边际贡献需另作估计。

---

### 3. 固定策略的平均奖励方程（E6 对照）

E6 对照实验采用单位物理时间的平均奖励率作为优化目标。沿用负成本奖励 $R_n = -c_n$，有 $J_R = J_R(\pi) = -J_c(\pi)$，于是每次转移的**中心化奖励**为：

$$
R_n - J_R \Delta t_n = -c_n + J_c(\pi)\Delta t_n.
$$

> **与平均成本分支的对偶性**：若当前策略平均每秒花费 $2$ 成本单位（$J_R = -2$），一轮持续 $3$ 秒且实际花费 $8$ 单位，中心化奖励为 $-8 - (-2)\times 3 = -2$（比平均水准多花 $2$ 单位）；若只花费 $5$ 单位，中心化奖励为 $+1$。这与平均成本分支中的“持时基准扣除”是完全对称的同一操作，仅奖励与成本方向相反。

在随机排列在线执行协议下，先从活跃流集合 $\mathcal{F}(s)$ 中均匀抽取排列 $\sigma \sim \mathrm{Unif}(\mathfrak{S}(\mathcal{F}(s)))$，再由策略 $\pi$ 按该排列依次采样动作序列 $u$，最后确定性译码为环境实际执行的联合分配 $A = \mathcal{D}(s, u)$。固定策略 $\pi$ 的平均奖励差分价值函数 $V_R^\pi(s)$ 满足：

$$
V_R^\pi(s) = \mathbb{E}_{\sigma \sim \mathrm{Unif}(\mathfrak{S}(\mathcal{F}(s))),\, u \sim \pi(\cdot \mid s, \sigma)}\!\left[ -\bar{c}(s, A) - J_R \overline{\Delta t}(s, A) + \mathbb{E}[V_R^\pi(S') \mid s, A] \right], \qquad A = \mathcal{D}(s, u).
$$

* **与平均成本最优方程的核心区别**：上式的外层期望包含排列抽样 $\sigma$ 与策略随机采样 $u$，内层期望源于环境转移随机性，**用于评价固定策略 $\pi$**；而前文的 $V_c^\star(s) = \min_{A \in \mathcal{A}(s)} Q_c^\star(s, A)$ 则是在可行分配集中取最小值，以最优成本率 $J_c^\star$ 为基准。
* **零点固定与唯一性**：将 $V_R^\pi(s)$ 整体加上同一常数，等号两边同步平移。为此，采用平稳分布归一化条件 $\mathbb{E}_{d^\pi}[V_R^\pi] = 0$ 来固定零点（其中 $d^\pi$ 按**决策时刻**统计状态分布）。在有限不可约状态链等仅存在一个常数自由度的情形下，归一化后的差分价值唯一。

将上式右端方括号内的单步备份减去 $V_R^\pi(s)$，即得平均奖励分支的优势函数 $A_R^\pi(s, A)$，并可由单条采样转移构造平均奖励 TD 残差 $\delta_n^R$；对应的策略梯度则按物理时间平均持时 $m_{\pi_\vartheta}$ 做尺度归一化：

$$
A_R^\pi(s, A) = -\bar{c}(s, A) - J_R \overline{\Delta t}(s, A) + \mathbb{E}[V_R^\pi(S') \mid s, A] - V_R^\pi(s),
$$

$$
\delta_n^R = -c_n - \widehat{J}_R \Delta t_n + \widehat{V}_R(S_{n+1}) - \widehat{V}_R(S_n),
$$

$$
\nabla_\vartheta J_R(\pi_\vartheta) = m_{\pi_\vartheta}^{-1}\, \mathbb{E}_{S \sim d^{\pi_\vartheta},\, \sigma \sim \mathrm{Unif}(\mathfrak{S}(\mathcal{F}(S))),\, u \sim \pi_\vartheta(\cdot \mid S, \sigma)} \!\left[ A_R^{\pi_\vartheta}\big(S, \mathcal{D}(S, u)\big) \sum_{k=1}^{K(u)} \nabla_\vartheta \log \pi_\vartheta(u_k \mid o_k) \right].
$$

实际估计与更新时需注意三点：
* **平均奖励率估计**：$\widehat{J}_R$ 估计的是单位**物理时间**的平均奖励率，在固定策略的足够长样本轨迹上可用 $\sum_n (-c_n) / \sum_n \Delta t_n$ 估计；
* **时间尺度换算**：梯度公式中的因子 $m_{\pi_\vartheta}^{-1}$ 将基于决策时刻平稳分布 $d^{\pi_\vartheta}$ 的期望换算回物理时间尺度；
* **序列对数概率**：由于均匀排列抽样与策略参数无关，策略序列的对数概率等于各流生成步对数概率之和 $\sum_{k=1}^{K(u)} \log \pi_\vartheta(u_k \mid o_k)$，其中 $K(u)$ 为本轮参与流数，$o_k$ 为第 $k$ 条流行动前的局部观测。

---

## 四、四类方程全景对比

| 方程形式             | 当前区间的贡献                                         | 下一状态的贡献                                             | 核心回答的问题                          |
| :--------------- | :---------------------------------------------- | :-------------------------------------------------- | :------------------------------- |
| **标准离散 Bellman** | 单步期望奖励 $r(s,a)$                                 | 固定折扣 $\gamma$ 乘下一状态价值                               | 固定离散策略有多好，或哪个离散动作最优？             |
| **平均成本最优与主动切换**  | 净超额成本 $\bar{c} - J_c^\star \overline{\Delta t}$ | 下一状态的最优期望差分成本 $\mathbb{E}[V_c^\star(S') \mid s, A]$ | 计入持时差异与未来资源影响，哪个联合分配更优？          |
| **连续时间折扣 TD**    | 区间内按秒折扣的累计奖励 $R_n^\beta$                        | 随持时衰减的 $e^{-\beta\Delta t_n}$ 乘下一状态 Critic 估值       | 本次实际采样转移的备份价值与旧 Critic 预测相差多少？   |
| **平均奖励策略评价**     | 中心化负成本 $-\bar{c} - J_R \overline{\Delta t}$     | 下一状态的策略期望差分奖励 $\mathbb{E}[V_R^\pi(S') \mid s, A]$   | 按当前随机排列与 Actor 运行，各状态相对稳态水准表现如何？ |

---

## 延伸阅读

* **SMDP 连续时间折扣与 TD 学习**：[Bradtke 与 Duff](https://proceedings.neurips.cc/paper_files/paper/1994/file/07871915a8107172b3b5dc15a6574ad3-Paper.pdf)
* **按时间计算的平均奖励 SMDP**：[Das 等](https://pubsonline.informs.org/doi/10.1287/mnsc.45.4.560)
* **GAE 的原始定义**：[Schulman 等](https://arxiv.org/abs/1506.02438)
