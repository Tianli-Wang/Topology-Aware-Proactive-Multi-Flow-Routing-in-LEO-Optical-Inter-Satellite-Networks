# 马尔可夫链与连续时间半马尔可夫决策过程（CTSMDP / SMDP）知识梳理

本文结合低轨光学星间网络（LEO O-ISLs）主动多流路由的建模需求，系统对比**马尔可夫链（Markov Chain, MC）**与**连续时间半马尔可夫决策过程（Continuous-Time Semi-Markov Decision Process, CTSMDP / SMDP）**的核心概念、数学推导及工程实现要点。

---

## 一、 核心概念演进：从“纯随机演化”到“连续时间决策”

按数学约束逐步放宽的顺序，可以从以下四个递进的模型层级理清它们的本质差异：

### 1. 离散时间马尔可夫链（DTMC）
* **特征**：无控制动作；时间按等长离散步推进（$n = 0, 1, 2, \dots$，步长恒为 $\Delta t \equiv 1$）。
* **马尔可夫性（无后效性）**：下一步去哪仅依赖于当前状态，与历史轨迹无关：
  $$
  \Pr(S_{n+1} = s' \mid S_n = s, S_{n-1}, \dots, S_0) = \Pr(S_{n+1} = s' \mid S_n = s)
  $$

### 2. 连续时间马尔可夫链（CTMC）
* **特征**：无控制动作；时间轴拉成连续物理时间 $\tau \in [0, \infty)$，状态转移可在任意连续时刻发生。
* **核心限制（无记忆性）**：为了保证在**任意连续时刻 $\tau$** 都满足马尔可夫性，系统在任意状态 $s$ 的**停留时长（Sojourn Time）$T_s$ 必须严格服从指数分布** $\operatorname{Exp}(q_s)$。指数分布是连续分布中唯一具有无记忆性（Memoryless）的分布：
  $$
  \Pr(T_s > u + v \mid T_s > u) = \Pr(T_s > v)
  $$
  这意味着系统未来还要停留多久与“已经停留了多久”完全无关。一旦系统中存在非指数耗时（如固定周期心跳、已扫描 3 秒的激光捕获过程），CTMC 在任意时刻的马尔可夫性就会被打破。

### 3. 连续时间半马尔可夫过程（CTSMP）与嵌入马尔可夫链
* **特征**：无控制动作；放宽了“停留时间必须服从指数分布”的限制。
* **“半（Semi-）”的含义**：不再要求在任意时刻 $\tau$ 都满足马尔可夫性，而**只要求在发生状态跳变的离散瞬间 $t_0, t_1, t_2, \dots$ 满足马尔可夫性**。
* **任意停留时长**：两次跳变之间的物理停留时长 $\Delta t_n = t_{n+1} - t_n$ 可以服从任意概率分布（如确定性倒计时、截断分布或依赖前后状态的随机分布）。
* **嵌入马尔可夫链（Embedded Markov Chain）**：若抽干物理时间间隔，仅观察跳变瞬间的状态序列 $\{S_0, S_1, S_2, \dots\}$，它本身依然构成一个离散时间马尔可夫链，其遍历平稳分布记为 $d^\pi$。

### 4. 连续时间半马尔可夫决策过程（CTSMDP / SMDP）
* **特征**：在 CTSMP 的基础上，在每个事件/决策时刻 $t_n$ **引入控制动作 $A_n$**（在多流路由中为各流依次采样后译码得到的联合资源分配 $A_n = \mathcal D(S_n, u_n)$）以及**成本/奖励函数**。
* **联合转移核**：动作 $A_n$ 会同时影响“下一状态去哪”以及“下一次决策隔多久到来”，因此状态转移必须写成状态与持时的联合转移核：
  $$
  (S_{n+1}, \Delta t_n) \mid (S_n = s, A_n = A) \sim K(\mathrm ds', \mathrm d(\Delta t) \mid s, A)
  $$

---

## 二、 核心特性全景对照表

| 特性维度                    | DTMC           | CTMC          | 标准离散 MDP          | CTSMDP / SMDP（本文框架）                                       |
| :---------------------- | :------------- | :------------ | :---------------- | :-------------------------------------------------------- |
| **控制动作 $A_n$**          | 无              | 无             | 有                 | **有**（逐流选路、保持 $\mathsf h$、取消 $\mathsf c$）                 |
| **时间轴机制**               | 离散步 $n$        | 连续时间 $\tau$   | 离散步 $n$           | **连续物理时间 $\tau$ + 异步事件时刻 $t_n$**                          |
| **状态停留时长 $\Delta t_n$** | 恒为 1 步         | 必须服从指数分布      | 恒为 1 步            | **任意分布**（含确定性计时与随机 PAT）                                   |
| **马尔可夫性成立位置**           | 每一步 $n$        | 任意连续时刻 $\tau$ | 每一步 $n$           | **仅在决策/跳变时刻 $t_n$**（需增广时钟状态）                              |
| **状态转移描述**              | $P(s' \mid s)$ | 转移速率矩阵 $Q$    | $P(s' \mid s, A)$ | **联合转移核** $K(\mathrm ds', \mathrm d(\Delta t) \mid s, A)$ |
| **折扣 / 成本方式**           | —              | —             | 固定步折扣 $\gamma^n$  | **连续物理时间积分与指数折扣** $e^{-\beta \Delta t_n}$                 |
| **核心分析/优化目标**           | 状态分布 / 平稳分布    | 稳态概率分布        | 累计折扣回报            | 最小化平均成本率 $J_c(\pi)$ 或最大化连续折扣回报 $G_\beta$                  |

---

## 三、 为什么低轨光网络路由必须使用 CTSMDP？

### 1. 路由决策直接干预物理资源状态
网络状态不是被动演化的。一条流选择某条路径、锁定特定激光终端或提前启动“先建后拆”建链，会直接改变终端的互斥占用状态与波道槽位余量，进而决定后续随机到达的会话是直接复用、绕行还是排队等待。

### 2. 非指数时钟与“状态增广（State Augmentation）”
在事件驱动仿真中，相邻两次决策的间隔 $\Delta t_n$ 由多个竞争事件中**最早发生的那个**决定（新流到达、会话完成、PAT 结束/失败、链路几何遮挡、固定心跳 $T_{\rm chk}$）。其中绝大多数过程严重违反无记忆性：
* **确定性倒计时**：固定心跳剩余时长 $T_n^{\rm chk,rem} \in [0, T_{\rm chk}]$、星间链路剩余可见窗口 $T_e^{\rm vis}(\tau)$。
* **带记忆的随机进度**：多轮扫描 PAT 的已消耗时长 $T_e^{\rm elapsed}$ 及启动时冻结的描述符 $\mathcal D_e^0$、会话剩余待传数据量 $b_f(\tau)$。

为了让决策时刻 $t_n$ 严格恢复马尔可夫性，必须将这些时钟与进度显式封装进状态元组 $S_n$（即**状态增广**）：
$$
S_n = \big(Z_n,\ T_n^{\rm chk,rem},\ \Gamma_n^H,\ \mathcal Q_n,\ \mathcal F_n,\ \mathbf P_n^{\rm srv},\ \mathbf P_n^{\rm tar},\ \Theta_n\big)
$$

### 3. 连续成本积分与“步频不变性”数学证明
在异步事件驱动系统中，相邻决策间隔 $\Delta t_n$ 高度不均匀（例如：0.3 秒后有旧流完成，紧接着 1.5 秒后才触发下一次事件）。
* **连续物理时间成本积分**：决策区间 $I_n = [t_n, t_{n+1})$ 内的接入等待 $W(\tau)$、拓扑中断 $O(\tau)$ 与传输时延按真实物理秒积分累计：
  $$
  c_n = \int_{I_n} \Big[ w_w W(\tau) + w_o O(\tau) + w_d \sum_{f \in \mathcal F^{\rm srv}(\tau)} \frac{\mathrm{Lat}_f(\tau)}{\mathrm{Lat}_{\rm ref}} \Big] \mathrm d\tau + w_s N_n^{\rm sw} + w_p N_n^{\rm start}
  $$
* **连续指数时间折扣**：若采用固定步折扣 $\gamma^n$，事件密集的 1 秒会被过度折扣。引入连续物理时间折扣率 $\beta > 0$（单位：$\mathrm{s}^{-1}$）后，单阶段折扣奖励定义为：
  $$
  R_n^\beta = -\int_0^{\Delta t_n} e^{-\beta u} g_c(t_n + u) \,\mathrm du - \sum_{j \in \mathcal E_n} e^{-\beta(\tau_j - t_n)} \kappa_j
  $$
* **步频不变性证明**：假设在区间 $[t_n, t_{n+1})$ 内任意插入一个纯观察心跳点 $t' = t_n + \Delta t_1$（将其拆为 $\Delta t_1$ 与 $\Delta t_2$，满足 $\Delta t_1 + \Delta t_2 = \Delta t_n$，不计离散事件项），拆开后的两段折扣回报之和为：
  $$
  \begin{aligned}
  R_{\text{段1}}^\beta + e^{-\beta \Delta t_1} R_{\text{段2}}^\beta
  &= -\int_0^{\Delta t_1} e^{-\beta u} g_c(t_n+u)\,\mathrm du - e^{-\beta \Delta t_1}\int_0^{\Delta t_2} e^{-\beta v} g_c(t'+v)\,\mathrm dv \\
  &\overset{u = \Delta t_1 + v}{=} -\int_0^{\Delta t_1} e^{-\beta u} g_c(t_n+u)\,\mathrm du - \int_{\Delta t_1}^{\Delta t_n} e^{-\beta u} g_c(t_n+u)\,\mathrm du \\
  &= -\int_0^{\Delta t_n} e^{-\beta u} g_c(t_n+u)\,\mathrm du = R_n^\beta.
  \end{aligned}
  $$
  因此，**只要物理状态轨迹不变，无论怎么加密或放宽心跳检查周期 $T_{\rm chk}$，整段轨迹的累积折扣回报分毫不差**。

---

## 四、 CTSMDP 的两套 Bellman 方程与强化学习训练

### 1. 长期平均成本准则（理论分析与主动切换推导）
当系统满足稳态遍历条件时，全局最优长期平均成本率 $J_c^\star = \min_\pi J_c(\pi)$ 与最优差分价值函数（Differential Value Function）$V_c^\star(s)$ 满足连续时间平均成本 Bellman 方程：
$$
V_c^\star(s) = \min_{A \in \mathcal A(s)} \Big\{ \bar c(s, A) - J_c^\star \overline{\Delta t}(s, A) + \mathbb E\big[V_c^\star(S') \mid s, A\big] \Big\}
$$
其中，$-J_c^\star \overline{\Delta t}(s, A)$ 扣除了“在期望持时 $\overline{\Delta t}(s, A)$ 内按稳态平均成本率本应消耗的基准成本”，使不同持时的动作能够在同一尺度下比较相对稳态的净优劣。

### 2. 连续时间折扣准则（MAPPO 训练与 GAE 优势估计）
在实际深度强化学习训练中，将标准 PPO/GAE 中的常数折扣因子 $\gamma$ 替换为随真实物理间隔动态变化的 $e^{-\beta \Delta t_n}$：
* **连续时间时序差分残差（TD Error）**：
  $$
  \delta_n^\beta = R_n^\beta + e^{-\beta \Delta t_n} V_{\varphi_{\rm old}}^\beta(S_{n+1}) - V_{\varphi_{\rm old}}^\beta(S_n)
  $$
* **连续时间广义优势估计（GAE）**：
  $$
  \widehat A_n^\beta = \sum_{j=0}^{n_0+N_{\rm roll}-1-n} (\lambda_{\rm GAE})^j e^{-\beta(t_{n+j}-t_n)} \delta_{n+j}^\beta
  $$

---

## 五、 一句话总结

* **马尔可夫链（MC）**：描述“没有人为干预时，系统状态如何按固定概率规律自己演化”。
* **连续时间半马尔可夫决策过程（CTSMDP）**：描述“在连续物理时间轴上，当非均匀的物理事件触发决策时，智能体如何基于增广的时钟状态通过动作干预状态转移与停留时长，从而最小化真实物理时间累积的综合成本”。