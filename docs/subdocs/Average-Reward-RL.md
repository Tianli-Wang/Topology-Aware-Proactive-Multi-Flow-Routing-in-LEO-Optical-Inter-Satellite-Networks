# 连续时间平均奖励强化学习与 SMDP 差分策略梯度（E6 对照）

本文拆解论文 [v12 大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 第 III-C、III-D 与 V-D 节中的**连续时间平均奖励强化学习**分支（E6 对照实验）：解释它与主线**连续物理时间折扣目标**的本质区别、**差分价值函数零点锚定**的原因，以及**SMDP 平均奖励策略梯度定理（式(40)）**中时间尺度换算因子 $m_{\pi_\vartheta}^{-1}$ 与逐流对数概率求和的推导直觉。

> [!NOTE]
> **一句话理解平均奖励对照（E6）**
> 当低轨卫星网络持续稳定运行时，真正关心的是“**每秒钟平均少损失多少成本**”（式(20)的 $J_c(\pi)$），而不是把几百秒后的未来打折缩水。E6 分支直接沿着这个长期平均奖励率的真实梯度做优化，用来检验主线折扣 PPO（$\beta = 0.01\ \mathrm{s}^{-1}$）在非均匀事件步频下是否会产生目标偏差。

---

## 一、平均奖励目标 $J_R(\pi)$ vs 连续折扣目标 $G_\beta(\pi;\nu)$

在无限时域的连续运行网络中，单阶段成本 $c_n > 0$ 会随时间不断累加（总成本发散至 $+\infty$）。为衡量长期表现，大纲引入两套数学目标：

1. **长期平均成本/奖励率准则（式(20) / 式(39)）**：
   直接优化单位物理时间的稳态平均收益（取负成本口径 $R_n = -c_n$）：
   $$
   J_R(\pi) = -J_c(\pi) = \liminf_{N \to \infty} \frac{\mathbb E_\pi\big[\sum_{n=0}^{N-1} R_n\big]}{\mathbb E_\pi[t_N - t_0]}.
   $$
   * **稳态遍历前提（第 III-C 节）**：只有在系统平均到达负载未超出拓扑实际服务容量上限（平均积压有界、嵌入马尔可夫链存在平稳分布 $d^\pi$ 与有限正平均决策持时 $m_\pi > 0$）时，长期稳态平均率才有良定义；一旦过载发散，测试统一改用有限观测窗口 $T_{\rm obs}$ 内的截断平均成本率 $J_{c,T_{\rm obs}}$。

2. **连续物理时间指数折扣准则（式(33)）**：
   主线训练采用连续折扣率 $\beta > 0$（默认 $\beta = 0.01\ \mathrm{s}^{-1}$，对应有效时间视野约 $1/\beta = 100\text{ s}$），用 $e^{-\beta u}$ 与 $e^{-\beta \Delta t_n}$ 对未来成本做指数衰减。
   * 当 $\beta \to 0^+$ 时，折扣目标下的最优策略理论上趋近于平均奖励最优策略（Blackwell 最优性）；
   * 但在实际训练中，$\beta$ 过小会导致价值函数方差剧增、Critic 难以收敛；$\beta$ 过大又会短视，忽略数百秒尺度的慢速稳态拥塞。

---

## 二、差分价值函数 $V_R^\pi(s)$ 与为什么必须“固定零点”？（式(39)）

在平均奖励框架下，动作序列 $u$ 经确定性译码得到联合分配 $A = \mathcal D(s, u)$，固定策略 $\pi$ 的**差分价值函数（Differential Value Function）**满足（大纲式(39)）：

$$
V_R^\pi(s) = \mathbb E_{\sigma \sim \mathrm{Unif}(\mathfrak S(\mathcal F(s))),\, u \sim \pi(\cdot \mid s, \sigma)}\!\left[
-\bar c(s, A) - J_R \overline{\Delta t}(s, A) + \mathbb E[V_R^\pi(S') \mid s, A]
\right],
\qquad A = \mathcal D(s, u).
$$

### 为什么需要附加条件 $\mathbb E_{d^\pi}[V_R^\pi] = 0$？

观察式(39)的代数结构：如果 $V_R^\pi(s)$ 是方程的一个解，那么对**任意常数 $C \in \mathbb R$**，把所有状态的价值同时平移 $V_R^\pi(s) + C$：
* 等式左边增加了 $+C$；
* 等式右边的延续项 $\mathbb E[V_R^\pi(S') + C \mid s, A] = \mathbb E[V_R^\pi(S') \mid s, A] + C$ 也恰好增加了 $+C$！

两边 $+C$ 完全抵消，导致解只唯一到“相差一个任意加性常数”。为此必须施加零点锚定约束 $\mathbb E_{d^\pi}[V_R^\pi] = 0$（在平均奖励强化学习算法 [14] 中，通常通过将估计值中心化来实现，使得 $V_R^\pi(s)$ 严格代表“从状态 $s$ 出发相对稳态平均水平的净超额/亏欠累计收益”）。

将方括号内的单步差分 Bellman 备份减去当前估值 $V_R^\pi(s)$，即得**差分优势函数**：

$$
A_R^\pi(s, A) = -\bar c(s, A) - J_R \overline{\Delta t}(s, A) + \mathbb E[V_R^\pi(S') \mid s, A] - V_R^\pi(s).
$$

---

## 三、SMDP 平均奖励策略梯度定理（式(40)）深度剖析

大纲式(40)给出长期平均奖励率 $J_R(\pi_\vartheta)$ 对共享策略参数 $\vartheta$ 的精确梯度：

$$
\nabla_\vartheta J_R(\pi_\vartheta) =
m_{\pi_\vartheta}^{-1}
\,\mathbb E_{S \sim d^{\pi_\vartheta},\,\sigma \sim \mathrm{Unif}(\mathfrak S(\mathcal F(S))),\, u \sim \pi_\vartheta(\cdot \mid S, \sigma)}
\left[A_R^{\pi_\vartheta}\big(S, \mathcal D(S, u)\big)
\sum_{k=1}^{K(u)} \nabla_\vartheta \log \pi_\vartheta(u_k \mid o_k)\right].
$$

这条公式中有两个最容易产生疑惑的设计点：

### 1. 为什么梯度最前面要乘以平均决策持时的倒数 $m_{\pi_\vartheta}^{-1}$？

根据更新-报酬定理（Renewal-Reward Theorem），在平稳分布 $d^\pi$ 下，单位物理时间的长期平均奖励率等于“单步期望奖励”除以“单步期望物理持时”：

$$
J_R(\pi_\vartheta) = \frac{\mathbb E_{d^{\pi_\vartheta}, \pi_\vartheta}[-\bar c(S, A)]}{\mathbb E_{d^{\pi_\vartheta}, \pi_\vartheta}[\overline{\Delta t}(S, A)]} = \frac{\mathbb E_{d^{\pi_\vartheta}, \pi_\vartheta}[-\bar c(S, A)]}{m_{\pi_\vartheta}}.
$$

如果在不改变物理轨迹的情况下频繁触发空检查点，分母 $m_{\pi_\vartheta}$ 会变小，单步收益也等比例变小；乘以 $m_{\pi_\vartheta}^{-1}$ 正是将“按离散事件步计算的梯度”重新归一化到**每物理秒**的时间尺度上。同时注意：因为动作会改变步长 $\overline{\Delta t}(S, A)$，传统对数导数商法则求导后产生的 $-J_R \overline{\Delta t}(S, A)$ 修正项，已经被完整吸收进优势函数 $A_R^{\pi_\vartheta}(S, A)$ 中！

### 2. 为什么环境只受联合分配 $A = \mathcal D(S, u)$ 影响，梯度却必须对每条流的 $\nabla_\vartheta \log \pi_\vartheta(u_k \mid o_k)$ 求和？

尽管物理仿真器只看译码后的最终联合分配 $A$，但在给定快照 $S$ 与随机排列 $\sigma$ 时，产生动作序列 $u = (u_1, \dots, u_{K(u)})$ 的真实采样对数概率满足链式分解（大纲式(28)）：

$$
\log \pi_\vartheta(u \mid S, \sigma) = \sum_{k=1}^{K(u)} \log \pi_\vartheta(u_k \mid o_k),
$$

而均匀抽样排列的概率 $1/K!$ 与策略参数 $\vartheta$ 无关（$\nabla_\vartheta \log(1/K!) = 0$）。根据得分函数梯度恒等式 $\nabla_\vartheta \pi_\vartheta(u \mid S, \sigma) = \pi_\vartheta(u \mid S, \sigma) \nabla_\vartheta \log \pi_\vartheta(u \mid S, \sigma)$，即便两条不同的生成顺序偶合译码出相同的物理分配，策略梯度依然必须对实际采样时经历的每一步对数概率梯度 $\sum_{k=1}^{K(u)} \nabla_\vartheta \log \pi_\vartheta(u_k \mid o_k)$ 求和，才能得到无偏估计。

---

## 四、主线连续折扣 PPO 与 E6 平均奖励分支的工程对照

| 对比维度 | 主线：连续物理时间折扣 PPO（第 V-A–C 节） | E6 对照：长期平均奖励差分梯度（第 V-D 节） |
| :--- | :--- | :--- |
| **核心优化目标** | 期望连续折扣回报 $G_\beta(\pi; \nu)$（默认 $\beta = 0.01\ \mathrm{s}^{-1}$） | 长期平均奖励率 $J_R(\pi)$（等价最小化 $J_c(\pi)$） |
| **价值估计基准** | 绝对连续折扣价值 $V_\varphi^\beta(S_n)$ | 相对差分价值 $V_R^\pi(s)$ + 平均率估计 $\widehat J_R$ |
| **步频时间一致性** | 由连续指数因子 $e^{-\beta \Delta t_n}$ 严格保证 | 由 $J_R \overline{\Delta t}$ 扣除与 $m_{\pi_\vartheta}^{-1}$ 尺度换算保证 |
| **非平稳/过载适应性** | 天然有界，即使到达率高于容量上限也可稳定训练 | 依赖遍历平稳分布 $d^\pi$，过载发散时理论前提不再成立 |
| **训练数值稳定性** | 更高（折扣抑制极远期噪声，$V_\varphi^\beta$ 无需零均值锚定） | 需同步追踪均值 $J_R$ 与 $m_\pi$，双时间尺度估计方差相对较高 |
| **最终评估口径** | **两者统一在有限物理观测窗口 $T_{\rm obs}$ 内报告 $J_{c,T_{\rm obs}}$、等待与中断流秒** | |
