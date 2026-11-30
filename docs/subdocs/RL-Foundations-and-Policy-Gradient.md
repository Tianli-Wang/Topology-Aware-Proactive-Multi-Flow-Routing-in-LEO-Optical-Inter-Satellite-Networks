# 强化学习零基础速通：从策略梯度到 Actor–Critic

本文面向具备通信与网络工程背景、但初次接触强化学习（Reinforcement Learning, RL）的读者，用星间路由的直观语言讲清 **策略（Policy）、回报（Return）、策略梯度（Policy Gradient）与 Actor–Critic 框架**，并串联起本课题全部 RL 与 GNN 配套笔记的阅读路线。

> [!NOTE]
> **一句话理解强化学习**
> 与有“标准答案标签”的监督学习不同，强化学习没有老师提前告诉你“每条流该走哪条路”；它让路由器先试着做决策、观察全网接下来几十秒发生的等待与中断成本，然后**把“让全网更省流秒”的决策概率调高，把“拖累全网拥堵”的决策概率调低**。
>
> **关联大纲**：[v12 论文大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 第 III、IV、V 节。
>
> **RL / GNN 推荐学习路线图**：
> 1. **零基础入门（本篇）** $\rightarrow$ [Actor–Critic 与策略梯度](RL-Foundations-and-Policy-Gradient.md)
> 2. **核心 RL 算法链**：[GAE（连续时间优势估计）](GAE.md) $\rightarrow$ [PPO（裁剪护栏）](PPO.md) $\rightarrow$ [MAPPO（CTDE 与顺序协同）](MAPPO.md) $\rightarrow$ [平均奖励对照（E6）](Average-Reward-RL.md)
> 3. **GNN 与动作层**：[GNN 基础与异构图](GNN.md) $\rightarrow$ [异构图张量维度与两流手算](GNN-Message-Passing-DeepDive.md) $\rightarrow$ [可变动作打分与物理掩码](Action-Masking-and-Scoring.md)
> 4. **全景与实战**：[R3 全景解析](GNN-MAPPO.md) $\rightarrow$ [MARL 训练诊断与避坑指南](RL-Training-Diagnostics-and-Baselines.md)

---

## 一、强化学习的五大核心概念（星间路由对照表）

| RL 核心术语                     |           数学符号            | 通俗含义           | 在低轨光星间多流路由中的具体对应                                                   |
| :-------------------------- | :-----------------------: | :------------- | :----------------------------------------------------------------- |
| **状态（State / Observation）** |     $S_n$ / $o_{n,k}$     | 做决定前看到的局势      | 全网卫星几何、链路三态、终端占用、在网流剩余数据与图邻域消息                                     |
| **动作（Action）**              |         $u_{n,k}$         | 智能体做出的选择       | 当前轮到的流选哪条候选路径 $P$、保持现状 $\mathsf h$ 还是取消目标 $\mathsf c$              |
| **策略（Policy）**              | $\pi_\vartheta(a \mid s)$ | 看到状态后选各动作的概率分布 | 参数为 $\vartheta$ 的 GNN–Actor 神经网络，经掩码 Softmax 输出选路概率                |
| **回报（Return）**              |     $G$ 或 $R_n^\beta$     | 从现在起未来累计的总收益   | 未来连续物理时间内“等待 + 中断 + 时延”的**负加权成本积分**（越少扣分越高）                        |
| **状态价值 / 动作价值**             | $V^\pi(s)$ / $Q^\pi(s,a)$ | 局势有多好 / 这一招有多好 | $V^\pi(s)$：从当前网络快照出发预期还要扣多少分；$Q^\pi(s,a)$：先选动作 $a$ 再按 $\pi$ 跑的预期总分 |

> **关键区分**：在本课题中，“成本 $c_n$ 越小越好”，而强化学习习惯“最大化奖励 $R_n = -c_n$”，因此大纲第 V 节在连续成本积分前面加了负号，让**最大化连续折扣回报 $G_\beta$** 等价于**最小化全网长期成本**。

---

## 二、策略梯度（Policy Gradient / REINFORCE）一步推导

最直观的问题是：**没有标准答案标签，神经网络参数 $\vartheta$ 往哪个方向更新才能提高期望总回报 $J(\vartheta) = \mathbb E_{\tau \sim \pi_\vartheta}[G(\tau)]$？**

以单步期望回报 $J(\vartheta) = \sum_a \pi_\vartheta(a \mid s)\, G(s,a)$ 为例（多步轨迹完全同理），直接对参数 $\vartheta$ 求梯度：

$$
\nabla_\vartheta J(\vartheta) = \sum_a \big(\nabla_\vartheta \pi_\vartheta(a \mid s)\big)\, G(s,a).
$$

上式虽然对，但无法直接用采样去估计——因为采样只能按概率 $\pi_\vartheta(a\mid s)$ 抽样，式子里缺一个 $\pi_\vartheta(a\mid s)$ 因子。这时利用微积分中一个极其巧妙的恒等式——**对数导数技巧（Log-Derivative Trick）**：

$$
\nabla_\vartheta \log \pi_\vartheta(a \mid s) = \frac{\nabla_\vartheta \pi_\vartheta(a \mid s)}{\pi_\vartheta(a \mid s)}
\quad\Longrightarrow\quad
\nabla_\vartheta \pi_\vartheta(a \mid s) = \pi_\vartheta(a \mid s)\, \nabla_\vartheta \log \pi_\vartheta(a \mid s).
$$

代回原式，立刻把“对所有动作求和”变回“按策略概率抽样的期望”：

$$
\nabla_\vartheta J(\vartheta)
= \sum_a \pi_\vartheta(a \mid s)\, \big[\nabla_\vartheta \log \pi_\vartheta(a \mid s)\cdot G(s,a)\big]
= \mathbb E_{a \sim \pi_\vartheta(\cdot \mid s)}\!\big[\nabla_\vartheta \log \pi_\vartheta(a \mid s)\cdot G(s,a)\big].
$$

这就是经典的 **REINFORCE 策略梯度定理**！它的物理直觉非常干净：
* 沿 $\nabla_\vartheta \log \pi_\vartheta(a \mid s)$ 方向推参数，会让动作 $a$ 的对数概率升高；
* 前面乘上权重 $G(s,a)$：如果这次决策后续带来了**更高回报**（正权重或相对更大的值），就推高选中该动作的概率；反之则压低。

---

## 三、为什么还要引入 Critic？——Actor–Critic 架构诞生

### 1. 纯 REINFORCE 的致命痛点：方差太高、顺风逆风不分

星间网络里，“好局势”可能本来只需要扣 $2$ 流秒，“爆满拥堵局”就算神仙操作也要扣 $15$ 流秒。而且一条流从到达至未来 50 秒的轨迹中，还会受新流随机到达、PAT 随机成败等大量噪声影响，直接把整条轨迹的原始回报 $G$ 乘到梯度上，会导致梯度方向剧烈抖动、几乎学不动。

### 2. 神奇的“基线（Baseline）不变性”证明

能不能把状态本身的好坏先减去？令基线 $b(s)$ 为**只依赖于当前状态 $s$、不依赖于具体动作 $a$** 的任意函数（比如 $V(s)$）。我们来检查减去 $b(s)$ 后，期望梯度有没有产生偏差：

$$
\mathbb E_{a \sim \pi_\vartheta}\!\big[\nabla_\vartheta \log \pi_\vartheta(a \mid s)\cdot b(s)\big]
= b(s) \sum_a \pi_\vartheta(a \mid s)\,\frac{\nabla_\vartheta \pi_\vartheta(a \mid s)}{\pi_\vartheta(a \mid s)}
= b(s)\,\nabla_\vartheta \underbrace{\sum_a \pi_\vartheta(a \mid s)}_{\equiv 1}
= b(s)\cdot 0 = 0.
$$

**结论极其震撼**：减去只依赖状态的基线 $b(s)$，**期望梯度一丁点都不偏（严格无偏），却能大幅砍掉因状态好坏与未来噪声带来的梯度方差！**

当基线取为状态价值函数 $V^\pi(s)$ 时，括号里的权重就变成了**优势函数（Advantage）**：

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s) \quad\text{（本动作比当前局势的平均预期好多少）}.
$$

### 3. 演员（Actor）与评论家（Critic）的分工

由此形成现代深度强化学习最核心的 **Actor–Critic 双网络架构**：
* **Actor（演员，策略网络 $\pi_\vartheta$）**：负责干活。在路由中就是接收异构图消息、给每条候选路径打分并选路的模块，**在线部署时只需要它**；
* **Critic（评论家，价值网络 $V_\varphi$）**：负责打分点评。在训练阶段观察全局状态 $S_n$，预测“正常情况下从这局出发大约能拿多少回报”，从而算出优势 $\widehat A_n^\beta$ 指导 Actor 改进，**在线部署时直接撤掉**。

---

## 四、读论文与写代码必备的四大 RL 术语白话解

| 高频术语                                  | 核心含义                                                              | 在本课题中的体现与注意事项                                                                                                                     |
| :------------------------------------ | :---------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| **On-policy vs Off-policy**           | **同策略 vs 异策略**：用来算梯度的样本是不是当前正在更新的策略自己刚采出来的？                       | **PPO / MAPPO 属于 On-policy**（在 PPO-Clip 护栏保护下可对刚采的样本重复更新少数几个 epoch，随后必须丢弃重采，不能像 DQN / SAC 那样把几万轮前的老经验放进 Replay Buffer 反复用）        |
| **Rollout 与 Epoch**                   | **采样片段与迭代轮数**：先让当前策略跑一段仿真攒一批数据（一个 Rollout），再把这批数据切块反复更新几遍（Epochs） | 大纲第 V-B 节的 $N_{\rm roll}$ 即每段采样决策步数；每个 Rollout 结束后更新几个 Epoch，然后同步 $\vartheta_{\rm old} \leftarrow \vartheta$                      |
| **Bootstrap（自举）**                     | **用自己对未来的估计值来更新当前估计**：不等到无穷远结束，只看真实走了一段后的回报，剩下的用 Critic 预测补齐      | 大纲第 V-B 节特别指出：Rollout 截断时全网通常仍在运行，**必须用末端状态的旧 Critic 估值 $V_{\varphi_{\rm old}}^\beta(S_{n_0+N_{\rm roll}})$ 补齐后续价值**，绝不能当作终止状态置零！ |
| **Exploration vs Exploitation & 熵正则** | **探索与利用**：既要利用当前学到的好路径，也要保持一定随机性去试探潜在更好的让路/复用组合                   | 训练目标常附加**策略熵正则项** $c_{\rm ent}\mathcal H(\pi_\vartheta(\cdot\mid o))$（即鼓励概率分布不要太早塌缩成 100% 确定），防止策略过早死板、错过真正最优的跨流让路策略              |
