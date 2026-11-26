# 近端策略优化（PPO）：安全更新策略的护栏机制

本文讲解 **PPO（Proximal Policy Optimization）** 解决什么痛点、概率比与裁剪目标（PPO-Clip）的数学直觉，以及它在本课题物理动作掩码与图编码重算下的训练细节。

> [!NOTE]
> **一句话理解 PPO**
> 拿到 GAE 算出的优势 $\widehat A$ 后，PPO 回答：**“怎么既让好动作的概率提高、坏动作的概率降低，又不至于一步跨太大导致策略彻底训崩？”**

---

## 一、传统策略梯度为什么容易“一步训崩”？

在监督学习中，训练数据集是固定不变的；而在强化学习中，**训练数据是由当前策略自己采集的**。这导致传统策略梯度对步长极其敏感：
1. **一步跨崩**：某次采样恰巧碰上一批波动较大的样本，如果直接按普通策略梯度大幅更新参数，策略可能突然把某些动作概率压到接近 $0$ 或推到 $1$；
2. **恶性循环**：一旦更新后的策略掉进糟糕区域，接下来采集到的就全是烂轨迹，梯度进一步把策略带偏，性能雪崩后很难再爬回来；
3. **样本利用率低**：标准同策略梯度（REINFORCE / Vanilla PG）每更新一次参数，旧策略采来的数据就作废了，必须丢掉重新采样。

---

## 二、PPO 的两块基石：重要性采样 + 裁剪护栏

为了在**同一个采集批次（Rollout）上安全地重复更新多个 epoch**，PPO 引入了两项核心设计。

### 1. 重要性采样概率比 $\rho(\vartheta)$

用旧策略 $\pi_{\vartheta_{\rm old}}$ 采集好一批数据后，在连续几次更新中，新策略 $\pi_\vartheta$ 已经和 $\pi_{\vartheta_{\rm old}}$ 不一样了。为了让旧数据仍然能用来估计新策略的期望收益，统计学里采用**重要性采样（Importance Sampling）**修正权重，定义新旧策略在同一状态/观测下采取同一动作的**概率比**：

$$
\rho(\vartheta) = \frac{\pi_\vartheta(a \mid s)}{\pi_{\vartheta_{\rm old}}(a \mid s)}.
$$

* 刚进入更新第 1 步时，$\vartheta = \vartheta_{\rm old}$，此时 $\rho(\vartheta) = 1$；
* 如果新策略更倾向于选这个动作，则 $\rho(\vartheta) > 1$；
* 如果新策略降低了该动作的概率，则 $\rho(\vartheta) < 1$。

如果不加任何约束，直接最大化无裁剪代理目标 $L^{\rm CPI}(\vartheta) = \mathbb{E}[\rho(\vartheta)\widehat A]$：只要某个动作 $\widehat A > 0$，梯度就会无止境地把 $\rho(\vartheta)$ 往 $+\infty$ 推，再次引发步子过大的崩溃。

### 2. PPO-Clip 裁剪代理目标：给概率比套上安全区间

PPO-Clip 引入超参数 $\epsilon \in (0, 1)$（本课题默认 $\epsilon = 0.2$），把“单次允许的概率变化幅度”限制在 $[1-\epsilon, 1+\epsilon] = [0.8, 1.2]$ 附近，并最大化如下裁剪代理目标：

$$
L^{\rm CLIP}(\vartheta) = \mathbb{E}\!\left[ \min\Big(\rho(\vartheta)\widehat A,\; \operatorname{clip}\big(\rho(\vartheta), 1-\epsilon, 1+\epsilon\big)\widehat A\Big) \right].
$$

> [!TIP]
> **为什么把“原始项”和“裁剪项”取最小值 $\min$ 就能双向保护？**
> 很多人初学时容易在 $\widehat A < 0$ 时绕晕，记住核心口诀：**`min` 永远只阻断“顺着优势方向越界冲太猛”，绝不阻断“反向纠错”。**

下面以 $\epsilon = 0.2$（允许区间 $[0.8, 1.2]$）、优势绝对值为 $2$ 为例，分四种情况逐一演算：

| 情况 | 优势 $\widehat A$ | 当前 $\rho(\vartheta)$ | 未裁剪项 $\rho\widehat A$ | 裁剪项 $\operatorname{clip}(\rho,0.8,1.2)\widehat A$ | 取 $\min$ 后的结果与物理效果 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **好动作冲过头** | $+2$ | $1.5$（$> 1.2$） | $3.0$ | $1.2 \times 2 = \mathbf{2.4}$ | 选裁剪项 $2.4$（常数）$\Rightarrow$ **梯度为 $0$**，不再继续猛加概率 |
| **好动作被误降** | $+2$ | $0.6$（$< 0.8$） | $0.6 \times 2 = \mathbf{1.2}$ | $0.8 \times 2 = 1.6$ | 选未裁剪项 $1.2$ $\Rightarrow$ **保留正常正梯度**，赶快把好动作概率拉回来 |
| **坏动作压过头** | $-2$ | $0.5$（$< 0.8$） | $0.5 \times (-2) = -1.0$ | $0.8 \times (-2) = \mathbf{-1.6}$ | 选裁剪项 $-1.6$（常数）$\Rightarrow$ **梯度为 $0$**，防止一次把概率抹成零 |
| **坏动作反升了** | $-2$ | $1.4$（$> 1.2$） | $1.4 \times (-2) = \mathbf{-2.8}$ | $1.2 \times (-2) = -2.4$ | 选未裁剪项 $-2.8$ $\Rightarrow$ **保留正常负梯度**，赶紧压低坏动作概率 |

---

## 三、Actor 与 Critic 的完整训练闭环

PPO 属于 **Actor–Critic** 算法，需要同时训练策略网络（Actor，参数 $\vartheta$）和价值网络（Critic，参数 $\varphi$）：

1. **Actor 目标（最大化 $L^{\rm CLIP}(\vartheta)$）**：提高高优势动作概率，同时保证新策略不远离 $\pi_{\vartheta_{\rm old}}$；
2. **Critic 目标（最小化均方 Bellman 误差）**：用 GAE 反推得到的未标准化回报估计 $\widehat V_n$ 作为拟合标签：
   $$
   L_{\rm critic}(\varphi) = \left\langle \big(V_\varphi^\beta(S_n) - \widehat V_n\big)^2 \right\rangle_{\rm old}, \qquad
   \widehat V_n = V_{\varphi_{\rm old}}^\beta(S_n) + \widehat A_n^\beta.
   $$
   （展开来看，因为 $\widehat A_n^\beta$ 本身包含旧 Critic 估值与多步真实折扣奖励，所以 $\widehat V_n = V_{\varphi_{\rm old}}^\beta(S_n) + \widehat A_n^\beta$ 正好等于带连续物理时间折现的多步 $\lambda$-回报目标！）

```mermaid
flowchart LR
    S["1. 用旧策略采样 Rollout"] --> G["2. 用旧 Critic 算 TD 与 GAE 优势"]
    G --> U["3. 同一批数据做多轮 Epoch 小批量更新"]
    U --> A["更新 Actor：PPO-Clip 目标"]
    U --> C["更新 Critic：均方误差拟合回报"]
    A --> Sync["4. 同步旧策略参数并进入下一轮"]
    C --> Sync
```

---

## 四、本课题应用 PPO 时的三个关键工程细节

1. **物理掩码下计算概率比 $\rho_{n,k}(\vartheta)$**：
   本课题中流动作概率是在物理可行动作集 $\mathcal U_{n,k}$ 内做 Softmax 归一化的：
   $$
   \pi_\vartheta(u_{n,k}=v\mid o_{n,k}) = \frac{\mathbf 1\{v\in\mathcal U_{n,k}\}\exp z_{n,k}(v)}{\sum_{v'\in\mathcal U_{n,k}}\exp z_{n,k}(v')}.
   $$
   因此采样时必须同时保存当时生效的可行掩码 $\mathcal U_{n,k}$、旧对数概率 $\log \pi_{\vartheta_{\rm old}}$ 以及行动前快照；更新参数时必须用**同一组掩码**计算新概率 $\pi_\vartheta$，不可用更新后变化了的掩码。
2. **仅有“保持”可选的步**：
   若某条流轮到自己时所有新候选路径都被物理掩码屏蔽，仅剩保持动作 $\mathsf h$ 可选，此时动作概率恒为 $1$，对 Actor 得分参数 $\vartheta$ 的梯度天然为 $0$。
3. **固定快照重算图嵌入**：
   在多轮 epoch 更新 $\vartheta$ 时，采样时刻的临时资源记录、邻域原始特征与可行掩码均保持冻结，但必须用当前最新的 GNN–Actor 参数 $\vartheta$ 重新前向计算图嵌入与得分 $z_{n,k}(v)$，从而得到最新的 $\rho_{n,k}(\vartheta)$。

---

## 五、一句话总结与延伸阅读

* **一句话总结**：PPO 用“旧样本概率比 $\rho$ + 裁剪护栏 $[1-\epsilon, 1+\epsilon]$”限制单步更新幅度，实现了既能多轮复用采样数据、又极难训崩的稳健策略迭代。
* **下一步衔接**：单智能体 PPO 如何扩展到“多条流同时在线、数量动态变化且必须合作”的多流路由？见 [MAPPO 原理解析](MAPPO.md)。
* **前置与延伸**：[GAE 原理解析](GAE.md) | [Schulman 等，Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
