# 广义优势估计（GAE）与连续物理时间改造

本文拆解 **GAE（Generalized Advantage Estimation）** 的核心原理、公式推导及数值演算，并说明它在本课题“异步事件驱动 + 连续物理时间”的低轨光学星间网络中是如何改造落地的。

> [!NOTE]
> **一句话理解 GAE**
> GAE 用来回答：**“站在当前网络状态下，刚刚做的这次选路决策，到底比平时平均预期好多少？”**
> 它通过在 **1 步时序差分（TD）** 与 **多步蒙特卡洛（MC）** 之间做指数加权折中，既能把好几轮后才兑现的防断链收益传回当前，又不会引入过高的未来随机噪声。

---

## 一、为什么要算“优势 $A$”，而不是直接用“回报 $G$”？

假设你在对比两次游戏决策的得分：
* **顺风局**里随便选了一个平庸动作，最终拿到回报 $-5$（本来顺风可以只扣 $-2$，其实亏了 $3$）；
* **逆风局**里走出一手精妙避让，最终拿到回报 $-8$（本来逆风要扣 $-15$，其实救回了 $7$）。

如果直接拿绝对回报 $G$ 去训练策略网络，算法会误以为 $-5 > -8$，于是拼命奖励顺风局里的平庸动作，反而惩罚逆风局里的救命动作。

为了消除“状态本身好坏”造成的干扰，强化学习引入**状态价值函数 $V^\pi(s)$** 作为**基线（Baseline）**——表示“从状态 $s$ 出发按当前策略平均能拿到的回报”。用**动作价值 $Q^\pi(s,a)$** 减去基线，即得**优势函数（Advantage）**：

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s).
$$

* **$A^\pi(s, a) > 0$**：该动作的表现**优于**当前状态的平均水准，更新时应提高选中它的概率；
* **$A^\pi(s, a) < 0$**：该动作的表现**劣于**平均水准，更新时应降低它的概率。

---

## 二、估计优势的两难：1 步 TD vs. 多步蒙特卡洛

实际训练时，我们不知道精确的 $Q^\pi$ 和 $V^\pi$，只能利用旧参数 Critic 网络 $V_{\varphi_{\rm old}}(s)$ 和采样轨迹来估算优势。先看两个极端做法：

1. **1 步时序差分（TD）残差**：只往后看 1 步，立刻用 Critic 估值截断：
   $$
   \delta_n = r_n + \gamma V_{\varphi_{\rm old}}(S_{n+1}) - V_{\varphi_{\rm old}}(S_n).
   $$
   * **优点（低方差）**：只经历了 1 步环境随机性，数值稳定、波动小。
   * **缺点（高偏差、视野短）**：如果 Critic 对 $S_{n+1}$ 估值还不准，偏差会直接污染 $\delta_n$。更致命的是，在主动多流路由中，**提前建链占用终端的等待代价在当前步立刻发生，而避免旧路断链中断的收益往往要隔好几轮事件才兑现**，只看 1 步根本来不及把未来功劳传回来。

2. **$k$ 步展开 / 蒙特卡洛（MC）估计**：往后真实多走 $k$ 步，再在第 $n+k$ 步用 Critic 截断：
   $$
   \widehat A_n^{(k)} = r_n + \gamma r_{n+1} + \cdots + \gamma^{k-1} r_{n+k-1} + \gamma^k V_{\varphi_{\rm old}}(S_{n+k}) - V_{\varphi_{\rm old}}(S_n).
   $$
   * **优点（低偏差）**：$k$ 越大，依赖不准确 Critic 估值的成分就越少，且能捕捉远期防中断收益。
   * **缺点（高方差）**：$k$ 步之间混入了大量未来新流随机到达、随机 PAT 成败等噪声，导致 $\widehat A_n^{(k)}$ 方差剧增，训练极其抖动。

---

## 三、GAE 的核心数学推导：把所有视野的估计加权平均

GAE 的巧妙之处在于发现：任意 **$k$ 步优势 $\widehat A_n^{(k)}$** 其实都可以写成**前 $k$ 个 1 步 TD 残差之和**！

验证 $k=2$ 的情形（中间的 $V_{\varphi_{\rm old}}(S_{n+1})$ 正负相消，即望远镜相消）：

$$
\begin{aligned}
\delta_n + \gamma \delta_{n+1}
&= \big[r_n + \gamma V_{\varphi_{\rm old}}(S_{n+1}) - V_{\varphi_{\rm old}}(S_n)\big]
 + \gamma \big[r_{n+1} + \gamma V_{\varphi_{\rm old}}(S_{n+2}) - V_{\varphi_{\rm old}}(S_{n+1})\big] \\
&= r_n + \gamma r_{n+1} + \gamma^2 V_{\varphi_{\rm old}}(S_{n+2}) - V_{\varphi_{\rm old}}(S_n) = \widehat A_n^{(2)}.
\end{aligned}
$$

同理对任意 $k \ge 1$ 都有：

$$
\widehat A_n^{(k)} = \sum_{j=0}^{k-1} \gamma^j \delta_{n+j}.
$$

既然不知道该选 $k=1$ 还是 $k=10$，GAE 干脆用超参数 $\lambda_{\rm GAE} \in [0, 1]$，按几何衰减权重 $(1 - \lambda_{\rm GAE}) \lambda_{\rm GAE}^{k-1}$ 对所有 $k \ge 1$ 的估计取加权平均（注意所有权重之和恰好为 $1$）：

$$
\begin{aligned}
\widehat A_n^{\rm GAE}
&= (1 - \lambda_{\rm GAE}) \sum_{k=1}^{\infty} \lambda_{\rm GAE}^{k-1} \widehat A_n^{(k)} \\
&= (1 - \lambda_{\rm GAE}) \Big( \delta_n + \lambda_{\rm GAE}(\delta_n + \gamma\delta_{n+1}) + \lambda_{\rm GAE}^2(\delta_n + \gamma\delta_{n+1} + \gamma^2\delta_{n+2}) + \cdots \Big).
\end{aligned}
$$

把同一个 $\delta_{n+j}$ 前面的系数收集起来（$(1-\lambda_{\rm GAE})\sum_{m=j}^{\infty}\lambda_{\rm GAE}^m = \lambda_{\rm GAE}^j$），立刻化简为极其优雅的 **GAE 标准公式**：

$$
\widehat A_n^{\rm GAE} = \sum_{j=0}^{\infty} (\lambda_{\rm GAE}\gamma)^j \delta_{n+j}
= \delta_n + \lambda_{\rm GAE}\gamma \delta_{n+1} + (\lambda_{\rm GAE}\gamma)^2 \delta_{n+2} + \cdots
$$

### 超参数 $\lambda_{\rm GAE}$ 的物理意义（偏差–方差旋钮）

| 取值 | 展开结果 | 偏差与方差特性 |
| :--- | :--- | :--- |
| **$\lambda_{\rm GAE} = 0$** | $\widehat A_n = \delta_n$ | 退化为 **1 步 TD**：方差最小，但受 Critic 误差影响大（偏差最大），看不到远期收益 |
| **$0 < \lambda_{\rm GAE} < 1$** | 指数衰减加权全部未来 TD 残差 | 本课题默认取 **$\lambda_{\rm GAE} = 0.95$**，既能传回多轮后的避中断收益，又压制过远噪声 |
| **$\lambda_{\rm GAE} = 1$** | $\widehat A_n = \sum_{j=0}^{\infty}\gamma^j \delta_{n+j}$ | 退化为**带末端 bootstrap 的蒙特卡洛回报减去 $V(S_n)$**：无中间偏差，但方差最大 |

---

## 四、本课题的改造：连续物理时间 GAE

### 1. 为什么必须把固定 $\gamma$ 换成 $e^{-\beta \Delta t_n}$？

在事件驱动的星间网络中，相邻决策间隔 $\Delta t_n = t_{n+1} - t_n$ 并不固定：可能 0.2 秒后就来一条新流，也可能 1 秒后才触发心跳检查。如果每步固定乘常数 $\gamma$，事件密集的那 1 秒就会被过度打折。

因此，本课题引入物理时间连续折扣率 $\beta > 0$（默认 $\beta = 0.01\ \mathrm{s}^{-1}$），将跨越区间 $[t_n, t_{n+1})$ 的单步折现因子设为 $\gamma_n = e^{-\beta \Delta t_n}$，跨越 $j$ 个区间从 $t_n$ 到 $t_{n+j}$ 的累计物理时间折现为：

$$
\gamma_n \gamma_{n+1} \cdots \gamma_{n+j-1} = e^{-\beta(\Delta t_n + \Delta t_{n+1} + \cdots + \Delta t_{n+j-1})} = e^{-\beta(t_{n+j} - t_n)}.
$$

### 2. 有限片段公式与倒推算法

设一段采集到的训练 rollout 从第 $n_0$ 步开始、包含 $N_{\rm roll}$ 个转移（末状态索引记为 $M = n_0 + N_{\rm roll}$），则连续时间 TD 残差与 GAE 分别为：

$$
\delta_n^\beta = R_n^\beta + e^{-\beta \Delta t_n} V_{\varphi_{\rm old}}^\beta(S_{n+1}) - V_{\varphi_{\rm old}}^\beta(S_n),
$$

$$
\widehat A_n^\beta = \sum_{j=0}^{M-1-n} (\lambda_{\rm GAE})^j e^{-\beta(t_{n+j} - t_n)} \delta_{n+j}^\beta.
$$

代码实现无需每次双重循环，只需初始化边界 $\widehat A_M^\beta = 0$，从后往前线性扫描一遍即可：

$$
\widehat A_n^\beta = \delta_n^\beta + \lambda_{\rm GAE} e^{-\beta \Delta t_n} \widehat A_{n+1}^\beta, \qquad n = M-1, M-2, \dots, n_0.
$$

> [!IMPORTANT]
> **片段末尾的 Bootstrap 与非终止语义**
> 当一段训练 rollout 采满 $N_{\rm roll}$ 步截断时，全网通常仍在运行（**单条流传输完成只是全网状态转移，并非系统终止**）。边界上的 $\widehat A_M^\beta = 0$ 只代表片段后面没有继续采到新的 $\delta$，而最后一步的 $\delta_{M-1}^\beta$ 依然包含 $e^{-\beta \Delta t_{M-1}} V_{\varphi_{\rm old}}^\beta(S_M)$，即用 Critic 对末状态的估值补上后续期望回报（**bootstrap**）；只有在整个仿真场景真正终止时，才把末状态后续价值置零。

### 3. 完整 2 步手算演练

假设一个 2 步片段（$n_0 = 0, N_{\rm roll} = 2, M = 2$），取 $\lambda_{\rm GAE} = 0.9$、$\beta = 0.1\ \mathrm{s}^{-1}$：
* **第 0 步（决定提前建链）**：经历 $\Delta t_0 = 1\text{ s}$（$e^{-0.1\times 1} \approx 0.905$），当段单步奖励 $R_0^\beta = -3.0$，Critic 估值 $V(S_0) = -10.0$、$V(S_1) = -8.84$。
  $$\delta_0^\beta = -3.0 + 0.905 \times (-8.84) - (-10.0) = -3.0 - 8.0 + 10.0 = -1.0.$$
  （当下看似多花了等待代价，单步 TD 残差为负 $-1.0$。）
* **第 1 步（顺利平滑切换，避免中断）**：经历 $\Delta t_1 = 2\text{ s}$（$e^{-0.1\times 2} \approx 0.819$），当段奖励 $R_1^\beta = -1.0$，Critic 估值 $V(S_2) = -5.91$。
  $$\delta_1^\beta = -1.0 + 0.819 \times (-5.91) - (-8.84) = -1.0 - 4.84 + 8.84 = +3.0.$$
* **从 $\widehat A_2^\beta = 0$ 倒推 GAE**：
  1. $\widehat A_1^\beta = \delta_1^\beta + 0.9 \times 0.819 \times 0 = \mathbf{+3.0}$；
  2. $\widehat A_0^\beta = \delta_0^\beta + 0.9 \times 0.905 \times \widehat A_1^\beta = -1.0 + 0.8145 \times 3.0 \approx \mathbf{+1.44}$。

**结论**：虽然第 0 步当时亏了 $-1.0$，但 1 秒后的 $+3.0$ 收益顺着 GAE 传了回来，最终告诉策略：第 0 步的提前切换决策是**正向好动作**（$+1.44$）。

### 4. 纯观测点对 GAE 的细微影响

插入不改变动作的纯观测检查点时，连续物理时间总回报 $G_\beta(\pi;\nu)$ 保持严格不变；但在 $\lambda_{\rm GAE} < 1$ 时，$\lambda_{\rm GAE}$ 是**按事件步**而非按物理秒乘算的（每多一个事件步就多乘一次 $\lambda_{\rm GAE}$）。因此过密的人为心跳点会略微缩短 GAE 的有效前瞻时间视野。

---

## 五、一句话总结与延伸阅读

* **一句话总结**：GAE 把不同展望步数的 TD 残差用 $\lambda_{\rm GAE}$ 做了指数加权平均，在“低方差但短视”和“看得远但高噪声”之间取得平衡；在本课题中，它再通过 $e^{-\beta\Delta t_n}$ 绑定到真实物理时间，把跨事件步延迟兑现的协同收益传回给先行动的决策。
* **下一步衔接**：算出优势 $\widehat A_n^\beta$ 后，如何安全地更新策略参数？见 [PPO 原理解析](PPO.md) 与 [Bellman 方程解析](Bellman.md)。
* **原始文献**：[Schulman 等，High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
