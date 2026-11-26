# 可变动作空间、加性注意力打分（式(31)）与物理动作掩码（式(32)）

本文拆解论文 [v12 大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 第 IV-E 节及第 V-C 节的动作生成细节：为什么不能用普通定长分类头选路、**加性注意力打分器（式(31)）**如何处理可变候选路径数、**物理动作掩码（式(32)）**如何实现零约束违例，以及**仅剩保持动作 $\mathsf h$ 与冻结掩码重算**的梯度避坑要点。

> [!NOTE]
> **一句话理解本篇**
> 每条流可用的候选路径条数随时都在变（有时 8 条，有时只有 2 条，有时 0 条），且其中不少路径因为终端已被前一条流占用而暂时非法。本文用“**共享参数的逐条打分器 + `-1e9` 掩码屏蔽 + Softmax**”完美适配动态动作数量，并从源头消灭所有物理约束违例。

---

## 一、为什么普通分类网络搞不定变长候选路径？

在经典的 Atari 游戏或固定离散控制中，智能体永远只有固定个数的动作（比如“上、下、左、右” 4 个动作），因此策略网络最后只需要接一个输出维度为 `4` 的线性层即可。

但在低轨光路由中，上述做法会遇到两个根本障碍：
1. **候选路径数目不固定**：尽管预算上限为 $J_{\max} = 8$，但因几何可见性变化，实际可用路径数 $J_{f,n} \in \{0, 1, \dots, 8\}$ 时刻变化；
2. **候选路径编号无固定物理语义**：同一套 MLP 如果输出固定 8 维向量，`第 1 槽` 和 `第 2 槽` 的权重相互独立，意味着网络把“第 1 条候选”和“第 2 条候选”当成两个毫无关系的类别去死记硬背，泛化性差，也无法根据路径表征 $\mathbf h_{fP}$ 的内容动态打分。

### 加性注意力 / Pointer-style 打分器（式(31)）

大纲式(31)采用与候选数量完全无关的**加性注意力（Additive Attention）**结构对任意候选路径 $P \in \mathcal P_{f,n}$ 逐条打分：

$$
z_{n,k}(P) = \mathbf w_a^\top \tanh\!\left(\mathbf W_{\rm flow}\mathbf h_{f,n,k} + \mathbf W_{\rm path}\mathbf h_{fP,n,k}\right).
$$

设隐维度为 $d = 64$、打分器内部投影维度为 $d_{\rm attn} = 64$，矩阵运算流程如下：

1. **流特征广播**：把当前流表征 $\mathbf h_{f,n,k} \in \mathbb R^{64}$ 乘以 $\mathbf W_{\rm flow} \in \mathbb R^{64 \times 64}$，并广播复制 $J_{f,n}$ 份；
2. **路径特征对齐**：把全部 $J_{f,n}$ 条候选路径的矩阵 $\mathbf H_{\rm paths} \in \mathbb R^{J_{f,n} \times 64}$ 批量乘以 $\mathbf W_{\rm path} \in \mathbb R^{64 \times 64}$；
3. **非线性融合与降维**：两项相加后经过 $\tanh(\cdot)$，再与可学习向量 $\mathbf w_a \in \mathbb R^{64}$ 做内积，直接输出长度为 $J_{f,n}$ 的路径原始得分（Logits）；
4. **控制动作独立打分**：由于**保持现状（$\mathsf h$）**与**取消在建目标（$\mathsf c$）**不对应具体新路径，它们各自接在流表征 $\mathbf h_{f,n,k}$ 上的两个独立线性/MLP 输出头，直接算出 $z_{n,k}(\mathsf h)$ 与 $z_{n,k}(\mathsf c)$。

最终把候选路径得分与控制动作得分拼接，即得到流 $f_{n,k}$ 的完整 Logits 向量（长度 $J_{f,n} + 2$）。

---

## 二、数值演练：从 Logits 到物理掩码与 Softmax 采样（式(32)）

设某时刻流 $f_{n,k}$ 有 2 条候选路径 $P_1, P_2$，外加控制动作 $\mathsf h$（保持）与 $\mathsf c$（取消）。假设神经网络输出的原始 Logits 为：

$$
\mathbf z = [z(P_1)=2.0,\ z(P_2)=1.0,\ z(\mathsf h)=0.5,\ z(\mathsf c)=-1.0].
$$

经过环境临时资源记录核验后，发现：
* $P_1$ 所需的激光终端已被本轮先行动的流占用（**违反终端异向互斥，非法**）；
* 流当前没有在建目标（**$\mathsf c$ 不适用，非法**）；
* 因此可行集合为 $\mathcal U_{n,k} = \{P_2, \mathsf h\}$。

### 工程实现：`-1e9` 物理掩码（Invalid Action Masking）

大纲式(32)定义为：

$$
\pi_\vartheta(u_{n,k}=v \mid o_{n,k}) = \frac{\mathbf 1\{v \in \mathcal U_{n,k}\}\exp z_{n,k}(v)}{\sum_{v' \in \mathcal U_{n,k}}\exp z_{n,k}(v')}.
$$

在 PyTorch 等深度学习框架中，直接在 `softmax` 之前把不可行动作的 logit 替换为极小负数（如 `-1e9` 或 `-inf`）：
1. **掩码后 Logits**：$\tilde{\mathbf z} = [-10^9,\ 1.0,\ 0.5,\ -10^9]$；
2. **Softmax 归一化**：$\exp(-10^9) = 0$，有效项计算为：
   * $\pi(P_2) = \frac{e^{1.0}}{e^{1.0} + e^{0.5}} \approx \frac{2.718}{2.718 + 1.649} \approx \mathbf{0.622}$；
   * $\pi(\mathsf h) = \frac{e^{0.5}}{e^{1.0} + e^{0.5}} \approx \mathbf{0.378}$；
   * $\pi(P_1) = \mathbf{0}$，$\pi(\mathsf c) = \mathbf{0}$。
3. **采样 vs 评估**：训练期按 $[0, 0.622, 0.378, 0]$ 分类分布随机采样以保持探索；测试评估时可按标准采样（匹配排列随机策略定义）或取最高概率动作（视具体对照口径）。

---

## 三、为什么用“动作掩码”而不是“非法动作负奖励惩罚”？

初学 RL 时常有人问：“能不能不加掩码，让神经网络随便选，选错了就扣 `-100` 分惩罚让它自己学规矩？”在低轨激光路由中，这是一个**工程灾难**：

| 对比维度 | 负奖励惩罚（Reward Penalty） | 物理动作掩码（Invalid Action Masking，本文） |
| :--- | :--- | :--- |
| **物理违例率** | 即使训完也可能偶发违例（无法通过表 III **0 违例**硬验收） | **从概率分布层面严格等于 0** |
| **样本效率** | 前期大量采样都在选非法动作并被强行回滚/扣分，有效路由样本极少 | 100% 的探索样本都花在合法路权衡上，收敛快数倍 |
| **梯度干净度** | 负惩罚会扭曲真实物理成本尺度，干扰 Critic 对等待与中断流秒的估值 | 掩码外动作概率为 $0$，其对数概率与梯度完全不干扰策略更新 |

---

## 四、掩码下的两个梯度避坑细节

### 1. 当所有新路都被屏蔽、仅剩保持 $\mathsf h$ 时（零梯度边界）
当流 $f_{n,k}$ 排在轮尾且所需端口均被占满时，可行集合退化为单元素集 $\mathcal U_{n,k} = \{\mathsf h\}$。此时无论神经网络给 $z(\mathsf h)$ 打多少分，经过 Softmax 后恒有：

$$
\pi_\vartheta(\mathsf h \mid o_{n,k}) \equiv 1 \quad\Longrightarrow\quad \log \pi_\vartheta(\mathsf h \mid o_{n,k}) \equiv 0 \quad\Longrightarrow\quad \nabla_\vartheta \log \pi_\vartheta(\mathsf h \mid o_{n,k}) \equiv \mathbf 0.
$$

这意味着：**“别无选择只能保持”的步在 PPO 反向传播时天然不产生任何梯度，不会因为当时恰好全网拥堵、团队优势 $\widehat A_n^\beta < 0$ 而冤枉惩罚网络参数！**（同理，熵正则项 $\mathcal H(\pi) = -1\ln 1 = 0$ 也不受干扰）。

### 2. PPO 多轮更新必须复用“采样时刻冻结的掩码”
在 PPO 更新计算新旧概率比 $\rho_{n,k}(\vartheta) = \frac{\pi_\vartheta(u_{n,k}\mid o_{n,k})}{\pi_{\vartheta_{\rm old}}(u_{n,k}\mid o_{n,k})}$ 时，**必须把采样阶段记录下来的掩码集合 $\mathcal U_{n,k}$ 原封不动地传给新策略的 Softmax 分母**。绝不能用重新构建的掩码去算 $\pi_\vartheta$，否则同一动作在不同分母下归一化会导致 $\rho_{n,k}(\vartheta_{\rm old}) \neq 1$，破坏 PPO 的重要性采样数学基础。
