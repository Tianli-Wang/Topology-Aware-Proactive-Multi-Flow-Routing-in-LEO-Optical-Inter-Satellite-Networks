# 流级异构图 GNN–MAPPO（R3）全景解析

本文把前序四个核心组件——[GAE](GAE.md)、[PPO](PPO.md)、[MAPPO](MAPPO.md) 与 [GNN](GNN.md)——正式拼装在一起，完整拆解本课题主方法 **R3（流级异构图 GNN–MAPPO）** 的图结构、双通路消息传递、轮内动态掩码执行，以及连续物理时间训练闭环。

> [!NOTE]
> **前置阅读建议（推荐学习顺序）**
> 若对强化学习或图神经网络尚不熟悉，建议按以下路径循序阅读：
> - **零基础入门**：[强化学习速通（策略梯度与 Actor–Critic）](RL-Foundations-and-Policy-Gradient.md) | [SMDP 知识梳理](SMDP.md) | [Bellman 方程解析](Bellman.md)
> - **GNN 与动作层**：[GNN 基础与异构图](GNN.md) | [异构图张量维度与两流手算](GNN-Message-Passing-DeepDive.md) | [可变动作打分与物理掩码](Action-Masking-and-Scoring.md)
> - **RL 算法与训练**：[GAE（连续时间优势估计）](GAE.md) | [PPO（裁剪策略优化）](PPO.md) | [MAPPO（CTDE 与顺序协同）](MAPPO.md) | [平均奖励对照（E6）](Average-Reward-RL.md) | [MARL 训练诊断与避坑指南](RL-Training-Diagnostics-and-Baselines.md)

---

## 一、总体设计直觉：R3 如何同时学会“共享”与“让路”？

在光学星间网络中，一条流选路不能只看自己“哪条路径时延最短”，还必须同时判断两件跨流交互的事：
1. **有没有顺风车可以搭？（同边共享）** —— 别的流是不是已经在同一条物理边上启动了 PAT 或处于 ACTIVE 状态？并发容量还够不够？
2. **会不会挡住别人的路？（异向争用）** —— 我如果抢先占用卫星 $i$ 的这台激光终端，另一条想用同一终端转向邻星 $k$ 的流有没有其他低代价备路？如果对方无路可走，我是不是该主动让路？

**R3（流级异构图 GNN–MAPPO）** 的解法是：
* 用 **异构图双通路消息传递**（$m^{\rm share}$ 与 $m^{\rm port}$）把上述两类物理关系解耦喂给每条流；
* 用 **参数共享 Actor** 在轮内均匀随机排列顺序下，配合临时资源记录与物理掩码**逐流选路**（硬保 0 违例）；
* 用 **集中式全局 Critic** 读取轮首全网图，结合 **连续物理时间 GAE 与逐流 PPO-Clip**，训练共享 Actor 做出利于全网总成本的协同决策。

---

## 二、异构图 $\mathcal H_n$ 的节点、边与四层实体特征

在每个决策时刻 $t_n$（以及轮内第 $k$ 条流行动后的临时快照），系统构建全网异构拓扑信息图 $\mathcal H_{n,k}$：

### 1. 四类物理实体节点与三类双向边

* **四类节点**：
  1. **业务流节点 $f \in \mathcal F_n$**：代表当前已到达且尚未完成的在网会话；
  2. **候选绑定路径节点 $(f, \nu)$**：每条流按 BTRDR 混合 max–sum 代价生成的前八条端口绑定无环路径；
  3. **物理边节点 $e = (i,k; j,m)$**：当前处于 $\mathrm{ACTIVE}$ / $\mathrm{PAT}$ 状态的链路及候选路径涉及的潜在物理边；
  4. **激光终端节点 $t = (i, k)$**：卫星或地面站上的单个激光通信终端硬件。
* **三类双向关联边**：
  * `流 ↔ 候选路径`：表达某条路径属于哪条流；
  * `候选路径 ↔ 物理边`：表达路径由哪些物理跳组成（天然连接起**同边共享**）；
  * `物理边 ↔ 激光终端`：表达物理边绑定了哪两端的硬件端口（天然连接起**异向争用**）。

```mermaid
flowchart LR
    F["流 f 的候选路径"] -->|"使用物理边 e"| E["物理边 e"]
    G1["其他流 g1 的候选路径"] -->|"同边复用关联"| E
    E -->|"绑定端终端 t"| T["激光终端 t"]
    E2["异向物理边 e'"] -->|"共用同一终端 t"| T
    G2["其他流 g2 的候选路径"] -->|"异向终端争用"| E2
```

### 2. 四层输入物理特征

| 节点类型     |       特征向量       | 编码的核心物理属性                                                                                                                                         |
| :------- | :--------------: | :------------------------------------------------------------------------------------------------------------------------------------------------ |
| **业务流**  |  $\mathbf x_f$   | 剩余待传比例 $b_f/B_f$、标称速率 $v_f$、理想剩余传输时长 $b_f/v_f$、已在网等待/服务时长、离散服务状态（等待/在传/中断）、源宿两端点当前可见性                                                             |
| **候选路径** | $\mathbf x_{fP}$ | 跳数、传播与 OEO 处理总时延 $\mathrm{Lat}_f$、各状态链路占比、瓶颈边剩余并发容量 $C_e - N_e^{\rm used}$；开启星历前瞻时再拼入可见窗口内联合就绪概率 $p_P$、条件期望就绪时长及 P90 分位数（已就绪记 0）                  |
| **物理边**  |  $\mathbf x_e$   | 离散三态（OFF/PAT/ACTIVE）、PAT 已耗时 $T_e^{\rm elapsed}$ 与冻结描述符、空间欧氏距离与视线角速度、在传流数 $N_e^{\rm srv}$、计入预留的总占用 $N_e^{\rm used}$、剩余容量及占用比 $N_e^{\rm used}/C_e$ |
| **激光终端** |  $\mathbf x_t$   | 终端当前占用状态、机械转台对准方位角与俯仰角、跟踪角速度等物理向量                                                                                                                 |

---

## 三、解耦双通路消息传递与前向打分详解

R3 的前向计算分为“流汇总备路 $\rightarrow$ 边级需求池化 $\rightarrow$ 双通路消息聚合 $\rightarrow$ 路径融合打分”四步，全部在当前步图 $\mathcal H_{n,k}$ 上执行：

### 第 1 步：流汇聚自身候选池（生成“备路底气” $\mathbf h_f$）

每条流先用置换不变池化算子汇总自己所有候选路径的初始表征 $\mathbf h^{(0)}_{fP}$，与自身属性 $\mathbf x_f$ 拼接后更新流级表征 $\mathbf h_f$：

$$
\mathbf h_f = \phi_f\!\left(\Big[\mathbf x_f;\; \operatorname{Pool}_{P \in \mathcal P_f} \mathbf h^{(0)}_{fP}\Big]\right).
$$

**物理含义**：$\mathbf h_f$ 浓缩了“流 $f$ 有多少条备选路径、备路质量好不好、如果主路被抢走还有没有低代价绕行方案”。

### 第 2 步：单流边级需求池化（防止多候选虚夸需求 $\mathbf z_{g,e}$）

对任意流 $g$ 与物理边 $e$，把流 $g$ **所有经过边 $e$ 的候选路径**压成唯一的边级需求向量 $\mathbf z_{g,e}$（避免同一流因多条绕路都经过 $e$ 而被重复计数）：

$$
\mathbf z_{g,e} = \operatorname{Pool}_{P \in \mathcal P_g:\, e \in P} \phi_z\!\left(\big[\mathbf h^{(0)}_{gP};\; \mathbf h_g;\; \mathbf x_e;\; \mathbf x_{gP,e}\big]\right),
$$

其中 $\mathbf x_{gP,e}$ 为边 $e$ 在路径 $P$ 中的位置与跳数特征。**注意**：$\mathbf z_{g,e}$ 内部显式拼进了流 $g$ 的流级表征 $\mathbf h_g$，所以这个需求向量天然携带了“流 $g$ 的整体备路紧迫度”。

### 第 3 步：双通路解耦消息聚合（$m^{\rm share}_{f,e}$ 与 $m^{\rm port}_{f,e}$）

对于流 $f$ 候选路径所经的每一条物理边 $e$，分别计算两条互不混杂的消息：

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
\end{aligned}
$$

* **同边共享通路 $m^{\rm share}_{f,e}$**：沿 `物理边 e` 汇聚所有同样经过 $e$ 的其他流 $g \neq f$ 的需求。它感知的是**并发复用机会与容量拥挤度**。
* **端口异向争用通路 $m^{\rm port}_{f,e}$**：沿 `边 e → 两端终端 t → 共用 t 的异向边 e' → 竞争流 g` 进行三层聚合。因为 $\mathbf z_{g,e'}$ 携带了 $\mathbf h_g$，所以 $m^{\rm port}_{f,e}$ 把**“谁在抢同一终端、对方有没有其他备路、对方等待代价多大”**全部传给了流 $f$。当消息消融实验（E5a）摘除 $m^{\rm port}$ 后，流 A 看不到流 B 的备路代价，主动让路翻转便会消失。

#### 图解：为什么 $m^{\rm port}_{f,e}$ 要经过“边 $e$ $\leftrightarrow$ 终端 $t$ $\leftrightarrow$ 异向边 $e'$ $\leftrightarrow$ 竞争流 $g$”？

理解这四层路径的关键，是区分**“找对手的索引顺序”**与**“前向计算的消息流向”**，以及每一层各自承担的物理语义：

1. **图 1（总览对比）：两条通路为何分道扬镳？**  
   同边共享只需看同一物理边 $e$ 上的队友，因此直接沿 `流 g₁ → 路径 P_{g₁} → 边 e` 汇聚；而端口硬件互斥发生在激光终端 $t$ 上，$m^{\rm port}_{f,e}$ 必须经终端 $t$ 拐弯到异向边 $e'$，才能把物理互斥另一侧的竞争流 $g_2$ 纳入视野。

![双通路解耦总览：同边共享与端口异向争用](../figures/dual-pathway-wireframe-overview.png)

2. **图 2（公式索引视角，由外向内找对手）：`边 e → 终端 t → 异向边 e' → 竞争流 g₂`**  
   文档写 `边 e → 终端 t → 边 e' → 流 g` 是站在流 $f$ 正在评估的候选边 $e$ 视角读公式：先查两端硬件 `t ∈ e`，再在共用 `t` 的边里用 `e' ≠ e` 剔除同向队友，最后沿异向边 `e'` 找到真正抢端口的竞争流 `g₂ ≠ f`。

![m^port 公式索引视角：边 e 到终端 t 到异向边 e' 到竞争流 g2](../figures/dual-pathway-wireframe-query.png)

3. **图 3（前向聚合视角，由内向外传消息）：`竞争流 g₂ → 异向边 e' → 终端 t → 边 e → 路径 P_f`**  
   实际前向传播正好反向流动：竞争流 $g_2$ 先把自身备路底气 $\mathbf h_{g_2}$ 压进需求 $\mathbf z_{g_2,e'}$，携异向边状态 $\mathbf x_{e'}$ 经共用终端 $t(\mathbf x_t)$ 汇成 $m^{\rm port}_{f,e}$，最后在第 4 步回融到路径表征 $\mathbf h_{fP}$，让流 $f$ 能按候选路径粒度分辨“走哪条路会撞车、走哪条路可让路绕行”。

![m^port 前向聚合视角：竞争流 g2 到异向边 e' 到终端 t 到边 e 再到路径 Pf](../figures/dual-pathway-wireframe-forward.png)

| 若跳过中间某一层               | 会直接丢失什么信息 / 破坏什么结构？                                                                                           |
| :--------------------- | :------------------------------------------------------------------------------------------------------------ |
| 跳过异向边 $e'$（直连 `t ↔ g`） | 无法通过 $e' \neq e$ 剔除同向队友，导致 $m^{\rm port}$ 与 $m^{\rm share}$ 混杂，且丢失对手链路状态 $\mathbf x_{e'}$（如 PAT/ACTIVE 抢占代价）。 |
| 跳过终端 $t$（直连 `e ↔ e'`）  | 需在所有共端口边之间两两建冲突边使图变稠密，且丢失终端自身硬件指向与跟踪角速度状态 $\mathbf x_t$。                                                      |
| 跳过竞争流 $g_2$（停在 `e'`）   | 只能看到“有异向边抢端口”，看不到对方有没有低代价备路（$\mathbf h_{g_2}$），无法学会跨流主动让路（对应 E5a 摘除 $m^{\rm port}$ 后让路翻转消失）。                  |

### 第 4 步：高阶路径表征与掩码 Softmax 采样

把物理边自身特征与双通路消息汇总回流 $f$ 的每条候选路径 $P$，得到融合上下文的最终路径表征 $\mathbf h_{fP}$，再由共享 Actor 打分并在物理掩码可行集合 $\mathcal U_{n,k}$ 内归一化采样：

$$
\mathbf h_{fP} = \phi_p\!\left(\Big[\mathbf h^{(0)}_{fP};\; \mathbf h_f;\; \operatorname{Pool}_{e \in P}\phi_r\big([\mathbf x_e;\, m^{\rm share}_{f,e};\, m^{\rm port}_{f,e}]\big)\Big]\right),
$$

$$
z_{n,k}(P) = \mathbf w_a^\top\tanh\!\left(\mathbf W_{\rm flow}\mathbf h_{f,n,k} + \mathbf W_{\rm path}\mathbf h_{fP,n,k}\right), \qquad
\pi_\vartheta(u_{n,k}=v \mid o_{n,k}) = \frac{\mathbf 1\{v \in \mathcal U_{n,k}\}\exp z_{n,k}(v)}{\sum_{v' \in \mathcal U_{n,k}}\exp z_{n,k}(v')}.
$$

注：除各条端口绑定候选路径外，流表征 $\mathbf h_{f,n,k}$ 上还接有两个独立输出头，分别给**保持现状（$\mathsf h$）**和**取消在建目标（$\mathsf c$）**打分；$\mathsf h$ 永远在 $\mathcal U_{n,k}$ 中保持可行。

---

## 四、集中式 Critic 的全网图编码结构

Critic 仅在训练阶段启用，负责在随机排列 $\sigma_n$ 抽取**之前**读取轮首全网异构图 $\mathcal H_{n,0}$ 与全网状态 $S_n$，输出团队价值预测 $V_\varphi^\beta(S_n)$：

1. **独立图编码器**：复用 Actor 的原始节点特征定义，但采用独立参数 $\varphi$ 进行全网图编码（不与 Actor 共享参数）；
2. **按节点类型池化 + 全局统计拼接**：分别对全网**业务流节点**与**物理边节点**求均值池化（某类节点为空时取零向量），再与全局节点表征以及三个对数规模特征 $\log(1+|\mathcal F_n|)$、$\log(1+W(t_n))$、$\log(1+O(t_n))$ 拼接；
3. **标量价值输出**：经 MLP 映射输出标量 $V_\varphi^\beta(S_n)$。因为估值发生在抽取 $\sigma_n$ 之前，$V_\varphi^\beta(S_n)$ 天然等于对该状态下均匀随机排列取  期望的团队预期价值。

---

## 五、R3 从决策到训练的完整运行闭环

```mermaid
flowchart TD
    T0["1. 决策时刻 t_n：四步状态结算与候选生成"] --> Critic["2. 轮首图 H_n,0 送入集中 Critic 估 V(S_n)"]
    Critic --> Perm["3. 抽取均匀随机排列 sigma_n"]
    Perm --> Loop["4. 第 k 条流：按临时记录重算 H_n,k 与双通路消息"]
    Loop --> Act["5. 共享 Actor 在物理掩码 U_n,k 内采样动作 u_n,k"]
    Act --> Refresh["6. 更新临时记录：已行动流仅保留选定占用"]
    Refresh -->|"下一条流 k+1"| Loop
    Refresh -->|"全部 K_n 条流选完"| Commit["7. 环境核验并整批提交，推进物理时间 delta t_n"]
    Commit --> Reward["8. 积分计算连续折扣奖励 R_n^beta"]
    Reward --> GAE["9. 片段末算 TD 残差与连续时间 GAE 团队优势"]
    GAE --> Update["10. 逐流 PPO-Clip 更新 Actor，MSE 更新 Critic"]
```

### 闭环中的四个核心实现细节

1. **轮内动态刷新与“已选即锁定”原则**：
   每条流行动并写入临时资源记录后，相关终端指向、链路剩余容量与路径特征即刻刷新，构成 $\mathcal H_{n,k}$。已行动流对外**只传播其实际保留的服务路径与目标路径占用**，其余落选备路不再计为本轮待选需求，从而让后续流拿到精确的残余资源视图。
2. **首版全图重算 vs. 增量重算**：
   首版实现于每次流行动后基于最新快照完整重算图与双通路消息，用于训练、推理与回放核验；增量局部重算留作后续工程加速优化，并以全图结果作为校验基准。
3. **无流事件与仅保持动作**：
   * 若某一时刻网络无在网流（$K_n = 0$），直接跳过选路与 Actor 梯度计算，仅更新 Critic 对该时间段状态的价值估计；
   * 若某流轮到自己时仅有保持 $\mathsf h$ 可行，概率为 $1$、对 Actor 得分梯度为 $0$，仍照常推进至下一流。
4. **连续物理时间 MAPPO 更新公式汇总**：
   采样阶段保存五元组 $(f_{n,k}, o_{n,k}, \mathcal U_{n,k}, u_{n,k}, \log\pi_{\vartheta_{\rm old}})$；更新时固定快照与掩码，重算图嵌入得到新概率比 $\rho_{n,k}(\vartheta)$，在同轮各流间共享团队优势 $\widehat A_n^\beta$ 完成优化：
   $$
   L_{\rm actor}(\vartheta) = \left\langle \sum_{k=1}^{K_n} \min\!\left\{ \rho_{n,k}(\vartheta)\widehat A_n^\beta,\; \operatorname{clip}\big(\rho_{n,k}(\vartheta), 1-\epsilon, 1+\epsilon\big)\widehat A_n^\beta \right\} \right\rangle_{\rm old},
   $$
   $$
   L_{\rm critic}(\varphi) = \left\langle \big(V_\varphi^\beta(S_n) - \widehat V_n\big)^2 \right\rangle_{\rm old}, \qquad
   \widehat V_n = V_{\varphi_{\rm old}}^\beta(S_n) + \widehat A_n^\beta.
   $$

---

## 六、与论文中核心消融对照（R2 / E4 / E5a / E6）的对应关系

| 实验 / 变体                       | 对比 R3 改动了哪一块积木？                                         | 用来验证什么科学问题？                                              |
| :---------------------------- | :------------------------------------------------------ | :------------------------------------------------------- |
| **R2 注意力 MAPPO**              | 把“异构双通路聚合”换成“无关系类型的注意力汇聚”                               | 显式解耦同边共享 $m^{\rm share}$ 与异向争用 $m^{\rm port}$ 是否带来结构性增益？ |
| **E4（R3-Arrival / v9 / v10）** | 替换“均匀随机排列逐流顺序执行”架构                                      | 随机排列顺序相比固定到达顺序、并行协调与集中联合选路在性能与耗时上的优势？                    |
| **E5a（消息消融）**                 | 单独摘除 $m^{\rm share}$ 或 $m^{\rm port}$ 后重训               | 证实绕行让路行为是否确实由 $m^{\rm port}$ 传递竞争流备路上下文驱动？               |
| **E6（平均奖励对照）**                | 把“连续时间折扣 GAE + $V_\varphi^\beta$”换成“平均奖励差分价值 $V_R^\pi$” | 连续物理时间折扣目标在非均匀事件步频下是否更稳定、收敛质量更高？                         |
