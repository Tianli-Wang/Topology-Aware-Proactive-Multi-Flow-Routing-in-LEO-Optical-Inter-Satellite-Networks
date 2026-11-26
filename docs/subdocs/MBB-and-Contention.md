# 先建后拆（MBB）、并发容量记账与多流复用/争用解析边界

本文系统整理 [v12 大纲](../Topology-Aware_Proactive_Multi-Flow_Routing_in_LEO_Optical_Inter-Satellite_Networks_v12.md) 第 II-A、II-C、II-F 与 III-E 节的核心物理约束与微观解析边界：包括**三大硬约束的统一记账**、**单边复用闭式积分推导（式(23)–(24)）**、**多跳并行木桶效应算例（式(25)–(26)）**，以及**两流异向争用决策翻转边界（式(27)）**。

> [!NOTE]
> **一句话理解本篇核心**
> 激光网络里“同时建新路保不断链（MBB）”、“多人搭顺风车省 PAT（复用）”与“一个激光头只能指一个方向（互斥）”三者互相拉扯；本篇把这些拉扯写成精确的记账规则与闭式解析边界，作为检验强化学习策略是否真正学会“协同复用”和“主动让路”的硬标尺。

---

## 一、物理层三大硬约束与统一记账口径

每轮逐流选择与整批提交必须同时满足以下三项硬物理约束（表 III 验收要求违例数恒为 $0$）：

### 1. 激光终端异向指向互斥（式(3)）
节点 $i$ 的第 $k$ 号激光终端在同一时刻 $\tau$ 至多被一条物理边占用：

$$
\sum_{e \in \mathcal L_{i,k}} u_e(\tau) \le 1, \qquad u_e(\tau) = \mathbf 1\{q_e(\tau) \neq \mathrm{OFF}\}.
$$

* **地面站单终端硬边界**：由于地面站默认仅有 1 个 GSL 终端，无法同时维持两条星地链路，必须先断开旧 GSL 才能对准新卫星；而具备富余 ISL 终端的星间中继段则可并行建立新路。

### 2. 先建后拆（MBB）资源并集核算（式(12)）
主动切换过渡期间，流 $f$ 的在服路径 $\widetilde P_f^{\rm srv}$ 与并行建链的目标路径 $\widetilde P_f^{\rm tar}$ 同时占用硬件端口，全网被锁定的物理边集合按所有活跃流的**并集**计算：

$$
\mathcal L^{\rm req} = \bigcup_{f \in \mathcal F_n} \big(\widetilde P_f^{\rm srv} \cup \widetilde P_f^{\rm tar}\big).
$$

若同一条物理边被多条路径或新旧路径同时经过，仅锁定一次两端激光终端。

### 3. “提交即预留”的 WDM 并发容量上限（式(15)）
物理边进入 $\mathrm{ACTIVE}$ 后可通过波分复用（WDM）承载至多 $C_e$ 条并发流（默认 $C_{\max} = 4$）。采用“提交即预留”规则，记 $y_{f,e}(\tau) \in \{0,1\}$ 为流 $f$ 是否正在边 $e$ 传输、$\tilde y_{f,e}(\tau) \in \{0,1\}$ 为是否已为目标路径预留该边容量：

$$
\sum_{f \in \mathcal F(\tau)} \max\big\{y_{f,e}(\tau),\ \tilde y_{f,e}(\tau)\big\} \le C_e\, u_e(\tau).
$$

* **关键记账规则（不重复计槽）**：若流 $f$ 的在服路径与目标路径**同时经过同一条边 $e$**，由于 $\max\{1, 1\} = 1$，该流在边 $e$ 上**只占用 1 个容量单位**（见大纲图 4b 中流 C 的示例）。

---

## 二、单链路首达复用期望节省的完整积分推导（式(23)–(24)）

### 1. 确定性 PAT 闭式解推导（式(23)）

设边 $e$ 冷启动需 $\eta_e$ 秒，当前距就绪仅剩 $r_e \in [0, \eta_e]$ 秒。首条可复用新流（假设其余各跳已就绪）的到达间隔 $T_1 \sim \operatorname{Exp}(\bar\lambda_e)$，有效持续复用窗口长度为 $W = W_e^{\rm eff} = \min\{U_e^{\rm ref}, (h_e - \eta_e)^+\}$，截断分界点 $m = \min\{W, r_e\}$。若新流在时刻 $u \in [0, W]$ 到达，等待减少量为 $\eta_e - (r_e - u)^+$，故期望节省为：

$$
S_e^{(1)} = \int_0^W \big[\eta_e - (r_e - u)^+\big]\,\bar\lambda_e e^{-\bar\lambda_e u}\,\mathrm du.
$$

按 $u$ 与 $r_e$ 的大小关系将 $[0, W]$ 拆分为 $[0, m]$ 与 $[m, W]$ 两段积分：

1. **第一段 $u \in [0, m]$**（此时 $u \le r_e$，被积表达式为 $(\eta_e - r_e + u)\bar\lambda_e e^{-\bar\lambda_e u}$）：
   $$
   \begin{aligned}
   I_1 &= \int_0^m (\eta_e - r_e + u)\bar\lambda_e e^{-\bar\lambda_e u}\,\mathrm du \\
       &= (\eta_e - r_e)(1 - e^{-\bar\lambda_e m}) + \Big[-u e^{-\bar\lambda_e u} - \frac{1}{\bar\lambda_e} e^{-\bar\lambda_e u}\Big]_0^m \\
       &= (\eta_e - r_e)(1 - e^{-\bar\lambda_e m}) - m e^{-\bar\lambda_e m} + \frac{1 - e^{-\bar\lambda_e m}}{\bar\lambda_e}.
   \end{aligned}
   $$
2. **第二段 $u \in [m, W]$**：
   * 若 $W \le r_e$，则 $m = W$，区间为空，$I_2 = 0$，总积分 $I_1$ 即为式(23)；
   * 若 $W > r_e$，则 $m = r_e$，此时 $u \ge r_e$ 使得 $(r_e - u)^+ = 0$，故：
     $$
     I_2 = \int_m^W \eta_e \bar\lambda_e e^{-\bar\lambda_e u}\,\mathrm du = \eta_e\big(e^{-\bar\lambda_e m} - e^{-\bar\lambda_e W}\big).
     $$
     将 $I_1 + I_2$ 合并，并利用 $m = r_e \implies -r_e(1 - e^{-\bar\lambda_e m}) - m e^{-\bar\lambda_e m} = -r_e = -r_e(1 - e^{-\bar\lambda_e W}) - m e^{-\bar\lambda_e W}$，即得大纲式(23)：
     $$
     S_e^{(1)} = (\eta_e - r_e)(1 - e^{-\bar\lambda_e W}) + \frac{1 - e^{-\bar\lambda_e m}}{\bar\lambda_e} - m e^{-\bar\lambda_e W}.
     $$

* **退化验证**：当链路已经激活（$r_e = 0 \Rightarrow m = 0$）时，上式退化为 $\eta_e(1 - e^{-\bar\lambda_e W})$，即“省下的冷启动时长 $\times$ 窗口内至少到达一条可复用流的概率”。

### 2. 向随机 PAT 推广（式(24)）
在随机 PAT 下，不同样本的停止时长 $T_e^{\rm stop}$ 与成败标签 $J_e$ 均随机，因此只能在两分支均在窗口内成功就绪的可比事件 $\mathcal E_e(u)$ 上对节省量 $[T_e^{\rm cold}(u) - (T_e^{\rm rem} - u)^+]$ 取条件期望，并对到达密度 $f_{T_1}(u \mid S_n)$ 积分，得到随机算子式(24)。

---

## 三、多跳并行建链的“木桶效应”数值算例（式(25)–(26)）

直接结合大纲表 III 中的最小仿真器验收用例，核对两个核心结论：

### 算例 1：为什么复用了一条边，端到端等待却可能一秒不省？（式(25)）
设路径其余各跳并行建链的最晚就绪时间（瓶颈）为 $M = 10\text{ s}$，待复用边 $e$ 冷启动需 $\eta_e = 8\text{ s}$，流 B 到达时该边仅剩 $r_{B,e} = 2\text{ s}$：
* 若重新冷启动：$T_B^{\rm cold} = \max\{\eta_e, M\} = \max\{8, 10\} = 10\text{ s}$；
* 若复用边 $e$：$T_B^{\rm reuse} = \max\{r_{B,e}, M\} = \max\{2, 10\} = 10\text{ s}$；
* 端到端净节省：$\Delta T_B = 10 - 10 = \mathbf{0\text{ s}}$！

**结论**：只有当 $\eta_e > M$ 且 $r_{B,e} < \eta_e$（即待复用边原本就是路径的慢跳瓶颈）时，局部复用才能真正转化为端到端接入加速。

### 算例 2：关键终端被占时，“同边共享” vs “异向改指”（式(26)）
设路径其余各跳瓶颈 $M = 1\text{ s}$。关键终端正被占用：若强行改指新邻星，需先等终端释放 $T_{\rm port}^{\rm wait} = 6\text{ s}$，再冷启动新边 $\eta_{\rm new} = 4\text{ s}$；若同边共享（边上已有残余容量 $T_{\rm slot}^{\rm wait} = 0\text{ s}$ 且该边已就绪 $r_{B,e} = 0\text{ s}$）：
* **同边共享**：$T_B^{\rm share} = \max\{1, 0, 0\} = \mathbf{1\text{ s}}$；
* **异向改指**：$T_B^{\rm repoint} = \max\{1, 6 + 4\} = \mathbf{10\text{ s}}$；
* **时间优势**：$\Delta T_B^{\rm port} = 10 - 1 = \mathbf{9\text{ s}}$。

---

## 四、两流异向争用翻转边界与 E0/E5a 扫描标尺（式(27)）

### 1. 等待差公式推导
设流 A 首选耗时 $r$，从 B 决策起 A 还需占用该终端 $q > 0$ 秒；若 A 主动绕行则需 $r + \delta$（$\delta > 0$）。流 B 若拿不到该终端，可原地等 $q$ 秒或走额外多等 $d > 0$ 秒的备路：
* **若 A 坚持首选**：A 等待 $r$；在异向争用下，B 被阻塞，必选 $\min(q, d)$ 策略，额外多等 $\min(q, d)$；而在同边共享下，B 不被端口阻塞，无额外端口等待；
* **若 A 主动绕行让路**：A 多花 $\delta$ 秒（等待 $r + \delta$），B 立即拿到端口无额外等待。

两方案总接入等待（流秒）相减 $\Delta J_{\rm wait} = J_{\rm wait}(A^{\rm A-首选}) - J_{\rm wait}(A^{\rm A-绕行})$，即得式(27)：

$$
\Delta J_{\rm wait} = -\delta + \begin{cases}
0, & \text{同边共享}\,(i-j),\\
\min(q, d), & \text{异向竞争}\,(i-j\text{ 与 }i-k).
\end{cases}
$$

### 2. E0 / E5a 实验参数扫描对照表

大纲第 VI-D 节 E5a 设定 $\delta = 2\text{ s}$、$q = 6\text{ s}$（满足严格翻转条件 $q > \delta$），扫描 $d \in \{0.5, 1, 2, 3, 5, 8\}\,\mathrm{s}$：

| 流 B 备路代价 $d$ | $\min(q, d)$（$q = 6\text{ s}$） | $\Delta J_{\rm wait} = -\delta + \min(q, d)$ | 全局最优决策（期望 A 绕行行为） |
| :--- | :--- | :--- | :--- |
| $0.5\text{ s}$ | $0.5\text{ s}$ | $-1.5\text{ s} < 0$ | **A 坚持首选**（B 走低代价备路更划算） |
| $1.0\text{ s}$ | $1.0\text{ s}$ | $-1.0\text{ s} < 0$ | **A 坚持首选** |
| **$2.0\text{ s}$（翻转边界 $d = \delta$）** | $2.0\text{ s}$ | **$0\text{ s}$** | **无差异临界点（理论翻转中点）** |
| $3.0\text{ s}$ | $3.0\text{ s}$ | $+1.0\text{ s} > 0$ | **A 主动绕行让路** |
| $5.0\text{ s}$ | $5.0\text{ s}$ | $+3.0\text{ s} > 0$ | **A 主动绕行让路** |
| $8.0\text{ s}$ | $6.0\text{ s}$（被 $q$ 截断） | $+4.0\text{ s} > 0$ | **A 主动绕行让路**（B 宁可原地等 6 s 也不走 8 s 备路） |

当在 E5a 消融中移除异向争用消息 $m^{\rm port}$ 后，A 无法感知 $d$ 的变化，上述随 $d$ 跨越 $2\text{ s}$ 的翻转曲线便会消失，从而直接验证结构设计的因果归因。
