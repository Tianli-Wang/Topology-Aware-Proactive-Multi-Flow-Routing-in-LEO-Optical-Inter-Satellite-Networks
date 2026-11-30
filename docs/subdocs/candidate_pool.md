# 状态感知混合候选池：首版实现

2026-11-17。本轮接入非学习策略 `hybrid_pool`，检查候选构造与资源协调。配置为 `configs/hybrid_pool.json`；原六种完整图基线与默认比较组继续保留。

## 候选生成

每次决策从同一原始快照重新构造候选，不读取未来实际业务到达。

| 来源标签 | 生成目标 |
| --- | --- |
| `delay` | 完整当前几何图上的传播距离最短路 |
| `pat` | 最小化传播时延 + a × 并行PAT瓶颈 + b × OFF物理边数 |
| `lifetime` | 最短路1.5倍传播距离内最大化有效寿命 min(L_e) − max(B_e)，且 min(L_e) > max(B_e) + 1秒 |
| `service` / `target` | 保留当前仍可见的服务路径与待建目标 |
| `route_diversity` | 禁止种子路线中的一对节点连接，补充不同节点路线 |
| `terminal_diversity` | 固定节点路线，禁止某个终端对实现，补充不同端口绑定 |
| `resource_fallback` | 联合规划时池内路径全部资源不可行，才在允许的完整图中补一条PAT感知路径 |

B_e 对ACTIVE为0，对PAT为剩余建立时间，对OFF为实际完整PAT时间。整路PAT瓶颈取最大值，不累加并行建立时间。L_e 是预测窗截断寿命；等于H表示窗内未断，不能解释为H时刻必然断链。寿命搜索枚举PAT水平并二分寿命阈值，在各子图求传播最短路以检验绕行约束。

默认总预算8条物理路径，预生成最多7条，留下一个资源补路名额。相同物理路径合并来源标签；相同节点序列默认最多保留2种物理实现，当前服务/目标作为延续状态例外保留。三类结果可能相同，也可能受端口预算截断。先补不同节点路线、再补端口，不强凑8条。1.5倍绕行约束仅作用于寿命类。

## 联合选择与执行

`hybrid_policy.py` 复用集中贪心的虚拟资源账本，按流ID升序规划。根据已接受请求、其他流的服务/目标引用过滤候选。共享同一物理边可复用PAT/ACTIVE；同一终端不能同时绑定不同边。

先建后拆保留旧路，先拆后建只在规划副本中释放本流独占旧引用。真实状态由环境统一仲裁。搜索失败保持现状；正在PAT时KEEP，不因候选刷新取消目标。策略不改写输入快照。

只有池内所有路径都资源不可行时才补路；存在可行候选但分数不优时不额外搜索。它不是跨流组合最优搜索，也不对其他流尚未接受的候选施加假想占用价格。ID顺序可能影响结果。

首版选择器固定使用与 `centralized_greedy` 相同的PAT代理分数和切换迟滞。寿命候选存在不代表选择器必然付出额外建立代价来换取稳定性。剩余数据量尚未加入该评分；短窗滚动优化、MAPPO接入与训练留作后续独立步骤。该分数不等于论文的长期平均全网成本。

## 运行与诊断

项目根目录运行：

```powershell
$env:PYTHONPATH = 'src'
python -m leo_routing simulate --config configs/hybrid_pool.json --policy hybrid_pool --steps 20 --seed 7 --output outputs/hybrid_pool_example
python -m leo_routing compare --config configs/hybrid_pool.json --policies centralized_greedy hybrid_pool --steps 20 --seeds 7 11 --output outputs/hybrid_pool_compare
```

两种策略使用独立同种子环境，比较器校验实际到达指纹。`generate_candidates=false` 仅关闭旧Actor预生成，`hybrid_pool` 自行构造动态池。

每个混合池运行目录额外保存 `candidates.jsonl`：逐步逐流记录来源标签、物理路径、不同节点路线数、候选/可行数量、是否补路、最终动作与请求路径。KEEP的请求路径为空，服务/目标见候选标签。指标标为 `original_snapshot`，基于决策前原始快照；选择评分则随虚拟账本更新，不能将静态指标视为各流规划时的实际PAT成本。

`candidate_pool.py` 负责构造，`hybrid_policy.py` 负责联合选择，`baselines.py` 提供工厂入口，`cli.py` / `experiments.py` 保存诊断。现有环境继续负责物理执行。

## 验证范围

新增可手算测试覆盖三类来源、有效寿命、H截断边界、传播上限、整路PAT安全、端口别名、服务/目标保留、两种协议下的按需补路与快照不变。72星、十对城市、种子7和11、各20步的4次配对验收保存在 `outputs/hybrid_pool_compare_v1`，输入指纹一致。

这些是功能验收。正式性能评价仍需长窗口、多种子、负载/PAT敏感性及生成器/选择器分离消融。
