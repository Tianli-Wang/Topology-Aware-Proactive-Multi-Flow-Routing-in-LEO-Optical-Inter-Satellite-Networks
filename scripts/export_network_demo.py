"""生成全图演示的教学前向记录。项目根目录下设置 PYTHONPATH=src 后运行。

只做 CPU 张量计算，不启动仿真或训练。默认将 JSON 打印到标准输出，
指定 --embed 可替换同仓 HTML 内的数据块，页面无需 Python 或在线服务。
"""
import argparse
import json
import math
from pathlib import Path

import torch
from leo_routing.learning.graph import HeteroGraphInput
from leo_routing.learning.hetero_model import HeteroFlowActorCritic, apply_peer_and_hierarchical_logits

log = math.log1p
T = torch.tensor


def tiny_graph(second=False):
    """把每条候选压缩到关键一跳，忽略无关几何量。终端 0 是互斥资源。"""
    flow = torch.zeros(2, 20)
    for i, rate in enumerate([800000, 2000000]):
        flow[i, [0, 1, 2, 4, 8, 9, 15, 16]] = T(
            [1., log(rate) / 20, log(15 if i == 0 else 25), 1., 1., 1.,
             (1 if i else 2) / 8, log(2)]
        )
    # P、Q 属于甲，R 属于乙。P 和 R 是不同物理边，共用终端 0。
    path = torch.zeros(3, 18)
    path[:, [0, 1, 2, 5, 6, 7, 8, 9, 10, 14]] = T(
        [.1, .1, .00334, 1., 1., 1., log(2), log(3), 1., 1.]
    )
    path[2, 17] = 1
    edge = torch.zeros(3, 18)
    edge[:, [0, 5, 6, 10, 11, 12, 14, 15]] = T([1., 1., .1, 1., 1., 1., log(2), 1.])
    term = torch.zeros(5, 7)
    term[:, 4] = 1
    demand = torch.zeros(3, 6)
    demand[:, 2] = 1
    demand[2, 5] = 1
    if second:
        # 甲预留 Q，目标正在建立。移除已决甲的候选，保留在建占用和乙的 R。
        flow[0, [7, 11, 12, 13, 14, 15, 16, 17]] = T([1., 1., 1., log(2), log(3), 0., 0., log(17)])
        edge[1, [0, 1, 4, 9, 10, 17]] = T([0., 1., 2/300, .25, .75, log(17)])
        term[2:4, [0, 5, 6]] = T([1., log(17), .25])
        demand[1] = T([0., 1., 0., log(17), 0., 0.])
    return HeteroGraphInput(
        flow_features=flow, path_features=path[2:] if second else path,
        edge_features=edge, terminal_features=term,
        global_features=T([0., 1., log(300), 0., 1., 0., 1., log(2), log(2), 0.]),
        flow_ids=(0, 1), actions=((), ()), has_cancel=(second, False),
        path_owner_flow=T([1] if second else [0, 0, 1]),
        path_action_slot=T([1] if second else [1, 2, 1]),
        pe_path_idx=torch.arange(1 if second else 3),
        pe_edge_idx=T([2] if second else [0, 1, 2]),
        pe_demand_idx=T([1] if second else [0, 1, 2]),
        pe_features=T([[0., 1., 1., 1.]] * (1 if second else 3)),
        demand_flow_idx=T([0, 1] if second else [0, 0, 1]),
        demand_edge_idx=T([1, 2] if second else [0, 1, 2]),
        demand_features=demand[1:] if second else demand,
        edge_terminal_idx=T([[0, 1], [2, 3], [0, 4]]), flow_counts=(2, 2, 0),
        critic_bw_flow_features=T([[0., log(15), 0., 1.], [0., log(25), 0., 1.]]),
    )


@torch.no_grad()
def record():
    """保留模型真实输出；只提取每层首个样本的前几个通道，避免把权重写入文档。"""
    torch.manual_seed(17)
    m = HeteroFlowActorCritic(
        enable_peer_opp_head=True, peer_opp_dim=13, enable_critic_bw_head=True,
        peer_opp_bw_prior_scale=1., enable_hierarchical_head=True,
        hier_route_bias_init=(-3.5, 3., 2., -2.5, .5, -1.), center_expiring_peer_opp=True,
    ).eval()
    # 演示有意把“同伴全部候选受阻”权重设为负值，便于观察改选；并非训练所得。
    m.actor_peer_head.linear.weight[0, 3] = -1.2
    g = tiny_graph()
    layers, values, hooks = {}, {}, []

    def watch(key, module):
        def save(_, inputs, out):
            # 各行从底向上显示输入、非线性激活后隐藏值和线性输出。
            x = inputs[0]
            if len(x):
                layers[key] = [z[0, :5].tolist() for z in (x, module[:2](x), out)]
        hooks.append(module.register_forward_hook(save))

    for prefix, encoder in [('a', m.actor_encoder), ('v', m.critic_encoder)]:
        for k, attr in zip(('p0','edge','flow','z','rel','share','port','res','path'),
                           ('path_init','edge_init','phi_f','phi_z','phi_d','phi_s','phi_c','phi_r','phi_p')):
            watch(prefix+k, getattr(encoder, attr))
    for key, module in [('base', m.actor_keep_head), ('context', m.actor_keep_ctx_head),
                        ('project', m.actor_keep_act_proj), ('peerMLP', m.actor_peer_head.mlp)]:
        watch(key, module)
    for key, module in [('self', m.critic_flow_self_head), ('comp', m.critic_flow_comp_head),
                        ('bwH', m.critic_bw_flow_head), ('globalH', m.critic_head)]:
        watch(key, module)
        hooks.append(module.register_forward_hook(
            lambda mod, inp, out, k=key: values.update({k: out.flatten().tolist()})))
    # 轮首先估值；演示最后展示此结果，不使用动作后的图重新估值。
    total = m.value(g).item()
    assert abs(total - sum(map(sum, values.values()))) < 1e-5
    steps = []
    for i, graph in enumerate([g, tiny_graph(True)]):
        keep, _, paths, u = m.score_all_actions(graph)
        raw = torch.cat([keep[i:i+1], paths[graph.path_owner_flow == i]])
        peer = torch.zeros(len(raw), 13)
        peer[1:, 8] = 1
        if not i:
            # P 占用甲乙共用终端 17 秒，乙唯一候选丢失；Q 不影响乙。
            peer[1, [1, 2, 3, 4, 10]] = T([log(17), 1., 1., 1., .6])
            peer[2, 10] = .1
        else:
            # 对乙，甲已经做出决策，未决同伴集合为空。
            peer[1, 10] = 0.
        mask = torch.ones(len(raw), dtype=torch.bool)
        scores = apply_peer_and_hierarchical_logits(m, raw, mask, False, graph.flow_features[i], peer)
        delta = m.actor_peer_head(peer)
        prob = scores.softmax(0)
        steps.append(dict(raw=raw.tolist(), delta=delta.tolist(), scores=scores.tolist(), prob=prob.tolist()))
        if not i:
            for h in hooks:
                h.remove()
            layers['score'] = [[], torch.tanh(u[0, :5]).tolist(), paths[:1].tolist()]
            # 同伴头第一行是 KEEP 的零向量，神经元展示改为 P。
            layers['peerMLP'] = [z[1, :5].tolist() for z in
                                 (peer, m.actor_peer_head.mlp[:2](peer), m.actor_peer_head.mlp(peer))]
    return dict(layers=layers, values=values, total=total, steps=steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embed', action='store_true')
    args = parser.parse_args()
    result = record()
    if args.embed:
        # 文本所描述的动作依赖此样例顺序。参数变化导致动作翻转时，应先修订讲解。
        a, b = result['steps']
        assert a['raw'][1] >= a['raw'][2] and a['scores'][2] > a['scores'][1]
        assert a['prob'][0] < .5 and b['prob'][0] < .5
        file = Path(__file__).resolve().parents[1] / 'docs/figures/hetero-mappo-network.html'
        src = file.read_text(encoding='utf-8')
        marker = '<script id="example" type="application/json">'
        before, rest = src.split(marker)
        _, after = rest.split('</script>', 1)
        file.write_text(before + marker + json.dumps(result, separators=(',', ':')) +
                        '</script>' + after, encoding='utf-8')
    else:
        print(json.dumps(result))
