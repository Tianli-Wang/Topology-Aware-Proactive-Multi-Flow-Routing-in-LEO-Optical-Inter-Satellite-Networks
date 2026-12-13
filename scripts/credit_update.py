"""P0 逐流信用诊断。只在副本上更新 Actor，不覆盖冻结模型和正式训练器。"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import pickle
import random
from statistics import mean

import torch
from leo_routing.learning import batching, parallel, trainer
from probe_heavy_learning import ROOT, execute

ARMS = ("team", "scale", "cf", "rank")


def clipped(ratio, advantage, eps):
    """PPO 下界，负优势同样按最小值截断。"""
    return torch.minimum(ratio*advantage, ratio.clamp(1-eps, 1+eps)*advantage)


def paired_loss(logp, old, gain, mode, eps):
    """仅给占用、绕路两个动作分配相对信用。其他动作仍由原团队目标更新。

    gain 为占用成本减绕路成本，正数鼓励绕路。把未观测的其他动作排除在
    条件基准之外，保留这一对在原策略中的联合概率质量，不虚构其他动作价值。
    """
    delta = max(-1., min(1., gain/20.))
    if mode == "rank":
        return abs(delta)*torch.nn.functional.softplus((logp[0]-logp[1])*(1 if delta>0 else -1))
    assert mode == "cf"
    utility = old.new_tensor([0., delta])
    adv = utility - torch.softmax(old, dim=0).dot(utility)
    return -old.exp().dot(clipped((logp-old).exp(), adv, eps))


def prepared(folder, item, gains):
    """读取可信任务的采样图。保存窗口内全量优势统计，背景事件只取固定序号。"""
    with (folder/(item["id"]+".samples")).open("rb") as stream:
        records, adv = pickle.load(stream)
    std = adv.std(unbiased=False)
    norm = (adv-adv.mean())/(std+1e-8) if std > 1e-8 else adv
    blocks, target = [], None
    for event, samples, idx in records:
        for start in range(0, len(samples), 32):
            part = samples[start:start+32]
            chunk, = batching._prepare_actor_chunks_cpu(part, chunk_size=32)
            old = torch.tensor([s.old_log_prob for s in part])
            blocks.append((chunk, old, len(samples), float(adv[event]), float(norm[event])))
        if idx is not None:
            sample = samples[idx]
            target, = batching._prepare_actor_chunks_cpu([sample], chunk_size=1)
    assert target is not None
    return dict(id=item["id"], seed=item["seed"], gain=mean(gains), futures=gains,
                slots=item["hit"]["slots"], sample=item["hit"]["sampled"],
                ms=float(adv.square().mean()), blocks=blocks, events=len(records), target=target)


def pair_logp(model, case):
    logits, _, masks = batching._forward_actor_chunk_masked_logits(model, case["target"])
    assert all(masks[0, j] for j in case["slots"])
    return logits[0].log_softmax(0)[list(case["slots"])]


def vector(params):
    return torch.cat([torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten()
                      for p in params]).detach().clone()


@torch.no_grad()
def snapshot(model, cases):
    """记录全动作空间下的概率和二选一分差；保留第三动作的实际选择。"""
    result = {}
    for c in cases:
        logits, _, _ = batching._forward_actor_chunk_masked_logits(model, c["target"])
        lp = logits[0].log_softmax(0)
        a,b = c["slots"]
        best = int(lp.argmax())
        result[c["id"]] = dict(margin=float(lp[b]-lp[a]), probs=lp[[a,b]].exp().tolist(),
                               action=0 if best == a else 1 if best == b else -1)
    return result


def train_arm(raw, spec, directory, source, cases, key, arm, pilot):
    """所有组使用同一数据、排列、学习率及新 Adam 状态，分离标准化和附加信用目标。"""
    cfg = raw["training"]
    path = ROOT/f"hp01b-1212-g5-s{key[4:]}-slow"/"checkpoint.pt"
    model = trainer.load_policy(path, device="cpu").model.eval()
    params, _ = trainer.split_actor_critic_params(model)
    groups = parallel._actor_groups(model, params, cfg["actor_encoder_lr_scale"])
    for group in groups:
        group["lr"] = cfg["learning_rate"]*group["lr_scale"]
    optimizer = torch.optim.Adam(groups, lr=cfg["learning_rate"])
    data = [prepared(source, x, gains) for x,gains in cases if x["key"] == key]
    data.sort(key=lambda c:c["seed"])
    train = data[:-1] if pilot else [c for c in data if c["seed"] < 1049]
    valid = data[-1:] if pilot else [c for c in data if c["seed"] >= 1049]
    assert train and valid
    # 统一分母只由拟合集计算，不使用盲测数据；保留原有效事件等权。
    scale = max(1e-8, math.sqrt(mean(c["ms"] for c in train)))
    states = [snapshot(model, data)]
    for c in data:
        c["old"] = pair_logp(model,c).detach()
    logs = []
    rng = random.Random(711)
    eps = cfg["clip_epsilon"]
    for epoch in range(1 if pilot else cfg["epochs"]):
        rng.shuffle(train)
        for start in range(0,len(train),8):
            batch = train[start:start+8]
            optimizer.zero_grad(set_to_none=True)
            error, cut, total = 0., 0, 0
            for c in batch:
                for chunk, old, n, raw_adv, normalized in c["blocks"]:
                    lp, entropy = batching._forward_actor_chunk(model, chunk)
                    error = max(error, float((lp.detach()-old).abs().max()))
                    ratio = (lp-old).exp()
                    cut += int(((ratio.detach()-1).abs()>eps).sum())
                    total += len(old)
                    weight = normalized if arm == "team" else raw_adv/scale
                    obj = clipped(ratio, weight, eps).sum()/n
                    # 每个窗口等权；熵项也在事件内平均，四组口径相同。
                    loss = -(obj + cfg["entropy_coefficient"]*entropy.mean())/(c["events"]*len(batch))
                    loss.backward()
            if not logs:
                assert error < .001, (key, arm, error)
            team = vector(params)
            if arm in ("cf","rank"):
                for c in batch:
                    aux = paired_loss(pair_logp(model,c), c["old"], c["gain"], arm, eps)
                    (0.1*aux/len(batch)).backward()
            combined = vector(params)
            extra = combined-team
            before = snapshot(model,batch)
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            after = snapshot(model,batch)
            logs.append(dict(epoch=epoch+1, max_logp_change=error, ppo_clip=cut/total,
                             grad_norm=float(norm), grad_after_clip=float(vector(params).norm()),
                             team_norm=float(team.norm()), extra_norm=float(extra.norm()),
                             cosine=float(torch.nn.functional.cosine_similarity(team,extra,dim=0))
                             if extra.norm()>0 else None, before=before, after=after))
        states.append(snapshot(model,data))
    # 单独保存推理用权重；不继承旧训练器优化器状态，不能当作正式续训断点。
    tag = f"{key}-{arm}"
    saved = torch.load(path,map_location="cpu",weights_only=True)
    torch.save({**{k:saved[k] for k in ("config","environment","scenario") if k in saved},
                "model_state":model.state_dict()},directory/(tag+".pt"))
    check = trainer.load_policy(directory/(tag+".pt"),device="cpu").model.eval()
    assert snapshot(check,valid) == snapshot(model,valid)
    return dict(id=tag, arm=arm, key=key, scale=scale, updates=logs, states=states,
                train=[c["id"] for c in train], test=[c["id"] for c in valid],
                gains={c["id"]:c["futures"] for c in data})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    labels = defaultdict(dict)
    for z in json.loads((args.replay/"result.json").read_text()):
        labels[z["case"]][z["trial"]] = z
    cases = []
    for item in json.loads((args.source/"result.json").read_text()):
        if item["hit"]:
            futures = labels[item["id"]]
            expected = 1 if args.pilot else (3 if item["seed"]<1049 else 5)
            assert len(futures)==len({z["digest"] for z in futures.values()})==expected
            cases.append((item,[futures[j]["gain"] for j in range(expected)]))
    tasks = [(args.source,cases,key,arm,args.pilot) for key in ("slow7","slow17") for arm in ARMS]
    execute(args, train_arm, tasks, full=False)
