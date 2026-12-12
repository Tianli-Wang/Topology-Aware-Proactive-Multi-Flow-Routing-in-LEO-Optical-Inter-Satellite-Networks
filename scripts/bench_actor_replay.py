"""回放真实局部图，比较逐流 C++ 与 CUDA 合批的延迟，供判断跨进程推理是否值得开发。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from leo_routing.learning import batching, parallel, trainer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load(args.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    cfg = trainer.TrainConfig(**ckpt["config"])
    if cfg.arch != "r3_hetero" or cfg.btrdr_residual_prior:
        raise ValueError("本基准针对不带残差先验的标准 R3 模型")
    torch.manual_seed(cfg.seed)
    model = parallel.build_actor_critic(hidden_dim=cfg.hidden_dim).eval()
    model.load_state_dict(ckpt["model_state"])
    gpu = deepcopy(model).cuda()
    raw = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    env = parallel.build_env_from_raw(cfg.seed, raw)
    parallel._warmup_env_with_btrdr(env, cfg.warmup_seconds, cfg.order_seed, cfg.use_lookahead)
    # 仅回放已作出的决策，绝不在同一环境中提前计算后续流的动作。
    rollout = trainer.collect_rollout(env, model, 16, cfg)
    samples = [s for event in rollout.flow_samples for s in event
               if batching.is_trainable_actor_sample(s)]
    print("显卡", torch.cuda.get_device_name(), "可回放样本", len(samples), flush=True)
    if len(samples) < 64:
        raise RuntimeError("样本不足 64，无法比较满批")

    for size in (16, 32, 64):
        times = []
        max_error = 0.0
        # 循环选择不同局部图，前两批只预热。同步回传 logits 后计时，避免漏掉异步内核。
        for i in range(22):
            batch = [samples[(i * size + j) % len(samples)] for j in range(size)]
            start = perf_counter()
            reference = [model._try_cpp_actor_logits(s.graph, s.flow_index) for s in batch]
            cpu_done = perf_counter()
            chunks = batching._prepare_actor_chunks_cpu(batch, chunk_size=size)
            packed = perf_counter()
            chunk, = batching._move_actor_chunks(chunks, torch.device("cuda"))
            logits = batching._forward_actor_chunk_masked_logits(gpu, chunk)[0].cpu()
            done = perf_counter()
            if i >= 2:
                times.append((cpu_done - start, packed - cpu_done, done - packed, done - cpu_done))
            # 动作数可变，只比较每条流的合法槽位。C++ 和 GPU 的浮点累加次序可能不同。
            for row, ref, sample in zip(logits, reference, batch):
                if ref is None:
                    raise RuntimeError("C++ Actor 未启用")
                actual = row[:len(sample.mask)][sample.mask]
                expected = ref[sample.mask]
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
                max_error = max(max_error, (actual - expected).abs().max().item())
        # CPU 统计是单核顺序耗时，不能当成 64 个环境并行时的墙钟耗时。
        print(size, "单核串行、拼图、传输及前向、合批总耗时中位数(ms)",
              [round(median(col) * 1000, 3) for col in zip(*times)],
              "合法槽最大绝对误差", max_error, flush=True)


if __name__ == "__main__":
    main()
