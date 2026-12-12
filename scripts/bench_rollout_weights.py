"""在 Linux 上隔离测量一次模型广播到全部采样进程的耗时，不运行仿真。"""
import argparse
import multiprocessing as mp
from statistics import median
from time import perf_counter

import torch

from leo_routing.learning.hetero_model import build_actor_critic
from leo_routing.learning.parallel import _RolloutWeights, _raise_nofile_limit


def receive(conn):
    """与正式采样一致，等待消息、解包并载入私有模型，再向主进程确认完成。"""
    model = build_actor_critic()
    conn.send(True)
    while (payload := conn.recv()) is not None:
        state = payload.unpack() if isinstance(payload, _RolloutWeights) else payload
        model.load_state_dict(state)
        # 用实际参数首元素校验每轮均读到了新权重，完整精度由单元测试覆盖。
        conn.send(next(model.parameters()).flatten()[0].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if min(args.workers, args.pairs) < 1:
        parser.error("进程数和配对次数必须为正数")
    # 仅基准使用 Linux fork，避开重复加载 Python 的开销。进程启动前不初始化 CUDA。
    ctx = mp.get_context("fork")
    torch.set_num_threads(1)
    _raise_nofile_limit()
    conns, workers = [], []
    try:
        for _ in range(args.workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=receive, args=(child,), daemon=True)
            proc.start()
            child.close()
            conns.append(parent)
            workers.append(proc)
        for conn in conns:
            conn.recv()
        model = build_actor_critic()
        times = {"original": [], "packed": []}
        # 交替两种实现的先后顺序。强制复制旧版 CPU 参数以模拟从 GPU 回传的新存储。
        for index in range(2 * args.pairs):
            mode = ("original", "packed", "packed", "original")[index % 4]
            with torch.no_grad():
                next(model.parameters()).fill_(index)
            start = perf_counter()
            payload = (_RolloutWeights.capture(model) if mode == "packed" else
                       {k: v.clone() for k, v in model.state_dict().items()})
            for conn in conns:
                conn.send(payload)
            for conn in conns:
                if not conn.poll(120) or conn.recv() != index:
                    raise RuntimeError("接收权重超时或版本不一致")
            times[mode].append(perf_counter() - start)
            print(mode, times[mode][-1], flush=True)
        print("各方案中位秒数", {k: median(v) for k, v in times.items()})
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except OSError:
                pass
            conn.close()
        for proc in workers:
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__ == "__main__":
    main()
