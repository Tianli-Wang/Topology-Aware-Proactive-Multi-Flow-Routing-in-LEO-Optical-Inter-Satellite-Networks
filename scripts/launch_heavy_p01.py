"""在服务器项目根目录将 Heavy 基线对照登记为两条独立 Studio 队列。"""
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

# 使用上一轮同一份 BC 和物理场景，每张卡各自有一个零惩罚、FP32 读出的参考组。
# 每种变化只与同卡参考比较，禁止把两张不同型号的卡当作两次独立训练重复。
ROOT = Path("outputs/heavy-p01-1212").resolve()
SOURCE = Path("outputs/gnn-reward-1212/w0.json")
ARMS = {
    4: {"ref": {}, "amp": {"critic_readout_fp32": False},
        "pool": {"advantage_mode": "pooled"}, "rms": {"advantage_mode": "history_rms"}},
    5: {"ref": {}, "w05": {"train_switch_weight": 0.05},
        "slow": {"actor_encoder_lr_scale": 0.1}, "freeze": {"actor_encoder_lr_scale": 0.0}},
}


def main():
    # 所有子进程都通过 Studio 运行，排队中的评估也要登记。实验源码使用独立快照。
    # 星座加载器以源码目录为基准找 CSV，训练和评估必须同时具备相同的站点与业务表。
    scenario = json.loads(SOURCE.read_text(encoding="utf8"))["scenario"]
    for key in ("ground_stations_file", "traffic_pairs_file"):
        relative = Path(scenario[key])
        source = SOURCE.parent / relative
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        if source.read_bytes() != target.read_bytes():
            raise ValueError(f"场景文件不一致 {target}")
    for gpu, arms in ARMS.items():
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES=str(gpu),
                   CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        previous = None
        for seed in (7, 17, 42):
            prefix = f"hp01b-1212-g{gpu}-s{seed}"
            jobs = []
            checkpoints = []
            for name, changes in arms.items():
                raw = json.loads(SOURCE.read_text(encoding="utf8"))
                cfg = raw["training"]
                cfg.update(train_switch_weight=0., critic_readout_fp32=True,
                           advantage_mode="legacy", actor_encoder_lr_scale=1.)
                cfg.update(changes)
                cfg["seed"] = seed
                output = ROOT / f"{prefix}-{name}"
                config = output.with_suffix(".json")
                with config.open("x", encoding="utf8") as stream:
                    json.dump(raw, stream, indent=2)
                jobs.append((name, 64, ["command", sys.executable, "-u", "-m",
                    "leo_routing.experiment.phase3", "train", "--method", "hetero_mappo",
                    "--config", str(config), "--output", str(output), "--workers", "64",
                    "--seed", str(seed), "--updates", "30", "--checkpoint-updates", "10", "20",
                    "--phase-stride-s", "30", "--device", "cuda", "--require-cpp"]))
                for step in (10, 20, 30):
                    path = output / ("checkpoint.pt" if step == 30 else f"update-{step:04d}.pt")
                    checkpoints.extend(["--checkpoint", f"{name}_{step}={path}"])
            # 每个训练种子单独复用同一组业务到达，关闭评估期计算时延，保留 BC 固定锚点。
            jobs.append(("eval", 24, ["eval", "--mode", "none", "--config", str(SOURCE),
                         "--checkpoint", "bc=" + cfg["init_bc_checkpoint"], *checkpoints,
                         "--until", "600", "--max-steps", "60000", "--order-seeds", "17",
                         "--seeds", "201", "202", "203", "204", "205"]))
            for name, workers, args in jobs:
                job = f"{prefix}-{name}"
                # 分卡绑定不同的 CPU 核心，避免两个采样池挤在同一个核上。
                cores = "128-191" if gpu == 4 else "192-255"
                cmd = ["taskset", "-c", cores, sys.executable, "scripts/studio_simulation.py",
                       "--job", job, "--name", f"Heavy P01 GPU{gpu} seed{seed} {name}",
                       "--workers", str(workers)]
                if previous:
                    cmd.extend(["--wait-job", previous])
                with (ROOT / f"{job}.log").open("x") as log:
                    subprocess.Popen(cmd + args, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                previous = job


if __name__ == "__main__":
    main()
