#!/usr/bin/env bash
# qx-server 大规模 Phase 3 仿真启动脚本（NUMA 绑定 + PCI_BUS_ID GPU 锁定 + 单线程 BLAS/PyTorch 限流）
# 用法示例：
#   GPU_ID=4 NUMA_NODE=1 WORKERS=48 bash scripts/run_phase3_server.sh medium
# 可选环境变量：
#   OUT_ROOT=...                  自定义输出根目录（默认带时间戳与进程 PID，防止多路并发启动撞目录）
#   NUMA_MEM_POLICY=preferred     NUMA 内存分配策略：preferred（优先本节点，默认）或 membind（严格本节点）
#   RUN_COMPUTE_DELAY=1           启用 Main-Perf 计入计算延迟对照评估
#   RUN_PROTO_ORDER=1             启用 Proto-Order（Seq-Arrival / Joint-Clip / Parallel-Arb / Cent-Joint）训练与评估

set -euo pipefail

TIER="${1:-medium}"
GPU_ID="${GPU_ID:-4}"
NUMA_NODE="${NUMA_NODE:-1}"
# 默认采用 preferred 内存策略，避免某节点 page cache 未回收时严格 membind 误触 OOM
NUMA_MEM_POLICY="${NUMA_MEM_POLICY:-preferred}"
WORKERS="${WORKERS:-32}"
EVAL_WORKERS="${EVAL_WORKERS:-30}"
SEEDS="${SEEDS:-7 17 42 73 101}"
RUN_COMPUTE_DELAY="${RUN_COMPUTE_DELAY:-1}"
RUN_PROTO_ORDER="${RUN_PROTO_ORDER:-1}"
CONFIG="configs/v12_phase3_mega_${TIER}.json"
# 支持外部覆写 OUT_ROOT；默认拼入 _p$$，避免多路同时启动写入同一目录
OUT_ROOT="${OUT_ROOT:-outputs/phase3_${TIER}_$(date +%Y%m%d_%H%M%S)_p$$}"

# 强制按 PCIe 总线顺序编号 GPU，确保 GPU_ID 与 nvidia-smi 编号一致（避免 PyTorch 默认 FASTEST_FIRST 漂移）
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

RUN_PREFIX=""
if command -v numactl >/dev/null 2>&1; then
  if [ "${NUMA_MEM_POLICY}" = "membind" ]; then
    # 严格绑定 CPU 与内存到指定 NUMA 节点
    RUN_PREFIX="numactl --cpunodebind=${NUMA_NODE} --membind=${NUMA_NODE}"
  elif [ "${NUMA_MEM_POLICY}" = "preferred" ]; then
    # 绑定 CPU 到指定 NUMA 节点，优先使用本地内存并在不足时允许跨节点回退
    RUN_PREFIX="numactl --cpunodebind=${NUMA_NODE} --preferred=${NUMA_NODE}"
  else
    echo "错误：不支持的 NUMA_MEM_POLICY=${NUMA_MEM_POLICY}（仅支持 preferred 或 membind）" >&2
    exit 1
  fi
fi

echo "=== Phase 3 服务器运行配置 ==="
echo "Tier=${TIER} | Config=${CONFIG} | GPU=${GPU_ID} | CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} | NUMA=${NUMA_NODE} (${NUMA_MEM_POLICY}) | Workers=${WORKERS}"
echo "Output Root=${OUT_ROOT}"
df -h /dev/shm || true
mkdir -p "${OUT_ROOT}"

# 0) 吞吐与显存基准校验（强制要求 C++17 btrdr_search 扩展已加载）
${RUN_PREFIX} python -m leo_routing.experiment.phase3 benchmark \
  --config "${CONFIG}" --workers "${WORKERS}" --device cuda --require-cpp \
  | tee "${OUT_ROOT}/benchmark.json"

# 1) Main-Perf 多种子训练与 600s 配对评估
for SEED in ${SEEDS}; do
  for METHOD in hetero_mappo attn_mappo wo_port grouting dga_ies; do
    OUT_DIR="${OUT_ROOT}/train/${METHOD}/seed_${SEED}"
    echo "--- Training ${METHOD} (seed=${SEED}) -> ${OUT_DIR} ---"
    ${RUN_PREFIX} python -m leo_routing.experiment.phase3 train \
      --config "${CONFIG}" \
      --method "${METHOD}" \
      --seed "${SEED}" \
      --workers "${WORKERS}" \
      --device cuda \
      --require-cpp \
      --output "${OUT_DIR}"
  done

  ${RUN_PREFIX} python -m leo_routing.experiment.phase3 eval \
    --config "${CONFIG}" \
    --output "${OUT_ROOT}/eval/train_seed_${SEED}" \
    --workers "${EVAL_WORKERS}" \
    --until 600.0 \
    --require-cpp \
    --seeds 201 202 203 204 205 \
    --order-seeds 17 29 43 \
    --checkpoint "hetero_mappo=${OUT_ROOT}/train/hetero_mappo/seed_${SEED}/checkpoint.pt" \
    --checkpoint "attn_mappo=${OUT_ROOT}/train/attn_mappo/seed_${SEED}/checkpoint.pt" \
    --checkpoint "wo_port=${OUT_ROOT}/train/wo_port/seed_${SEED}/checkpoint.pt" \
    --checkpoint "grouting=${OUT_ROOT}/train/grouting/seed_${SEED}/checkpoint.pt" \
    --checkpoint "dga_ies=${OUT_ROOT}/train/dga_ies/seed_${SEED}/checkpoint.pt"

  # 2) 计入整轮计算延迟对照评估（按实测解码耗时推进物理事件）
  if [ "${RUN_COMPUTE_DELAY}" = "1" ]; then
    ${RUN_PREFIX} python -m leo_routing.experiment.phase3 eval \
      --config "${CONFIG}" \
      --output "${OUT_ROOT}/eval_compute_delay/train_seed_${SEED}" \
      --workers "${EVAL_WORKERS}" \
      --until 600.0 \
      --require-cpp \
      --seeds 201 202 203 204 205 \
      --order-seeds 17 29 43 \
      --compute-delay-mode measured \
      --checkpoint "hetero_mappo=${OUT_ROOT}/train/hetero_mappo/seed_${SEED}/checkpoint.pt" \
      --checkpoint "attn_mappo=${OUT_ROOT}/train/attn_mappo/seed_${SEED}/checkpoint.pt" \
      --checkpoint "grouting=${OUT_ROOT}/train/grouting/seed_${SEED}/checkpoint.pt" \
      --checkpoint "dga_ies=${OUT_ROOT}/train/dga_ies/seed_${SEED}/checkpoint.pt"
  fi

  # 3) Proto-Order 执行协议与顺位敏感性对照
  if [ "${RUN_PROTO_ORDER}" = "1" ]; then
    for PMETHOD in seq_arrival joint_clip parallel_arb cent_joint; do
      POUT_DIR="${OUT_ROOT}/train_proto/${PMETHOD}/seed_${SEED}"
      echo "--- Training Proto-Order ${PMETHOD} (seed=${SEED}) -> ${POUT_DIR} ---"
      ${RUN_PREFIX} python -m leo_routing.experiment.phase3 train \
        --config "${CONFIG}" \
        --method "${PMETHOD}" \
        --seed "${SEED}" \
        --workers "${WORKERS}" \
        --device cuda \
        --require-cpp \
        --output "${POUT_DIR}"
    done

    ${RUN_PREFIX} python -m leo_routing.experiment.phase3 eval \
      --config "${CONFIG}" \
      --output "${OUT_ROOT}/eval_proto/train_seed_${SEED}" \
      --workers "${EVAL_WORKERS}" \
      --until 600.0 \
      --require-cpp \
      --seeds 201 202 203 204 205 \
      --order-seeds 17 29 43 \
      --no-btrdr-rand \
      --checkpoint "hetero_mappo=${OUT_ROOT}/train/hetero_mappo/seed_${SEED}/checkpoint.pt" \
      --checkpoint "seq_arrival=${OUT_ROOT}/train_proto/seq_arrival/seed_${SEED}/checkpoint.pt" \
      --checkpoint "joint_clip=${OUT_ROOT}/train_proto/joint_clip/seed_${SEED}/checkpoint.pt" \
      --checkpoint "parallel_arb=${OUT_ROOT}/train_proto/parallel_arb/seed_${SEED}/checkpoint.pt" \
      --checkpoint "cent_joint=${OUT_ROOT}/train_proto/cent_joint/seed_${SEED}/checkpoint.pt"
  fi
done

echo "=== Phase 3 (${TIER}) 全部完成：${OUT_ROOT} ==="
