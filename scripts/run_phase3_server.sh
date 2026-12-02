#!/usr/bin/env bash
# qx-server 大规模 Phase 3 仿真启动脚本（NUMA 绑定 + 单线程 BLAS/PyTorch 限流）
# 用法示例：
#   GPU_ID=4 NUMA_NODE=1 WORKERS=24 bash scripts/run_phase3_server.sh medium
# 可选环境变量：
#   RUN_COMPUTE_DELAY=1  启用 Main-Perf 计入计算延迟对照评估
#   RUN_PROTO_ORDER=1    启用 Proto-Order（Seq-Arrival / Joint-Clip / Parallel-Arb / Cent-Joint）训练与评估

set -euo pipefail

TIER="${1:-medium}"
GPU_ID="${GPU_ID:-4}"
NUMA_NODE="${NUMA_NODE:-1}"
WORKERS="${WORKERS:-24}"
SEEDS="${SEEDS:-7 17 42 73 101}"
RUN_COMPUTE_DELAY="${RUN_COMPUTE_DELAY:-1}"
RUN_PROTO_ORDER="${RUN_PROTO_ORDER:-1}"
CONFIG="configs/v12_phase3_mega_${TIER}.json"
OUT_ROOT="outputs/phase3_${TIER}_$(date +%Y%m%d_%H%M%S)"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

RUN_PREFIX=""
if command -v numactl >/dev/null 2>&1; then
  RUN_PREFIX="numactl --cpunodebind=${NUMA_NODE} --membind=${NUMA_NODE}"
fi

echo "=== Phase 3 服务器运行配置 ==="
echo "Tier=${TIER} | Config=${CONFIG} | GPU=${GPU_ID} | NUMA=${NUMA_NODE} | Workers=${WORKERS}"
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
    --workers "${WORKERS}" \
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
      --workers "${WORKERS}" \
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
      --workers "${WORKERS}" \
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
