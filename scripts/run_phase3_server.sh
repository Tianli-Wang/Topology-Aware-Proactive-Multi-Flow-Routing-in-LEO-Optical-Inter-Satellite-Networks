#!/usr/bin/env bash
# qx-server 大规模 Phase 3 仿真启动脚本（NUMA 绑定 + 单线程 BLAS/PyTorch 限流）
# 用法示例：
#   GPU_ID=4 NUMA_NODE=1 WORKERS=24 bash scripts/run_phase3_server.sh medium

set -euo pipefail

TIER="${1:-medium}"
GPU_ID="${GPU_ID:-4}"
NUMA_NODE="${NUMA_NODE:-1}"
WORKERS="${WORKERS:-24}"
SEEDS="${SEEDS:-7 17 42 73 101}"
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
mkdir -p "${OUT_ROOT}"

# 0) 吞吐与显存基准校验
${RUN_PREFIX} python -m leo_routing.experiment.phase3 benchmark \
  --config "${CONFIG}" --workers "${WORKERS}" --device cuda \
  | tee "${OUT_ROOT}/benchmark.json"

# 1) 多种子训练全部 RL 方法（Hetero-MAPPO, Attn-MAPPO, wo_port, GRouting, DGA-IES）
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
      --output "${OUT_DIR}" \
      --no-progress
  done

  # 2) 使用该种子训练的检查点执行 600s 配对测试（BTRDR-Rand + 4 个 RL 模型）
  ${RUN_PREFIX} python -m leo_routing.experiment.phase3 eval \
    --config "${CONFIG}" \
    --output "${OUT_ROOT}/eval/train_seed_${SEED}" \
    --workers "${WORKERS}" \
    --until 600.0 \
    --seeds 201 202 203 204 205 \
    --order-seeds 17 29 43 \
    --checkpoint "hetero_mappo=${OUT_ROOT}/train/hetero_mappo/seed_${SEED}/checkpoint.pt" \
    --checkpoint "attn_mappo=${OUT_ROOT}/train/attn_mappo/seed_${SEED}/checkpoint.pt" \
    --checkpoint "wo_port=${OUT_ROOT}/train/wo_port/seed_${SEED}/checkpoint.pt" \
    --checkpoint "grouting=${OUT_ROOT}/train/grouting/seed_${SEED}/checkpoint.pt" \
    --checkpoint "dga_ies=${OUT_ROOT}/train/dga_ies/seed_${SEED}/checkpoint.pt" \
    --no-progress
done

echo "=== Phase 3 (${TIER}) 全部完成：${OUT_ROOT} ==="
