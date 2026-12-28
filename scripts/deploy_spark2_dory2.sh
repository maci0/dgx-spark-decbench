#!/usr/bin/env bash
set -euo pipefail

# Deploy nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 on spark2 (NVIDIA DGX Spark GB10 SM121)
# at full native 262,144 (256K) context window for loop count K in {1, 2, 3, 4}.

LOOPS="${1:?Usage: deploy_spark2_dory2.sh <loops: 1|2|3|4> [use_spec: 0|1]}"
USE_SPEC="${2:-1}"

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK2_HOST:-spark2}"
PORT="${DORY2_PORT:-8002}"
MODEL="${DORY2_MODEL:-nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4}"
IMAGE="${DORY2_IMAGE:-dory2-vllm-spark:cu130}"
CTX_LEN="${DORY2_CTX_LEN:-262144}"
KV_MODE="${DORY2_KV_MODE:-per_loop}"
GPU_UTIL="${DORY2_GPU_UTIL:-0.85}"
CONTAINER="decbench-dory2"

# Self-speculative decoding requires draft_loops < n_recurrent_loops
if [ "${LOOPS}" -le 1 ]; then
  USE_SPEC=0
fi

echo "[deploy_spark2_dory2] Deploying ${MODEL} on ${HOST}:${PORT} (loops=${LOOPS}x, ctx=${CTX_LEN}, kv_mode=${KV_MODE}, loop_draft_spec=${USE_SPEC})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f ${CONTAINER} >/dev/null 2>&1 || true

SPEC_ARGS=()
if [ "${USE_SPEC}" = "1" ]; then
  SPEC_ARGS=(--speculative-config '{"method": "loop_draft", "num_speculative_tokens": 3, "draft_loops": 1}')
fi

docker run -d \
  --name ${CONTAINER} \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p ${PORT}:${PORT} \
  -v "\$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "\$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "\$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  ${IMAGE} \
  --model "${MODEL}" \
  --served-model-name "${MODEL}" \
  --host 0.0.0.0 \
  --port ${PORT} \
  --dtype bfloat16 \
  --max-model-len ${CTX_LEN} \
  --gpu-memory-utilization ${GPU_UTIL} \
  --hf-overrides '{"n_recurrent_loops": ${LOOPS}, "recurrent_kv_cache_mode": "${KV_MODE}"}' \
  --enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN"}' \
  --reasoning-parser nemotron_v3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --trust-remote-code \
  "\${SPEC_ARGS[@]}"

echo "[deploy_spark2_dory2] Container ${CONTAINER} started (loops=${LOOPS}x)."
EOF
