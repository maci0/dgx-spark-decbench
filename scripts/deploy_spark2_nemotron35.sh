#!/usr/bin/env bash
set -euo pipefail

# Official NVIDIA DGX Spark (GB10) recipe for NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
# + DSpark-3 speculative decoding (1M native context, Marlin NVFP4 MoE, FP8 KV, FlashInfer Mamba-2).

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK2_HOST:-spark2}"
PORT="${NEMOTRON35_PORT:-8009}"
MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
DRAFT="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark"
IMAGE="vllm/vllm-openai:v0.27.1"
GPU_UTIL="${NEMOTRON35_GPU_UTIL:-0.80}"
USE_SPEC="${NEMOTRON35_USE_SPEC:-1}"
CONTAINER="decbench-nemotron35"

echo "[deploy_spark2_nemotron35] Deploying ${MODEL} on ${HOST}:${PORT} (dspark=${USE_SPEC}, gmu=${GPU_UTIL})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-dory2 decbench-inkling2 decbench-gemma4 decbench-qwopus36 ${CONTAINER} >/dev/null 2>&1 || true

docker pull ${IMAGE}
docker run --rm -v "\$HOME/.cache/huggingface:/root/.cache/huggingface" --entrypoint python3 ${IMAGE} -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL}')
if '${USE_SPEC}' == '1':
    snapshot_download('${DRAFT}')
"

SPEC_ARGS=()
if [ "${USE_SPEC}" = "1" ]; then
  SPEC_ARGS=(
    --speculative_config.model "${DRAFT}"
    --speculative_config.num_speculative_tokens 3
  )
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
  --moe-backend marlin \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --gpu-memory-utilization ${GPU_UTIL} \
  --mamba-backend flashinfer \
  --mamba-cache-mode align \
  --reasoning-parser nemotron_v3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  "\${SPEC_ARGS[@]}"

echo "[deploy_spark2_nemotron35] Container ${CONTAINER} started."
EOF
