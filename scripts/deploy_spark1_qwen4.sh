#!/usr/bin/env bash
set -euo pipefail

# Deploy nvidia/Qwen4-35B-A3B-NVFP4 on spark1 (NVIDIA DGX Spark GB10 SM121)
# using NVIDIA's official SGLang dev-cu13 runtime at the highest possible context window.

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${QWEN4_PORT:-8001}"
MODEL="${QWEN4_MODEL:-nvidia/Qwen4-35B-A3B-NVFP4}"
IMAGE="${QWEN4_IMAGE:-lmsysorg/sglang:dev-cu13}"
CTX_LEN="${QWEN4_CTX_LEN:-1048576}"
MEM_FRAC="${QWEN4_MEM_FRAC:-0.78}"
KV_DTYPE="${QWEN4_KV_DTYPE:-auto}"
CONTAINER="decbench-qwen4"

echo "[deploy_spark1_qwen4] Deploying ${MODEL} on ${HOST}:${PORT} (ctx=${CTX_LEN}, kv=${KV_DTYPE}, mem_frac=${MEM_FRAC})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f ${CONTAINER} >/dev/null 2>&1 || true

EXTRA_ARGS=""
if [ "${KV_DTYPE}" != "auto" ]; then
  EXTRA_ARGS="--kv-cache-dtype ${KV_DTYPE}"
fi

docker run -d \
  --name ${CONTAINER} \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p ${PORT}:${PORT} \
  -v "\$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_HUB_OFFLINE=0 \
  ${IMAGE} \
  python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --served-model-name "${MODEL}" \
    --host 0.0.0.0 \
    --port ${PORT} \
    --tp 1 \
    --trust-remote-code \
    --context-length ${CTX_LEN} \
    --mem-fraction-static ${MEM_FRAC} \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    \${EXTRA_ARGS}

echo "[deploy_spark1_qwen4] Container ${CONTAINER} started."
EOF
