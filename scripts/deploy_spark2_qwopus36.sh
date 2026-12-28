#!/usr/bin/env bash
set -euo pipefail

# Deploy maci0/Qwopus3.6-27B-Coder-abliterated-NVFP4 (27B dense Coder distill in NVFP4 + bundled MTP-3)
# on spark2:8011 (262K ctx). Weights are already cached on spark2.

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK2_HOST:-spark2}"
PORT="${QWOPUS36_PORT:-8011}"
MODEL="maci0/Qwopus3.6-27B-Coder-abliterated-NVFP4"
IMAGE="lmsysorg/sglang:dev-cu13"
CTX_LEN="${QWOPUS36_CTX_LEN:-262144}"
MEM_FRAC="${QWOPUS36_MEM_FRAC:-0.78}"
USE_MTP="${QWOPUS36_USE_MTP:-1}"
CONTAINER="decbench-qwopus36"

echo "[deploy_spark2_qwopus36] Deploying ${MODEL} on ${HOST}:${PORT} (ctx=${CTX_LEN}, mtp=${USE_MTP})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-dory2 decbench-inkling2 decbench-nemotron35 decbench-gemma4 ${CONTAINER} >/dev/null 2>&1 || true
docker pull ${IMAGE}

MTP_ARGS=()
if [ "${USE_MTP}" = "1" ]; then
  MTP_ARGS=(
    --speculative-algorithm EAGLE
    --speculative-num-steps 3
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens 4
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
  -v "\$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  ${IMAGE} \
  python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --served-model-name "${MODEL}" \
    --host 0.0.0.0 \
    --port ${PORT} \
    --tp 1 \
    --trust-remote-code \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen \
    --context-length ${CTX_LEN} \
    --mem-fraction-static ${MEM_FRAC} \
    "\${MTP_ARGS[@]}"

echo "[deploy_spark2_qwopus36] Container ${CONTAINER} started."
EOF
