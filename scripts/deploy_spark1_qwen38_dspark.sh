#!/usr/bin/env bash
set -euo pipefail

# Deploy nvidia/Qwen3.8-27B-NVFP4 (official NVIDIA Sync single-Spark model)
# with RadixArk/Qwen3.8-27B-DSpark speculative decoding on spark1:8008 (262K ctx).

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${QWEN38_PORT:-8008}"
MODEL="nvidia/Qwen3.8-27B-NVFP4"
DRAFT="RadixArk/Qwen3.8-27B-DSpark"
IMAGE="lmsysorg/sglang:dev-cu13"
CTX_LEN="${QWEN38_CTX_LEN:-262144}"
MEM_FRAC="${QWEN38_MEM_FRAC:-0.78}"
USE_SPEC="${QWEN38_USE_SPEC:-1}"
CONTAINER="decbench-qwen38"

echo "[deploy_spark1_qwen38_dspark] Deploying ${MODEL} on ${HOST}:${PORT} (ctx=${CTX_LEN}, dspark=${USE_SPEC})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-qwen4 decbench-qwen4-mtp decbench-mistral5 ${CONTAINER} >/dev/null 2>&1 || true

SPEC_ARGS=()
if [ "${USE_SPEC}" = "1" ]; then
  SPEC_ARGS=(
    --speculative-algorithm DSPARK
    --speculative-draft-model-path "${DRAFT}"
    --speculative-num-draft-tokens 8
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
    --tool-call-parser qwen3_coder \
    --context-length ${CTX_LEN} \
    --mem-fraction-static ${MEM_FRAC} \
    "\${SPEC_ARGS[@]}"

echo "[deploy_spark1_qwen38_dspark] Container ${CONTAINER} started."
EOF
