#!/usr/bin/env bash
set -euo pipefail

# Deploy nvidia/Qwen4-35B-A3B-NVFP4 with bundled MTP-3 speculative decoding on spark1:8007 (1M ctx)

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${QWEN4_MTP_PORT:-8007}"
MODEL="nvidia/Qwen4-35B-A3B-NVFP4"
IMAGE="lmsysorg/sglang:dev-cu13"
CTX_LEN="${QWEN4_MTP_CTX_LEN:-1048576}"
MEM_FRAC="${QWEN4_MTP_MEM_FRAC:-0.78}"
CONTAINER="decbench-qwen4-mtp"

echo "[deploy_spark1_qwen4_mtp] Deploying ${MODEL} + MTP-3 on ${HOST}:${PORT} (ctx=${CTX_LEN}, mem_frac=${MEM_FRAC})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-qwen4 decbench-mistral5 decbench-qwen38 ${CONTAINER} >/dev/null 2>&1 || true
cd "\$HOME/decbench-tools/Mistral5-NemoChonk-Nano-DGX-Spark" 2>/dev/null && NEMO_HOME="\$HOME/nemochonk" MODEL_DIR="\$HOME/models/NemoChonk-Nano-95B-A7B-Preview" ./scripts/stop.sh >/dev/null 2>&1 || true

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
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --context-length ${CTX_LEN} \
    --mem-fraction-static ${MEM_FRAC} \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4

echo "[deploy_spark1_qwen4_mtp] Container ${CONTAINER} started."
EOF
