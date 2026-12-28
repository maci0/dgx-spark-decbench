#!/usr/bin/env bash
set -euo pipefail

# Deploy nvidia/Gemma-4-26B-A4B-NVFP4 (25.2B total / 3.8B active MoE, 256K ctx) on spark2:8010

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK2_HOST:-spark2}"
PORT="${GEMMA4_PORT:-8010}"
MODEL="nvidia/Gemma-4-26B-A4B-NVFP4"
ENGINE="${GEMMA4_ENGINE:-sglang}"
MOE_BACKEND="${GEMMA4_MOE_BACKEND:-marlin}"
SGLANG_IMAGE="lmsysorg/sglang:dev-cu13"
VLLM_IMAGE="vllm/vllm-openai:v0.27.1"
CTX_LEN="${GEMMA4_CTX_LEN:-262144}"
MEM_FRAC="${GEMMA4_MEM_FRAC:-0.78}"
CONTAINER="decbench-gemma4"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_SRC="${REPO_ROOT}/scripts/patches/gemma4_detector.py"

echo "[deploy_spark2_gemma4] Deploying ${MODEL} on ${HOST}:${PORT} (engine=${ENGINE}, moe=${MOE_BACKEND}, ctx=${CTX_LEN})"

if [ "${ENGINE}" != "vllm" ] && [ -f "${PATCH_SRC}" ]; then
  echo "[deploy_spark2_gemma4] Syncing patched gemma4_detector.py (fixes infinite loop on stray ']' in array args)..."
  ssh -F "${SSH_CFG}" "${HOST}" "mkdir -p ~/.cache/decbench_patches"
  scp -F "${SSH_CFG}" -q "${PATCH_SRC}" "${HOST}:~/.cache/decbench_patches/gemma4_detector.py"
fi

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-dory2 decbench-inkling2 decbench-nemotron35 decbench-qwopus36 ${CONTAINER} >/dev/null 2>&1 || true

if [ "${ENGINE}" = "vllm" ]; then
  docker pull ${VLLM_IMAGE}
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
    ${VLLM_IMAGE} \
    --model "${MODEL}" \
    --served-model-name "${MODEL}" \
    --host 0.0.0.0 \
    --port ${PORT} \
    --max-model-len ${CTX_LEN} \
    --gpu-memory-utilization ${MEM_FRAC} \
    --enable-prefix-caching \
    --reasoning-parser gemma4 \
    --tool-call-parser gemma4 \
    --enable-auto-tool-choice
else
  docker pull ${SGLANG_IMAGE}
  docker run -d \
    --name ${CONTAINER} \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -p ${PORT}:${PORT} \
    -v "\$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -v "\$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
    -v "\$HOME/.cache/decbench_patches/gemma4_detector.py:/sgl-workspace/sglang/python/sglang/srt/function_call/gemma4_detector.py:ro" \
    ${SGLANG_IMAGE} \
    python3 -m sglang.launch_server \
      --model-path "${MODEL}" \
      --served-model-name "${MODEL}" \
      --host 0.0.0.0 \
      --port ${PORT} \
      --tp 1 \
      --trust-remote-code \
      --context-length ${CTX_LEN} \
      --mem-fraction-static ${MEM_FRAC} \
      --moe-runner-backend ${MOE_BACKEND} \
      --reasoning-parser gemma4 \
      --tool-call-parser gemma4
fi

echo "[deploy_spark2_gemma4] Container ${CONTAINER} started."
EOF
