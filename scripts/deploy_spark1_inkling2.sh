#!/usr/bin/env bash
set -euo pipefail

# Official verified SGLang DGX Spark + DSpark-8 recipe for thinkingmachines/Inkling-2-Mini
# Source: https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini
#
# Architecture: 24 physical layers (L6-17 looped 3x -> 48 effective layers), 26.4B total / 5.4B eff. active
# Quantization: Native NVFP4 (L0-19 routed experts) + MXFP8 (L20-23), ~20 GB on disk, 1M native context
# Speculative decoding: Bundled 3-layer DSpark MTP draft head (8 draft tokens/step)

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${INKLING2_PORT:-8006}"
MODEL="${INKLING2_MODEL:-thinkingmachines/Inkling-2-Mini}"
IMAGE="${INKLING2_IMAGE:-lmsysorg/sglang:inkling-2-mini}"
MEM_FRAC="${INKLING2_MEM_FRAC:-0.45}"
USE_DSPARK="${INKLING2_USE_DSPARK:-1}"
CONTAINER="decbench-inkling2"

echo "[deploy_spark1_inkling2] Deploying ${MODEL} on ${HOST}:${PORT} (image=${IMAGE}, mem_frac=${MEM_FRAC}, dspark=${USE_DSPARK})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-qwen4 decbench-mistral5 ${CONTAINER} >/dev/null 2>&1 || true
pkill -f "fermion serve" >/dev/null 2>&1 || true

ENV_ARGS=(-e MAX_JOBS=4)
SPEC_ARGS=()
if [ "${USE_DSPARK}" = "1" ]; then
  ENV_ARGS+=(
    -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1
    -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
    -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
    -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
  )
  SPEC_ARGS=(
    --speculative-algorithm DSPARK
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
  "\${ENV_ARGS[@]}" \
  ${IMAGE} \
  python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --served-model-name "${MODEL}" \
    --host 0.0.0.0 \
    --port ${PORT} \
    --tp 1 \
    --ep 1 \
    --attention-backend fa4 \
    --dtype bfloat16 \
    --page-size 128 \
    --mem-fraction-static ${MEM_FRAC} \
    --grammar-backend xgrammar \
    --reasoning-parser inkling \
    --tool-call-parser inkling2 \
    "\${SPEC_ARGS[@]}"

echo "[deploy_spark1_inkling2] Container ${CONTAINER} started."
EOF
