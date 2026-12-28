#!/usr/bin/env bash
set -euo pipefail

# Deploy mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano, 95.2B-A7B native MXFP4)
# on NVIDIA DGX Spark (GB10 / SM121) at full 1,048,576 (1M) context + MTP-3 using the
# DGX Spark SM121 Humming MXFP4 + E32 recipe (tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark).

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${MISTRAL5_PORT:-8004}"
VARIANT="${MISTRAL5_VARIANT:-E32}"
CTX_LEN="${MISTRAL5_CTX_LEN:-1048576}"
USE_MTP="${MISTRAL5_USE_MTP:-1}"
GPU_UTIL="${MISTRAL5_GPU_UTIL:-0.75}"

echo "[deploy_spark1_mistral5] Deploying Mistral 5 Nano on ${HOST}:${PORT} (variant=${VARIANT}, ctx=${CTX_LEN}, mtp=${USE_MTP}, gmu=${GPU_UTIL})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-qwen4 decbench-mistral5 >/dev/null 2>&1 || true
pkill -f "[f]ermion serve" >/dev/null 2>&1 || true

RECIPE_DIR="\$HOME/decbench-tools/Mistral5-NemoChonk-Nano-DGX-Spark"
NEMO_HOME="\$HOME/nemochonk"
MODEL_DIR="\$HOME/models/NemoChonk-Nano-95B-A7B-Preview"

if [ ! -d "\${RECIPE_DIR}" ]; then
  git clone --depth 1 https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git "\${RECIPE_DIR}"
fi

# Zero-copy hardlink mirror from HF cache (resolves relative blob symlinks for container /model mount)
if [ ! -f "\${MODEL_DIR}/params.json" ]; then
  SNAP_DIR=\$(ls -d "\$HOME/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"* | head -n 1)
  mkdir -p "\${MODEL_DIR}"
  cp -alL "\${SNAP_DIR}"/. "\${MODEL_DIR}/"
fi

cd "\${RECIPE_DIR}"
if [ ! -d "\${NEMO_HOME}/venv" ]; then
  NEMO_HOME="\${NEMO_HOME}" MODEL_DIR="\${MODEL_DIR}" ./scripts/install.sh
fi

NEMO_HOME="\${NEMO_HOME}" MODEL_DIR="\${MODEL_DIR}" ./scripts/stop.sh >/dev/null 2>&1 || true
NEMO_HOME="\${NEMO_HOME}" MODEL_DIR="\${MODEL_DIR}" PORT="${PORT}" VARIANT="${VARIANT}" \
  MAXLEN="${CTX_LEN}" GMU="${GPU_UTIL}" MTP="${USE_MTP}" MTP_TOKENS=3 WAIT=1 \
  ./scripts/start.sh

echo "[deploy_spark1_mistral5] Mistral 5 Nano ready on ${HOST}:${PORT}!"
EOF
