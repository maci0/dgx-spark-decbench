#!/usr/bin/env bash
set -euo pipefail

# Deploy FermionResearch/Neutrino-2 (26.4B looped MoE, 4.80 GB @ 1.45 bpp + 131 MB spec head)
# on spark1 (NVIDIA GB10 SM121) using official fermion-research runtime at full 131K context window
# with lossless FP16 KV cache and parallel batching.

SSH_CFG="${SSH_CFG:-/home/maci/.ssh/config}"
HOST="${SPARK1_HOST:-spark1}"
PORT="${NEUTRINO2_PORT:-8005}"
CTX="${NEUTRINO2_CTX:-131k}"
EFFORT="${NEUTRINO2_EFFORT:-medium}"
PARALLEL="${NEUTRINO2_PARALLEL:-3}"

echo "[deploy_spark1_neutrino2] Deploying Neutrino-2 on ${HOST}:${PORT} (ctx=${CTX}, kv=fp16, effort=${EFFORT}, parallel=${PARALLEL})"

ssh -F "${SSH_CFG}" "${HOST}" bash -s <<EOF
set -euo pipefail
docker rm -f decbench-qwen4 decbench-mistral5 >/dev/null 2>&1 || true
pkill -f "fermion serve" >/dev/null 2>&1 || true
sleep 1

nohup \$HOME/decbench-tools/venv-fermion/bin/fermion serve neutrino-2 \
  --host 0.0.0.0 \
  --port ${PORT} \
  --api-key EMPTY \
  --served-model-name neutrino-2 \
  --ctx ${CTX} \
  --kv fp16 \
  --effort ${EFFORT} \
  --parallel ${PARALLEL} \
  --max-new-ceiling 16384 \
  > \$HOME/decbench-tools/neutrino2.log 2>&1 < /dev/null &

echo "[deploy_spark1_neutrino2] Neutrino-2 server launched (pid=\$!)."
EOF
