#!/usr/bin/env bash
set -euo pipefail

# Post-Mistral5 automated Pareto queue for spark1:
#   Waits until mistral-5-nano-mxfp4 completes 250/250, then runs:
#     1. qwen4-35b-a3b-nvfp4-mtp3 (1M ctx + bundled MTP-3 spec ablation of #1 Pareto leader)
#     2. qwen3.8-27b-nvfp4-dspark (262K ctx dense 27B + RadixArk DSpark-7, official NVIDIA Sync Spark model)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
SSH_CFG="/home/maci/.ssh/config"

is_done() {
  local arm="$1"
  [ -f "runs/${arm}/status.json" ] && grep -q '"state": "completed"' "runs/${arm}/status.json"
}

echo "[pareto_spark1] Waiting for mistral-5-nano-mxfp4 to complete on spark1..."
while ! is_done mistral-5-nano-mxfp4; do
  sleep 30
done
echo "[pareto_spark1] mistral-5-nano-mxfp4 completed! Starting spark1 Pareto queue..."

if ! is_done qwen4-35b-a3b-nvfp4-mtp3; then
  echo "================================================================"
  echo "[pareto_spark1] ARM 1: qwen4-35b-a3b-nvfp4-mtp3 (1M ctx + MTP-3)"
  echo "================================================================"
  if curl -sf -m 3 http://192.168.0.211:8007/v1/models >/dev/null 2>&1; then
    echo "[pareto_spark1] Reusing already-running decbench-qwen4-mtp on spark1:8007."
  else
    ./scripts/deploy_spark1_qwen4_mtp.sh
    .venv/bin/python scripts/probe_servers.py --arm qwen4-35b-a3b-nvfp4-mtp3 --wait 480
  fi
  .venv/bin/python scripts/agent_harness.py --arm qwen4-35b-a3b-nvfp4-mtp3 --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'docker rm -f decbench-qwen4-mtp >/dev/null 2>&1 || true'
else
  echo "[pareto_spark1] qwen4-35b-a3b-nvfp4-mtp3 already completed, skipping."
fi

if ! is_done qwen3.8-27b-nvfp4-dspark; then
  echo "================================================================"
  echo "[pareto_spark1] ARM 2: qwen3.8-27b-nvfp4-dspark (262K ctx + DSpark-7)"
  echo "================================================================"
  if curl -sf -m 3 http://192.168.0.211:8008/v1/models >/dev/null 2>&1; then
    echo "[pareto_spark1] Reusing already-running decbench-qwen38 on spark1:8008."
  else
    ./scripts/deploy_spark1_qwen38_dspark.sh
    if ! .venv/bin/python scripts/probe_servers.py --arm qwen3.8-27b-nvfp4-dspark --wait 480; then
      echo "[pareto_spark1] WARNING: DSpark-7 probe failed; retrying Qwen3.8-27B plain NVFP4..."
      QWEN38_USE_SPEC=0 ./scripts/deploy_spark1_qwen38_dspark.sh
      .venv/bin/python scripts/probe_servers.py --arm qwen3.8-27b-nvfp4-dspark --wait 480
    fi
  fi
  .venv/bin/python scripts/agent_harness.py --arm qwen3.8-27b-nvfp4-dspark --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'docker rm -f decbench-qwen38 >/dev/null 2>&1 || true'
else
  echo "[pareto_spark1] qwen3.8-27b-nvfp4-dspark already completed, skipping."
fi

echo "[pareto_spark1] ALL SPARK1 PARETO QUEUE ARMS COMPLETE!"
