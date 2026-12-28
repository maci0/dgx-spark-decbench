#!/usr/bin/env bash
set -euo pipefail

# Post-Inkling2 automated Pareto queue for spark2:
#   Waits until inkling-2-mini-nvfp4 completes 250/250, then runs:
#     1. nemotron-3.5-lightning-30b-a3b-nvfp4 (1M ctx, Mamba-2 + MoE + DSpark-3, official NVIDIA Spark recipe)
#     2. gemma-4-26b-a4b-nvfp4 (256K ctx, Google 25.2B-A3.8B NVFP4 MoE)
#     3. qwopus-3.6-27b-coder-nvfp4 (262K ctx, maci0 27B dense Coder NVFP4 + MTP-3)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
SSH_CFG="/home/maci/.ssh/config"

is_done() {
  local arm="$1"
  [ -f "runs/${arm}/status.json" ] && grep -q '"state": "completed"' "runs/${arm}/status.json"
}

echo "[pareto_spark2] Waiting for inkling-2-mini-nvfp4 to complete on spark2..."
while ! is_done inkling-2-mini-nvfp4; do
  sleep 30
done
echo "[pareto_spark2] inkling-2-mini-nvfp4 completed! Starting spark2 Pareto queue..."

if ! is_done nemotron-3.5-lightning-30b-a3b-nvfp4; then
  echo "================================================================"
  echo "[pareto_spark2] ARM 1: nemotron-3.5-lightning-30b-a3b-nvfp4 (1M + DSpark-3)"
  echo "================================================================"
  if curl -sf -m 3 http://192.168.0.212:8009/v1/models >/dev/null 2>&1; then
    echo "[pareto_spark2] Reusing already-running decbench-nemotron35 on spark2:8009."
  else
    ./scripts/deploy_spark2_nemotron35.sh
    if ! .venv/bin/python scripts/probe_servers.py --arm nemotron-3.5-lightning-30b-a3b-nvfp4 --wait 600; then
      echo "[pareto_spark2] WARNING: DSpark-3 probe failed; retrying Nemotron-3.5 without spec..."
      NEMOTRON35_USE_SPEC=0 ./scripts/deploy_spark2_nemotron35.sh
      .venv/bin/python scripts/probe_servers.py --arm nemotron-3.5-lightning-30b-a3b-nvfp4 --wait 600
    fi
  fi
  .venv/bin/python scripts/agent_harness.py --arm nemotron-3.5-lightning-30b-a3b-nvfp4 --concurrency 6 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark2 'docker rm -f decbench-nemotron35 >/dev/null 2>&1 || true'
else
  echo "[pareto_spark2] nemotron-3.5-lightning-30b-a3b-nvfp4 already completed, skipping."
fi

if ! is_done gemma-4-26b-a4b-nvfp4; then
  echo "================================================================"
  echo "[pareto_spark2] ARM 2: gemma-4-26b-a4b-nvfp4 (256K ctx, 3.8B active MoE)"
  echo "================================================================"
  if curl -sf -m 3 http://192.168.0.212:8010/v1/models >/dev/null 2>&1; then
    echo "[pareto_spark2] Reusing already-running decbench-gemma4 on spark2:8010."
  else
    ./scripts/deploy_spark2_gemma4.sh
    if ! .venv/bin/python scripts/probe_servers.py --arm gemma-4-26b-a4b-nvfp4 --wait 360; then
      echo "[pareto_spark2] WARNING: SGLang marlin Gemma-4 probe failed; retrying with flashinfer_cutlass..."
      GEMMA4_MOE_BACKEND=flashinfer_cutlass ./scripts/deploy_spark2_gemma4.sh
      .venv/bin/python scripts/probe_servers.py --arm gemma-4-26b-a4b-nvfp4 --wait 360
    fi
  fi
  .venv/bin/python scripts/agent_harness.py --arm gemma-4-26b-a4b-nvfp4 --concurrency 6 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark2 'docker rm -f decbench-gemma4 >/dev/null 2>&1 || true'
else
  echo "[pareto_spark2] gemma-4-26b-a4b-nvfp4 already completed, skipping."
fi

if ! is_done qwopus-3.6-27b-coder-nvfp4; then
  echo "================================================================"
  echo "[pareto_spark2] ARM 3: qwopus-3.6-27b-coder-nvfp4 (262K ctx + MTP-3)"
  echo "================================================================"
  ./scripts/deploy_spark2_qwopus36.sh
  if ! .venv/bin/python scripts/probe_servers.py --arm qwopus-3.6-27b-coder-nvfp4 --wait 480; then
    echo "[pareto_spark2] WARNING: Qwopus3.6 MTP-3 probe failed; retrying plain NVFP4..."
    QWOPUS36_USE_MTP=0 ./scripts/deploy_spark2_qwopus36.sh
    .venv/bin/python scripts/probe_servers.py --arm qwopus-3.6-27b-coder-nvfp4 --wait 480
  fi
  .venv/bin/python scripts/agent_harness.py --arm qwopus-3.6-27b-coder-nvfp4 --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark2 'docker rm -f decbench-qwopus36 >/dev/null 2>&1 || true'
else
  echo "[pareto_spark2] qwopus-3.6-27b-coder-nvfp4 already completed, skipping."
fi

echo "[pareto_spark2] ALL SPARK2 PARETO QUEUE ARMS COMPLETE!"
