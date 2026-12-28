#!/usr/bin/env bash
set -euo pipefail

# Automated spark1 experiment queue:
#   1. Finish qwen4-35b-a3b-nvfp4 (155..250, 1M ctx, --mem-fraction-static 0.78)
#   2. Run qwen4-35b-a3b-lb2-1bit (250 tasks, 1.0 bpp LittleBit-2 QAT + MTP-3)
#   3. Run neutrino-2 (250 tasks, 1.45 bpp looped MoE + spec head, 131K ctx)
#   4. Run mistral-5-nano-mxfp4 (250 tasks, 95.2B-A7B MXFP4 + MTP-3, 1M ctx)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
SSH_CFG="/home/maci/.ssh/config"

is_done() {
  local arm="$1"
  [ -f "runs/${arm}/status.json" ] && grep -q '"state": "completed"' "runs/${arm}/status.json"
}

if ! is_done qwen4-35b-a3b-nvfp4; then
  echo "================================================================"
  echo "[spark1_queue] STAGE 1: qwen4-35b-a3b-nvfp4 (1M ctx, mem_frac=0.78)"
  echo "================================================================"
  ./scripts/deploy_spark1_qwen4.sh
  .venv/bin/python scripts/probe_servers.py --arm qwen4-35b-a3b-nvfp4 --wait 420
  .venv/bin/python scripts/agent_harness.py --arm qwen4-35b-a3b-nvfp4 --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'docker rm -f decbench-qwen4 >/dev/null 2>&1 || true'
else
  echo "[spark1_queue] STAGE 1: qwen4-35b-a3b-nvfp4 already completed, skipping."
fi

if ! is_done qwen4-35b-a3b-lb2-1bit; then
  echo "================================================================"
  echo "[spark1_queue] STAGE 2: qwen4-35b-a3b-lb2-1bit (1.0 bpp QAT + MTP-3)"
  echo "================================================================"
  .venv/bin/python scripts/run_lb2_decbench.py --host spark1 --mtp 3 --max-new 768
  .venv/bin/python scripts/score_decbench.py --workers 8
else
  echo "[spark1_queue] STAGE 2: qwen4-35b-a3b-lb2-1bit already completed, skipping."
fi

if ! is_done neutrino-2; then
  echo "================================================================"
  echo "[spark1_queue] STAGE 3: neutrino-2 (26.4B 1.45 bpp, 131K ctx)"
  echo "================================================================"
  ./scripts/deploy_spark1_neutrino2.sh
  .venv/bin/python scripts/probe_servers.py --arm neutrino-2 --wait 300
  .venv/bin/python scripts/agent_harness.py --arm neutrino-2 --concurrency 3 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'pkill -f "fermion serve" >/dev/null 2>&1 || true'
else
  echo "[spark1_queue] STAGE 3: neutrino-2 already completed, skipping."
fi

if ! is_done mistral-5-nano-mxfp4; then
  echo "================================================================"
  echo "[spark1_queue] STAGE 4: mistral-5-nano-mxfp4 (95.2B-A7B MXFP4, 1M ctx)"
  echo "================================================================"
  ./scripts/deploy_spark1_mistral5.sh
  if ! .venv/bin/python scripts/probe_servers.py --arm mistral-5-nano-mxfp4 --wait 600; then
    echo "[spark1_queue] WARNING: Mistral 5 Nano MTP probe failed; retrying without MTP..."
    MISTRAL5_USE_MTP=0 ./scripts/deploy_spark1_mistral5.sh
    .venv/bin/python scripts/probe_servers.py --arm mistral-5-nano-mxfp4 --wait 600
  fi
  .venv/bin/python scripts/agent_harness.py --arm mistral-5-nano-mxfp4 --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'docker rm -f decbench-mistral5 >/dev/null 2>&1 || true'
else
  echo "[spark1_queue] STAGE 4: mistral-5-nano-mxfp4 already completed, skipping."
fi

if ! is_done inkling-2-mini-nvfp4; then
  echo "================================================================"
  echo "[spark1_queue] STAGE 5: inkling-2-mini-nvfp4 (26.4B NVFP4/MXFP8 3x Looped + DSpark-8, 1M ctx)"
  echo "================================================================"
  ./scripts/deploy_spark1_inkling2.sh
  if ! .venv/bin/python scripts/probe_servers.py --arm inkling-2-mini-nvfp4 --wait 600; then
    echo "[spark1_queue] WARNING: Inkling-2-Mini DSpark probe failed; retrying Balanced recipe..."
    INKLING2_USE_DSPARK=0 ./scripts/deploy_spark1_inkling2.sh
    .venv/bin/python scripts/probe_servers.py --arm inkling-2-mini-nvfp4 --wait 600
  fi
  .venv/bin/python scripts/agent_harness.py --arm inkling-2-mini-nvfp4 --concurrency 4 --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
  ssh -F "${SSH_CFG}" spark1 'docker rm -f decbench-inkling2 >/dev/null 2>&1 || true'
else
  echo "[spark1_queue] STAGE 5: inkling-2-mini-nvfp4 already completed, skipping."
fi

echo "[spark1_queue] ALL 5 SPARK1 ARMS COMPLETE!"
