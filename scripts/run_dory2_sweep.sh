#!/usr/bin/env bash
set -euo pipefail

# Run NVIDIA Dory2.0-4B-NVFP4 loop configurations (START_LOOP..4)
# cleanly on spark2 at full 262,144 (256K) context window with per_loop KV cache.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

LIMIT="${1:-0}"           # 0 = all 250 DecBench sample-set functions
CONCURRENCY="${2:-6}"     # concurrent agent workers hitting spark2
USE_SPEC="${3:-1}"        # 1 = try lossless self-speculative loop_draft for 2x/3x/4x (auto-fallback to 0 if unsupported)
START_LOOP="${4:-1}"      # loop count to start from (1..4)
REUSE_FIRST="${5:-0}"     # 1 = reuse already-running server on spark2 for START_LOOP

for K in $(seq "${START_LOOP}" 4); do
  ARM="dory2-4b-nvfp4-${K}x"
  SPEC_K="${USE_SPEC}"
  if [ "${K}" -eq 1 ]; then
    SPEC_K=0
  fi

  echo "================================================================"
  echo "[dory2_sweep] Starting ${ARM} (loops=${K}x, spec=${SPEC_K}, limit=${LIMIT}, conc=${CONCURRENCY})"
  echo "================================================================"

  if [ "${K}" -eq "${START_LOOP}" ] && [ "${REUSE_FIRST}" = "1" ]; then
    echo "[dory2_sweep] Reusing already-running ${K}x server on spark2."
    .venv/bin/python scripts/probe_servers.py --arm "${ARM}" --wait 120
  else
    ./scripts/deploy_spark2_dory2.sh "${K}" "${SPEC_K}"
    if ! .venv/bin/python scripts/probe_servers.py --arm "${ARM}" --wait 420; then
      if [ "${SPEC_K}" = "1" ]; then
        echo "[dory2_sweep] WARNING: loop_draft spec failed probe for ${ARM}; retrying without spec..."
        ./scripts/deploy_spark2_dory2.sh "${K}" 0
        .venv/bin/python scripts/probe_servers.py --arm "${ARM}" --wait 420
      else
        echo "[dory2_sweep] ERROR: probe failed for ${ARM}"
        exit 1
      fi
    fi
  fi

  .venv/bin/python scripts/agent_harness.py --arm "${ARM}" --limit "${LIMIT}" --concurrency "${CONCURRENCY}" --score-inline
  .venv/bin/python scripts/score_decbench.py --workers 8
done

echo "[dory2_sweep] Dory2.0-4B-NVFP4 sweeps (${START_LOOP}x..4x) complete!"
