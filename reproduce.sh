#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible runner for the 14-arm DecBench DGX Spark Experiment:
#   Wave 1 (9 arms): Qwen4-35B-A3B NVFP4, Qwen4 LB2 1-bit, Mistral 5 Nano MXFP4,
#                    Neutrino-2 1.45bpp, Inkling-2-Mini 3x NVFP4, Dory2.0-4B 1x/2x/3x/4x
#   Wave 2 (5 arms): Qwen4-35B-A3B NVFP4 MTP-3, Qwen3.8-27B Dense DSpark-7,
#                    Nemotron-3.5-Lightning 30B-A3B DSpark-3, Gemma-4-26B-A4B NVFP4,
#                    Qwopus3.6-27B-Coder NVFP4 MTP-3

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

LIMIT="${LIMIT:-0}"          # 0 = full 250-function DecBench sample-set
WAVE="${WAVE:-all}"          # all | 1 | 2
DASH_PORT="${DASH_PORT:-8765}"

echo "[reproduce] Starting GPU telemetry collector and live dashboard on :${DASH_PORT}..."
.venv/bin/python scripts/gpu_telemetry.py --interval 5 --out-dir runs/telemetry &
TELEM_PID=$!
.venv/bin/python scripts/dashboard_server.py --host 0.0.0.0 --port "${DASH_PORT}" &
DASH_PID=$!

cleanup() {
  kill "${TELEM_PID}" "${DASH_PID}" 2>/dev/null || true
}
trap cleanup EXIT

run_wave1() {
  echo "[reproduce] Running Wave 1 (9 arms) in parallel across spark1 and spark2..."
  (
    ./scripts/deploy_spark1_qwen4.sh
    .venv/bin/python scripts/probe_servers.py --arm qwen4-35b-a3b-nvfp4 --wait 600
    .venv/bin/python scripts/agent_harness.py --arm qwen4-35b-a3b-nvfp4 --limit "${LIMIT}" --concurrency 4 --score-inline

    .venv/bin/python scripts/run_lb2_decbench.py --limit "${LIMIT}"

    ./scripts/deploy_spark1_neutrino2.sh
    .venv/bin/python scripts/probe_servers.py --arm neutrino-2 --wait 300
    .venv/bin/python scripts/agent_harness.py --arm neutrino-2 --limit "${LIMIT}" --concurrency 3 --score-inline

    ./scripts/deploy_spark1_mistral5.sh
    .venv/bin/python scripts/probe_servers.py --arm mistral-5-nano-mxfp4 --wait 600
    .venv/bin/python scripts/agent_harness.py --arm mistral-5-nano-mxfp4 --limit "${LIMIT}" --concurrency 4 --score-inline
  ) &
  P1=$!

  (
    ./scripts/run_dory2_sweep.sh "${LIMIT}" 8 1

    ./scripts/deploy_spark2_inkling2.sh
    .venv/bin/python scripts/probe_servers.py --arm inkling-2-mini-nvfp4 --wait 600
    .venv/bin/python scripts/agent_harness.py --arm inkling-2-mini-nvfp4 --limit "${LIMIT}" --concurrency 4 --score-inline
  ) &
  P2=$!

  wait "${P1}"
  wait "${P2}"
}

run_wave2() {
  echo "[reproduce] Running Wave 2 Pareto expansion (5 arms) in parallel across spark1 and spark2..."
  ./scripts/run_pareto_queue_spark1.sh &
  P1=$!
  ./scripts/run_pareto_queue_spark2.sh &
  P2=$!
  wait "${P1}"
  wait "${P2}"
}

if [ "${WAVE}" = "1" ] || [ "${WAVE}" = "all" ]; then
  run_wave1
fi
if [ "${WAVE}" = "2" ] || [ "${WAVE}" = "all" ]; then
  run_wave2
fi

echo "[reproduce] Running final official 14-arm DecBench scoring & report generation..."
.venv/bin/python scripts/score_decbench.py --workers 8
.venv/bin/python scripts/generate_report.py

echo "[reproduce] DONE! Reports written to reports/RESULTS_REPORT.md and reports/dashboard_snapshot.html"
