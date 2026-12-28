#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=${STAGE3_HANDOFF_OUTPUT:-runs/stage3-handoff}
mkdir -p "$output"
exec 9>"$output/runner.lock"
flock -n 9
export MICROAGENT_API_KEY=local MICROAGENT_ALLOW_CLEARTEXT_BASE_URL=1

run_stage() {
  local stage=$1 endpoint=$2 label=$3 attempt
  if [[ -f "$output/$label.done" ]]; then return; fi
  for attempt in {1..120}; do
    if curl -fsS --max-time 3 "$endpoint/models" >/dev/null 2>&1; then break; fi
    if [[ $attempt == 120 ]]; then return 1; fi
    sleep 5
  done
  seq 0 31 | xargs -P "${STAGE3_WORKERS:-8}" -I '{}' \
    python scripts/stage3_handoff.py "$stage" "$endpoint" "$output" '{}'
  [[ $(find "$output/$label" -maxdepth 1 -name '*.json' | wc -l) == 250 ]]
  touch "$output/$label.done"
}

mistral=${STAGE3_MISTRAL_ENDPOINT:-http://192.168.0.211:8004/v1}
qwen=${STAGE3_HANDOFF_QWEN_ENDPOINT:-http://192.168.0.211:8001/v1}
gemma=${STAGE3_GEMMA_ENDPOINT:-http://192.168.0.212:8010/v1}

run_stage 0 "$mistral" mistral5

if [[ ! -f "$output/qwen4.done" ]] && ! curl -fsS --max-time 3 "$qwen/models" >/dev/null 2>&1; then
  ssh -F /home/maci/.ssh/config spark1 'if docker ps --format "{{.Names}}" | grep -Fxq nemochonk; then docker stop nemochonk; fi'
  QWEN4_CTX_LEN=16384 bash scripts/deploy_spark1_qwen4.sh
fi
run_stage 1 "$qwen" qwen4

if [[ ! -f "$output/gemma.done" ]] && ! curl -fsS --max-time 3 "$gemma/models" >/dev/null 2>&1; then
  GEMMA4_CTX_LEN=16384 bash scripts/deploy_spark2_gemma4.sh
fi
run_stage 2 "$gemma" gemma

python scripts/summarize_stage3_handoff.py "$output" >"$output/RESULTS.next"
mv "$output/RESULTS.next" "$output/RESULTS.md"
