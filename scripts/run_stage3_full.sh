#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
output=${STAGE3_OUTPUT:-runs/stage3-full}
workers=${STAGE3_WORKERS:-8}
shards=32
rounds=3
tokens=1536
mkdir -p "$output"

run_arm() {
  local label=$1 endpoint=$2 model=$3 attempt
  for attempt in {1..120}; do
    if curl -fsS --max-time 3 "$endpoint/models" >/dev/null 2>&1; then
      break
    fi
    if [[ $attempt == 120 ]]; then
      echo "$label endpoint unavailable" >&2
      return 1
    fi
    sleep 5
  done
  export MICROAGENT_API_KEY=local MICROAGENT_ALLOW_CLEARTEXT_BASE_URL=1
  export label endpoint model output shards rounds tokens
  seq 0 "$((shards - 1))" | xargs -P "$workers" -I '{}' bash -c '
    index=$1
    stem="$output/$label-$index"
    if [[ -s "$stem.jsonl" ]]; then
      exit 0
    fi
    for attempt in 1 2; do
      if python scripts/stage3_pilot.py --full --shard-count "$shards" \
        --shard-index "$index" --model "$model" --base-url "$endpoint" \
        --rounds "$rounds" --max-tokens "$tokens" >"$stem.partial" 2>>"$stem.stderr"; then
        mv "$stem.partial" "$stem.jsonl"
        exit 0
      fi
      sleep 3
    done
    exit 1
  ' _ '{}'
}

if [[ ${1:-} == mistral5 ]]; then
  run_arm mistral5 "${STAGE3_MISTRAL_ENDPOINT:-http://192.168.0.211:8004/v1}" nemochonk-nano
  python scripts/summarize_stage3.py "$output" qwen4 gemma mistral5 >"$output/summary.next"
  mv "$output/summary.next" "$output/summary.json"
  exit 0
fi

run_arm qwen4 "${STAGE3_QWEN_ENDPOINT:-http://192.168.0.211:8001/v1}" nvidia/Qwen4-35B-A3B-NVFP4 &
qwen_pid=$!
run_arm gemma "${STAGE3_GEMMA_ENDPOINT:-http://192.168.0.212:8010/v1}" nvidia/Gemma-4-26B-A4B-NVFP4 &
gemma_pid=$!
status=0
wait "$qwen_pid" || status=1
wait "$gemma_pid" || status=1
if [[ $status == 0 ]]; then
  python scripts/summarize_stage3.py "$output" >"$output/summary.json"
fi
exit "$status"
