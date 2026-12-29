#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=runs/stage4-codex
mkdir -p "$output"
exec 9>"$output/runner.lock"
flock -n 9

seq 0 31 | xargs -P "${STAGE4_WORKERS:-3}" -I '{}' \
  python scripts/stage3_handoff.py 0 unused "$output" '{}' --codex
python scripts/summarize_stage4.py "$output/codex" runs/stage3-handoff/mistral5 > "$output/RESULTS.next"
mv "$output/RESULTS.next" "$output/RESULTS.md"
