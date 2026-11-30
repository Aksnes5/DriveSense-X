#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  printf '%s\n' 'Usage: bash scripts/server-smoke.sh CONFIG VIDEO OUTPUT_DIR' >&2
  exit 2
fi
config=$1
video=$2
run=$3
mkdir -p "$run"
python -m drivesense doctor --config "$config" > "$run/environment.json"
python -m drivesense infer --config "$config" --source "$video" --source-kind video \
  --output "$run/smoke.tracks.jsonl" --video "$run/smoke.mp4"
