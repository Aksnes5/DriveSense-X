#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 ]]; then
  printf '%s\n' 'Usage: bash scripts/benchmark.sh CONFIG BDD_ROOT CACHE OUTPUT_DIR CASE [CASE...]' >&2
  exit 2
fi
config=$1
raw=$2
cache=$3
output=$4
shift 4
cases=()
for case_name in "$@"; do
  cases+=(--case "$case_name")
done
python -m drivesense run-experiments --config "$config" --matrix configs/experiments.v1.json \
  --source "$raw/images/track/val" --source-kind mot \
  --ground-truth "$raw/labels/box_track_20/val" --cache "$cache" --output "$output" "${cases[@]}"
