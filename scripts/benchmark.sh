#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  printf '%s\n' 'Usage: bash scripts/benchmark.sh CONFIG BDD_ROOT CACHE SPLIT_POLICY OUTPUT_DIR CASE [CASE...]' >&2
  exit 2
fi
config=$1
raw=$2
cache=$3
policy=$4
output=$5
shift 5
cases=()
for case_name in "$@"; do
  cases+=(--case "$case_name")
done
python -m drivesense run-experiments --config "$config" --matrix configs/experiments.v1.json \
  --source "$raw/images/track/val" --source-kind mot \
  --ground-truth "$raw/labels/box_track_20/val" --cache "$cache" \
  --split-policy "$policy" --evaluation-role development --output "$output" "${cases[@]}"
