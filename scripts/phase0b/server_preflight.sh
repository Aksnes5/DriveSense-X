#!/usr/bin/env bash
# Zero-Agent, zero-sudo, idempotent server preflight for DriveSense-X V2.1 Phase 0B.
# Reuses existing .venv without modifying/reinstalling environments or touching other projects.
# Usage:
#   bash scripts/phase0b/server_preflight.sh <ASSET_ROOT> <OUTPUT_DIR> [EXPECTED_SHA] [EXTRA_RUN_ARGS...]
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <ASSET_ROOT> <OUTPUT_DIR> [EXPECTED_SHA] [extra args for run_phase0b.py]" >&2
  exit 2
fi

ASSET_ROOT="$1"
OUTPUT_DIR="$2"
shift 2
EXPECTED_SHA=""
if [ "$#" -ge 1 ] && [[ "$1" != --* ]]; then
  EXPECTED_SHA="$1"
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
mkdir -p "${OUTPUT_DIR}/audits"
ABS_OUT="$(cd "${OUTPUT_DIR}" && pwd)"

# Reuse existing repo .venv (or active VIRTUAL_ENV) without ever deleting/reinstalling!
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
  PY="${VIRTUAL_ENV}/bin/python"
elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "[1/3] Environment, Git SHA, Disk, GPU & Dependency Preflight (${PY})..."
ENV_ARGS=(
  "${REPO_ROOT}/scripts/phase0b/server_env_check.py"
  --repo-root "${REPO_ROOT}"
  --asset-root "${ASSET_ROOT}"
  --output-dir "${ABS_OUT}"
  --require-gpu-deps
  --output "${ABS_OUT}/audits/preflight_env_report.json"
)
if [ -n "${EXPECTED_SHA}" ]; then
  ENV_ARGS+=(--expected-sha "${EXPECTED_SHA}")
fi
"${PY}" "${ENV_ARGS[@]}"

echo "[2/3] Evaluator & TrackEval Micro-Integration Preflight Gate..."
(cd "${REPO_ROOT}" && "${PY}" -m pytest tests/test_trackeval_real_interface.py tests/test_workflow.py -k "trackeval or section7 or layer1 or layer2" -q)

echo "[3/3] Pinned Historical SHA Asset Binding + 45-Task Real CLI + Strict A/B Dry-Run..."
"${PY}" "${REPO_ROOT}/scripts/phase0b/run_phase0b.py" \
  --asset-root "${ASSET_ROOT}" \
  --output-dir "${ABS_OUT}" \
  --dry-run "$@"

echo "SERVER_PREFLIGHT_PASSED: Ready to launch persistent execution via scripts/phase0b/launch_phase0b_linux.sh"
