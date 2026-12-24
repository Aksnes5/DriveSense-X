#!/usr/bin/env bash
set -euo pipefail

# One-command zero-Agent persistent launcher for the DriveSense-X V3 single-A6000 suite.
# Usage:
#   bash scripts/v3_showcase/launch_a6000.sh \
#       --output-dir /path/to/runs/v3_showcase \
#       --assets-root /path/to/server_assets \
#       --device cuda:0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

OUTPUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --output-dir is required." >&2
  echo "Example: bash scripts/v3_showcase/launch_a6000.sh --output-dir /data/runs/v3_showcase --assets-root /data/drivesense --device cuda:0" >&2
  exit 2
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    PYTHON_BIN="$(command -v python)"
  fi
fi

mkdir -p "${OUTPUT_DIR}/logs"
PID_FILE="${OUTPUT_DIR}/v3_suite.pid"
LOG_FILE="${OUTPUT_DIR}/logs/v3_suite_master.log"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "DriveSense-X V3 suite is already running (PID=${OLD_PID})."
    echo "Monitor with: tail -f ${LOG_FILE}"
    exit 0
  fi
fi

echo "Launching DriveSense-X V3 A6000 Showcase Suite..."
echo "  Repo:   ${REPO_ROOT}"
echo "  Python: ${PYTHON_BIN}"
echo "  Output: ${OUTPUT_DIR}"
echo "  Log:    ${LOG_FILE}"

cd "${REPO_ROOT}"
nohup setsid "${PYTHON_BIN}" -u scripts/v3_showcase/run_a6000_suite.py "${EXTRA_ARGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

echo ""
echo "Started detached background runner (PID=${NEW_PID}). Safe to disconnect SSH."
echo "  Tail log:     tail -f ${LOG_FILE}"
echo "  Check status: ps -p ${NEW_PID} -o pid,etime,cmd && ls -la ${OUTPUT_DIR}/receipts"
echo "  Safe stop:    kill -TERM ${NEW_PID}"
