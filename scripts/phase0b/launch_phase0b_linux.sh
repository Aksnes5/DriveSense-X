#!/usr/bin/env bash
# Persistent Linux launcher for DriveSense-X V2.1 Phase 0B (survives SSH disconnect).
# Usage:
#   bash scripts/phase0b/launch_phase0b_linux.sh <ASSET_ROOT> <OUTPUT_DIR> [EXTRA_ARGS...]
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <ASSET_ROOT> <OUTPUT_DIR> [extra args passed to run_phase0b.py]" >&2
  exit 2
fi

ASSET_ROOT="$1"
OUTPUT_DIR="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
mkdir -p "${OUTPUT_DIR}/watchdog"

LOG_FILE="${OUTPUT_DIR}/watchdog/launcher.log"
PID_FILE="${OUTPUT_DIR}/watchdog/launcher.pid"
RECEIPT_FILE="${OUTPUT_DIR}/watchdog/launcher_receipt.json"

CMD=(python3 "${REPO_ROOT}/scripts/phase0b/run_phase0b.py" --asset-root "${ASSET_ROOT}" --output-dir "${OUTPUT_DIR}" "$@")

if command -v systemd-run >/dev/null 2>&1 && systemctl --user is-active default.target >/dev/null 2>&1; then
  UNIT="drivesense-phase0b-$(date +%Y%m%d-%H%M%S)"
  systemd-run --user --unit="${UNIT}" --working-directory="${REPO_ROOT}" \
    --property="StandardOutput=append:${LOG_FILE}" \
    --property="StandardError=append:${LOG_FILE}" \
    "${CMD[@]}"
  printf '{"mode":"systemd-user","unit":"%s","log":"%s","repo":"%s"}\n' "${UNIT}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched via systemd --user unit: ${UNIT} (log: ${LOG_FILE})"
else
  cd "${REPO_ROOT}"
  setsid nohup "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "${PID}" > "${PID_FILE}"
  printf '{"mode":"setsid-nohup","pid":%d,"log":"%s","repo":"%s"}\n' "${PID}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched via setsid nohup PID=${PID} (log: ${LOG_FILE})"
fi
