#!/usr/bin/env bash
# Single-instance persistent Linux launcher for DriveSense-X V2.1 Phase 0B (survives SSH disconnect).
# Enforces deterministic output-dir lock & unit name so duplicate launches fail closed.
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
ABS_OUT="$(cd "${OUTPUT_DIR}" && pwd)"
DIR_HASH="$(printf '%s' "${ABS_OUT}" | sha256sum | cut -c1-12)"

LOG_FILE="${ABS_OUT}/watchdog/launcher.log"
LOCK_FILE="${ABS_OUT}/watchdog/.launcher.flock"
PID_FILE="${ABS_OUT}/watchdog/launcher.pid"
RECEIPT_FILE="${ABS_OUT}/watchdog/launcher_receipt.json"
UNIT="drivesense-phase0b-${DIR_HASH}"

# Refuse duplicate launch if existing launcher PID is alive or flock is held
if [ -f "${PID_FILE}" ]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "DUPLICATE_LAUNCHER_REFUSED: Phase 0B already running under PID=${OLD_PID} for ${ABS_OUT}" >&2
    exit 3
  fi
fi

CMD=(python3 "${REPO_ROOT}/scripts/phase0b/run_phase0b.py" --asset-root "${ASSET_ROOT}" --output-dir "${ABS_OUT}" "$@")

if command -v systemd-run >/dev/null 2>&1 && systemctl --user is-active default.target >/dev/null 2>&1; then
  if systemctl --user is-active "${UNIT}.service" >/dev/null 2>&1; then
    echo "DUPLICATE_SYSTEMD_UNIT_REFUSED: ${UNIT}.service is already active for ${ABS_OUT}" >&2
    exit 3
  fi
  systemd-run --user --unit="${UNIT}" --working-directory="${REPO_ROOT}" \
    --property="StandardOutput=append:${LOG_FILE}" \
    --property="StandardError=append:${LOG_FILE}" \
    flock -n "${LOCK_FILE}" "${CMD[@]}"
  printf '{"mode":"systemd-user","unit":"%s","lock":"%s","log":"%s","repo":"%s"}\n' \
    "${UNIT}" "${LOCK_FILE}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched single-instance systemd --user unit: ${UNIT} (log: ${LOG_FILE})"
else
  cd "${REPO_ROOT}"
  setsid nohup flock -n "${LOCK_FILE}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "${PID}" > "${PID_FILE}"
  printf '{"mode":"setsid-nohup-flock","pid":%d,"lock":"%s","log":"%s","repo":"%s"}\n' \
    "${PID}" "${LOCK_FILE}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched single-instance setsid+flock PID=${PID} (log: ${LOG_FILE})"
fi
