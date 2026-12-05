#!/usr/bin/env bash
# Single-instance persistent Linux launcher & safe control script for DriveSense-X V2.1 Phase 0B.
# Survives SSH disconnect; reuses existing .venv without sudo; never touches foreign GPU processes.
# Usage:
#   bash scripts/phase0b/launch_phase0b_linux.sh <ASSET_ROOT> <OUTPUT_DIR> [EXTRA_ARGS...]
#   bash scripts/phase0b/launch_phase0b_linux.sh --status <OUTPUT_DIR>
#   bash scripts/phase0b/launch_phase0b_linux.sh --stop   <OUTPUT_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
V22_MODE=false
UNIT_PREFIX=drivesense-phase0b
if [[ "${1:-}" == "--v22" ]]; then
  V22_MODE=true
  UNIT_PREFIX=drivesense-v22
  shift
fi

# Prefer active VIRTUAL_ENV or repo .venv without modifying/reinstalling anything
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
  PY="${VIRTUAL_ENV}/bin/python"
elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  if "${V22_MODE}"; then
    echo "Activate the approved virtual environment or provide the checkout .venv" >&2
    exit 2
  fi
  PY="$(command -v python3)"
fi

if [ "$#" -ge 2 ] && { [ "$1" = "--status" ] || [ "$1" = "--stop" ]; }; then
  ACTION="$1"
  OUTPUT_DIR="$2"
  ABS_OUT="$(cd "${OUTPUT_DIR}" && pwd)"
  DIR_HASH="$(printf '%s' "${ABS_OUT}" | sha256sum | cut -c1-12)"
  UNIT="${UNIT_PREFIX}-${DIR_HASH}"
  PID_FILE="${ABS_OUT}/watchdog/launcher.pid"
  if [ "${ACTION}" = "--status" ]; then
    echo "=== Phase 0B Status (${ABS_OUT}) ==="
    if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active "${UNIT}.service" >/dev/null 2>&1; then
      echo "launcher: ACTIVE (systemd-user ${UNIT}.service)"
    elif [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      echo "launcher: ACTIVE (PID=$(cat "${PID_FILE}"))"
    else
      echo "launcher: STOPPED"
    fi
    if [ -f "${ABS_OUT}/watchdog/watchdog_state.json" ]; then
      "${PY}" -c "import json, collections; d=json.load(open('${ABS_OUT}/watchdog/watchdog_state.json')); c=collections.Counter(v.get('status') for v in d.get('tasks',{}).values()); print('tasks:', dict(c)); print('updated_at:', d.get('updated_at'))"
    fi
    exit 0
  fi
  # Safe own-process stop only (never kills foreign GPU processes!)
  if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active "${UNIT}.service" >/dev/null 2>&1; then
    systemctl --user stop "${UNIT}.service"
    echo "Stopped own systemd-user unit ${UNIT}.service"
  elif [ -f "${PID_FILE}" ]; then
    OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
      kill -TERM -- "-${OLD_PID}" 2>/dev/null || kill -TERM "${OLD_PID}" 2>/dev/null || true
      echo "Sent SIGTERM to own launcher process group PID=${OLD_PID}"
    else
      echo "Launcher PID=${OLD_PID:-none} already stopped"
    fi
  else
    echo "No active launcher found for ${ABS_OUT}"
  fi
  exit 0
fi

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <ASSET_ROOT> <OUTPUT_DIR> [extra args passed to run_phase0b.py]" >&2
  echo "       $0 --status <OUTPUT_DIR>" >&2
  echo "       $0 --stop   <OUTPUT_DIR>" >&2
  exit 2
fi

ASSET_ROOT="$1"
OUTPUT_DIR="$2"
shift 2

if "${V22_MODE}"; then
  if [[ ! "${ASSET_ROOT}" =~ ^[0-9a-f]{40}$ ]] || [[ "$(git -C "${REPO_ROOT}" rev-parse HEAD)" != "${ASSET_ROOT}" ]] \
      || [[ -n "$(git -C "${REPO_ROOT}" status --porcelain --untracked-files=normal)" ]] \
      || [[ ! -f "${OUTPUT_DIR}/resolved_assets.json" || ! -f "${OUTPUT_DIR}/dag.json" ]]; then
    echo "V2.2 requires the approved clean SHA and a prepared run directory" >&2
    exit 2
  fi
fi

mkdir -p "${OUTPUT_DIR}/watchdog"
ABS_OUT="$(cd "${OUTPUT_DIR}" && pwd)"
DIR_HASH="$(printf '%s' "${ABS_OUT}" | sha256sum | cut -c1-12)"

LOG_FILE="${ABS_OUT}/watchdog/launcher.log"
LOCK_FILE="${ABS_OUT}/watchdog/.launcher.flock"
PID_FILE="${ABS_OUT}/watchdog/launcher.pid"
RECEIPT_FILE="${ABS_OUT}/watchdog/launcher_receipt.json"
UNIT="${UNIT_PREFIX}-${DIR_HASH}"

# Refuse duplicate launch if existing launcher PID is alive
if [ -f "${PID_FILE}" ]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [ -n "${OLD_PID}" ] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "DUPLICATE_LAUNCHER_REFUSED: Phase 0B already running under PID=${OLD_PID} for ${ABS_OUT}" >&2
    exit 3
  fi
fi

SYSTEMD_ENV=()
if "${V22_MODE}"; then
  CMD=("${PY}" "${REPO_ROOT}/scripts/phase0b/prepare_v2_2_detector_first.py" worker
       --expected-code-sha "${ASSET_ROOT}" --output-dir "${ABS_OUT}" "$@")
  SYSTEMD_ENV+=(--setenv="PYTHONPATH=${PYTHONPATH:-}")
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    SYSTEMD_ENV+=(--setenv="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}")
  fi
else
  CMD=("${PY}" "${REPO_ROOT}/scripts/phase0b/run_phase0b.py" --asset-root "${ASSET_ROOT}" --output-dir "${ABS_OUT}" "$@")
fi

if command -v systemd-run >/dev/null 2>&1 && systemctl --user is-active default.target >/dev/null 2>&1 \
    && { ! "${V22_MODE}" || [[ "$(loginctl show-user "$(id -u)" -p Linger --value 2>/dev/null)" == yes ]]; }; then
  if systemctl --user is-active "${UNIT}.service" >/dev/null 2>&1; then
    echo "DUPLICATE_SYSTEMD_UNIT_REFUSED: ${UNIT}.service is already active for ${ABS_OUT}" >&2
    exit 3
  fi
  systemd-run --user --unit="${UNIT}" --working-directory="${REPO_ROOT}" \
    --property="StandardOutput=append:${LOG_FILE}" \
    --property="StandardError=append:${LOG_FILE}" \
    "${SYSTEMD_ENV[@]}" \
    flock -n "${LOCK_FILE}" "${CMD[@]}"
  printf '{"mode":"systemd-user","unit":"%s","python":"%s","lock":"%s","log":"%s","repo":"%s"}\n' \
    "${UNIT}" "${PY}" "${LOCK_FILE}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched single-instance systemd --user unit: ${UNIT} (log: ${LOG_FILE})"
else
  cd "${REPO_ROOT}"
  setsid nohup flock -n "${LOCK_FILE}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "${PID}" > "${PID_FILE}"
  printf '{"mode":"setsid-nohup-flock","pid":%d,"python":"%s","lock":"%s","log":"%s","repo":"%s"}\n' \
    "${PID}" "${PY}" "${LOCK_FILE}" "${LOG_FILE}" "${REPO_ROOT}" > "${RECEIPT_FILE}"
  echo "Launched single-instance setsid+flock PID=${PID} (log: ${LOG_FILE})"
fi
