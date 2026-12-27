#!/usr/bin/env bash
set -euo pipefail

# DriveSense-X V4 — One-Command Unattended ~48-Hour Single-RTX-A6000 Launcher
#
# Runs S0_preflight synchronously (~15-25s) so all assets, leak-free YAML, GPU guard,
# and pretrained weights are verified BEFORE detaching the 48-hour campaign safely
# via nohup setsid (SSH-disconnect proof, auto-resumable on restart).
#
# Example on your RTX A6000 server:
#   bash scripts/v4_core_gpu_campaign/launch_v4_48h.sh \
#     --assets-root /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense \
#     --output-dir  /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/runs/v4_48h_20261228 \
#     --device cuda:0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

OUTPUT_DIR=""
ASSETS_ROOT=""
TARGET_STAGE="all"
PYTHON_BIN="${PYTHON_BIN:-}"
SKIP_PREFLIGHT=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --assets-root)
      ASSETS_ROOT="$2"
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    --stage)
      TARGET_STAGE="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --skip-sync-preflight)
      SKIP_PREFLIGHT=1
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --output-dir is required." >&2
  echo "Usage: bash scripts/v4_core_gpu_campaign/launch_v4_48h.sh --assets-root <SERVER_ROOT> --output-dir <OUT_DIR> --device cuda:0" >&2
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
PID_FILE="${OUTPUT_DIR}/v4_campaign.pid"
LOG_FILE="${OUTPUT_DIR}/logs/v4_48h_master.log"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "DriveSense-X V4 48h campaign is ALREADY RUNNING (PID=${OLD_PID})."
    echo "Monitor with: tail -f ${LOG_FILE}"
    exit 0
  fi
fi

export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Preserve user LD_LIBRARY_PATH and auto-prepend local NVML/CUDA compat libs if present
if [[ -n "${ASSETS_ROOT}" ]]; then
  for lib_dir in "${ASSETS_ROOT}/nvml_compat" "${ASSETS_ROOT}/cuda_compat" "${ASSETS_ROOT}/lib"; do
    if [[ -d "${lib_dir}" ]]; then
      export LD_LIBRARY_PATH="${lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  done
fi

cd "${REPO_ROOT}"

echo "========================================================================"
echo " DriveSense-X V4 — 48-Hour Single-RTX-A6000 Deep Training Campaign"
echo "========================================================================"
echo "  Repo:   ${REPO_ROOT}"
echo "  Python: ${PYTHON_BIN}"
echo "  Output: ${OUTPUT_DIR}"
echo "  Stage:  ${TARGET_STAGE}"
echo "  Log:    ${LOG_FILE}"
echo "========================================================================"

if [[ "${SKIP_PREFLIGHT}" -eq 0 && "${TARGET_STAGE}" != "S0_preflight" ]]; then
  echo "[1/2] Running synchronous S0_preflight check before detaching..."
  "${PYTHON_BIN}" -u scripts/v4_core_gpu_campaign/run_v4_48h_campaign.py \
    --stage S0_preflight "${EXTRA_ARGS[@]}" | tee -a "${LOG_FILE}"
  echo ""
  echo "[OK] S0_preflight PASSED! All assets, leak-free YAML, weights, and GPU verified."
fi

echo "[2/2] Detaching full 48-hour campaign (--stage ${TARGET_STAGE}) via nohup setsid..."
nohup setsid "${PYTHON_BIN}" -u scripts/v4_core_gpu_campaign/run_v4_48h_campaign.py \
  --stage "${TARGET_STAGE}" "${EXTRA_ARGS[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

echo ""
echo "STARTED DETACHED 48-HOUR CAMPAIGN (PID=${NEW_PID}). Safe to disconnect SSH now."
echo "  Live log:       tail -f ${LOG_FILE}"
echo "  Heartbeat JSON: cat ${OUTPUT_DIR}/campaign_heartbeat.json"
echo "  Stage receipts: ls -la ${OUTPUT_DIR}/receipts"
echo "  Safe stop:      kill -TERM ${NEW_PID}"
echo "  Auto-resume:    re-run this exact same launch command (completed stages & epochs auto-skip/resume)."
