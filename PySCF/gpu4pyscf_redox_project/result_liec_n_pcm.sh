#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PROJECT_ROOT="${LIEC_RESULTS_ROOT:-${SCRIPT_DIR}/runs/liec_n_pcm}"
DIRECTION="${DIRECTION:-reduction}"

SUMMARY_JSON="${PROJECT_ROOT}/summary.json"
SUMMARY_CSV="${PROJECT_ROOT}/summary_stage_status.csv"
MINIMA_CSV="${PROJECT_ROOT}/summary_sampled_minima.csv"
SUMMARY_PNG="${PROJECT_ROOT}/summary_stage_status.png"

"${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/collect_liec_n_pcm_results.py" \
  --project-root "${PROJECT_ROOT}" \
  --direction "${DIRECTION}" \
  --output-json "${SUMMARY_JSON}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/render_liec_n_pcm_summary.py" \
  --input-json "${SUMMARY_JSON}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-minima-csv "${MINIMA_CSV}" \
  --output-png "${SUMMARY_PNG}"

printf '\nResult artifacts:\n'
printf '  JSON: %s\n' "${SUMMARY_JSON}"
printf '  per-conformer stage table: %s\n' "${SUMMARY_CSV}"
printf '  sampled-state minima table: %s\n' "${MINIMA_CSV}"
if [[ -f "${SUMMARY_PNG}" ]]; then
  printf '  PNG status table: %s\n' "${SUMMARY_PNG}"
fi
