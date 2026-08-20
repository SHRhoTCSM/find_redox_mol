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

RESULT_ARTIFACTS=(
  "${SUMMARY_JSON}"
  "${SUMMARY_CSV}"
  "${MINIMA_CSV}"
  "${SUMMARY_PNG}"
)

archive_previous_result_artifacts() {
  local artifact
  local found=0
  for artifact in "${RESULT_ARTIFACTS[@]}"; do
    if [[ -e "${artifact}" || -L "${artifact}" ]]; then
      if [[ ! -f "${artifact}" && ! -L "${artifact}" ]]; then
        printf 'Refusing to archive non-file result path: %s\n' "${artifact}" >&2
        return 1
      fi
      found=1
    fi
  done
  if [[ "${found}" == "0" ]]; then
    return 0
  fi

  local history_root="${PROJECT_ROOT}/.result_history"
  local archive_dir
  mkdir -p -- "${history_root}"
  archive_dir="$(
    mktemp -d "${history_root}/result_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX"
  )"
  for artifact in "${RESULT_ARTIFACTS[@]}"; do
    if [[ -e "${artifact}" || -L "${artifact}" ]]; then
      mv -- "${artifact}" "${archive_dir}/$(basename "${artifact}")"
    fi
  done
  printf 'Archived previous result artifacts: %s\n' "${archive_dir}"
}

archive_previous_result_artifacts

require_fresh_nonempty_regular_file() {
  local producer="$1"
  local artifact="$2"
  if [[ ! -f "${artifact}" || -L "${artifact}" || ! -s "${artifact}" ]]; then
    printf '%s reported success but did not write a fresh, non-empty regular file: %s\n' \
      "${producer}" "${artifact}" >&2
    return 1
  fi
}

"${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/collect_liec_n_pcm_results.py" \
  --project-root "${PROJECT_ROOT}" \
  --direction "${DIRECTION}" \
  --output-json "${SUMMARY_JSON}"
require_fresh_nonempty_regular_file "collector" "${SUMMARY_JSON}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/render_liec_n_pcm_summary.py" \
  --input-json "${SUMMARY_JSON}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-minima-csv "${MINIMA_CSV}" \
  --output-png "${SUMMARY_PNG}"
require_fresh_nonempty_regular_file "renderer" "${SUMMARY_CSV}"
require_fresh_nonempty_regular_file "renderer" "${MINIMA_CSV}"

printf '\nResult artifacts:\n'
printf '  JSON: %s\n' "${SUMMARY_JSON}"
printf '  per-conformer stage table: %s\n' "${SUMMARY_CSV}"
printf '  sampled-state minima table: %s\n' "${MINIMA_CSV}"
if [[ -f "${SUMMARY_PNG}" && ! -L "${SUMMARY_PNG}" && -s "${SUMMARY_PNG}" ]]; then
  printf '  PNG status table: %s\n' "${SUMMARY_PNG}"
fi
