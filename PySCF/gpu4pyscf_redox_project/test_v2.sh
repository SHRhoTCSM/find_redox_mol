#!/usr/bin/env bash
set -euo pipefail

# Canonical schema-v2 direct-solvent one-batch runner.
# No scientific option is silently selected here. Example:
#
#   OPT_XC=b3lyp OPT_BASIS='6-311++g(d,p)' \
#   FINAL_XC=wb97x-d3bj FINAL_BASIS=def2-tzvpd \
#   SOLVENT_MODEL=pcm THERMAL_PHASE=pcm \
#   PCM_METHOD=IEF-PCM PCM_EPS=18.5 PCM_LEBEDEV_ORDER=29 \
#   DIRECTION_MODE=reduction \
#   THERMAL_MODEL=both \
#   ./test_v2.sh <input.csv> <project-root> <reference-profile.json>

INPUT_CSV="${1:?Pass an input CSV with metadata_file and cluster_file columns}"
PROJECT_ROOT="${2:?Pass the explicit output project root}"
REFERENCE_PROFILE_JSON="${3:?Pass a sourced reference-electrode/qRRHO profile JSON}"
PYTHON_BIN="${PYTHON_BIN:-python}"

: "${OPT_XC:?Set OPT_XC explicitly}"
: "${OPT_BASIS:?Set OPT_BASIS explicitly}"
: "${FINAL_XC:?Set FINAL_XC explicitly}"
: "${FINAL_BASIS:?Set FINAL_BASIS explicitly}"
: "${SOLVENT_MODEL:?Set SOLVENT_MODEL=gas, smd, or pcm explicitly}"
: "${THERMAL_PHASE:?Set THERMAL_PHASE=gas, smd, or pcm explicitly}"
: "${DIRECTION_MODE:?Set DIRECTION_MODE=reduction, oxidation, both, safe, or none}"
: "${THERMAL_MODEL:?Set THERMAL_MODEL=rrho, qrrho, or both explicitly}"

if [[ "${THERMAL_PHASE}" != "${SOLVENT_MODEL}" ]]; then
  echo "THERMAL_PHASE must exactly match SOLVENT_MODEL; mixed-phase assembly is forbidden" >&2
  exit 2
fi

cmd=(
  "${PYTHON_BIN}" scripts/run_redox_pipeline_v2.py
  --input-csv "${INPUT_CSV}"
  --project-root "${PROJECT_ROOT}"
  --stages all
  --direction-mode "${DIRECTION_MODE}"
  --opt-xc "${OPT_XC}"
  --opt-basis "${OPT_BASIS}"
  --final-xc "${FINAL_XC}"
  --final-basis "${FINAL_BASIS}"
  --solvent-model "${SOLVENT_MODEL}"
  --thermal-phase "${THERMAL_PHASE}"
  --thermal-model "${THERMAL_MODEL}"
  --reference-profile-json "${REFERENCE_PROFILE_JSON}"
  --adiabatic-opt-level low
)

case "${SOLVENT_MODEL}" in
  gas)
    ;;
  smd)
    ;;
  pcm)
    : "${PCM_METHOD:?Set PCM_METHOD explicitly}"
    : "${PCM_EPS:?Set PCM_EPS explicitly}"
    : "${PCM_LEBEDEV_ORDER:?Set PCM_LEBEDEV_ORDER explicitly}"
    cmd+=(
      --pcm-method "${PCM_METHOD}"
      --pcm-eps "${PCM_EPS}"
      --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
    )
    ;;
  *)
    echo "SOLVENT_MODEL must be gas, smd, or pcm" >&2
    exit 2
    ;;
esac

"${cmd[@]}"
