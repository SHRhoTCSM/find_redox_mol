#!/bin/bash
set -euo pipefail

# Li+(EC)_n (n=1..4) IEF-PCM(eps=33.6) redox-potential screening.
# Background/decisions: see plan_Li_EC_n.md (this project directory).
#
# Structural design:
#   Three independent, successful remote stage-1 JSONs are used as conformer
#   sources.  Their *input_xyz_path* structures are read at runtime.  For each
#   source, scripts/prepare_liec_n_conformers.py retains the n closest EC
#   fragments by Li--carbonyl-O distance for n=1..4.  This gives 3 conformers
#   per n (12 jobs total) with collision-free tags and result directories.
#   Every generated structure is re-optimized from scratch at eps=33.6.
#
# This script calls schema-v2 stage scripts directly (not run_redox_pipeline_v2.py,
# which hardcodes max_geometry_steps=200). It must run where GPU4PySCF/PySCF and a
# GPU are available (the remote server), not on this local Windows checkout.
#
# Usage:
#   bash run_liec_n_pcm.sh [PROJECT_ROOT]
#
# Key env overrides (all optional, defaults shown):
#   SOURCE_STAGE1_JSONS="/path/a.opt_q.json /path/b.opt_q.json /path/c.opt_q.json"
#                                                   # exactly three
#   OPT_XC=wb97x-d3bj OPT_BASIS=def2-svpd        # stage1 geometry-optimization level
#   FINAL_XC=wb97x-d3bj FINAL_BASIS=def2-tzvpd   # stage2+ single-point level (paper-matching basis)
#   PCM_METHOD=IEF-PCM PCM_EPS=33.6 PCM_LEBEDEV_ORDER=29
#   MAXSTEPS=200                                  # stage1/stage4 geometry optimization step cap
#   AUTO_GEOM_RETRY=1 GEOM_RETRY_MAX=3            # bounded geometry corrections
#   GEOM_CONTINUE_STEPS=50 GEOM_TREND_WINDOW=20   # checkpoint continuation policy
#   GEOM_RETRY_TRUST=0.05 GEOM_RETRY_TMAX=0.15    # used only when progress stalls
#   FREQUENCY_EXACT_HESSIAN_MAX=1                  # one CalcFC-like retry after 3/3 mode displacements
#   ALLOW_LEGACY_GEOM_RETRY=0                       # explicit unsafe one-time import opt-in
#   SCF_RECOVERY_FRESH_GUESSES="atom huckel"        # safe Stage4 GPU fresh-density order
#   SCF_RECOVERY_SEED_BASIS=def2-svp                # density only; use none to disable
#   SCF_RECOVERY_FINAL_SEED_BASIS=def2-tzvp          # final SP: TZVP -> TZVPD density
#   SCF_RECOVERY_NEWTON=1                           # one bounded final Newton/CIAH seed
#   DIRECTION=reduction THERMAL_MODEL=both
#   RUN_STAGE5=1                                  # set to 0 while debugging electronic roots
#   REFERENCE_PROFILE_JSON=profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json
#   RUN_STAGE3=0                                  # set to 1 for the diagnostic fixed-geometry stage3 run
#   RUN_RADICAL_ANALYSIS=1 CUBE_RESOLUTION_BOHR=0.25 CUBE_MARGIN_BOHR=5.0
#   RADICAL_LOCALIZATION_THRESHOLD=0.55 RADICAL_LOCALIZATION_MARGIN=0.15
#   ALLOW_EXTREME_CHARGE=0                         # set 1 to acknowledge fragile |charge|>1 states
#   GPU_UTILIZATION_THRESHOLD=                     # optional 0..100 handler admission gate
#   GPU_POLL_SECONDS=10.0
#   MAX_CENTER_GRADIENT_AU=3.0e-4 MAX_HESSIAN_ANTISYMMETRY=1.0e-5
#   CUDA_COMPAT=/usr/local/cuda-12.8/compat       # set empty to disable; same default as run_redox_pipeline.py
#   MAX_PARALLEL=1                                 # simultaneous GPU jobs; raise only when resources allow
#   FORCE=0                                        # default: strict-current resume/skip
#   ONLY_TAGS="LiEC3_conf01_... LiEC4_conf03_..." # exact-tag allowlist; blank runs all jobs
#   RETRY_ENGINE=handler                            # generic typed handler (default); legacy for A/B

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PROJECT_ROOT="${1:-runs/liec_n_pcm}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-gpu}"

# Same CUDA forward-compat shim as run_redox_pipeline.py's build_subprocess_env()
# (scripts/run_redox_pipeline.py:68-95). Needed because this script calls the
# stage1-5 scripts directly instead of going through run_command(), which is
# where run_redox_pipeline.py/run_redox_pipeline_v2.py normally set this.
# Without it, GPU4PySCF/CuPy can fail with "the provided PTX was compiled with
# an unsupported toolchain" on CUDA driver/toolkit version mismatches.
CUDA_COMPAT="${CUDA_COMPAT-/usr/local/cuda-12.8/compat}"
if [[ -n "${CUDA_COMPAT}" && -d "${CUDA_COMPAT}" ]]; then
  export LD_LIBRARY_PATH="${CUDA_COMPAT}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export PYTHONUTF8=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"

OPT_XC="${OPT_XC:-wb97x-d3bj}"
OPT_BASIS="${OPT_BASIS:-def2-svpd}"
FINAL_XC="${FINAL_XC:-wb97x-d3bj}"
FINAL_BASIS="${FINAL_BASIS:-def2-tzvpd}"
PCM_METHOD="${PCM_METHOD:-IEF-PCM}"
PCM_EPS="${PCM_EPS:-33.6}"
PCM_LEBEDEV_ORDER="${PCM_LEBEDEV_ORDER:-29}"
MAXSTEPS="${MAXSTEPS:-200}"
AUTO_GEOM_RETRY="${AUTO_GEOM_RETRY:-1}"
GEOM_RETRY_MAX="${GEOM_RETRY_MAX:-3}"
GEOM_CONTINUE_STEPS="${GEOM_CONTINUE_STEPS:-50}"
GEOM_TREND_WINDOW="${GEOM_TREND_WINDOW:-20}"
GEOM_RETRY_TRUST="${GEOM_RETRY_TRUST:-0.05}"
GEOM_RETRY_TMAX="${GEOM_RETRY_TMAX:-0.15}"
FREQUENCY_EXACT_HESSIAN_MAX="${FREQUENCY_EXACT_HESSIAN_MAX:-1}"
ALLOW_LEGACY_GEOM_RETRY="${ALLOW_LEGACY_GEOM_RETRY:-0}"
SCF_RECOVERY_FRESH_GUESSES="${SCF_RECOVERY_FRESH_GUESSES:-atom huckel}"
SCF_RECOVERY_SEED_BASIS="${SCF_RECOVERY_SEED_BASIS:-def2-svp}"
SCF_RECOVERY_FINAL_SEED_BASIS="${SCF_RECOVERY_FINAL_SEED_BASIS:-def2-tzvp}"
SCF_RECOVERY_NEWTON="${SCF_RECOVERY_NEWTON:-1}"
DIRECTION="${DIRECTION:-reduction}"
THERMAL_MODEL="${THERMAL_MODEL:-both}"
RUN_STAGE5="${RUN_STAGE5:-1}"
REFERENCE_PROFILE_JSON="${REFERENCE_PROFILE_JSON:-profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json}"
RUN_STAGE3="${RUN_STAGE3:-0}" # 0:skip 1:go
RUN_RADICAL_ANALYSIS="${RUN_RADICAL_ANALYSIS:-1}"
CUBE_RESOLUTION_BOHR="${CUBE_RESOLUTION_BOHR:-0.25}"
CUBE_MARGIN_BOHR="${CUBE_MARGIN_BOHR:-5.0}"
RADICAL_LOCALIZATION_THRESHOLD="${RADICAL_LOCALIZATION_THRESHOLD:-0.55}"
RADICAL_LOCALIZATION_MARGIN="${RADICAL_LOCALIZATION_MARGIN:-0.15}"
ALLOW_EXTREME_CHARGE="${ALLOW_EXTREME_CHARGE:-0}"
GPU_UTILIZATION_THRESHOLD="${GPU_UTILIZATION_THRESHOLD:-}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-10.0}"
MAX_CENTER_GRADIENT_AU="${MAX_CENTER_GRADIENT_AU:-3.0e-4}"
MAX_HESSIAN_ANTISYMMETRY="${MAX_HESSIAN_ANTISYMMETRY:-1.0e-5}"
FORCE="${FORCE:-0}" # 0: strict-current resume/skip; 1: pristine generation
# One geometry/Hessian job can occupy most of a GPU.  A larger value remains
# available as an explicit override for multi-GPU/resource-managed hosts, but
# is unsafe as the default on a single GPU.
MAX_PARALLEL="${MAX_PARALLEL:-1}" # simultaneous full GPU jobs
ONLY_TAGS="${ONLY_TAGS:-}"
RETRY_ENGINE="${RETRY_ENGINE:-handler}"

if [[ "${RETRY_ENGINE}" != "handler" && "${RETRY_ENGINE}" != "legacy" ]]; then
  echo "RETRY_ENGINE must be handler or legacy; got: ${RETRY_ENGINE}" >&2
  exit 2
fi

if ! [[ "${MAX_PARALLEL}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_PARALLEL must be a positive integer; got: ${MAX_PARALLEL}" >&2
  exit 2
fi
if [[ "${FORCE}" != "0" && "${FORCE}" != "1" ]]; then
  echo "FORCE must be 0 or 1; got: ${FORCE}" >&2
  exit 2
fi
if [[ "${AUTO_GEOM_RETRY}" != "0" && "${AUTO_GEOM_RETRY}" != "1" ]]; then
  echo "AUTO_GEOM_RETRY must be 0 or 1; got: ${AUTO_GEOM_RETRY}" >&2
  exit 2
fi
if [[ "${ALLOW_LEGACY_GEOM_RETRY}" != "0" && "${ALLOW_LEGACY_GEOM_RETRY}" != "1" ]]; then
  echo "ALLOW_LEGACY_GEOM_RETRY must be 0 or 1; got: ${ALLOW_LEGACY_GEOM_RETRY}" >&2
  exit 2
fi
if [[ "${ALLOW_EXTREME_CHARGE}" != "0" && "${ALLOW_EXTREME_CHARGE}" != "1" ]]; then
  echo "ALLOW_EXTREME_CHARGE must be 0 or 1; got: ${ALLOW_EXTREME_CHARGE}" >&2
  exit 2
fi
if [[ "${SCF_RECOVERY_NEWTON}" != "0" && "${SCF_RECOVERY_NEWTON}" != "1" ]]; then
  echo "SCF_RECOVERY_NEWTON must be 0 or 1; got: ${SCF_RECOVERY_NEWTON}" >&2
  exit 2
fi
if [[ "${FREQUENCY_EXACT_HESSIAN_MAX}" != "0" && "${FREQUENCY_EXACT_HESSIAN_MAX}" != "1" ]]; then
  echo "FREQUENCY_EXACT_HESSIAN_MAX must be 0 or 1; got: ${FREQUENCY_EXACT_HESSIAN_MAX}" >&2
  exit 2
fi
read -r -a SCF_RECOVERY_GUESS_LIST <<< "${SCF_RECOVERY_FRESH_GUESSES}"
if [[ "${#SCF_RECOVERY_GUESS_LIST[@]}" -eq 0 ]]; then
  echo "SCF_RECOVERY_FRESH_GUESSES must contain at least one guess" >&2
  exit 2
fi
for scf_guess in "${SCF_RECOVERY_GUESS_LIST[@]}"; do
  case "${scf_guess}" in
    atom|vsap|minao|huckel) ;;
    *)
      echo "Unsupported SCF recovery guess: ${scf_guess}" >&2
      exit 2
      ;;
  esac
done
if [[ -z "${SCF_RECOVERY_SEED_BASIS}" ]]; then
  echo "SCF_RECOVERY_SEED_BASIS must be a basis name or 'none'" >&2
  exit 2
fi
if [[ -z "${SCF_RECOVERY_FINAL_SEED_BASIS}" ]]; then
  echo "SCF_RECOVERY_FINAL_SEED_BASIS must be a basis name or 'none'" >&2
  exit 2
fi
EXTREME_CHARGE_ARGS=()
if [[ "${ALLOW_EXTREME_CHARGE}" == "1" ]]; then
  EXTREME_CHARGE_ARGS+=(--allow-extreme-charge)
fi
for integer_setting in MAXSTEPS GEOM_CONTINUE_STEPS GEOM_TREND_WINDOW; do
  integer_value="${!integer_setting}"
  if ! [[ "${integer_value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${integer_setting} must be a positive integer; got: ${integer_value}" >&2
    exit 2
  fi
done
if [[ "${GEOM_TREND_WINDOW}" -lt 2 ]]; then
  echo "GEOM_TREND_WINDOW must be at least 2; got: ${GEOM_TREND_WINDOW}" >&2
  exit 2
fi
if ! [[ "${GEOM_RETRY_MAX}" =~ ^[0-9]+$ ]]; then
  echo "GEOM_RETRY_MAX must be a non-negative integer; got: ${GEOM_RETRY_MAX}" >&2
  exit 2
fi
if ! "${PYTHON_BIN}" -c '
import math, sys
trust, tmax = [float(value) for value in sys.argv[1:]]
valid = all(math.isfinite(value) and value > 0 for value in (trust, tmax))
sys.exit(0 if valid and trust <= tmax else 1)
' "${GEOM_RETRY_TRUST}" "${GEOM_RETRY_TMAX}"; then
  echo "GEOM_RETRY_TRUST and GEOM_RETRY_TMAX must be finite positive numbers with trust <= tmax" >&2
  exit 2
fi
if ! "${PYTHON_BIN}" -c '
import math, sys
values = [float(value) for value in sys.argv[1:]]
sys.exit(0 if all(math.isfinite(value) and value > 0 for value in values) else 1)
' "${MAX_CENTER_GRADIENT_AU}" "${MAX_HESSIAN_ANTISYMMETRY}"; then
  echo "MAX_CENTER_GRADIENT_AU and MAX_HESSIAN_ANTISYMMETRY must be finite positive numbers" >&2
  exit 2
fi
if [[ -n "${GPU_UTILIZATION_THRESHOLD}" ]] && ! "${PYTHON_BIN}" -c '
import math, sys
threshold, poll = [float(value) for value in sys.argv[1:]]
valid = math.isfinite(threshold) and 0 <= threshold <= 100
valid = valid and math.isfinite(poll) and poll > 0
sys.exit(0 if valid else 1)
' "${GPU_UTILIZATION_THRESHOLD}" "${GPU_POLL_SECONDS}"; then
  echo "GPU_UTILIZATION_THRESHOLD must be in 0..100 and GPU_POLL_SECONDS must be positive" >&2
  exit 2
fi
if [[ "${RUN_STAGE5}" != "0" && "${RUN_STAGE5}" != "1" ]]; then
  echo "RUN_STAGE5 must be 0 or 1; got: ${RUN_STAGE5}" >&2
  exit 2
fi
if [[ "${RUN_STAGE3}" != "0" && "${RUN_STAGE3}" != "1" ]]; then
  echo "RUN_STAGE3 must be 0 or 1; got: ${RUN_STAGE3}" >&2
  exit 2
fi
if [[ "${RUN_RADICAL_ANALYSIS}" != "0" && "${RUN_RADICAL_ANALYSIS}" != "1" ]]; then
  echo "RUN_RADICAL_ANALYSIS must be 0 or 1; got: ${RUN_RADICAL_ANALYSIS}" >&2
  exit 2
fi
if [[ "${DIRECTION}" != "reduction" && "${DIRECTION}" != "oxidation" ]]; then
  echo "DIRECTION must be reduction or oxidation; got: ${DIRECTION}" >&2
  exit 2
fi
if [[ "${THERMAL_MODEL}" != "rrho" && "${THERMAL_MODEL}" != "qrrho" && "${THERMAL_MODEL}" != "both" ]]; then
  echo "THERMAL_MODEL must be rrho, qrrho, or both; got: ${THERMAL_MODEL}" >&2
  exit 2
fi

# A FORCE=1 invocation gets a new generation and therefore cannot consume an
# older checkpoint.  FORCE=0 may adopt the generation embedded in a strict
# failed result below.  The value is overrideable only to make behavior tests
# and audited schedulers deterministic.
PIPELINE_RUN_ID="${PIPELINE_RUN_ID:-run_$(date -u +%Y%m%dT%H%M%S)_${BASHPID}_${RANDOM}}"
if ! [[ "${PIPELINE_RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._:-]*$ ]] || [[ "${#PIPELINE_RUN_ID}" -gt 64 ]]; then
  echo "PIPELINE_RUN_ID must start alphanumeric, then use only [A-Za-z0-9._:-], and be at most 64 characters" >&2
  exit 2
fi

ONLY_TAG_LIST=()
if [[ -n "${ONLY_TAGS}" ]]; then
  # Deliberately whitespace-split. Generated tags cannot contain whitespace.
  read -r -a ONLY_TAG_LIST <<<"${ONLY_TAGS}"
  if [[ "${#ONLY_TAG_LIST[@]}" -eq 0 ]]; then
    echo "ONLY_TAGS was provided but contained no tags" >&2
    exit 2
  fi
fi

DEFAULT_SOURCE_STAGE1_JSONS=(
  "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000000_0002.opt_q.json"
  "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0000.opt_q.json"
  "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0002.opt_q.json"
)
if [[ -n "${SOURCE_STAGE1_JSONS:-}" ]]; then
  # Deliberately shell-split: remote Linux paths supplied here must not contain whitespace.
  read -r -a SOURCE_JSONS <<<"${SOURCE_STAGE1_JSONS}"
else
  SOURCE_JSONS=("${DEFAULT_SOURCE_STAGE1_JSONS[@]}")
fi
SOURCE_COUNT="${#SOURCE_JSONS[@]}"
if [[ "${SOURCE_COUNT}" -ne 3 ]]; then
  echo "SOURCE_STAGE1_JSONS must contain exactly three sources; got ${SOURCE_COUNT}" >&2
  exit 2
fi

mkdir -p "${PROJECT_ROOT}"

# Regenerate the deterministic self-contained metadata/XYZ pairs even for a
# FORCE=0 resume; unchanged inputs retain identical content hashes.
PREPARED_INPUT_ROOT="${PROJECT_ROOT}/prepared_inputs"
PREPARE_ARGS=(
  --output-root "${PREPARED_INPUT_ROOT}"
  --expected-source-count "${SOURCE_COUNT}"
  --direction "${DIRECTION}"
  --force
)
for source_json in "${SOURCE_JSONS[@]}"; do
  PREPARE_ARGS+=(--source-stage1-json "${source_json}")
done
"${PYTHON_BIN}" scripts/prepare_liec_n_conformers.py "${PREPARE_ARGS[@]}"
PREPARED_MANIFEST="${PREPARED_INPUT_ROOT}/manifest.json"

# Fields: n, conformer_index, tag, metadata_json.  Paths are absolute and tabs
# are safe because source paths containing whitespace were rejected above.
mapfile -t JOB_ROWS < <("${PYTHON_BIN}" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    manifest = json.load(handle)
for job in sorted(manifest["jobs"], key=lambda item: (item["n"], item["conformer_index"])):
    print("\t".join((str(job["n"]), str(job["conformer_index"]), job["tag"], job["metadata_json"])))
' "${PREPARED_MANIFEST}")
EXPECTED_JOB_COUNT="$((4 * SOURCE_COUNT))"
if [[ "${#JOB_ROWS[@]}" -ne "${EXPECTED_JOB_COUNT}" ]]; then
  echo "Prepared manifest must contain exactly ${EXPECTED_JOB_COUNT} jobs; got ${#JOB_ROWS[@]}" >&2
  exit 2
fi

if [[ "${#ONLY_TAG_LIST[@]}" -gt 0 ]]; then
  ALL_JOB_ROWS=("${JOB_ROWS[@]}")
  SELECTED_JOB_ROWS=()
  for row in "${ALL_JOB_ROWS[@]}"; do
    IFS=$'\t' read -r _n _conformer_index candidate_tag _metadata_json <<<"${row}"
    for requested_tag in "${ONLY_TAG_LIST[@]}"; do
      if [[ "${candidate_tag}" == "${requested_tag}" ]]; then
        SELECTED_JOB_ROWS+=("${row}")
        break
      fi
    done
  done
  for requested_tag in "${ONLY_TAG_LIST[@]}"; do
    found=0
    for row in "${ALL_JOB_ROWS[@]}"; do
      IFS=$'\t' read -r _n _conformer_index candidate_tag _metadata_json <<<"${row}"
      if [[ "${candidate_tag}" == "${requested_tag}" ]]; then
        found=1
        break
      fi
    done
    if [[ "${found}" -ne 1 ]]; then
      echo "ONLY_TAGS contains an unknown exact tag: ${requested_tag}" >&2
      exit 2
    fi
  done
  JOB_ROWS=("${SELECTED_JOB_ROWS[@]}")
fi

SELECTED_JOB_COUNT="${#JOB_ROWS[@]}"
echo "LiECn run configuration: RETRY_ENGINE=${RETRY_ENGINE} FORCE=${FORCE} RUN_STAGE5=${RUN_STAGE5} MAX_PARALLEL=${MAX_PARALLEL} DEVICE=${DEVICE} jobs=${SELECTED_JOB_COUNT}/${EXPECTED_JOB_COUNT} AUTO_GEOM_RETRY=${AUTO_GEOM_RETRY} GEOM_RETRY_MAX=${GEOM_RETRY_MAX} FREQUENCY_EXACT_HESSIAN_MAX=${FREQUENCY_EXACT_HESSIAN_MAX} SCF_RECOVERY=${SCF_RECOVERY_FRESH_GUESSES}/${SCF_RECOVERY_SEED_BASIS}/${SCF_RECOVERY_FINAL_SEED_BASIS}/newton:${SCF_RECOVERY_NEWTON}"

# The composition-independent handler owns stage dispatch, typed evidence,
# correction selection, retry state, and parallel admission.  The original
# shell implementation remains below as RETRY_ENGINE=legacy for controlled
# A/B comparisons during rollout.
if [[ "${RETRY_ENGINE}" == "handler" ]]; then
  handler_geometry_retry_max="${GEOM_RETRY_MAX}"
  if [[ "${AUTO_GEOM_RETRY}" != "1" ]]; then
    handler_geometry_retry_max=0
  fi

  HANDLER_ARGS=(
    scripts/run_direct_solvation_pipeline.py
    --manifest "${PREPARED_MANIFEST}"
    --project-root "${PROJECT_ROOT}"
    --python "${PYTHON_BIN}"
    --device "${DEVICE}"
    --force "${FORCE}"
    --max-parallel "${MAX_PARALLEL}"
    --opt-xc "${OPT_XC}"
    --opt-basis "${OPT_BASIS}"
    --final-xc "${FINAL_XC}"
    --final-basis "${FINAL_BASIS}"
    --pcm-method "${PCM_METHOD}"
    --pcm-eps "${PCM_EPS}"
    --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
    --maxsteps "${MAXSTEPS}"
    --geometry-retry-steps "${GEOM_CONTINUE_STEPS}"
    --geometry-retry-max "${handler_geometry_retry_max}"
    --geometry-trend-window "${GEOM_TREND_WINDOW}"
    --geometry-retry-trust "${GEOM_RETRY_TRUST}"
    --geometry-retry-tmax "${GEOM_RETRY_TMAX}"
    --frequency-exact-hessian-max "${FREQUENCY_EXACT_HESSIAN_MAX}"
    --thermal-model "${THERMAL_MODEL}"
    --reference-profile-json "${REFERENCE_PROFILE_JSON}"
    --cube-resolution-bohr "${CUBE_RESOLUTION_BOHR}"
    --cube-margin-bohr "${CUBE_MARGIN_BOHR}"
    --radical-localization-threshold "${RADICAL_LOCALIZATION_THRESHOLD}"
    --radical-localization-margin "${RADICAL_LOCALIZATION_MARGIN}"
    --max-center-gradient-au "${MAX_CENTER_GRADIENT_AU}"
    --max-hessian-antisymmetry "${MAX_HESSIAN_ANTISYMMETRY}"
    --scf-recovery-fresh-guesses "${SCF_RECOVERY_GUESS_LIST[@]}"
    --scf-recovery-seed-basis "${SCF_RECOVERY_SEED_BASIS}"
    --scf-recovery-final-seed-basis "${SCF_RECOVERY_FINAL_SEED_BASIS}"
  )
  if [[ "${SCF_RECOVERY_NEWTON}" == "1" ]]; then
    HANDLER_ARGS+=(--scf-recovery-newton)
  else
    HANDLER_ARGS+=(--no-scf-recovery-newton)
  fi
  if [[ "${ALLOW_EXTREME_CHARGE}" == "1" ]]; then
    HANDLER_ARGS+=(--allow-extreme-charge)
  fi
  if [[ -n "${GPU_UTILIZATION_THRESHOLD}" ]]; then
    HANDLER_ARGS+=(
      --gpu-utilization-threshold "${GPU_UTILIZATION_THRESHOLD}"
      --gpu-poll-seconds "${GPU_POLL_SECONDS}"
    )
  fi
  if [[ "${RUN_STAGE3}" == "1" ]]; then
    HANDLER_ARGS+=(--run-stage3)
  else
    HANDLER_ARGS+=(--no-run-stage3)
  fi
  if [[ "${RUN_STAGE5}" == "1" ]]; then
    HANDLER_ARGS+=(--run-stage5)
  else
    HANDLER_ARGS+=(--no-run-stage5)
  fi
  if [[ "${RUN_RADICAL_ANALYSIS}" == "1" ]]; then
    HANDLER_ARGS+=(--radical-analysis)
  else
    HANDLER_ARGS+=(--no-radical-analysis)
  fi
  if [[ "${#ONLY_TAG_LIST[@]}" -gt 0 ]]; then
    HANDLER_ARGS+=(--only-tags "${ONLY_TAG_LIST[@]}")
  fi

  echo "Dispatching generic direct-solution retry handler."
  exec "${PYTHON_BIN}" "${HANDLER_ARGS[@]}"
fi

# Prints nothing; exit 0 if $1 is an existing JSON file with "status":"success".
stage_output_ok() {
  local path="$1"
  [[ -f "${path}" ]] || return 1
  "${PYTHON_BIN}" -c '
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if data.get("status") == "success" else 1)
' "${path}"
}

# Exit 0 only when a successful stage artifact belongs to this exact prepared
# input, upstream chain, runtime, and method configuration.  Stage3 and the
# radical side artifact remain status-only diagnostics by design.
stage_output_current() {
  local stage="$1"
  local result_json="$2"
  local expected_tag="$3"
  shift 3
  "${PYTHON_BIN}" scripts/check_liec_stage_current.py \
    --stage "${stage}" \
    --result-json "${result_json}" \
    --expected-tag "${expected_tag}" \
    --expected-device "${DEVICE}" \
    --expected-opt-xc "${OPT_XC}" \
    --expected-opt-basis "${OPT_BASIS}" \
    --expected-final-xc "${FINAL_XC}" \
    --expected-final-basis "${FINAL_BASIS}" \
    --expected-pcm-method "${PCM_METHOD}" \
    --expected-pcm-eps "${PCM_EPS}" \
    --expected-pcm-lebedev-order "${PCM_LEBEDEV_ORDER}" \
    --expected-initial-maxsteps "${MAXSTEPS}" \
    --expected-thermal-model "${THERMAL_MODEL}" \
    "$@"
}

# Install a fail-closed status=running marker before every blocking stage.
# If the process is killed before it can write a result, FORCE=0 will see this
# marker rather than silently reusing an older success/failure JSON.
mark_stage_attempt() {
  local result_json="$1"
  local history_dir="$2"
  local stage="$3"
  local expected_tag="$4"
  local attempt_id="$5"
  local direction="${6:-}"
  local -a direction_args=()
  if [[ -n "${direction}" ]]; then
    direction_args+=(--direction "${direction}")
  fi
  "${PYTHON_BIN}" scripts/mark_stage_attempt.py \
    --result-json "${result_json}" \
    --history-dir "${history_dir}" \
    --stage "${stage}" \
    --tag "${expected_tag}" \
    --run-id "${PIPELINE_RUN_ID}" \
    --attempt-id "${attempt_id}" \
    "${direction_args[@]}"
}

# Set FAILURE_ATTEMPT_ID/FAILURE_GENERATION_ID from a current-format failed
# geometry result. Empty values identify a legacy/unbound artifact.
FAILURE_ATTEMPT_ID=""
FAILURE_GENERATION_ID=""
read_failure_retry_identity() {
  local failed_json="$1"
  local -a values=()
  FAILURE_ATTEMPT_ID=""
  FAILURE_GENERATION_ID=""
  [[ -f "${failed_json}" ]] || return 1
  mapfile -t values < <("${PYTHON_BIN}" -c '
import json, sys
try:
    value = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(1)
if value.get("status") != "failed":
    raise SystemExit(1)
print(value.get("geometry_attempt_id") or "")
print(value.get("retry_generation_id") or "")
' "${failed_json}") || return 1
  [[ "${#values[@]}" -eq 2 ]] || return 1
  FAILURE_ATTEMPT_ID="${values[0]}"
  FAILURE_GENERATION_ID="${values[1]}"
  return 0
}

# Populate GEOM_RESTART_ARGS and GEOM_OPTIMIZER_ARGS from a failed stage.
# The Python helper archives the failed JSON/trajectory and chooses the lowest
# energy point in the recent SCF-converged window rather than blindly using the
# final trial geometry.
GEOM_RESTART_ARGS=()
GEOM_OPTIMIZER_ARGS=()
GEOM_LEGACY_ARGS=()
GEOM_RETRY_ROUND=0
GEOM_RETRY_GENERATION_ID=""
prepare_geometry_retry() {
  local failed_json="$1"
  local trajectory_xyz="$2"
  local checkpoint_dir="$3"
  local expected_stage="$4"
  local expected_tag="$5"
  local expected_direction="${6:-}"
  local expected_attempt_id="$7"
  local retry_generation_id="$8"
  local legacy_migration="${9:-0}"
  local -a direction_args=()
  local -a legacy_args=()
  local checkpoint_force_mode="${FORCE}"
  if [[ -n "${expected_direction}" ]]; then
    direction_args+=(--expected-direction "${expected_direction}")
  fi
  if [[ "${legacy_migration}" == "1" ]]; then
    legacy_args+=(--allow-legacy-identity)
    checkpoint_force_mode=1
  fi
  if ! "${PYTHON_BIN}" scripts/prepare_geometry_retry.py \
    --failed-json "${failed_json}" \
    --trajectory-xyz "${trajectory_xyz}" \
    --checkpoint-dir "${checkpoint_dir}" \
    --expected-stage "${expected_stage}" \
    --expected-tag "${expected_tag}" \
    --progress-window "${GEOM_TREND_WINDOW}" \
    --force-mode "${checkpoint_force_mode}" \
    --expected-attempt-id "${expected_attempt_id}" \
    --retry-generation-id "${retry_generation_id}" \
    --max-retries "${GEOM_RETRY_MAX}" \
    "${legacy_args[@]}" \
    "${direction_args[@]}" >/dev/null; then
    return 1
  fi
  local checkpoint_json="${checkpoint_dir}/${expected_tag}.geometry_retry_checkpoint.json"
  local -a checkpoint_values=()
  mapfile -t checkpoint_values < <("${PYTHON_BIN}" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    value = json.load(handle)
print(value["checkpoint_xyz_path"])
print(value["optimizer_adjustment"])
print(value["attempt_checkpoint_json"])
print(value["retry_round"])
print(value["retry_generation_id"])
print("1" if value.get("legacy_identity_import") else "0")
' "${checkpoint_json}")
  if [[ "${#checkpoint_values[@]}" -ne 6 ]]; then
    echo "Invalid geometry retry checkpoint: ${checkpoint_json}" >&2
    return 1
  fi
  GEOM_RESTART_ARGS=(
    --restart-xyz "${checkpoint_values[0]}"
    --restart-checkpoint-json "${checkpoint_values[2]}"
  )
  GEOM_RETRY_ROUND="${checkpoint_values[3]}"
  GEOM_RETRY_GENERATION_ID="${checkpoint_values[4]}"
  GEOM_LEGACY_ARGS=()
  if [[ "${checkpoint_values[5]}" == "1" ]]; then
    GEOM_LEGACY_ARGS+=(--allow-legacy-retry-checkpoint)
  fi
  GEOM_OPTIMIZER_ARGS=()
  if [[ "${checkpoint_values[1]}" == "reduced_trust_continuation" ]]; then
    GEOM_OPTIMIZER_ARGS=(
      --optimizer-trust "${GEOM_RETRY_TRUST}"
      --optimizer-tmax "${GEOM_RETRY_TMAX}"
    )
  fi
  echo "geometry retry checkpoint: ${checkpoint_values[2]} round=${GEOM_RETRY_ROUND}/${GEOM_RETRY_MAX} strategy=${checkpoint_values[1]}"
  return 0
}

# A successful geometry stage closes any active retry generation for that
# stage/tag.  The mutable pointer is moved to a retired history directory while
# immutable per-attempt manifests remain untouched.  This prevents an old
# completed generation from blocking a later FORCE=0 generation after an input
# or method change.
retire_geometry_retry() {
  local success_json="$1"
  local checkpoint_dir="$2"
  local expected_stage="$3"
  local expected_tag="$4"
  local expected_direction="${5:-}"
  local expected_attempt_id="${6:-}"
  local expected_generation_id="${7:-}"
  local -a direction_args=()
  local -a identity_args=()
  if [[ -n "${expected_direction}" ]]; then
    direction_args+=(--expected-direction "${expected_direction}")
  fi
  if [[ -n "${expected_attempt_id}" ]]; then
    identity_args+=(--expected-attempt-id "${expected_attempt_id}")
  fi
  if [[ -n "${expected_generation_id}" ]]; then
    identity_args+=(--expected-generation-id "${expected_generation_id}")
  fi
  "${PYTHON_BIN}" scripts/retire_geometry_retry.py \
    --active-checkpoint "${checkpoint_dir}/${expected_tag}.geometry_retry_checkpoint.json" \
    --success-json "${success_json}" \
    --retired-dir "${checkpoint_dir}/retired" \
    --expected-stage "${expected_stage}" \
    --expected-tag "${expected_tag}" \
    "${direction_args[@]}" \
    "${identity_args[@]}" >/dev/null
}

# --- stage1 -> stage2 -> (stage3 diagnostic) -> stage4 -> stage5, per n -----
# Re-running this script skips a stage only when its success JSON passes the
# current input/upstream SHA, method, geometry, device, and runtime contract.
# Set FORCE=1 to start a completely new canonical calculation generation.
run_one_conformer() {
  local n="$1"
  local conformer_index="$2"
  local tag="$3"
  local metadata_json="$4"
  local out="${PROJECT_ROOT}/n${n}/conformer_$(printf '%02d' "${conformer_index}")"
  mkdir -p "${out}"
  local log="${out}/run.log"
  {
    echo "[n=${n} conformer=${conformer_index}] metadata_json=${metadata_json} tag=${tag}"

    local stage1_ran=0
    local stage2_ran=0
    local stage4_ran=0
    opt_json="${out}/results_stage1/json/${tag}.opt_q.json"
    local stage1_retry_dir="${out}/results_stage1/geometry_retry/${tag}"
    # Retire a completed old generation before deciding whether its success is
    # still current.  A method/input change can make the success stale, but its
    # retry generation is nevertheless complete and must not block a new
    # FORCE=0 attempt that later needs its own retry.
    if stage_output_ok "${opt_json}"; then
      retire_geometry_retry \
        "${opt_json}" "${stage1_retry_dir}" \
        stage1_optimize_reference_q "${tag}"
    fi
    if [[ "${FORCE}" != "1" ]] && stage_output_current \
      stage1 "${opt_json}" "${tag}" --metadata-json "${metadata_json}"; then
      echo "[n=${n}] stage1 already succeeded, skipping (${opt_json})"
    else
      local stage1_retry_count=0
      local stage1_steps="${MAXSTEPS}"
      local stage1_trajectory="${out}/results_stage1/xyz/${tag}.q_opt_trajectory.xyz"
      local stage1_generation_id="${PIPELINE_RUN_ID}:s1:${n}:${conformer_index}"
      local stage1_attempt_id="${stage1_generation_id}:a0"
      local -a stage1_restart_args=()
      local -a stage1_optimizer_args=()
      local -a stage1_legacy_args=()
      # FORCE=0 may import an existing failed trajectory. FORCE=1 deliberately
      # ignores every old checkpoint for attempt 0.
      if [[ "${FORCE}" == "0" && "${AUTO_GEOM_RETRY}" == "1" && "${GEOM_RETRY_MAX}" -gt 0 && -f "${opt_json}" ]]; then
        if read_failure_retry_identity "${opt_json}"; then
          local prior_stage1_attempt_id="${FAILURE_ATTEMPT_ID}"
          local prior_stage1_generation_id="${FAILURE_GENERATION_ID}"
          local stage1_legacy_migration=0
          if [[ -z "${prior_stage1_attempt_id}" || -z "${prior_stage1_generation_id}" ]]; then
            if [[ "${ALLOW_LEGACY_GEOM_RETRY}" == "1" ]]; then
              prior_stage1_attempt_id="${stage1_generation_id}:legacy"
              prior_stage1_generation_id="${stage1_generation_id}"
              stage1_legacy_migration=1
            else
              echo "[n=${n}] stage1 prior failure is legacy/unbound; restarting from the prepared initial geometry"
            fi
          fi
          if [[ -n "${prior_stage1_attempt_id}" && -n "${prior_stage1_generation_id}" ]]; then
            if prepare_geometry_retry \
              "${opt_json}" "${stage1_trajectory}" "${stage1_retry_dir}" \
              stage1_optimize_reference_q "${tag}" "" \
              "${prior_stage1_attempt_id}" "${prior_stage1_generation_id}" \
              "${stage1_legacy_migration}"; then
              stage1_restart_args=("${GEOM_RESTART_ARGS[@]}")
              stage1_optimizer_args=("${GEOM_OPTIMIZER_ARGS[@]}")
              stage1_legacy_args=("${GEOM_LEGACY_ARGS[@]}")
              stage1_steps="${GEOM_CONTINUE_STEPS}"
              stage1_retry_count="${GEOM_RETRY_ROUND}"
              stage1_generation_id="${GEOM_RETRY_GENERATION_ID}"
              stage1_attempt_id="${stage1_generation_id}:a${stage1_retry_count}"
              echo "[n=${n}] stage1 resuming prior failed geometry"
            else
              echo "[n=${n}] current-format stage1 failure could not be resumed safely; use FORCE=1 to start a new generation" >&2
              return 1
            fi
          fi
        fi
      fi
      while true; do
        echo "[n=${n}] stage1 optimize_reference_q attempt=$((stage1_retry_count + 1)) maxsteps=${stage1_steps}"
        mark_stage_attempt \
          "${opt_json}" "${out}/pipeline/attempt_history/stage1" \
          stage1_optimize_reference_q "${tag}" "${stage1_attempt_id}"
        if "${PYTHON_BIN}" scripts/stage1_optimize_reference_q.py \
          "${metadata_json}" \
          --output-dir "${out}/results_stage1" \
          --device "${DEVICE}" \
          --maxsteps "${stage1_steps}" \
          --protocol-initial-maxsteps "${MAXSTEPS}" \
          --xc "${OPT_XC}" --basis "${OPT_BASIS}" \
          --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
          --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}" \
          --geometry-attempt-id "${stage1_attempt_id}" \
          --retry-generation-id "${stage1_generation_id}" \
          "${stage1_restart_args[@]}" \
          "${stage1_optimizer_args[@]}" \
          "${stage1_legacy_args[@]}"; then
          retire_geometry_retry \
            "${opt_json}" "${stage1_retry_dir}" \
            stage1_optimize_reference_q "${tag}" "" \
            "${stage1_attempt_id}" "${stage1_generation_id}"
          stage1_ran=1
          break
        fi
        if [[ "${AUTO_GEOM_RETRY}" != "1" || "${stage1_retry_count}" -ge "${GEOM_RETRY_MAX}" ]]; then
          echo "[n=${n}] stage1 retry budget exhausted or failure is not auto-retryable" >&2
          return 1
        fi
        if ! prepare_geometry_retry \
          "${opt_json}" "${stage1_trajectory}" "${stage1_retry_dir}" \
          stage1_optimize_reference_q "${tag}" "" \
          "${stage1_attempt_id}" "${stage1_generation_id}" 0; then
          echo "[n=${n}] stage1 failure is not eligible for geometry retry" >&2
          return 1
        fi
        stage1_restart_args=("${GEOM_RESTART_ARGS[@]}")
        stage1_optimizer_args=("${GEOM_OPTIMIZER_ARGS[@]}")
        stage1_legacy_args=("${GEOM_LEGACY_ARGS[@]}")
        stage1_steps="${GEOM_CONTINUE_STEPS}"
        stage1_retry_count="${GEOM_RETRY_ROUND}"
        stage1_generation_id="${GEOM_RETRY_GENERATION_ID}"
        stage1_attempt_id="${stage1_generation_id}:a${stage1_retry_count}"
      done
    fi

    frontier_json="${out}/results_stage2/json/${tag}.frontier_q.json"
    if [[ "${FORCE}" != "1" && "${stage1_ran}" -eq 0 ]] && stage_output_current \
      stage2 "${frontier_json}" "${tag}" --stage1-json "${opt_json}"; then
      echo "[n=${n}] stage2 already succeeded, skipping (${frontier_json})"
    else
      echo "[n=${n}] stage2 frontier_screen_q"
      mark_stage_attempt \
        "${frontier_json}" "${out}/pipeline/attempt_history/stage2" \
        stage2_frontier_screen_q "${tag}" "${PIPELINE_RUN_ID}:s2:${n}:${conformer_index}"
      "${PYTHON_BIN}" scripts/stage2_frontier_screen_q.py \
        "${opt_json}" \
        --output-dir "${out}/results_stage2" \
        --device "${DEVICE}" \
        --xc "${FINAL_XC}" --basis "${FINAL_BASIS}" \
        --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
        --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
      stage2_ran=1
    fi

    if [[ "${RUN_STAGE3}" == "1" ]]; then
      stage3_json="${out}/results_stage3/${DIRECTION}/json/${tag}.fixed_geometry_${DIRECTION}.json"
      if [[ "${FORCE}" != "1" && "${stage2_ran}" -eq 0 ]] && stage_output_ok "${stage3_json}"; then
        echo "[n=${n}] stage3 already succeeded, skipping (${stage3_json})"
      else
        echo "[n=${n}] stage3 fixed_geometry_redox (diagnostic vertical value, non-blocking)"
        "${PYTHON_BIN}" scripts/stage3_fixed_geometry_redox.py \
          "${frontier_json}" \
          --direction "${DIRECTION}" \
          --output-dir "${out}/results_stage3" \
          --device "${DEVICE}" \
          --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
          --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}" \
          "${EXTREME_CHARGE_ARGS[@]}" \
          || echo "[n=${n}] stage3 failed (non-fatal, diagnostic only)"
      fi
    fi

    adiabatic_json="${out}/results_stage4/${DIRECTION}/json/${tag}.adiabatic_${DIRECTION}.json"
    radical_root="${out}/results_stage4/${DIRECTION}/radical_analysis"
    radical_json="${radical_root}/json/${tag}.radical_analysis.json"
    local stage4_retry_dir="${out}/results_stage4/${DIRECTION}/geometry_retry/${tag}"
    local -a radical_stage4_args=()
    if [[ "${RUN_RADICAL_ANALYSIS}" == "1" ]]; then
      radical_stage4_args+=(
        --save-radical-analysis
        --radical-output-dir "${radical_root}"
        --radical-cube-resolution-bohr "${CUBE_RESOLUTION_BOHR}"
        --radical-cube-margin-bohr "${CUBE_MARGIN_BOHR}"
        --radical-localization-threshold "${RADICAL_LOCALIZATION_THRESHOLD}"
        --radical-localization-margin "${RADICAL_LOCALIZATION_MARGIN}"
      )
    fi
    if stage_output_ok "${adiabatic_json}"; then
      retire_geometry_retry \
        "${adiabatic_json}" "${stage4_retry_dir}" \
        stage4_adiabatic_relaxation "${tag}" "${DIRECTION}"
    fi
    if [[ "${FORCE}" != "1" && "${stage2_ran}" -eq 0 ]] \
      && stage_output_current stage4 "${adiabatic_json}" "${tag}" \
        --expected-direction "${DIRECTION}" --stage2-json "${frontier_json}" \
      && { [[ "${RUN_RADICAL_ANALYSIS}" != "1" ]] || stage_output_ok "${radical_json}"; }; then
      echo "[n=${n}] stage4 already succeeded, skipping (${adiabatic_json})"
    else
      local stage4_retry_count=0
      local stage4_steps="${MAXSTEPS}"
      local stage4_trajectory="${out}/results_stage4/${DIRECTION}/xyz/${tag}.${DIRECTION}_relaxed_trajectory.xyz"
      local stage4_generation_id="${PIPELINE_RUN_ID}:s4:${DIRECTION}:${n}:${conformer_index}"
      local stage4_attempt_id="${stage4_generation_id}:a0"
      local -a stage4_restart_args=()
      local -a stage4_optimizer_args=()
      local -a stage4_legacy_args=()
      if [[ "${FORCE}" == "0" && "${stage2_ran}" -eq 0 && "${AUTO_GEOM_RETRY}" == "1" && "${GEOM_RETRY_MAX}" -gt 0 && -f "${adiabatic_json}" ]]; then
        if read_failure_retry_identity "${adiabatic_json}"; then
          local prior_stage4_attempt_id="${FAILURE_ATTEMPT_ID}"
          local prior_stage4_generation_id="${FAILURE_GENERATION_ID}"
          local stage4_legacy_migration=0
          if [[ -z "${prior_stage4_attempt_id}" || -z "${prior_stage4_generation_id}" ]]; then
            if [[ "${ALLOW_LEGACY_GEOM_RETRY}" == "1" ]]; then
              prior_stage4_attempt_id="${stage4_generation_id}:legacy"
              prior_stage4_generation_id="${stage4_generation_id}"
              stage4_legacy_migration=1
            else
              echo "[n=${n}] stage4 prior failure is legacy/unbound; restarting from the current stage2 geometry"
            fi
          fi
          if [[ -n "${prior_stage4_attempt_id}" && -n "${prior_stage4_generation_id}" ]]; then
            if prepare_geometry_retry \
              "${adiabatic_json}" "${stage4_trajectory}" "${stage4_retry_dir}" \
              stage4_adiabatic_relaxation "${tag}" "${DIRECTION}" \
              "${prior_stage4_attempt_id}" "${prior_stage4_generation_id}" \
              "${stage4_legacy_migration}"; then
              stage4_restart_args=("${GEOM_RESTART_ARGS[@]}")
              stage4_optimizer_args=("${GEOM_OPTIMIZER_ARGS[@]}")
              stage4_legacy_args=("${GEOM_LEGACY_ARGS[@]}")
              stage4_steps="${GEOM_CONTINUE_STEPS}"
              stage4_retry_count="${GEOM_RETRY_ROUND}"
              stage4_generation_id="${GEOM_RETRY_GENERATION_ID}"
              stage4_attempt_id="${stage4_generation_id}:a${stage4_retry_count}"
              echo "[n=${n}] stage4 resuming prior failed geometry"
            else
              echo "[n=${n}] current-format stage4 failure could not be resumed safely; use FORCE=1 to start a new generation" >&2
              return 1
            fi
          fi
        fi
      fi
      while true; do
        echo "[n=${n}] stage4 adiabatic_relaxation (${DIRECTION}) attempt=$((stage4_retry_count + 1)) maxsteps=${stage4_steps}"
        mark_stage_attempt \
          "${adiabatic_json}" "${out}/pipeline/attempt_history/stage4_${DIRECTION}" \
          stage4_adiabatic_relaxation "${tag}" "${stage4_attempt_id}" "${DIRECTION}"
        if "${PYTHON_BIN}" scripts/stage4_adiabatic_relaxation.py \
          "${frontier_json}" \
          --direction "${DIRECTION}" \
          --output-dir "${out}/results_stage4" \
          --device "${DEVICE}" \
          --opt-level low \
          --maxsteps "${stage4_steps}" \
          --protocol-initial-maxsteps "${MAXSTEPS}" \
          --xc "${OPT_XC}" --basis "${OPT_BASIS}" \
          --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
          --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}" \
          --geometry-attempt-id "${stage4_attempt_id}" \
          --retry-generation-id "${stage4_generation_id}" \
          "${EXTREME_CHARGE_ARGS[@]}" \
          "${radical_stage4_args[@]}" \
          "${stage4_restart_args[@]}" \
          "${stage4_optimizer_args[@]}" \
          "${stage4_legacy_args[@]}"; then
          retire_geometry_retry \
            "${adiabatic_json}" "${stage4_retry_dir}" \
            stage4_adiabatic_relaxation "${tag}" "${DIRECTION}" \
            "${stage4_attempt_id}" "${stage4_generation_id}"
          stage4_ran=1
          break
        fi
        if [[ "${AUTO_GEOM_RETRY}" != "1" || "${stage4_retry_count}" -ge "${GEOM_RETRY_MAX}" ]]; then
          echo "[n=${n}] stage4 retry budget exhausted or failure is not auto-retryable" >&2
          return 1
        fi
        if ! prepare_geometry_retry \
          "${adiabatic_json}" "${stage4_trajectory}" "${stage4_retry_dir}" \
          stage4_adiabatic_relaxation "${tag}" "${DIRECTION}" \
          "${stage4_attempt_id}" "${stage4_generation_id}" 0; then
          echo "[n=${n}] stage4 failure is not eligible for geometry retry" >&2
          return 1
        fi
        stage4_restart_args=("${GEOM_RESTART_ARGS[@]}")
        stage4_optimizer_args=("${GEOM_OPTIMIZER_ARGS[@]}")
        stage4_legacy_args=("${GEOM_LEGACY_ARGS[@]}")
        stage4_steps="${GEOM_CONTINUE_STEPS}"
        stage4_retry_count="${GEOM_RETRY_ROUND}"
        stage4_generation_id="${GEOM_RETRY_GENERATION_ID}"
        stage4_attempt_id="${stage4_generation_id}:a${stage4_retry_count}"
      done
    fi

    if [[ "${RUN_STAGE5}" != "1" ]]; then
      echo "[n=${n}] stage5 skipped (RUN_STAGE5=${RUN_STAGE5}; electronic-root debugging mode)"
    else
      stage5_json="${out}/results_stage5/${DIRECTION}/json/${tag}.direct_solution_${DIRECTION}.json"
      if [[ "${FORCE}" != "1" && "${stage2_ran}" -eq 0 && "${stage4_ran}" -eq 0 ]] \
        && stage_output_current stage5 "${stage5_json}" "${tag}" \
          --expected-direction "${DIRECTION}" \
          --stage2-json "${frontier_json}" \
          --stage4-json "${adiabatic_json}" \
          --reference-profile-json "${REFERENCE_PROFILE_JSON}"; then
        echo "[n=${n}] stage5 already succeeded, skipping (${stage5_json})"
      else
        echo "[n=${n}] stage5 direct_solution_thermochemistry"
        local -a stage5_force_args=()
        if [[ "${FORCE}" == "1" ]]; then
          # Stage 5 has state-level caches below its top-level output JSON.
          stage5_force_args+=(--force-state-recompute)
        fi
        mark_stage_attempt \
          "${stage5_json}" "${out}/pipeline/attempt_history/stage5_${DIRECTION}" \
          stage5_direct_solution_thermochemistry "${tag}" \
          "${PIPELINE_RUN_ID}:s5:${DIRECTION}:${n}:${conformer_index}" "${DIRECTION}"
        "${PYTHON_BIN}" scripts/stage5_direct_solution_thermochemistry.py \
          "${frontier_json}" "${adiabatic_json}" \
          --reference-profile-json "${REFERENCE_PROFILE_JSON}" \
          --direction "${DIRECTION}" \
          --thermal-model "${THERMAL_MODEL}" \
          --thermal-phase pcm \
          --output-dir "${out}/results_stage5" \
          --device "${DEVICE}" \
          --max-center-gradient-au "${MAX_CENTER_GRADIENT_AU}" \
          --max-hessian-antisymmetry "${MAX_HESSIAN_ANTISYMMETRY}" \
          "${stage5_force_args[@]}"
      fi
    fi

    echo "[n=${n}] done"
  } >"${log}" 2>&1
}

status=0
active_pids=()
for row in "${JOB_ROWS[@]}"; do
  IFS=$'\t' read -r n conformer_index tag metadata_json <<<"${row}"
  run_one_conformer "${n}" "${conformer_index}" "${tag}" "${metadata_json}" &
  active_pids+=("$!")
  if [[ "${#active_pids[@]}" -ge "${MAX_PARALLEL}" ]]; then
    wait "${active_pids[0]}" || status=1
    active_pids=("${active_pids[@]:1}")
  fi
done
for pid in "${active_pids[@]}"; do
  wait "${pid}" || status=1
done

echo "All ${SELECTED_JOB_COUNT} selected Li+(EC)n conformer runs finished (exit status ${status})."
echo "Per-job logs: ${PROJECT_ROOT}/n*/conformer_*/run.log"
exit "${status}"
