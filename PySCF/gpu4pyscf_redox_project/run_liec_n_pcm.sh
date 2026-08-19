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
#   DIRECTION=reduction THERMAL_MODEL=both
#   RUN_STAGE5=1                                  # set to 0 while debugging electronic roots
#   REFERENCE_PROFILE_JSON=profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json
#   RUN_STAGE3=1                                  # set to 0 to skip the diagnostic vertical stage3 run
#   RUN_RADICAL_ANALYSIS=1 CUBE_RESOLUTION_BOHR=0.25 CUBE_MARGIN_BOHR=5.0
#   RADICAL_LOCALIZATION_THRESHOLD=0.55 RADICAL_LOCALIZATION_MARGIN=0.15
#   CUDA_COMPAT=/usr/local/cuda-12.8/compat       # set empty to disable; same default as run_redox_pipeline.py
#   MAX_PARALLEL=1                                 # simultaneous GPU jobs; raise only when resources allow
#   FORCE=1                                        # default: regenerate inputs and recompute all stages/caches
#   ONLY_TAGS="LiEC3_conf01_... LiEC4_conf03_..." # exact-tag allowlist; blank runs all jobs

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
FORCE="${FORCE:-1}" # 0: 기존 계산 skip 1: 기존계산 redo
# One geometry/Hessian job can occupy most of a GPU.  A larger value remains
# available as an explicit override for multi-GPU/resource-managed hosts, but
# is unsafe as the default on a single GPU.
MAX_PARALLEL="${MAX_PARALLEL:-1}" # simultaneous full GPU jobs
ONLY_TAGS="${ONLY_TAGS:-}"

if ! [[ "${MAX_PARALLEL}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_PARALLEL must be a positive integer; got: ${MAX_PARALLEL}" >&2
  exit 2
fi
if [[ "${RUN_STAGE5}" != "0" && "${RUN_STAGE5}" != "1" ]]; then
  echo "RUN_STAGE5 must be 0 or 1; got: ${RUN_STAGE5}" >&2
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
echo "LiECn run configuration: FORCE=${FORCE} RUN_STAGE5=${RUN_STAGE5} MAX_PARALLEL=${MAX_PARALLEL} DEVICE=${DEVICE} jobs=${SELECTED_JOB_COUNT}/${EXPECTED_JOB_COUNT}"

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

# --- stage1 -> stage2 -> (stage3 diagnostic) -> stage4 -> stage5, per n -----
# Re-running this script skips any stage whose expected output JSON already
# has "status":"success" (set FORCE=1 to always re-run and overwrite).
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

    opt_json="${out}/results_stage1/json/${tag}.opt_q.json"
    if [[ "${FORCE}" != "1" ]] && stage_output_ok "${opt_json}"; then
      echo "[n=${n}] stage1 already succeeded, skipping (${opt_json})"
    else
      echo "[n=${n}] stage1 optimize_reference_q"
      "${PYTHON_BIN}" scripts/stage1_optimize_reference_q.py \
        "${metadata_json}" \
        --output-dir "${out}/results_stage1" \
        --device "${DEVICE}" \
        --maxsteps "${MAXSTEPS}" \
        --xc "${OPT_XC}" --basis "${OPT_BASIS}" \
        --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
        --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
    fi

    frontier_json="${out}/results_stage2/json/${tag}.frontier_q.json"
    if [[ "${FORCE}" != "1" ]] && stage_output_ok "${frontier_json}"; then
      echo "[n=${n}] stage2 already succeeded, skipping (${frontier_json})"
    else
      echo "[n=${n}] stage2 frontier_screen_q"
      "${PYTHON_BIN}" scripts/stage2_frontier_screen_q.py \
        "${opt_json}" \
        --output-dir "${out}/results_stage2" \
        --device "${DEVICE}" \
        --xc "${FINAL_XC}" --basis "${FINAL_BASIS}" \
        --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
        --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
    fi

    if [[ "${RUN_STAGE3}" == "1" ]]; then
      stage3_json="${out}/results_stage3/${DIRECTION}/json/${tag}.fixed_geometry_${DIRECTION}.json"
      if [[ "${FORCE}" != "1" ]] && stage_output_ok "${stage3_json}"; then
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
          || echo "[n=${n}] stage3 failed (non-fatal, diagnostic only)"
      fi
    fi

    adiabatic_json="${out}/results_stage4/${DIRECTION}/json/${tag}.adiabatic_${DIRECTION}.json"
    radical_root="${out}/results_stage4/${DIRECTION}/radical_analysis"
    radical_json="${radical_root}/json/${tag}.radical_analysis.json"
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
    if [[ "${FORCE}" != "1" ]] \
      && stage_output_ok "${adiabatic_json}" \
      && { [[ "${RUN_RADICAL_ANALYSIS}" != "1" ]] || stage_output_ok "${radical_json}"; }; then
      echo "[n=${n}] stage4 already succeeded, skipping (${adiabatic_json})"
    else
      echo "[n=${n}] stage4 adiabatic_relaxation (${DIRECTION})"
      "${PYTHON_BIN}" scripts/stage4_adiabatic_relaxation.py \
        "${frontier_json}" \
        --direction "${DIRECTION}" \
        --output-dir "${out}/results_stage4" \
        --device "${DEVICE}" \
        --opt-level low \
        --maxsteps "${MAXSTEPS}" \
        --xc "${OPT_XC}" --basis "${OPT_BASIS}" \
        --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
        --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}" \
        "${radical_stage4_args[@]}"
    fi

    if [[ "${RUN_STAGE5}" != "1" ]]; then
      echo "[n=${n}] stage5 skipped (RUN_STAGE5=${RUN_STAGE5}; electronic-root debugging mode)"
    else
      stage5_json="${out}/results_stage5/${DIRECTION}/json/${tag}.direct_solution_${DIRECTION}.json"
      if [[ "${FORCE}" != "1" ]] && stage_output_ok "${stage5_json}"; then
        echo "[n=${n}] stage5 already succeeded, skipping (${stage5_json})"
      else
        echo "[n=${n}] stage5 direct_solution_thermochemistry"
        local -a stage5_force_args=()
        if [[ "${FORCE}" == "1" ]]; then
          # Stage 5 has state-level caches below its top-level output JSON.
          stage5_force_args+=(--force-state-recompute)
        fi
        "${PYTHON_BIN}" scripts/stage5_direct_solution_thermochemistry.py \
          "${frontier_json}" "${adiabatic_json}" \
          --reference-profile-json "${REFERENCE_PROFILE_JSON}" \
          --direction "${DIRECTION}" \
          --thermal-model "${THERMAL_MODEL}" \
          --thermal-phase pcm \
          --output-dir "${out}/results_stage5" \
          --device "${DEVICE}" \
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
