#!/bin/bash
set -euo pipefail

# Li+(EC)_n (n=1..4) IEF-PCM(eps=33.6) redox-potential screening.
# Background/decisions: see plan_Li_EC_n.md (this project directory).
#
# Structural design (plan_Li_EC_n.md section 11):
#   n=4         : inputs/liec_n_pcm/n4_source/LiEC4_source.json (real structure
#                 that converged on the remote server at pcm_eps=18.5, tag
#                 SSIP_000000_0002).
#   n=1,2,3     : hand-derived from the SAME LiEC4_source coordinates by
#                 dropping the farthest-coordinating EC fragment(s), ranked by
#                 ascending Li-to-carbonyl-O distance (same canonical-nested
#                 convention as validation_test_ami.py's prepare(), but computed
#                 directly since that tool only accepts a Li+(EC)5 source).
#   n=5         : out of scope for this script (see plan_Li_EC_n.md section 7 --
#                 the only available n=5 seed came from a non-convergent remote
#                 stage1 attempt and was deliberately dropped).
# All four compositions are re-optimized from scratch by *this* pipeline's own
# stage1 at eps=33.6/max_geometry_steps=100, independent of whatever settings
# produced the LiEC4_source input coordinates.
#
# This script calls schema-v2 stage scripts directly (not run_redox_pipeline_v2.py,
# which hardcodes max_geometry_steps=200). It must run where GPU4PySCF/PySCF and a
# GPU are available (the remote server), not on this local Windows checkout.
#
# Usage:
#   bash run_liec_n_pcm.sh [PROJECT_ROOT]
#
# Key env overrides (all optional, defaults shown):
#   OPT_XC=wb97x-d3bj OPT_BASIS=def2-svpd        # stage1 geometry-optimization level
#   FINAL_XC=wb97x-d3bj FINAL_BASIS=def2-tzvpd   # stage2+ single-point level (paper-matching basis)
#   PCM_METHOD=IEF-PCM PCM_EPS=33.6 PCM_LEBEDEV_ORDER=29
#   MAXSTEPS=100                                  # stage1 geometry optimization step cap
#   DIRECTION=reduction THERMAL_MODEL=both
#   REFERENCE_PROFILE_JSON=profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json
#   RUN_STAGE3=1                                  # set to 0 to skip the diagnostic vertical stage3 run
#   CUDA_COMPAT=/usr/local/cuda-12.8/compat       # set empty to disable; same default as run_redox_pipeline.py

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
MAXSTEPS="${MAXSTEPS:-100}"
DIRECTION="${DIRECTION:-reduction}"
THERMAL_MODEL="${THERMAL_MODEL:-both}"
REFERENCE_PROFILE_JSON="${REFERENCE_PROFILE_JSON:-profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json}"
RUN_STAGE3="${RUN_STAGE3:-1}"

mkdir -p "${PROJECT_ROOT}"

declare -A METADATA_JSON
METADATA_JSON[1]="inputs/liec_n_pcm/n1_source/LiEC1_source.json"
METADATA_JSON[2]="inputs/liec_n_pcm/n2_source/LiEC2_source.json"
METADATA_JSON[3]="inputs/liec_n_pcm/n3_source/LiEC3_source.json"
METADATA_JSON[4]="inputs/liec_n_pcm/n4_source/LiEC4_source.json"

# --- stage1 -> stage2 -> (stage3 diagnostic) -> stage4 -> stage5, per n -----
run_one_n() {
  local n="$1"
  local metadata_json="$2"
  local out="${PROJECT_ROOT}/n${n}"
  mkdir -p "${out}"
  local log="${out}/run.log"
  {
    echo "[n=${n}] metadata_json=${metadata_json}"

    echo "[n=${n}] stage1 optimize_reference_q"
    "${PYTHON_BIN}" scripts/stage1_optimize_reference_q.py \
      "${metadata_json}" \
      --output-dir "${out}/results_stage1" \
      --device "${DEVICE}" \
      --maxsteps "${MAXSTEPS}" \
      --xc "${OPT_XC}" --basis "${OPT_BASIS}" \
      --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
      --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"

    opt_json="$(ls "${out}/results_stage1/json/"*.opt_q.json | head -n1)"
    tag="$(basename "${opt_json}" .opt_q.json)"

    echo "[n=${n}] stage2 frontier_screen_q"
    "${PYTHON_BIN}" scripts/stage2_frontier_screen_q.py \
      "${opt_json}" \
      --output-dir "${out}/results_stage2" \
      --device "${DEVICE}" \
      --xc "${FINAL_XC}" --basis "${FINAL_BASIS}" \
      --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
      --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"

    frontier_json="${out}/results_stage2/json/${tag}.frontier_q.json"

    if [[ "${RUN_STAGE3}" == "1" ]]; then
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

    echo "[n=${n}] stage4 adiabatic_relaxation (${DIRECTION})"
    "${PYTHON_BIN}" scripts/stage4_adiabatic_relaxation.py \
      "${frontier_json}" \
      --direction "${DIRECTION}" \
      --output-dir "${out}/results_stage4" \
      --device "${DEVICE}" \
      --opt-level low \
      --solvent-model pcm --pcm-method "${PCM_METHOD}" --pcm-eps "${PCM_EPS}" \
      --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"

    adiabatic_json="$(ls "${out}/results_stage4/json/${tag}.adiabatic_${DIRECTION}"*.json | head -n1)"

    echo "[n=${n}] stage5 direct_solution_thermochemistry"
    "${PYTHON_BIN}" scripts/stage5_direct_solution_thermochemistry.py \
      "${frontier_json}" "${adiabatic_json}" \
      --reference-profile-json "${REFERENCE_PROFILE_JSON}" \
      --direction "${DIRECTION}" \
      --thermal-model "${THERMAL_MODEL}" \
      --thermal-phase pcm \
      --output-dir "${out}/results_stage5" \
      --device "${DEVICE}"

    echo "[n=${n}] done"
  } >"${log}" 2>&1
}

pids=()
for n in 1 2 3 4; do
  run_one_n "${n}" "${METADATA_JSON[${n}]}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done

echo "All n=1..4 runs finished (exit status ${status}). Per-n logs: ${PROJECT_ROOT}/n*/run.log"
exit "${status}"
