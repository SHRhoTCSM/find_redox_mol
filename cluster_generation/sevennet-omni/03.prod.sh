#!/usr/bin/env bash
set -euo pipefail

# MIG-safe native allocator + garbage-collection tuning.
export PYTORCH_CUDA_ALLOC_CONF="backend:native,roundup_power2_divisions:[256:1,512:2,1024:4,>:8],garbage_collection_threshold:0.1"

TEMP_K="423"
NPT_PS="100"                 # 1 ns production
TIMESTEP_FS="0.5"
THERMOSTAT_TIME_FS="100"
BAROSTAT_TIME_FS="1000"
PRESSURE_BAR="1.0"

# Existing Berendsen outputs produced by run_sevennet_md.py.
BERENDSEN_ROOT="results"
# Keep production files separate from the equilibration directory.
NOSE_HOOVER_ROOT="results"

SYS_LABELS=(
	mix_all_near_equal
  	mix_DMC_DEC_1to1
	mix_DMC_EMC_1to1
	mix_EC_DEC_1to1
  	mix_EC_DMC_1to1
	mix_EC_EMC_1to1
	mix_EMC_DEC_1to1
  	pure_DEC
	pure_DMC
  	pure_EC
	pure_EMC
)

MAX_PROCS=5
GPU_MEM_FRACTION="0.20"
GPU_RESERVED_FLUSH_MIB="16000"

find_berendsen_final() {
  local sys="$1"
  local old_name="${BERENDSEN_ROOT}/run_${sys}/npt_final.extxyz"
  local explicit_name="${BERENDSEN_ROOT}/run_${sys}/npt_berendsen_final.extxyz"

  if [[ -f "${old_name}" ]]; then
    printf '%s\n' "${old_name}"
  elif [[ -f "${explicit_name}" ]]; then
    printf '%s\n' "${explicit_name}"
  else
    echo "Missing Berendsen final structure for ${sys}:" >&2
    echo "  ${old_name}" >&2
    echo "  ${explicit_name}" >&2
    return 1
  fi
}

run_job() {
  local sys="$1"
  local input_file
  input_file="$(find_berendsen_final "${sys}")"
  local output_dir="${NOSE_HOOVER_ROOT}/run_${sys}/prod/${TEMP_K}K"

  echo "[START] ${sys}: ${input_file} -> ${output_dir}"
  local gpu_mem_args=()
  if [[ -n "${GPU_MEM_FRACTION}" ]]; then
    gpu_mem_args+=(--gpu-memory-fraction "${GPU_MEM_FRACTION}")
  fi
  if [[ -n "${GPU_RESERVED_FLUSH_MIB}" ]]; then
    gpu_mem_args+=(--gpu-reserved-flush-mib "${GPU_RESERVED_FLUSH_MIB}")
  fi

  python run_sevennet_md_nosehoover_added.py \
    "${input_file}" \
    --output-dir "${output_dir}" \
    --start-stage npt \
    --npt-integrator nose-hoover \
    --temperature-k "${TEMP_K}" \
    --pressure-bar "${PRESSURE_BAR}" \
    --npt-ps "${NPT_PS}" \
    --timestep-fs "${TIMESTEP_FS}" \
    --thermostat-time-fs "${THERMOSTAT_TIME_FS}" \
    --barostat-time-fs "${BAROSTAT_TIME_FS}" \
    --nhc-tchain 3 \
    --nhc-pchain 3 \
    --nhc-tloop 1 \
    --nhc-ploop 1 \
    "${gpu_mem_args[@]}" \
    --enable-oeq
  echo "[DONE] ${sys}"
}

running=0
failed=0

for sys_label in "${SYS_LABELS[@]}"; do
  run_job "${sys_label}" &
  echo "Launched ${sys_label} PID $!"
  running=$((running + 1))

  if (( running >= MAX_PROCS )); then
    if ! wait -n; then
      failed=1
    fi
    running=$((running - 1))
  fi
done

while (( running > 0 )); do
  if ! wait -n; then
    failed=1
  fi
  running=$((running - 1))
done

if (( failed != 0 )); then
  echo "One or more Nose-Hoover production runs failed." >&2
  exit 1
fi

echo "All Nose-Hoover production runs completed."
