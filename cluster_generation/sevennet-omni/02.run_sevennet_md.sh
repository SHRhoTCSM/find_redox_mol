#!/usr/bin/env bash
set -euo pipefail

# MIG-safe native allocator + GC tuning
export PYTORCH_CUDA_ALLOC_CONF="backend:native,roundup_power2_divisions:[256:1,512:2,1024:4,>:8],garbage_collection_threshold:0.1"

# Fixed temperature
temp="313" # K
#  mix_EC_DEC_1to1
#  mix_all_near_equal
#  pure_DEC
#  reference_EC18_DMC15
#  mix_DMC_EMC_1to1
#  mix_EMC_DEC_1to1
#  pure_DMC
#  pure_EMC

# Systems to run (matching pack output directory names)
SYS_LABELS=(
	mix_EMC_DEC_1to1
	reference_EC18_DMC15
	pure_DEC
	pure_DMC
	pure_EMC
)

# Max concurrent jobs
MAX_PROCS=4

# Cap each job's CUDA caching allocator to this fraction (0-1] of total GPU
# memory (torch.cuda.set_per_process_memory_fraction), bounding gpu_reserved_MiB
# in results/run_*/npt.csv. Leave empty to disable the cap.
# e.g. 0.20 on a 96256 MiB device caps each job near 19251 MiB reserved, so
# MAX_PROCS=4 concurrent jobs stay within ~77 GiB total.
GPU_MEM_FRACTION="0.20" # job 당 메모리

# Once gpu_reserved_MiB (in results/run_*/npt.csv etc.) exceeds this threshold,
# the run calls torch.cuda.empty_cache() to release cached-but-unused blocks
# back to the driver, instead of letting the reserved high-water mark ratchet
# up forever as neighbor-list edge counts change. Leave empty to disable.
GPU_RESERVED_FLUSH_MIB="16000"

run_job() {
  local sys="$1"
  echo "[START] ${sys}"
  local gpu_mem_args=()
  if [ -n "${GPU_MEM_FRACTION}" ]; then
    gpu_mem_args=(--gpu-memory-fraction "${GPU_MEM_FRACTION}")
  fi
  if [ -n "${GPU_RESERVED_FLUSH_MIB}" ]; then
    gpu_mem_args+=(--gpu-reserved-flush-mib "${GPU_RESERVED_FLUSH_MIB}")
  fi
  python run_sevennet_md.py \
    ./composition_input/packmol_output/${sys}/${sys}.extxyz \
    --output-dir results/run_${sys} \
    --temperature-k ${temp} \
    --allow-unconverged \
    --nvt-start-temperature-k 200 \
    --nvt-ps 1 \
    --npt-ps 20 \
    --timestep-fs 0.5 \
    "${gpu_mem_args[@]}" \
    --enable-oeq
  echo "[DONE] ${sys}"
}

pids=()
for sys_label in "${SYS_LABELS[@]}"; do
  run_job "${sys_label}" &
  pids+=("$!")
  echo "Launched ${sys_label} PID ${!}"

  # 현재 실행중인 백그라운드 잡 수가 `MAX_PROCS` 이상이면 새 잡 시작을 보류합니다.
  # 'jobs -pr' : 현재 쉘이 관리하는 실행중인 백그라운드 프로세스의 PID들을 출력합니다.
  #             '-p' 는 PID만, '-r' 은 실행중인 것만 필터합니다.
  # 'wc -l'로 PID 개수를 세어 `MAX_PROCS` 와 비교합니다.
  while [ "$(jobs -pr | wc -l)" -ge "$MAX_PROCS" ]; do
    # 'wait -n'은 백그라운드 잡들 중 하나가 종료될 때까지 기다립니다.
    # 즉, 여러 병렬 잡 중 '가장 먼저' 종료되는 하나만 기다려 즉시 반환되므로
    # 다음 잡을 바로 시작할 수 있습니다 (Bash 4.3+ 기능).
    wait -n
  done
done

# Wait for remaining jobs
for pid in "${pids[@]:-}"; do
  wait "$pid"
done

# All done
echo "All runs completed."

# Note: If using --start-stage nvt later, the script will read minimize_final.extxyz from --output-dir as stage input.
