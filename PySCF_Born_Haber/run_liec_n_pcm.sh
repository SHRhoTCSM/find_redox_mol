#!/usr/bin/env bash
set -euo pipefail
# Li+(EC)n, n=1..4 and three conformers each. Gas SVPD opt/frequency,
# same-geometry gas/IEF-PCM(33.6) TZVPD SP, then Ox/Red ensembles.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-${SCRIPT_DIR}/runs/liec_n_pcm}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-gpu}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
FORCE="${FORCE:-0}"
PROFILE_JSON="${PROFILE_JSON:-${SCRIPT_DIR}/profiles/liec_pcm_33p6.json}"
REFERENCE_CSV="${REFERENCE_CSV:-${SCRIPT_DIR}/validation_data/pure_ec_cpcm_reference.csv}"
CUDA_COMPAT="${CUDA_COMPAT:-/usr/local/cuda-12.8/compat}"
[[ "${MAX_PARALLEL}" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_PARALLEL must be positive" >&2; exit 2; }
[[ "${FORCE}" == 0 || "${FORCE}" == 1 ]] || { echo "FORCE must be 0 or 1" >&2; exit 2; }
DEFAULT_SOURCE_STAGE1_JSONS=(
 "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000000_0002.opt_q.json"
 "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0000.opt_q.json"
 "/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0002.opt_q.json")
if [[ -n "${SOURCE_STAGE1_JSONS:-}" ]]; then read -r -a SOURCE_JSONS <<<"${SOURCE_STAGE1_JSONS}"; else SOURCE_JSONS=("${DEFAULT_SOURCE_STAGE1_JSONS[@]}"); fi
[[ "${#SOURCE_JSONS[@]}" -eq 3 ]] || { echo "Exactly three source JSONs required" >&2; exit 2; }
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if [[ -n "${CUDA_COMPAT}" ]]; then export LD_LIBRARY_PATH="${CUDA_COMPAT}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"; fi
mkdir -p "${PROJECT_ROOT}"
"${PYTHON_BIN}" -m born_haber.cli validate-liec-profile "${PROFILE_JSON}"
PREPARE=(-m born_haber.cli prepare-liec --output-root "${PROJECT_ROOT}/prepared_inputs" --expected-source-count 3 --reuse-valid)
for source in "${SOURCE_JSONS[@]}"; do PREPARE+=(--source-stage1-json "${source}"); done
if [[ "${FORCE}" == 1 ]]; then PREPARE+=(--force); fi
"${PYTHON_BIN}" "${PREPARE[@]}"
MANIFEST="${PROJECT_ROOT}/prepared_inputs/manifest.json"
mapfile -t JOBS < <("${PYTHON_BIN}" -c 'import json,sys
data=json.load(open(sys.argv[1],encoding="utf-8"))
for j in sorted(data["jobs"],key=lambda x:(x["n"],x["conformer_index"])): print("\t".join((str(j["n"]),str(j["conformer_index"]),j["tag"],j["metadata_json"])))' "${MANIFEST}")
[[ "${#JOBS[@]}" -eq 12 ]] || { echo "Manifest must contain 12 jobs" >&2; exit 2; }
run_one() {
 local n="$1" index="$2" tag="$3" metadata="$4"; local out="${PROJECT_ROOT}/n${n}/conformer_$(printf '%02d' "${index}")"; local -a force_args=(); [[ "${FORCE}" == 1 ]] && force_args+=(--force); mkdir -p "${out}"
 { echo "tag=${tag} n=${n} conformer=${index}"; echo "device=${DEVICE} max_parallel=${MAX_PARALLEL} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"; "${PYTHON_BIN}" -m born_haber.cli run-conformer "${metadata}" --profile "${PROFILE_JSON}" --output-dir "${out}" --device "${DEVICE}" "${force_args[@]}"; } >"${out}/run.log" 2>&1
}
status=0; pids=()
for row in "${JOBS[@]}"; do IFS=$'\t' read -r n index tag metadata <<<"${row}"; run_one "${n}" "${index}" "${tag}" "${metadata}" & pids+=("$!"); if [[ "${#pids[@]}" -ge "${MAX_PARALLEL}" ]]; then wait "${pids[0]}" || status=1; pids=("${pids[@]:1}"); fi; done
for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
[[ "${status}" -eq 0 ]] || { echo "At least one conformer failed; inspect run.log" >&2; exit "${status}"; }
COLLECT=(-m born_haber.cli collect-liec --project-root "${PROJECT_ROOT}" --profile "${PROFILE_JSON}" --reference-csv "${REFERENCE_CSV}")
if [[ -n "${STRICT_REFERENCE_TOLERANCE_V:-}" ]]; then COLLECT+=(--strict-reference-tolerance-v "${STRICT_REFERENCE_TOLERANCE_V}"); fi
"${PYTHON_BIN}" "${COLLECT[@]}"
echo "Completed 12 jobs. Summary: ${PROJECT_ROOT}/summary/liec_n_summary.json"
