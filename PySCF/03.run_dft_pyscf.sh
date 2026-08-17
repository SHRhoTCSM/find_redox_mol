#!/bin/bash
set -euo pipefail
# LEGACY/schema-v1 entry point. 이 파일은 기존 결과 재현용으로 보존하며
# 새 direct-solvent stage 3/4/5 계약을 실행하지 않는다. Canonical 실행은
# gpu4pyscf_redox_project/scripts/run_redox_pipeline_v2.py 또는
# gpu4pyscf_redox_project/test_v2.sh를 사용한다.
# 반드시 OUTPUT 저장 시 CENTERMOLECULEINFO_FRAMEINFO_CENTERMOLECULEID 구조 개선해야함. 현재는 Temperature가 같으면 결과파일 overwrite됨.
# 입력 목록은 FILES 배열에 넣는다.
# 각 항목은 최소한 metadata_file, cluster_file 열을 가진 CSV 파일이어야 한다.
# 아래 파일은 carbonyl_li_representative_dedup.py가 만든 결과로, 다음 컬럼을 추가로 갖는다.
#   composition                    : run_index_cluster_fragments.py와 동일한 canonical 순서로 만든 조성 라벨
#   carbonyl_pattern                : EC/DMC/EMC/DEC 등 carbonyl(C=O) 산소가 Li+에 더 가까운지
#                                      (neighbor) 아닌지(away)를 분자 이름별로 정리한 값
#   n_duplicates_removed            : 같은 composition+carbonyl_pattern을 가져서 제거된 중복 cluster 수
#   carbonyl_li_distance_detail     : 대표 구조의 fragment별 carbonyl-O/Li 거리 상세 값
# run_redox_pipeline.py의 discover_jobs_from_csv()는 csv.DictReader로 "metadata_file"과
# "cluster_file" 컬럼만 이름으로 찾아 읽으므로, 위 추가 컬럼이 있어도 그대로 인식/무시되고
# 파이프라인 입력으로 문제 없이 사용할 수 있다.
OVER_THRESHOLD_PERCENT="${OVER_THRESHOLD_PERCENT:-10}"
FILES=(
  #mix_all_near_equal
  #mix_DMC_DEC_1to1
	#mix_DMC_EMC_1to1
	#mix_EC_DEC_1to1
  #mix_EC_DMC_1to1
	#mix_EC_EMC_1to1
	#mix_EMC_DEC_1to1
  #pure_DEC
	#pure_DMC
  pure_EC
	pure_EMC
)
RADIUS="3.00A"
CENTER_MOLECULE="Li"
# 공통 실행 옵션
DEVICE="gpu"
STAGES="${STAGES:-all}"
# stage1: reference charge optimization, stage 2: frontier(HOMO/LUMO) calculation and screening, stage 3: reduction vertical, stage 4: oxidation vertical, stage 5: adiabatic relaxation
# max-jobs-per-stage 의미:
# stage마다 우선순위로 선택된 작업 목록을 이 값까지만 실행한다.
# 0 또는 음수면 제한이 없어서, 해당 stage에서 실행 대상이 된 모든 클러스터를 돌린다.
# 예: 3이면 stage 1에서 최대 3개, stage 2에서 최대 3개, stage 3에서 최대 3개를 각각 실행한다.
#      단, stage별로 이미 성공한 결과가 있으면 기본적으로 그 항목은 건너뛰고 남은 후보에서 최대 3개를 실행한다.
#      즉, "stage 1,2,3을 각각 3개씩"이 맞지만, 이미 완료된 작업은 다시 돌리지 않는다.
#      다시 계산해서 같은 결과 파일을 덮어쓰려면 --force 를 함께 써야 한다.
MAX_JOBS_PER_STAGE=0
ADIABATIC_MODE="${ADIABATIC_MODE:-reduction}"
ADIABATIC_OPT_LEVEL="${ADIABATIC_OPT_LEVEL:-low}"

# 전자구조 profile. BASIS를 비워 두면 production composite
# (def2-SVPD geometry -> def2-TZVPD final SPE)를 사용한다.
# paper-exact wB97X geometry: BASIS=def2-tzvpd
# B3LYP profile: XC=b3lyp BASIS='6-311++G(d,p)'
XC="${XC:-wb97x-d3bj}"
BASIS="${BASIS:-}"

# 용매 모델(solvent model) 선택.
# - "smd": 기본값. redox_common.py의 커스텀 EC(ethylene carbonate) SMD 기술자를 사용한다.
# - "pcm": PCM_METHOD/PCM_EPS/PCM_LEBEDEV_ORDER를 명시한다.
# 이 값은 make_mf()를 호출하는 모든 stage(1~5)에 동일하게 전달된다.
SOLVENT_MODEL="${SOLVENT_MODEL:-smd}" # smd / pcm
SOLVENT_EPS="${SOLVENT_EPS:-33.6}"
PCM_METHOD="${PCM_METHOD:-C-PCM}"
PCM_EPS="${PCM_EPS:-33.6}"
PCM_LEBEDEV_ORDER="${PCM_LEBEDEV_ORDER:-29}"

# 채택 test-set 예시:
#   wB97X/SMD exact electronic profile:
#     STAGES=all BASIS=def2-tzvpd SOLVENT_MODEL=smd SOLVENT_EPS=33.6 bash 03.run_dft_pyscf.sh
#   wB97X/C-PCM 6-case subset:
#     STAGES=all BASIS=def2-tzvpd SOLVENT_MODEL=pcm PCM_METHOD=C-PCM PCM_EPS=33.6 bash 03.run_dft_pyscf.sh
#   B3LYP/PCM partial regression:
#     STAGES=all XC=b3lyp BASIS='6-311++G(d,p)' SOLVENT_MODEL=pcm PCM_METHOD=IEF-PCM PCM_EPS=89.78 bash 03.run_dft_pyscf.sh


# Stage 1: reference charge 상태 최적화.
# - 입력은 CSV의 metadata_file 열에 적힌 JSON 메타데이터다.
# - --device는 GPU/CPU 선택이다.
# - 이미 성공한 results_stage1/json/*.opt_q.json 이 있으면 기본적으로 건너뛴다.
# - --force 를 주면 같은 출력 경로에 다시 계산해서 덮어쓴다.
# - --max-jobs-per-stage 는 stage 1에서 실제로 다시 돌릴 개수의 상한이다.
# - 최적화 궤적(trajectory)은 results_stage1/xyz/<tag>.q_opt_trajectory.xyz 에
#   <tag>.q_opt.xyz 와 별도의 multi-frame XYZ 파일로 자동 저장된다.
#   (필요 없으면 파이프라인에 --no-trajectory 를 추가해서 끌 수 있다.)

# Stage 2: frontier(HOMO/LUMO) 계산 및 screening.
# - --frontier-window: HOMO/LUMO 주변 몇 개 오비탈을 확인할지 정한다.
# - --solvent-eps: SMD 유전율을 stage 1과 stage 2에 동일하게 넣고 싶을 때 사용한다.
# - 이미 성공한 results_stage2/json/*.frontier_q.json 이 있으면 기본적으로 건너뛴다.
# - --force 를 주면 다시 계산해서 같은 결과 경로를 덮어쓴다.
# - --max-jobs-per-stage 는 stage 2에서 실제로 다시 돌릴 개수의 상한이다.

# Stage 3: reduction vertical 계산.
# - --vertical-reduction-fraction: stage 2를 통과한 후보 중 실행할 비율.
# - --vertical-reduction-top-n: 위 비율 대신 상위 N개만 실행하고 싶을 때 사용.
# - --lumo-max: LUMO 에너지 상한(eV). 이 값보다 낮은 후보만 계산한다.
# - 이미 성공한 results_stage3/json/*.vertical_qm1.json 이 있으면 기본적으로 건너뛴다.
# - --force 를 주면 다시 계산해서 같은 결과 경로를 덮어쓴다.
# - --max-jobs-per-stage 는 stage 3에서 실제로 다시 돌릴 개수의 상한이다.

# Stage 4: oxidation vertical 계산.
# - --vertical-oxidation-fraction: stage 2를 통과한 후보 중 실행할 비율.
# - --vertical-oxidation-top-n: 위 비율 대신 상위 N개만 실행하고 싶을 때 사용.
# - --homo-min: HOMO 에너지 하한(eV). 이 값보다 높은 후보만 계산한다.
# - 이미 성공한 results_stage4/json/*.vertical_qp1.json 이 있으면 기본적으로 건너뛴다.
# - --force 를 주면 다시 계산해서 같은 결과 경로를 덮어쓴다.
# - --max-jobs-per-stage 는 stage 4에서 실제로 다시 돌릴 개수의 상한이다.

# Stage 5: adiabatic relaxation.
# - --adiabatic-mode: reduction / oxidation / both / none 중 선택한다.
# - --adiabatic-fraction: vertical stage 결과 중 stage 5로 넘길 비율.
# - --adiabatic-top-n: 위 비율 대신 상위 N개만 실행하고 싶을 때 사용.
# - --adiabatic-ea-min: reduction 모드에서 EA(eV) 하한.
# - --adiabatic-ip-max: oxidation 모드에서 IP(eV) 상한.
# - --adiabatic-opt-level: low는 geometry-tier, high는 signed stage-2 final tier를 뜻한다.
# - 이미 성공한 results_stage5/*/json/*.adiabatic_*.json 이 있으면 기본적으로 건너뛴다.
# - --force 를 주면 다시 계산해서 같은 결과 경로를 덮어쓴다.
# - --max-jobs-per-stage 는 stage 5에서 실제로 다시 돌릴 개수의 상한이다.


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${SCRIPT_DIR}/gpu4pyscf_redox_project/scripts/run_redox_pipeline.py"

for f in "${FILES[@]}"; do
  input_csv="/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/${f}/${RADIUS}_${CENTER_MOLECULE}/over_threshold_${OVER_THRESHOLD_PERCENT}percent_xyz_representative_carbonyl_li_distance.csv"

  echo "Running pipeline for ${input_csv}"
  cmd=(
    python "${PIPELINE_SCRIPT}"
    --input-csv "${input_csv}"
    --device "${DEVICE}"
    --stages "${STAGES}"
    --max-jobs-per-stage "${MAX_JOBS_PER_STAGE}"
    --adiabatic-opt-level "${ADIABATIC_OPT_LEVEL}"
    --adiabatic-mode "${ADIABATIC_MODE}"
    --adiabatic-fraction 1.0
    --adiabatic-source frontier
    --solvent-model "${SOLVENT_MODEL}"
    --xc "${XC}"
  )
  if [[ -n "${BASIS}" ]]; then
    cmd+=(--basis "${BASIS}")
  fi
  if [[ "${SOLVENT_MODEL}" == "smd" ]]; then
    cmd+=(--solvent-eps "${SOLVENT_EPS}")
  fi
  if [[ "${SOLVENT_MODEL}" == "pcm" ]]; then
    cmd+=(
      --pcm-method "${PCM_METHOD}"
      --pcm-eps "${PCM_EPS}"
      --pcm-lebedev-order "${PCM_LEBEDEV_ORDER}"
    )
  fi
  "${cmd[@]}"
done
