#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 04.additional_rlx.sh
# ----------------------------------------------------------------------------
# 추가적인 cluster relaxation이 도움이 되는지 확인
# /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/{f}/3.00A_Li/over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv 초기구조들 Sevennet-omni omol25_low로 추가 relaxation 시켰을 때 
# 최종 /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/f/3.00A_Li/results_stage1/xyz/*.q_opt.xyz와 유사도가 초기구조 대비 더 나지는지 확인
# 비교용 정량화 수치: 동일 원자간 최적화(DFT-geometry optimizaiton vs sevennet-omol omni25_low) RMSD, (DFT energy는  추후 추가, 지금은 스킵)
# 주의: input과 output xyz파일 원자 순서가 유지되는지 확인하는 절차 필요
#
# ── additional_rlx.py 인자 설명 ─────────────────────────────────────────────
#   mlip_cluster_snap_input_path (위치 인자)
#       DFT geometry optimization의 입력으로 쓰인, 최적화되지 않은 원본 클러스터
#       snapshot xyz 파일들이 들어있는 디렉토리. 여기서는
#       cluster_generation/sevennet-omni/results/run_{f}/prod/cluster_radius/3.00A_Li
#       (over_threshold_..._carbonyl_li_distance.csv의 cluster_file 컬럼이
#       가리키는 디렉토리와 동일).
#   --dft-calculated-input-path
#       DFT 결과 디렉토리. {base}.q_opt.xyz(최종 최적화 구조, 필수)와
#       {base}.q_opt_trajectory.xyz(최적화 궤적, 있으면 원자 순서 검증에 사용)
#       를 포함해야 함. 여기서는
#       PySCF/results_cluster_fragments/{f}/3.00A_Li/results_stage1/xyz.
#   --output-dir
#       SevenNet-omni로 추가 relax한 xyz/trajectory/log 파일과 RMSD 비교
#       요약(csv+json)을 저장할 디렉토리.
#   --model / --modal / --device
#       SevenNetCalculator에 전달되는 모델 이름/모달리티/디바이스.
#       기본값 7net-omni / omol25_low / cuda.
#   --enable-oeq
#       cuEquivariance 대신 OpenEquivariance TP 가속기 사용 (MIG 환경에서
#       cuEquivariance의 cudaMallocAsync가 지원되지 않으므로 필요).
#   --gpu-memory-fraction
#       torch.cuda.set_per_process_memory_fraction으로 이 프로세스가 쓸 수
#       있는 CUDA 캐싱 allocator 메모리를 전체 디바이스 메모리 대비 비율로
#       제한 (0-1]. 여러 job이 같은 GPU/MIG 슬라이스를 공유할 때 사용.
#   --stage1-optimizer / --stage1-fmax / --stage1-max-steps
#       1단계(느슨한 수렴 기준)에 쓸 optimizer(fire/bfgs/lbfgs/none)와
#       force 임계값(eV/Angstrom), 최대 step 수. FIRE는 초기 구조가 최소점에서
#       멀 때 안정적으로 수렴하므로 기본값으로 사용. --stage1-optimizer none으로
#       1단계를 건너뛸 수 있음.
#   --stage2-optimizer / --stage2-fmax / --stage2-max-steps
#       2단계(엄격한 수렴 기준)에 쓸 optimizer와 force 임계값, 최대 step 수.
#       LBFGS(기본값)는 최소점 근처에서 quasi-Newton 방식으로 더 정밀하게
#       수렴하므로, DFT-optimized 구조와 실무적으로 비교할 수 있을 만큼
#       충분히 작은 --stage2-fmax(기본 0.01 eV/Angstrom)를 사용.
#   --maxstep
#       두 optimizer 단계 모두에 적용되는 1-step 최대 변위(Angstrom).
#   --allow-unconverged
#       1/2단계 optimizer가 각자의 step 예산 안에 fmax에 도달하지 못해도
#       에러를 내지 않고 결과를 유지하며 보고.
#   --skip-atom-order-mismatch
#       snapshot/DFT/trajectory xyz 파일 사이의 원자 순서(원소 나열)가 다르면
#       에러 대신 해당 클러스터를 건너뜀 (RMSD 비교가 원자 순서 일치를
#       전제로 하므로, 기본값은 에러로 즉시 중단하여 조용한 오류를 방지함).
#
# ── CLI 사용 예시 ────────────────────────────────────────────────────────────
#   python3 additional_rlx.py \
#       /home/rhosh/find_redox_mol/cluster_generation/sevennet-omni/results/run_pure_DEC/prod/cluster_radius/3.00A_Li \
#       --dft-calculated-input-path /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_DEC/3.00A_Li/results_stage1/xyz \
#       --output-dir /home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_DEC/3.00A_Li/additional_rlx \
#       --modal omol25_low --device cuda --enable-oeq \
#       --stage2-fmax 0.01 --allow-unconverged
#
# ── Input 파일 (읽기 전용, 이 스크립트가 만드는 것이 아님) ──────────────────
#   ${MLIP_SNAP_DIR}/{base}.xyz
#       DFT geometry optimization 입력으로 쓰인, 최적화되지 않은 원본 cluster
#       snapshot ("before" 구조). 00.3.extract_clusters_radius.sh /
#       extract_clusters_radius.py가 생성.
#   ${DFT_DIR}/{base}.q_opt.xyz
#       DFT(PySCF) 최종 최적화 구조. RMSD 비교의 기준(reference).
#   ${DFT_DIR}/{base}.q_opt_trajectory.xyz (있으면)
#       DFT 최적화 궤적. 첫 프레임만 원자 순서 검증에 사용.
#
# ── Output 파일 (이 스크립트가 ${OUTPUT_DIR}=${OUTPUT_ROOT}/{f}/prod/${TEMP}K/
#    cluster_radius/${RADIUS}_${CENTER_MOLECULE} 아래에 생성) ────────────────
#   xyz/{base}.mlip_opt.xyz       SevenNet-omni로 추가 relax한 최종 구조
#   traj/{base}.stage1.traj       FIRE(1단계) 최적화 궤적
#   traj/{base}.stage2.traj       LBFGS(2단계) 최적화 궤적
#   logs/{base}.stage1.log        1단계 optimizer 로그
#   logs/{base}.stage2.log        2단계 optimizer 로그
#   rmsd_summary.csv              클러스터별 rmsd_before_A(원본 vs DFT),
#                                 rmsd_after_A(추가 relax 후 vs DFT),
#                                 rmsd_improvement_A, mlip_relax_elapsed_sec
#                                 (해당 클러스터 SevenNet relaxation 경과 시간, 초)
#   rmsd_summary.json             전체 클러스터 평균/중앙값 RMSD 및
#                                 mean/median/total 경과 시간(초),
#                                 total_run_elapsed_sec(전체 실행 총 경과 시간)
# ============================================================================

RADIUS="3.00A"
CENTER_MOLECULE="Li"
TEMP=313
MLIP_SNAP_ROOT="${MLIP_SNAP_ROOT:-/home/rhosh/find_redox_mol/cluster_generation/sevennet-omni/results}"
DFT_ROOT="${DFT_ROOT:-/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./results_additional_rlx}"

MODAL="omol25_low"
DEVICE="cuda"
GPU_MEM_FRACTION="0.20"
STAGE2_FMAX="0.01"

# DFT geometry optimization이 이미 완료된 조성만 살리고 나머지는 주석 처리.
FILES=(
	#mix_all_near_equal
    #mix_DMC_DEC_1to1
	mix_DMC_EMC_1to1
	mix_EC_DEC_1to1
    #mix_EC_DMC_1to1
	#mix_EC_EMC_1to1
	#mix_EMC_DEC_1to1
	pure_DEC
	#pure_DMC
    #pure_EC
	#pure_EMC
)

for f in "${FILES[@]}"; do
	echo "Additional relaxation: ${f}"
	MLIP_SNAP_DIR="${MLIP_SNAP_ROOT}/run_${f}/prod/${TEMP}K/cluster_radius/${RADIUS}_${CENTER_MOLECULE}"
	DFT_DIR="${DFT_ROOT}/${f}/${RADIUS}_${CENTER_MOLECULE}/results_stage1/xyz"
	OUTPUT_DIR="${OUTPUT_ROOT}/${f}/prod/${TEMP}K/cluster_radius/${RADIUS}_${CENTER_MOLECULE}"

	python3 additional_rlx.py "$MLIP_SNAP_DIR" \
		--dft-calculated-input-path "$DFT_DIR" \
		--output-dir "$OUTPUT_DIR" \
		--modal "$MODAL" \
		--device "$DEVICE" \
		--gpu-memory-fraction "$GPU_MEM_FRACTION" \
		--stage2-fmax "$STAGE2_FMAX" \
		--allow-unconverged \
		--enable-oeq
done
