#!/usr/bin/env bash
# run_index_cluster_fragments.sh 가 참조하는 각 조성(run_${f})의 cluster_radius
# xyz 디렉토리를 preprocess_cluster_radius_batch.py 로 전처리하여
# JSON 결과를 OUTPUT_DIR/${f} 에 저장합니다.

INPUT_DIR="/home/rhosh/find_redox_mol/cluster_generation/sevennet-omni/results"
OUTPUT_DIR="${OUTPUT_DIR:-/home/rhosh/find_redox_mol/PySCF/cluster_radius_preprocessed_results}"
RADIUS="3.00A"
CENTER_MOLECULE="Li" # Li/PF6
# 03.prod.sh가 prod/{TEMPERATURE_K}K/ 아래에 온도별로 결과를 나눠 저장하므로
# (예: prod/313K/cluster_radius, prod/423K/cluster_radius), 어느 온도의 production
# 결과를 전처리할지 여기서 지정합니다. 현재 계산이 완료된 것은 313K뿐입니다.
TEMPERATURE_K="423"
# List of composition directories to preprocess (run_index_cluster_fragments.sh 와 동일한 목록)
FILES=(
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



for f in "${FILES[@]}"; do
	echo "Preprocessing ${f} (${TEMPERATURE_K}K)"
    SOURCE_DIR_SPECIFIC="${INPUT_DIR}/run_${f}/prod/${TEMPERATURE_K}K/cluster_radius/${RADIUS}_${CENTER_MOLECULE}"
    OUTPUT_DIR_SPECIFIC="${OUTPUT_DIR}/${f}/${TEMPERATURE_K}K/${RADIUS}_${CENTER_MOLECULE}"
    python3 preprocess_cluster_radius_batch.py --source-dir "$SOURCE_DIR_SPECIFIC" --output-dir "$OUTPUT_DIR_SPECIFIC"

done
