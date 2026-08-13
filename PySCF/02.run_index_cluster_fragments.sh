FRAMES=$(seq -s, 0 10 200)
echo "$FRAMES"
# run_index_cluster_fragments.py 는 xyz가 아니라 JSON 메타데이터를 처리하므로,
# preprocess_cluster_radius_batch.py(run_preprocess_cluster_radius_batch.sh)로
# 미리 전처리된 JSON 결과 디렉토리를 입력으로 사용합니다.
INPUT_DIR="${INPUT_DIR:-/home/rhosh/find_redox_mol/PySCF/cluster_radius_preprocessed_results}"
OUTPUT_DIR="${OUTPUT_DIR:-./results_cluster_fragments}"
RADIUS="3.00A"
CENTER_MOLECULE="Li" # Li/PF6
# 01.run_preprocess_cluster_radius_batch.sh가 INPUT_DIR/${f}/${TEMPERATURE_K}K/...
# 아래에 온도별로 전처리 결과를 저장하므로, 입력 경로에만 온도 디렉토리를 반영합니다.
# 출력(OUTPUT_DIR_SPECIFIC)은 그대로 두는데, 현재 DFT 계산 결과 경로 구조를
# 바꿀 필요가 없기 때문입니다 (필요시 OUTPUT_DIR 자체를 온도별로 다르게 지정해서 실행).
TEMPERATURE_K="313"
OVER_THRESHOLD_PERCENT="${OVER_THRESHOLD_PERCENT:-10}"

# List of composition JSON files to pack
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
	echo "Extracting ${f}"
    INPUT_DIR_SPECIFIC="${INPUT_DIR}/${f}/${TEMPERATURE_K}K/${RADIUS}_${CENTER_MOLECULE}"
    OUTPUT_DIR_SPECIFIC="${OUTPUT_DIR}/${f}/${RADIUS}_${CENTER_MOLECULE}"
	python3 run_index_cluster_fragments.py --plot-frames "$FRAMES" --plot-metric percent --over-threshold-percent "$OVER_THRESHOLD_PERCENT" --output-dir "$OUTPUT_DIR_SPECIFIC" --input-dir "$INPUT_DIR_SPECIFIC" 

	# run_index_cluster_fragments.py 가 만든 over_threshold_{percent}percent_xyz.csv 파일명은
	# format_percent_label()(run_index_cluster_fragments.py) 규칙으로 소수점/불필요한 0을 지운
	# 퍼센트 문자열을 사용한다 (예: 10.0 -> "10"). 동일한 규칙을 파이썬으로 그대로 재사용해서
	# 파일명이 어긋나지 않도록 한다.
	PERCENT_LABEL=$(python3 -c "
v = float(\"${OVER_THRESHOLD_PERCENT}\")
t = f'{v:g}'
print(t.rstrip('0').rstrip('.') if '.' in t else t)
")
	OVER_THRESHOLD_XYZ_CSV="${OUTPUT_DIR_SPECIFIC}/over_threshold_${PERCENT_LABEL}percent_xyz.csv"

	# CENTER_MOLECULE=Li 인 경우에만 carbonyl oxygen - Li+ 거리 기반 분류/대표 구조
	# 선정을 수행한다 (carbonyl_li_representative_dedup.py 참고).
	# 1) composition별로 그룹핑(항상 동일한 canonical 순서로 정렬해 출력)
	# 2) EC/DMC/EMC/DEC 등 carbonyl(C=O) 산소를 가진 분자는 carbonyl 산소가
	#    Li+에 더 가까운지(carbonyl-neighbor) 아닌지(carbonyl-away)를 분류
	# 3) composition과 carbonyl 배치까지 동일한 cluster는 대표 구조 1개만 남김
	if [[ "${CENTER_MOLECULE}" == "Li" ]]; then
		CARBONYL_OUTPUT_CSV="${OUTPUT_DIR_SPECIFIC}/over_threshold_${PERCENT_LABEL}percent_xyz_representative_carbonyl_li_distance.csv"
		python3 carbonyl_li_representative_dedup.py \
			--input-csv "$OVER_THRESHOLD_XYZ_CSV" \
			--output-csv "$CARBONYL_OUTPUT_CSV" \
			--center-name "Li"
	fi

done
