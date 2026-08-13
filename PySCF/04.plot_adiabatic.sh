RESULTSROOT="/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments"
DATASETS=
	"mix_all_near_equal
	mix_DMC_DEC_1to1 
	mix_DMC_EMC_1to1 
	mix_EC_DEC_1to1 
	mix_EC_DMC_1to1 
	mix_EC_EMC_1to1
	mix_EMC_DEC_1to1
  	pure_DEC
	pure_DMC
  	pure_EC
	pure_EMC"

# adiabatic EA(stage5 reduction) / adiabatic IP(stage5 oxidation) / 둘 다(both) 중 선택.
# 실행 시 첫 번째 인자로도 넘길 수 있다: ./04.plot_adiabatic.sh ip
MODE="${1:-${MODE:-both}}"
case "$MODE" in
  ea|ip|both) ;;
  *)
    echo "ERROR: MODE must be one of ea/ip/both, got '${MODE}'" >&2
    exit 1
    ;;
esac

python collect_adiabatic_and_plot.py \
  --results-root $RESULTSROOT \
  --csv-name over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv \
  --datasets $DATASETS \
  --mode "$MODE" \
  --combined-csv "$RESULTSROOT/all_compositions_adiabatic_${MODE}.csv" \
  --plot "$RESULTSROOT/all_compositions_adiabatic_${MODE}.png"
