RESULTSROOT="/home/rhosh/find_redox_mol/PySCF_B3LYP_6-311Gdp/results_cluster_fragments"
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

python collect_frontier_and_plot.py \
  --results-root $RESULTSROOT \
  --csv-name over_threshold_10percent_xyz_representative_carbonyl_li_distance.csv \
  --datasets $DATASETS \
  --combined-csv $RESULTSROOT/all_compositions_frontier.csv \
#  --include-gap \

