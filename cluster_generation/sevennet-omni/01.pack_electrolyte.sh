#!/usr/bin/env bash
set -euo pipefail
#	mix_EC_DEC_1to1.json
#	mix_all_near_equal.json
#	mix_DMC_EMC_1to1.json
#	mix_EMC_DEC_1to1.json
#	reference_EC18_DMC15.json
#	pure_DEC.json
#	pure_DMC.json
#	pure_EMC.json

# List of composition JSON files to pack
FILES=(
	mix_EMC_DEC_1to1.json
	reference_EC18_DMC15.json
	pure_DEC.json
	pure_DMC.json
	pure_EMC.json)

for f in "${FILES[@]}"; do
	echo "Packing ${f}"
	python3 pack_electrolyte.py "composition_input/${f}"
done
