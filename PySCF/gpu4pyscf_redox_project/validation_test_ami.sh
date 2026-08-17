python validation_test_ami.py prepare SSIP_000000_0001.json \
  --source-xyz SSIP_000000_0001.xyz \
  --coordinate-unit angstrom \
  --output-root validation_runs/ami_liec_pcm

python validation_test_ami.py screen \
  --output-root validation_runs/ami_liec_pcm \
  --pcm-method IEF-PCM \
  --pcm-lebedev-order 29

python validation_test_ami.py select \
  --output-root validation_runs/ami_liec_pcm \
  --max-optimized-li-o-distance-angstrom "$PROJECT_LI_O_CUTOFF_A"

python validation_test_ami.py redox \
  --output-root validation_runs/ami_liec_pcm \
  --pcm-method IEF-PCM \
  --pcm-lebedev-order 29 \
  --reference-profile-json profiles/<sourced-pcm-reference>.json

python validation_test_ami.py compare \
  --output-root validation_runs/ami_liec_pcm