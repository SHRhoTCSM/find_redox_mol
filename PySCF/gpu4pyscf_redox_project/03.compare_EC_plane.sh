'''
xyz의 순서가 바뀌지 않아야 유효한 코드
Carbonyl C와 세 O의 최대 improper torsion
Carbonyl C가 세 O의 평면에서 이탈한 거리
세 O–C–O 각도의 합
C=O 결합 길이
각 EC의 정렬 후 local RMSD
전체 클러스터 RMSD
기준 구조 대비 각 변화량
'''

python scripts/validations/compare_ec_bending.py \
  results_stage1/xyz/SSIP_009100_0000.q_opt.xyz \
  results_stage5/reduction/xyz/SSIP_009400_0000.reduction_relaxed.xyz \
  --output-prefix validation/SSIP_009400_0000.ec_bending

python scripts/validations/validate_redox_outputs.py \
  --project-root . \
  --tag SSIP_009400_0000 \
  --require-stages 1,2,3,5r \
  --output-prefix validation/SSIP_009400_0000.redox_validation
'''
1   = Stage 1
2   = Stage 2
3   = vertical reduction
4   = vertical oxidation
5r  = adiabatic reduction
5o  = adiabatic oxidation

python scripts/validate_redox_outputs.py \
  --project-root . \
  --all \
  --require-stages 1,2,3,5r \
  --output-prefix validation/all_reduction_validation
'''
