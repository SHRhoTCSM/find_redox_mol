#!/bin/bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 5 \
  --adiabatic-opt-level "low" \
  --adiabatic-mode reduction \
  --adiabatic-fraction 1.0 \ 
  --initial-geometry raw_input \

  #  --max-jobs-per-stage 1 \ # 실험용으로 1개만 실행


  #--adiabatic-fraction  default: 0.05



: <<'END_COMMENT'
python scripts/make_spin_density_cube.py \
  results_stage5/reduction/json/SSIP_009000_0000.adiabatic_reduction.json \
  --device gpu \
  --resolution-bohr 0.25 \
  --margin-bohr 5.0

이 스크립트는 다음 순서로 동작합니다.

Stage 5 JSON 읽기
→ relaxed XYZ hash 확인
→ 저장된 final method signature 확인
→ 동일 설정으로 최종 SPE 재계산
→ 기존 Stage 5 에너지와 1e-6 Hartree 이내인지 확인
→ spin density cube 생성

출력 위치:

results_stage5/reduction/cube/
SSIP_009000_0000.adiabatic_reduction_spin_density.cube

추가 검증 정보는:

SSIP_009000_0000.adiabatic_reduction_spin_density.cube.json

에 저장됩니다.

여기에는 다음 값이 포함됩니다.

재계산 에너지와 기존 에너지 차이
SCF 수렴 여부
<S²>
Nalpha
Nbeta
Tr[(Dalpha - Dbeta)S]
cube 수치 적분값
positive/negative spin 적분
grid 크기
cube 파일 크기  
END_COMMENT
