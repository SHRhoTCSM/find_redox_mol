# Born–Haber 구현 plan

## AS-IS — 독립 프로젝트 scaffold에서 완료

- 독립 `src/born_haber` package skeleton
- strict JSON config validator와 미완성 profile template
- ingest→gas opt/frequency/SP→solution SP→thermo→ensemble→calibration→cycle DAG
- canonical task/artifact ID helper
- 순수 energy/sign/standard-state/ensemble 식
- input/result/cycle JSON schema
- execution stub의 fail-closed 동작
- task별 exact input role/cardinality와 mode별 calibration edge 계약
- direct helper source provenance 기록

아직 PySCF/CREST backend, attempt/artifact filesystem commit, scientific validator와 reference data import는 없다.

## TO-BE Phase 1 — 저장소와 lifecycle

1. attempt ID 생성, running/failed/interrupted/succeeded state machine
2. stdout/stderr/argv/resolved config/environment signature 저장
3. output checksum 검증 뒤 atomic artifact finalize
4. SQLite catalog와 checksum 기반 resume
5. path가 아니라 upstream artifact edge를 검사하는 validator
6. ArtifactRef/result metadata에 case/state/conformer, geometry, method/phase/thermo/calibration signature를 추가하고 compatibility negative test 작성

## TO-BE Phase 2 — electronic backend

1. explicit `phase.kind=gas|smd|pcm` builder
2. RKS/UKS, charge/spin parity, SCF retry/stability/`<S2>`
3. resolved XC/NLC/dispersion/grid/DF/solvent runtime log
4. gas optimization과 final gradient/integrity gate
5. same-geometry high-level gas/solution SP pair

## TO-BE Phase 3 — frequency와 thermo

1. raw Hessian/signed frequency/mode artifact
2. analytic–finite-difference pilot와 D3BJ derivative 확인
3. RRHO/qRRHO implementation adapter
4. T/P/scale/cutoff/reference-frequency별 analysis artifact
5. imaginary mode와 true-minimum gate

## TO-BE Phase 4 — conformer와 cycle

1. provided/CREST conformer import와 strict energy parser
2. geometry dedup, degeneracy와 exclusion provenance
3. state별 ensemble
4. computed reference 또는 experimental calibration artifact
5. coefficient/sign/unit를 가진 final cycle ledger

## TO-BE Phase 5 — data와 release

1. exact gas fixed-R pair 최소 10건 acquire/audit
2. gradient/Hessian representative
3. small/medium/PF6-containing end-to-end cases
4. full-cycle paper input이 확보되면 absolute potential regression
5. `contracts_only`, `gas_electronic_validated`, `thermochemistry_complete`, `paper_absolute_potential` release report

## 완료 조건

- 미입력 science field가 실행 전에 항상 실패
- direct result가 cycle component로 암묵 import되지 않음
- gas에 solvent object가 없음
- raw Hessian과 thermo model이 독립 artifact
- 모든 subtraction/assembly edge가 signature와 checksum으로 검증됨
- failed task가 downstream potential을 만들지 못함
- reference scale/source/equation이 machine-readable함
- source-exact가 아닌 case를 exact benchmark로 표시하지 않음
