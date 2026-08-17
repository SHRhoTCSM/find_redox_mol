# Test-set 준비

## AS-IS

현재 프로젝트에는 실행 XYZ나 검증 완료 reference energy가 없다. `validation_data/source_registry.json`은 acquisition/audit 대상 registry이며 executable benchmark manifest가 아니다.

## TO-BE 데이터 계층

### Tier A — 순수 contract fixture

- 인위적인 energy ledger로 sign, unit, standard-state, ensemble, calibration 식 검증
- LiEC3PF6 composition convention fixture: `Q=0, 2S=0 -> Q=-1, 2S=1`
- malformed config, hash, resume와 signature mismatch fixture

### Tier B — gas electronic code parity

- source-audited exact Cartesian과 charge/spin이 있는 paired Li–electrolyte cluster 최소 10건
- 동일 geometry의 charge pair를 coordinate hash로 연결
- source method/basis/energy unit/multiplicity를 원본 record에서 재확인한 뒤 활성화

### Tier C — gradient/frequency

- 작은 Li–carbonate 또는 PF6-containing representative
- analytic/finite-difference gradient와 Hessian
- D3BJ derivative가 포함되는지 componentwise 검사

### Tier D — full cycle

- exact input, gas optimization/frequency, continuum 설정, thermo model, reference scale가 모두 확인된 case
- exact source input이 없는 multi-Li 문헌값은 trend/protocol target으로만 유지

## 구조 provenance 상태

모든 구조는 다음 중 하나여야 한다.

- `source_exact`
- `seed_from_source`
- `reconstructed`
- `unavailable`

source record URL/version/file SHA-256/record index와 local structure SHA-256을 분리한다. seed와 paper reference geometry를 같은 것으로 표시하지 않는다.

## 후보 source의 제한

후보 공개 data와 연결된 출판 논문은 Wei et al., *An Accurate Charge-Aware Machine-Learning Interatomic Potential for the Reduction of Li-Ion Battery Electrolytes in Solution*, J. Chem. Theory Comput. 2026, 22, 2515–2528, DOI `10.1021/acs.jctc.5c01735`로 인용한다. 제목과 DOI는 사용자가 제공한 `ct5c01735.pdf`(SHA-256 `34f1af990e463debd0246d12574a9cc9d8482b6ca5c3fdc3c26402e6dc423a7b`)에서 직접 확인했다. 그 PDF의 `wB97X-3c` method는 이 프로젝트에 채택하지 않으며, source record 자체의 method metadata를 별도 audit하기 전에는 목표 wB97X-D3BJ benchmark로 활성화하지 않는다.

## 활성화 조건

1. source archive version/commit와 checksum 고정
2. parser가 atom/order/coordinates/charge/energy unit을 검증
3. multiplicity와 electron parity audit
4. 같은 geometry pair hash 검증
5. source observable과 project observable mapping 명시
6. 최소 10건의 selection rule 사전 고정
7. fixed-R replay 통과 후에만 active manifest로 승격

다른 method의 case로 최소 개수를 억지로 채우지 않는다.
