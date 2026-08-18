# Decision log

## AS-IS 판단

- direct project는 equilibrium-continuum electronic diagnostic이므로 Born–Haber component source로 재사용하지 않는다.
- 외부 monolithic driver는 목표 method, restart provenance, ensemble 및 failure gate가 맞지 않아 복사하지 않는다.
- 빈 sibling에는 과거 `results_stage*` 호환 layer보다 독립 identity/DAG가 적합하다.

## 2026-08-17 — 독립 project와 task-DAG 채택

**결정:** `PySCF_Born_Haber`는 direct stage 1–5와 별도 package/output namespace를 사용한다. task 이름은 `gas_opt`, `gas_frequency`, `gas_sp`, `solution_sp`, `thermo`, `ensemble`, `calibration`, `cycle`로 고정한다.

**이유:** phase, state, conformer, thermo model과 upstream artifact가 identity에 들어가야 하며 번호형 stage/tag path로는 stale resume를 안전하게 막기 어렵다.

## 2026-08-17 — 과학 default 금지

**결정:** solvent, cavity/descriptors, conformer sampling, qRRHO, standard state, reference electrode, derivative backend를 필수 config로 둔다. 누락 시 hard fail한다.

**이유:** 이 선택들은 편의 기본값이 아니라 계산 observable을 바꾸며 논문 재현 조건과 production 조건이 다를 수 있다.

## 2026-08-17 — raw frequency와 thermo artifact 분리

**결정:** Hessian/modes는 immutable raw artifact로, RRHO/qRRHO/standard-state는 재조립 가능한 analysis artifact로 저장한다.

**이유:** qRRHO parameter sensitivity에 Hessian을 다시 계산할 필요가 없고 paper reproduction과 production model을 같은 raw data에서 독립 평가할 수 있다.

## 2026-08-17 — mode별 calibration edge와 exact role 계약

**결정:** `computed_reference_cycle`은 reference Ox/Red ensemble을 정확히 한 개씩 소비하고, `experimental_reference`는 upstream artifact를 소비하지 않는다. target `cycle`은 target Ox/Red ensemble과 calibration을 정확히 한 개씩 소비한다. static DAG는 두 mode의 보수적 dependency 합집합으로만 사용한다.

**이유:** experimental offset을 computed reference cycle처럼 가장하거나 reference ensemble을 target ensemble과 혼동하는 잘못된 조립을 role/cardinality 단계에서 차단해야 한다.

## 2026-08-17 — metadata gate 전 execution 해제 금지

**결정:** 현재 `ArtifactRef`의 role/artifact ID/checksum만으로 검사 가능한 edge shape만 build 시점에 승인한다. same-geometry/method/phase, conformer triplet, thermo 및 calibration compatibility는 task-specific result metadata와 loader가 생길 때까지 모든 `execute()`의 release blocker로 둔다.

**이유:** 존재하지 않는 metadata를 확인했다고 기록하는 것보다 계산을 생성하지 않는 fail-closed 상태가 stale·혼합 artifact 사용을 안전하게 막는다.

## 2026-08-17 — helper만 출처를 기록해 이식

**결정:** direct project에서 canonical hash, atomic JSON, standard-state와 ensemble 같은 순수 helper만 이식하고 module-level `SOURCE_PROVENANCE`를 둔다. direct driver/stage/result는 복사하지 않는다.

## 2026-08-17 — wB97X-3c 비채택

**결정:** 후보 데이터와 연관된 PDF는 출판물 title citation으로만 기록한다. PDF의 `wB97X-3c` method를 본 protocol/profile에 채택하거나 사용자 요청 method의 대체값으로 사용하지 않는다.

## TO-BE 미결정 사항

- production wB97X profile과 paper-reproduction profile의 geometry/frequency level
- SMD descriptor 또는 PCM cavity의 case별 값
- gas/solution-like conformer sampling phase
- RRHO/qRRHO implementation과 sensitivity list
- computed reference cycle 대 experimental offset
- CPU/GPU/version artifact reuse policy
- analytic Hessian의 D3BJ derivative 검증과 numerical fallback

결정 전에는 template의 해당 필드를 null/`__REQUIRED__`로 유지한다.

## 2026-08-18 — pure-EC 실행 lane과 Li 부호

**결정:** pure-EC 검증 lane은 gas SVPD optimization/frequency, same-geometry TZVPD gas/IEF-PCM SP, Ox/Red conformer ensemble을 사용한다. Li/Li+ absolute constant는 +1.4 V로 고정한다.

**이유:** 구현식 `E=-ΔGred/n-Eabs(ref)`에서 -1.4 V를 넣으면 +1.4 V를 더해 결과가 정확히 2.8 V 높아진다. reference calibration 차이는 diagnostic comparison metadata에 기록한다.
