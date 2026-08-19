# Validation과 사용 금지 조건

현재 scaffold의 cycle algebra와 schema는 `Ox + n e- -> Red` reduction-potential
convention만 승인한다. Oxidation 실행 방향은 별도 `Delta G_ox`/reduction-couple
mapping과 schema test가 구현되기 전에는 config validation에서 거부한다.

## AS-IS release level

현재 release level은 `contracts_only`다. 다음만 검증할 수 있다.

- incomplete scientific config hard failure
- canonical task/artifact identity
- DAG acyclic/dependency 및 task input role/cardinality contract
- Born–Haber component 식과 reduction sign
- standard-state 및 conformer log-sum-exp helper

전자에너지, Hessian, potential의 물리적 정확도를 검증했다고 주장할 수 없다.
또한 현재 `ArtifactRef(role, artifact_id, sha256)`만으로는 case/state/conformer,
geometry, method, phase 또는 thermo/calibration 조건을 비교할 수 없다. 따라서 아래
same-geometry/method gate는 구현 완료된 검사가 아니라 execution backend의 release
blocker다.

## TO-BE release profiles

### `gas_electronic_validated`

- solvent object가 실제로 미부착
- charge/spin/electron parity 통과
- SCF convergence/stability/`<S2>` 저장
- fixed-geometry CPU/GPU와 source regression 통과

### `thermochemistry_complete`

- gas minimum과 raw Hessian/modes artifact
- imaginary-mode gate
- 명시된 RRHO/qRRHO implementation과 T/P/scale/cutoff
- retained/excluded conformer와 ensemble weight
- standard-state bookkeeping

### `paper_absolute_potential`

- exact 또는 허용된 source structure provenance
- same-geometry gas/solution signature gate
- Ox/Red ensemble complete
- calibration source/조건/식/scale complete
- component ledger closure와 reference benchmark 통과

## 필수 failure gate

- scientific config 누락/null/placeholder
- gas에 solvent object 부착 또는 `epsilon=1` gas 대체
- gas/solution SP의 geometry/electronic signature 불일치
- SCF, geometry, stability, Hessian 또는 integrity 실패
- malformed CREST energy 또는 conformer exclusion reason 누락
- raw frequency 없이 thermo 생성
- 서로 다른 qRRHO model을 state 간 혼합
- checksum/completion marker/upstream artifact 불일치
- failed/interrupted attempt resume
- calibration citation, scale 또는 equation 누락

## 사용하면 안 되는 경우

- 현재 scaffold output을 실제 PySCF 계산 결과라고 보고할 때
- direct SMD/PCM optimized energy를 gas-cycle component로 자동 재사용할 때
- exact Cartesian이 없는 paper value에 strict numerical reproduction을 주장할 때
- wB97X-3c 결과를 wB97X-D3BJ/SVPD/TZVPD 검증으로 취급할 때
- single conformer electronic minimum을 finite-temperature ensemble로 부를 때
- qRRHO로 imaginary mode를 은폐할 때
- reference 조건이 다른 experimental potential을 같은 scale로 직접 비교할 때

## 구현 후 필수 테스트

- gas SP/gradient/Hessian analytic–finite-difference
- D3BJ energy/gradient/Hessian contribution
- same-geometry gas/SMD 또는 PCM closure
- CPU/GPU fixed-R parity
- interrupted attempt/resume와 checksum corruption
- small Li–carbonate end-to-end cycle
- source-audited paired cluster 및 full-cycle reference regression

## execution 해제 전 metadata blocker

artifact/result schema와 runtime loader에 최소한 case/state/conformer ID, geometry
SHA-256, resolved electronic method signature, explicit phase/solvent signature,
thermochemistry signature, calibration scale/equation, artifact schema version과 file
checksums가 있어야 한다. solvation pair, ensemble, calibration, cycle executor는 해당
필드를 실제 upstream result에서 읽어 비교하고 불일치·누락·extra edge를 모두
hard-fail해야 한다. 이 validator와 end-to-end negative test 없이는 `execute()` stub을
해제하지 않는다.

## pure-EC runner validation

pure-EC runner는 12개(n=1..4 × conformer 3)의 electronic cycle이 geometry-gradient SCF gate, 최종 SCF, same-geometry, checksum과 radical-artifact gate를 통과한 뒤 ensemble과 electronic potential을 만든다. Hessian/minimum gate는 별도로 기록하며, 하나라도 실패한 n에는 RRHO potential을 만들지 않는다. 과거 Li 부호와 정확히 2.8 V 차이가 나는 regression도 결과 JSON에 저장한다.

C-PCM reference 0.58/0.43/0.12/0.04 V는 공개 exact geometry가 없고 FeCp+/0 calibration을 쓰므로 기본 판정은 model/calibration sensitivity다. strict numerical gate는 `STRICT_REFERENCE_TOLERANCE_V`를 명시할 때만 활성화한다.
