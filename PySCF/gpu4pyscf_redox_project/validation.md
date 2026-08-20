# 유효성 판정과 사용 금지 조건

## 1. 현재 신뢰할 수 있는 범위

새 실행에서 다음은 코드로 확인된다.

- 입력 XYZ/metadata와 optimized geometry hash
- Q/Q±1 charge와 electron-parity-compatible spin
- stage 1/2와 stage 3/4/5의 resolved XC/basis/solvent signature 일치
- SMD descriptor 또는 PCM method/ε/Lebedev 기록
- SCF 수렴 여부와 ΔSCF 부호/산식
- geometry optimizer가 보고한 convergence
- fragment integrity의 기본 거리 검사 결과 기록. Stage 5는 reference intact를
  요구하고 target fragmentation도 명시적 override 없이는 차단하지만, 이 거리 기반
  report 자체가 chemical product identity를 완전히 증명하지는 않음

Stage 1–4 gate만 통과한 결과는 **동일 equilibrium-continuum Hamiltonian의
electronic ΔSCF 계산**으로 사용할 수 있다. Stage 3은 physical solution vertical이
아니라 equilibrium-solvent fixed-geometry 값이고, Stage 4는 target-state relaxed
electronic 값이다. Schema-v2 Stage 5까지 통과하고 checksum-linked reference
profile이 적용되면 single-conformer direct PCM/SMD RRHO/qRRHO Gibbs potential은
보고할 수 있다. 다만 이는 conformer ensemble이나 paper gas-cycle을 포함하지 않으므로
논문 Table 4/5 재현값 또는 experimental onset으로 승격할 수 없다.

Frequency recovery의 `minimum_validated=true`도 이 범위를 넓히지 않는다. 이는 선택한
state/geometry에서 재계산한 Stage 5 projected frequency가 모두 양수인 harmonic local
minimum이라는 뜻이며 global conformer minimum 또는 lowest electronic root 판정이 아니다.

## 2. 실행 전 gate

### Gate A — method/test-set 호환성

```bash
python scripts/validations/validate_benchmark_manifest.py \
  --method-profile wb97x_tzvpd_paper --solvent-model smd
```

판정 규칙:

- wB97X/TZVPD + SMD: 문헌 target 11행 catalog count PASS; LiEC3PF6를 제외하면 usable target 10건이나 exact source Cartesian 부재로 executable strict-reproduction count는 0
- wB97X/TZVPD + PCM: 6건, 최소 10건 FAIL
- B3LYP + PCM: 14건, count PASS이나 PCM cavity 부분 일치 WARN
- B3LYP + SMD: 0건, FAIL
- composite SVPD→TZVPD는 wB97X paper set의 transfer run이지 exact-paper run이 아님

### Gate B — provenance

각 Q와 Q±1 계산에서 다음을 확인한다.

- driver log 첫 줄 command가 의도한 CLI와 동일
- scientific log에 `REDOX_EFFECTIVE_METHOD_BEGIN/END`가 정확히 하나 이상 존재
- 비교하는 두 state의 `method_signature`가 동일
- result JSON의 method signature가 log signature와 동일
- SMD면 8 descriptor 전체가 문헌 profile과 동일
- PCM이면 variant/ε/Lebedev뿐 아니라 runtime cavity scale/probe/discretization을 기록
- 계산 로그와 result JSON에 distribution 이름, PySCF/GPU4PySCF version, CPU/GPU backend가 있고 Q와 Q±1에서 동일; upstream과 다르면 재계산 또는 hard failure

논문이 cavity를 공개하지 않은 B3LYP set은 이 gate를 통과해도 “PySCF 내부 일관성”만 증명하며 Gaussian exact match는 아니다.

### Gate C — state/structure

- formal charge를 fragment 조성으로 독립 검산
- Q±1 relation 확인
- electron parity와 `2S` 확인
- LiEC3PF6는 실제 metadata와 결과 JSON 모두 `Q=0,2S=0 → Q=−1,2S=1`인지 확인하고, source input 공개 전에는 0.33 V absolute error에서 제외
- 최소 두 multiplicity와 여러 초기 guess 비교
- 서로 다른 seed/conformer에서 같은 minimum basin을 재현
- Li coordination, ligand loss, ring opening, cluster fragmentation 기록
- relaxed state에서 최종 gradient와 Hessian 확인
- Stage 4 recovery가 사용된 경우 `scf_recovery` provenance에서 v3 strategy와
  `apply_to_phase`를 확인한다. Lower-basis이면 geometry의 `def2-SVP→def2-SVPD` 또는
  final SP의 `def2-TZVP→def2-TZVPD` source/target basis, electron-count audit와
  `lower_basis_energy_accepted=false`를 확인하고, 실제 gradient/final energy SCF가
  production Hamiltonian의 zero-shift/zero-damping DIIS로 수렴했는지 확인
- frequency-recovery exact phase가 사용된 경우 selected endpoint의 diagnostic/seed/
  parent와 Stage 1→2→4→5 path/SHA chain, affected Stage 1/4 starting geometry/method/state,
  production SCF gate, calculation-attempt token으로 분리된 immutable Hessian path/SHA,
  capability policy v3의 authenticated owner와 CPSCF runtime controls, geomeTRIC
  factory/kernel consumption proof, pre-Hessian seed freeze, 첫 optimizer geometry SHA
  equality, 좌표 최대차 `<=1e-8 Å`와 energy 차 `<=1e-7 Eh`를 확인한다. 마지막에는
  Stage 5가 독립적으로 모든 projected frequency `>0 cm^-1`을 재확인해야 한다.

현재 자동 spin inference는 parity만 사용하고 ground state를 찾지 않는다. Stage 1과
Stage 4는 geomeTRIC convergence와 geometry-point SCF gate를 확인하고, schema-v2
Stage 5는 center-gradient threshold, Hessian antisymmetry 및 strictly-positive
projected-frequency gate를 자동 확인한다. 다만 최종 clean SCF **stability analysis**,
multiplicity scan과 global-minimum/conformer completeness는 publication gate로 자동
증명하지 않는다. 위의 여러 multiplicity/seed 요구는 현재 runner가 자동 생성하는
작업이 아니라 사용자가 준비하고 결과를 함께 감사해야 하는 release criterion이다.

## 3. 수치수렴 gate

대표 cluster subset에서 사전에 다음 목표를 적용한다.

| 검사 | 초기 목표 | 의미 |
|---|---:|---|
| 동일 fixed geometry/restart replay | `≤1e-7 Ha` | deterministic/backend reproducibility |
| Stage 4 recovery 후 production cleanup replay | `≤1e-7 Ha` | seed가 아니라 accepted production DIIS energy의 재현성 |
| CPU↔GPU electronic energy | 목표 `1e-7`, 최대 `1e-6 Ha` | backend parity |
| 저장 ΔSCF 산식 | `≤1e-8 eV` | JSON 산식 |
| grid level 3→4/5 redox Δ | `≤0.01 eV` | quadrature sensitivity |
| PCM Lebedev 29→41 redox Δ | `≤0.02 eV` | cavity-grid sensitivity |
| TZVPD→QZVPD redox Δ | `≤0.05 eV` | basis sensitivity; 진단용 |
| 여러 seed/conformer ensemble | `≤0.05 eV` | sampling convergence |
| 마지막 explicit shell 추가 | `≤0.10 eV` | cluster-size convergence |

이 값은 release 초기 목표이며 논문값에 맞춘 사후 조정값이 아니다. 실패하면 단일값 대신 sensitivity range를 보고한다.

### Frequency recovery v2 gate

Recovery 성공을 승인할 때 다음을 모두 확인한다.

- Stage 5 failure diagnostic의 모든 non-positive mode와 `±0.10 Å` seed path/SHA가
  success cache 밖에 있고, current most-negative mode의 양쪽 sign을 예산 안에서
  실제 upstream reoptimization했는가
- `frequency_tree_correction_budget`이 남은 handler/displacement-action/global budget과
  hard cap 3의 최솟값이며 `frequency_tree_corrections_used`가 durable session과
  일치하는가
- exact phase는 effective tree budget을 전부 소진한 뒤에만 시작했고,
  `exact_hessian_correction_budget`이 protocol/action/handler/global 잔여량의 최솟값인
  0/1인가
- endpoint 선택이 target/Stage 4 progress priority → 동일 state 안의 closest-to-zero
  worst frequency → lower center energy → endpoint ID 순이며, 서로 다른 charge state의
  절대 energy를 비교하지 않았는가. `exact_hessian_endpoint_selection`과 durable plan에
  priority/rank가 남고, 선택 seed가 terminal diagnostic의 most-negative mode `plus`
  orientation인가(`plus` 자체는 mode-sign 임의성 때문에 물리적 선호를 뜻하지 않음)
- reference endpoint는 Stage 1→2→4→5, target endpoint는 Stage 4→5로 route되고,
  선택된 Stage 1/2/4/5 결과와 exact-Hessian proof가 active pointer의 SHA와 일치하는가
- 공통 reference와 direction별 target이 모두 exact recovery인 경우
  `exact_hessian_recoveries.{1,4}`의 source direction·endpoint·proof를 각각 검증하는가.
  Pending common-reference pointer와 다른 direction replay에서도 Stage 1 artifact tamper를
  fail closed하며, ledger 없는 legacy combined pointer를 신뢰하지 않는가
- initial Hessian의 capability policy가 v3이고 `cpscf_conv_tol=1e-8`이 runtime
  `conv_tol_cpscf=1e-8`로 적용됐으며 Hessian `max_cycle=100`, `level_shift=0`, owner
  identity가 기록·검증됐는가. Artifact가 calculation-attempt token별로 고유하고 첫
  optimizer geometry SHA가 pre-Hessian seed와 같고 좌표 최대차가 `<=1e-8 Å`, SCF
  energy 차가 `<=1e-7 Eh`인 경우에만 gradient가 계산됐는가
- exact request에 geometry checkpoint가 섞이지 않았는가. 선택적 SCF/OOM/preemption은
  original frequency seed의 pristine replay이고 checkpoint-required geometry
  correction은 새 seed/Hessian branch 없이 fail closed했는가
- `FORCE=0` legacy migration은 검증된 displacement ledger를 보존해 한 번만 실행되고,
  running exact plan은 재충전 없이 같은 plan으로 resume되며 terminal exact failure는
  다시 실행되지 않는가
- reference는 positive-frequency minimum이지만 target이 nonminimum인 Stage 5 failure가
  전체 success로 승격되지 않고, reference state JSON/NPZ, Stage 1/2/4/5 chain, target
  diagnostic 및 계산 당시 profile path/SHA/signature를 묶은 immutable partial proof를
  남기는가
- root 양쪽 sign의 full/reference-only candidate를 같은 reference Gibbs로 비교한 뒤
  reference-only가 낮을 때 모든 direction에 pending pointer를 게시하고, 다음
  `FORCE=0`이 selected Stage 1/2를 유지하면서 target Stage 4/5에 새 3+1 budget을 주는가
- sign-launch 전 durable in-flight plan, partial pointer publication reconcile 및
  `FORCE=1` supersede가 child/pointer 쓰기 경계의 crash 후에도 완료된 stage를 덮어쓰거나
  correction을 다시 charge하거나 오래된 common reference를 부활시키지 않는가
- whole Stage 5 reference recovery도 source full pointer와 모든 peer pending pointer를
  하나의 durable intent로 먼저 기록하고, source pointer 직후 crash에서 job-entry
  reconciliation이 peer를 완성해 mixed common-reference 상태를 남기지 않는가

`minimum_validated=true`는 위 final frequency gate가 확인한 selected state/geometry의
harmonic local minimum이다. 이는 global conformer minimum, 가장 안정한 electronic root,
두 sign 밖의 모든 basin 또는 충분한 sampling을 증명하지 않는다. 한 sign만 성공한
displacement branch는 local positive-frequency candidate를 가질 수 있어도
`partial_sign_success=true`와 `minimum_not_guaranteed=true`를 유지한다.
첫 optimizer energy 연속성은 즉각적인 root switch를 막는 수치 gate이지 SCF stability,
lowest-root 또는 fragment-localized SOMO를 증명하는 검사는 아니다.

### 수치 gate, cross-code gate, scientific accuracy의 분리

| 분류 | 질문 | 초기 gate |
|---|---|---:|
| bookkeeping | 저장된 component로 같은 값을 재조립하는가 | `≤1e-8 eV` |
| same-backend numerical | 같은 geometry/method 반복이 같은가 | `≤1e-7 Ha` |
| ECLiPF6 cross-code | ORCA/source와 PySCF gas fixed-R ΔSCF가 같은가 | MAE `≤0.02 eV`, max `≤0.05 eV`, ≥95% converged/stable |
| exact-setting solution cross-code | cavity까지 같은 PCM/SMD fixed-R 값이 같은가 | MAE `≤0.05 eV`, max `≤0.10 eV` |
| strict same-protocol AIP/AEA | 같은 minimum과 electronic ΔSCF인가 | MAE `≤0.05 eV`, max `≤0.10 eV` |
| full-cycle code reproduction | exact inputs에서 논문 potential을 재현하는가 | MAE `≤0.05 V`, max `≤0.10 V` |

위 수치는 첫 release의 engineering gate다. 실험 정확도나 모든 cluster에 적용되는 보편 오차한계가 아니다. source cavity/Cartesian/state가 없으면 해당 tight gate를 적용하지 않는다.

## 4. 문헌 비교 gate

### ECLiPF6 gas paired cluster

[공개 ECLiPF6 JSON](https://github.com/leifjacobson/MLFF_test_data/tree/main/ECLiPF6)의 같은-coordinate `dataset_i↔iii`, `dataset_ii↔iv` pair를 gas wB97X-D3BJ/def2-TZVPD fixed-R code-parity에 사용한다. active gate 전에는 다음을 완료한다.

- source commit/file SHA-256과 record index 고정
- coordinate hash pair 일치, charge difference 1, energy unit 검증
- JSON에 없는 multiplicity를 electron parity/source input으로 audit
- size/charge/composition으로 최소 10 pair 사전 선택
- total energy뿐 아니라 SCF root, spin density, convergence/stability 확인

`i↔ii` relaxed 차이는 source geometry가 wB97X-3c/SMD이고 energy가 gas TZVPD SP인 composite 값이다. strict gas AEA 또는 solution AEA gate에 넣지 않는다.

### wB97X/SMD 11

현재 가능한 판정:

- 조성/charge/spin/fragment integrity
- 동일 method/solvent provenance
- cluster-size에 따른 electronic EA trend
- reduced spin localization

아직 금지된 판정:

- Table 5 E1과 raw stage-5 EA의 absolute MAE
- 1.43 V를 모든 결과에 더해 “재현”했다고 주장
- exact geometry cross-code comparison(공개 Cartesian 미확보)

frequency와 reference pipeline이 추가된 뒤에도 exact source Cartesian/input이 없으면 우선 rank/trend만 비교한다. exact inputs가 공개·pin된 뒤에만 동일 298 K thermodynamic cycle과 FeCp+/0 convention으로 absolute potential MAE를 계산한다. 그 전의 provisional target은 LiEC3PF6 제외 10건에서 Spearman `ρ≥0.9`이며, 이는 물리적 정확도 기준이 아니라 순위 회귀 gate다.

### wB97X C-PCM 6

Table 4의 C-PCM/SMD 차이는 model sensitivity로 비교한다. 동일 common reference에서는 case 간 상대 전위 차이가 유용하지만, direct-solvent optimized PySCF 값과 paper gas-geometry cycle의 절대값을 바로 비교하지 않는다. 6건을 10건으로 표기하지 않는다.

### B3LYP/PCM 14

- SI 구조 motif와 Li coordination 유지 여부
- Table 1 KS LUMO ordering/Spearman
- 동일 PySCF condition의 repeatability

만 비교한다. LUMO MAE를 EA/potential MAE라고 부르지 않는다. PCM cavity와 exact Cartesian 부재 때문에 tight absolute cross-code threshold를 두지 않는다.

## 5. Gibbs/potential 승격 gate

결과를 Gibbs redox potential로 부르려면 각 state/conformer에 다음이 모두 있어야 한다.

- frequency와 imaginary-mode 판정
- ZPE, H correction, entropy와 선택한 thermal model(raw RRHO 또는 qRRHO); production robustness에서는 둘 다 별도 저장
- qRRHO를 선택한 경우 implementation, 보간 기준주파수 `nu_ref`, damping/inertia convention, 별도의 numerical mode cutoff와 qRRHO correction
- 온도/압력 및 1 atm↔1 M correction
- conformer identity, degeneracy, Boltzmann weights
- gas-cycle 또는 direct-solution cycle의 일관된 정의
- electron/free-energy sign convention
- 실험 reference couple, electrolyte, temperature와 electrode conversion

PySCF bench-parity score는 공개 구현과 같은 raw `pyscf.hessian.thermo.thermo` RRHO로 만든다. Production robustness의 별도 project qRRHO는 `nu_ref=100 cm^-1`, numerical cutoff `1 cm^-1`, frequency scale `1.0`, `T=298.15 K`, `p=1 atm`으로 사전 고정한다. 같은 Hessian에서 `nu_ref=50/100/150 cm^-1`를 다시 조립하되 각 값은 별도 checksum-linked profile JSON이어야 하고 50/150은 `project_sensitivity`다. 최종 1전자 redox potential의 `nu_ref` spread가 `<=0.05 V`이면 PASS, `>0.05`이고 `<=0.10 V`이면 WARN과 범위 보고, `>0.10 V` 또는 순위/부호 변경이면 단일 production potential을 FAIL 처리한다. 이는 논문 허용오차가 아니라 이 프로젝트의 engineering release rule이다. raw RRHO와 qRRHO의 차이 자체는 FAIL 기준이 아니며 서로 다른 model dependence로 별도 보고하고 같은 benchmark score에 섞지 않는다.

Frequency/Hessian, thermal model 또는 필수 reference profile처럼 **실행 hard gate**가
없으면 schema-v2 runner는 preflight 또는 Stage 5에서 fail closed하고 전위를 쓰지
않는다. 특정 status 문자열은 driver/error 위치에 따라 다르므로 이 문서가 하나를
보장하지 않는다. 반면 conformer ensemble은 아직 executable hard gate가
아니므로, 단일 conformer Stage-5 결과가 성공할 수는 있지만 publication-level
ensemble potential로 승격할 수 없다. Schema-v2 validator는 upstream path/SHA,
state artifact identity/checksum, signed frequency와 mode count, thermal signature 및
Gibbs/alias 재계산을 검사한다. 필수 profile calibration과 그 부호식 재계산은
구현되었지만 Boltzmann conformer ensemble, paper-specific FeCp 계산 cycle 및 exact
source input은 아직 없다. 따라서 현재 결과는 single-conformer direct-solution
potential이며 paper absolute-potential 승격 gate를 통과하지 않는다.

release profile은 다음처럼 분리한다.

| profile | 필수 artifact | 보고 가능한 값 |
|---|---|---|
| `electronic_only` | converged state energy, compatible method/state/geometry signature | HOMO/LUMO, qualified electronic ΔSCF |
| `thermochemistry_complete` | 선택 phase와 일치하는 minimum/frequency, RRHO/qRRHO, standard state, conformer ensemble | state/reaction Gibbs components |
| `paper_absolute_potential` | 위 전부 + solvation pair + reference calibration + exact paper comparability | declared scale의 298 K potential |

validator는 요청 profile의 artifact가 하나라도 없으면 PASS를 주지 않아야 한다.

`scripts/run_redox_pipeline_v2.py`의 schema-v2 CLI는 solvent object가 없는 `gas` Hamiltonian과 gas
Hessian/RRHO·qRRHO를 지원한다. 다만 이 direct-repository gas terminal은
gas reaction ΔG까지만 보고하며 기준전극 calibration과 전극전위는 `null`이다.
ChemRxiv Table 4/5의 gas-geometry thermodynamic cycle을 재현하려면 여기에
same-geometry solution solvation single point와 cycle 조립이 더 필요하며,
그 구현은 이 direct-solvation branch의 범위 밖이다. `ε=1` SMD/PCM을 gas로 간주하지 않는다.

## 6. 이 방법을 사용하면 안 되는 경우

- 선택 method/solvent lane에 호환 문헌셋이 없는데 paper-validated라고 주장할 때
- SMD 결과를 PCM 문헌값에 또는 그 반대로 비교할 때
- project-level/full numerical Hessian 또는 재최적화·Stage 5 재검사 없이 displaced
  geometry를 thermal minimum fallback으로 승인할 때
- GPU4PySCF backend가 허용 목록 밖의 성분(D4 포함)을 수치미분하거나, SMD CDS/D3
  내부 성분의 displacement·tensor·assembly 증거를 기록하지 못할 때
- ε만 같고 SMD descriptor나 PCM cavity/variant가 다른 경우
- `cavity_definition`의 문구가 있다는 이유만으로 runtime cavity/radii와
  machine-verified exact match라고 주장할 때(현재는 수동 audit 항목)
- SVPD geometry 결과를 TZVPD-geometry exact reproduction으로 표시할 때
- KS LUMO를 EA 또는 전극전위로 해석할 때
- equilibrium SMD/PCM fixed-geometry ΔSCF를 frozen-solvent solution vertical IP/EA로 부를 때
- gas, equilibrium-continuum, non-equilibrium PCM 값을 한 benchmark score에 섞을 때
- 선택한 thermal model의 frequency/RRHO 또는 qRRHO, conformer 처리와 reference correction 없이 Gibbs potential로 보고할 때
- parity default spin 하나만 계산한 charged/open-shell cluster
- SCF stability 미확인, 큰 spin contamination, diffuse electron leakage가 있는 경우
- cluster가 fragmentation/ring opening 되었는데 intact reactant potential로 처리할 때
- explicit first shell/counterion/cluster size가 수렴하지 않은 경우
- transition metal, 강한 multireference, bond-breaking diradical처럼 single-reference DFT가 부적절한 경우
- 실험 onset/SEI formation kinetics를 분자 평형전위 하나로 설명할 때
- 다른 solvent, salt concentration, temperature, reference electrode의 실험값을 같은 숫자로 비교할 때

## 7. 현재 validator의 한계

Legacy `scripts/validations/validate_redox_outputs.py`는 주로 schema-v1 JSON/hash/energy bookkeeping checker다. Canonical stage 5에는 `scripts/validations/validate_redox_outputs_v2.py`를 사용한다. V2 validator는 phase-conditional profile/checksum, GPU/backend/version, Hessian API와 허용된 backend-internal SMD CDS/D3 성분 증거, D4 및 project/full numerical Hessian 금지, frequency NPZ, qRRHO 설정 및 solution Gibbs/기준전극 식을 검사한다. 어느 validator의 PASS도 다음을 증명하지 않는다.

- global minimum 또는 충분한 conformer sampling
- 최저 spin state와 stable SCF solution
- 입력 reference-electrode 값 자체의 실험적 타당성(profile hash와 부호식 일관성만 검사)
- 논문 method accuracy
- `integrity.intact`와 `fragment_warnings`의 자동 release 판정

Stage 1–4 output 경로는 tag 기반이라 다른 method로 같은 tag를 재실행하면 과거 artifact가 바뀔 수 있다. Stage-5 state는 identity-addressed이지만 publication run 전에는 여전히 method-signature별 별도 project root 또는 immutable archive를 사용한다. Production entrypoint는 main `scripts/` 아래 파일이며 `scripts/validations/`에는 validator와 비교 도구만 둔다.

## 8. 테스트 실행

```bash
cd gpu4pyscf_redox_project
python scripts/validations/validate_benchmark_manifest.py
pytest -q tests/unit
# 실제 pilot을 먼저 실행한 뒤:
python scripts/validations/validate_redox_outputs_v2.py \
  --results-root validation_runs/composite_pcm_pilot/results_v2 \
  --tag <tag> --direction reduction
```

Test marker는 tracked `tests/conftest.py`에서 등록하므로 ignored/local
`pytest.ini`에 의존하지 않는다. 현재 `smoke/integration/gpu` 계산 test는 없으며,
따라서 이 marker 이름 자체는 아직 계산 유효성 증거가 아니다. 전체 unit suite의
portable 실행 명령은 위의 `pytest -q tests/unit`이다. 실제 GPU/PySCF pilot은
[README.md](README.md)의 실행 절차를 따라 별도로 검증한다.

Stage 4 SCF recovery의 unit test는 handler ordering, geometry/final-SP phase별 action
materialization, 두 lower-basis density projection/electron count, one-shot Newton
seed와 mandatory target cleanup, 그리고 `FORCE=0` v3 terminal-policy migration
state를 검사한다. OOM/preemption resource action이 active SCF remedy와 최신 checkpoint를
함께 보존하는 adapter regression도 포함한다. 그러나 이것은
GPU4PySCF density fitting + UKS + IEF-PCM 조합에서 `atom`/`huckel`/projection/Newton이
실제로 수렴한다는 증거가 아니다. Release pilot에서는 각 strategy를 강제로 한 번씩
실행하고 다음을 보존한다.

- inner canonical damping/shift/de-shift와 마지막 zero-shift cleanup attempt history
- geometry `SVP→SVPD`와 final-SP `TZVP→TZVPD` source log, projected electron count와
  production cleanup energy 및 phase routing
- Newton/CIAH seed energy가 최종 energy로 채택되지 않았다는 provenance
- 성공 result의 ordinary production DIIS final SPE 및 radical artifact
- current success skip, same-policy terminal no-op, old-policy terminal의 일회 pristine
  migration과 migration 전후 동일한 cumulative `budget_lineage_id`

Collector 회귀는 authenticated frequency-recovery Stage 4와 stale canonical Stage 4가
동시에 있을 때 selected radical JSON만 읽는지, Stage 3 실패가 nonblocking 상태로만
표시되는지, immutable Hessian artifact SHA를 검증한 뒤 frequency-recovery minimum/exact
status/used fields를 노출하는지, 그리고 conformer/minimum CSV에 stage status·전위·실패
원인이 보존되는지를 검사한다. 계산 실패 row가 있어도 JSON/두 CSV/optional PNG가
생성되는지, 기존 네 summary artifact만 `.result_history`로 이동하는지도 wrapper gate다.
같은 n의 retry-only raw method 차이는 허용하되 XC/basis/PCM physical mismatch는 minimum
계약을 invalid로 만들고, 서로 다른 n의 physical mismatch는 energy를 섞지 않은 채
comparability warning으로 CSV/PNG에 표시해야 한다. Raw method alias는 raw-uniform일
때만 값을 가지며 normalized identity를 unqualified alias에 넣어서는 안 된다. Stage 5의
thermal model, pressure/frequency scale, profile-bound qRRHO 및 Hessian policy/gate를 묶은
canonical thermal protocol도 같은 n에서는 hard gate, 서로 다른 n에서는 per-n
mapping/uniformity warning이어야 한다. Profile의 qRRHO-only 차이는 cross-n hard error로
오인하면 안 되지만 calibration, temperature/pressure, phase, equation/value 차이는 계속
거부해야 한다. Collector는 Stage 5 calibration에 반복 기록된 direction/reaction 정의,
산화·환원 부호, 전자 수, 기준전극 절대전위/profile ID/label/potential zero가 인증된 embedded
reference profile 및 top-level 값과 정확히 일치하는지도 aggregation 전에 fail-closed로
검사해야 한다. Malformed radical artifact는 해당
row의 `invalid_artifact`로 격리되어야 한다. `matplotlib` 자체의 부재만 nonfatal이며 깨진
설치나 예상하지 못한 renderer 예외는 nonzero여야 한다. Summary producer는 integer
`schema_version: 2`를 쓰고 renderer는 v2 필수 field를 출력 전에 검증해야 한다. Schema
field 부재만 legacy fallback이며 잘못된 type/unknown version은 fail-closed다. Retry coordinator 회귀는 FORCE=0 durable decision의 중첩 `FrozenDict`가
latest job/run summary 경계에서 재귀적으로 plain JSON으로 변환되고 임의 객체는 계속
fail-closed인지 검사한다.

Frequency v2 unit contract는 displacement-first handler ordering, 3회 shared ledger와
별도 exact 0/1 budget, Stage 1/4 routing, authenticated endpoint/dependency chain,
production-SCF-before-Hessian gate, immutable artifact와 optimizer consumption proof,
attempt-identity token의 경로 분리, pre-Hessian seed freeze, 첫 optimizer geometry SHA,
좌표차(`<=1e-8 Å`)/energy 차(`<=1e-7 Eh`) root-consistency와 gradient-before-gate 금지,
frequency seed/checkpoint 상호배타성, Stage 5 positive-frequency gate, proof tamper
rejection 및 one-shot exact failure를 검사한다. Hessian capability v3 contract는
`conv_tol_cpscf=1e-8`, `max_cycle=100`, `level_shift=0`의 runtime pin/retention/provenance와
validator rejection을 검사한다. Legacy displacement-only 3/3 session migration,
charged-running plan resume와 pointer-first crash reconcile도 `FORCE=0` 내구성 gate다.
이 test들은 실제 PCM/D3
Hessian이 GPU4PySCF에서 계산되고 geomeTRIC 수렴성을 개선한다는 numerical integration
증거를 대신하지 않는다.

현재 unit test는 다음을 고정한다.

- 요청한 XC/basis 밖의 active set 금지
- monomer case 0, primary set 11, 총 pair/cluster 31
- CSV 41 normalized row/31 unique case와 manifest reference 값의 일치
- LiEC3PF6 실행 state `(Q,2S)=(0,0)→(−1,1)`
- method/solvent compatibility matrix와 PCM 6건 부족 상태
- SMD descriptor·PCM details의 signature 포함, software distribution/version 및 CPU/GPU backend의 별도 log/result provenance와 cross-stage hard gate
- downstream solvent mismatch hard failure
- calculation log의 effective-method JSON block
- EA/IP 부호와 resume/state invalidation
- standard-state/ensemble helper의 정의
- Stage 4 SCF recovery ordering/phase materialization, 두 projected density validation,
  Newton-seed cleanup 및 bounded FORCE=0 v3 recovery-policy migration
- frequency displacement-first ordering, exact budget intersection, Stage 1/4 exact-initial-
  Hessian transport/proof, Stage 5 failure input-chain provenance 및 FORCE=0 v2 session
  resume/migration safety

## Schema-v2 hard gates

Run `scripts/validations/validate_redox_outputs_v2.py` for each tag/direction.
It rejects wrong schema/stage/direction paths, inconsistent reaction-energy
sign aliases, missing frequency/rotational provenance, mixed phase assembly,
any separate solvation addition, and an electrode potential written without
solution-phase calibration. Gas is accepted only as a no-solvent reaction-ΔG
artifact with null electrode potential and calibration.

Computational hard gates occur before the final JSON is written: exact
stage-1/stage-4 thermal-Hamiltonian agreement, exact stage-2/stage-4 high-level
method agreement, converged center SCFs, a user-selected center
gradient threshold, Hessian antisymmetry threshold, expected 3N-6 or 3N-5 mode
count, and the documented imaginary-mode triage. Project-level/full numerical
Hessians, fallback and CPU/semi-analytical Hessians are blocked. The audited
GPU4PySCF path may include only explicitly recorded SMD CDS and D3 internal
finite-difference components under
`bench_mf_hessian_internal_component_fd_v3`; D4 fails closed. Policy v3 also
requires and validates the recorded runtime CPSCF controls
`conv_tol_cpscf=1e-8`, `max_cycle=100`, and `level_shift=0` on the authenticated
SCF/Hessian ownership chain. The validator also
recomputes state-specific qRRHO inertia and the direction-dependent
reference-electrode sign equation from the checksum-linked mandatory profile.

The frequency-recovery initial Hessian does not weaken these gates. It is
computed only after a converged production SCF at an authenticated nonzero
Stage-1/4 seed, uses the same audited backend-component policy, and must be
proven to have been consumed by geomeTRIC. Its immutable path is also bound to
the calculation-attempt token. Before the first optimizer gradient, exact
geometry-SHA equality and a maximum absolute Cartesian difference of
`<=1e-8 Å` from the pre-Hessian frozen seed are both required. Reproduction of
the Hessian SCF energy within `1e-7 Eh` is the other hard gate. Stage 5 then
computes a separate same-phase Hessian and reapplies the
positive-frequency gate. This is distinct
from the currently blocked alternate/transient-backend recipes of
`HessianCapabilityHandler`.

아직 실제 계산이 필요한 테스트는 fixed-geometry CPU smoke, 1-case GPU stage integration, Hessian/frequency cross-code fixture, SCF stability loop, multiplicity scan, conformer search/dedup 및 paper benchmark runner다. qRRHO 식과 reference-electrode 부호식에는 unit fixture가 있지만 실제 GPU artifact에 대한 integration 검증은 아직 필요하다.
