# Direct-solvation 구현 상태와 다음 작업

최종 갱신: 2026-08-20

이 문서는 현재 branch에서 **이미 구현된 것**, GPU 환경에서 **아직 검증해야 하는
것**, 그리고 이 branch의 **범위 밖인 것**을 구분한다. 과거의 구현 순서나 완료된
phase를 현재 계획처럼 유지하지 않는다.

## 1. 현재 production 기준

Canonical coordinator는 `scripts/run_direct_solvation_pipeline.py`다. 임의 cluster의
manifest와 metadata를 받아 schema-v2 Stage 1–5를 실행하고 typed retry engine을
적용한다. `run_liec_n_pcm.sh`는 Li+(EC)n 입력 12개를 준비한 뒤 같은 coordinator를
호출하는 compatibility wrapper다.

현재 typed-retry coordinator의 계산 정의는 PCM(기본 IEF-PCM) direct
implicit-solution이다.

1. reference state를 선택한 PCM phase에서 최적화한다.
2. reference final energy와 frontier orbital을 계산한다.
3. 요청 시 fixed-geometry equilibrium-solvation ΔSCF를 진단용으로 계산한다.
4. reduction/oxidation target state를 같은 phase에서 독립 최적화한다.
5. 두 state의 같은-phase Hessian과 RRHO/qRRHO로 reaction Gibbs energy를 만들고,
   model-matched reference profile이 있을 때 기준전극 전위로 변환한다.

개별 schema-v2 stage와 순차 v2 driver에는 gas/SMD capability가 있지만 generic
typed-retry coordinator는 현재 PCM protocol만 구성한다. Gas terminal은 순차 v2
driver에서 solvent object 없이 reaction ΔG 진단만 보고한다. Gas/continuum solvation
pair와 reference calibration을 조립하는 Born–Haber-style potential은 현재 구현이 아니다.

## 2. 구현 완료

### 조성 독립 실행 계약

- `direct-solution-manifest-v1`의 `case_id`, `conformer_id`, `tag`, directions 및
  metadata path 검증
- whole-cluster reference/reduction/oxidation charge와 `2S` 검증
- 모든 atom을 정확히 한 fragment가 소유하는 atom-ownership gate
- EC/Li 같은 이름이나 fragment 순서에서 formal charge, spin 또는 radical 후보를
  추론하지 않는 generic metadata 처리
- reduction, oxidation 또는 양방향 실행과 conformer별 독립 job directory

### 계산·전자상태 gate

- 모든 geometry point에서 SCF가 수렴한 후에만 gradient 평가
- shifted/damped retry 뒤 target Hamiltonian의 zero-shift cleanup SCF 강제
- Stage 4 canonical damping/level-shift/de-shift ladder가 실패하면 outer handler가
  fresh `atom` → fresh `huckel` → phase-matched lower-basis density projection을 서로
  다른 attempt로 순차 선택하고 마지막에 bounded Newton/CIAH density seed를 한 번 시도
- `stage4-scf-recovery-v3`의 structured phase routing: geometry failure는
  `def2-SVP`→`def2-SVPD`, final-SP failure는 `def2-TZVP`→`def2-TZVPD` density를
  사용하고 legacy/unstructured failure만 `both`에 적용
- fresh guess 기본은 `atom`→`huckel`; `vsap`은 GPU4PySCF UKS alias capability가
  확인된 경우에만 opt-in이고 plain `sap`은 사용하지 않음
- lower-basis/Newton 결과는 density seed로만 사용하고 ordinary production DIIS의
  zero-shift cleanup을 통과한 energy/gradient만 채택
- Stage 4 final `mf_sp`에서 standard Löwdin primary 및 meta-Löwdin cross-check
- fragment별 spin/SOMO population, SOMO cube, spin-density cube, SVG/PyMOL artifact
- metadata의 `electronic_state_policy`에 따른 allowed/forbidden radical fragment gate

### retry engine

- attempt당 correction 하나, append-only generation/attempt/correction provenance
- `FORCE=0` strict resume와 `FORCE=1` pristine generation 의미 분리
- `FORCE=0`에서 current success는 유지하고 같은-policy terminal은 no-op으로 두되,
  old-policy Stage 4 terminal은 새 SCF recovery policy로 한 번 pristine migration한다.
  linked frequency session은 이미 charge된 cycle과 ordered endpoint lineage를 보존해 재개
- input path/SHA, method, phase, charge/spin 및 upstream identity가 바뀐 stale result 차단
- Input/provenance, artifact corruption, SCF, electronic state, geometry max-step,
  geometry stagnation, coordinate, Hessian capability, frequency flattening, PCM,
  OOM 및 walltime/preemption handler
- SCF-converged safe geometry checkpoint에서 bounded continuation
- LIBE frequency-flattening처럼 실패한 Stage 5 center의 exact Hessian을 같은 center에서
  시작하는 affected-state Stage 1 또는 Stage 4 optimizer에 직접 전달하고, 최적화 뒤
  독립 Stage 5를 다시 실행하는 linked `OPT→FREQ` cycle
  ([DOI 10.1038/s41597-021-00986-9](https://doi.org/10.1038/s41597-021-00986-9))
- coordinator policy identity
  `frequency-recovery-v3-libe-linked-exact-hessian-cycles`
- linked cycle은 기본·최대 10회이고, `0`은 비활성화한다. `±0.10 Å` mode displacement는
  diagnostic evidence로 남을 수 있지만 기본 recovery branch에는 사용하지 않음
- source Stage 5 diagnostic JSON/NPZ의 path/SHA, center geometry, method/state,
  parent/upstream 및 ordered prior-cycle identity를 인증하고, finite exact Hessian tensor를
  재계산·치환하지 않은 채 geomeTRIC에 실제 주입하는 consumption proof
- 각 cycle 뒤 독립 Stage 5에서 모든 projected frequency가 `>0 cm^-1`일 때만 성공한다.
  LIBE의 작은 imaginary-frequency 허용치는 채택하지 않음
- Hessian capability v3의 authenticated owner와 CPSCF runtime pin
  (`conv_tol_cpscf=1e-8`, `max_cycle=100`, `level_shift=0`) 검증·기록
- linked artifact path의 calculation-attempt/cycle identity 분리와 immutable
  no-overwrite, source-center freeze, 첫 optimizer geometry SHA equality,
  좌표 최대차 `<=1e-8 Å` 및 `<=1e-7 Eh` Hessian-root energy continuity를 통과하기 전
  gradient 금지
- linked exact-Hessian source와 geometry checkpoint 혼합 금지; checkpoint-required
  geometry correction은 인증된 현재 Stage 5 diagnostic 없이 과거 Hessian을 재사용하지
  않고 fail closed
- cycle index, authenticated endpoint, branch root, parent snapshot path/SHA, optimizer
  flag와 center-seed policy를 child launch 전에 durable precharge하고,
  handler/action/global budget과 교차해도 hard cap 10 유지
- `FORCE=0` charged-running cycle의 무재충전 동일-plan resume와
  session/pointer/pending-intent 재인증, cycle-10 terminal failure 비반복;
  `FORCE=1`은 session supersede
- non-success v2 displacement session은 linked ledger로 해석하지 않고 v3로 supersede
- reference minimum 뒤 target nonminimum인 sequential case의 content-addressed
  reference-only JSON/NPZ/profile proof와 모든 direction pending publication
- pending reference는 전체 success가 아니며 다음 `FORCE=0`에서 selected Stage 1/2와
  canonical Stage 4/5로 독립적인 target-state 최대 10-cycle session을 시작; deterministic in-flight
  branch resume와 `FORCE=1` supersede로 중단 lineage의 재과금·부활 방지
- whole-reference success도 source full 1/2/4/5와 peer selected 1/2 + canonical 4/5
  pending payload를 하나의 durable job-wide intent로 게시해 방향별 mixed reference 방지

### 병렬 실행·결과 수집

- `MAX_PARALLEL`/`--max-parallel` 동시 job 제한
- 선택적 `GPU_UTILIZATION_THRESHOLD` admission gate
- job-level advisory lock으로 두 coordinator의 canonical output 동시 쓰기 차단
- authenticated `active_paths.<direction>.json` pointer
- 조성 독립 `collect_direct_solvation_results.py`
- Li+(EC)n benchmark/radical 열을 추가하는 compatibility collector
- conformer별 reference와 target 성공 minimum의 독립 선택

세부 구현 계약은 [direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)가
authoritative하다.

## 3. 현재 검증 상태와 바로 할 일

### A. 정적/unit gate

다음은 모든 변경 후 항상 통과해야 한다.

```bash
pytest -q
python scripts/validations/validate_benchmark_manifest.py
```

Unit test는 handler 선택, retry state, FORCE semantics, hash/provenance, collector,
Stage 4 radical artifact 및 Stage 5 열화학 계약을 검증한다. 실제 GPU numerical 결과를
대신하지 않는다.

### B. GPU integration fixture

아직 release evidence로 남겨야 할 우선순위다.

1. 작은 cluster 한 개로 Stage 1→2→4, radical artifact까지 smoke test
2. 같은 case의 Stage 5 Hessian과 RRHO/qRRHO artifact 검증
3. geometry evaluation과 final SP에서 각각 Stage 4 SCF 실패를 유발해 `atom`,
   `huckel`, 두 phase별 lower-basis projection의 실제 GPU4PySCF/DF/UKS/IEF-PCM
   호환성과 마지막 production DIIS cleanup을 순서대로 확인. Newton/CIAH도 concrete
   GPU molecular override는 존재하지만 density fitting + UKS + IEF-PCM 조합을 별도
   smoke에서 확인
4. 의도적으로 geometry max-step 및 imaginary mode를 유발한 recovery
5. imaginary-mode fixture에서 실패한 Stage 5 center exact Hessian이 같은-center Stage 1
   또는 Stage 4 initial Hessian으로 전달되고, 최대 10회의 linked cycle과 최종 Stage 5
   strict positive gate를 통과하는지 확인. Reference는 1→2→4→5, target은 4→5 routing을
   각각 검증. cycle별 immutable JSON/NPZ, ordered endpoint ledger, tensor shape/finite,
   첫 optimizer SHA/좌표차/energy root-consistency도 실제 GPU 결과에서 확인
6. `FORCE=0` 재실행 시 current success skip, unfinished/durable correction resume,
   same-policy terminal no-op과 old-policy Stage 4 terminal의 일회 migration을 확인
7. linked cycle 중단/재개, precharged cycle 무재과금, session/pointer/pending-intent reconcile,
   tampered JSON/NPZ/endpoint proof의 fail-closed 처리와 cycle-10 failure 비반복 확인
8. `FORCE=1` 재실행 시 pristine generation과 새 lineage 확인
9. 두 conformer를 동시에 실행해 lock/GPU admission/collector 검증
10. reduction과 oxidation을 함께 실행해 공통 reference minimum 변경 시 stale-direction
   invalidation 확인

각 fixture는 input XYZ/metadata hash, command, environment/software version, stage JSON,
retry-state 및 collector summary를 함께 보존해야 한다.

### C. 과학적 sensitivity

1. 각 composition에 대해 3개보다 많은 독립 seed가 필요한지 수렴률과 energy spread로
   평가
2. RRHO와 qRRHO 및 qRRHO `nu_ref` sensitivity를 별도 결과로 비교
3. PCM variant, dielectric, cavity/Lebedev 및 basis sensitivity를 method-matched lane에서
   분리
4. standard/meta-Löwdin과 cube가 불일치한 case에만 stability/state-following 심화 검사
5. exact source Cartesian과 cavity가 있는 benchmark를 확보한 뒤에만 tight numerical
   paper-reproduction gate 활성화

## 4. 아직 구현하지 않은 기능

다음 항목은 문서상 제안이거나 향후 workflow이며 현재 결과에 있다고 가정하면 안 된다.

- non-equilibrium/frozen-polarization PCM vertical EA/IP
- generic typed-retry coordinator의 SMD/gas protocol adapter
- global conformer search와 Boltzmann conformer ensemble
- gas optimization/frequency + same-geometry gas/continuum SP를 조립한 full
  Born–Haber-style solution potential
- reference couple 자체를 같은 thermodynamic cycle로 계산하는 자동 calibration
- paper-exact cavity/radii 복원 또는 Gaussian/ORCA optimizer-identical reproduction
- backend가 제공하지 않는 계산을 흉내 내는 numerical Hessian fallback
- automatic stability/MOM/state-following으로 electronic root를 증명하는 workflow

Frequency recovery의 linked exact-initial-Hessian bridge는 위 미구현 stability/root search나
일반 geometry-stagnation Hessian rebuild가 아니다. 또한 Stage 5 Hessian backend를
alternate/transient implementation으로 바꾸는 `HessianCapabilityHandler` recipe는 현재
blocked다. Bridge는 인증된 현재 Stage 5 diagnostic JSON/NPZ에서만 현재 허용된
same-method backend의 exact tensor를 가져오며, 기본 `±` displacement는 수행하지 않는다.

Stage 4 SCF recovery 모듈은 구현됐지만 실제 GPU4PySCF/DF/UKS/IEF-PCM 조합에서 위
integration fixture가 아직 release evidence로 남아야 한다. 따라서 "모든 cluster의
SCF 수렴 보장"으로 표현하지 않는다. 이 ladder가 수렴해도 원하는 SOMO/root와
SCF stability는 별도 판정이다. Newton/CIAH까지 포함해 실제 GPU backend 조합의
호환성과 수렴률은 smoke 전에 보장하지 않는다.

특히 Stage 3의 fixed-geometry 값은 두 charge를 각각 equilibrium continuum에서
재수렴한 screening ΔSCF다. 이는 느린 solvent polarization을 initial state에 고정한
physical vertical solution EA/IP가 아니다.

## 5. 향후 Born–Haber workflow의 별도 계약

Full thermodynamic cycle을 추가한다면 현재 direct Stage 5 artifact를 암묵적으로 섞지
않고 별도 workflow/namespace에서 구현한다. 각 state/conformer `i`에는 같은 gas
geometry와 같은 high-level electronic method를 사용해 다음 성분을 저장해야 한다.

\[
\Delta G_{\mathrm{solv},i}=
E_{\mathrm{high}}^{\mathrm{continuum}}(R_i^{\mathrm{gas}})
-E_{\mathrm{high}}^{\mathrm{gas}}(R_i^{\mathrm{gas}})
\]

\[
G_i^{\circ,\mathrm{sol}}=
E_{\mathrm{high}}^{\mathrm{gas}}
+\delta G_{\mathrm{thermal},i}^{\mathrm{gas}}
+\Delta G_{\mathrm{solv},i}
+\delta G_i^{\circ,\mathrm{standard\ state}}
\]

필수 gate는 다음과 같다.

- gas optimization/frequency와 gas high-level SP의 state/geometry provenance 일치
- gas/continuum solvation pair의 geometry/electronic signature 일치
- direct-solution energy와 solvation correction의 이중 계상 금지
- 모든 retained conformer의 state별 ensemble 및 제외 이유
- reference couple/scale/solvent/electrolyte/T/부호식의 machine-readable calibration
- component artifact ID, 계수와 단위로 재조립 가능한 cycle result

이 항목은 현재 branch 완료 조건이 아니다. 필요하면 별도 branch에서 dataset과 reference
calibration부터 설계한다.

## 6. release 판정

현재 direct-solvation workflow를 release-ready라고 부르려면 다음을 모두 만족해야 한다.

- full unit suite 통과
- GPU integration fixture의 Stage 1–5 및 retry recovery 통과
- 모든 canonical result가 authenticated pointer와 checksum으로 current임
- 성공 state의 모든 projected vibrational frequency가 양수임
- frequency-recovery success의 active pointer와 모든 linked exact-Hessian
  JSON/NPZ/ordered cycle proof가 hash로 인증되고, `minimum_validated`를 selected
  state/geometry의 harmonic local minimum으로만 해석함
- requested radical analysis와 electronic-state policy가 통과함
- RRHO/qRRHO, T/P, solvent와 reference profile이 동일 contract임
- collector가 missing/stale/partial case를 성공으로 승격하지 않음
- 논문 비교가 구조·method·solvent·reference 가용성에 맞는 수준으로 표시됨

실패율 감소는 중요한 목표지만, 실패를 성공처럼 표시하는 것은 완료 조건이 아니다.
