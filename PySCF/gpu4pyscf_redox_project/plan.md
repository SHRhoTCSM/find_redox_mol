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

1. reference state를 선택한 PCM/SMD phase에서 최적화한다.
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
- Stage 4 final `mf_sp`에서 standard Löwdin primary 및 meta-Löwdin cross-check
- fragment별 spin/SOMO population, SOMO cube, spin-density cube, SVG/PyMOL artifact
- metadata의 `electronic_state_policy`에 따른 allowed/forbidden radical fragment gate

### retry engine

- attempt당 correction 하나, append-only generation/attempt/correction provenance
- `FORCE=0` strict resume와 `FORCE=1` pristine generation 의미 분리
- input path/SHA, method, phase, charge/spin 및 upstream identity가 바뀐 stale result 차단
- Input/provenance, artifact corruption, SCF, electronic state, geometry max-step,
  geometry stagnation, coordinate, Hessian capability, frequency flattening, PCM,
  OOM 및 walltime/preemption handler
- SCF-converged safe geometry checkpoint에서 bounded continuation
- imaginary mode의 양·음 방향 displacement 후 해당 state upstream reoptimization
- handler/action/global correction budget과 frequency-tree shared budget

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
3. 의도적으로 SCF max-cycle, geometry max-step 및 imaginary mode를 유발한 recovery
4. `FORCE=0` 재실행 시 current success skip 및 failed checkpoint resume
5. `FORCE=1` 재실행 시 pristine generation과 새 lineage 확인
6. 두 conformer를 동시에 실행해 lock/GPU admission/collector 검증
7. reduction과 oxidation을 함께 실행해 공통 reference minimum 변경 시 stale-direction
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
- requested radical analysis와 electronic-state policy가 통과함
- RRHO/qRRHO, T/P, solvent와 reference profile이 동일 contract임
- collector가 missing/stale/partial case를 성공으로 승격하지 않음
- 논문 비교가 구조·method·solvent·reference 가용성에 맞는 수준으로 표시됨

실패율 감소는 중요한 목표지만, 실패를 성공처럼 표시하는 것은 완료 조건이 아니다.
