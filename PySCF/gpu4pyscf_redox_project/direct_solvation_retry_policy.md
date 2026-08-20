# Direct-solution retry policy

이 문서는 `direct_solvation_retry_policy` branch의 조성 독립적 direct implicit-
solution workflow를 정의한다. 목표는 실패를 무조건 숨기는 것이 아니라, MISPR/
Custodian과 같은 방식으로 **실패를 typed event로 판정하고, 검증된 correction을 한
번에 하나만 적용하며, 모든 시도와 교정을 immutable provenance로 남기는 것**이다.

참고한 공개 설계는 다음과 같다.

- [MISPR](https://doi.org/10.1038/s41598-022-20009-w): FireWorks로 작업을 관리하고 Custodian handler로 실패를 진단·교정·재제출
  하는 구조 및 SCF/optimization/coordinate error recipe
- [Custodian](https://materialsproject.github.io/custodian/): ordered `Job`/`ErrorHandler`, correction history, global/per-error budget,
  unrecognized failure의 fail-closed 처리
- [Blau–Spotte-Smith–Persson](https://doi.org/10.1021/acs.jctc.0c00850): complex molecule DFT에서 on-the-fly error correction,
  geometry/SCF/coordinate-system fallback을 단계적으로 적용하는 원칙

MISPR의 Gaussian input mutation 코드를 그대로 복사하지 않았다. 이 프로젝트는
PySCF/GPU4PySCF의 in-process SCF object, PCM backend, geomeTRIC callback, schema-v2
artifact hash를 다루므로 handler의 **control structure**를 재사용하고 correction
adapter는 PySCF용으로 구현했다.

## 실행 entry point

일반 cluster (현재 composition-independent **PCM** adapter):

```bash
python scripts/run_direct_solvation_pipeline.py \
  --manifest inputs/direct_solution_manifest.json \
  --project-root runs/direct_solution \
  --pcm-eps 33.6 \
  --reference-profile-json profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json \
  --force 0 \
  --max-parallel 1
```

Li+(EC)n compatibility lane:

```bash
RETRY_ENGINE=handler FORCE=0 bash run_liec_n_pcm.sh runs/liec_n_pcm
```

`RETRY_ENGINE=legacy`는 이전 shell retry를 A/B 비교용으로 보존한다. 새 계산의
기본값은 `handler`이다.

Retry core 자체는 backend-neutral이지만 현재
`scripts/run_direct_solvation_pipeline.py`의 `_solvent_args()`는 stage마다
`--solvent-model pcm`을 전달한다. 따라서 임의 조성에는 재사용할 수 있어도 이
entrypoint로 SMD/gas를 선택할 수는 없다. Schema-v2 `gas|smd|pcm` phase 진단은
별도 `scripts/run_redox_pipeline_v2.py`에 있고, Born–Haber-style gas/continuum full
cycle은 이 branch에 구현되어 있지 않다.

## 조성 독립 metadata

workflow manifest는 molecule 이름이나 `n`을 계산 의미로 사용하지 않는다.
`case_id`는 같은 조성/chemical case의 conformer를 묶고, `conformer_id`는 seed를
구분한다. 각 metadata는 whole-cluster charge/spin과 atom ownership을 명시한다.

```json
{
  "schema_version": "direct-solution-manifest-v1",
  "workflow_id": "mixed_carbonate_screen",
  "directions": ["reduction", "oxidation"],
  "jobs": [
    {
      "case_id": "LiPF6_VEC_DMC",
      "conformer_id": "conf01",
      "tag": "LiPF6_VEC_DMC_conf01",
      "metadata_json": "./LiPF6_VEC_DMC_conf01.json"
    }
  ]
}
```

```json
{
  "schema_version": "direct-solution-cluster-v1",
  "tag": "LiPF6_VEC_DMC_conf01",
  "xyz_path": "./LiPF6_VEC_DMC_conf01.xyz",
  "reference_charge": 0,
  "reference_spin": 0,
  "reduction": {"charge": -1, "spin": 1},
  "oxidation": {"charge": 1, "spin": 1},
  "fragments": [
    {"fragment_id": "li1", "name": "Li", "atom_indices": [0]},
    {"fragment_id": "pf6_1", "name": "PF6", "atom_indices": [1, 2, 3, 4, 5, 6, 7]},
    {"fragment_id": "vec1", "name": "VEC", "atom_indices": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]},
    {"fragment_id": "dmc1", "name": "DMC", "atom_indices": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]}
  ],
  "electronic_state_policy": {
    "reduction": {
      "allowed_classifications": ["localized"],
      "allowed_dominant_fragment_ids": ["vec1", "dmc1"],
      "forbidden_dominant_fragment_ids": ["li1"],
      "electronic_guesses": ["minao", "atom", "huckel"]
    }
  }
}
```

위 atom index는 예시일 뿐이며 실제 XYZ의 모든 atom을 정확히 한 fragment가
소유해야 한다. preflight가 다음을 계산 전에 hard-fail한다.

- unsafe/duplicate `case_id`, `conformer_id`, `tag`
- 존재하지 않거나 malformed인 XYZ
- whole-cluster reference/reduction/oxidation charge·spin 누락
- one-electron charge delta가 아닌 state
- 중복 fragment ID, atom overlap, atom ownership 누락
- 존재하지 않는 radical fragment ID 또는 Stage 4가 지원하지 않는 electronic guess

fragment 이름으로 formal charge 또는 spin을 추론하지 않는다. Li+와 중성 solvent만
있으면 보통 reference `+1`; PF6-가 추가되면 보통 reference `0`이지만, 값은 반드시
사용자가 metadata에 기록한다.

GPU 계산을 제출하기 전에 login node에서 전체 manifest를 정규화·검증할 수 있다.
Coordinator와 Stage process는 동일한 Python executable/environment를 사용해야 한다.
그래야 software-version snapshot과 `FORCE=0` current-result 판정이 실제 계산 환경과
일치한다. 다른 `--python`을 섞으면 runner가 계산 전에 fail-closed한다.

```bash
python scripts/direct_solvation_metadata.py inputs/direct_solution_manifest.json \
  --output-json runs/direct_solution/validated_manifest.json
```

## execution DAG

```mermaid
flowchart TD
  M["validated manifest + metadata + XYZ"] --> S1["Stage 1: reference PCM optimization"]
  S1 --> S2["Stage 2: reference final energy/frontier"]
  S2 --> S3["Stage 3: optional equilibrium-PCM fixed geometry diagnostic"]
  S2 --> S4["Stage 4: target PCM optimization/final energy"]
  S4 --> R["in-process Loewdin/meta-Loewdin, SOMO, spin-density cubes"]
  S2 --> S5["Stage 5: reference/target PCM Hessian and thermochemistry"]
  S4 --> S5
  S5 --> F{"all projected frequencies > 0?"}
  F -->|yes| C["generic collector"]
  F -->|no, tree budget remains| D["authenticated +/-0.10 A mode seeds"]
  D --> U["state-specific upstream reoptimization"]
  U --> S5
  F -->|no, tree exhausted| H["one same-method exact initial Hessian optimization"]
  H --> S5
```

Stage 1–5가 chemistry를 계산하고, retry engine은 stage command를 실행·관찰·교정할
뿐 energy를 수정하지 않는다. Stage 4 radical artifact는 **최종 수렴한 동일 `mf_sp`
object**에서 저장하므로 replay SCF root ambiguity가 없다.
Stage 3은 기본값이 off인 nonblocking diagnostic이며 필수 thermochemistry chain은
Stage 1→2→4→5다.

## retry record model

각 `case/stage/state`는 별도 retry lineage를 갖는다.

```text
jobs/<tag>/retry_engine/<stage>/<state>/
  generations/generation-NNN/
    generation.json                  # pristine input identity
    attempts/attempt-NNN/
      attempt.json                   # immutable planned attempt
      applied_action_plan.json       # immutable command/env/input correction plan
      stage.log
      completion.json                # atomic terminal record
    corrections/correction-NNN.json  # event + one action + outcome
```

`attempt.json`에는 run/case/stage/state/generation/attempt identity, input path/SHA,
parent attempt, correction action을 기록한다. correction은 result를 덮어쓰지 않고
append-only이다. state-store lock은 각 atomic record 갱신을 보호하고, 별도의
process-lifetime job lock(`jobs/<tag>/pipeline/direct_solvation_runner.lock`)이 같은
job을 두 coordinator가 동시에 실행하여 canonical artifact를 덮어쓰는 것을
fail-fast로 차단한다. lock file의 내용은 owner 진단 정보이고, 실제 배제는 OS
advisory lock으로 수행한다.

교정을 선택하면 다음 subprocess를 시작하기 전에 exact command arguments, environment,
restart artifact path/SHA 및 exclusive-GPU 여부를 `applied_action_plan.json`에 먼저
원자적으로 저장한다. 따라서 coordinator가 correction 기록 직후 죽어도 `FORCE=0`은
예산을 다시 소비하거나 다른 recipe를 추측하지 않고 동일 plan만 재생한다. 이미
`blocked`/`exhausted`로 끝난 lineage는 새 invocation마다 무료 continuation을 받지 않는다.

### FORCE semantics

- `FORCE=0`: exact input artifact path/SHA와 protocol identity가 같은 retry state를
  읽는다. 같은 invocation의 새 handler decision, coordinator가 중단되기 전에 durable하게
  계상·저장한 correction plan의 exact replay, 또는 unfinished-attempt reconciliation만
  진행하며 terminal failure에 새 attempt를 무료로 추가하지 않는다. current success는
  strict stage validator가 path/SHA,
  method, PCM, charge/spin, geometry 및 SCF-gradient gate까지 확인한 경우에만 skip한다.
  같은 recovery policy로 이미 `blocked`/`exhausted`/`not_applicable`인 terminal
  completion은 다음 invocation에서도 no-op이다. 예외적으로 Stage 4 adapter의
  `recovery_policy_identity`가 과거 terminal completion과 달라진 경우에는 새로 구현된
  수치 recovery를 적용하기 위해 **한 번만** pristine migration generation을 만든다.
  이 migration은 `continue_budget_lineage=true`로 이전 generation의 누적
  correction history/budget을 이어받으며, 완료 기록에 새 policy identity를 남기므로
  같은 policy로 다시 무료 migration하지 않는다.
- `FORCE=1`: invocation마다 새 pristine generation을 만든다. attempt 0은 과거
  checkpoint를 사용하지 않는다. 같은 invocation 안에서 발생한 correction은 새
  generation의 verified checkpoint를 사용할 수 있다.
- input hash/protocol identity가 바뀌면 `FORCE=0`도 과거 checkpoint를 재사용하지
  않고 provenance-linked pristine generation을 새로 만든다.
- 성공 completion이 있지만 canonical result가 없거나 corrupt/stale이면 새 pristine
  recovery generation을 만든다.

Recovery adapter revision은 scientific/current-result identity와 geometry checkpoint의
물리 identity에 넣지 않는다. 따라서 current success는 SCF recovery code가 갱신되어도
그 이유만으로 재계산하지 않으며, 일반 stage retry에서는 old-policy terminal Stage 4만
위의 bounded migration 대상이 된다. Migration attempt는 Stage 2가 가리키는 canonical
target 시작 geometry에서 pristine하게 시작하고, 과거 generation의 optimizer
Hessian/trust/density를 몰래 복원하지 않는다. Frequency session의 별도 v2 migration은
아래 규칙을 따른다.

인증된 canonical current success와 과거 failed retry lineage가 공존하면 QC
subprocess를 다시 실행하지 않는다. 대신 current result를 새 immutable success
completion에 바인딩하여 collector가 stale failure를 최신 상태로 오인하지 않게 한다.

Frequency recovery는 일반 stage retry lineage와 별도의 durable session을 둔다.
`frequency-recovery-v2-displacement-tree-then-exact-initial-hessian`에서 `FORCE=0`은
다음 규칙을 적용한다.

- current active pointer의 Stage 1/2/4/5 path/SHA가 인증되고, exact-Hessian success인
  경우에는 추가로 그 proof까지 인증되면 선택된 branch를 재실행하지 않는다.
- 이전 displacement-only v1 session이 effective tree budget을 이미 전부 사용했고
  authenticated terminal endpoint가 있으면, 사용량(기본 3/3)을 그대로 보존한 채
  exact-Hessian budget만 한 번 노출하는 v2 migration을 수행한다. 과거 FrozenDict
  직렬화 오류로 `status=running`에 남은 session도 이 전체 chain을 증명할 때만
  복구하며 다른 recovery tree를 glob해 추측하지 않는다.
- exact attempt가 이미 charge되고 `running`이면 저장된 endpoint, branch root,
  parent snapshot과 SHA가 모두 같은 durable plan만 재개한다. Active pointer가 먼저
  원자적으로 기록되고 session success 갱신 전에 coordinator가 중단된 경우에는 그
  authenticated pointer로 session을 success로 reconcile한다.
- exact attempt가 terminal `failed`이면 같은 session에서 다시 charge하거나 실행하지
  않는다. Budget 또는 authenticated endpoint가 없으면 fail closed한다.

geometry continuation은 최근 SCF-converged/gradient-evaluated trajectory에서 safe
frame을 선택한다. 마지막 trial frame을 무조건 쓰지 않는다. 좌표만 이어받으며 BFGS
Hessian, trust history, SCF density는 복원하지 않는다.
최근 window의 마지막/처음 gradient RMS 비가 `>=1.20`이면 energy가 감소했더라도
stationarity 방향의 progress로 보지 않고 `oscillating`으로 분류해 reduced-trust
continuation을 선택한다. Energy 감소만으로 발산하는 gradient를 정상 진행으로
오판하지 않기 위한 규칙이다.

## handler priority and correction recipes

handler는 evidence를 읽어 typed `FailureEvent`를 만들고, engine은 우선순위가 가장
높은 event에 대해 실행 가능한 correction 하나만 선택한다. prerequisite나 budget이
없으면 fail closed한다. `max_total_corrections`는 하나의 retry state lineage 기준이며
job 전체의 모든 독립 state를 합친 수가 아니다. Frequency flattening의 재귀 +/-
branch는 별도의 shared tree ledger를 사용하여 handler/action/global limit 중 가장
작은 값 이상으로 displacement correction을 만들지 않는다. Exact-initial-Hessian
phase는 이 ledger가 완전히 소진된 뒤에만 별도의 0/1 budget으로 열리지만, 사용 가능한
handler/action/global 잔여량도 함께 차감하므로 무료 correction이 아니다.

| Handler | 검출 | 단계별 correction |
|---|---|---|
| `InputAndProvenanceHandler` | stage/case/hash/upstream/profile mismatch | trusted input 재해석 → pristine generation |
| `ArtifactCorruptionHandler` | missing/truncated/parse/checksum 오류 | quarantine 후 verified parent에서 재생성 → pristine generation |
| `OOMHandler` | CUDA/host OOM, allocator, OOM kill | GPU 독점 재예약 → backend memory batching(지원 시) |
| `WalltimePreemptionHandler` | scheduler timeout/preemption/SIGTERM | verified checkpoint 재개 → 더 긴 walltime 요청 |
| `PCMBackendHandler` | solvent response/PCM solver/backend 오류 | fresh PCM object 재생성 → PCM numerical stabilization |
| `HessianCapabilityHandler` | Stage 5의 unsupported/incomplete Hessian component | compatible backend 선택 → transient Hessian 재시도(현재 adapter에서는 둘 다 blocked) |
| `CoordinateSystemHandler` | linear bend/torsion/internal coordinate 오류 | internal coordinate 재생성 → Cartesian optimizer |
| `SCFConvergenceHandler` | structured SCF failure/cleanup failure | non-Stage-4: bounded cycle 확장; Stage 4: fresh atom → Hückel → lower-basis density projection → Newton/CIAH seed |
| `ElectronicStateHandler` | required radical fragment/root mismatch | stability/state-following capability → configured initial guesses |
| `GeometryStagnationHandler` | recent gradient/energy/step 정체 | trust radius 축소 → generic initial-Hessian rebuild → low-level preopt capability |
| `GeometryMaxStepsHandler` | max-step이며 최근 progress 존재 | safe checkpoint에서 50-step continuation |
| `FrequencyFlatteningHandler` | projected frequency `<= 0` | most-negative mode +/- upstream reopt(기본 shared budget 3) → budget 소진 뒤 전용 exact-initial-Hessian escalation 1회 |

SCF correction의 최종 반환 조건은 level shift와 damping이 모두 0인 physical SCF의
수렴이다. geometry gradient는 이 gate를 통과한 geometry evaluation에서만 계산된다.
SCF 수렴은 root identity를 증명하지 않으므로 `ElectronicStateHandler`와 Stage 4
Loewdin/SOMO/spin-density validation은 별도이다.

Stage 4의 outer handler는 동일한 cycle 증가를 반복하지 않는다. 각 stage process의
canonical `run_scf_with_retry`가 먼저 다음 inner ladder를 모두 수행하기 때문이다.

1. ordinary unshifted DIIS
2. 미수렴 시 `level_shift=damp=0.2`의 mild stabilization
3. 계속 미수렴 시 `level_shift=damp=0.5`의 strong stabilization
4. 필요한 intermediate de-shift와 mandatory zero-shift/zero-damping cleanup

이 inner ladder가 실패한 새 Stage 4 process에만 outer handler가 기본 순서
`atom` → `huckel` → lower-basis density projection → Newton/CIAH seed를 적용한다.
Newton/CIAH는 마지막 한 번의 bounded remedy다.
Fresh guess 순서와 geometry/final-SP lower basis, Newton 활성화 여부는 각각
`--scf-recovery-fresh-guesses`, `--scf-recovery-seed-basis`,
`--scf-recovery-final-seed-basis`, `--[no-]scf-recovery-newton`으로 바꿀 수 있다.
한 attempt에는 이 strategy 중 하나만 적용한다.

Recovery policy `stage4-scf-recovery-v3`는 failure JSON의
`error.scf_context.scf_phase`를 읽어 geometry evaluation 실패는 `geometry`, final
single-point 실패는 `final_sp`에만 correction을 적용한다. Phase를 증명하지 못하는
legacy/unstructured failure는 같은 remedy를 `both`에 적용한다. Phase routing은 strategy
순서나 accepted production Hamiltonian을 바꾸지 않는다.

- `atom`/`huckel`: 서로 다른 backend 초기 density에서 같은 production Hamiltonian을
  다시 푸는 안전 기본 순서다. `minao`와 `vsap`도 명시적으로 구성할 수 있지만,
  `vsap`은 GPU4PySCF UKS의 VSAP alias가 정상인지 런타임에서 확인된 경우에만 쓰는
  opt-in이다. GPU recovery는 CPU PySCF용 plain `sap`을 선택하지 않는다.
- lower-basis projection: 같은 XC/PCM/device/geometry/charge/spin에서 더 싼 basis의
  density를 수렴시킨 후 `pyscf.scf.addons.project_dm_nr2nr`로 AO density만 투영한다.
  기본 geometry 경로는 `def2-SVP`→`def2-SVPD`, final-SP 경로는
  `def2-TZVP`→`def2-TZVPD`다. Atom/geometry/state, Hermiticity와 electron count를
  검사하며 lower-basis energy는 최종 energy나 gradient로 채택하지 않는다.
- Newton/CIAH: 마지막 bounded attempt에서 한 번 density seed를 만든다. Newton energy를
  결과로 채택하지 않고, ordinary production DIIS와 zero-shift cleanup이 다시 수렴한
  뒤에만 gradient를 허용한다. 최종 Stage 4 single-point energy도 항상 ordinary DIIS
  ladder에서 다시 계산한다. GPU4PySCF의 구체 molecular SCF/DFT class에는 Newton
  override가 있지만 density fitting + UKS + IEF-PCM 조합은 대표 GPU smoke에서
  호환성과 수렴 이득을 별도 확인한다.

이 recovery는 **수치적 SCF 수렴 가능성**을 높이는 기능이다. 안정성 분석, MOM,
state following 또는 원하는 fragment에 SOMO/spin이 위치했다는 증명이 아니므로
`ElectronicStateHandler`, stability audit와 radical artifact gate를 대체하지 않는다.

### 현재 PySCF adapter가 실제 실행하는 correction

handler class와 ordered recipe는 12종 모두 정의·registry 등록되어 있지만, backend capability가
없는 recipe를 같은 명령으로 가장해 반복하지 않는다. 현재 adapter의 실행 범위는
다음과 같다.

- input/provenance 재바인딩과 corrupt stage-owned artifact 격리·재생성
- OOM의 GPU-exclusive 재예약, walltime/preemption의 검증된 geometry checkpoint 재개
- Stage 4 SCF correction child의 OOM/preemption에는 active density/Newton remedy 인자와
  cleanup 환경을 보존하고, geometry checkpoint만 새로 인증해 resource action과 합성
- 새 process에서 PCM cache-free 재시작
- non-Stage-4 SCF의 bounded extended profile 1회와 모든 SCF attempt의 마지막
  zero-shift/zero-damping cleanup
- Stage-4 fresh density guess(`atom`, `huckel`; configurable `minao`, capability-gated `vsap`)
- 동일 XC/PCM의 cheaper-basis density 생성, production-basis projection 및
  production cleanup. Geometry 기본은 `def2-SVP`→`def2-SVPD`, final-SP 기본은
  `def2-TZVP`→`def2-TZVPD`이며 seed energy는 폐기
- Stage-4 bounded Newton/CIAH density seed와 ordinary DIIS production cleanup;
  density fitting + UKS + IEF-PCM GPU integration smoke 필요
- structured SCF context의 geometry/final-SP phase만 재시도하는 v3 routing;
  legacy/unstructured context는 `both`로 fail-safe routing
- safe geometry checkpoint continuation, reduced trust radius, Cartesian coordinates
- most-negative non-positive mode의 양쪽 displacement branch 재최적화. 한 round에서
  한 mode만 처리하고, 새 Stage 5가 다시 실패하면 남은 budget 안에서 다음 round를 연다.
- displacement shared budget이 완전히 소진된 뒤, authenticated terminal endpoint에서
  Stage 1 또는 Stage 4의 same-method fresh exact initial Hessian을 한 번 계산하여
  geomeTRIC에 전달하고 Stage 5 positive-frequency gate까지 다시 실행하는 frequency-
  recovery v2 coordinator bridge

반면 scheduler walltime 자체 증가, backend memory batching, PCM 수치 parameter 변경,
Hessian transient/alternate-backend retry, MOM/state-following/stability solver,
cheap-functional preoptimization 및 geometry-stagnation 일반 initial-Hessian rebuild는
현재 stage API가 faithful하게 노출하지 않는다. 해당 action은 prerequisite가 false이거나
adapter에서 명시적으로 `blocked`가 되며 계산을 동일 조건으로 무의미하게 반복하지
않는다. 즉 12개 handler class의 존재는 각 handler의 모든 correction recipe가 현재
backend에서 실행 가능하다는 뜻이 아니다.

여기서 실행 가능한 exact-initial-Hessian 경로는 **임의의
`rebuild_initial_hessian` action을 일반적으로 구현한 것**이 아니다. 일반
`_action_plan` translation에서 두 frequency action과 Hessian backend action은 계속
blocked된다. Coordinator가 오직 검증된 Stage 5 nonminimum, exhausted shared ledger,
authenticated dependency chain과 별도 0/1 budget을 갖춘 frequency session에서만
Stage 1/4의 전용 CLI bridge를 호출한다.

## frequency flattening

Stage 5는 imaginary/zero projected mode를 절댓값으로 바꾸거나 삭제하지 않는다.
structured diagnostic와 mode별 +/-0.10 Angstrom seed를 성공 cache 밖에 기록한다.

### Phase 1 — signed displacement tree

- reference state failure: 각 sign을 Stage 1에서 재최적화하고 Stage 2→4→5 재실행
- target state failure: 각 sign을 Stage 4에서 재최적화하고 Stage 5 재실행
- 각 round는 현재 Stage 5 diagnostic의 most-negative mode를 고르고, `+0.10 Å`와
  `-0.10 Å` sign을 모두 시도한다. 모든 projected frequency가 양수이고 finite state
  Gibbs energy가 있는 candidate만 선택 가능하다.
- 두 sign이 모두 성공하면 affected state의 Gibbs energy가 더 낮은 candidate를 선택한다.
  한 sign만 성공해도 그 candidate를 사용할 수 있지만 `partial_sign_success=true`,
  `minimum_not_guaranteed=true`와 양쪽 `sign_outcomes`를 pointer에 보존한다.
- `frequency_tree_correction_budget`은 남은 handler budget, displacement-action budget,
  global budget과 hard cap 3 중 최솟값이다. Default policy에서는 3이고 session의
  `frequency_tree_corrections_used`와 함께 durable하게 저장된다.

Reference와 target이 연속으로 nonminimum일 수 있으므로 reference branch의 Stage 5가
`reference_q` positive-frequency gate를 통과한 뒤 target에서 실패하면 이를 버리거나
전체 success로 승격하지 않는다. Stage 5는 계산 당시 thermal protocol과 mandatory
reference-profile path/SHA/signature, reference JSON/NPZ, Stage 1/2 input 및 target
diagnostic을 묶은 `success_reference_state_only` artifact를 만든다. Coordinator는 이
artifact와 완전한 Stage 1→2→4→5 failure chain을 인증하고, root의 양쪽 sign을 마친 뒤
full candidate와 reference-only candidate의 **reference-state Gibbs**를 같은 척도로
비교한다. 선택된 reference-only minimum은 모든 지원 direction에
`new_common_reference_pending_direction_recompute`로 게시되며 전체 job success로
집계되지 않는다. 다음 `FORCE=0`은 선택된 Stage 1/2를 재사용하고 canonical direction별
Stage 4/5부터 독립적인 새 target-state 3+1 session을 시작한다.

Sign launch 전에는 deterministic in-flight branch plan을 session에 먼저 기록한다.
따라서 child Stage 5 결과 작성 또는 일부 pointer 게시 직후 coordinator가 중단돼도
`FORCE=0`은 같은 branch를 `force=0`으로 재진입해 완료된 Stage 1/2/4를 덮어쓰거나
correction을 재차 charge하지 않는다. Pending publication은 job lock 아래 reconcile되며,
명시적 새 `FORCE=1`은 살아 있는 pending session을 supersede한다.

Reference tree가 whole Stage 5 success를 만든 경우에도 동일한 job-wide publication
transaction을 사용한다. Intent는 source direction의 인증된 full 1/2/4/5 pointer와 다른
모든 direction의 selected 1/2 + canonical 4/5 pending pointer를 모두 포함한다. Intent가
durable해지기 전에는 source pointer를 노출하지 않으며, 일부 pointer write 뒤 crash가
나면 다음 job entry가 payload 전체를 재검증·완성한다.

### Phase 2 — one CalcFC-like exact-initial-Hessian escalation

Phase 1에서 success가 없고 effective tree budget이 정확히 소진된 경우에만 Phase 2를
검토한다. `--frequency-exact-hessian-max`의 기본값은 1이며 LiEC wrapper는
`FREQUENCY_EXACT_HESSIAN_MAX=1`로 전달한다. 실제
`exact_hessian_correction_budget`은 이 protocol limit, exact-action limit, displacement
사용 후 남은 `FrequencyFlatteningHandler` limit 및 global limit의 최솟값이므로 0 또는
1이다.

1. 각 terminal Stage 5 nonminimum에서 diagnostic/parent/seed 및 Stage 1→2→4→5의
   path/SHA/semantic upstream chain을 인증해 endpoint를 만든다. Legacy Stage 5
   provenance는 migration 때만 명시적으로 제한해 허용한다.
2. 이미 검증된 공통 reference를 보존하는 target/Stage 4 endpoint가 있으면
   reference/Stage 1 endpoint보다 먼저 선택한다. 그 다음 **동일 state 안에서만** worst
   nonpositive frequency 절댓값이 작은 것, center electronic energy가 낮은 것,
   immutable endpoint ID 순으로 정렬한다. Charge/state가 다른 endpoint의 절대
   electronic energy는 비교하지 않는다.
3. 그 terminal diagnostic의 most-negative mode `plus` seed를 사용한다. Normal-mode의
   전체 부호는 임의이므로 `plus`는 물리적으로 선호되는 방향이라는 뜻이 아니라
   deterministic nonzero orientation이다.
4. reference endpoint이면 Stage 1→2→4→5, target endpoint이면 기존 Stage 1/2를
   재사용해 Stage 4→5를 실행한다. 영향을 받는 Stage 1/4는 production SCF의 mandatory
   unshifted cleanup을 먼저 통과해야 한다. 그 뒤 같은 XC/basis/PCM/D3 optimization
   method에서 fresh Cartesian Hessian을 계산하고 finite/symmetry/backend-component
   gate를 통과시킨다. Capability policy
   `bench_mf_hessian_internal_component_fd_v3`는 Hessian의 owner가 바로 그 인증된 SCF
   객체인지 확인하고, `mf.conv_tol_cpscf=1e-8`, Hessian `max_cycle=100`,
   `level_shift=0`을 런타임에 고정·재검증하여 provenance에 기록한다.
5. Hessian은 geometry/method identity와 calculation-attempt identity의 SHA-256 16자리
   token을 포함한 stage-local path에 immutable text artifact로 저장한다. 따라서 다른
   attempt의 Hessian과 경로를 공유하지 않으며, 같은 경로에 다른 내용이 있으면
   덮어쓰지 않고 실패한다. PySCF의 `hessian=True` geomeTRIC bridge에 prevalidated
   proxy로 전달하며 factory/kernel usage가 실제로 관찰되지 않으면 model-Hessian
   fallback을 승인하지 않는다.
6. Backend 호출 전에 Hessian seed Cartesian을 freeze한다. Optimizer가 요청한 첫
   geometry는 이 seed와 SHA가 같고 atom별 Cartesian 최대 절대차도 `<=1e-8 Å`여야
   하며, 첫 production-SCF energy는 Hessian을 만든 root를 `<=1e-7 Eh`로 재현해야
   한다. Hash와 좌표 중 하나라도 다르면 backend mutation/다른 시작점으로 보고,
   energy root-consistency와 함께 gradient 계산 전에 실패한다.
7. 최적화 성공 뒤 Stage 5가 독립적으로 same-phase Hessian/frequency를 다시 계산한다.
   Positive-frequency gate와 finite Gibbs score를 통과해야만 active pointer를 쓴다.

이 exact request는 원래의 authenticated diagnostic/seed/parent triple에 묶이며 geometry
checkpoint와 함께 materialize하지 않는다. 선택적 SCF, OOM 또는 preemption correction은
그 frequency seed의 pristine inputs에서 replay한다. Checkpoint가 반드시 필요한 geometry
correction은 두 provenance 계약 중 하나를 몰래 버리지 않고 fail closed하며, 해당
checkpoint에서 새로 인증한 seed/Hessian branch가 필요하다.

성공 pointer/session에는 `exact_hessian_budget_basis`, budget/used/status/endpoint ID,
`exact_hessian_endpoint_selection`, durable plan, optimizer 사용을 증명하는
`exact_hessian_proof`, 선택된 Stage path/SHA가 남는다. Selection/plan은 progress
priority, 동일-state rank, seed orientation과 normal-mode sign이 임의라는 근거까지
기록한다. Hessian artifact가 사라지거나 SHA가 달라지면 pointer 전체를 거부한다. Exact
reference와 exact target이 한 pointer에 함께 존재할 수 있으므로
`exact_hessian_recoveries.{1,4}`가 source direction, endpoint, proof를 분리해 보존한다.
공통 reference를 다른 direction으로 전파하거나 pending recompute 상태로 둘 때도 Stage 1
proof를 재인증한다. 이 ledger가 없는 legacy combined pointer는 fail closed한다.
attempt의 SCF, Hessian capability, optimizer, provenance proof 또는 Stage 5 gate 중
하나라도 실패하면 그 한 번은 terminal하게 charge되며 `FORCE=0`에서 반복하지 않는다.
첫-energy root-consistency는 optimizer 진입 직후의 해 전환을 막는 수치 safeguard이며,
SCF stability, lowest electronic root 또는 fragment SOMO localization의 증명은 아니다.

이 bridge는 Gaussian의 `CalcFC`와 optimizer-identical reproduction이 아니라 “시작
geometry에서 같은 계산 수준의 fresh Hessian을 구해 initial curvature로 사용”하는
등가 목적의 구현이다. 여기서 `exact`는 optimizer의 경험적 model Hessian이 아니라
현재 method의 full Cartesian Hessian이라는 뜻이지, 모든 backend 성분이 fully analytic이라는
뜻은 아니다. 허용된 SMD CDS/D3 내부 finite-difference 성분은 Stage 5와 같은 provenance
policy로 기록한다. 또한 Stage 5 Hessian backend 자체가 unsupported/incomplete일 때
backend를 바꾸는 `HessianCapabilityHandler`와 다르다. 현재 그 handler의
alternate/transient backend recipe는 blocked이며, frequency bridge는 허용된 현재 backend를
그대로 사용하므로 capability failure를 우회하지 않는다.

공통 provenance 규칙은 다음과 같다.

- branch 경로에는 session/diagnostic/parent SHA 및 recovery round identity를 넣어 후속
  invocation이 이전 branch를 덮어쓰지 않는다.
- 선택 결과는 immutable branch path와 각 stage SHA를 가리키는
  `pipeline/active_paths.<direction>.json`로 기록하며 파일 복사로 provenance를 깨지
  않는다.
- `minimum_validated=true`와
  `minimum_validation_scope=harmonic_local_minimum_for_the_selected_state_and_geometry;`
  `not_a_global_conformer_minimum_claim`은 선택된 state/geometry의 harmonic local
  minimum만 뜻한다. 다른 conformer/basin/root를 탐색했다거나 global minimum을
  증명한 것이 아니다.

reduction과 oxidation을 한 job에서 함께 실행하다가 나중 direction이 더 낮은 공통
reference minimum을 찾으면, 앞서 끝난 direction의 Stage 4/5는 stale이다. runner는
그 direction을 `new_common_reference_pending_direction_recompute`로 표시하며 성공으로
남기지 않는다. 다음 `FORCE=0` 실행이 선택된 Stage 2에서 해당 direction을 다시
계산한다.

## parallel scheduling

`--max-parallel`은 동시에 실행할 conformer job 수의 hard limit다.
`--gpu-utilization-threshold`를 지정하면 slot을 확보한 뒤 `nvidia-smi`의 최대 GPU
utilization이 threshold 이하일 때만 새 job을 시작한다. OOM correction은 일반 pool을
빠져나와 GPU-exclusive 재시도로 재예약한다. GPU utilization은 계산 unit의 바쁨을,
memory utilization은 VRAM allocation을 뜻하므로 둘은 독립적이다. 실제 확인:

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
  --format=csv,noheader,nounits
```

GPU utilization이 낮아도 큰 DF/PCM tensor 때문에 memory가 가득 찰 수 있다. 따라서
utilization admission은 OOM 방지의 대체물이 아니며 OOM handler와 함께 사용한다.
동일 tag를 서로 다른 runner invocation에서 동시에 제출하면 job-lifetime lock을
획득하지 못한 coordinator가 즉시 실패하므로, 같은 canonical 결과 경로의 race는
허용되지 않는다.

## generic collection

```bash
python scripts/collect_direct_solvation_results.py \
  --manifest inputs/direct_solution_manifest.json \
  --project-root runs/direct_solution \
  --output-json runs/direct_solution/summary.json \
  --output-csv runs/direct_solution/summary.csv
```

collector는 hard-coded LiEC benchmark나 `n`을 사용하지 않는다.

- 모든 expected manifest job을 left join하여 missing/failed/corrupt stage를 보존
- selected Stage 1→2→4→5의 exact path/SHA chain을 검증하고 stale branch를 제외
- stage error, SCF attempts/context, imaginary-frequency diagnostic, bounded log tail 저장
- retry attempt/correction history와 handler/action count 저장
- authenticated frequency pointer와 immutable Hessian artifact SHA를 검증한 뒤
  `frequency_recovery_minimum_validated`, `frequency_recovery_exact_hessian_status`,
  `frequency_recovery_exact_hessian_corrections_used`를 row/CSV에 노출
- case/direction별로 reference와 target minimum을 **독립적으로** 선택
- electronic/RRHO/qRRHO model을 분리하고 contract가 다른 conformer 결합을 거부
- incomplete conformer set은 `partial_success`와
  `sampled_minimum_not_guaranteed=true`; global minimum으로 주장하지 않음

Stage 5를 의도적으로 끈 run은 `--no-expect-stage5`로 수집하면 Stage 1/2/4와
electronic sampled minima만 평가한다. manifest의 `protocol.run_stage5=false`는
별도 CLI override가 없을 때 자동으로 이 모드를 선택한다.

## fail-closed boundaries

자동 retry를 하지 않는 경우:

- trusted input 또는 required prerequisite가 없음
- 동일 failure/action 또는 전체 correction budget 소진
- fragment connectivity/product identity가 바뀜
- unsupported charge/spin/electron-count contract
- root policy를 만족하는 electronic state를 찾지 못함
- frequency displacement tree가 local minimum을 찾지 못하고, 별도 exact-Hessian
  budget/endpoint가 없거나 one-shot escalation도 Stage 5 positive-frequency gate에 실패
- method를 바꿔야만 성공하는 correction인데 사용자가 해당 policy를 허용하지 않음

즉 failure 비율 최소화는 계산 의미를 바꾸지 않는 bounded correction 안에서만 수행한다.
모든 자동 교정 후에도 final Stage 4 electronic-state validation과 Stage 5 positive-
frequency hard gate를 통과해야 결과로 채택된다.
