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
  F -->|no, linked cycle < 10| H["authenticate this center FREQ Hessian NPZ"]
  H --> U["same-center state-specific OPT with linked exact Hessian"]
  U --> S5
  F -->|no after cycle 10| X["terminal nonminimum failure"]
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
Hessian/trust/density를 몰래 복원하지 않는다. Frequency session은 아래 linked-cycle
규칙을 따른다.

인증된 canonical current success와 과거 failed retry lineage가 공존하면 QC
subprocess를 다시 실행하지 않는다. 대신 current result를 새 immutable success
completion에 바인딩하여 collector가 stale failure를 최신 상태로 오인하지 않게 한다.

Frequency recovery는 일반 stage retry lineage와 별도의 durable linked-cycle session을
둔다. `FORCE=0`은 다음 규칙을 적용한다.

- current active pointer의 Stage 1/2/4/5 path/SHA와 전체 linked-Hessian cycle proof가
  인증되면 선택된 branch를 재실행하지 않는다.
- v2 displacement session은 linked ledger로 해석하지 않는다. Current success pointer는
  보존하되 matching non-success v2 session은
  `superseded_by_frequency_policy_v3`로 종료하고 현재 Stage 5 evidence에서 새 v3
  session을 연다.
- 각 cycle을 시작하기 전에 cycle index, authenticated endpoint, branch root, parent
  snapshot path/SHA, optimizer flag와 center-seed policy를 session에 기록하고 correction을
  charge한다. 완료 record는 stage-result path/SHA와 `next_endpoint_id`를 보존한다.
- 이미 charge된 cycle이 `running`이면 저장된 immutable plan과 일치하는 branch만
  재개한다. 새 diagnostic을 추측하거나 완료 cycle을 재과금하지 않는다.
- Active pointer, session과 job-wide pending-publication intent는 재진입 때 각각
  재인증하며, 지원되는 partial publication은 job-entry reconciliation으로 완성한다.
- cycle 10의 독립 Stage 5 frequency에서도 non-positive mode가 남은 terminal failure는
  같은 session에서 다시 charge하거나 실행하지 않는다.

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
job 전체의 모든 독립 state를 합친 수가 아니다. Frequency flattening은 별도의 durable
cycle ledger를 사용한다. 기본 상한은 10이며 각 linked-Hessian `OPT→FREQ` cycle은 시작
전에 한 번 charge된다. 완료 또는 중단된 cycle을 `FORCE=0`에서 다시 charge하지 않는다.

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
| `FrequencyFlatteningHandler` | projected frequency `<= 0` | current-center Stage 5 exact Hessian을 affected Stage 1/4의 다음 OPT에 연결 → 새 Stage 5 FREQ; 최대 10 cycle |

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
- Stage 5 nonminimum diagnostic의 exact Cartesian Hessian NPZ를 geometry/method/state 및
  parent SHA에 묶어 인증하고, 같은 center의 Stage 1 또는 Stage 4 next OPT에 직접
  전달한 뒤 Stage 5 FREQ를 다시 실행하는 LIBE-style linked-Hessian bridge
- 새 center가 다시 nonminimum이면 그 새 Stage 5 Hessian을 다음 OPT로 연결하는 최대
  10-cycle durable coordinator loop. 기본 실행에는 normal-mode `+/-` displacement
  branch가 없다.

반면 scheduler walltime 자체 증가, backend memory batching, PCM 수치 parameter 변경,
Hessian transient/alternate-backend retry, MOM/state-following/stability solver,
cheap-functional preoptimization 및 geometry-stagnation 일반 initial-Hessian rebuild는
현재 stage API가 faithful하게 노출하지 않는다. 해당 action은 prerequisite가 false이거나
adapter에서 명시적으로 `blocked`가 되며 계산을 동일 조건으로 무의미하게 반복하지
않는다. 즉 12개 handler class의 존재는 각 handler의 모든 correction recipe가 현재
backend에서 실행 가능하다는 뜻이 아니다.

여기서 실행 가능한 linked exact-Hessian 경로는 **임의의
`rebuild_initial_hessian` action을 일반적으로 구현한 것**이 아니다. Hessian backend
교체 action도 계속 blocked된다. Coordinator가 오직 검증된 Stage 5 nonminimum과
authenticated JSON/NPZ/dependency chain을 가진 frequency session에서만 Stage 1/4의
전용 bridge를 호출한다.

## frequency flattening

Stage 5는 imaginary/zero projected mode를 절댓값으로 바꾸거나 삭제하지 않는다.
structured diagnostic JSON과 exact Cartesian Hessian NPZ를 success cache 밖에 기록한다.
기본 recovery는 normal-mode `+/-` displacement를 실행하지 않는다.

이 정책은 LIBE의 frequency-flattening optimization처럼 `OPT→FREQ`에서 얻은 exact
Hessian을 같은 center의 다음 `OPT`에 연결하고 다시 `FREQ`를 수행한다
([Blau et al., Scientific Data 2021, DOI 10.1038/s41597-021-00986-9](https://doi.org/10.1038/s41597-021-00986-9)).
LIBE의 작은 imaginary-mode 허용 규칙은 가져오지 않는다. 이 프로젝트의 성공 gate는
계속 **모든 projected frequency가 strictly positive (`>0 cm^-1`)**인 경우뿐이다.
현재 coordinator policy identity는
`frequency-recovery-v3-libe-linked-exact-hessian-cycles`다.

### Linked exact-Hessian cycle

초기 Stage 5 failure 뒤 recovery cycle은 1부터 시작하며 최대 10이다.

1. Stage 5 diagnostic JSON의 self path, NPZ path/SHA, center geometry SHA,
   optimization method signature, state label/charge/spin, parent Stage 1 또는 Stage 4와
   complete upstream chain을 인증한다.
2. NPZ의 `hessian_hartree_per_bohr2` tensor가 expected atom 수/shape와 일치하고 finite이며,
   JSON이 기록한 Hessian provenance와 같은 artifact인지 검증한다. 이 직전 `FREQ`
   Hessian을 Stage 1/4에서 다시 계산하거나 다른 center Hessian으로 교체하지 않는다.
3. Reference failure는 그 center에서 Stage 1을, target failure는 Stage 4를 다시
   최적화한다. Imported exact Hessian을 PySCF/geomeTRIC initial-Hessian bridge로 전달하고
   factory/kernel usage로 실제 소비를 증명한다. Reference route는 이후 Stage 2→4→5,
   target route는 Stage 5를 실행한다.
4. 새 Stage 5 `FREQ`가 모두 양수이고 requested finite Gibbs score를 만들면 active
   pointer를 게시한다. 하나라도 `<=0`이면 그 새 center diagnostic/Hessian이 다음
   cycle의 유일한 입력이 된다.
5. Cycle 10의 새 `FREQ`도 실패하면 terminal nonminimum이다. Frequency 절댓값 치환,
   mode 삭제, 이전 Hessian 반복 적용 또는 자동 displacement fallback은 없다.

`--frequency-exact-hessian-max`와 LiEC wrapper의
`FREQUENCY_EXACT_HESSIAN_MAX` 기본값은 10이다. 값 0은 자동 linked recovery를 끄며,
상한을 늘려 10을 넘길 수 없다. 각 cycle은 handler/global budget과 durable frequency
session 양쪽에서 한 번만 charge된다.

### Immutable provenance와 resume

Cycle을 실행하기 전에 session은 다음 내용을 원자적으로 기록한다.

- cycle index와 최대 cycle 수
- source diagnostic JSON/NPZ의 resolved path와 SHA
- center geometry, method, state 및 parent result path/SHA
- ordered 이전 cycle record의 stage-result path/SHA 및 `next_endpoint_id`
- 새 immutable branch root, parent snapshot path/SHA, optimizer flag와 center-seed policy

Cycle artifact와 plan은 immutable하다. Hessian NPZ가 사라지거나 SHA/shape/geometry/
method/state가 달라지면 실행과 pointer를 모두 거부한다. `FORCE=0`은 already-charged
`running` cycle의 동일 plan만 재개하고, 완료 cycle을 다시 실행하거나 다음 diagnostic을
glob으로 추측하지 않는다. Session, active pointer와 pending-publication intent는
재진입 때 재인증한다. 명시적 `FORCE=1`은 live/pending session을
supersede한다.

Linked request는 source center/NPZ/parent와 다른 geometry checkpoint를 섞지 않는다.
선택적 SCF/OOM/preemption correction도 동일 center와 Hessian을 replay한다. 다른
checkpoint가 필요한 geometry correction은 fail closed하며, 변경된 geometry의 새 Stage 5
diagnostic 없이 과거 Hessian을 적용하지 않는다.

Reference와 target이 연속으로 nonminimum일 수 있다. Reference cycle이 `reference_q`
minimum을 증명했지만 target에서 실패하면 Stage 5 전체 success로 승격하지 않고,
reference JSON/NPZ, thermal protocol/reference-profile path/SHA/signature 및 전체 chain을
묶은 `success_reference_state_only` proof를 게시한다. 다음 `FORCE=0`은 선택된 Stage 1/2를
보존하고 각 direction의 target Stage 4/5에 독립적인 최대 10-cycle session을 연다.
Whole-reference publication도 source full pointer와 peer pending pointer를 하나의 durable
transaction으로 기록해 mixed common reference를 방지한다.

성공 pointer의 `minimum_validated=true`와
`minimum_validation_scope=harmonic_local_minimum_for_the_selected_state_and_geometry;`
`not_a_global_conformer_minimum_claim`은 선택된 state/geometry의 harmonic local minimum만
뜻한다. Global conformer/basin/root 탐색이나 SCF stability를 증명하지 않는다.

이 bridge는 Stage 5 Hessian backend가 unsupported/incomplete일 때 backend를 바꾸는
`HessianCapabilityHandler`와 다르다. Alternate/transient backend recipe는 계속 blocked다.
`exact`는 직전 Stage 5가 계산한 full Cartesian Hessian을 뜻하며, 허용된 SMD CDS/D3
backend-internal finite-difference 성분의 provenance 계약도 그대로 유지한다.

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
- selected Stage 1→2→4→5의 path/SHA chain을 검증하고 stale branch를 제외
- stage error, SCF attempts/context, imaginary-frequency diagnostic, bounded log tail 저장
- retry attempt/correction history와 handler/action count 저장
- authenticated frequency pointer와 immutable linked-cycle diagnostic/NPZ SHA chain을 검증한 뒤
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
- linked exact-Hessian recovery가 cycle 10까지 Stage 5 strictly-positive frequency gate를
  통과하지 못하거나 diagnostic/NPZ/parent/cycle provenance를 인증할 수 없음
- method를 바꿔야만 성공하는 correction인데 사용자가 해당 policy를 허용하지 않음

즉 failure 비율 최소화는 계산 의미를 바꾸지 않는 bounded correction 안에서만 수행한다.
모든 자동 교정 후에도 final Stage 4 electronic-state validation과 Stage 5 positive-
frequency hard gate를 통과해야 결과로 채택된다.
