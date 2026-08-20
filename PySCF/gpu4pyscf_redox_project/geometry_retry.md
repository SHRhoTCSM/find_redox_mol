# Geometry optimization 자동 retry 정책

> 이 문서는 `RETRY_ENGINE=legacy`의 geometry 전용 checkpoint 구현을 설명한다.
> `direct_solvation_retry_policy` branch의 기본 `RETRY_ENGINE=handler`는 이 safe-frame
> 로직을 correction adapter로 재사용하면서 SCF, electronic state, coordinate,
> Hessian, frequency, PCM, OOM, preemption, artifact/provenance handler까지 확장한다.
> 새 실행의 authoritative 계약은
> [direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)를 따른다.

이 문서의 환경 변수와 `results_stage*/geometry_retry/` layout은 **legacy shell
engine**의 계약이다.
Standalone `scripts/run_direct_solvation_pipeline.py`의 handler engine은 기본
`--geometry-retry-max 3`과 `retry_engine/<stage>/<state>/` lineage를 사용한다.
`run_liec_n_pcm.sh`의 `GEOM_RETRY_MAX` 기본값도 현재 3이며 handler CLI와 legacy
loop에 전달된다. 두 engine의 attempt/budget 파일을 같은 것으로 해석하지 않는다.

Handler engine의 frequency recovery v2에는 displacement tree 뒤 전용
exact-initial-Hessian bridge가 있지만, 이 문서의 legacy shell loop에는 없다. 따라서
legacy의 `GEOM_RETRY_MAX`와 handler의 `frequency_tree_correction_budget` 또는
`exact_hessian_correction_budget`을 같은 budget으로 해석하지 않는다.

Stage 4의 `atom`/`huckel` fresh density, lower-basis density projection 및 Newton/CIAH
seed는 handler engine의 **SCF recovery**이고 이 legacy geometry checkpoint 문서의
기능이 아니다. Canonical damping/level-shift와 mandatory zero-shift cleanup을 포함한
현재 계약은 [direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)의
“handler priority and correction recipes”를 따른다. 그 v3 recovery는 structured
failure phase를 읽어 geometry evaluation과 final single point를 분리하며, 기본
projection도 각각 `def2-SVP→def2-SVPD`와 `def2-TZVP→def2-TZVPD`로 다르다.

이 문서는 `run_liec_n_pcm.sh`의 stage1/reference 및 stage4/target geometry
optimization이 실패했을 때 적용되는 checkpoint/retry 동작을 정의한다.

## 목표

- `FORCE=0`: 이미 실패한 optimization의 검증 가능한 최근 trajectory를
  버리지 않고 안전한 geometry에서 이어서 계산한다.
- `FORCE=1`: 이전 성공 결과와 retry checkpoint를 사용하지 않고 준비된
  최초 구조에서 시작한다. 단, **현재 실행에서 새로 실패한 attempt**는 그
  실행에서 생성한 checkpoint를 사용해 제한된 횟수만 이어서 계산한다.
- SCF가 수렴하지 않은 좌표에서 계산된 gradient는 사용하지 않는다.
- OOM, 입력/provenance 오류, 일반 코드 오류를 geometry retry로 감추지 않는다.
- 무한히 50 step을 추가하지 않고 기본 3회의 retry 후 fail closed한다.

## 기본 흐름

```text
attempt 0: canonical initial geometry, MAXSTEPS (기본 200)
    |
    +-- success --> 다음 stage
    |
    +-- max-step 또는 geometry-point SCF failure
           |
           +-- 최근 최대 20 frame 분석
           +-- failed JSON과 trajectory archive
           +-- 안전한 retry seed 생성
           |
           +-- 진행 중 --> normal trust, 50 step continuation
           |
           +-- 정체/판단 부족 --> trust=0.05, tmax=0.15, 50 step
                                      |
                                      +-- 최대 3 retries 후 fail closed
```

`MAXSTEPS`에 도달했을 때 마지막 callback frame을 무조건 사용하지 않는다.
마지막 frame은 optimizer가 다음 cycle에서 거절했을 trial geometry일 수 있다.
따라서 최근 `GEOM_TREND_WINDOW`개의 완전한 frame 중 **에너지가 가장 낮은
frame**을 선택한다. 에너지가 `1e-8 Eh` 이내로 같으면 gradient RMS가 낮은 frame, 그래도
같으면 더 최근 frame을 선택한다.

새 코드가 생성한 trajectory comment에는 가능한 경우 다음 값이 포함된다.

```text
energy_Ha=...
gradient_rms_au=...
gradient_max_au=...
```

기존 실행의 trajectory에는 gradient와 attempt ID가 없을 수 있다. 기본 strict
모드에서는 이를 거부한다. 명시적인 legacy opt-in을 한 경우에만 energy와 geometry
변화를 사용하고 checkpoint에 아래처럼 명시한다.

```json
{
  "legacy_trajectory_import": true,
  "gradient_trend_available": false,
  "optimizer_state_restored": false,
  "electronic_density_restored": false
}
```

즉 이 기능은 BFGS Hessian, trust history, SCF density까지 복원하는 완전한
optimizer restart가 아니다. 선택한 안전 좌표에서 새 Mole/MF/geomeTRIC
optimization을 시작한다. 따라서 다른 electronic root로 이동할 가능성이
있으며 stage4의 Löwdin/SOMO/spin-density 검사는 계속 필수이다.

Retry invocation의 실제 step cap은 50이지만 method provenance에는 canonical
attempt-0 cap(기본 200)을 유지한다. `geometry_optimization_start`에는
`current_attempt_maxsteps`와 `protocol_initial_maxsteps`를 따로 기록하므로,
동일 Hamiltonian의 conformer들이 단순 retry chunk 길이 때문에 서로 다른
thermal method로 오인되지 않는다.

## FORCE 동작

### `FORCE=0`

1. 성공한 stage는 status만 보지 않고 현재 input/upstream SHA, geometry hash,
   method, device/software가 모두 일치할 때만 skip한다.
2. 실패한 stage의 JSON과 trajectory가 retry 조건을 만족하면 checkpoint를
   만든 뒤 `GEOM_CONTINUE_STEPS`만큼 이어서 계산한다.
3. checkpoint의 stage/tag/direction, 원본 입력 SHA256, retry XYZ SHA256과
   atom ordering을 실행 직전에 다시 검증한다.
4. stage1을 다시 실행해 결과가 바뀌면 stage2 이후를 다시 실행한다.
   stage4를 다시 실행하면 stage5도 다시 실행한다.

### `FORCE=1`

1. 이전 retry checkpoint를 attempt 0의 입력으로 사용하지 않는다.
2. stage1은 prepared raw geometry에서 시작한다.
3. stage4는 이번 실행에서 새로 생성한 stage1 geometry에서 시작한다.
4. 이번 실행 중 max-step/SCF failure가 발생하면 새 checkpoint를 만들고
   동일한 bounded retry를 수행한다.

## legacy engine의 자동 retry 대상

| 실패 | 자동 처리 |
|---|---|
| geomeTRIC max-step/non-convergence | 최근 저에너지 safe frame에서 continuation |
| geometry point의 `SCFConvergenceError` | 동일 canonical/safe geometry에서 새 MF로 재시도 |
| CUDA OOM/SIGKILL | retry하지 않음; GPU 점유와 `MAX_PARALLEL` 확인 |
| 입력·SHA·stage/tag/direction 불일치 | retry하지 않음 |
| 임의의 RuntimeError/코드 오류 | retry하지 않음 |
| stage5 imaginary frequency | legacy geometry retry loop에서는 자동 재최적화하지 않음 |

stage5의 imaginary-frequency failure는 이미 mode별 `±0.10 Å` seed와
JSON/NPZ를 `results_stage5/diagnostics/` 아래에 생성한다. 이를 자동으로
복구하려면 실패 state가 `reference_q`인지 target인지에 따라 각각
`stage1 -> stage2 -> stage4 -> stage5` 또는 `stage4 -> stage5`로 분기하고,
두 부호를 독립 candidate로 계산한 뒤 minimum을 선택해야 한다. 단일 seed를
임의로 canonical 결과에 덮어쓰는 것은 잘못된 minimum을 선택할 수 있으므로
legacy bounded max-step retry와 의도적으로 분리했다. 기본 handler engine은 이
분기를 별도 frequency-recovery tree로 구현했다. 매 round에서 most-negative
non-positive mode의 두 부호를 시도하고 Stage 5 positive-frequency gate를 다시
통과시킨다. 전체 round 수는 handler/action/global budget의 남은 값과 hard cap 3 중
가장 작다. 한 부호만 성공하면 결과를 사용할 수 있지만
`partial_sign_success=true`, `minimum_not_guaranteed=true`가 남는다.

Handler의 `frequency-recovery-v2-displacement-tree-then-exact-initial-hessian`은
effective displacement budget을 완전히 소진한 뒤에도 minimum이 없으면 별도 budget
1회의 CalcFC형 escalation을 실행할 수 있다. Hash/semantic chain으로 인증된 terminal
endpoint들 중 validated reference를 보존하는 target/Stage 4 endpoint를 먼저 고른다.
그 뒤 동일 state 안에서만 worst mode가 0에 가까운 순서, center energy, endpoint ID를
비교하며 다른 charge의 절대 energy는 비교하지 않는다. 선택 diagnostic의 most-negative
mode `plus` `0.10 Å` seed에서 Stage 1 또는 Stage 4 production SCF를 먼저 수렴시킨다.
이어 같은 optimization method의 fresh Hessian을 계산·검증해 geomeTRIC initial
Hessian으로 실제 사용한 뒤 Stage 5 frequency를 다시 검사한다. Reference failure는
Stage 1→2→4→5, target failure는 Stage 4→5를 재실행한다.

이 exact 경로의 Hessian capability policy v3는 CPSCF를
`conv_tol_cpscf=1e-8`, `max_cycle=100`, `level_shift=0`으로 런타임 고정·검증하고
기록한다. Artifact path는 geometry/method와 calculation-attempt identity token을 함께
사용하며 내용이 다른 기존 artifact를 덮어쓰지 않는다. Hessian backend 전에 seed
좌표를 freeze하고, optimizer의 첫 geometry SHA가 같고 좌표 최대 절대차가
`<=1e-8 Å`이며 energy가 `<=1e-7 Eh` 안에서 같은 root를 재현해야만 첫 gradient를
허용한다.

Original authenticated frequency seed와 이 문서의 geometry checkpoint는 exact request에
동시에 넣지 않는다. 선택적 SCF/OOM/preemption retry는 seed의 pristine replay이고,
checkpoint-required geometry correction은 fail closed한다. 그 좌표를 쓰려면 새
seed/Hessian branch를 인증해야 한다.

이 bridge는 legacy shell geometry retry도, `HessianCapabilityHandler`의 Stage 5
alternate-backend recipe도 아니다. 후자는 현재 adapter에서 blocked이며, generic
geometry-stagnation initial-Hessian rebuild 역시 구현되지 않았다. Exact bridge는
오직 authenticated frequency session에서만 실행되고 실패하면 한 번 charge된 terminal
상태로 남는다. 성공의 `minimum_validated=true`는 선택된 state/geometry의 harmonic
local minimum만 뜻하며 global conformer minimum을 보장하지 않는다.

## legacy engine 환경 변수 (`run_liec_n_pcm.sh`이 handler에도 일부 전달)

| 변수 | 기본값 | 의미 |
|---|---:|---|
| `AUTO_GEOM_RETRY` | `1` | geometry retry 활성화 |
| `GEOM_RETRY_MAX` | `3` | 최초 attempt 이후 최대 retry 횟수 |
| `GEOM_CONTINUE_STEPS` | `50` | retry 한 번당 geometry step |
| `GEOM_TREND_WINDOW` | `20` | 진행/정체 및 seed 선택에 사용하는 최근 frame 수 |
| `GEOM_RETRY_TRUST` | `0.05` | 정체 retry의 initial trust radius |
| `GEOM_RETRY_TMAX` | `0.15` | 정체 retry의 maximum trust radius |
| `FREQUENCY_EXACT_HESSIAN_MAX` | `1` | handler engine에서 displacement tree 소진 뒤 exact-initial-Hessian escalation 상한(`0` 또는 `1`); legacy loop에는 효과 없음 |
| `ALLOW_LEGACY_GEOM_RETRY` | `0` | 예전 unbound trajectory의 일회성 import 허용(명시적 위험 승인) |
| `MAXSTEPS` | `200` | 최초 attempt의 최대 step |

예시:

```bash
FORCE=0 \
AUTO_GEOM_RETRY=1 \
GEOM_RETRY_MAX=3 \
GEOM_CONTINUE_STEPS=50 \
GEOM_TREND_WINDOW=20 \
MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

위 기본값은 최초 optimization을 200 step까지 유지한 뒤 50-step retry로
넘어간다. 질문의 `100-step 실패 -> 50-step 추가` 흐름을 그대로 사용하려면
최초 실행 cap만 다음처럼 명시한다.

```bash
FORCE=0 \
MAXSTEPS=100 \
GEOM_CONTINUE_STEPS=50 \
MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

다만 기존 결과에서 일부 optimization이 정확히 100 step cap에서 끝났으므로,
특별히 100-step 비교가 필요하지 않다면 기본 200이 optimizer 상태를 더 오래
유지하고 불필요한 재시작을 줄이는 데 유리하다.

특정 실패 tag만 재개하려면:

```bash
FORCE=0 \
ONLY_TAGS="LiEC3_conf03_SSIP_000020_0002 LiEC4_conf02_SSIP_000020_0000" \
MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

이 코드 변경 전에 생성된 trajectory를 꼭 한 번 재사용해야 한다면 명시적으로:

```bash
FORCE=0 \
ALLOW_LEGACY_GEOM_RETRY=1 \
ONLY_TAGS="<exact-tag>" \
MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

를 사용한다. 이 옵션은 과거 frame이 현재 SCF gate와 동일한 계약에서 생성됐음을
증명하지 못하므로 기본값은 `0`이다. 안전성을 우선하면 이 옵션 없이 실행하여
해당 stage의 canonical initial geometry에서 새 strict 세대를 만드는 편이 낫다.

## legacy engine 생성 artifact

각 stage의 retry 파일은 다음 위치에 저장된다.

```text
results_stage1/geometry_retry/<tag>/
results_stage4/<direction>/geometry_retry/<tag>/
```

각 retry round의 `generation_<digest>/attempt_NN/`에는 다음이 보존된다.

- 원래 failed result JSON
- 해당 attempt trajectory XYZ
- 선택한 retry seed XYZ
- retry checkpoint JSON

상위의 `<tag>.geometry_retry_checkpoint.json`은 최신 round를 찾기 위한 active
포인터다. Runner는 여기서 `attempt_checkpoint_json`을 읽고, stage script에는
그 불변 manifest와 seed를 전달한다. Stage는 manifest와 seed의 SHA256을 모두
검증한 후에만 retry geometry를 사용한다.

stage1 또는 stage4가 성공하면 active 포인터는 `retired/`로 원자적으로 이동하고
성공 JSON의 attempt/generation과 checksum을 연결한 retirement record를 남긴다.
불변 `generation_<digest>/attempt_NN/` 기록은 삭제하지 않는다. 이 처리는 성공
JSON이 현재 method에서 stale인지 판정하기 전에 수행하므로, 완료된 과거 세대가
향후 FORCE=0의 새 retry 세대를 막지 않는다.

각 blocking stage를 실행하기 직전 runner는 이전 canonical JSON을
`pipeline/attempt_history/`에 보존하고 canonical 경로를 `status=running` marker로
원자적으로 바꾼다. 따라서 GPU driver 종료, SIGKILL, OOM처럼 stage가 failure JSON도
쓰지 못한 경우 예전 success/failed JSON이 이번 결과로 남지 않는다.

## 공통 성공 판정

Geometry retry가 성공했다는 것은 geometry optimizer와 모든 geometry-point
SCF가 수렴했다는 뜻이다. 최종 redox 결과로 인정하려면 추가로 다음 조건이
필요하다.

1. stage4 final SCF와 radical analysis 성공
2. 원하는 electronic state/localization 확인
3. stage5의 reference와 target Hessian 성공
4. 모든 projected vibrational frequency가 `> 0 cm-1`

Handler frequency recovery의 `minimum_validated=true`도 위 3–4를 통과한 local harmonic
minimum이라는 뜻이다. 서로 다른 conformer/basin/electronic root를 모두 탐색했다는
global-minimum 증거는 아니다.

따라서 retry 후 geometry가 수렴해도 imaginary frequency 또는 잘못된
Li-centered root가 남으면 최종 성공으로 간주하지 않는다.

## 체크포인트 안전성과 재시도 세대

새 retry 프로토콜은 실패 결과, trajectory, checkpoint를 다음 두 ID에 묶는다.

- `retry_generation_id`: 한 번의 bounded retry 전체에서 유지되는 ID
- `geometry_attempt_id`: 실제 stage 프로세스를 시작할 때마다 새로 만드는 ID

`GEOM_RETRY_MAX`는 세대 안에서 영구적으로 기록된다. `FORCE=0` 재실행은 active
manifest의 세대와 사용한 round 수를 이어받고, 중간에 retry 최대 횟수를 바꿀 수
없다. `FORCE=1`은 새 세대 ID를 한 번 만든 뒤 그 실행 안의 모든 retry에서 같은
ID를 사용한다. 세대별 디렉터리를 사용하므로 새 `attempt_01`이 과거 파일을
덮어쓰지 않는다.

각 round에는 두 manifest가 있다.

- `attempt_checkpoint_json`: 한 번 완성한 뒤 다시 쓰지 않는 불변 provenance
- `active_checkpoint_json`: 가장 최신 불변 manifest를 가리키는 교체 가능한 포인터

stage1/stage4의 `--restart-checkpoint-json`에는 반드시
`attempt_checkpoint_json`을 전달한다. active 포인터 자체를 계산 입력으로
전달하면 strict 검증에서 거부된다.

기본 검증은 다음 정보가 모두 일치해야 통과한다.

- 현재 identity schema와 XC/basis/solvent/device/software identity
- stage1의 metadata, 원본 XYZ 파일, 원본 geometry hash
- stage4의 frontier JSON, `initial_geometry` 선택, reference geometry hash
- source input/seed XYZ SHA256, stage/tag/direction, retry generation
- 실패 JSON과 trajectory의 `geometry_attempt_id`

stage 프로세스가 강제 종료되어 예전 failed JSON만 남아 있으면, runner가 방금
실행한 attempt ID와 JSON의 ID가 다르므로 checkpoint를 만들지 않는다. 같은 실패
artifact로 checkpoint 준비를 다시 호출하면 기존 불변 checkpoint를 반환하며 retry
budget을 한 번 더 소비하지 않는다.

과거 artifact는 자동으로 허용하지 않는다. 꼭 필요한 일회성 import만 helper의
`--allow-legacy-identity`와 stage의 `--allow-legacy-retry-checkpoint`를 동시에
명시한다. Runner에서는 `ALLOW_LEGACY_GEOM_RETRY=1`이 이 두 opt-in을 한 번만
연결한다. 이 경우 checkpoint에는 `legacy_identity_import=true`가 기록된다. 과거
callback frame은 현재의 per-geometry SCF gate 또는 attempt binding을 증명하지
못하므로, 가능하면 canonical geometry에서 새 strict 세대를 실행하는 편이 안전하다.

## progress metric 정의

새 trajectory의 `gradient_rms_au`와 `gradient_max_au`는 각각 원자별 gradient
벡터 norm의 RMS(GRMS)와 최댓값(GMAX)이다. geometry 변화도 원자별 Cartesian
displacement norm의 RMS(DRMS)로 계산한다. 즉 3N scalar component의 RMS가
아니다. 유한한 `energy_Ha`가 하나도 없는 recent window에서는 임의의 마지막
frame을 선택하지 않고 fail closed한다. `optimizer_trust`와 `optimizer_tmax`가 모두
주어지면 공통 계층에서도 `trust <= tmax`를 검증한다.
