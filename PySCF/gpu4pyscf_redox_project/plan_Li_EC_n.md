# Li+(EC)n direct-solution 실행 계약

최종 갱신: 2026-08-20

이 문서는 `run_liec_n_pcm.sh`로 실행하는 Li+(EC)n compatibility workflow의 현재
계약만 설명한다. 과거의 single-seed, n=5, 미수렴 Li+(EC)5 parent, 계획 승인 전
파일 목록 및 이전 branch 이름은 현재 실행과 무관하여 제거했다.

Retry handler와 artifact의 조성 독립 계약은
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)가 authoritative하다.
이 파일은 Li+(EC)n 입력 생성과 결과 해석에 필요한 차이만 기록한다.

## 1. 범위

- 조성: `Li+(EC)n`, `n=1,2,3,4`
- conformer: n마다 독립 source 3개, 총 12 jobs
- 기본 방향: reduction, reference `Q=+1, 2S=0` → target `Q=0, 2S=1`
- 기본 solvent: IEF-PCM, `epsilon=33.6`, Lebedev order 29
- geometry: `wB97X-D3BJ/def2-SVPD`
- final electronic energy: `wB97X-D3BJ/def2-TZVPD`
- thermal: same-phase PCM Hessian, RRHO/qRRHO
- calibration profile: `profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json`

이 계산은 direct implicit-solution protocol이다. 문헌의 C-PCM/SMD, gas-frequency
cycle 또는 FeCp+/0 calibration을 paper-exact하게 재현한다고 부르지 않는다.

## 2. source structure와 12-job 생성

기본 source는 성공한 원격 Stage 1 JSON 세 개다.

```text
/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000000_0002.opt_q.json
/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0000.opt_q.json
/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/results_stage1/json/SSIP_000020_0002.opt_q.json
```

각 JSON의 `input_xyz_path`가 원래 cluster XYZ를 가리킨다. 준비 단계는 source JSON의
status, XYZ path/SHA, charge/spin 및 fragment atom ownership을 검증한다. 이후 각
source에서 Li–carbonyl-O 거리가 가까운 EC fragment를 n개 보존하여 n=1..4 구조를
만든다. 세 source는 서로 다른 conformer lineage로 유지되며 tag와 job directory가
충돌하지 않는다.

```text
3 independent source structures
  × n = 1, 2, 3, 4
  = 12 independently optimized jobs
```

Source 좌표는 초기 추정값일 뿐이다. 12개 모두 IEF-PCM(33.6)의 Stage 1에서 다시
최적화한다. 한 source에서 파생한 n=1..4가 서로 같은 conformer라는 뜻도, 제공된
세 source가 global conformer ensemble이라는 뜻도 아니다.

다른 source를 사용할 때는 공백으로 구분한 정확히 세 JSON을 지정한다.

```bash
SOURCE_STAGE1_JSONS="/path/a.opt_q.json /path/b.opt_q.json /path/c.opt_q.json" \
RETRY_ENGINE=handler FORCE=0 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

## 3. 실행

현재 checkout의 안전한 resume 실행은 다음과 같다.

```bash
RETRY_ENGINE=handler \
FORCE=0 \
MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

처음부터 새 generation을 만들려면 `FORCE=1`을 명시한다.

```bash
RETRY_ENGINE=handler FORCE=1 MAX_PARALLEL=1 \
bash run_liec_n_pcm.sh runs/liec_n_pcm
```

현재 shell wrapper의 실제 기본값은 `RETRY_ENGINE=handler`, `FORCE=0`,
`MAX_PARALLEL=1`이다. 재현 가능한 제출에서는 과거 shell 환경의 잔존값에 의존하지
않도록 이 세 값을 명령에 명시한다.

주요 선택적 환경변수는 다음과 같다.

| 변수 | 현재 기본값 | 의미 |
|---|---:|---|
| `MAXSTEPS` | `200` | Stage 1/4 initial geometry step cap |
| `GEOM_CONTINUE_STEPS` | `50` | max-step progress continuation step 수 |
| `GEOM_RETRY_MAX` | `3` | 최초 attempt 이후 허용하는 bounded geometry correction 수 |
| `SCF_RECOVERY_FRESH_GUESSES` | `atom huckel` | Stage 4 canonical SCF 실패 뒤 안전한 GPU fresh-density 순서 |
| `SCF_RECOVERY_SEED_BASIS` | `def2-svp` | geometry evaluation용 density seed basis; `none`이면 비활성화 |
| `SCF_RECOVERY_FINAL_SEED_BASIS` | `def2-tzvp` | final SP용 density seed basis; `none`이면 비활성화 |
| `SCF_RECOVERY_NEWTON` | `1` | 마지막 한 번의 bounded Newton/CIAH density seed; `0`이면 비활성화 |
| `FREQUENCY_EXACT_HESSIAN_MAX` | `10` | LIBE-style linked exact-Hessian `OPT→FREQ` cycle 상한; `0`은 비활성화, 최대 `10` |
| `RUN_STAGE3` | `0` | fixed-geometry equilibrium-PCM 진단 실행 여부 |
| `RUN_STAGE5` | `1` | Hessian/열화학/전위 실행 여부 |
| `RUN_RADICAL_ANALYSIS` | `1` | Stage 4 in-process radical artifact 생성 |
| `DIRECTION` | `reduction` | `reduction` 또는 `oxidation` |
| `THERMAL_MODEL` | `both` | `rrho`, `qrrho`, `both` |
| `GPU_UTILIZATION_THRESHOLD` | 미지정 | 새 job admission을 허용할 utilization 상한 |

Production retry에는 `RETRY_ENGINE=handler`를 사용한다. `legacy`는
[geometry_retry.md](geometry_retry.md)에 기록된 이전 shell retry의 A/B 비교용이다.

## 4. FORCE와 자동 retry

### `FORCE=0`

- input path/SHA, method, solvent, state와 upstream identity가 정확히 같은 current
  success는 skip한다.
- 같은 invocation의 geometry correction이나 coordinator-interruption 복구는 최근
  SCF-converged/gradient-evaluated safe geometry가 인증될 때만 그 좌표에서 이어가며,
  checkpoint가 없으면 stage pristine input에서 시작했다고 기록한다.
- durable correction child가 있으면 저장된 exact action plan을 재생한다. 같은 recovery
  policy로 이미 `blocked`/`exhausted`/`not_applicable`인 terminal lineage에는 새
  invocation마다 무료 attempt를 추가하지 않는다.
- 과거 Stage 4 terminal completion의 recovery policy가 현재 adapter policy보다
  오래됐거나 누락된 경우에만 한 번 pristine migration generation을 만든다. 이때도
  이전 generation의 누적 correction history/budget lineage를 이어받는다. Current
  success는 recovery-code revision만으로 무효화하지 않는다.
- 인증된 canonical current success가 과거 failed retry lineage와 공존하면 QC
  subprocess를 다시 실행하지 않고 immutable success completion에 재바인딩한 뒤 skip한다.
- Input 또는 protocol identity가 바뀌면 이전 checkpoint를 재사용하지 않고 새
  pristine generation을 만든다.
- 이미 소진된 correction budget을 새 invocation마다 초기화하지 않는다.
- linked frequency session은 cycle index, diagnostic JSON/NPZ SHA, center identity,
  parent/upstream 및 ordered endpoint ledger가 모두 인증될 때만 재개한다. 이미 charge된
  `running` cycle은 같은 immutable plan으로 재개하고 다시 과금하지 않는다. 10번째
  cycle 실패는 terminal이며 다음 `FORCE=0`에서 반복하지 않는다.
- non-success v2 displacement session은 linked ledger로 해석하지 않고 v3로 supersede한다.
  인증된 current success pointer는 recovery-code revision만으로 무효화하지 않는다.

따라서 기존 `LiEC3_conf01`/`LiEC4_conf03` Stage 4 terminal이 old-policy migration
조건을 만족하고 Stage 1/2 artifact가 current이면 `FORCE=0`은 Stage 1/2를 다시 돌리지
않고 Stage 2의 canonical target 시작 geometry에서 v3 Stage 4 migration을 한 번 연다.
누적 correction budget은 그대로 이어받으므로 무제한 재시도는 아니다.

### `FORCE=1`

- invocation마다 prepared initial structure에서 새 pristine generation을 만든다.
- 과거 selected checkpoint를 attempt 0의 입력으로 사용하지 않는다.
- 같은 invocation 안에서 handler가 만든 correction은 새 generation의 검증된
  checkpoint를 사용할 수 있다.

Geometry max-step에서 최근 energy/gradient가 개선되면 safe checkpoint에서 50-step
continuation을 먼저 시도한다. 정체/진동이면 trust radius, coordinate/Hessian capability
등 해당 typed handler recipe로 넘어간다. SCF, PCM, OOM, walltime, artifact corruption 및
electronic-state failure는 geometry failure로 뭉뚱그리지 않는다.
최근 window의 마지막/처음 gradient RMS 비가 `>=1.20`이면 energy가 낮아졌더라도
`oscillating`으로 분류하여 reduced-trust continuation으로 보낸다. 이는
`LiEC4_conf03`처럼 energy-only 지표와 gradient 방향이 충돌하는 경우를 위한 규칙이다.

### Stage 4 SCF recovery

각 geometry point의 canonical SCF는 ordinary DIIS에서 시작하고, 미수렴 시 bounded
damping/level shift를 `0.2`와 `0.5`로 적용한 뒤 de-shift하여 최종
zero-shift/zero-damping cleanup을 강제한다. 이 inner ladder 전체가 실패해야 outer
`SCFConvergenceHandler`가 다음 attempt를 고른다.

```text
fresh atom density
  -> fresh Hückel density (`huckel`)
  -> failure phase에 맞춘 density projection
       geometry: def2-SVP -> def2-SVPD
       final SP: def2-TZVP -> def2-TZVPD
  -> one bounded Newton/CIAH density seed
  -> ordinary production DIIS cleanup 실패 시 terminal
```

`stage4-scf-recovery-v3`는 structured SCF context가 geometry evaluation을 지목하면
`geometry`, final single-point를 지목하면 `final_sp`에만 선택한 remedy를 적용한다.
Phase가 없는 legacy failure만 `both`로 routing한다. 한 retry attempt에는 위 strategy
하나만 들어간다. Lower-basis 계산은 같은
XC/PCM/geometry/charge/spin을 사용하고 density의 Hermiticity/electron count를 검사한
뒤 AO density만 투영한다. 그 energy는 전위, 최적화 gradient 또는 최종 Stage 4
energy에 사용하지 않는다. 기본 fresh guess는 `atom`→`huckel`이고, `vsap`은 설치된
GPU4PySCF UKS의 VSAP alias가 실제 동작하는 경우에만 opt-in이다. Plain `sap`은 GPU
recovery에 사용하지 않는다.

Newton/CIAH도 해당 phase의 마지막 bounded density seed일 뿐이며, 모든 gradient와
final def2-TZVPD energy는 ordinary production DIIS cleanup이 수렴한 뒤에만 저장한다.
GPU4PySCF의 구체 molecular SCF/DFT class에는 Newton override가 있지만 density fitting +
UKS + IEF-PCM 조합의 실제 호환성과 수렴 이득은 representative GPU smoke에서 별도
확인한다.

이 ladder는 `LiEC3_conf01`처럼 첫 geometry evaluation에서 발생하는 수치 SCF 실패에
대응한다. `LiEC4_conf03`처럼 optimizer max-step/stagnation이 주원인인 실패는 SCF
strategy가 아니라 geometry checkpoint/trust/coordinate handler가 담당한다. 어느
경우도 자동 수렴을 보장하지 않으며, SCF 수렴은 stability 또는 원하는 EC-localized
root의 증명이 아니므로 radical/electronic-state gate는 그대로 적용한다.

Stage 5에 non-positive projected frequency가 있으면 결과를 minimum으로 승인하지 않는다.
Frequency handler는 LIBE의 frequency-flattening처럼 실패한 center에서 계산된 Stage 5
exact Hessian을 같은 center의 다음 optimization에 전달한다
([DOI 10.1038/s41597-021-00986-9](https://doi.org/10.1038/s41597-021-00986-9)).
Policy identity는 `frequency-recovery-v3-libe-linked-exact-hessian-cycles`다.
Frequency를 삭제하거나 절댓값으로 바꾸지 않으며, LIBE의 작은 imaginary-frequency
허용치 대신 모든 projected frequency가 `>0 cm^-1`인 strict gate를 유지한다.

현재 handler engine의 실제 순서는 다음과 같다.

```text
Stage 5 non-positive frequency
  -> current center의 immutable diagnostic JSON + exact-Hessian NPZ 인증
  -> 같은 center에서 affected state upstream reoptimization
       reference: Stage 1 -> 2 -> 4 -> 5
       target:    Stage 4 -> 5
  -> Stage 5 NPZ tensor를 exact initial Hessian으로 optimizer에 직접 전달
  -> 독립 Stage 5 Hessian과 strict positive-frequency gate 재검사
  -> 실패한 새 center의 Hessian을 다음 OPT에 연결, 최대 10 cycles
```

Stage 5가 생성할 수 있는 `±0.10 Å` mode seed는 진단 evidence일 뿐 기본 branch 입력이나
accepted minimum이 아니다. Source JSON/NPZ의 path/SHA, center geometry, method/state,
parent/upstream, ordered prior-cycle endpoint 및 Hessian shape/finite를 검증하며 tensor를
fresh 재계산하거나 다른 tensor로 치환하지 않는다. 첫 optimizer geometry는 source center와
같아야 하고 geomeTRIC factory/kernel consumption proof가 남아야 한다.

Reference branch에서 reference frequency는 모두 양수인데 target frequency가 실패하면
reference 결과를 버리거나 Stage 5 success로 꾸미지 않는다. Stage 5는 reference
JSON/NPZ, Stage 1/2/4/5 chain, target diagnostic 및 계산 당시 profile SHA/signature를 묶은
`success_reference_state_only` proof를 남긴다. Runner는 이 authenticated reference
proof를 가리키는 common-reference pending pointer를 reduction/oxidation 양쪽에
게시할 수 있다. 다음 `FORCE=0`은 selected Stage 1/2를 유지한 채 target Stage 4/5를 독립적인 최대 10-cycle
linked exact-Hessian session으로 복구한다. 이 pending 상태는 계산 성공이 아니다.

Reference recovery가 whole Stage 5 success인 경우에도 source full 1/2/4/5와 다른
direction의 selected 1/2 + canonical 4/5 pending payload를 하나의 durable intent로
게시한다. 따라서 pointer write 중단 뒤에도 `FORCE=0`이 mixed common reference를 쓰지
않는다.

각 linked correction의 effective budget은 wrapper limit과 남은
FrequencyFlattening handler/action/global budget을 모두 만족해야 하며 hard cap 10을
넘을 수 없다. Cycle index, authenticated endpoint, branch root, parent snapshot path/SHA,
optimizer flag와 center-seed policy를 child launch 전에 durable plan에 charge한다.

Stage 1/4는 source Stage 5와 같은 center에서 unshifted production SCF가 수렴한 뒤에만
gradient를 계산한다. 인증된 Cartesian Hessian NPZ를 immutable artifact 그대로
PySCF/geomeTRIC initial Hessian으로 전달한 증거가 있어야 한다. 이후 Stage 5는 별도의
same-phase Hessian을 다시 계산하므로 initial Hessian 자체가 minimum 판정은 아니다.
이 경로는 currently blocked인 Stage 5 alternate-backend `HessianCapabilityHandler`
recipe와도 다르다.

현재 Hessian capability policy v3는 authenticated SCF/Hessian owner chain에서
`conv_tol_cpscf=1e-8`, `max_cycle=100`, `level_shift=0`을 설정·확인하고 결과에 기록한다.
Linked artifact 이름에는 calculation-attempt/cycle identity의 SHA-256 token이 포함되어
cycle별로 분리되며 다른 기존 내용은 덮어쓰지 않는다. Source center 좌표를 freeze하며
optimizer의 첫 geometry SHA가 같고 좌표 최대 절대차 `<=1e-8 Å`,
energy 차 `<=1e-7 Eh`여야 첫 gradient를 허용한다.

Linked request는 source Stage 5 diagnostic/NPZ/parent와 geometry checkpoint를 혼합하지
않는다. Checkpoint-required geometry correction은 인증된 새 Stage 5 diagnostic/Hessian
없이 과거 tensor를 재사용하지 않고 fail closed한다.

성공 pointer의 `minimum_validated=true`는 선택한 LiEC state/geometry의 harmonic local
minimum이라는 뜻이다. 12개 입력 밖의 conformer/basin이나 다른 electronic root까지
찾았다는 global-minimum 보장은 아니다.

## 5. radical artifact

Open-shell target의 radical 분석은 Stage 4 최종 수렴 `mf_sp` object에서 in-process로
생성한다.

- atom/fragment standard Löwdin spin population
- atom/fragment standard Löwdin SOMO population
- meta-Löwdin population cross-check
- SOMO cube
- spin-density cube
- fragment population SVG
- PyMOL visualization script
- dominant radical fragment와 localized/delocalized/ambiguous 분류

Standard/meta-Löwdin이 다른 dominant fragment를 선택하면 collector가 불일치를
그대로 남긴다. Cube를 직접 확인하기 전에는 이를 원하는 EC-localized root로 자동
승격하지 않는다. Metadata에 `electronic_state_policy`를 추가하면 허용/금지 fragment와
electronic guess를 명시적으로 gate할 수 있다.

## 6. 결과 수집

```bash
bash result_liec_n_pcm.sh
```

Collector는 manifest의 12개 expected row를 기준으로 missing, failed, stale, partial 및
success를 모두 출력한다. 성공한 conformer 중 reference와 target minimum은 각 charge
state에서 독립 선택한다. 따라서 전위 조립에 서로 다른 conformer가 사용될 수 있다.
Missing/failed/stale 계산은 수집 명령의 예외가 아니라 명시적인 row 상태다. 따라서 이런
row가 있어도 `summary.json`, 두 CSV와 가능한 경우 PNG 생성까지 계속한다.

실행 시작 시 wrapper는 기존 결과 중 정확히 다음 네 경로만 확인한다.

- `summary.json`
- `summary_stage_status.csv`
- `summary_sampled_minima.csv`
- `summary_stage_status.png`

존재하는 파일은 새 결과로 덮기 전에 project root의
`.result_history/result_<UTC>_<unique>/`로 함께 이동한다. 네 경로 이외의 계산 artifact는
archive하지 않는다.

수집되는 주요 항목은 다음과 같다.

- Stage 1–5 status와 stale-upstream/provenance reason
- electronic reaction ΔE와 RRHO/qRRHO reaction ΔG/전위
- frequency recovery branch와 local-minimum 상태. Authenticated pointer와 immutable
  diagnostic JSON/NPZ 및 ordered cycle record를 검증한 뒤
  `frequency_recovery_minimum_validated`, `frequency_recovery_exact_hessian_status`,
  `frequency_recovery_exact_hessian_corrections_used`를 row/CSV에 기록한다. Exact
  cycle budget·source/proof의 authoritative 상세는
  `pipeline/active_paths.<direction>.json`과 session JSON에서 확인
- radical classification, dominant fragment, standard/meta-Löwdin agreement
- radical JSON, SVG, PyMOL, SOMO 및 spin-density cube path
- n=1..4의 method-matched paper comparison 열

`summary_stage_status.csv`는 conformer별 blocking Stage 1/2/4/5, optional Stage 3,
overall status, 실패 원인, 위 frequency-recovery audit fields와 electronic/RRHO/qRRHO
전위를 한 행에 둔다.
`summary_sampled_minima.csv`는 n별 독립 reference/target minimum과 선택 tag를 둔다.
`matplotlib`가 설치된 환경에서는 색상 상태표 `summary_stage_status.png`도 생성하며,
`matplotlib` 패키지 자체가 없으면 PNG만 생략하고 JSON/CSV 결과는 정상 완료한다. 반면
깨진 설치의 transitive dependency 누락이나 예상하지 못한 rendering 오류는 stale PNG를
제거한 뒤 nonzero로 전달한다. 이미 원자적으로 기록된 JSON/CSV는 보존된다.
두 CSV는 direction을 명시하고 reduction-only Table-4 benchmark를 oxidation 결과에
잘못 결합하지 않는다.

Conformer 에너지는 같은 `n` 안에서만 조합한다. Collector는 Stage 5의 raw high-level 및
thermal method payload/signature를 검증하고 raw signature를 tag별·n별 provenance로
보존한다. `level`, geometry/retry step cap, optimizer control처럼 해를 찾는 절차만 나타내는
필드를 제외한 physical method signature가 같은 `n` 안에서 다르면
`invalid_successful_result_contract`이며 그 n의 minimum을 만들지 않는다. XC, basis,
PCM method/dielectric/grid 차이는 이 physical mismatch에 포함된다. 서로 다른 `n` 사이의
physical method mismatch는 n별 minimum을 무효화하지 않고 comparability warning으로
남긴다. Cluster size가 다른 에너지는 어느 경우에도 서로 조합하지 않는다.

Unqualified `high_level_method_signature`와 `thermal_method_signature`는 기존 의미대로 raw
Stage-5 signature가 균일할 때만 그 raw 값을 가지며, raw 값이 retry metadata 때문에
여럿이면 `null`이다. Retry-normalized signature는 오직
`physical_high_level_method_signature`/`physical_thermal_method_signature`와 그 per-n
mapping에 둔다.

Thermochemistry 조합은 전자구조 method만 같다고 충분하지 않다. Collector는 실제 Stage 5
payload와 embedded reference profile을 교차 검증하여 `thermal_model`, temperature,
pressure, frequency scale, qRRHO 설정, Hessian mode/policy ID, center-gradient/Hessian
antisymmetry gate 및 numerical/backend-component Hessian 허용 정책을 canonical
`thermal_protocol_signature`로 만든다. 같은 `n`의 protocol mismatch는 hard failure다.
서로 다른 `n`의 qRRHO/profile 또는 Hessian protocol 차이는
`thermal_protocol_signatures_by_n`과 `thermal_protocol_uniformity_across_n=false`로
경고한다. 공통 calibration, temperature/pressure, phase 및 전극 방정식/값 차이는 계속
collection contract error다.

Top-level `collection_comparability`가 이 판정의 authoritative record이며 status/message와
`cross_n_comparison_status`를 conformer/minimum row에도 반복한다. Renderer는 이를 두
CSV의 열과 PNG title banner에 표시하고, 반복된 row 값이 top-level record와 다르면
fail-closed한다.

Collector가 새로 쓰는 `summary.json` envelope는 integer `schema_version: 2`다. Renderer는
v2에서 `collection_comparability`와 row annotation 계약을 필수 검증한다. Schema key가
없는 기존 파일만 unversioned legacy mode로 읽으며, `"2"`, `true`, 다른 정수 또는 알 수
없는 schema는 CSV/PNG를 쓰기 전에 거부한다.

Active frequency-recovery pointer가 선택한 Stage 4와 canonical Stage 4가 동시에 있어도
radical JSON은 선택된 Stage 4 tree에 결합해서 읽는다. 따라서 stale canonical radical
artifact가 있다고 해서 중복 artifact 오류를 내거나 잘못된 assignment를 섞지 않는다.
선택된 radical JSON의 schema, stage, tag 또는 direction 계약이 잘못되면 전체 collector를
중단하지 않고 해당 row를 `radical_analysis_status=invalid_artifact`로 표시하며
`radical_analysis_error`를 CSV/PNG failure diagnostic에 보존한다.

`benchmark_cases.csv`의 C-PCM 값과 현재 IEF-PCM direct-solution 결과는 모델과
thermodynamic cycle이 완전히 같지 않다. 차이는 sensitivity 지표이며 strict numerical
reproduction error가 아니다.

## 7. 결과 directory

```text
runs/liec_n_pcm/
  prepared_inputs/
    manifest.json
    metadata/
    xyz/
  jobs/<tag>/
    results_stage1/
    results_stage2/
    results_stage3/reduction/       # RUN_STAGE3=1일 때
    results_stage4/reduction/
      radical_analysis/
    results_stage5/reduction/
    retry_engine/
    pipeline/active_paths.reduction.json
  pipeline/direct_solvation_summary.json
  summary.json                       # collector --output-json
  summary_stage_status.csv           # conformer별 Stage 상태와 계산값
  summary_sampled_minima.csv         # n별 독립 state minimum
  summary_stage_status.png           # matplotlib가 있을 때 생성
  .result_history/
    result_<UTC>_<unique>/            # 직전 네 summary artifact 중 존재한 파일
```

실제 active path는 authenticated pointer를 따른다. Fixed canonical path에 오래된 JSON이
남아 있어도 pointer/hash/generation이 일치하지 않으면 current success가 아니다.

## 8. 현재 해석 한계

1. 세 source는 제공된 sampling일 뿐 global minimum 또는 Boltzmann ensemble이 아니다.
2. SCF 수렴은 lowest-energy electronic root를 보장하지 않는다. Radical artifacts와
   electronic-state gate를 함께 해석해야 한다.
3. Stage 3은 physical frozen-solvent vertical EA가 아니라 두 equilibrium-continuum
   charge state의 fixed-geometry ΔSCF다.
4. Stage 5 direct-solution thermal result와 gas-frequency Born–Haber result가 같을 필요는
   없다.
5. 일부 conformer가 실패하면 collector의 `partial_success`를 보존한다. 성공한 일부만
   보고 전체 sampling이 완료됐다고 표시하지 않는다.
6. 실제 계산과 GPU integration 검증은 GPU4PySCF/PySCF가 설치된 원격 환경에서 한다.

## 9. 다른 조성으로 확장할 때

VEC/DMC/DEC/EMC/PC 또는 salt를 추가할 때 `run_liec_n_pcm.sh`의 EC-retention 준비
로직을 재사용하지 않는다. 대신 각 conformer의 self-contained XYZ/metadata와 generic
manifest를 만들고 `scripts/run_direct_solvation_pipeline.py`를 직접 실행한다.

반드시 새로 명시할 것은 다음뿐이다.

- whole-cluster reference/reduction/oxidation charge와 `2S`
- 모든 atom의 fragment ownership
- direction별 허용/금지 radical fragment와 electronic guess가 필요한지 여부
- solvent/model/reference profile
- 같은 `case_id`로 묶을 conformer와 독립 `conformer_id`

Stage 1–5, retry handlers, FORCE generation, parallel scheduler와 generic collector는
조성별로 다시 작성하지 않는다.
