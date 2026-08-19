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
| `GEOM_RETRY_MAX` | `2` | legacy wrapper와 호환되는 bounded geometry retry 수 |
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
- failed/interrupted lineage는 최근 SCF-converged/gradient-evaluated safe geometry에서
  이어간다.
- Input 또는 protocol identity가 바뀌면 이전 checkpoint를 재사용하지 않고 새
  pristine generation을 만든다.
- 이미 소진된 correction budget을 새 invocation마다 초기화하지 않는다.

### `FORCE=1`

- invocation마다 prepared initial structure에서 새 pristine generation을 만든다.
- 과거 selected checkpoint를 attempt 0의 입력으로 사용하지 않는다.
- 같은 invocation 안에서 handler가 만든 correction은 새 generation의 검증된
  checkpoint를 사용할 수 있다.

Geometry max-step에서 최근 energy/gradient가 개선되면 safe checkpoint에서 50-step
continuation을 먼저 시도한다. 정체/진동이면 trust radius, coordinate/Hessian capability
등 해당 typed handler recipe로 넘어간다. SCF, PCM, OOM, walltime, artifact corruption 및
electronic-state failure는 geometry failure로 뭉뚱그리지 않는다.

Stage 5에 non-positive projected frequency가 있으면 결과를 minimum으로 승인하지 않는다.
Frequency handler는 exact Hessian evidence를 확인한 뒤 가장 음의 mode의 양·음 방향
seed를 만들고 해당 state의 upstream optimization부터 재실행한다. Frequency를 삭제하거나
절댓값으로 바꾸지 않는다.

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
python scripts/collect_liec_n_pcm_results.py \
  --project-root runs/liec_n_pcm \
  --output-json runs/liec_n_pcm/summary.json
```

Collector는 manifest의 12개 expected row를 기준으로 missing, failed, stale, partial 및
success를 모두 출력한다. 성공한 conformer 중 reference와 target minimum은 각 charge
state에서 독립 선택한다. 따라서 전위 조립에 서로 다른 conformer가 사용될 수 있다.

수집되는 주요 항목은 다음과 같다.

- Stage 1–5 status와 stale-upstream/provenance reason
- electronic reaction ΔE와 RRHO/qRRHO reaction ΔG/전위
- frequency recovery와 minimum guarantee 상태
- radical classification, dominant fragment, standard/meta-Löwdin agreement
- radical JSON, SVG, PyMOL, SOMO 및 spin-density cube path
- n=1..4의 method-matched paper comparison 열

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
