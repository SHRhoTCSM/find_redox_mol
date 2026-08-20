# GPU4PySCF direct-solvation redox workflow

이 디렉터리의 현재 typed-retry production 경로는 임의 조성의 전해액 cluster에 대해
PCM(기본 IEF-PCM) 상태별 최적화, 전자 에너지, 열화학 및 기준전극 전위를 계산하는
**direct implicit-solution** pipeline이다. 계산 실패는 typed retry handler가 원인별로 교정하며, 각
시도와 교정은 append-only provenance로 남는다.

Li+(EC)n은 이 범용 pipeline의 한 입력 준비 사례일 뿐이다. EC, VEC, DMC, DEC,
EMC, PC, 염 및 여러 Li를 포함한 cluster도 whole-cluster charge/spin과 fragment
metadata를 명시하면 같은 coordinator와 stage를 사용한다.

## 현재 entry point

일반 cluster의 canonical entry point는 다음과 같다.

```bash
python scripts/run_direct_solvation_pipeline.py \
  --manifest inputs/direct_solution_manifest.json \
  --project-root runs/direct_solution \
  --pcm-eps 33.6 \
  --reference-profile-json profiles/<validated-profile>.json \
  --force 0 \
  --max-parallel 1
```

Li+(EC)n 12-job 준비·실행 wrapper는 다음과 같다.

```bash
RETRY_ENGINE=handler FORCE=0 bash run_liec_n_pcm.sh runs/liec_n_pcm
```

현재 checkout에서 `run_liec_n_pcm.sh`의 실제 기본값은 `RETRY_ENGINE=handler`,
`FORCE=0`, `MAX_PARALLEL=1`이다. 재현 가능한 실행 기록을 위해 production 제출에서는
이 값을 명시하는 것을 권장한다. `RETRY_ENGINE=legacy`는 이전 shell geometry retry를
A/B 비교용으로만 보존한 compatibility 경로다.

`scripts/run_redox_pipeline_v2.py`는 schema-v2 stage를 순차 실행하는 단일-conformer
driver로 남아 있지만, typed retry, FORCE generation, GPU admission control 및 자동
frequency flattening이 필요한 현재 production 실행의 canonical coordinator는
`scripts/run_direct_solvation_pipeline.py`다. `scripts/run_redox_pipeline.py`와 구
stage 3/4/5 이름은 legacy/schema-v1 electronic-only 재현 경로다.

## 계산 DAG

```mermaid
flowchart TD
    M["validated manifest + metadata + XYZ"] --> S1["Stage 1: reference-state solution optimization"]
    S1 --> S2["Stage 2: reference final energy and frontier orbitals"]
    S2 --> S3["Stage 3: optional fixed-geometry equilibrium-solvation delta-SCF"]
    S2 --> S4["Stage 4: target-state solution optimization and final energy"]
    S4 --> R["Loewdin/meta-Loewdin, SOMO and spin-density artifacts"]
    S2 --> S5["Stage 5: same-phase Hessian, RRHO/qRRHO and potential"]
    S4 --> S5
    S5 --> F{"all projected frequencies > 0?"}
    F -->|yes| C["generic collector"]
    F -->|no| D["authenticated mode displacement and upstream reoptimization"]
    D --> S5
```

| stage | script | 역할 |
|---|---|---|
| 1 | `stage1_optimize_reference_q.py` | reference charge/spin의 solution optimization |
| 2 | `stage2_frontier_screen_q.py` | reference final energy와 frontier orbital |
| 3 | `stage3_fixed_geometry_redox.py` | 선택적 fixed-geometry equilibrium-PCM/SMD 진단 |
| 4 | `stage4_adiabatic_relaxation.py` | reduction 또는 oxidation target 최적화와 radical 분석 |
| 5 | `stage5_direct_solution_thermochemistry.py` | 두 state의 same-phase Hessian, RRHO/qRRHO 및 기준전극 환산 |

Stage 3은 Stage 4/5의 필수 upstream이 아니다. Stage 5는 Stage 2 reference와 Stage 4
target artifact를 사용한다. `reduction`, `oxidation` 또는 둘 다 manifest에 지정할 수
있으며, 두 방향은 공통 reference minimum이 바뀌면 이전 direction 결과를 stale로
표시하고 재계산한다.

모든 geometry point는 SCF가 실제 target Hamiltonian에서 수렴한 뒤에만 gradient를
계산한다. level shift/damping을 쓴 retry도 최종 zero-shift cleanup SCF가 수렴해야
성공이다. SCF 수렴 자체는 원하는 electronic root를 보장하지 않으므로 Stage 4의
Löwdin/SOMO/spin-density 및 선택적 `electronic_state_policy` gate를 별도로 적용한다.

Stage 4의 한 SCF 실행 안에서는 unshifted DIIS 뒤 `level_shift=damp=0.2`, 이어서
`0.5`까지의 bounded stabilization을 시도하고, 필요한 경우 단계적으로 de-shift한 뒤
반드시 `level_shift=damp=0` production-Hamiltonian cleanup을 통과한다. 이 canonical
ladder 전체가 실패했을 때만 retry engine이 서로 다른 density 경로를 한 attempt에
하나씩 적용한다.

```text
canonical damping/shift + zero cleanup
  -> fresh atom density
  -> fresh Hückel density (`huckel`)
  -> phase-matched cheaper-basis density projection
  -> one bounded Newton/CIAH density seed
  -> each attempt requires ordinary production DIIS + zero cleanup
  -> terminal failure
```

Recovery policy `stage4-scf-recovery-v3`는 structured SCF context를 읽어 geometry
evaluation 실패에는 `geometry`, final single-point 실패에는 `final_sp` correction만
적용한다. Phase가 없는 legacy failure는 `both`로 fail-safe routing한다. Geometry용
기본 projection은 `def2-SVP`→`def2-SVPD`, final-SP용은
`def2-TZVP`→`def2-TZVPD`다. 각 source energy는 진단값일 뿐 최종 energy나 gradient에
사용하지 않는다. 같은 atom/geometry/charge/spin을 확인하고
`pyscf.scf.addons.project_dm_nr2nr`로 AO density만 투영하며 Hermiticity와 electron
count를 확인한다.

기본 fresh 순서는 `atom`→`huckel`이다. `vsap`은 설치된 GPU4PySCF UKS의 VSAP alias
capability가 확인된 경우에만 explicit opt-in이고 plain `sap`은 선택하지 않는다.
Newton/CIAH는 기본으로 켜진 마지막 bounded density seed다. GPU4PySCF의 구체 molecular
SCF/DFT class에는 Newton override가 있지만 density fitting + UKS + IEF-PCM 조합은
대표 GPU smoke가 여전히 필요하다. 어느 경우에도 최종 Stage 4 energy와 모든 gradient는
ordinary production DIIS zero-shift/zero-damping cleanup에서 얻는다.

## 조성 독립 metadata

Manifest의 `case_id`는 같은 chemical case의 conformer를 묶고 `conformer_id`는 seed를
구분한다. 분자명이나 Li/EC 개수는 실행 의미로 해석하지 않는다.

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

각 cluster metadata에는 XYZ, reference/reduction/oxidation whole-cluster charge와
`2S`, 그리고 모든 atom을 중복 없이 소유하는 fragment 목록을 기록한다. Fragment
이름에서 formal charge나 spin을 추론하지 않는다. 계산 전에 다음 명령으로 path,
hash, state 및 atom ownership을 검증할 수 있다.

```bash
python scripts/direct_solvation_metadata.py inputs/direct_solution_manifest.json \
  --output-json runs/direct_solution/validated_manifest.json
```

전체 schema와 electronic-state 예시는
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)에 있다.

## retry와 FORCE

- `FORCE=0`: current success는 strict path/SHA/method/phase/state 검증 후 skip한다.
  같은 invocation의 handler-selected geometry correction이나 coordinator-interruption
  복구는 검증된 SCF-converged checkpoint가 있을 때만 그 좌표를 사용하고, 없으면
  stage의 pristine input에서 시작했다고 명시한다. 같은 recovery policy로 이미
  `blocked`/`exhausted`/`not_applicable`인
  terminal lineage에는 invocation마다 무료 attempt를 추가하지 않는다. 다만 Stage 4의
  adapter recovery policy가 과거 terminal 기록보다 새로워졌다면 한 번만 pristine
  migration generation을 열고 누적 correction budget lineage는 그대로 이어받는다.
  Recovery-code revision은 scientific current-result identity가 아니므로 기존 current
  success를 무효화하지 않는다. Input 또는 scientific protocol identity가 바뀌면 stale
  checkpoint를 재사용하지 않고 새 pristine generation을 만든다. 인증된 canonical
  current success가 과거 failed retry lineage와 공존하면 QC subprocess 없이 immutable
  success completion에 재바인딩한 뒤 skip한다.
- `FORCE=1`: invocation마다 prepared initial geometry에서 새 pristine generation을
  만든다. 같은 invocation 안의 correction만 그 generation의 checkpoint를 사용할 수
  있다.
- 한 attempt에는 correction 하나만 적용한다. Handler/action/global budget이 소진되거나
  backend capability가 없으면 결과를 꾸며내지 않고 `blocked`/`exhausted`로 끝낸다.
- OOM과 walltime handler는 resource/restart 정책만 바꾸며 chemistry를 바꾸지 않는다.
  Stage 4 SCF remedy 도중 자원 실패가 나면 atom/Hueckel/projection/Newton 인자와
  standard cleanup profile을 새 resource/checkpoint plan에 그대로 합성해, 이미 charge된
  수치 처방이 기본 계산으로 소실되지 않게 한다.
- Frequency flattening은 imaginary mode를 삭제하거나 절댓값 처리하지 않는다. Exact
  Hessian evidence에 기반해 mode의 양·음 방향 seed를 만들고 해당 state의 upstream
  optimization부터 다시 수행한다.

`MAX_PARALLEL`은 동시 GPU job 상한이다. `GPU_UTILIZATION_THRESHOLD`를 지정하면
coordinator가 `nvidia-smi` utilization이 threshold 아래일 때만 새 job을 admission한다.
이는 메모리가 남아 있어도 이미 계산 중인 GPU에 무리하게 작업을 추가하는 것을 막기
위한 gate이며, scheduler의 GPU allocation을 대신하지 않는다.

Handler별 검출 조건, correction 순서와 실제 adapter capability는
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md), legacy shell retry는
[geometry_retry.md](geometry_retry.md)에 각각 기록되어 있다.

## 결과와 수집

범용 runner는 job별 결과를 다음 위치에 둔다.

```text
<project-root>/
  jobs/<tag>/
    results_stage1/
    results_stage2/
    results_stage3/<direction>/
    results_stage4/<direction>/
    results_stage5/<direction>/
    retry_engine/
    pipeline/active_paths.<direction>.json
  pipeline/latest_run_summary.json
```

Canonical result와 active pointer는 path/SHA, generation 및 upstream identity로 인증된다.
Collector는 오래된 fixed path가 존재한다는 이유만으로 이를 성공으로 채택하지 않는다.

```bash
python scripts/collect_direct_solvation_results.py \
  --manifest inputs/direct_solution_manifest.json \
  --project-root runs/direct_solution \
  --output-json runs/direct_solution/summary.json
```

Li+(EC)n 전용 benchmark 열과 사람이 바로 읽을 수 있는 stage 표가 필요하면 wrapper를
쓴다.

```bash
bash result_liec_n_pcm.sh
```

이 명령은 `summary.json`, conformer별 Stage 1/2/3/4/5 상태와 전위를 담은
`summary_stage_status.csv`, n별 독립 reference/target minimum을 담은
`summary_sampled_minima.csv`를 쓴다. `matplotlib`가 있으면 같은 상태표를
`summary_stage_status.png`로도 만든다. PNG dependency가 없거나 rendering이 실패해도
JSON/CSV 수집은 보존한다. Stage 3은 optional/nonblocking이므로 상태는 표시하지만 전체
success 판정에는 넣지 않는다. 각 CSV에는 `direction`을 기록하며, LiEC Table-4 비교는
원 논문의 reduction observable에만 적용하고 oxidation에서는 명시적으로 비워 둔다.

Frequency-recovery branch와 canonical artifact가 함께 남아 있을 때 collector는
authenticated `active_paths.<direction>.json`이 선택한 정확한 Stage 4 결과와 그 하위
radical artifact만 사용한다. Job 전체 glob에서 같은 tag의 radical JSON을 임의 선택하지
않는다.

Stage 4의 open-shell target에는 standard Löwdin을 primary assignment로, meta-Löwdin을
cross-check로 저장한다. Fragment별 spin/SOMO population, SOMO cube, spin-density cube,
SVG 및 PyMOL script도 같은 converged final SCF에서 만든다. 둘이 다른 fragment를
지목하면 collector가 ambiguity를 보존하며 자동으로 유리한 분류를 선택하지 않는다.

## 과학적 해석 경계

- Stage 3의 두 charge에 각각 equilibrium PCM/SMD를 적용한 fixed-geometry ΔSCF는
  physical non-equilibrium/frozen-solvent vertical EA/IP가 아니다.
- Stage 5는 각 charge state를 같은 implicit-solution phase에서 최적화하고 같은 phase
  Hessian을 쓰는 direct-solution thermochemistry다. Gas optimization/frequency와
  same-geometry continuum single point를 조립하는 Born–Haber-style cycle이 아니다.
- `--thermal-phase`는 upstream solvent model과 같아야 한다. `epsilon=1`을 gas 대용으로
  쓰지 않는다.
- PCM/SMD terminal은 model-matched reference profile이 검증될 때만 electrode potential을
  보고한다. Gas terminal은 reaction ΔG만 보고하며 potential/calibration은 `null`이다.
- RRHO와 qRRHO는 같은 signed frequency artifact에서 별도로 산출한다. Imaginary mode가
  남은 state는 minimum으로 승인하지 않는다.
- 제공된 conformer 중 state별 최저 성공값을 독립 선택하는 것은 global minimum 증명이나
  Boltzmann conformer ensemble이 아니다.
- 공개 문헌값에 exact Cartesian, cavity 또는 state assignment가 없으면 trend/sensitivity
  비교로만 사용하고 paper-exact reproduction이라고 부르지 않는다.
- 개별 schema-v2 stage와 `run_redox_pipeline_v2.py`에는 gas/SMD 경로가 있지만, 현재
  typed-retry coordinator는 PCM protocol만 구성한다. SMD를 generic handler
  production 경로로 실행할 수 있다고 가정하지 않는다.

## 검증

정적/unit 검증은 repository root에서 실행한다.

```bash
pytest -q
python scripts/validations/validate_benchmark_manifest.py
```

실제 GPU4PySCF integration은 GPU runtime과 입력 구조가 있는 계산 환경에서 별도로
수행해야 한다. Unit test 통과는 GPU numerical accuracy, global minimum 또는 문헌
재현성을 증명하지 않는다.

## 문서 지도

- [direct_solvation_retry_policy.md](direct_solvation_retry_policy.md): current production
  coordinator, metadata, handler와 artifact 계약
- [protocol.md](protocol.md): observable, phase, 열화학 및 부호 정의
- [validation.md](validation.md): release gate와 사용 금지 조건
- [plan.md](plan.md): 현재 구현 상태와 남은 작업
- [plan_Li_EC_n.md](plan_Li_EC_n.md): Li+(EC)n 3-conformer compatibility workflow
- [geometry_retry.md](geometry_retry.md): legacy shell retry만을 위한 문서
- [decision-log.md](decision-log.md): 날짜가 붙은 역사적 결정 기록
- [test-set.md](test-set.md): benchmark/data provenance와 구조 가용성

실행 option은 코드와 함께 변하므로 문서에 복제한 장문의 option 표보다 다음 명령을
authoritative source로 사용한다.

```bash
python scripts/run_direct_solvation_pipeline.py --help
python scripts/collect_direct_solvation_results.py --help
```

`run_liec_n_pcm.sh`는 `--help` option을 구현하지 않는다. Wrapper option은 파일 상단의
환경변수 목록과 실행 시 기록되는 resolved summary를 확인한다.
