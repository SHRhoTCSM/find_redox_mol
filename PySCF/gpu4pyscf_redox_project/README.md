# GPU4PySCF cluster redox validation

이 프로젝트의 검증 범위는 전해액 **cluster/pair**이고, 허용 전자구조 조건은 다음 두 계열뿐이다.

1. `wB97X-D3BJ/def2-SVPD` geometry + `wB97X-D3BJ/def2-TZVPD` final SPE
2. `B3LYP/6-311++G(d,p)` geometry/SPE

단분자 benchmark는 필수 조건에서 제거했다. cluster/pair만으로 domain case 수는 충분하지만, **논문값이 10개 있다는 사실과 exact Cartesian을 가진 실행 benchmark가 10개 있다는 사실은 다르다.** 현재 multi-Li SMD 11건은 전위의 문헌 target이며 exact source Cartesian이 없어 아직 strict numerical reproduction set이 아니다. 모든 현재 기계 판독 기준은 `validation_data/benchmark_manifest.json`에 있다.

두 실행 lane을 구분한다. `scripts/run_redox_pipeline.py`와 기존 `stage3_vertical_reduction_qm1.py`/`stage4_vertical_oxidation_qp1.py`/`stage5_adiabatic_relaxation.py`는 **legacy schema-v1 electronic-only** lane이다. 반면 canonical `scripts/run_redox_pipeline_v2.py`의 stage 5는 direct implicit-solution Hessian과 RRHO/qRRHO를 실제 계산하고, 필수 reference profile로 reaction ΔG를 기준전극 전위로 변환한다. 일반 v2 driver는 여전히 `single-conformer direct-solution protocol`이다. 다만 Li+(EC)n 디버깅 전용 `run_liec_n_pcm.sh`는 n당 3개 seed를 계산하고, collector가 두 charge state의 sampled minimum을 각각 독립적으로 선택한다. 이는 제공된 3-seed sampling이지, global conformer ensemble/Boltzmann average의 완성을 의미하지는 않는다.

Repository 경계도 고정한다. 이 `PySCF` tree는 direct implicit-solvent 전용이다. Gas optimization/frequency와 Born–Haber thermodynamic cycle은 sibling [PySCF_Born_Haber](../../PySCF_Born_Haber/README.md)에서만 개발하며, direct stage artifact를 cycle component로 암묵 재사용하지 않는다. 현재 sibling은 strict config/DAG/식 scaffold까지이고 PySCF backend는 아직 hard-block 상태다.

아래에서 “electronic-only”, `corrections=false`, `not_computed`라고 적은 기존 설명은 명시적으로 legacy/schema-v1에만 적용된다. Schema-v2 계약과 실행법은 [Schema-v2 direct-solvent pipeline](#schema-v2-direct-solvent-pipeline)을 따른다.

## 문서 지도

- [protocol.md](protocol.md): 관측량·phase 정의, 채택 method, thermodynamic-cycle 식
- [decision-log.md](decision-log.md): 선택·제외 이유와 이번 검토 변경 내역
- [validation.md](validation.md): gate, 허용 범위, 사용 금지 조건
- [test-set.md](test-set.md): 31개 cluster/pair case, 수치, 구조 가용성
- [plan.md](plan.md): direct/Born–Haber repository 경계, 첨부 코드 감사와 데이터셋 활성화 순서
- [PySCF_Born_Haber/plan.md](../../PySCF_Born_Haber/plan.md): gas/frequency/thermodynamic-cycle의 authoritative 구현 계획
- [validation_data/benchmark_cases.csv](validation_data/benchmark_cases.csv): 구조·기준값·계산조건·출처를 case/observable/solvent별 한 행으로 정규화한 41행 audit table
- `README.md`: 전체 scheme, 코드 구조, 실행법, 모든 CLI option

## 방법-용매-테스트셋 호환성

| 실행 lane | 문헌 case | 판정 |
|---|---:|---|
| wB97X-D3BJ/TZVPD + SMD, ε=33.6, EC descriptors | 11 문헌 target(10 usable + LiEC3PF6 charge-ambiguous 1) | exact Cartesian 부재. full cycle 구현 전에는 trend/protocol target이며 strict numerical gate 아님 |
| wB97X-D3BJ/SVPD→TZVPD + SMD | 같은 11 | 허용 production profile이나 geometry level이 달라 paper-exact가 아닌 transfer test |
| wB97X-D3BJ/TZVPD + C-PCM, ε=33.6 | 6 | 조건 일치 subset이 10건 미만; sensitivity lane |
| B3LYP/6-311++G(d,p) + PCM, ε=89.78 | 14 | functional/basis/ε 일치. 논문이 PCM variant/cavity를 생략하여 부분 일치 |
| B3LYP/6-311++G(d,p) + SMD | 0 | 맞는 cluster 문헌셋을 확보하지 못했으므로 paper validation에 사용하지 않음 |

`SMD`와 `PCM`을 사용자가 선택하는 것은 가능하지만, 선택한 lane의 문헌값만 비교해야 한다. PCM 값을 SMD 결과에, 또는 SMD 값을 PCM 결과에 대입하지 않는다.

## 전체 계산 scheme

```mermaid
flowchart TD
    I["cluster/pair case + structure + Q/2S"] --> P["preflight + hashes"]
    P --> ED["PySCF direct-solvent"]
    ED --> S1["equilibrium SMD/PCM opt"]
    S1 --> S2["frontier + fixed-R/relaxed electronic ΔSCF"]
    P --> TC["sibling PySCF_Born_Haber"]
    TC --> GO["state/conformer gas opt"]
    GO --> GF["gas Hessian + RRHO/qRRHO"]
    GO --> GS["gas high-level SP"]
    GO --> SS["same-geometry SMD/PCM SP"]
    GF --> EN["state conformer ensemble"]
    GS --> EN
    SS --> EN
    EN --> REF["standard state + reference calibration"]
    REF --> V["298 K redox potential"]
```

| legacy/schema-v1 stage | 기본 profile | 산출물 |
|---|---|---|
| 1 | wB97X-D3BJ/def2-SVPD, grid 3, SCF `1e-5`, SMD ε=18.5 | Q optimized geometry |
| 2 | wB97X-D3BJ/def2-TZVPD, grid 3, SCF `1e-7`, 같은 solvent | E(Q), HOMO/LUMO |
| 3 | stage-2 equilibrium-continuum Hamiltonian, Q−1 at R(Q) | `EA=E(Q)-E(Q-1)`; true solution vertical이 아님 |
| 4 | stage-2 equilibrium-continuum Hamiltonian, Q+1 at R(Q) | `IP=E(Q+1)-E(Q)`; true solution vertical이 아님 |
| 5 | low 또는 high geometry + stage-2 final Hamiltonian | adiabatic electronic EA/IP; 이 행은 v2 stage 5가 아님 |

기본 ε=18.5는 선택한 문헌셋의 ε=33.6 또는 89.78과 다르다. paper run에는 반드시 override한다.

## Legacy/schema-v1 electronic-diagnostic 검증 실행 플랜

현재 저장소에는 reference XYZ와 runnable metadata fixture가 아직 없다. 따라서 manifest/unit PASS만으로 “PySCF 계산이 맞다”고 주장하지 않고 다음 세 층을 순서대로 통과시킨다. direct-solution frequency는 schema-v2 stage 5에 구현되어 있지만, gas-cycle/conformer/reference-electrode 구현 순서는 [plan.md](plan.md)를 따른다.

1. **정적 계약:** manifest/CSV 일치, Q/2S, CLI, energy 부호와 resume/signature unit test
2. **실계산:** legacy/schema-v1 작은 domain pair/cluster의 stage 1→2→3→5, 반복성 및 CPU/GPU fixed-geometry parity
3. **문헌 회귀:** 구조 provenance가 확보된 set에서 method-matched trend/수치 비교; thermal/reference 구현 전에는 절대 전위 비교 금지

### 1. 입력 구조 준비

pilot은 `LiEC1`, `LiEC3PF6`, `Li2EC4` 세 조성을 쓴다. 단분자 대신 가장 작은 domain pair인 LiEC1이 SCF/geometry smoke 역할을 한다.

```text
validation_runs/wb97x_smd_pilot/
├── input.csv
└── inputs/
    ├── xyz/
    │   ├── smd_liec1_e1_seed01.xyz
    │   ├── smd_liec3pf6_e1_seed01.xyz
    │   └── smd_li2ec4_e1_seed01.xyz
    └── metadata/
        ├── smd_liec1_e1_seed01.json
        ├── smd_liec3pf6_e1_seed01.json
        └── smd_li2ec4_e1_seed01.json
```

- exact paper Cartesian은 현재 공개되지 않았으므로 `paper_exact_geometry=false`로 둔다.
- 조성마다 최소 3개 ligand orientation/coordination seed를 만들고 source record와 XYZ SHA-256을 저장한다.
- XYZ 단위는 Å, fragment atom index는 0-based이며 모든 원자를 중복 없이 포함한다.
- LiEC3PF6 metadata는 반드시 `reference_charge=0`, `reference_spin=0`, `reduction={charge:-1, spin:1}`로 쓴다. manifest는 driver input이 아니므로 metadata에도 직접 적어야 한다.
- 구조 status와 권장 local filename은 `benchmark_cases.csv`에서 확인한다. 이 audit CSV는 driver의 `--input-csv`가 아니다.

driver용 `input.csv`는 다음 별도 형식이다. 경로는 이 CSV가 있는 디렉터리를 기준으로 해석된다.

```csv
metadata_file,cluster_file
inputs/metadata/smd_liec1_e1_seed01.json,inputs/xyz/smd_liec1_e1_seed01.xyz
inputs/metadata/smd_liec3pf6_e1_seed01.json,inputs/xyz/smd_liec3pf6_e1_seed01.xyz
inputs/metadata/smd_li2ec4_e1_seed01.json,inputs/xyz/smd_li2ec4_e1_seed01.xyz
```

구체적인 metadata 예시는 [test-set.md](test-set.md)의 “초기 구조 준비”를 따른다.

### 2. 환경 및 dry-run gate

`wb97x-d3bj`는 설치 환경에서 D3BJ dispersion shortcut이 실제로 활성화되는지 먼저 확인한다.

```bash
python -c "import pyscf, gpu4pyscf, geometric, pyscf.dispersion, numpy; print(pyscf.__version__, gpu4pyscf.__version__, numpy.__version__)"
python -c "from pyscf import gto,dft; m=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='sto-3g'); mf=dft.RKS(m,xc='wb97x-d3bj'); print(mf.xc,mf.nlc,mf.disp)"
pytest -m unit
python scripts/validations/validate_benchmark_manifest.py --method-profile wb97x_tzvpd_paper --solvent-model smd
python scripts/run_redox_pipeline.py --input-csv validation_runs/wb97x_smd_pilot/input.csv --project-root validation_runs/wb97x_smd_pilot --stages 1 --device gpu --xc wb97x-d3bj --basis def2-tzvpd --solvent-model smd --solvent-eps 33.6 --dry-run
```

현재 `smoke/integration/gpu` pytest marker에는 실제 계산 test가 아직 없다. 따라서 `pytest -m smoke`가 계산 정확도의 증거라고 보고해서는 안 되며, pilot을 고정 fixture로 만든 뒤 다음 세 테스트를 추가해야 한다.

- fixed-geometry CPU SCF/ΔSCF smoke
- LiEC1 또는 LiEC3PF6 stage 1→2→3→5 integration
- 같은 fixed geometry의 CPU/GPU energy parity (`목표 1e-7 Ha`, 최대 `1e-6 Ha`)

### 3. pilot 계산

reduction 검증에는 불필요한 oxidation stage 4를 돌리지 않고 `1,2,3,5`만 실행한다.

```bash
python scripts/run_redox_pipeline.py \
  --input-csv validation_runs/wb97x_smd_pilot/input.csv \
  --project-root validation_runs/wb97x_smd_pilot \
  --stages 1,2,3,5 \
  --device gpu \
  --xc wb97x-d3bj \
  --basis def2-tzvpd \
  --solvent-model smd \
  --solvent-eps 33.6 \
  --vertical-reduction-fraction 1.0 \
  --adiabatic-mode reduction \
  --adiabatic-source vertical \
  --adiabatic-fraction 1.0 \
  --adiabatic-opt-level high \
  --stop-on-error

python scripts/validations/validate_redox_outputs.py \
  --project-root validation_runs/wb97x_smd_pilot \
  --all --require-stages 1,2,3,5r \
  --output-prefix validation/pilot_report
```

첫 검사는 `--strict-warnings` 없이 수행해 warning 원인을 분류한다. 각 result JSON에서 optimization/SCF convergence, Q/2S, `integrity.intact`, `fragment_warnings`, spin contamination, stage 2/3/5 method signature와 SMD descriptor를 확인한다. 현재 output validator가 integrity/fragment warning을 자동 hard gate하지 않으므로 이 두 항목은 수동 판정이 필요하다.

같은 명령을 한 번 더 실행해 `skipped_current`가 되는지 확인한다. 독립 반복/CPU 실행은 `--force`로 기존 증거를 덮어쓰지 말고 별도 project root에 둔다. pilot 통과 후 동일 조건으로 primary 11개 조성×최소 3 seeds를 실행하며, LiEC3PF6의 0.33 V는 charge ambiguity가 해소될 때까지 absolute error에서 제외한다.

### 4. gas-phase 및 redox-potential 판단

- 현재 direct-SMD/PCM electronic EA, geometry, LUMO 및 bookkeeping 검증에는 gas 계산이 필요하지 않다.
- 298 K **redox potential**은 두 일관된 경로로 계산할 수 있다. (1) 각 charge state를 용액 Hamiltonian에서 최적화하고 solution Hessian/열보정을 쓰는 direct-solution 경로, (2) gas 열화학과 동일 geometry/state의 continuum solvation free-energy 차이를 조립하는 Born–Haber 경로다. Born–Haber는 유일한 정의가 아니며, solution Hessian을 gas Hessian+solvation SP로 바꾸는 실용적 대안이다.
- 어느 경로든 charge state별 conformer sampling, 동일 electronic root 확인, standard state, reference-electrode calibration이 필요하다. 서로 다른 geometry/열보정/continuum/reference를 섞은 두 결과가 수치적으로 같아야 한다고 가정하지 않는다.
- `scripts/stage5_direct_solution_thermochemistry.py`는 direct-solution 경로를 구현한다. `ε=1`을 gas 대용으로 사용하지 않으며, 논문의 gas-energy cycle·C-PCM·FeCp+/0 보정을 그대로 재현한 결과로 부르지 않는다.

## Method별 실행 명령

### wB97X-D3BJ/SMD nominal paper electronic-method run

nominal paper electronic profile의 geometry basis도 TZVPD이므로 `--basis def2-tzvpd`로 stage 1/2/5-low를 모두 override한다. source의 geometry phase가 문서 내부에서 모호하고 Cartesian이 없으므로 full paper-exact run이라고 부르지 않는다.

```bash
python scripts/validations/validate_benchmark_manifest.py \
  --method-profile wb97x_tzvpd_paper --solvent-model smd

python scripts/run_redox_pipeline.py \
  --metadata-dir inputs/metadata \
  --project-root validation_runs/wb97x_tzvpd_smd_full \
  --stages 1,2,3,5 \
  --device gpu \
  --xc wb97x-d3bj \
  --basis def2-tzvpd \
  --solvent-model smd \
  --solvent-eps 33.6 \
  --vertical-reduction-fraction 1.0 \
  --adiabatic-mode reduction \
  --adiabatic-source vertical \
  --adiabatic-fraction 1.0 \
  --adiabatic-opt-level high \
  --stop-on-error
```

이 명령은 electronic/SMD method를 맞추지만 논문의 gas-geometry thermodynamic cycle, harmonic thermal term, FeCp+/0 calibration을 아직 재현하지 않는다.

### wB97X-D3BJ/C-PCM subset

```bash
python scripts/validations/validate_benchmark_manifest.py \
  --method-profile wb97x_tzvpd_paper --solvent-model pcm

python scripts/run_redox_pipeline.py \
  --metadata-dir inputs/metadata \
  --project-root validation_runs/wb97x_tzvpd_cpcm \
  --stages 1,2,3,5 \
  --xc wb97x-d3bj \
  --basis def2-tzvpd \
  --solvent-model pcm \
  --pcm-method C-PCM \
  --pcm-eps 33.6 \
  --pcm-lebedev-order 29 \
  --vertical-reduction-fraction 1.0 \
  --adiabatic-mode reduction \
  --adiabatic-source vertical \
  --adiabatic-fraction 1.0 \
  --adiabatic-opt-level high \
  --stop-on-error
```

manifest validator가 최소 10건 조건에서 실패하는 것이 정상이다. 동일 조건의 공개 문헌 case가 현재 6건뿐이기 때문이다.

### B3LYP/PCM cluster regression

```bash
python scripts/validations/validate_benchmark_manifest.py \
  --method-profile b3lyp_6311ppgdp --solvent-model pcm

python scripts/run_redox_pipeline.py \
  --metadata-dir inputs/metadata \
  --project-root validation_runs/b3lyp_pcm_14 \
  --stages 1,2 \
  --xc b3lyp \
  --basis "6-311++G(d,p)" \
  --solvent-model pcm \
  --pcm-method IEF-PCM \
  --pcm-eps 89.78 \
  --pcm-lebedev-order 29 \
  --stop-on-error
```

논문은 “PCM”만 적고 variant/cavity를 공개하지 않았으므로 `IEF-PCM`은 합리적인 실행값이지 exact Gaussian reproduction의 증거가 아니다. 비교 대상도 Table 1의 KS LUMO와 구조 motif이며 EA/전위가 아니다.

Li+(EC)5 fragment metadata/XYZ에서 Li+(EC)1–4 local seed를 만들 때는
[`validation_test_ami.py`](validation_test_ami.py)를 사용한다. 이 도구는 가능한
30개 retained-EC subset을 stage 1/2로 먼저 screen하고, 선택된 구조에만 v2
stage 3–5를 실행한다. 사용법과 산출물 계약은 [test-set.md](test-set.md)의
`validation_test_ami.py` 절에 있다. 논문 Table 1 LUMO와 sourced-profile 기반
계산 전위는 `comparison.csv`의 서로 다른 열에 저장되며 상호 환산하지 않는다.

## solvent 일관성 확인

각 stage 계산 로그에는 다음 block이 자동 기록된다.

```text
=== REDOX_EFFECTIVE_METHOD_BEGIN ===
{
  "event": "REDOX_EFFECTIVE_METHOD",
  "method_signature": "...",
  "device": "gpu",
  "method": {
    "xc": "wb97x-d3bj",
    "basis": "def2-tzvpd",
    "solvent_model": "smd",
    "solvent_eps": 33.6,
    "smd_descriptors": [1.415, 1.415, 0.0, 0.735, 20.2, 33.6, 0.0, 0.0]
  },
  "solvent_runtime": {"class": "...", "eps": 33.6, "vdw_scale": "..."},
  "software_versions": {
    "pyscf": {"distribution": "pyscf", "version": "..."},
    "gpu4pyscf": {"distribution": "gpu4pyscf-cuda12x", "version": "..."}
  }
}
=== REDOX_EFFECTIVE_METHOD_END ===
```

- stage별 scientific log: `results_stage*/.../logs/*.log`
- driver가 실제 실행한 전체 command: `pipeline/logs/*/*.log` 첫 줄
- machine-readable method와 동일 signature: 각 result JSON의 `method*`/`method_signature*`
- execution provenance: 각 result JSON과 log block의 `software_versions`, `device`
- 전체 resolved option: `pipeline/pipeline_summary.json`

stage 3/4/5는 stage 2와 resolved signature가 다르면 energy subtraction 전에 실패한다. signature에는 XC, basis, grid, SCF threshold, SMD 전체 descriptor 또는 PCM method/ε/Lebedev가 포함된다. software version은 `--python` subprocess와 driver interpreter가 다를 수 있으므로 Hamiltonian signature에는 넣지 않고 각 result JSON과 scientific log에 distribution 이름과 함께 별도 기록한다. driver는 시작할 때 실제 `--python`을 probe하며, 기본 `--stages all` resume에서는 version 또는 CPU/GPU backend가 달라진 구 stage를 자동 무효화하고 upstream부터 다시 계산한다. downstream-only 부분 실행에서는 upstream과 version/backend가 다르면 hard failure다. runtime block은 backend가 실제 노출하는 cavity scale, probe radius, discretization, solver tolerance도 기록한다. 다만 논문이 cavity/radii를 공개하지 않았다면 로그가 완전해도 논문과의 exact match를 증명할 수는 없다.

기존 method-schema v3 이하 JSON은 재사용하지 않고 다시 계산한다.

### 현재 계산 정보가 저장되는 위치

| 정보 | 현재 위치 | 판정 |
|---|---|---|
| 원 입력 구조·Q/2S·fragment | 사용자 metadata JSON과 XYZ | metadata가 실제 실행 state를 결정하며 benchmark manifest는 driver input이 아님 |
| 실행 명령 | `pipeline/logs/*/*.log` 첫 줄, `pipeline/pipeline_summary.json` | CLI override를 포함한 실제 subprocess command 확인 |
| resolved XC/basis/grid/solvent | 각 stage result JSON의 `method*`, `method_signature*`; scientific log의 `REDOX_EFFECTIVE_METHOD` block | energy subtraction 전 cross-stage exact compare |
| charge/spin/backend/version | result JSON의 `state`, `device`, `software_versions`; 같은 log block | upstream과 불일치하면 재계산 또는 hard failure |
| geometry provenance | input/optimized geometry SHA-256, stage result의 upstream path | stage 1–4는 아직 fixed tag path; v2 stage-5 state artifact는 identity-addressed path 사용 |
| SCF/optimization/energy | stage result JSON과 stage scientific log | electronic-only correction flags를 함께 확인 |
| frequency/qRRHO | v2 state JSON의 `thermal_protocol`, `thermal_signature`, signed frequencies, RRHO/qRRHO와 checksum-linked NPZ | schema-v2 stage 5에서 계산; legacy/schema-v1은 `not_computed` |
| conformer/reference | conformer는 `false`; v2 reference는 profile path/SHA/signature와 전위식 | conformer 미적용, reference profile 필수 |

현재 method log는 요청된 `xc="wb97x-d3bj"`와 runtime `mf.xc/mf.nlc/mf.disp`를 구분해 기록한다. Stage 5는 GPU4PySCF Hessian class/version과 성분별 provenance를 기록한다. Backend 내부 SMD CDS와 D3/D3BJ 성분만 허용되며 D4, project/full numerical Hessian 및 fallback은 실행 전에 차단한다.

thermodynamic-cycle 구현 뒤에는 gas/solution energy, Hessian, thermochemistry, ensemble 및 calibration을 하나의 mutable JSON에 합치지 않는다. 각 계산은 immutable artifact로 저장하고 `cycle_result.json`이 artifact ID와 coefficient/sign/unit을 참조한다.

## 코드 구조

```text
gpu4pyscf_redox_project/
├── scripts/
│   ├── redox_common.py
│   ├── redox_thermo.py
│   ├── run_redox_pipeline.py
│   ├── stage1_optimize_reference_q.py
│   ├── stage2_frontier_screen_q.py
│   ├── stage3_vertical_reduction_qm1.py
│   ├── stage4_vertical_oxidation_qp1.py
│   ├── stage5_adiabatic_relaxation.py
│   ├── make_spin_density_cube.py
│   └── validations/
│       ├── validate_redox_outputs.py
│       ├── validate_benchmark_manifest.py
│       ├── compare_ec_bending.py
│       └── ec_plane_angle_comparison.py
├── validation_data/
│   ├── benchmark_manifest.json
│   └── benchmark_cases.csv
├── tests/unit/
├── plan.md
├── protocol.md
├── decision-log.md
├── validation.md
└── test-set.md
```

`scripts/validations/run_redox_pipeline.py`와 `scripts/validations/stage5_adiabatic_relaxation.py`는 stale copy이므로 실행하지 않는다. root의 `calc_homo_lumo_v3.py`도 open-shell에 RKS를 쓰는 legacy 경로여서 검증 계산에 사용하지 않는다.

현재 구조는 stage 1–5의 선형 electronic workflow에는 적절하다. atomic JSON write, geometry/method hash, resolved solvent signature, software/backend provenance와 resume hard gate를 이미 갖는다. 이 부분은 신규 구현에서 재사용한다.

현재 `results_stage*`는 tag 기반 고정 경로여서 같은 tag 재실행이 이전 결과를 바꿀 수 있고, catalog ID도 conformer/task/upstream artifact를 충분히 표현하지 못한다. gas/frequency를 단순 stage 6–8로 덧붙이지 않고 `artifacts/<task_type>/<task_id>/<attempt_id>/`의 immutable DAG로 먼저 이관한다. 기존 stage 경로는 최신 artifact를 가리키는 compatibility pointer로만 남긴다. 상세 schema와 migration 순서는 [plan.md](plan.md)의 Phase 1을 따른다.

## 입력 metadata 계약

| 의미 | 허용 key/형식 |
|---|---|
| XYZ | `xyz_path`, `file`, 또는 `xyz` |
| reference charge Q | `reference_charge`, `cluster_charge`, 또는 `charge` |
| reference spin `2S` | `reference_spin`, `spin`, 또는 `neutral_spin` |
| reduction | `reduction.charge`, `reduction.spin`; 기본 Q−1/parity spin |
| oxidation | `oxidation.charge`, `oxidation.spin`; 기본 Q+1/parity spin |
| 식별자 | `tag` |
| fragments | `fragments[].fragment_id/name/atom_indices`; `atom_ids`, `indices`, `atoms`, `start_atom/end_atom`도 허용 |

자동 spin은 전자수 parity로 0 또는 1만 정한다. ground-state 탐색이 아니므로 검증 metadata에는 각 charge state의 `2S`를 명시한다.

root `03.run_dft_pyscf.sh`는 `STAGES`, `ADIABATIC_MODE`, `ADIABATIC_OPT_LEVEL`, `XC`, `BASIS`, `SOLVENT_MODEL`, `SOLVENT_EPS`, `PCM_METHOD`, `PCM_EPS`, `PCM_LEBEDEV_ORDER` 환경변수를 받는다. 기본은 all stages, wB97X composite, SMD ε=33.6이다. `BASIS=def2-tzvpd`를 줘야 wB97X paper geometry level이 된다.

## Main driver의 모든 argument

| argument | 기본값 | 의미 |
|---|---:|---|
| `--input-csv` | 없음 | `metadata_file,cluster_file` CSV; 지정 시 metadata scan 대신 사용 |
| `--metadata-dir` | `<project-root>/inputs/metadata` | metadata directory |
| `--metadata-glob` | `**/*.json` | metadata recursive glob |
| `--project-root` | CSV directory 또는 코드 project | inputs/results/pipeline root |
| `--stages` | `all` | `all` 또는 `1,2,3` |
| `--device` | `gpu` | `gpu`/`cpu`; 한 energy-difference chain에서 혼용 금지 |
| `--python` | 현재 interpreter | stage subprocess interpreter; 시작 시 version provenance를 probe해 resume 판정에 사용 |
| `--solvent-eps` | 없음 | SMD ε; PCM에서는 `--pcm-eps` 우선 |
| `--frontier-window` | `3` | HOMO/LUMO 양쪽 저장 orbital 수 |
| `--xc` | stage 상수 | stage 1/2 및 stage5-low XC override |
| `--basis` | stage 상수 | stage 1/2 및 stage5-low basis override |
| `--solvent-model` | `smd` | `smd`/`pcm`; 모든 stage에 전달 |
| `--pcm-method` | `IEF-PCM` | PCM variant |
| `--pcm-eps` | `20.0` | PCM dielectric |
| `--pcm-lebedev-order` | `29` | PCM cavity Lebedev order |
| `--no-trajectory` | false | stage 1/5 trajectory 저장 중지 |
| `--vertical-reduction-fraction` | `1.0` | stage 3 LUMO-ranked fraction |
| `--vertical-reduction-top-n` | 없음 | stage 3 최대 수; fraction보다 우선 |
| `--lumo-max` | 없음 | reduction LUMO cutoff, eV |
| `--vertical-oxidation-fraction` | `1.0` | stage 4 HOMO-ranked fraction |
| `--vertical-oxidation-top-n` | 없음 | stage 4 최대 수; fraction보다 우선 |
| `--homo-min` | 없음 | oxidation HOMO cutoff, eV |
| `--adiabatic-mode` | `safe` | `safe`/`reduction`/`oxidation`/`both`/`none` |
| `--adiabatic-fraction` | `0.05` | mode별 stage 5 fraction |
| `--adiabatic-top-n` | 없음 | mode별 stage 5 최대 수 |
| `--adiabatic-ea-min` | 없음 | vertical-source reduction cutoff |
| `--adiabatic-ip-max` | 없음 | vertical-source oxidation cutoff |
| `--adiabatic-opt-level` | `low` | `low` 또는 stage-2 `high` geometry |
| `--adiabatic-source` | `frontier` | `frontier` 또는 `vertical` ranking |
| `--force` | false | current output도 재계산 |
| `--allow-extreme-charge` | false | anion 추가 환원/cation 추가 산화 허용 |
| `--dry-run` | false | command만 생성 |
| `--stop-on-error` | false | 첫 subprocess error에서 중지 |
| `--max-jobs-per-stage` | 없음 | skip/filter 후 stage별 상한; ≤0은 무제한 |

## Direct stage와 검증 도구의 모든 argument

| script | positional | 모든 option |
|---|---|---|
| `stage1_optimize_reference_q.py` | `metadata_json` | `--output-dir`, `--device`, `--solvent-eps`, `--maxsteps`, `--xc`, `--basis`, `--solvent-model`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order`, `--no-trajectory` |
| `stage2_frontier_screen_q.py` | `opt_json` | `--output-dir`, `--device`, `--solvent-eps`, `--window`, `--xc`, `--basis`, `--solvent-model`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order` |
| `stage3_vertical_reduction_qm1.py` | `frontier_json` | `--output-dir`, `--device`, `--charge`, `--spin`, `--solvent-model`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order`, `--allow-extreme-charge` |
| `stage4_vertical_oxidation_qp1.py` | `frontier_json` | `--output-dir`, `--device`, `--charge`, `--spin`, `--solvent-model`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order`, `--allow-extreme-charge` |
| `stage5_adiabatic_relaxation.py` | `frontier_json` | `--output-dir`, `--mode`, `--device`, `--opt-level`, `--charge`, `--spin`, `--maxsteps`, `--xc`, `--basis`, `--initial-geometry`, `--solvent-model`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order`, `--no-trajectory`, `--allow-extreme-charge` |
| `make_spin_density_cube.py` | `stage5_json` | `--device`, `--output-cube`, `--resolution-bohr`, `--margin-bohr`, `--energy-tolerance-hartree` |
| `validate_redox_outputs.py` | 없음 | `--project-root`, 반복 `--tag`, `--all`, `--require-stages`, `--energy-tolerance-hartree`, `--energy-tolerance-ev`, `--spin-tolerance`, `--gradient-warn`, `--large-relaxation-ev`, `--output-prefix`, `--strict-warnings` |
| `validate_benchmark_manifest.py` | 없음 | `--manifest`, `--minimum-cases`, `--method-profile`, `--solvent-model` |
| `compare_ec_bending.py` | `reference_xyz target_xyz` | `--output-prefix` |
| `ec_plane_angle_comparison.py` | `reference_xyz target_xyz` | `--output-prefix` |

## Root legacy/수집 script argument

아래는 CLI 누락 방지용 목록이다. legacy DFT 결과를 main validation에 사용하지 않는다.

| script | arguments |
|---|---|
| `preprocess_fragment_v3.py` | positional `xyz` |
| `preprocess_cluster_radius_batch.py` | `--source-dir`, `--output-dir`, `--limit` |
| `run_index_cluster_fragments.py` | `--input-dir`, `--output-dir`, `--pattern`, `--plot-frames`, `--plot-metric`, `--dpi`, `--over-threshold-percent` |
| `index_cluster_fragments.py` | positional `input_dir`; `--output-dir`, `--pattern`, `--recursive`, `--fragment-order`, `--frames-per-bin`, `--plot-metric`, `--top-n`, `--dpi` |
| `carbonyl_li_representative_dedup.py` | `--input-csv`, `--output-csv`, `--center-name`, `--carbonyl-bond-cutoff` |
| `run_parallel_16.py` | `--source-dir`, `--output-dir`, `--limit`, `--workers`, `--device`, `--solvent-eps` |
| `calc_homo_lumo_v3.py` | positional `xyz`; `--charge`, `--spin`, `--ea-charge`, `--ea-spin`, `--ip-charge`, `--ip-spin`, `--solvent-eps`, `--dft-preset`, `--no-adiabatic`, `--device`, `--output-dir`, `--tag` |
| `li_ec4_homolumo.py` | optional positional `xyz`; `--frame`, `--cluster-dir`, `--device`, `--threads` |
| `collect_frontier_and_plot.py` | `--results-root`, `--csv-name`, `--datasets`, `--combined-csv`, `--plot`, `--include-gap`, `--dpi` |
| `collect_vertical_and_plot.py` | `--results-root`, `--csv-name`, `--datasets`, `--mode`, `--combined-csv`, `--plot`, `--dpi` |
| `collect_adiabatic_and_plot.py` | `--results-root`, `--csv-name`, `--datasets`, `--mode`, `--combined-csv`, `--plot`, `--dpi` |

## Schema-v2 direct-solvent pipeline

조성 독립적 manifest, MISPR/Custodian-style typed retry handlers, FORCE generation,
GPU-aware parallel scheduling, Stage-4 in-process radical artifacts, automatic
frequency-flattening reroute 및 generic collector는
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)에 정리되어 있다.
`run_liec_n_pcm.sh`는 이 generic runner의 Li+(EC)n input-preparation compatibility
wrapper이며, 계산 stage와 retry handler 자체는 EC나 Li 조성을 가정하지 않는다.

`scripts/run_redox_pipeline_v2.py` is the canonical entry point for the new
stage numbering. The legacy driver and legacy stage-3/4/5 scripts are retained
only for reproducibility and are not called by the v2 driver.

| stage | canonical script | output |
|---|---|---|
| 1 | `stage1_optimize_reference_q.py` | `results_v2/stage1` |
| 2 | `stage2_frontier_screen_q.py` | `results_v2/stage2` |
| 3 | `stage3_fixed_geometry_redox.py --direction reduction|oxidation` | `results_v2/stage3/<direction>` |
| 4 | `stage4_adiabatic_relaxation.py --direction reduction|oxidation` | `results_v2/stage4/<direction>` |
| 5 | `stage5_direct_solution_thermochemistry.py` | identity-addressed `results_v2/stage5/states/<tag>/<state>/<artifact-id>` and terminal `results_v2/stage5/<direction>` |

The v2 driver requires `--thermal-model rrho|qrrho|both` and a strict
`--reference-profile-json`. The profile supplies the sourced absolute
reference-electrode potential and the explicit project qRRHO convention; no
numerical calibration or manual rotor inertia is inferred. qRRHO is applied as
post-processing to PySCF harmonic frequencies, with each state's isotropic
rotor inertia calculated as `trace(principal moments)/3`.

PySCF itself supplies the analytic Hessian, projected harmonic frequencies and
raw ideal-gas RRHO terms, but not qRRHO. The project postprocessor implements
the Grimme entropy interpolation. The PySCF-native validation workflow in
[Precision Chemistry 2026](https://doi.org/10.1021/prechem.5c00258) uses raw
PySCF RRHO and therefore validates that branch, not qRRHO. The multi-Li ORCA 6
paper does not report its qRRHO flags; its qRRHO profile is explicitly labelled
`paper_inferred_not_explicit` from ORCA defaults rather than `paper_exact`.

Project-level or full numerical Hessians, displaced-geometry fallbacks, and
CPU/semi-analytical Hessians are forbidden. Stage 5 calls the GPU4PySCF
`mf.Hessian().kernel` API and accepts gas, IEF-PCM, or SMD under capability
policy `bench_mf_hessian_internal_component_fd_v2`. The backend may internally
finite-difference only the named SMD CDS and active D3/D3BJ dispersion
components. Their component names, backend displacement (SMD CDS `1e-4` bohr;
D3 `1e-5` bohr), tensor evidence and assembly residual are recorded. D4 is
outside the audited allowlist and fails closed. Any
unknown component or fallback is a hard failure; the total Hessian must not be
described as “fully analytic” when an allowed component was differenced.

The recommended composite production lane remains
`B3LYP/6-311++G(d,p)` geometry/thermal plus
`wB97X-D3BJ/def2-TZVPD` final electronic energy. An all-wB97X-D3BJ thermal
pilot is contract-valid when its D3 component evidence passes, but it is a
separate, more expensive sensitivity lane rather than silently equivalent to
the composite protocol.

Here, “bench-compatible” is deliberately limited to the SCF construction,
explicit grids, density fitting, solvent attachment order, Hessian API,
`auxbasis_response=2`, and PySCF RRHO conditions copied from `bench_code`.
Stages 1/4 still use geomeTRIC rather than the bench code's Sella optimizer, so
optimized structures are not claimed to be optimizer-identical bench replays.

### Density-fitting/direct-SCF invariant

GPU4PySCF density fitting and the direct-SCF J/K builder are mutually exclusive
execution modes. The shared `redox_common.make_mf()` factory therefore enforces
the following invariant for gas, PCM, and SMD calculations:

```text
density_fitting = true  -> direct_scf = false
density_fitting = false -> direct_scf = true
```

Do not set `mf.direct_scf = True` unconditionally after `mf.density_fit()`.
GPU4PySCF's DF `get_veff()` rejects that combination, including when it is
reached through a geomeTRIC gradient scanner. Canonical stages 1--5 must create
SCF objects only through `make_mf()` and must not override `direct_scf` locally.
The unit suite checks both the runtime invariant and the stage 1--5 construction
paths so that this failure cannot be silently reintroduced.

`run_redox_pipeline_v2.py`의 전체 option은 다음과 같다. Stage 5가 포함될 때
`--thermal-model`, `--reference-profile-json` 및 해당 backend/model의 필수 option을
명시해야 하며, 현재 동일 thermal Hamiltonian 계약 때문에
`--adiabatic-opt-level low`만 허용된다.

| 분류 | option |
|---|---|
| 입력/경로 | `--input-csv`, `--metadata-dir`, `--metadata-glob`, `--project-root`, `--stages`, `--python` |
| 전자구조/용매 | `--device`, `--frontier-window`, `--opt-xc`, `--opt-basis`, `--final-xc`, `--final-basis`, `--solvent-model`, `--solvent-eps`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order` |
| 방향/최적화 | `--direction-mode`, `--stage3-direction-mode`, `--stage4-direction-mode`, `--stage5-direction-mode`, `--adiabatic-opt-level`, `--no-trajectory`, `--allow-extreme-charge`, `--allow-fragmented-target` |
| thermal/Hessian | `--thermal-model`, `--thermal-phase gas|pcm|smd`, `--reference-profile-json`, `--temperature-k`, `--pressure-pa`, `--max-center-gradient-au`, `--max-hessian-antisymmetry` |
| qRRHO | profile의 `thermal_qrrho`; CLI 수동 inertia/parameter option 없음 |
| 실행 제어 | `--force`, `--dry-run`, `--stop-on-error` |

```bash
python scripts/run_redox_pipeline_v2.py \
  --input-csv validation_runs/composite_pcm_pilot/input.csv \
  --project-root validation_runs/composite_pcm_pilot \
  --stages all --direction-mode safe \
  --device gpu --solvent-model pcm --thermal-phase pcm \
  --opt-xc b3lyp --opt-basis '6-311++g(d,p)' \
  --final-xc wb97x-d3bj --final-basis def2-tzvpd \
  --pcm-method IEF-PCM --pcm-eps <sourced-epsilon> \
  --pcm-lebedev-order <validated-order> \
  --thermal-model both \
  --reference-profile-json profiles/<sourced-reference>.json
```

The shipped PCM and SMD `INVALID_TEMPLATE` profiles are intentionally
non-runnable. Copy the model-matched template and replace the absolute
potential, electrode label, citation/locator, solvent/electrolyte identity,
model-specific parameters, Lebedev order and cavity definition with sourced values. Merely
filling the number while leaving an `INVALID_TEMPLATE` placeholder is rejected.
The profile temperature/pressure and exact PCM fields must match the resolved
stage-5 thermal method. Each state JSON also records `solvent_runtime`
(`method`, `eps`, `lebedev_order`, radii-table/default and available cavity
scalars); the profile's sourced cavity description must be audited against that
record because the current CLI does not expose custom radii tables. Stage 5 reports
both `reaction_delta_g_eV_by_model` and
`electrode_potential_V_by_model`; for `thermal_model=both` it does not
silently select a scalar primary model.

`cavity_definition` is mandatory sourced provenance, not a runtime
machine-equality gate: GPU4PySCF does not expose a canonical string that can be
compared with the profile text. PCM/SMD numerical fields are machine-gated;
the cavity/radii claim must be manually audited against `solvent_runtime`.

`--thermal-phase` must equal the upstream `--solvent-model`; mixed gas/solution
assembly is rejected. PCM and SMD terminal artifacts report profile-calibrated
electrode potentials only when profile applicability exactly matches that
solution model. A gas terminal still requires the profile to bind temperature,
pressure and RRHO/qRRHO provenance, but reports only gas reaction ΔG:
`electrode_potential_V*` and `reference_electrode_calibration` are `null`.
This direct-repository gas diagnostic is not a Born–Haber cycle and must not be
scored as reproduction of a paper gas-frequency-plus-solvation workflow.

```bash
python scripts/validations/validate_redox_outputs_v2.py \
  --results-root validation_runs/composite_pcm_pilot/results_v2 \
  --tag <tag> --direction reduction
```

각 state JSON은 frequency NPZ의 SHA-256을 저장하고 terminal stage-5 JSON은 두
state JSON의 SHA-256을 저장한다. checksum 또는 artifact identity가 다르면 resume와
validator는 해당 결과를 current/valid로 인정하지 않는다. `test_v2.sh`는 같은 v2
driver를 호출하는 fail-closed wrapper이며 method/solvent/direction/thermal/Hessian
환경변수를 모두 명시하지 않으면 실행 전에 중단한다.

## 검증 실행

```bash
python scripts/validations/validate_benchmark_manifest.py
pytest -m unit
python scripts/validations/validate_redox_outputs_v2.py \
  --results-root validation_runs/wb97x_pcm_pilot/results_v2 \
  --tag <tag> --direction reduction
```

실제 pilot XYZ/metadata와 계산 결과가 있어야 마지막 명령이 의미가 있다. V2 validator의 PASS는 checksum, analytic-Hessian/backend provenance, thermal/profile 조건, Gibbs 식과 기준전극 부호식의 내부 일관성을 뜻한다. 논문 정확도나 conformer completeness를 대신 증명하지는 않는다. 상세 gate는 [validation.md](validation.md)를 따른다.
