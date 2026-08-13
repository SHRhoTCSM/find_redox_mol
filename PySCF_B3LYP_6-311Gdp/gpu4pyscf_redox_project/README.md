# GPU4PySCF Redox Screening Project

이 프로젝트는 각 클러스터의 원래 총전하를 **기준 전하상태 Q**로 정의합니다.
`Q=0`을 뜻하는 `neutral`이라는 표현은 사용하지 않습니다.

## 폴더 구조

```text
gpu4pyscf_redox_project/
├── inputs/
│   ├── metadata/                 # preprocess JSON
│   └── xyz/                      # 원본 XYZ
├── scripts/
│   ├── redox_common.py           # 공통 설정/SMD/입출력/RKS·UKS
│   ├── stage1_optimize_reference_q.py
│   ├── stage2_frontier_screen_q.py
│   ├── stage3_vertical_reduction_qm1.py
│   ├── stage4_vertical_oxidation_qp1.py
│   ├── stage5_adiabatic_relaxation.py
│   └── run_redox_pipeline.py
├── results_stage1/
│   ├── json/
│   ├── xyz/
│   └── logs/
├── results_stage2/
│   ├── json/
│   └── logs/
├── results_stage3/
│   ├── json/
│   └── logs/
├── results_stage4/
│   ├── json/
│   └── logs/
├── results_stage5/
│   ├── reduction/{json,xyz,logs}/
│   └── oxidation/{json,xyz,logs}/
└── pipeline/
    ├── logs/
    └── pipeline_summary.json
```

## 단계별 계산 수준

| 단계 | 내용 | 계산 수준 |
|---|---|---|
| 1 | 기준 상태 Q 구조 최적화 | PBE-D3BJ/def2-SVP, SMD(EC), grid 3, SCF 1e-7 |
| 2 | Q frontier + 재사용할 E_Q(R_Q) | 구조 최적화 없이 SPE wB97X-D3BJ/def2-SVPD, SMD(EC), grid 3, SCF 1e-8 | 구조최적화 안함
| 3 | 고정 R_Q에서 Q-1 에너지 및 vertical EA | Stage 2와 동일, Q 에너지 재사용 | Stage 2의 결과값 사용 |
| 4 | 고정 R_Q에서 Q+1 에너지 및 vertical IP | Stage 2와 동일, Q 에너지 재사용 | Stage 2의 결과값 사용 |
| 5 | Q-1/Q+1 완화 후 adiabatic EA/IP | 구조 최적화 기본(low): PBE-D3BJ/def2-SVP, -opt-level high:  wB97X-D3BJ/def2-SVPD, SMD(EC) 최종 SPE Stage 2와 동일 |

Stage 3과 4는 에너지 계산만 수행하며 fragment, SOMO, difference density, OCR 분석을 하지 않습니다.

stage 2: meta-Lowdin population으로 각 orbital의 atom/fragment 기여도 계산
stage 5: --opt-level high 적용 시 구조최적화에  wB97X-D3BJ/def2-SVPD, SMD(EC) 사용, 아닐 시 PBE-D3BJ/def2-SVP, SMD(EC)
## 입력 준비

`inputs/metadata/`에 전처리 JSON을 넣습니다. JSON의 `file` 경로는 절대경로 또는 JSON 기준 상대경로일 수 있습니다.

```json
{
  "file": "../xyz/SSIP_009999_0000.xyz",
  "cluster_charge": 1,
  "neutral_spin": 0,
  "reduction": {"charge": 0, "spin": 1},
  "oxidation": {"charge": 2, "spin": 1},
  "fragments": []
}
```

`neutral_spin`은 기존 전처리 파일과의 호환을 위한 필드명일 뿐이며, 코드 내부에서는 `reference_state Q`로 처리합니다.

## 시작 순서

프로젝트 루트에서 먼저 1개 클러스터로 명령만 확인합니다.

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 1 \
  --max-jobs-per-stage 1 \
  --dry-run
```

그다음 Stage 1을 실제 실행합니다.

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 1 \
  --max-jobs-per-stage 1
```

Stage 1 결과를 확인한 뒤 Stage 2를 한 건 실행합니다.

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 2 \
  --max-jobs-per-stage 1
```

Stage 1-4 파일럿:

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 1,2,3,4 \
  --max-jobs-per-stage 5
```

전체 재개 가능 실행:

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages all
```

기존 성공 JSON과 입력/geometry/method signature가 일치하면 해당 계산은 건너뜁니다.

## Stage 5 선택

기본값은 vertical EA가 큰 순서로 상위 5%의 환원 상태만 완화합니다.

```bash
python scripts/run_redox_pipeline.py \
  --project-root . \
  --device gpu \
  --stages 5 \
  --adiabatic-mode reduction \
  --adiabatic-top-n 100
```

## 직접 한 단계 실행

```bash
python scripts/stage1_optimize_reference_q.py \
  inputs/metadata/SSIP_009999_0000.json \
  --device gpu
```

각 stage 스크립트는 `--output-dir`을 생략하면 표준 `results_stageN/` 폴더를 자동 사용합니다.
