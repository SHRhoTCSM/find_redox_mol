# SevenNet-Omni electrolyte equilibration with ASE

Periodic `extxyz`를 입력받아 다음 단계를 연속 수행합니다.

1. SevenNet-Omni energy/force sanity check
2. 고정 셀 FIRE 최소화
3. Langevin NVT 온도 ramp
4. isotropic Berendsen NPT 밀도 평형화

## 필수 입력

입력 `extxyz`의 두 번째 줄에 cell과 PBC가 있어야 합니다.

```text
Lattice="Lx 0 0 0 Ly 0 0 0 Lz" ... pbc="T T T"
```

PACKMOL 생성기의 `*.extxyz`를 그대로 사용할 수 있습니다.

## 기본 실행

```bash
conda activate sevennet-omni

python run_sevennet_md.py ../packmol_output/LiPF6_EC_EMC.extxyz \
  --output-dir run_298K \
  --temperature-k 298.15 \
  --nvt-start-temperature-k 100 \
  --nvt-ps 20 \
  --npt-ps 100 \
  --timestep-fs 0.5
```

`ct5c01735`의 313 K 조건과 비교하려면 `--temperature-k 313`을 사용합니다.

```bash
python run_sevennet_md.py initial.extxyz \
  --output-dir run_313K \
  --temperature-k 313 \
  --nvt-ps 20 \
  --npt-ps 100
```

기본 calculator는 다음과 같습니다.

```python
SevenNetCalculator(
    model="7net-omni",
    modal="mpa",
    device="cuda",
    enable_cueq=True,
)
```

## 기본 파라미터

| 단계 | 기본값 | 의미 |
|---|---:|---|
| FIRE | `fmax=0.10 eV/A`, 5000 step | PACKMOL overlap 완화 |
| NVT | 100 → 298.15 K, 20 ps | Langevin 선형 온도 ramp |
| NPT | 298.15 K, 1 bar, 100 ps | 초기 밀도 평형화 |
| timestep | 0.5 fs | 결합 파괴 여부를 확인하기 위한 보수적 시작값 |
| thermostat time | 100 fs | NPT 온도 coupling |
| barostat time | 1000 fs | NPT 압력 coupling |
| compressibility | `1e-4 bar^-1` | 초기 추정값; 시스템별 검증 필요 |

NVT에서 `--langevin-friction-fs-inv 0.01`은 damping time 약 100 fs에
해당합니다. 최신 ASE 권고에 따라 NVT에서는 `FixCom` constraint와
`Langevin(fixcm=False)`를 함께 사용합니다.

## 단계 재시작

최소화가 끝난 뒤 NVT부터 다시 실행:

```bash
python run_sevennet_md.py initial.extxyz \
  --output-dir run_298K \
  --start-stage nvt
```

기존 `run_298K/minimize_final.extxyz`를 자동으로 읽습니다.

NVT가 끝난 뒤 NPT만 다시 실행:

```bash
python run_sevennet_md.py initial.extxyz \
  --output-dir run_298K \
  --start-stage npt \
  --npt-ps 500
```

이 경우 `run_298K/nvt_final.extxyz`를 읽습니다. 실행 도중 중단되면 가장
최근의 `*_checkpoint.extxyz`를 별도 output directory의 입력 파일로 사용해
해당 단계를 다시 시작할 수 있습니다.

## 출력

```text
run_298K/
├── run_config.json
├── minimize.log
├── minimize.traj
├── minimize_checkpoint.extxyz
├── minimize_final.extxyz
├── minimize_summary.json
├── nvt.csv
├── nvt.traj
├── nvt_checkpoint.extxyz
├── nvt_final.extxyz
├── npt.csv
├── npt.traj
├── npt_checkpoint.extxyz
└── npt_final.extxyz
```

CSV에는 temperature, potential/kinetic/total energy, volume, density,
maximum force와 wall time이 기록됩니다.

```bash
tail -n 10 run_298K/npt.csv
```

최종 구조 확인:

```bash
python - <<'PY'
from ase.io import read

atoms = read("run_298K/npt_final.extxyz")
print("cell [A]:", atoms.cell.lengths())
print("pbc:", atoms.pbc)
print("volume [A^3]:", atoms.get_volume())
PY
```

## 중요 주의사항

- `NPTBerendsen`은 초기 밀도 평형화를 안정적으로 수행하기 위한 방법이며,
  엄밀한 NPT ensemble fluctuation을 재현하지 않습니다. 최종 통계 물성은
  검증된 production integrator로 별도 계산하십시오.
- `compressibility=1e-4 bar^-1`은 시작용 추정값입니다. 목표 전해질의 실험
  압축률이나 검증된 값으로 바꾸는 것이 좋습니다.
- 처음에는 0.5 fs로 P-F, carbonate C-O/C=O 결합과 에너지 안정성을 확인한
  뒤에만 timestep 증가를 검토하십시오.
- SevenNet-Omni는 charge-aware 전해질 전용 MLIP가 아닙니다. 중성 bulk의
  구조 후보 생성에는 사용할 수 있지만 환원 상태 PES와 분해반응을 그대로
  해석하면 안 됩니다.
- NPT 종료 여부는 시간만으로 판단하지 말고 density running average, volume,
  temperature, Li-O/Li-F RDF의 안정화를 확인하십시오.
