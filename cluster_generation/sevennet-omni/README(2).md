# PACKMOL lithium-electrolyte box generator

`LiPF6:EC:EMC=2:3:7` 같은 조성비와 최대 조성 단위 수 `N`을 받아,
정확한 정수비를 유지하는 가장 큰 PACKMOL 시스템을 생성합니다.

## 수량 정의

- `max_units`는 **조성식 단위(formula/composition unit)의 최대 합**입니다.
- `LiPF6` 한 단위는 조성 계산에서는 1개이지만, PACKMOL 배치에서는
  `Li+` 템플릿 1개와 `PF6-` 템플릿 1개로 분리할 수 있습니다.
- 예: `max_units=100`, `2:3:7`이면 최소비의 합은 12이므로 8배하여
  `LiPF6=16`, `EC=24`, `EMC=56`, 총 96개를 넣습니다.
- 남는 4개를 임의로 채우지 않으므로 입력비는 정확히 유지됩니다.

## 1. 분자 템플릿 준비

각 분자를 진공 구조최적화한 일반 XYZ 파일로 준비합니다.

```text
packmol_electrolyte/
├── pack_electrolyte.py
├── config.json
└── molecules/
    ├── Li.xyz
    ├── PF6.xyz
    ├── EC.xyz
    └── EMC.xyz
```

`Li.xyz` 예시:

```xyz
1
Li+
Li  0.0  0.0  0.0
```

주의: XYZ는 전하와 결합 정보를 보존하지 않습니다. 이후 ASE/SevenNet에는 원소와
좌표만 전달되며, SevenNet-Omni 자체도 원자별 형식전하를 입력받는 모델이 아닙니다.

## 2. 설정

```bash
cp config.example.json config.json
```

`config.json`에서 다음을 수정합니다.

- `max_units`: 조성 단위 수 상한
- `ratio`: `염:용매A:용매B:...=정수:정수:정수:...`
- `density_g_cm3`: 초기 박스 길이 계산에 사용할 목표 혼합물 밀도
- `species`: 각 조성 단위를 구성하는 XYZ 템플릿
- `box_length_angstrom`: 선택 항목. 지정하면 밀도 기반 자동 계산을 덮어씁니다.

다른 용매를 추가할 때는 ratio와 species에 같은 이름을 넣습니다.

```json
"ratio": "LiPF6:EC:DMC:EMC:DEC=2:3:3:2:2"
```

```json
"DEC": {
  "components": [{"file": "molecules/DEC.xyz"}]
}
```

LiFSI처럼 다른 염도 같은 방식입니다.

```json
"LiFSI": {
  "components": [
    {"file": "molecules/Li.xyz"},
    {"file": "molecules/FSI.xyz"}
  ]
}
```

## 3. 입력만 생성하여 검사

```bash
python pack_electrolyte.py config.json --dry-run
```

생성 결과:

- `packmol_output/packmol.inp`: PACKMOL 입력
- `packmol_output/composition.json`: 실제 수량, 박스 길이, 밀도 기록

## 4. PACKMOL 실행

PACKMOL이 PATH에 있으면:

```bash
python pack_electrolyte.py config.json
```

실행 파일을 직접 지정하려면:

```bash
python pack_electrolyte.py config.json --packmol /path/to/packmol
```

생성 결과:

- `LiPF6_EC_EMC.xyz`: PACKMOL 원본 좌표
- `LiPF6_EC_EMC.extxyz`: cubic cell과 `pbc="T T T"`를 기록한 ASE용 구조
- `packmol.log`: PACKMOL 로그

코드는 출력 XYZ의 원소별 원자 수를 템플릿으로부터 계산한 예상값과 비교한 뒤에만
성공으로 종료합니다.

## 5. ASE에서 읽기

```python
from ase.io import read

atoms = read("packmol_output/LiPF6_EC_EMC.extxyz")
print(atoms.cell)
print(atoms.pbc)
```

그 다음 SevenNet-Omni calculator를 연결해 구조 최소화와 짧은 안정성 시험을 먼저
수행합니다. PACKMOL 박스 길이는 목표 밀도에서 계산한 초기값일 뿐이므로, 정량적인
밀도가 필요하면 검증된 NPT 방법으로 평형화해야 합니다.

## 실무 주의사항

- 분리된 `Li+`와 `PF6-`를 쓰면 초기 접촉 구조를 PACKMOL이 임의로 만듭니다.
- `tolerance=2.0 Å`에서 packing이 실패하면 박스를 3–10% 키우거나 tolerance를
  소폭 낮추되, 비현실적인 원자 중첩 여부를 반드시 확인합니다.
- 정확한 조성비뿐 아니라 실제 몰농도 또는 molality가 목표라면, 염:용매 비율을
  그 정의에 맞게 먼저 환산해야 합니다.
- 초기 밀도는 온도와 조성에 맞는 실험값을 쓰는 것이 가장 좋습니다.
