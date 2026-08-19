# Cluster/pair 논문 테스트셋

## 1. 요약

active manifest는 3개 set, 31개 case이며 단분자는 없다. 이 숫자는 **문헌 audit case 수**이고 exact source Cartesian을 가진 executable benchmark 수가 아니다.

기계 판독용 상세표는 [validation_data/benchmark_cases.csv](validation_data/benchmark_cases.csv)이다. reference 값이 둘 이상인 case를 observable/solvent별로 분리하여 41행이며, `reference_structure_locator`와 실제 seed 후보인 `seed_structure_locator`를 의도적으로 구분한다. 이 파일은 문헌 audit용이고 pipeline `--input-csv` 형식이 아니다.

| set | method/solvent | case 구성 | 현재 용도 |
|---|---|---:|---|
| `MULTI_LI_EC_SMD_11` | wB97X-D3BJ/def2-TZVPD/SMD, ε=33.6 | 10 cluster + 1 pair | literature potential targets; exact source Cartesian 없음 |
| `MULTI_LI_EC_PCM_SMD_6` | 같은 DFT, C-PCM/SMD ε=33.6 | 5 cluster + 1 pair | solvent-model sensitivity; 10건 미만 |
| `B3LYP_LI_EC_PC_PCM_14` | B3LYP/6-311++G(d,p)/PCM, ε=89.78 | 12 cluster + 2 pair | geometry/LUMO 부분 회귀 |

문헌 target 최소 10건은 첫 set에서 충족한다. 그러나 현재 strict executable 수치 benchmark는 별도 ECLiPF6 import가 필요하다. “dataset”을 서로 다른 논문 10개라는 뜻으로 사용하지 않고, 동일 정의와 조건의 benchmark **case** 10개 이상으로 해석한다.

## 2. Primary — multi-Li EC SMD 11

출처: Stevenson et al., [Evidence for significant multi-Li+ clustering in common lithium-ion battery electrolytes](https://doi.org/10.26434/chemrxiv-2025-ndqzk-v2), Appendix Table 5. Active CSV와 manifest의 값·DOI·문구는 **의도적으로 v2에 pin**되어 있으며 최신 revision을 반영했다고 주장하지 않는다. 사용자에게 v4 PDF가 제공되었지만 이 branch의 machine-readable catalog에는 아직 v4 table/method/좌표 audit가 반영되지 않았다. Release 전에 v4를 재감사하고, 변경이 있으면 기존 v2 행을 덮어쓰지 말고 새 dataset version과 source checksum으로 추가한다.

논문 조건:

- ORCA 6.0, wB97X-D3BJ/def2-TZVPD
- SMD, ε=33.6; 나머지 descriptors는 pure EC parameter
- methods thermodynamic-cycle section: gas-phase optimized geometry/harmonic frequency + SMD solvation-energy difference
- main text의 “SMD optimized structures” 표현과 위 methods section이 모순되므로 exact geometry protocol은 source input 공개 전 `ambiguous`로 유지
- FeCp+/0 experimental reference와 method correction을 사용해 Li/Li+ scale로 변환
- 논문 입력에는 T/P가 미보고됨; `298.15 K, 1 atm`은 ORCA 6 기본값에 근거한 재현용 추론이며 paper-explicit 조건이 아님

| case | kind | Q → Q−1 | `2S` | E1, V vs Li/Li+ | E2, V |
|---|---|---:|---:|---:|---:|
| LiEC1 | pair | +1 → 0 | 0 → 1 | 0.65 | — |
| LiEC2 | cluster | +1 → 0 | 0 → 1 | 0.63 | — |
| LiEC3 | cluster | +1 → 0 | 0 → 1 | 0.37 | — |
| LiEC4 | cluster | +1 → 0 | 0 → 1 | 0.25 | — |
| LiEC3PF6 | cluster | 0 → −1* | 0 → 1 | 0.33 | — |
| Li2EC4 | cluster | +2 → +1 | 0 → 1 | 0.72 | 0.95 |
| Li2EC5 | cluster | +2 → +1 | 0 → 1 | 0.68 | 2.14 |
| Li2EC6 | cluster | +2 → +1 | 0 → 1 | 0.77 | 2.97 |
| Li2EC7 | cluster | +2 → +1 | 0 → 1 | 0.71 | — |
| Li3EC9 | cluster | +3 → +2 | 0 → 1 | 0.89 | 1.17 |
| Li3EC10 | cluster | +3 → +2 | 0 → 1 | 0.81 | — |

`*` 실제 실행 metadata는 조성의 형식전하 `Li+ + PF6− = 0`을 합산하여 **0 singlet → −1 doublet**으로 둔다. 이는 모든 unreduced species를 Li 수만큼의 `n+`라고 적은 preprint Table 5의 일반 caption과 충돌한다. 정확한 source input이 공개되지 않았으므로 0.33 V는 이 행의 charge assignment를 입증하지 못하며, 문제가 해소될 때까지 이 행을 absolute paper-error/MAE에서 제외하고 charge-handling 회귀검증으로만 사용한다. 나머지 10개 case만으로도 primary minimum 10은 유지된다.

### 지금 비교할 수 있는 항목

- 같은 XC/basis/SMD descriptor가 실행되었는지
- Q→Q−1 state handling과 electronic EA trend
- Li 수/coordination 증가에 따른 상대 경향
- reduced spin localization과 fragment integrity

### 지금 비교하면 안 되는 항목

- raw stage-5 EA와 E1의 절대 차이/MAE
- 논문 1.43 V shift의 무조건 적용
- exact optimized-geometry RMSD

E1에는 gas-optimized geometry/frequency, same-geometry SMD solvation difference와
paper-specific FeCp+/0/method correction이 포함된다. 현재 schema-v2에는
direct-solution frequency/thermal 및 profile calibration이 있지만 이 **paper gas
cycle**과 conformer ensemble은 없다. Exact Cartesian availability 역시 active v2
catalog 기준으로 미확보다. 따라서 current Stage-5 potential과 E1의 absolute error를
계산하지 않는다.

## 3. wB97X C-PCM/SMD comparison 6

같은 preprint Appendix Table 4는 ZPE/entropy를 생략한 상태에서 C-PCM과 SMD를 비교한다. 두 model 모두 ε=33.6이다.

| cluster | wB97X C-PCM, V | wB97X SMD, V |
|---|---:|---:|
| LiEC1 | 0.58 | 0.55 |
| LiEC2 | 0.43 | 0.51 |
| LiEC3 | 0.12 | 0.30 |
| LiEC4 | 0.04 | 0.26 |
| Li2EC4 | 0.56 | 0.63 |
| Li2EC5 | 0.52 | 0.65 |

이 set은 PCM↔SMD model spread와 cluster-size trend를 보는 데 적합하다. 그러나 common electrode reference와 gas-geometry thermodynamic cycle은 여전히 들어 있으므로 current direct-solvent stage의 absolute number와 같다고 요구하지 않는다. 또한 6건뿐이므로 독립 minimum-10 benchmark가 아니다.

## 4. B3LYP/PCM Li–EC/PC 14

출처: Xiang et al., [ACS Applied Materials & Interfaces 2015](https://doi.org/10.1021/acsami.5b05552), [open manuscript](https://www.pnnl.gov/sites/default/files/media/file/at/publications/456_252018112618.pdf), [Supporting Information](https://pstorage-acs-6854636.s3.amazonaws.com/3762268/am5b05552_si_001.pdf).

논문 조건:

- Gaussian 09 B3LYP/6-311++G(d,p)
- PCM EC bulk solvent, ε=89.78
- geometry optimization와 harmonic frequency, Gibbs free energy 298.15 K
- PCM variant/cavity details는 미기재
- SI Figures S3–S4에 구조 그림, Cartesian 좌표는 없음

Table 1의 값은 KS LUMO다.

| case | kind | paper LUMO, eV |
|---|---|---:|
| Li(EC)1 | pair | −5.12 |
| Li(EC)2 | cluster | −3.45 |
| Li(EC)3 | cluster | −2.77 |
| Li(EC)4 | cluster | −2.11 |
| Li(PC)1 | pair | −5.06 |
| Li(PC)2 | cluster | −3.23 |
| Li(PC)3 | cluster | −2.50 |
| Li(PC)4 | cluster | −1.95 |
| Li(EC)1(PC)1 | cluster | −3.34 |
| Li(EC)1(PC)2 | cluster | −2.54 |
| Li(EC)1(PC)3 | cluster | −1.98 |
| Li(EC)2(PC)1 | cluster | −2.58 |
| Li(EC)2(PC)2 | cluster | −2.02 |
| Li(EC)3(PC)1 | cluster | −2.05 |

이 값은 stage 2 orbital ordering의 cross-code check다. LUMO를 ΔSCF EA 또는 redox potential reference로 쓰지 않는다. PCM implementation과 좌표가 불완전하므로 absolute LUMO equality보다 rank와 motif를 우선한다.

## 5. 신규 acquisition-ready gas benchmark 후보

### 5.1 ECLiPF6 paired cluster

공개 위치: [MLFF_test_data/ECLiPF6](https://github.com/leifjacobson/MLFF_test_data/tree/main/ECLiPF6). 정식 출판 논문은 Wei et al., [*An Accurate Charge-Aware Machine-Learning Interatomic Potential for the Reduction of Li-Ion Battery Electrolytes in Solution*](https://doi.org/10.1021/acs.jctc.5c01735), J. Chem. Theory Comput. 2026, 22, 2515–2528이다. 이 논문의 목적과 wB97X-3c workflow는 charged MLIP 구축이므로 현재 direct-solvent 또는 Born–Haber 계산법에 반영하지 않는다. 공개 paired gas 값은 experimental gold가 아니라 해당 데이터의 계산조건을 그대로 재생하는 별도 code-parity 후보로만 유지한다.

데이터에는 `dataset_i`–`dataset_vi` JSON이 있으며 exact Cartesian, elements, total charge, gas-phase wB97X-D3BJ/def2-TZVPD energy, force와 dipole가 있다. 동일 좌표의 pair를 coordinate hash로 연결한다.

| pair | source 의미 | 이 프로젝트의 qualified observable |
|---|---|---|
| `dataset_i ↔ dataset_iii` | unreduced geometry에서 charge +1→0 등 | gas fixed-R vertical reduction/VEA |
| `dataset_ii ↔ dataset_iv` | reduced geometry에서 역 charge pair | gas fixed-R detachment 또는 reduced-geometry VEA |
| `dataset_i ↔ dataset_ii` | source가 부르는 adiabatic EA | wB97X-3c/SMD optimized geometry + gas TZVPD SP의 `paper composite relaxed EA` |

이 set은 experimental redox potential, HOMO/LUMO, frequency 또는 solvation free energy benchmark가 아니다. JSON에 multiplicity가 없으므로 electron parity와 source input으로 state를 audit하기 전에는 active manifest에 넣지 않는다. 최소 10 pair는 small/medium/large cluster, Li/PF6 포함 여부, charge로 층화하여 **사전에** 선택하고 source commit/file SHA-256/record index를 고정한다.

### 5.2 Dajnowicz gas cluster data

[Dajnowicz et al. 2022](https://doi.org/10.1021/acs.jpcb.2c03746)의 공개 좌표·energy·gradient는 gas wB97X-D3BJ/def2-TZVPD total-energy/force/parser/D3BJ regression과 seed pool로 사용한다. paired charge-state IP/EA 또는 redox-potential reference는 아니므로 그 점수에는 넣지 않는다.

## 6. 초기 구조 준비

### 6.1 wB97X set

Active catalog가 pin한 preprint v2의 data-availability section은 redox cluster
geometries를 출판 시 공개할 예정이라고 명시한다. 현재 repository에는 checksum으로
고정한 exact paper Cartesian fixture가 없다. V4 재감사에서 좌표가 확인되더라도
source file/record checksum을 catalog에 추가하기 전에는 exact-input fixture로
취급하지 않는다.

임시 seed는 Dajnowicz et al., [J. Phys. Chem. B 2022, DOI 10.1021/acs.jpcb.2c03746](https://doi.org/10.1021/acs.jpcb.2c03746)의 공개 cluster data에서 고른다. 이 데이터의 electronic method는 wB97X-D3BJ/def2-TZVPD이고 carbonate/LiPF6 cluster coordinates를 포함한다.

주의:

- 이 좌표는 gas-phase ML dataset이므로 SMD/PCM reference가 아니다.
- 조성과 Li coordination이 맞는 seed를 여러 개 선택한다.
- seed source record와 SHA-256을 metadata에 저장한다.
- 현 `electronic_diagnostic`에서는 SMD/PCM에서 각 charge state를 독립 최적화한다. 신규 redox-potential cycle에서는 state/conformer별 gas optimization/frequency를 하고 같은 gas geometry에서 gas/continuum SP를 짝지어 계산한다. 두 구조 lane을 섞지 않는다.
- 논문 좌표가 공개되면 seed-built 결과와 별도 fixture로 교체하고 hash를 pin한다.

### 6.2 B3LYP set

SI Figures S3–S4를 따라 Li를 carbonate carbonyl O 방향에 놓고 coordination number 1–4의 seed를 만든다. 그림에서 좌표를 추출한 구조를 “paper Cartesian”이라 부르지 않는다. 최소 3개의 다른 ligand orientation을 만든 뒤 PCM optimization하여 가장 낮은 stable motif들을 유지한다.

### 6.3 공통 metadata 예시

```json
{
  "tag": "li2ec5_seed01_wb97x_smd",
  "xyz_path": "../xyz/li2ec5_seed01.xyz",
  "reference_charge": 2,
  "reference_spin": 0,
  "reduction": {"charge": 1, "spin": 1},
  "fragments": [
    {"fragment_id": "li1", "atom_indices": [0]},
    {"fragment_id": "li2", "atom_indices": [1]},
    {"fragment_id": "ec1", "atom_indices": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
    {"fragment_id": "ec2", "atom_indices": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]}
  ],
  "structure_provenance": {
    "source": "Dajnowicz dataset seed",
    "source_record": "replace-with-record-id",
    "source_sha256": "replace-with-sha256",
    "paper_exact_geometry": false
  }
}
```

실제 EC fragment의 atom count/index는 XYZ에 맞게 작성한다. 예시는 schema 형태만 보여준다.

LiEC3PF6는 pipeline에 전하가 hard-code되어 있지 않으므로, 실제 실행 metadata에 다음 상태를 반드시 명시한다.

```json
{
  "tag": "smd_liec3pf6_e1_seed01",
  "xyz_path": "../xyz/smd_liec3pf6_e1_seed01.xyz",
  "reference_charge": 0,
  "reference_spin": 0,
  "reduction": {"charge": -1, "spin": 1},
  "structure_provenance": {
    "paper_exact_geometry": false,
    "charge_assignment": "composition-based Li+ + PF6- = 0; source input unavailable"
  }
}
```

`benchmark_manifest.json`은 검증 카탈로그이며 production driver가 직접 읽는 input이 아니다. 따라서 manifest만 수정해서는 실제 계산 전하가 바뀌지 않고, 위 metadata의 `reference_charge`와 `reduction.charge`가 실행 전하를 결정한다.

## 7. 실행 순서

### 최소 wB97X/SMD cluster 검증

1. 11개 조성별 seed를 최소 3개 준비한다.
2. `wb97x_tzvpd_paper + smd ε=33.6` manifest lane을 확인한다.
3. schema-v2 Stage 1/2/4/5를 full TZVPD geometry/thermal Hamiltonian으로 실행한다
   (`--opt-basis def2-tzvpd --final-basis def2-tzvpd --adiabatic-opt-level low`).
4. method log/signature, charge/spin, integrity를 확인한다.
5. electronic EA trend와 localization만 provisional 비교한다.
6. exact source geometries와 paper gas/continuum cycle, conformer/reference convention이
   모두 준비된 뒤에만 E1 absolute regression을 활성화한다.

실제 pilot directory, driver용 input과 dry-run 명령은 [README.md](README.md)의
“실제 검증 실행 플랜”을 따른다. Required thermochemistry chain은
Stage 1→2→4→5이며 Stage 3 fixed-geometry 값은 optional diagnostic다. LiEC3PF6는
charge handling에는 포함하지만 0.33 V absolute regression에서는 제외하므로,
나머지 10건으로 literature-target count를 판정한다.

### production composite transfer

동일 seed를 SVPD geometry→TZVPD SPE로 실행하고 full-TZVPD geometry 결과와 비교한다. 두 결과의 차이는 paper error가 아니라 geometry-level transfer error로 별도 보고한다.

### B3LYP/PCM

14개 seed를 B3LYP/6-311++G(d,p), PCM ε=89.78로 stage 1/2 실행한다. PCM variant는 실행값과 runtime cavity를 로그에 남기고, SI motif와 LUMO rank만 부분 검증한다.

#### `validation_test_ami.py`: Li(EC)5에서 Li(EC)1–4 만들기

`validation_test_ami.py`는 explicit fragment metadata와 companion XYZ로부터 가능한
retained-EC 부분집합 30개(`5 + 10 + 10 + 5`)를 만든다. 빠른 smoke용으로는
Li–carbonyl-O 거리가 가까운 EC를 순차적으로 남긴 nested seed 4개도 별도 CSV로
만든다. 이 좌표는 source cluster에서 잘라낸 local seed이며 paper Cartesian이 아니다.

```bash
python validation_test_ami.py prepare SSIP_000000_0001.json \
  --source-xyz SSIP_000000_0001.xyz \
  --coordinate-unit angstrom \
  --output-root validation_runs/ami_liec_pcm

python validation_test_ami.py screen \
  --output-root validation_runs/ami_liec_pcm \
  --pcm-method IEF-PCM \
  --pcm-lebedev-order 29

python validation_test_ami.py select \
  --output-root validation_runs/ami_liec_pcm \
  --max-optimized-li-o-distance-angstrom <PROJECT_CUTOFF_A>

python validation_test_ami.py redox \
  --output-root validation_runs/ami_liec_pcm \
  --pcm-method IEF-PCM \
  --pcm-lebedev-order 29 \
  --reference-profile-json profiles/<sourced-pcm-reference>.json

python validation_test_ami.py compare \
  --output-root validation_runs/ami_liec_pcm
```

`IEF-PCM`과 Lebedev 29는 위 예제의 **project choice**이며 논문에서 보고된
Gaussian PCM variant/cavity/grid가 아니다. 정량적인 LUMO 비교 전에는 30개를
stage 1/2까지 계산하고, 각 n에서 reference-state energy가 가장 낮은 seed를 고른다.
그 뒤 선택된 4개에만 open-shell stage 3–5를 실행해 비용을 줄인다.
`PROJECT_CUTOFF_A`도 논문 값이 아니라 Li가 모든 retained EC와 같은 cluster에
남아 있음을 판정하는 project criterion이다. 제공 JSON을 읽어 initial Li–O 분포를
확인하기 전에는 이 숫자를 자동 추론하지 않으며, 선택값과 optimized per-EC
Li–O 거리를 `selection_manifest.json`에 함께 기록한다.

DOI `10.1021/acsami.5b05552`의 `−5.12, −3.45, −2.77, −2.11 eV`는
Li(EC)1–4의 **KS-LUMO**(Main Table 1)다. 이 논문은 해당 네 cluster의
ΔG 기반 reduction potential을 제공하지 않는다. 따라서 생성되는
`comparison.csv`는 paper LUMO와 calculated LUMO만 비교하고,
`paper_redox_potential_V`를 비워 두며 `redox_comparison_allowed=false`로 둔다.
Stage 5 전위는 별도로 제공한 sourced reference profile에 따른 계산 결과일 뿐 이
네 LUMO 값과 오차를 계산하지 않는다.

## 8. 완료 조건

- active literature manifest에 monomer 0, pair/cluster 31; 이를 executable exact-input count라고 부르지 않음
- primary wB97X/SMD 11개 조성의 source/version/method audit; LiEC3PF6를 제외한 10건이 문헌 target 최소 count
- ECLiPF6에서 source hash·coordinate pairing·multiplicity audit가 끝난 최소 10 pair를 executable gas fixed-R set으로 별도 활성화
- 각 조성에서 여러 seed와 multiplicity 검토
- wB97X composite와 full-TZVPD geometry 차이를 별도 표로 보고
- C-PCM 6건은 “6/10, insufficient”로 유지
- B3LYP/PCM 14건은 partial-match label 유지
- schema-v2 gas/PCM/SMD에는 frequency와 raw RRHO/project qRRHO가 구현되었고 PCM/SMD만 profile-calibrated 전위를 보고함. Conformer ensemble과 paper-exact gas-cycle/source Cartesian이 없으므로 direct 결과로 Table 5 absolute-potential MAE를 만들지 않음
- Table 4/5 absolute potential 단계 전에는 gas-phase를 억지로 `ε=1` continuum로 대체하지 않음
- 실패/fragmentation/excluded case도 결과표에서 누락하지 않음
