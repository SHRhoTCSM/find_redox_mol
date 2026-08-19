# GPU4PySCF Born–Haber redox workflow

이 프로젝트는 Li+(EC)n(n=1..4) 환원 전위를 Born–Haber thermodynamic cycle로 계산하는 실행 가능한 GPU4PySCF workflow를 포함한다. 기존의 일반 task/DAG 계약은 유지하며, 현재 실제 backend가 연결된 production lane은 `run_liec_n_pcm.sh`의 pure-EC/IEF-PCM 경로다.

## 계산 계약

각 n과 conformer에 대해 산화 상태 Li+(EC)n(+1, singlet)와 환원 상태 Li(EC)n(0, doublet)를 각각 계산한다.

1. gas `wB97X-D3BJ/def2-SVPD` geometry optimization
2. 같은 수준의 gas Hessian; true minimum일 때만 RRHO
3. 최적화된 동일 geometry에서 `wB97X-D3BJ/def2-TZVPD` gas/IEF-PCM(ε=33.6) single point
4. conformer별
   `Gsol = Ehigh,gas + (Ehigh,PCM-Ehigh,gas) + (Glow,RRHO-Elow,gas)` (RRHO minimum gate 통과 시)
5. 산화종과 환원종의 conformer ensemble을 독립적으로 조립
6. `ΔGred = GRed,ens - GOx,ens`
7. `E(vs Li/Li+) = -ΔGred/n - 1.4 V`

Li 기준전극 profile은 반드시 **+1.4 V**다. 과거 -1.4 V는 결과를 정확히 2.8 V 높이는 부호 오류이며 profile validator와 regression test가 이를 차단한다.

## SCF hard gate

geomeTRIC이 에너지/gradient를 요청하는 모든 geometry에서 다음 순서를 실행한다.

- 물리적인 unshifted SCF
- 실패 시 level shift 0.2 Ha, damping 0.2, DIIS 12, max cycle 150으로 같은 geometry 즉시 재시도
- 안정화 재시도가 수렴해도 level shift/damping을 제거한 cleanup SCF를 다시 수렴
- 위 과정이 모두 성공한 뒤에만 nuclear gradient 계산

재시도가 실패하면 그 geometry에서 gradient를 만들지 않고 작업을 즉시 실패 처리한다. 최종 SP, Hessian, population/cube도 수렴 SCF만 소비한다.

geomeTRIC이 한 구간의 100 step을 모두 사용했지만 SCF-gated gradient가 계속 정상인 경우에는 실패 geometry에서 새 optimizer Hessian으로 이어서 계산한다. 기본 최대 3구간(총 300 step)이며, 이전 구간의 수렴 density를 다음 구간의 SCF initial guess로 넘긴다. 각 구간과 누적 SCF gate 기록은 `state_result.json`에 남고, 300 step 소진 시에도 구조화된 실패 정보로 보존된다. SCF 미수렴은 continuation 대상으로 바꾸지 않고 즉시 실패한다.

각 수렴 gradient 뒤에는 `gas_opt_checkpoint.xyz/json`을 원자적으로 갱신한다. 동일 geometry method/state/seed의 이전 geometry 실패가 있으면 thermochemistry 설정 변경과 무관하게 이 checkpoint에서 재개하고, 첫 재개 gradient 전에 다시 실패하더라도 기존 checkpoint를 삭제하지 않는다. 중간에 끊긴 trajectory의 마지막 불완전 frame은 버리고 직전 완전 frame을 복구한다.

## Frequency와 electronic 경로

Li–EC cluster의 매우 낮은 intermolecular mode 때문에 signed frequency가 0 이하일 수 있다. Hessian, signed frequency, normal mode와 reduced mass는 minimum gate보다 먼저 `gas_frequency_data.npz`에 저장한다. 음의 mode를 `abs()`로 바꾸거나 true minimum으로 표시하지 않는다.

Minimum gate가 실패해도 reference가 ZPE/entropy를 생략한 electronic cycle, TZVPD gas/PCM SP와 reduced radical 분석은 계속한다. 이때 RRHO 필드는 `null`, `rrho_thermochemistry_valid=false`이며 summary 상태는 `success_electronic_rrho_incomplete`다. Production RRHO가 필요하면 저장된 가장 낮은 normal mode의 ± 방향으로 재최적화한 뒤 frequency를 다시 계산해야 한다.

## 입력 conformer

기본 runner는 아래 세 successful stage-1 JSON의 `input_xyz_path`를 사용한다.

- `SSIP_000000_0002.opt_q.json`
- `SSIP_000020_0000.opt_q.json`
- `SSIP_000020_0002.opt_q.json`

각 구조에서 Li–carbonyl-O 거리가 가까운 EC n개를 유지해 n=1,2,3,4 구조를 만들므로 총 12개 job(각 n당 conformer 3개)이 생성된다. fragment coverage, EC topology, source status/checksum과 formula를 fail-closed로 검증한다.

## 실행

```bash
cd /home/rhosh/find_redox_mol/PySCF_Born_Haber
bash run_liec_n_pcm.sh
```

주요 override:

```bash
MAX_PARALLEL=1 DEVICE=gpu FORCE=0 \
PYTHON_BIN=python bash run_liec_n_pcm.sh /path/to/run_root
```

`FORCE=0`은 input/profile/artifact checksum이 모두 맞는 성공 결과만 재사용한다. profile이나 입력이 달라진 stale 결과는 재사용하지 않는다. reference 오차를 강제로 gate하려면 `STRICT_REFERENCE_TOLERANCE_V=...`를 명시한다. 구조와 calibration scheme이 공개 reference와 정확히 같지 않으므로 기본 비교는 diagnostic이다.

## radical 결과

각 최종 환원종의 high-level PCM UKS 결과에서 다음을 저장한다.

- atom/fragment별 symmetric Löwdin spin population JSON
- dominant radical fragment와 delocalized/ambiguous 판정
- alpha SOMO cube
- spin-density(ρα−ρβ) cube와 적분 진단
- fragment spin SVG
- cube 확인용 VMD script

결과는 `n*/conformer_*/reduced/radical_analysis/` 아래에 저장되고, 전체 radical assignment는 `summary/liec_n_summary.json`에 모인다.

## reference 검증 결과

`collect-liec`은 12개 job의 electronic SCF/geometry/checksum 및 radical-artifact gate를 먼저 검증한 다음 다음 파일을 만든다. Frequency minimum/RRHO 상태는 독립적으로 보고한다.

- `summary/liec_n_summary.json`
- `summary/liec_n_potentials.csv`
- `summary/liec_n_reference_comparison.svg`

비교 대상 C-PCM reference는 n=1..4에 대해 0.58, 0.43, 0.12, 0.04 V vs Li다. reference는 공개 exact geometry가 없고 FeCp+/0 calibration을 사용하므로, 요청된 +1.4 V Li constant 결과와의 비교는 exact reproduction이 아니라 model/calibration sensitivity 확인이다. reference가 ZPE/entropy를 생략했기 때문에 electronic Born–Haber 값을 주 비교량으로 사용한다. RRHO는 Ox/Red minimum gate가 모두 통과한 n에만 기록한다.

## 검사 명령

```bash
PYTHONPATH=src python -m born_haber.cli validate-liec-profile profiles/liec_pcm_33p6.json
PYTHONPATH=src python -m born_haber.cli show-dag
python -m unittest discover -s tests -v
```

일반 DAG의 모든 추상 task `execute()`가 구현된 것은 아니다. 실행 보장 범위는 이 문서에 명시한 pure-EC runner이며, 다른 분자/solvent/reference로 확장할 때는 해당 task metadata compatibility gate를 추가해야 한다.
