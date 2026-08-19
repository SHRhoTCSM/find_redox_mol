# Plan: Li+(EC)_n (n=1-4) IEF-PCM(33.6) direct-solution 디버깅

> **2026-08-19 retry-policy branch:** `run_liec_n_pcm.sh`의 기본 실행기는
> `RETRY_ENGINE=handler`이며, 조성 독립적인
> `scripts/run_direct_solvation_pipeline.py`에 prepared manifest를 전달한다.
> stage 결과는 `runs/liec_n_pcm/jobs/<tag>/`에 저장된다. 기존 shell retry는
> `RETRY_ENGINE=legacy`로만 보존한다. typed handler, FORCE generation,
> frequency flattening, GPU scheduling, generic collector 및 metadata 계약은
> [direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)가 authoritative
> 문서다. 아래의 오래된 single-seed/n=5 조사 내용은 구현 계약이 아니라 이력이다.

> **2026-08-18 현재 구현:** 아래의 초기 조사 기록 중 single-seed/n=5 설계는
> 이력 보존용이며 더 이상 실행 계약이 아니다. `run_liec_n_pcm.sh`는 사용자가
> 지정한 성공 stage-1 JSON 3개의 `input_xyz_path`에서 각각 n=1..4를 만들고,
> 총 12개 conformer를 독립적으로 다시 최적화한다. 모든 geometry point에는
> SCF convergence gate를 적용하며, 최종 환원종에는 primary standard Löwdin과
> meta-Löwdin cross-check spin/SOMO, spin-density cube 및 radical-fragment 분석을 남긴다. `FORCE=1`이
> 기본이며 stage5의 state cache도 강제로 재계산한다. Li/Li+ 절대 기준전위는
> 코드 식 `E(vs Li)=-ΔG-E_abs(Li)`에 맞는 **+1.4 V**이다. 예전 -1.4 V는
> 결과를 정확히 +2.8 V 과대 이동시킨 부호 오류였다. Geometry optimization
> 실패의 현재 자동 복구 계약과 `FORCE=0/1` 의미는 `geometry_retry.md`를
> 따른다.

## 0. 결론 요약

- `03.run_dft_pyscf.sh`는 수정하지 않는다. 이 파일은 legacy schema-v1 전용(run_redox_pipeline.py 호출)이며, 요청된 stage1~5 스크립트는 전부 schema-v2 계약이라 섞을 수 없다. 대신 `test_v2.sh` 패턴을 참고한 **새 스크립트** `run_liec_n_pcm.sh`를 `gpu4pyscf_redox_project/` 아래에 작성한다.
- Li+(EC)_n 구조는 이 저장소/로컬 환경 어디에도 없다. 원격 서버(`/home/rhosh/find_redox_mol/PySCF/results_cluster_fragments/pure_EC/3.00A_Li/...`)에 이미 존재하는 **Li+(EC)5 stage1 최적화 구조**(`SSIP_000000_0001.q_opt.xyz`, 51원자, Li1C15H20O15)를 시드로 받아, `validation_test_ami.py prepare`의 "EC 하나씩 제거" 로직으로 n=4,3,2,1 서브셋을 파생시킨다. n=5는 시드 그대로 사용한다.
- `validation_test_ami.py`는 **prepare 서브커맨드만** 재사용한다. screen/select/redox/compare는 다른 논문(ACS AMI, B3LYP/6-311++G(d,p)/PCM eps=89.78)에 하드코딩되어 있어(`validation_test_ami.py:1045` 등) eps=33.6에 쓸 수 없다(ValueError 발생). n당 대표 구조 1개만 계산한다는 요구사항(사용자 확인: 통상 조성당 3-seed 앙상블을 도는 관례를 이번엔 1개로 축소)은 `select` 서브커맨드의 "n당 stage-2 에너지 최저 1개 선택" 로직으로 커버되지만, 이는 eps=89.78 lane에 묶여 있어 우리는 직접 만든 스크립트에서 "n당 1개"를 구현한다(어차피 prepare가 n당 정확히 1개 서브셋만 만들기 때문에 추가 선택 로직 자체가 불필요 — 아래 3절 참고).
- 계산 조건: `SOLVENT_MODEL=pcm PCM_METHOD=IEF-PCM PCM_EPS=33.6`, `DIRECTION_MODE=reduction`(참조 Q=+1,spin=0 → 목표 Q=0,spin=1). XC/BASIS는 프로젝트 production 관례를 따라 `OPT_XC=wb97x-d3bj OPT_BASIS=def2-svpd`(지오메트리) / `FINAL_XC=wb97x-d3bj FINAL_BASIS=def2-tzvpd`(최종 SPE, 논문 방법과 동일 basis).
- benchmark 비교는 `benchmark_cases.csv`의 CPCM 4건만: `pcm_smd_liec1_cpcm(n=1,0.58V)`, `pcm_smd_liec2_cpcm(n=2,0.43V)`, `pcm_smd_liec3_cpcm(n=3,0.12V)`, `pcm_smd_liec4_cpcm(n=4,0.04V)`. **n=5는 CSV에 해당 CPCM 행이 없어 참고용으로만 계산·표기하고 정량 비교에는 포함하지 않는다.**
- 사용자가 확인한 대로 IEF-PCM으로 진행하되, CSV 자체가 이 케이스를 "C-PCM"·`relative_model_sensitivity_only`·"not the same thermodynamic cycle"로 이미 규정하고 있으므로 정확 재현이 아닌 **모델 민감도 비교**로 결과를 보고한다.
- **차단 이슈 1 (신규 발견, 확인 필요)**: 원격 서버의 시드 `SSIP_000000_0001.opt_q.json`을 확인한 결과 `"status": "failed"`, `"error": "Geometry optimization did not converge within 200 steps"`. 즉 사용자가 전달한 `SSIP_000000_0001.q_opt.xyz`는 **DFT 최적화가 수렴하지 않은 채 중단된 마지막 구조**다. 이 위에 n=1~5 파이프라인 전체를 쌓는 것은 위험 — 7절 참고, 진행 방식 확인 필요.
- **차단 이슈 2 (신규 발견, 확인 필요)**: `chemrxiv-2025-ndqzk_v4.pdf` 본문을 직접 읽어 확인한 결과, 이 논문은 Li/Li+에 대해 "constant, vacuum-based reference"(전통적 방식)를 명시적으로 **쓰지 않는다**("a departure from a significant body of computational literature in which a constant, vacuum-based reference of 1.4 V is applied", p.16). 대신 **FeCp+/0(ferrocenium/ferrocene) 실험값을 매개로 한 상대 보정** 방식을 쓴다(8절 참고). `reference_electrode.INVALID_TEMPLATE.json`의 단순 `absolute_potential_V` 스키마에 이 보정값을 어떻게 채울지 결정 필요.

## 1. 배경 조사에서 확인된 사실

| 항목 | 확인 결과 |
|---|---|
| `03.run_dft_pyscf.sh` | 헤더에 "LEGACY/schema-v1, canonical은 run_redox_pipeline_v2.py 또는 test_v2.sh"라고 명시. v1 stage3/4/5 스크립트명이 v2와 다름(혼용 불가) |
| stage1~5 스크립트(사용자 요청분) | 전부 schema-v2 계약. `stage5_direct_solution_thermochemistry.py`는 `--reference-profile-json`(필수), `--thermal-model {rrho,qrrho,both}`(필수), `--thermal-phase`가 `--solvent-model`과 정확히 일치해야 함 |
| `run_redox_pipeline_v2.py` | `--max-jobs-per-stage` 옵션 없음(v1에만 있었고 기본값도 `None`=무제한이라 "default 3"의 근거가 아님) |
| Li+(EC)_n 구조 | 로컬/저장소에 xyz 파일 0건. `02.run_index_cluster_fragments.sh`는 원격 MD 트라젝토리 필요, 이 환경에서 재현 불가. 사용자가 원격 서버 시드 경로와 Li+(EC)5 xyz(51원자, Li1C15H20O15)를 제공함 |
| `validation_test_ami.py` | Li+(EC)1-4 **ACS AMI 논문(DOI 10.1021/acsami.5b05552)** 전용 lane. `EXPECTED_FULL_FORMULA=Li1C15H20O15`(정확히 n=5 시드와 일치). `prepare`는 EC 제거로 n=1~4 서브셋 생성(범용, eps 무관). `screen/select/redox/compare`는 B3LYP/6-311++G(d,p)/PCM eps=89.78에 하드코딩(`validation_test_ami.py:672,704,760,762,801,827,1045`) — eps=33.6에는 사용 불가 |
| `benchmark_cases.csv` pcm_smd_liec1~4_cpcm | `solvent_parameters="C-PCM; epsilon=33.6"`(IEF-PCM 아님), `match_level=relative_model_sensitivity_only`, `audit_note="Current direct-solvent energy is not the same thermodynamic cycle"` — 애초에 정확 재현용 데이터셋이 아님 |
| `reference_electrode.INVALID_TEMPLATE.json` | 전 필드 placeholder(`INVALID_TEMPLATE_REPLACE_WITH_*`), `absolute_potential_V: null`. `pcm_eps: 20.0`(더미)도 33.6으로 교체 필요 |
| 로컬 실행 환경 | 이 Windows 환경에는 `python` 실행 alias조차 없음(Microsoft Store 유도됨) → 실제 계산은 원격 GPU 서버에서 실행하는 것으로 가정. 여기서는 스크립트/설정 파일만 작성 |

## 2. 최종 파이프라인 설계

```
[원격 서버 시드]  SSIP_000000_0001.q_opt.xyz (n=5, Li1C15H20O15, Q=+1, spin=0)
      + 대응 metadata json (fragments 정의 포함, stage1 산출물)
                      │  (사용자가 로컬로 복사)
                      ▼
Step A: validation_test_ami.py prepare  ──▶  n=1,2,3,4 서브셋 xyz + generation_manifest.json
                      │
                      ▼ (n=5는 시드 그대로 별도 입력으로 포함)
Step B: 5개 n 각각에 대해 metadata_file,cluster_file 1행짜리 input CSV 생성
                      │  (5개 CSV, 서로 독립 → 병렬화 지점)
                      ▼
Step C: run_liec_n_pcm.sh (신규, test_v2.sh 패턴)
        → run_redox_pipeline_v2.py --stages all
          --solvent-model pcm --pcm-method IEF-PCM --pcm-eps 33.6 --pcm-lebedev-order 29
          --opt-xc wb97x-d3bj --opt-basis def2-svpd
          --final-xc wb97x-d3bj --final-basis def2-tzvpd
          --thermal-phase pcm --thermal-model both
          --direction-mode reduction
          --reference-profile-json profiles/reference_electrode.<filled>.json
        (n=1..5 각각 백그라운드 프로세스로 동시 실행, project-root를 n별로 분리)
                      ▼
Step D: 각 n의 results_stage5/json/*.direct_solution.json에서
        electrode_potential_V_by_model.{rrho,qrrho} 추출
                      ▼
Step E: benchmark_cases.csv의 pcm_smd_liec{1..4}_cpcm.reference_value 와 대조 표 작성
        (n=5는 참고 행으로만 표기, 오차 계산 제외)
```

### Step A — 구조 준비
- 사용자가 원격 서버에서 다음 두 파일을 로컬로 복사해서 전달:
  1. `results_stage1/xyz/SSIP_000000_0001.q_opt.xyz` (이미 내용 확보함)
  2. 같은 태그의 stage1 metadata json (예상 경로 `results_stage1/json/SSIP_000000_0001.opt_q.json`) — `fragments` 정의가 반드시 있어야 `prepare`가 EC를 하나씩 제거할 수 있음. 이 파일이 없으면 xyz의 원자 순서(Li 1개 + EC 10원자 블록 5개, 정확히 블록 단위로 이미 정렬돼 있음)를 근거로 fragments를 재구성하는 보조 스크립트를 별도로 작성해야 함(가능하지만 원본 metadata 확보가 우선).
- `python validation_test_ami.py prepare <metadata.json> --source-xyz SSIP_000000_0001.q_opt.xyz --coordinate-unit angstrom --output-root runs/liec_n_pcm/prepare` 실행 → n=4,3,2,1 서브셋(각 1개씩, 총 4개) + `generation_manifest.json` 생성.
- n=5는 원본 시드를 그대로 복사해 다섯 번째 입력으로 편입.

### Step B — 입력 CSV
- `run_redox_pipeline_v2.py`는 `metadata_file,cluster_file` 2열 CSV를 입력으로 받음. n별로 1행짜리 CSV 5개(`liec1.csv` ~ `liec5.csv`)를 생성 — n마다 대표 구조 1개만 넣으므로 "default 3(seed ensemble) → 1개"가 자연히 달성됨.

### Step C — 신규 스크립트 `run_liec_n_pcm.sh`
- `test_v2.sh`를 감싸는 형태로 작성. n=1..5에 대해 `test_v2.sh liecN.csv runs/liec_n_pcm/n${N} profiles/reference_electrode.<filled>.json` 을 각각 백그라운드(`&`)로 실행하고 `wait`로 5개 모두 종료를 기다림(사용자 요청: "5개의 n에 대하여 병렬로 계산 수행").
- 환경변수: `OPT_XC=wb97x-d3bj OPT_BASIS=def2-svpd FINAL_XC=wb97x-d3bj FINAL_BASIS=def2-tzvpd SOLVENT_MODEL=pcm THERMAL_PHASE=pcm PCM_METHOD=IEF-PCM PCM_EPS=33.6 PCM_LEBEDEV_ORDER=29 DIRECTION_MODE=reduction THERMAL_MODEL=both`.

### Step D/E — 결과 수집·비교
- 신규 스크립트 `collect_liec_n_pcm_results.py`(가벼운 helper)로 5개 n의 stage5 결과 json을 모아 표 형태로 정리하고, n=1~4는 `benchmark_cases.csv`의 `reference_value`와 나란히 출력(Δ = 계산값 − 논문값), n=5는 별도 표기.

## 3. "한개씩만(default:3개) 계산"에 대한 반영

사용자 확인: 통상 조성당 최소 3-seed conformer 앙상블을 도는 게 프로젝트 관례(README.md:159)이나, 이번 스크리닝은 n별 대표 구조 1개만 계산. `prepare`가 n당 정확히 1개 서브셋만 생성하고 Step B에서 n당 1행 CSV만 만들기 때문에, 별도의 "3개 중 1개 선택" 로직 없이 자연히 요구사항을 만족한다. (만약 추후 n당 3-seed 앙상블로 확장하고 싶다면 `prepare`의 EC 제거 조합을 3개까지 늘리는 옵션을 추가해야 하며, 이는 현재 범위 밖으로 별도 논의 필요.)

## 4. 만들 파일 목록 (계획 승인 후 작업)

| 파일 | 내용 |
|---|---|
| `gpu4pyscf_redox_project/run_liec_n_pcm.sh` (신규) | n=1..5 병렬 실행 오케스트레이터 (test_v2.sh 래핑) |
| `gpu4pyscf_redox_project/scripts/collect_liec_n_pcm_results.py` (신규) | stage5 결과 취합 + benchmark_cases.csv 대비 표 생성 |
| `gpu4pyscf_redox_project/profiles/reference_electrode.LiEC_PCM_33p6.json` (신규, 6절 값 확정 후) | INVALID_TEMPLATE을 실값으로 채운 사본 |
| `03.run_dft_pyscf.sh` | **수정 없음** |

## 5. 확정된 결정 사항 (질의 응답 반영)

1. 스크립트 대상: 새 스크립트 작성 (legacy 03.run_dft_pyscf.sh 보존).
2. 구조 소스: 원격 서버의 Li+(EC)5 stage1 산출물을 시드로 `prepare` 재사용.
3. "default 3"의 의미: 조성당 3-seed 관례를 1개로 축소 — 맞음.
4. PCM 모델: IEF-PCM 33.6 그대로 진행(모델 민감도 비교로 보고).
5. 실행 환경: 로컬(Windows, 이 git 저장소 `redox_finder_es`, branch `validation_ThermCorr_and_BornHaberCycle`, remote `github.lgensol.com/rhosh/redox_finder_es`)에서 스크립트를 작성 후 **git push**로 반영 → 원격 GPU 서버가 pull해서 실제 계산 실행.
6. 참조 논문: `10.26434/chemrxiv-2025-ndqzk-v2`, 로컬 PDF `validation_data/chemrxiv-2025-ndqzk_v4.pdf` 확보·직접 확인함.

## 6. 결정 반영 (2차 확인 완료)

1. **시드 구조**: n=5(SSIP_000000_0001)는 미수렴이라 폐기. 대신 사용자가 제공한 **SSIP_000000_0002(n=4, Li1C12H16O12, fragments 포함, status=success)**를 기준 시드로 채택. 다만 이 구조는 `pcm_eps=18.5`, `max_geometry_steps=100`으로 최적화된 것 — 우리는 eps=33.6로 다시 돌리므로 이 좌표는 "좋은 초기 추정값"으로만 쓰고, 우리 pipeline의 stage1이 eps=33.6에서 처음부터 재수렴시킨다.
   - n=1,2,3: SSIP_000000_0002의 fragments 메타데이터 기준으로 `validation_test_ami.py prepare`가 EC를 1개씩 제거해 파생.
   - n=4: SSIP_000000_0002 자체(제거 없이 그대로) 사용.
   - n=5: 별도 성공 candidate가 없어, 폐기된 SSIP_000000_0001의 **마지막(미수렴) 좌표를 초기 추정값**으로 재사용해 우리 pipeline의 stage1(eps=33.6, max_geometry_steps=100)을 처음부터 다시 돌린다. 200 스텝에서도 안 되던 게 100 스텝으로 줄여서 되리라는 보장은 없음 — **이 부분은 실행 중 수렴 실패 가능성이 가장 높은 지점으로 별도 표시**하고, 실패 시 대체 candidate가 필요하면 그때 다시 요청.
2. **Stage1 max geometry step**: 전 n 공통으로 `max_geometry_steps=100`(200 아님)으로 설정. `stage1_optimize_reference_q.py`가 이 옵션을 받는지 확인 후 CLI에 명시.
3. **Reference electrode 보정 (정정)**: 논문의 FeCp+/0 상대보정(8절)은 채택하지 않고 전통적 vacuum-based Li/Li+ 절대전위 1.4 V를 사용한다. `redox_reference.py`의 환산식 `E(vs ref) = -ΔG/n - E_abs(ref)`에 따라 **`absolute_potential_V = +1.4`**가 올바르다. 이전 -1.4 설정은 기준전위를 빼는 대신 더해 모든 reduction potential을 +2.8 V 이동시켰다.

## 7. [신규] 시드 구조 미수렴 문제

전달받은 `results_stage1/json/SSIP_000000_0001.opt_q.json` 내용:
```json
"status": "failed",
"error": {"type": "RuntimeError",
  "message": "Geometry optimization did not converge within 200 steps (geomeTRIC reported converged=False)."}
```
즉 `SSIP_000000_0001.q_opt.xyz`(51원자, Li+(EC)5)는 **wb97x-d3bj/def2-svpd/PCM 최적화가 200 step 안에 수렴하지 못하고 중단된 마지막 구조**다. 이 구조에서 파생한 n=1~4 서브셋 전부가 "미수렴 부모 구조"를 물려받게 되어, stage1을 다시 돌려도 각 서브셋마다 유사한 수렴 문제가 재발할 위험이 있다.

옵션:
- **A. 재수렴 시도** — 이 구조를 초기값으로 stage1을 다시 실행하되 `--max-opt-steps`(또는 동일 역할 옵션)를 늘리거나 더 느슨한/타이트한 초기 신뢰반경으로 재시도. 원격 서버에서 사용자가 실행해야 함(로컬엔 GPU/PySCF 없음).
- **B. 다른 candidate 사용** — `pure_EC/3.00A_Li` 아래 `SSIP_000000_0001` 외에 다른 태그(0002, 0003…)로 Li+(EC)5 조성의 성공한(status="success") stage1 결과가 있는지 원격에서 확인 후 그걸 시드로 교체.
- **C. 미수렴 구조를 그대로 시드로 사용** — n=1~5 서브셋 생성 후 어차피 각각 stage1(`stage1_optimize_reference_q.py`)을 다시 돌리므로, 원래 미수렴 좌표는 "초기 추정값"일 뿐이고 각 n의 stage1이 각자 수렴을 시도한다는 논리. 다만 원본이 아예 nonsense 구조(발산)라면 이 논리가 깨질 수 있어 위험도가 A/B보다 높음.

**권장: B → A → C 순으로 시도**. 원격 서버에 다른 successful Li+(EC)5 candidate가 있는지 먼저 확인 부탁드립니다.

## 8. [신규] FeCp+/0 기반 Li/Li+ 보정 방식 (논문 원문 확인)

`chemrxiv-2025-ndqzk_v4.pdf`(p.16, "Reduction potentials versus Li/Li+ via ferrocenium/ferrocene") 직접 확인 결과, 이 논문은 **전통적인 vacuum-based 고정 상수(1.4 V)를 명시적으로 거부**하고 FeCp+/0 실험값 기반 보정을 쓴다:

```
Ered(vs Li/Li+) = Eref(FeCp+/0) + Ecalc(FeCp+/0) - E_calc(species) + Γ
```
- `Eref(FeCp+/0) = 3.25 V vs Li/Li+` — 실험값, 1M LiPF6/EC:EMC(1:1) 중 FeCp+/0 CV, 출처: O'Laoire et al., *Electrochim. Acta* 54(26):6560-6564 (2009).
- `Ecalc(FeCp+/0)` — FeCp+/0 산화환원의 자체 계산값(같은 방법/용매모델로 별도 계산 필요).
- `Γ` — 전자구조법의 gas-phase adiabatic IP 오차 보정. B97X(-D3BJ)는 **Γ = -4.30 kcal/mol**(-0.1865 V), DLPNO-CCSD(T)는 +3.06 kcal/mol. 출처: Rudshteyn et al., *J. Chem. Theory Comput.* 18(5):2845-2862 (2022).
- eps=33.6은 C-PCM/SMD 모두에 공통 적용(위 세 문헌 중 Hall/Self/Dahn, *J. Phys. Chem. C* 119(39):22322-22330 (2015) 근거).
- 논문이 명시한 **총 보정값**: B97X-D3BJ/def2-TZVPD + **SMD**에서 `Eref+Ecalc+Γ = 1.43 V`. (C-PCM 전용 총 보정값은 본문에 없음 — Appendix Table 4 언급은 있으나 로컬 PDF 텍스트 추출로는 위치를 찾지 못함, 별도 SI 문서 필요 가능성.)

`reference_electrode.INVALID_TEMPLATE.json`의 `absolute_potential_V`(단일 스칼라)에 이걸 어떻게 반영할지 두 옵션:
- **A. 논문의 SMD 총보정값(1.43 V) 그대로 사용** — 빠르고 출처 명확(위 인용), 다만 우리는 IEF-PCM을 쓰므로 "SMD에서 유도된 상수를 IEF-PCM 계산에 적용"이라는 근사 한 겹이 추가됨. CSV가 이미 이 세트를 `relative_model_sensitivity_only`로 규정하고 있어 이 근사는 그 틀 안에 있다고 볼 수 있음.
- **B. 우리 조건(IEF-PCM, wb97x-d3bj/def2-svpd→def2-tzvpd, eps=33.6)에서 FeCp+/0을 직접 계산** → `Ecalc(FeCp+/0)`을 자체 산출하고 `Eref=3.25V`, `Γ=-0.1865V`(B97X 값 그대로, 방법 의존적이라 solvent-model 무관하게 재사용 가능)와 합산해 IEF-PCM 전용 총보정값을 만듦. 더 엄격하지만 FeCp+/FeCp 한 쌍의 gas+solution 계산이 추가로 필요(대략 n=1개 계산 분량 추가).

**권장: A로 1차 진행**하고(빠른 결과 확보), 이후 필요시 B로 정밀화. 어느 쪽으로 할지 확인 부탁드립니다.

## 9. 현재 구현 (2026-08-18 direct-solution 디버깅)

사용자가 지정한 성공 stage-1 artifact 3개를 독립 seed로 사용한다. 각 artifact의 `input_xyz_path`에서 n=1..4를 만들고, 총 12개 구조를 계산한다.

| 파일 | 내용 |
|---|---|
| `profiles/reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json` | `absolute_potential_V=+1.4`; 코드 식에서 이를 빼서 Li/Li+ 기준으로 환산. 논문의 FeCp+/0 상대보정(8절)은 미채택 — 논문 값(benchmark_cases.csv)은 그대로 두고 우리 계산에만 적용 |
| `scripts/prepare_liec_n_conformers.py` | 세 stage-1 JSON과 `input_xyz_path`/hash/state/fragment 계약을 검증하고, Li–carbonyl-O 거리 기준으로 n=1..4의 self-contained metadata/XYZ 12쌍 생성 |
| `scripts/redox_common.py` | 모든 geometry point에서 SCF retry+unshifted cleanup이 수렴한 뒤에만 gradient 계산; geomeTRIC threshold를 명시적으로 고정·기록 |
| `scripts/radical_analysis.py` | 최종 수렴 `mf_sp`를 재사용해 primary standard Löwdin 및 meta-Löwdin cross-check spin/SOMO population, spin-density/SOMO cube, SVG/PyMOL 시각화 및 generic radical-fragment 판정 |
| `run_liec_n_pcm.sh` | n=1..4×3 conformer의 stage1→2→(3 진단)→4→5 실행. `FORCE=1`은 initial geometry부터 새 세대, `FORCE=0`은 strict SHA/identity 검증 후 resume, stage5 state-cache 강제 재계산, GPU 동시작업 기본 1개 |
| `scripts/collect_liec_n_pcm_results.py` | 12개 결과와 누락을 모두 표시하고, Q와 Q−1의 sampled minimum을 각각 독립 선택. Table 4에는 electronic-only 값만 비교하며, 각 conformer의 radical 분류·우세 fragment·standard/meta-Löwdin agreement·SVG/PyMOL/cube 경로도 같이 수집 |

**설계 근거 요약**
- stage1/stage4의 max-step 또는 geometry-point SCF 실패는
  `geometry_retry.md`의 bounded checkpoint 정책으로만 재시도한다. `FORCE=0`은
  검증 가능한 실패 checkpoint에서 이어가고, `FORCE=1`은 prepared initial
  geometry에서 새로 시작한다. OOM·provenance 오류·임의 예외는 자동 geometry
  retry 대상으로 승격하지 않는다.
- `run_redox_pipeline_v2.py`/`test_v2.sh`는 `max_geometry_steps=200`을 내부 검증에서 기대(코드 확인: `expected_stage4_method["max_geometry_steps"]=200`)해서 100으로 바꿀 방법이 없음 → **stage1~5 스크립트를 직접 호출**하는 방식으로 전환(사용자가 원래 요청한 5개 스크립트 그대로 사용).
- stage4(adiabatic relaxation)는 stage3가 아니라 **stage2의 frontier_json을 입력으로 받음** — stage3(fixed-geometry vertical)와 stage4(adiabatic)는 서로 독립된 분기이고, stage5(최종 열화학)는 frontier_json + stage4의 adiabatic_json만 필요. 따라서 stage3는 진단용으로만 돌리고 실패해도 파이프라인을 막지 않음.
- `validation_test_ami.py prepare`는 소스가 정확히 Li1C15H20O15(51원자)여야 한다는 내부 검증(`EXPECTED_FULL_FORMULA`, 라인 439)이 있어 n=4 구조로는 호출 불가 — n=5 소스(미수렴 좌표라도 무방, prepare는 DFT를 안 돌리고 원자 그룹만 재배열)로만 호출 가능. n=4는 prepare를 거치지 않고 실측 성공 구조를 그대로 사용.

## 10. 남은 리스크·확인 필요

1. **sampling 한계**: 독립 minima는 제공된 세 seed 안의 최저점이지 global minimum의 증명은 아니다. 일부 conformer가 실패하면 collector가 `partial_success`로 표시한다.
2. **electronic-root 한계**: 수렴은 lowest SCF solution을 보장하지 않는다. Standard/meta-Löwdin 및 SOMO/cube가 서로 다른 fragment를 지목하면 우선 cube를 직접 확인하고, 그 결과가 실제 결론을 바꿀 때만 해당 case의 stability/state-following 검사를 검토한다.
3. **실행 위치**: GPU4PySCF/PySCF가 설치된 원격 서버에서 실행해야 한다. 로컬 Windows에는 Python/PySCF runtime이 없어 shell/static 검증만 가능하다.
4. **stage2 이후 파일명 태그 일치**: 스크립트는 `tag`가 stage1~4에서 그대로 유지된다고 가정(예: `LiEC1_source`~`LiEC4_source`). 실제 실행 로그에서 파일명이 예상과 다르면 `ls`/`glob` 패턴을 조정해야 할 수 있음 — 첫 실행 시 `n1/run.log` 등을 먼저 확인 권장.

## 11. [이력·현재 실행 계약 아님] single-seed에서 n=5를 제외한 이전 변경

사용자 결정: n=5(미수렴 시드 기반)는 제외하고 **n=1,2,3,4만** 진행. 이에 따라 설계를 다음과 같이 단순화함:

- **n=4**: `inputs/liec_n_pcm/n4_source/LiEC4_source.json`(SSIP_000000_0002, 서버에서 eps=18.5로 실제 수렴한 구조) 그대로 사용.
- **n=1,2,3**: `validation_test_ami.py prepare`(Li+(EC)5 전용, `EXPECTED_FULL_FORMULA` 강제 검증 있어 n=4 소스로는 호출 불가, 9절 참고)를 더 이상 쓰지 않고, **LiEC4_source 좌표에서 직접 계산으로 파생**. Li-to-carbonyl-O 거리(prepare()와 동일한 canonical-nested 판단 기준)를 직접 계산해 다음과 같이 순위를 매기고, 가장 먼 EC부터 제거:
  - EC 순위(가까운→먼): rank1 d=1.9322 Å, rank2 d=1.9502 Å, rank3 d=1.9581 Å, rank4(제외) d=1.9694 Å
  - n=3 = rank1+2+3, n=2 = rank1+2, n=1 = rank1
  - 결과: `inputs/liec_n_pcm/n{1,2,3}_source/LiEC{1,2,3}_source.{xyz,json}` (각 파일에 거리·유래를 provenance_note로 기록)
- **n=5 관련 파일**(`n5_source/LiEC5_source.*`)은 로컬에 남겨두되 git에는 올리지 않음(사용자 지시) — `run_liec_n_pcm.sh`도 더 이상 참조하지 않도록 수정함.
- `run_liec_n_pcm.sh`, `collect_liec_n_pcm_results.py` 모두 n=1..4로 범위 축소해 갱신 완료.

이 변경으로 파이프라인이 n=5의 수렴 불확실성(10절 항목1)과 완전히 무관해짐 — 남은 리스크는 10절의 2~4번(실행 위치, git 반영, 태그 매칭)만 유효.
