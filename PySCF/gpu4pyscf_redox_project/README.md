# GPU4PySCF Redox Pipeline

## 목적과 범위

전해질(Li+/PF6- 등) MLIP MD snapshot에서 추출한 **클러스터**의 산화환원성을 예측하는 것이 목적이다.
단분자가 아니라 클러스터 단위로, 클러스터 조성(양이온/음이온 개수차)이 정하는
**reference charge Q** 상태에서의 HOMO, LUMO, reduction potential(RP), oxidation
potential(OP)을 구하는 것이 핵심 산출물이다.

- **범위 밖:** 클러스터의 분해 안정성(decomposition stability)은 다루지 않는다.
- **범위 안:** Q-1(환원)/Q+1(산화) 상태에서 spin density, attachment/hole density를
  살펴 어느 fragment가 radical을 갖는지(=radical fragment 식별)만 확인한다.
  `make_spin_density_cube.py` / `stage5`의 spin-density cube 출력이 이 목적으로 쓰인다.
  fragment 단위의 분해 반응 경로나 결합 파괴 여부는 분석하지 않는다.

## 계산 방법론

- Born-Haber cycle(진공 계산 + 별도 solvation free energy 보정)을 쓰지 않고,
  **implicit solvation 안에서 직접** Q, Q-1, Q+1의 geometry optimization + SPE를 수행해
  에너지 차이로 RP/OP(및 vertical/adiabatic EA/IP)를 얻는다.
  - 장점: solvation model을 한 번만 선택하면 되고, Born-Haber처럼 진공 최적화 구조와
    solvation 보정을 따로 맞출 필요가 없다.
  - 대가: solvation model(SMD 커스텀 EC 파라미터 또는 IEF-PCM) 선택이 RP/OP 절대값에
    직접 영향을 준다. 상대값(RP-OP 차이, 같은 클러스터의 EA-IP 비교)에서는 cavity
    term처럼 geometry에만 의존하는 항이 어느 정도 상쇄되지만, Q/Q±1 사이에 geometry가
    바뀌므로 완전히 상쇄되지는 않는다.
- Input: MLIP snapshot에서 뽑은 cluster (조성별 charge는 Li+/PF6- 개수차로 결정) →
  (1) geometry optimization: PySCF, wB97X-D3(BJ)/def2-SVPD → (2) SPE: PySCF,
  wB97X-D3(BJ)/def2-TZVPD. Reduced/oxidized cluster는 Q 상태로 최적화된 구조에서
  전하만 바꿔 동일한 절차(geometry opt + SPE)를 반복한다(stage5).
- xc/basis/solvent model은 모두 CLI 옵션으로 override 가능하다
  (`--solvent-model {smd,pcm}`, `--pcm-method`, `--pcm-eps`, `--pcm-lebedev-order`,
  각 stage의 `OPT_SETTINGS`/`FRONTIER_SETTINGS`).

### IEF-PCM 단일화에 대해 (계산비용/수렴 개선 목적)

Born-Haber을 쓰지 않는 직접 용액상 방식에서 solvation model을 SMD(커스텀 EC
파라미터) 대신 **IEF-PCM만** 쓰는 것 자체는 방법론적으로 문제가 되지 않는다 —
어차피 지금도 RP/OP는 같은 solvation model로 계산된 Q/Q±1 에너지 차이이므로,
SMD의 비정전기 항(cavitation/dispersion/structural)이 정확히 어떤 값이든 모델을
하나로 고정하면 내부 일관성은 유지된다. 다만 아래는 유의해야 한다.

1. **절대값이 달라진다.** SMD는 정전기 항 외에 cavitation/dispersion/structural
   같은 비정전기 항을 포함하지만 IEF-PCM은 정전기 항만 계산한다. 같은 지오메트리에서도
   RP/OP 절대값이 SMD 대비 이동하므로, 기존 SMD 결과와 IEF-PCM 결과를 직접 비교하려면
   반드시 같은 solvent model로 다시 계산해야 한다(섞어서 비교 불가).
2. **수렴 문제의 실제 원인은 solvent model보다 diffuse basis(def2-SVPD/def2-TZVPD)
   + 전하를 띤 상태(Q-1/Q+1, 특히 PF6- 등 음이온)의 조합일 가능성이 크다.** diffuse
   함수는 cavity 경계 밖으로 전자가 새는 문제를 SMD든 IEF-PCM이든 동일하게 겪는다.
   solvent model을 IEF-PCM으로 통일하면 SMD의 추가 cavity discretization/dispersion
   평가가 빠져 **계산비용은 줄지만, 위 diffuse-basis 관련 수렴 문제까지 해결해주진
   않는다.** 수렴 문제가 계속되면 `--pcm-lebedev-order` 상향, 또는 basis를
   def2-SVPD/TZVPD보다 diffuse가 적은 조합으로 바꾸는 것을 함께 검토해야 한다.
3. **현재 알려진 이슈:** `redox_common.OPT_SETTINGS`/`stage2_frontier_screen_q.FRONTIER_SETTINGS`
   딕셔너리에는 `"solvent": "IEF-PCM"`이라는 정적 문자열이 들어 있지만, 실제 실행되는
   solvent model은 각 stage 스크립트의 `--solvent-model` 인자(기본값 `smd`)로 결정된다.
   즉 `--solvent-model`을 지정하지 않고 실행한 기존 결과 JSON은 실제로는 SMD(EC)로
   계산됐음에도 `method.solvent` 필드에는 `"IEF-PCM"`이라는 문자열이 남아 있을 수 있다
   (`solvent_model` 필드 자체는 정확함). IEF-PCM으로 전환하기 전에 과거 결과를 볼 때는
   `method.solvent` 대신 top-level `solvent_model` 필드를 신뢰해야 한다.

## 산출물의 이론적 한계 (중요 — TODO)

**현재 stage1-5는 frequency 계산, ZPE(zero-point energy), 열·엔트로피 보정을 전혀
수행하지 않는다.** 따라서 stage5(adiabatic)가 내는 `adiabatic_ea_eV`/`adiabatic_ip_eV`
및 stage2-4의 vertical 값은 엄밀히 말하면 **PCM 하에서의 adiabatic/vertical electronic
attachment(또는 detachment) energy**이며, **Gibbs 자유에너지(ΔG)가 아니다.**
RP/OP로 보고할 때는 이 차이를 반드시 명시해야 한다.

- [ ] **TODO:** frequency 계산을 추가해 ZPE + 열(thermal) + 엔트로피 보정을 넣고,
      electronic attachment/detachment energy를 실제 Gibbs 자유에너지 기반
      RP/OP로 전환한다. (frequency 계산은 계산비용이 커서 별도 stage로 분리하는 것을
      고려 중이며, 이번 개선 범위에는 포함되지 않는다.)

## Redox 방향 안전 기본값 (charge-extremizing 방지)

총전하 Q가 이미 한쪽으로 치우친 클러스터를 같은 방향으로 더 미는 것 —
**음이온(Q<0)을 추가 환원**하거나 **양이온(Q>0)을 추가 산화** — 은
(a) 추가 전자가 들어갈 저에너지 오비탈이 없거나 결합 전자를 뽑아내는 조건이라
SCF/geometry 수렴이 취약하고, (b) PF6⁻ + e⁻ → PF5 + F⁻ 같은 실제 분해 반응과
겹쳐서 최적화가 "수렴 성공"하면서도 결합이 끊어진 구조로 안착할 수 있다.

그래서 기본 동작은 **안전한 방향만** 수행한다:

- Q > 0 → reduction만, Q < 0 → oxidation만, Q == 0 → 양방향 모두 (중성→이온은 정상).
- charge-extremizing 방향은 stage3/4/5 모두에서 기본적으로 막혀 있고, 실행하려면
  명시적으로 `--allow-extreme-charge`를 줘야 한다(스크립트 직접 실행 시에는 해당
  방향이 `RuntimeError`로 거부됨).
- `run_redox_pipeline.py`의 `--adiabatic-mode`는 기본값이 `safe`로,
  클러스터별로 위 규칙에 맞는 방향만 자동 선택한다. `safe`는
  `--allow-extreme-charge`가 있어도 extremizing 방향을 절대 실행하지 않는다.
  `reduction`/`oxidation`/`both`는 방향을 강제하되 extremizing은 여전히
  `--allow-extreme-charge`를 요구한다.

## Geometry 무결성(intact) 체크

stage1(Q 최적화)과 stage5(Q±1 relaxation)는 최적화 전/후 공유 결합 연결성을
covalent radii 기반으로 비교해 결과 JSON에 `integrity` 블록을 남긴다:

- `intact`: 초기 구조에 있던 공유결합이 끊기지 않았고(cleavage 없음) 새 결합도
  생기지 않았으면 `true`.
- `bonds_broken`/`bonds_formed`: 변화한 결합의 원자쌍·원소·전후 거리.
- Li/Na/K 같은 알칼리 양이온은 이온 배위(coordination)라 매 relaxation마다
  이동하므로 공유결합 판정에서 **제외**한다(P-F 절단, carbonate ring-opening 같은
  공유 골격 파괴에만 반응).

이건 분해 화학을 모델링하는 게 아니라, redox 에너지를 신뢰하기 전에 사람이
프래그먼트가 깨진 결과를 걸러낼 수 있게 하는 **신호**다. `intact:false`여도 계산은
실패로 처리하지 않고 값은 그대로 기록되며, 카탈로그(`catalog.jsonl`)에도
`intact` 필드로 함께 남는다.

## Pipeline 개요

| Stage | 스크립트 | 내용 |
|---|---|---|
| 1 | `stage1_optimize_reference_q.py` | Q geometry optimization |
| 2 | `stage2_frontier_screen_q.py` | Q의 HOMO/LUMO(frontier orbital) + SPE(reused by 3/4/5) |
| 3 | `stage3_vertical_reduction_qm1.py` | Q geometry에서 Q-1 SPE만 (vertical EA) |
| 4 | `stage4_vertical_oxidation_qp1.py` | Q geometry에서 Q+1 SPE만 (vertical IP) |
| 5 | `stage5_adiabatic_relaxation.py` | Q-1 또는 Q+1을 relax 후 SPE (adiabatic EA/IP) + spin-density cube |

`run_redox_pipeline.py`가 각 stage의 성공/실패, geometry hash, method signature를
검사해 필요한 클러스터만 다시 계산하는 resume-aware driver다.

## 계산조건(xc/basis)을 바꿀 때 — 코드베이스를 복제하지 말 것

`PySCF_B3LYP_6-311Gdp/`는 이 프로젝트 전체를 복제해 `redox_common.OPT_SETTINGS`/
`stage2_frontier_screen_q.FRONTIER_SETTINGS`의 `xc`/`basis` 상수 4줄만 바꾼
것이었다. 이제 stage1/2/5(opt_level=low일 때만)와 `run_redox_pipeline.py`가
`--xc`/`--basis` CLI 옵션을 지원하므로, 별도 트리를 만들 필요 없이 예를 들어

```
python run_redox_pipeline.py --input-csv ... --xc B3LYP --basis "6-311++G(d,p)" \
    --solvent-eps 18.5 ...
```

로 동일 코드베이스에서 다른 xc/basis 조건을 실행할 수 있다. stage3/4는 별도
xc/basis 옵션이 없다 — stage2가 저장한 method를 그대로 재사용하는 구조이므로
자동으로 stage2에서 지정한 조건을 따른다. stage2의 "final energy" 설정은
`level: "final"` 태그로 구분되며(이전 버전은 `basis`가 literal하게
`def2-tzvpd`인지로 확인했음), stage3/4/5는 이 태그가 없는(과거) 결과는
`level="final"`로 간주해 하위호환을 유지한다.

**`PySCF_B3LYP_6-311Gdp/` 자체는 삭제하지 않았다.** 과거 실행 결과가 그 안에
남아 있을 수 있어 삭제는 사용자가 직접 판단해서 진행해야 한다. 새 계산부터는
위 방식으로 단일 코드베이스를 쓰는 것을 권장한다.

## 계산 카탈로그 (calc_id)

stage1-5는 각 실행마다 `<project_root>/pipeline/catalog.jsonl`에 한 줄씩
`{calc_id, tag, stage, status, output_json_path, ...*_signature, ...*_sha256,
wall_time_sec, recorded_at}`를 append한다. `calc_id`는 `tag` + `stage` +
해당 결과에 들어있는 모든 `*_signature`/`*_sha256` 필드로 만든 sha256
해시라서, xc/basis/solvent 조건이나 `--output-dir` 트리가 달라도 "정확히 이
계산"을 하나의 ID로 조회할 수 있다. 기존 `results_stage*/{json,xyz,logs}`
디렉토리 구조나 `run_redox_pipeline.py`의 resume 로직은 그대로이며, 카탈로그는
조회 편의를 위해 추가된 것일 뿐이다.

## 알려진 이슈 / 진행한 개선 (2026-08-13, `plan.md` 참조)

- Geometry optimization이 max iteration(기존 100 → 200)에 도달했는데도 성공으로
  처리되던 문제를 수정함(`run_geometry_optimization`이 명시적으로 수렴 여부를
  검사하고, 수렴 실패 시 해당 stage 결과를 `status: "failed"`로 기록).
- `carbonyl_li_representative_dedup.py`의 대표 구조 중복제거 결과 CSV에
  `merged_metadata_files`/`merged_cluster_files` 컬럼을 추가해 어떤 파일이 어느
  대표 구조로 합쳐졌는지 추적 가능하게 함.
- 중심 fragment가 anion(PF6 등) 같은 다원자 fragment일 때
  `carbonyl_li_representative_dedup.py`의 `find_center_position`이 항상 실패해
  모든 row가 "NO_CARBONYL"로 뭉개지던 버그를 수정(단원자 좌표 대신 center of
  geometry 사용).
- 계산조건(xc/basis/solvent)이 늘어날수록 코드베이스/결과 디렉토리 관리가
  어려워지는 문제 — `--xc`/`--basis` 오버라이드와 계산 카탈로그(위 두 절)로 대응.
