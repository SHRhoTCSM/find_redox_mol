# Redox pipeline 개선 계획 (2026-08-13)

## 배경 요약 (README에도 반영될 내용)
- 목적: MLIP snapshot에서 뽑은 전해질 클러스터의 **reference charge Q**(Li+/PF6- 개수차로 정해짐) 상태 HOMO/LUMO/RP/OP를 얻는 것. 단분자가 아니라 클러스터 단위.
- 분해 안정성(decomposition stability)은 범위 밖. 대신 spin density / attachment-hole density로 radical fragment만 식별.
- Born-Haber cycle이 아니라 **implicit solvation에서 직접** Q/Q±1 에너지를 구하는 방식(stage1-5). 추후 frequency term(ZPE/열보정)을 추가해 더 나은 RP/OP를 얻을 계획.
- 현재 stage1-5는 frequency/ZPE/열·엔트로피 보정이 없어 산출값은 엄밀히 **PCM adiabatic electronic attachment energy**이며 Gibbs 자유에너지가 아님.

## 왜 한 번에 처리하지 않는가
6개 요청은 위험도와 필요한 의사결정이 서로 다름:
- 1, 2: 문서/이론 서술 추가 — 낮은 위험, 즉시 진행 가능.
- 3: 크리티컬 버그 수정 — 명확한 요구사항(200 step, 수렴 시에만 success), 즉시 진행 가능하나 pyscf 버전별 `optimize()` 동작을 신뢰할 수 없어 명시적 검증 로직을 새로 넣어야 함.
- 4: 신규 provenance 로깅 — 저장 형식만 결정하면 낮은 위험.
- 5: `carbonyl_li_representative_dedup.py` 등에서 "중심=Li, 1원자 fragment" 가정이 박혀 있어 anion(PF6 등) 중심일 때 조용히 깨질 수 있음 — **점검 범위를 사용자가 정해야 함** (버그만 고칠지, PF6 중심용 화학 로직도 새로 만들지).
- 6: `PySCF_B3LYP_6-311Gdp/`가 `PySCF/gpu4pyscf_redox_project` 전체를 복제해 xc/basis 상수 4줄만 바꾼 것으로 확인됨. 즉 문제는 결과 디렉토리뿐 아니라 **코드베이스 복제**에도 있음 — 아키텍처 결정이 필요.

각 phase 끝에 결과를 보고하고 다음 phase로 넘어가겠습니다.

## 확정된 범위 (사용자 확인 완료, 2026-08-13)
- **요청 5**: 버그 방지만. anion(PF6 등) 중심일 때 크래시/조용한 오분류를 막는 데 그치고, anion 전용 화학적 근접도 분류는 신규 설계하지 않음.
- **요청 6**: 카탈로그 추가뿐 아니라 `PySCF_B3LYP_6-311Gdp/` 코드 복제도 통합 (xc/basis/solvent를 설정 프로필로 전환).
- **요청 3**: 지금은 `PySCF/gpu4pyscf_redox_project/`만 수정. `PySCF_B3LYP_6-311Gdp/` 사본은 Phase 5 코드 통합 시 자연스럽게 흡수됨(별도 재작업 없음).
- 실행 순서: Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5(가장 크므로 마지막).

---

## Phase 1 — 이론적 한계 명시 (요청 1, 2)
**파일:** `PySCF/gpu4pyscf_redox_project/README.md` (신규), `PySCF/gpu4pyscf_redox_project/plan.md`(본 파일, ToDo 섹션)

- README에 아래 내용 명시:
  - 클러스터 산화환원성 예측이 목적이며 분해 안정성은 범위 밖, spin/attachment-hole density로 radical fragment만 본다는 맥락.
  - reference charge Q 정의(조성 기반 양이온-음이온 개수차) 및 stage1-5가 계산하는 대상(HOMO/LUMO/RP/OP).
  - Born-Haber cycle 대신 implicit solvation 직접법을 쓰는 이유와 향후 frequency term 추가 계획.
  - **ToDo:** "현재 값은 PCM adiabatic electronic attachment energy이며 Gibbs 자유에너지가 아님 — frequency/ZPE/열·엔트로피 보정 미포함" 을 명시적 TODO 항목으로 기록.
- IEF-PCM 단일화(직접 용액상, Born-Haber 미사용)로 계산비용/수렴 문제를 줄이는 접근에 대한 의견을 README에 짧게 기록 (아래 확인 필요 사항 참고).

## Phase 2 — Geometry 수렴 버그 수정 (요청 3) — 최우선
**파일:** `redox_common.py`, `stage1_optimize_reference_q.py`, `stage5_adiabatic_relaxation.py`

- `OPT_SETTINGS["max_geometry_steps"]` 100 → 200.
- `optimize()` 호출부에서 pyscf 버전에 의존하지 않도록 **직접 수렴 여부를 검사**:
  - geomeTRIC 최적화 객체(또는 `optimize(..., assert_convergence=False)` + 반환된 상태)에서 수렴 플래그를 명시적으로 받아온다.
  - 수렴 실패 시 예외를 던져 해당 stage의 결과 JSON이 `status: "failed"`로 기록되게 한다(현재 `except Exception` 블록이 이미 `result_failure`를 기록하므로, 여기서 `RuntimeError`만 올바르게 발생시키면 됨).
  - 실패 시 SPE(단일점) 계산으로 넘어가지 않도록 함 — stage1은 SPE가 없으므로 stage2가 이미 `opt_result.get("status") != "success"`를 검사하고 있어 자동으로 막힘. stage5는 geometry relax 후 곧바로 같은 함수 안에서 SPE를 돌리므로, relax 단계에서 예외를 던지면 SPE 진입 자체가 막힘 — 여기가 핵심 수정 지점.
- `PySCF/gpu4pyscf_redox_project/scripts/validations/stage5_adiabatic_relaxation.py`는 별도 사본으로 확인됨 — 실제 사용 여부 확인 후 동일 수정 또는 정리.
- **확인 필요:** `PySCF_B3LYP_6-311Gdp/` 트리도 동일 버그를 갖고 있음. Phase 6(아키텍처) 결론이 나기 전까지는 임시로 두 트리에 동일 수정을 복제할지, 아니면 이번 기회에 통합할지 결정 필요.

## Phase 3 — 대표 구조 provenance 기록 (요청 4)
**파일:** `PySCF/carbonyl_li_representative_dedup.py`

- 현재 `(composition, carbonyl_pattern)`로 그룹핑해 그룹당 1개(`items[0]`)만 남기고 나머지는 `n_duplicates_removed` 개수만 기록, 어떤 파일들이 사라졌는지는 남지 않음.
- 출력 CSV에 컬럼 추가: `merged_metadata_files`, `merged_cluster_files` (세미콜론 구분, 대표 자신 제외한 나머지 목록) — 기존 컬럼/다운스트림(`run_redox_pipeline.py`의 `discover_jobs_from_csv`)과 호환되도록 뒤에 추가만 함.

## Phase 4 — Anion 중심 클러스터 회귀 점검 (요청 5)
**대상 파일:** `carbonyl_li_representative_dedup.py`(`find_center_position`가 `center_name` 단일원자 fragment를 강제), `index_cluster_fragments.py`, `preprocess_cluster_radius_batch.py`/`generate_composition.py`(조성→charge 산출 로직), `redox_common.py`(`infer_lowest_spin`/`normalize_metadata`)
- `extract_clusters_radius.py`는 이미 `--center-molecule`로 양/음이온을 모두 지원하도록 설계돼 있음(다원자 중심 포함) — 문제는 하류 스크립트들이 "중심 = Li, 1원자"를 암묵적으로 가정하는 지점.
- **확인 필요(아래 질문)**: 이 점검의 목적이 "PF6가 중심일 때 크래시/조용한 오분류를 막는 것"인지, "PF6 중심에 대해서도 carbonyl-neighbor류 화학적 분류를 새로 정의하는 것"인지.

## Phase 5 — 계산 ID / 메타데이터 관리 (요청 6)
**현재 상태:** 결과가 `results_stage{1-5}/{json,xyz,logs}/{tag}.*` 경로로 저장되고, `method_signature`/`geometry_sha256`(해시)로 유효성 검증은 이미 되어 있음(`run_redox_pipeline.py`의 `valid_stage1` 등). 문제는 **계산조건(xc/basis/solvent) 다른 실행을 구분하려면 디렉토리(`--output-dir` 또는 트리 전체 복제)를 바꿔야 함**.
- 제안(경량, 기존 구조에 추가만 함): 각 stage 결과 JSON에 이미 있는 `method_signature`/`geometry_sha256`를 조합해 `calc_id = sha256(tag, stage, method_signature, geometry_sha256)`를 만들고, 이를 파일명/디렉토리에 노출시키는 대신 **중앙 카탈로그**(`pipeline/catalog.jsonl` 또는 SQLite)에 `calc_id → {tag, stage, method_signature, output_json_path, status, ...}` 레코드를 append. 조회는 카탈로그로, 실제 산출물은 그대로 디렉토리에 둠 — 기존 파이프라인 로직을 깨지 않음.
- 더 근본적으로는 `PySCF_B3LYP_6-311Gdp/` 같은 **코드베이스 복제**를 없애고 xc/basis/solvent를 설정 파일(YAML/JSON) 또는 CLI 프로필로 통합하는 방향도 함께 고려할 가치가 있음.
- **확인 필요(아래 질문)**: 경량 카탈로그 추가만 원하는지, 코드 복제 통합까지 포함하는지.

---
## 진행 결과 (2026-08-13 완료)

- **Phase 1 완료**: `README.md` 신규 작성. 목적/범위, Born-Haber 미사용 이유,
  IEF-PCM 단일화 시 유의점, "PCM adiabatic electronic attachment energy이며
  Gibbs 자유에너지가 아님" ToDo 명시.
- **Phase 2 완료**: `redox_common.run_geometry_optimization()` 신규 — pyscf 버전에
  의존하지 않고 `geometric_solver.kernel(..., assert_convergence=False)`로 수렴
  플래그를 직접 받아 검사. `max_geometry_steps` 100→200. 미수렴 시 예외를 던져
  해당 stage가 `status: "failed"`로 기록되고 하류 stage가 자동으로 막힘.
  `stage1_optimize_reference_q.py`, `stage5_adiabatic_relaxation.py` 수정
  (`validations/` 사본은 프로덕션 경로가 아니라 손대지 않음).
- **Phase 3 완료**: `carbonyl_li_representative_dedup.py` 출력 CSV에
  `merged_metadata_files`/`merged_cluster_files` 컬럼 추가.
- **Phase 4 완료**: `find_center_position`이 단원자 fragment만 인정하던 제약을
  제거하고 center of geometry로 일반화 — PF6 같은 다원자 anion이 중심일 때
  모든 row가 "NO_CARBONYL"로 뭉개지던 버그 수정.
- **Phase 5 완료**:
  - `redox_common.append_catalog_entry()` 신규, stage1-5 성공/실패 경로에 연결.
    `<project_root>/pipeline/catalog.jsonl`에 calc_id 기반 레코드 append.
  - stage1/2/5(opt_level=low)에 `--xc`/`--basis` CLI 오버라이드 추가.
  - `OPT_SETTINGS`/`FRONTIER_SETTINGS`에 `level: "geometry"`/`"final"` 태그 추가,
    stage3/4/5의 하드코딩된 `basis == "def2-tzvpd"` 검사를 `level == "final"`
    검사로 일반화(태그가 없는 과거 결과는 `"final"`로 간주해 하위호환 유지).
  - `run_redox_pipeline.py`에 `--xc`/`--basis` passthrough + 기대 signature 반영.
  - `PySCF_B3LYP_6-311Gdp/`는 삭제하지 않음(과거 결과 보존 목적) — 새 계산은
    단일 코드베이스 + `--xc`/`--basis`로 진행 권장(README 참조).

## 추가 진행 (2026-08-13, 2차)

- **Redox 방향 안전 기본값**: `redox_common.is_extremizing_direction()` 신규.
  stage3/4/5는 charge-extremizing 방향(Q<0 환원 / Q>0 산화)을 기본 거부하고
  `--allow-extreme-charge`로만 허용. `run_redox_pipeline.py`의 `--adiabatic-mode`
  기본값을 `safe`로 변경(클러스터별 안전 방향 자동 선택). 상세는 README 참조.
- **무결성(intact) 체크**: `redox_common.fragment_integrity_report()` +
  `detect_covalent_bonds()` 신규. stage1/stage5 결과 JSON에 `integrity` 블록,
  카탈로그에 `intact` 필드. Li/Na/K 이온 배위는 제외.

---

## 스킬/서버/PostgreSQL 마이그레이션 — 아키텍처 의견 (2026-08-13)

**질문:** `screening_protocol_tmp/llm_protocol/skills`의 서버측 에이전트 스킬로
발전시킬 때, PostgreSQL 관리 + (bash 아닌) Python-only로 가려면 현재 파이프라인이
효율적인가?

**결론: 계산 분해 구조(stage 1→2→3/4→5)와 signature/hash 기반 idempotency는
그대로 자산으로 가져가고, "상태 저장 = 파일 JSON"과 "오케스트레이션 = subprocess
CLI" 두 계층만 교체하는 점진적 리팩터가 맞다. 전면 재작성은 불필요.**

### 그대로 유지할 것 (현재 설계의 강점)
1. **stage별 별도 프로세스 = GPU 메모리 위생.** 각 stage가 끝나면 프로세스가
   죽으면서 GPU 메모리를 깨끗이 반납한다. 이건 버그가 아니라 장점 — 단, bash로
   `subprocess.run([python, "stageN.py", ...])`를 부르는 대신 Python에서
   `concurrent.futures.ProcessPoolExecutor`/`multiprocessing`로 같은 격리를
   유지하면 "Python-only"가 되면서 GPU 위생도 지킨다.
2. **각 stage의 core가 이미 순수 함수**(`optimize_reference_q`,
   `frontier_screen_q`, `adiabatic_relaxation` 등). argparse는 얇은 래퍼일 뿐이라
   스킬이 함수를 직접 import해 호출할 수 있다 — API화 부담이 작다.
3. **signature/geometry_sha256 기반 resume/skip 판정.** DB row로 자연스럽게 매핑됨.
   이번에 추가한 `calc_id` + `catalog.jsonl`이 바로 그 DB 테이블의 전신이다.

### 서버/스킬용으로 바꿔야 할 것
1. **상태: 파일 JSON → PostgreSQL.** 지금은 "결과 JSON 파일의 존재+내용"이
   진행 상태를 인코딩한다. 다중 에이전트/동시성 환경에선 DB가 훨씬 낫다.
   - `calculations` 테이블(PK=calc_id): tag, stage, status, method_signature,
     geometry_sha256, reference_charge, energy, homo/lumo/rp/op, intact,
     output_paths(jsonb), timestamps. `catalog.jsonl` → 이 테이블로 승격.
   - resume/skip이 파일 globbing+로드 대신 SQL 쿼리 한 방 → 대규모에서 훨씬 빠르고
     row lock으로 동시성 안전.
   - **큰 산출물(xyz/cube/log)은 DB에 넣지 말 것** — 디스크(또는 object storage)에
     두고 경로만 DB에 저장.
2. **오케스트레이션: bash/subprocess-CLI → Python API + 작업 큐.**
   - `.sh`(test.sh, 03.compare_EC_plane*.sh 등) 제거, `python -m redox_pipeline`
     또는 스킬 함수로 대체.
   - 순차 for-loop 드라이버 → 큐 기반. 가벼운 방법: **PostgreSQL을 큐로**
     (`SELECT ... FOR UPDATE SKIP LOCKED`)로 워커가 pending job을 claim. 무거우면
     Celery/RQ. 상태 머신(pending/running/succeeded/failed) + claimed_by/heartbeat로
     크래시한 워커 복구.
3. **CUDA 환경설정**: 지금은 런타임에 `LD_LIBRARY_PATH` 문자열을 조립
   (`build_subprocess_env`). 서버에선 컨테이너/환경 설정으로 옮기고, 다중 GPU는
   워커별 `CUDA_VISIBLE_DEVICES` 핀으로 스케줄.
4. **스킬 인터페이스**: 5-stage 내부는 감추고 작은 타입드 표면만 노출 —
   예) `screen_cluster(xyz, charge, level, solvent) -> {homo, lumo, rp, op, intact, calc_id}`,
   `get_result(calc_id)`. 입력도 CSV globbing이 아니라 에이전트/DB에서 받는다
   (CSV는 어댑터 하나로만 남김).
5. **idempotency/동시성**: calc_id에 unique 제약 + upsert. 현재 atomic 파일 쓰기가
   하던 역할을 DB 트랜잭션이 대체.

### 마이그레이션 순서 제안 (todo)
- [ ] `catalog.jsonl` 스키마를 PostgreSQL `calculations` 테이블로 승격(SQLAlchemy
      모델 + Alembic 마이그레이션). 초기엔 파일 JSON과 이중 기록(dual-write)해 안전 이행.
- [ ] resume/skip 판정(`valid_stage1/2`, `valid_vertical/adiabatic`)을 파일 로드에서
      DB 쿼리로 전환. 큰 산출물 경로는 DB에, 파일은 디스크 유지.
- [ ] 드라이버의 `subprocess.run([python, stageN.py])`를 Python
      `ProcessPoolExecutor` 기반 실행기로 교체(GPU 격리 유지, bash 제거).
- [ ] `.sh` 스크립트 제거 → `python -m redox_pipeline` 엔트리포인트로 통합.
- [ ] PostgreSQL을 작업 큐로 쓰는 워커 루프(`FOR UPDATE SKIP LOCKED`) +
      상태 머신/heartbeat 추가. 다중 GPU는 워커별 `CUDA_VISIBLE_DEVICES` 핀.
- [ ] 스킬 표면(`screen_cluster`, `get_result`) 정의 후
      `llm_protocol/skills`에 등록. 5-stage는 내부 구현으로 은닉.
- [ ] CUDA/의존성 환경을 런타임 문자열 조립에서 컨테이너/env 설정으로 이관.

## 남은 ToDo (이번 범위 밖, 향후 요청 시 진행)
- [ ] frequency/ZPE/열·엔트로피 보정 추가 → Gibbs 자유에너지로 전환
- [ ] `PySCF_B3LYP_6-311Gdp/`를 실제로 삭제할지(과거 결과 보존 여부 확인 후) 결정
- [ ] anion 중심에 대한 carbonyl-neighbor류 화학적 분류를 별도로 설계할지 결정(이번엔 버그 방지로 범위 한정)
- [ ] intact 체크의 covalent radii 테이블/tolerance(1.3)를 실제 데이터로 캘리브레이션
