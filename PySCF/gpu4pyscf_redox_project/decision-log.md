# Decision log

이 파일은 결정을 시간순으로 보존하므로 아래 모든 항목이 현재 정책인 것은 아니다.
`폐기`, `후속 변경`, `당시`로 표시된 항목은 역사 기록이다. 현재 실행 계약은
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md), 현재 scientific
경계는 [protocol.md](protocol.md)를 우선한다.

## 2026-08-21 — LIBE-style linked exact-Hessian frequency recovery 채택

**결정:** Imaginary-frequency recovery를 LIBE의 frequency-flattening 알고리즘처럼
`OPT→FREQ` linked cycle로 바꾼다. 실패한 Stage 5 `FREQ`가 계산한 current-center exact
Cartesian Hessian을 같은 center에서 시작하는 affected-state `OPT`의 initial Hessian으로
직접 전달하고, 최적화 뒤 독립 Stage 5 `FREQ`를 다시 수행한다. Reference failure는
Stage 1→2→4→5, target failure는 Stage 4→5로 route한다. 새 Stage 5도 실패하면 그 새
center의 exact Hessian을 다음 `OPT`에 연결하며 기본·최대 10 cycle 뒤 fail closed한다.
근거 알고리즘은 LIBE dataset workflow의 frequency flattening이다
([Scientific Data 8, 209 (2021), DOI 10.1038/s41597-021-00986-9](https://doi.org/10.1038/s41597-021-00986-9)).
구현 policy identity는
`frequency-recovery-v3-libe-linked-exact-hessian-cycles`다.

**성공 gate:** LIBE가 workflow에서 허용한 작은 imaginary-frequency tolerance는
채택하지 않는다. 이 프로젝트는 마지막 독립 Stage 5의 모든 projected frequency가
엄격히 `>0 cm^-1`일 때만 `minimum_validated=true`로 승인한다. Frequency를 절댓값화,
삭제 또는 clipping하지 않는다. 기존 `±0.10 Å` mode-displacement 파일은 진단
evidence로 남을 수 있지만 기본 recovery branch 입력이나 accepted minimum이 아니다.

**Hessian provenance:** 각 cycle은 source Stage 5 diagnostic JSON/NPZ의 immutable
path/SHA, center geometry, method/state, parent/upstream artifact 및 ordered cycle
ledger를 인증한다. NPZ의 `hessian_hartree_per_bohr2`가 기대 차원이고 finite인지 검증하며,
fresh Hessian을 대신 계산하거나 tensor를 치환하지 않고 optimizer에 전달한다. Source
center와 첫 optimizer geometry의 SHA/좌표 연속성, production-SCF energy 연속성 및
geomeTRIC factory/kernel consumption proof가 없으면 fail closed한다. 일반 geometry
checkpoint와 linked Hessian source는 혼합하지 않는다.

**예산·중단·FORCE:** `--frequency-exact-hessian-max`와
`FREQUENCY_EXACT_HESSIAN_MAX`의 기본값은 10이고 0은 비활성화이며 hard cap은 10이다.
Cycle index, authenticated endpoint, branch root, parent snapshot path/SHA, optimizer
flag와 center-seed policy를 child launch 전에 durable plan에 charge한다. `FORCE=0`은
charged `running` cycle을 재과금 없이 같은 plan으로 resume하고 session, active pointer,
pending-publication intent를 재인증한다. 10번째
실패는 terminal이며 다음 invocation에서 자동 replay하지 않는다. `FORCE=1`은 이전
session을 supersede한다. Non-success v2 displacement session도 linked ledger로 해석하지
않고 v3로 supersede하며, 인증된 current success pointer는 보존한다.

**Sequential reference/target:** Reference만 minimum이고 target이 nonminimum이면 전체
success로 승격하지 않고 immutable `success_reference_state_only` proof와 pending
pointer를 남긴다. 다음 `FORCE=0`은 selected Stage 1/2를 보존한 채 target Stage 4/5에
독립적인 최대 10-cycle linked session을 시작한다. Direction별 pointer는 각 cycle의
JSON/NPZ/ordered endpoint ledger를 인증해야 한다.

**해석 경계와 후속 변경:** 이 결정은 아래 2026-08-20
`displacement-tree 뒤 one-shot exact initial Hessian` 결정의 displacement-first,
shared 3회 및 exact 1회 기본값을 폐기하고, 같은 날 `reference/target sequential minimum
recovery` 결정의 signed-root/`3+1` 부분을 후속 변경한다. 또한 Hessian capability v3
항목의 “frequency-recovery-v2가 계속 current”라는 문장을 supersede한다. 과거 항목은
역사 기록으로 보존한다. 이 bridge는 일반 geometry-stagnation Hessian rebuild나
alternate-backend `HessianCapabilityHandler`가 아니며, 성공은 선택한 state/geometry의
harmonic local minimum만 뜻한다. SCF internal stability, lowest electronic root, global
conformer minimum 또는 충분한 sampling을 증명하지 않는다.

## 2026-08-20 — Hessian capability v3와 exact-Hessian root continuity 채택

**결정:** Current Hessian capability policy를
`bench_mf_hessian_internal_component_fd_v3`로 올린다. Hessian 객체가 인증된
production SCF 객체를 owner로 가지는지 확인하고, SCF의
`conv_tol_cpscf=1e-8`, Hessian의 `max_cycle=100`, `level_shift=0`을 런타임에
명시적으로 고정한다. 설정값을 다시 읽어 유지 여부를 검증하고 실제 값과 owner 관계를
Hessian provenance에 기록하며 validator도 같은 계약을 요구한다. 설정할 수 없거나
유지되지 않으면 capability failure로 fail closed한다.

**Exact-optimizer 연속성:** Exact initial Hessian artifact 경로는 starting geometry와
method signature뿐 아니라 calculation-attempt identity의 SHA-256 16자리 token도
포함한다. 다른 attempt가 artifact를 공유하지 않으며, 동일 경로에 다른 tensor가 있으면
덮어쓰지 않는다. Hessian backend 호출 전에 seed Cartesian을 freeze하고, optimizer 첫
geometry가 그 seed와 SHA equality 및 최대 절대차 `<=1e-8 Å`를 모두 만족하도록 한다.
Production-SCF energy도 Hessian root를 `<=1e-7 Eh`로 재현할 때만 첫 gradient를
계산한다. SHA, 좌표 또는 energy가 허용치를 벗어나면 backend mutation/다른
시작점/root switch 가능성을 허용하지 않고 provenance와 함께 실패한다.

**Seed/checkpoint 경계:** Exact request는 authenticated frequency
diagnostic/seed/parent triple과 geometry checkpoint를 혼합하지 않는다. 선택적
SCF/OOM/preemption은 original seed의 pristine replay만 허용하고, checkpoint가 필요한
geometry correction은 새 authenticated seed/Hessian branch 없이는 fail closed한다.

**정책 관계:** 이는 아래 2026-08-17의 capability policy v2 결정을 후속 변경한 현재
계약이다. V2에서 감사한 SMD CDS/D3 backend-internal finite-difference allowlist와
project/full numerical fallback 금지는 유지하되 CPSCF runtime controls와 owner
검증을 추가한다. Frequency coordinator의
`frequency-recovery-v2-displacement-tree-then-exact-initial-hessian`은 별도로 계속 v2이며,
Hessian capability policy v3와 버전 namespace가 다르다.

## 2026-08-20 — displacement-tree 뒤 one-shot exact initial Hessian 채택

**결정:** Frequency recovery policy를
`frequency-recovery-v2-displacement-tree-then-exact-initial-hessian`으로 올린다. Stage
5가 projected frequency `<=0 cm^-1`을 보고하면 먼저 current most-negative mode의
`±0.10 Å` seed를 각각 affected state에서 재최적화한다. Reference state는 Stage
1→2→4→5, target state는 Stage 4→5를 실행하고, displacement shared budget은 남은
handler/action/global budget과 hard cap 3의 최솟값이다.

이 effective budget을 완전히 소진해도 local minimum이 없고 authenticated terminal
endpoint가 있으면 별도 budget 1회의 CalcFC형 escalation을 허용한다. Endpoint는 worst
frequency만으로 state 경계를 넘겨 정렬하지 않는다. Validated common reference를
보존하는 target/Stage 4를 먼저 선택하고, 동일 state 안에서만 `|worst frequency|`가
작은 순서, center electronic energy가 낮은 순서, immutable ID 순서로 정렬한다. 다른
charge state의 절대 energy는 비교하지 않으며 selection/rank를 session/plan에 기록한다.
선택 endpoint의 most-negative mode `plus` nonzero seed를 사용하되,
normal-mode 부호는 임의이므로 이는 physical sign 선호가 아니라 deterministic
orientation이다. Stage 1/4는 production SCF의 unshifted cleanup을 먼저 통과한 뒤 같은
optimization XC/basis/PCM/D3 수준의 fresh Cartesian Hessian을 계산·검증한다. Immutable
artifact로 저장한 Hessian을 PySCF `hessian=True` bridge로 geomeTRIC에 전달하고 실제
factory/kernel consumption proof가 없으면 실패한다. Optimization 뒤에는 Stage 5가
별도 same-phase Hessian과 positive-frequency gate를 다시 수행한다.

**예산/FORCE 결정:** `--frequency-exact-hessian-max`와 LiEC
`FREQUENCY_EXACT_HESSIAN_MAX`의 기본값은 1이지만, exact action 및 남은 handler/global
budget과 교집합이 0이면 실행하지 않는다. `FORCE=0`에서 displacement-only v1 session이
기본 3/3을 이미 사용한 경우 full diagnostic/seed/parent 및 Stage 1→2→4→5 hash·semantic
chain이 인증될 때만 사용량을 보존해 한 번 v2 migration한다. 과거 FrozenDict 오류로
`running`에 남은 session도 같은 조건에서만 복구한다. 이미 charge된 exact plan은 같은
immutable plan으로 resume하며, active pointer가 먼저 기록된 crash는 pointer에서 session
success를 reconcile한다. Terminal exact failure는 다시 charge하지 않는다.

**구분:** 이 기능은 일반 `GeometryStagnationHandler.rebuild_initial_hessian`을 구현한
것도, Stage 5 Hessian backend 장애에서 alternate/transient backend를 고르는
`HessianCapabilityHandler`를 활성화한 것도 아니다. 두 recipe는 현재 adapter에서 계속
blocked다. Special bridge는 exhausted frequency session에서만 현재 허용된 same-method
backend를 사용하며 capability failure를 우회하지 않는다. “CalcFC형”은 Gaussian/Sella와
optimizer-identical하다는 뜻이 아니라 시작점 Hessian을 initial curvature로 사용한다는
뜻이다.

**해석 경계:** 성공 pointer의 `minimum_validated=true`는 선택한 state/geometry의
harmonic local minimum만 증명한다. Global conformer/basin minimum, lowest electronic
root, multiplicity search 또는 충분한 sampling을 주장하지 않는다. 실제
GPU4PySCF/DF/UKS/IEF-PCM/D3 Hessian과 geomeTRIC 수렴 이득은 GPU integration fixture에서
별도 검증한다.

## 2026-08-20 — reference/target sequential minimum recovery 채택

**결정:** Reference recovery branch에서 `reference_q`의 projected frequency는 모두
양수이나 뒤이어 target frequency가 실패한 경우, Stage 5 전체 success를 쓰지 않고
content-addressed `success_reference_state_only` proof를 남긴다. 이 proof는 reference
state JSON/NPZ, Stage 1/2/4/5 failure chain, target diagnostic 및 실제 계산에 사용한
reference-profile path/SHA/signature와 thermal protocol을 묶는다. Root의 양쪽 signed
branch를 끝낸 뒤 full candidate와 reference-only candidate를 같은 reference Gibbs로
비교한다. 더 낮은 reference-only candidate를 선택하면 모든 지원 direction에 common
reference pending pointer를 durable publication하고, 다음 `FORCE=0`이 그 Stage 1/2를
보존한 채 target Stage 4/5를 독립 3+1 budget으로 복구한다.

**중단/FORCE 결정:** Sign launch 전에 immutable in-flight plan을 session에 기록한다.
Child 결과 또는 pointer 일부를 쓴 직후 중단되면 `FORCE=0`은 같은 branch를
`force=0`으로 재진입하며 correction을 다시 charge하거나 완료 artifact를 덮어쓰지
않는다. Pending publication은 job 시작에서 reconcile한다. 명시적 `FORCE=1`은 이전
pending session을 supersede하여 후속 `FORCE=0`이 오래된 common reference를
부활시키지 못하게 한다. Pending 상태는 전체 job success가 아니다.

Whole Stage 5 reference success도 source full pointer와 모든 peer pending pointer를
하나의 intent로 먼저 기록한다. Source pointer만 보이는 crash window를 허용하지 않고,
job-entry reconciliation이 동일 payload 묶음을 끝까지 게시한다.

## 2026-08-20 — Stage 4 SCF recovery ladder와 terminal-policy migration 채택

**결정:** Stage 4의 한 process 안에서는 기존 production SCF ladder인 ordinary DIIS
→ mild/strong damping·level shift → de-shift → mandatory zero-shift/zero-damping
cleanup을 유지한다. 이 ladder 전체가 실패한 뒤 outer `SCFConvergenceHandler`는
기본 순서 `atom` fresh density → `huckel` fresh density → same-XC/same-PCM
lower-basis density projection을 한 attempt에 하나씩 적용한다. Bounded Newton/CIAH
density seed는 마지막 한 번의 기본 bounded remedy로 적용한다. Geometry evaluation의
기본 source basis는 `def2-svp`,
final single point의 기본 source basis는 `def2-tzvp`이며 각각 production
`def2-SVPD`, `def2-TZVPD`로 density를 투영한다. Lower-basis와 Newton energy는
모두 버리고, production-basis ordinary DIIS zero-shift/zero-damping cleanup을
통과한 density/energy에만 gradient와 최종 결과를 허용한다.

`stage4-scf-recovery-v3`는 structured `scf_context` 정보에 따라 correction을
`geometry` 또는 `final_sp` failure phase에만 적용한다. Phase가 없는 과거
artifact는 두 phase 중 어디서 실패했는지 증명할 수 없으므로 `both`로 fail-safe
routing한다. 기본 fresh guess는 `atom` → `huckel`이다. `vsap`은 설치된
GPU4PySCF UKS의 VSAP alias capability가 정상임을 runtime에서 확인할 수
있을 때만 명시적 opt-in으로 허용하고 plain `sap`은 사용하지 않는다.

**이유:** 동일한 SCF cycle cap만 150/300/600처럼 반복하는 것은 같은 density
basin에서 계산량만 늘릴 수 있다. Fresh density, basis projection과 second-order seed는
서로 다른 수치 진입점을 제공하면서 XC, PCM, geometry와 accepted production
Hamiltonian은 보존한다. Density projection은 atom/geometry/charge/spin,
Hermiticity와 electron count를 검증한다. Cheap functional preoptimization, smearing,
`hcore/1e` 기본 guess, stability/MOM/state-following은 비용·물리적 의미 또는 현재 API
경계 때문에 이 수치-convergence ladder에 넣지 않는다. GPU4PySCF의 구체 molecular
SCF/DFT class에는 Newton override가 있지만 density fitting + UKS + IEF-PCM 조합의
실제 호환성과 수렴 이득은 대표 GPU smoke에서 별도 확인한다.

**FORCE 결정:** Recovery adapter revision은 scientific result identity나 geometry
checkpoint identity에 넣지 않는다. 따라서 current success는 그대로 skip한다. 같은
recovery policy로 terminal인 Stage 4 lineage는 다음 `FORCE=0`에서도 no-op이다. 다만
과거 terminal completion의 `recovery_policy_identity`가 다르거나 없으면 새로 구현된
strategy를 적용할 수 있도록 한 번만 pristine migration generation을 만들고,
`continue_budget_lineage=true`로 과거 correction history와 누적 budget을 이어받는다.
새 completion에 current policy identity를 기록하므로 같은 policy가 무료 migration을
반복하지 않는다.
인증된 canonical current success와 과거 failed retry lineage가 공존하면 QC
subprocess를 재실행하지 않고 current result를 새 immutable success completion에
바인딩하여 collector가 stale failure를 우선하지 않게 한다.

**경계/검증 상태:** 이 기능은 numerical convergence recovery이지 SCF stability,
lowest-energy root 또는 fragment localization 증명이 아니다. Stage 4 final
Löwdin/SOMO/spin-density와 electronic-state gate는 계속 독립적으로 적용한다. Unit
contract는 추가됐지만 GPU4PySCF/DF/UKS/IEF-PCM 실제 integration과 대표 실패 case의
수렴률은 원격 GPU pilot에서 별도 검증해야 한다.

## 2026-08-20 — direct-solution retry branch의 현재 실행 경계 고정

**결정:** 조성 독립 automatic retry의 canonical entrypoint는
`scripts/run_direct_solvation_pipeline.py`이며 현재 PySCF adapter는 PCM
direct-solution만 실행한다. `run_liec_n_pcm.sh`의 기본 `RETRY_ENGINE=handler`는 이
runner를 호출하고, `RETRY_ENGINE=legacy`는 비교/이관용 geometry-only 경로로 남긴다.
Schema-v2 `gas|smd|pcm` 진단은 별도 `scripts/run_redox_pipeline_v2.py`에 존재하지만
handler retry runner가 SMD/gas까지 지원한다는 뜻은 아니다.

**결과:** Stage 5와 필수 reference profile을 통과한 PCM/SMD direct 결과는
single-conformer calibrated potential로 보고할 수 있다. Generic collector의
conformer별 sampled-minimum 선택은 Boltzmann ensemble이 아니다. Gas terminal은
reaction ΔG만 보고하며, same-geometry gas/continuum solvation pair, conformer ensemble
및 reference-couple 계산을 조립하는 Born–Haber-style full cycle은 이 branch 밖이다.
Frequency recovery는 most-negative non-positive mode의 `+/-` seed를 bounded tree로
재최적화한다. 한 sign만 성공한 결과는 `partial_sign_success=true`와
`minimum_not_guaranteed=true`를 유지하며 paper/global minimum으로 승격하지 않는다.
이 문단은 당시 displacement phase만 기술한 것이며, tree 소진 뒤 exact-initial-Hessian
phase는 위 2026-08-20 후속 결정이 추가한다.
Literature catalog는 현재 ChemRxiv v2에 checksum/provenance를 고정한 역사 dataset이며,
사용자가 제공한 v4는 아직 machine-readable manifest/CSV로 재감사·이관되지 않았다.
V4 반영 시 v2 행을 덮어쓰지 않고 새 dataset version을 추가한다.

## 2026-08-17 — bench-compatible phase/Hessian 정책으로 후속 변경

> **역사 상태:** 아래 capability policy v2는 위 2026-08-20 v3 결정으로 후속
> 변경되었다. Component allowlist의 근거는 보존하지만 현재 runtime 계약에는 v3를
> 적용한다.

**결정:** schema-v2 thermal phase를 `gas|pcm|smd`로 확장하고 upstream
phase와 exact match시킨다. Project-level/full numerical Hessian, 사용자
displaced geometry와 fallback은 계속 금지한다. 다만 GPU4PySCF
`mf.Hessian().kernel`이 내부에서 계산하는 SMD CDS와 D3/D3BJ dispersion
성분 수치미분은 policy
`bench_mf_hessian_internal_component_fd_v2`에서만 허용하고, component,
displacement(SMD `1e-4` bohr, D3 `1e-5` bohr), tensor checksum 및 assembly
residual을 artifact에 기록한다. D4는 감사 allowlist 밖이므로 fail-closed한다.
이 항목은 바로 아래의 `strict no-FD PCM Hessian` 결정을 전체 supersede하며,
그 과거 항목은 현재 구현·검증 정책의 근거로 사용하지 않는다.

**이유:** 감사한 `bench_code`와 GPU4PySCF 구현은 전체 Hessian을 프로젝트가
수치미분하는 것과 backend가 특정 물리 성분만 내부 수치미분하는 것을 구분한다.
후자를 숨기거나 전체를 “fully analytic”이라 부르는 대신 성분별 provenance로
고정하는 것이 bench parity와 사용자의 full finite-difference Hessian 금지를
동시에 만족한다.

**결과:** reference profile은 모든 phase에서 필수다. PCM/SMD에서는 정확한
model applicability와 기준전극 calibration에 사용한다. Gas에서는 T/P와
RRHO/qRRHO provenance에만 사용하며 electrode potential/calibration은 `null`이다.
Gas direct artifact는 Born–Haber 논문 재현 결과가 아니다. Raw PySCF RRHO는
`pyscf.hessian.thermo.thermo` bench-parity 값이고 qRRHO는 별도 project
postprocessor 결과로 저장하며 같은 benchmark score로 섞지 않는다.
`bench-compatible`은 SCF/grid/DF/solvent attachment/Hessian/RRHO 계약만 뜻한다.
Geometry optimizer는 기존 geomeTRIC을 유지하므로 Sella를 사용하는 첨부 코드와
optimizer-identical 구조 재현을 주장하지 않는다.

## 2026-08-17 — strict no-FD PCM Hessian과 필수 reference profile 채택 (폐기된 과거 결정)

> 이 항목은 위 최신 결정으로 전체 대체되었다. 아래 rationale은 당시 판단의
> 기록일 뿐이며 current policy나 backend capability의 근거로 사용하지 않는다.

**결정:** canonical v2 stage 5에서 finite-difference/semi-analytical Hessian
option과 수동 qRRHO parameter CLI를 제거했다. thermal Hessian은 인식된
GPU4PySCF >=1.3.1 analytical PCM `WithSolventHess`만 허용하고 SMD/CPU PCM은
차단한다. PySCF의 D3/D4 dispersion Hessian도 dispersion gradient의 finite
difference를 사용하므로 active dispersion thermal job은 차단한다. 기준전극 JSON은 필수이며, profile에 출처가 있는 진공 기준 절대전위와
ORCA-6 qRRHO 설정을 함께 둔다.

**이유(당시 판단):** PySCF의 SMD Hessian은 CDS 수치미분을 포함하며 당시에는
CPU PCM 경로를 semi-analytical이라고 포괄적으로 판단했다. 후자는 현대 backend
전체에 일반화할 근거가 아니며, 현재 GPU-only 선택은 감사한 `bench_code` parity
때문이다. 당시에는 사용자가 FD를 허용하지 않았으므로 이름이 `Hessian()`인
것만으로 통과시키면 안 된다. 또한 고정 `1e-44 kg m2` inertia는 ORCA parity가
아니므로 각 state의 `trace(I)/3`을 사용한다. PySCF 공식 dispersion Hessian
source 역시 D3/D4에 finite-difference gradient를 사용한다.

**결과:** reference 숫자 default는 없다. INVALID_TEMPLATE의 null 값뿐 아니라
남은 placeholder 문자열도 loader가 거부한다. multi-Li ChemRxiv v2가 qRRHO를
직접 명시하지 않았으므로 profile/source artifact에
`paper_inferred_not_explicit`를 기록한다. direct Hessian 결과는 gas-frequency
Born–Haber Table 5 재현 점수에 사용하지 않는다.

Reference profile은 온도/압력뿐 아니라 solvent/electrolyte identity,
PCM method/epsilon/Lebedev, cavity description 및 1 M standard state를 필수로
갖는다. 실행 시 method/epsilon/Lebedev는 machine gate로 대조하고, backend
cavity/radii runtime snapshot은 state JSON에 남겨 수동 source audit가 가능하게 한다.

## 2026-08-17 — schema-v2 direct-solution thermochemistry artifact 계약 채택

**결정:** canonical v2 stage 5에 direct implicit-solution Hessian, raw RRHO와 qRRHO를 연결한다. qRRHO의 `nu_ref`와 numerical mode-exclusion cutoff는 서로 다른 profile/signature field로 둔다. State 산출물은 charge/spin, geometry, method/thermal signature, backend와 software version으로 만든 artifact ID 경로에 저장하고 NPZ→state JSON→terminal JSON checksum chain을 검증한다.

**이유:** fixed tag state path는 reduction/oxidation 또는 `nu_ref` sensitivity 실행이 shared reference를 덮어써서 과거 terminal JSON의 provenance를 바꿀 수 있었다. 또한 cutoff가 signature에 없으면 같은 Hessian에서 다른 저주파 convention을 구별할 수 없다.

**결과(후속 변경됨):** 이 당시에는 reaction ΔG만 보고했으나, 위의 최신 결정으로
필수 reference profile calibration이 추가되었다. Conformer ensemble은 여전히 없다.

## 2026-08-17 — “논문 재현 = raw RRHO” 단정을 철회하고 ORCA-default qRRHO 추론으로 교정

**결정:** 주 검증 논문 v2의 thermochemistry는 `paper_explicit=harmonic frequencies at gas-optimized geometries`와 `implementation=not reported`로 기록한다. source input/output이 공개되기 전 regression 기본은 ORCA 6.0 defaults에 근거한 `paper_inferred_orca6_default_qrrho`로 두며, `QuasiRRHO=true`, scale `1.0`, `nu_ref=100 cm^-1`, numerical cutoff `1 cm^-1`, `T=298.15 K`, `p=1 atm`을 사용한다. raw RRHO는 같은 Hessian의 audit 결과로 함께 저장한다.

**이유:** “harmonic frequency calculation”은 Hessian 생성법이지 저주파 entropy 처리법을 확정하지 않는다. 논문은 qRRHO/scale/cutoff를 보고하지 않았지만 ORCA 6.0은 qRRHO가 기본이다. 따라서 raw RRHO를 paper-exact로 부르는 것도, ORCA 기본값을 논문 명시값으로 부르는 것도 근거가 부족하다. [논문 v2](https://doi.org/10.26434/chemrxiv-2025-ndqzk-v2), [ORCA 6.0 manual](https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/frequencies.html), [Grimme 2012](https://doi.org/10.1002/chem.201200497).

**결과:** `50/100/150 cm^-1 cutoff sensitivity`라는 문구를 `nu_ref sensitivity`로 교정한다. mode-exclusion cutoff는 별도 필드이며 기본 `1 cm^-1`다. 향후 원 input/output에서 override가 확인되면 paper regression lane만 갱신하고 production qRRHO 설정은 별도 검증한다.

## 2026-08-16 — 298 K redox potential의 주 경로를 thermodynamic cycle로 결정 (현재 branch에서는 미구현)

**결정:** 실제 redox potential 산출에는 gas state/conformer optimization·frequency, 같은 gas geometry의 gas/SMD 또는 gas/PCM single point, RRHO/qRRHO, standard-state bookkeeping, conformer ensemble 및 reference-electrode calibration을 모두 수행한다. canonical protocol 이름은 `thermodynamic_cycle`, 설명명은 Born–Haber-style cycle로 한다.

**이유:** 목표가 전위이면 thermal correction과 기준전극을 생략할 수 없다. gas cycle은 이를 없애는 대신 solution Hessian을 gas Hessian+solvation SP로 분해하여 비용과 cavity-response 수치 불안정을 줄일 수 있고, 현재 주 문헌의 방법 정의와도 더 가깝다.

**후속 상태:** 이 결정은 gas-cycle의 scientific 목표로만 남아 있다. 현재
schema-v2 PCM/SMD Stage 5는 checksum-linked 필수 reference profile 보정을 구현해
single-conformer direct-solution electrode potential을 보고한다. Gas phase는 reaction
ΔG만 보고하고 electrode calibration은 `null`이며, full gas/continuum cycle과
Boltzmann ensemble은 미구현이다. Legacy/schema-v1 stage 1–5는 electronic diagnostic다.

## 2026-08-16 — solution vertical과 equilibrium fixed-geometry ΔSCF를 분리

**결정 당시:** schema-v1의 direction-specific Stage 3/4를
`equilibrium-solvent fixed-geometry ΔSCF`로 명명했다. 현재 schema-v2에서는 Stage 3만
그 diagnostic이고 Stage 4는 target-state relaxed optimization이다. Physical solution
vertical IP/EA는 initial-state의 slow solvent polarization을 고정하는 별도
`nonequilibrium_pcm` task가 구현된 뒤에만 그 이름을 사용한다.

**이유:** 핵좌표만 고정하고 두 charge의 continuum를 각각 완전 평형화하는 것은 sudden electron transfer의 solvent response와 다르다. gas vertical, frozen/non-equilibrium PCM vertical, equilibrium-solvent fixed-geometry 값을 한 점수로 합치지 않는다.

## 2026-08-16 — gas/frequency 전에 immutable artifact DAG로 이관 (부분 구현 완료)

**결정:** gas/frequency/Born–Haber 계산을 기존 tag 기반 경로의 stage 6–8로 바로 추가하지 않는다. 먼저 state/conformer/task/upstream artifact를 identity에 포함하는 immutable artifact 저장소와 schema를 만든다.

**이유:** 현재 fixed tag path는 재실행 시 덮어쓰이고 catalog ID가 conformer, task parameter와 upstream artifact를 충분히 표현하지 못한다. gas/solution pair, Hessian, qRRHO, ensemble, calibration이 섞이면 stale restart를 탐지하기 더 어려워진다.

**후속 상태:** schema-v2 Stage-5 state와 handler retry generation/attempt/correction은
identity/checksum 기반으로 구현되었다. Stage 1–4 canonical path는 여전히 tag 기반이고,
full gas/continuum cycle artifact DAG와 conformer ensemble은 구현되지 않았다.

## 2026-08-16 — 첨부 `bench_code/redox` 구현은 식만 참고하고 직접 병합하지 않음

**결정:** 첨부 코드의 `E_high,gas + δGthermal,gas + ΔGsolv` 조립식은 참고하되 현재 구현을 그대로 production에 사용하지 않는다.

**이유:** opt/SP phase를 강제하지 않아 double solvation이 가능하고, M06-2X/6-31G*/SMD가 하드코딩되어 목표 method와 다르며, nonconvergence/imaginary mode/conformer ensemble/standard state/reference/restart provenance에 hard gate가 없다. MLIP SP의 반환형·단위 경로도 일관되지 않는다. 수정 항목은 [plan.md](plan.md)에 고정했다.

## 2026-08-16 — 문헌 target count와 executable benchmark count를 분리

**결정:** multi-Li 11건은 `literature potential targets`, B3LYP 14건은 `partial orbital/motif regression`, ECLiPF6 paired data는 source checksum·spin audit 후 `executable gas fixed-R ΔSCF benchmark`로 분류한다.

**이유:** 현재 CSV 41행은 exact source Cartesian을 포함하지 않는다. 문헌값 개수만으로 “10개 실행 가능한 benchmark”라고 주장하지 않는다. 공개 exact 좌표와 같은-method paired gas energy가 있는 ECLiPF6를 우선 활성화한다.

## 2026-08-16 — LiEC3PF6 실행 전하를 0 → −1로 복원

**결정:** `smd_liec3pf6_e1`의 실행 상태를 `Q=0, 2S=0 → Q=−1, 2S=1`로 고정한다. manifest, test-set, CSV와 unit regression을 같은 값으로 맞춘다.

**이유:** 기존 전처리 코드는 fragment 형식전하 `Li+=+1`, `PF6−=−1`을 합산하고 reduction을 `Q−1`로 만든다. main pipeline도 metadata의 Q를 읽고 기본 reduction을 Q−1로 만들므로 production 계산 코드는 원래부터 0 → −1이었다. 이전의 +1 → 0 변경은 실행 코드가 아니라 문헌 manifest/문서에만 있었고, 중성 Li(EC)3PF6의 전자수·spin parity에도 맞지 않았다.

**문헌 불확실성:** ChemRxiv Table 5의 generic caption은 unreduced charge를 Li 수만큼의 n+라고 쓰지만 PF6−가 포함된 이 조성과 모순되고 source input도 공개되지 않았다. 따라서 문헌값 0.33 V는 보존하되 absolute error/MAE에서는 제외하고, 원 입력이 공개될 때 다시 판정한다.

## 2026-08-16 — gas-phase를 direct-solvent lane과 분리

**결정:** 현재 SMD/PCM electronic ΔSCF 검증에는 gas 계산을 섞지 않는다. gas는 별도 `(a) ECLiPF6 같은 gas paired fixed-geometry benchmark`와 `(b) redox-potential thermodynamic cycle` 두 경우에 실행한다. 후자는 명시적 gas Hamiltonian, gas geometry/frequency, solution single-point solvation, thermal 및 기준전극 보정을 함께 구현한다.

**당시 이유와 후속 상태:** 당시 CLI는 `smd|pcm`만 지원했다. 이후
`scripts/run_redox_pipeline_v2.py`에는 solvent-free `gas` phase와 gas frequency/reaction ΔG가
추가되었지만, gas reference-electrode calibration과 same-geometry continuum
solvation/cycle assembly는 여전히 없다. `ε=1` continuum는 gas와 같지 않다. 따라서
gas benchmark, direct-solvent 진단과 paper absolute-potential 검증을 계속 분리한다.

## 2026-08-15 — 검증 범위를 cluster/pair로 축소

**결정:** 단분자를 필수 benchmark에서 제외하고, 모든 manifest case를 `pair` 또는 `cluster`로 제한했다.

**이유:** 목표 코드는 Li–electrolyte cluster의 charge-state, solvent, 구조 완화, fragment integrity를 다룬다. GW100/G21 같은 단분자셋은 부호와 기본 ΔSCF 구현 점검에는 유용하지만 cluster의 배위수, 다중 Li+, ligand dissociation, conformer 문제를 검증하지 못한다. 주 SMD set이 이미 11건(`10 cluster + 1 pair`)이므로 최소 개수를 채우기 위해 단분자를 넣을 필요도 없다.

**예외:** H₂O/EC 같은 단분자는 설치·SCF·basis smoke test로는 유지할 수 있으나 release acceptance score에는 포함하지 않는다.

## 2026-08-15 — 허용 method를 두 계열로 제한

**결정:** active manifest에는 `wB97X-D3BJ/{def2-SVPD,def2-TZVPD}`와 `B3LYP/6-311++G(d,p)`만 남겼다.

**제외:** GW100/CCSD(T), G21IP/EA, ROP313, LIBE(ωB97X-V/def2-TZVPPD), M06-2X pair, B3PW91 redox, B3LYP/cc-pVDZ pair, 기타 functional/basis set은 현재 목적과 다른 method라서 제거했다. LIBE 구조 추출 script와 전용 unit test도 active project에서 삭제했다.

**이유:** 다른 method의 숫자를 현재 PySCF 결과에 맞추는 것은 코드 재현성 검증과 model accuracy 검증을 혼동한다. 향후 별도 benchmark project가 필요할 때만 복원한다.

## 2026-08-15 — wB97X-D3BJ/SMD 11건을 주 domain set으로 채택

**결정:** ChemRxiv preprint [Evidence for significant multi-Li+ clustering](https://doi.org/10.26434/chemrxiv-2025-ndqzk-v2)의 Table 5 11건을 주 test set으로 채택했다.

**이유:** 논문이 ωB97X-D3BJ/def2-TZVPD/SMD, ε=33.6, EC SMD descriptors를 명시하고 LiEC1부터 Li3EC10까지 실제 cluster-size 효과를 포함한다. 사용자의 wB97X method 범위 안에서 10개 이상의 cluster/pair case를 제공하는 가장 직접적인 문헌이다.

**제한:** preprint v2는 exact Cartesian coordinates가 출판 시 공개될 것이라고 적고 있어 현재 좌표가 없다. 또한 Table 5 전위는 harmonic thermal term과 FeCp+/0/Li 보정을 포함한다. 따라서 지금은 `planned full-potential benchmark`이며 현 stage-5 electronic EA와 절대 비교하지 않는다.

## 2026-08-15 — wB97X C-PCM을 독립 최소셋으로 인정하지 않음

**결정:** 같은 preprint Table 4의 C-PCM 6건은 sensitivity/cross-method subset으로 유지하되 “최소 10건 통과”로 표시하지 않는다.

**이유:** C-PCM, ε=33.6과 wB97X-D3BJ/def2-TZVPD가 맞지만 공개 case가 6건뿐이다. 수를 채우기 위해 다른 method, gas-phase data, 임의 구조를 섞는 것보다 부족함을 명시하는 편이 재현 가능하다.

## 2026-08-15 — B3LYP/PCM 14건을 부분 일치 set으로 채택

**결정:** [Xiang et al., ACS AMI 2015](https://doi.org/10.1021/acsami.5b05552)의 Li(EC/PC) cluster 14건을 B3LYP lane으로 채택했다.

**이유:** geometry/frequency가 B3LYP/6-311++G(d,p), PCM EC ε=89.78로 계산되었고 SI Figures S3–S4에 pair와 mixed cluster motif가 있다. 현재 stage 1/2의 geometry와 LUMO code path를 직접 점검할 수 있다.

**제한:** 논문은 PCM variant/cavity를 명시하지 않고 Cartesian 좌표 대신 그림을 제공한다. Table 1 값도 KS LUMO이지 EA/전위가 아니다. 따라서 `partial cross-code regression`이며 exact absolute-energy benchmark가 아니다.

## 2026-08-15 — B3LYP/SMD lane은 비워 둠

**결정:** B3LYP/6-311++G(d,p)/SMD cluster set을 억지로 만들지 않는다.

**이유:** 조건이 맞고 값/구조가 공개된 10건 이상의 cluster literature set을 확인하지 못했다. 사용자는 B3LYP/SMD production 계산은 할 수 있지만 이를 현재 paper validation으로 통과시킬 수 없다.

## 2026-08-15 — solvent model을 user-selectable하되 lane을 고정

**결정:** 당시 `--solvent-model smd|pcm` 선택을 도입했다. 이후 schema-v2는 solvent-free `gas` diagnostic까지 확장됐으며, manifest validator가 method profile과 phase 조합별 case 수와 match level을 보여준다.

**이유:** SMD와 PCM은 단순히 ε만 다른 같은 model이 아니다. SMD descriptor/CDS와 PCM equation/cavity 차이가 있어 서로의 문헌값을 교차 비교할 수 없다.

## 2026-08-15 — method provenance를 계산 로그에 추가

**결정:** 모든 `make_mf()` 호출 직후 scientific log에 `REDOX_EFFECTIVE_METHOD` JSON block을 쓴다. driver log 첫 줄에는 실제 subprocess command를 기록한다.

**block 포함 항목:**

- resolved XC/basis/grid/SCF threshold
- `smd_descriptors` 전체 또는 PCM method/ε/Lebedev
- runtime solvent class와 backend가 노출한 cavity/solver scalar
- charge, `2S`, RKS/UKS class, CPU/GPU
- PySCF/GPU4PySCF/NumPy version
- cross-stage `method_signature`

**이유:** 이전에는 결과 JSON을 열지 않으면 custom SMD 설정을 로그에서 확인하기 어려웠고, stage 2 PCM energy와 downstream SMD energy가 섞일 위험이 있었다.

당시 root schema-v1 entrypoint도 고정 `stage 5 + IEF-PCM ε=18.5`에서 환경변수 선택형으로 바꾸었다. 이 legacy entrypoint는 이후 direct-solvation branch 정리 과정에서 제거했다. 현재 조성 독립 retry 계산은 `scripts/run_direct_solvation_pipeline.py`, LiECn compatibility 실행은 `run_liec_n_pcm.sh`, 별도 phase 진단은 `scripts/run_redox_pipeline_v2.py`를 사용한다.

## 2026-08-15 — cross-stage solvent mismatch를 hard failure로 변경

**결정:** stage 3/4/5와 spin-density cube는 upstream stored method/signature와 runtime request가 정확히 일치해야 실행한다. resume signature에는 solvent details를 포함한다. software version과 execution backend(CPU/GPU)는 signature에서 분리해 각 result JSON/계산 로그에 남기고, 에너지 재사용 전에 exact compare한다. driver는 실제 `--python`을 probe해 normal resume의 current 판정에도 version/backend를 포함한다. 불일치 또는 구 결과의 provenance 누락은 재계산 대상이거나 downstream-only 실행의 hard failure다.

**이유:** 다른 Hamiltonian의 energy subtraction은 의미가 없다. method schema가 4로 올라갔으므로 구 signature의 결과는 새 run과 혼용하지 않는다.

## 2026-08-15 — thermal/potential 보정은 “문서화”와 “구현”을 분리 (schema-v1 역사 기록)

**당시 결정:** frequency, RRHO/qRRHO, conformer ensemble, 기준전극 보정은 필수 future stage로 명시하지만 schema-v1 계산 결과에 적용되었다고 표시하지 않는다.

**당시 존재한 것:** `scripts/redox_thermo.py`의 1 atm→1 M 수식, 이미 주어진 conformer free energy의 log-sum-exp, imaginary-frequency triage unit helper.

**후속 상태:** schema-v2에는 gas/PCM/SMD Hessian/frequency, RRHO/qRRHO evaluator와
PCM/SMD용 필수 absolute-reference profile calibration이 구현되었다.
`scripts/prepare_liec_n_conformers.py`는 사용자가 지정한 LiECn seed를 manifest로 준비할 뿐
production conformer search/dedup 또는 Boltzmann state ensemble을 수행하지 않는다.
Generic collector의 sampled-minimum 선택도 ensemble이 아니다. FeCp 계산 cycle은
구현되지 않았다.

**이유:** helper 함수가 존재하는 것과 실제 pipeline 산출물에 correction이 반영되는 것은 다르다. 이 문단의 electronic-only 판정은 schema-v1 JSON에만 적용된다.

## 2026-08-17 — schema-v2 stage isolation and direct-solution thermal lane

**Decision:** stage 3 accepts an explicit reduction/oxidation direction, the
former adiabatic stage becomes stage 4, and state-specific direct-solution
thermochemistry becomes stage 5. All new artifacts live below `results_v2`;
legacy scripts and outputs are not reinterpreted as v2 resume candidates.

**Reason:** old stage numbers encoded direction rather than calculation type,
and reusing the old stage-4 path for adiabatic artifacts could silently resume
an oxidation fixed-geometry JSON. The versioned root removes that ambiguity.
Requiring `--thermal-model` and a checksum-linked `--reference-profile-json`
prevents silent thermal/calibration choices. Numerical Hessian selection is not
an option in the canonical v2 lane.
