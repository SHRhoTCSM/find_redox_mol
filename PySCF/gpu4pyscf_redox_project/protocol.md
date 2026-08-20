# 계산 프로토콜

## 1. 범위

대상은 Li–carbonate pair와 2개 이상 fragment를 가진 cluster다. 검증 방법은 아래 두 계열로 제한한다.

- production composite: wB97X-D3BJ/def2-SVPD geometry → def2-TZVPD final SPE
- alternative: B3LYP/6-311++G(d,p) geometry/SPE

nominal paper electronic-structure regression에서는 geometry basis도 def2-TZVPD로 계산한다. 다만 source Cartesian과 geometry-phase 정의가 불완전하므로 이를 exact full-protocol reproduction이라고 부르지 않는다. 단분자 결과는 필요하면 SCF/basis 설치 smoke test로 돌릴 수 있지만 cluster protocol 승인에 필수는 아니다.

현재 실행 경계는 다음처럼 구분한다.

- `scripts/run_direct_solvation_pipeline.py`: 조성 독립적인 handler retry가 연결된
  **PCM direct-solution** runner다. 현재 adapter는 PCM만 전달하며 SMD/gas를
  선택하는 CLI가 아니다.
- `scripts/run_redox_pipeline_v2.py`: schema-v2의 `gas|smd|pcm` phase를 실행하는
  별도 driver다. `gas`는 gas reaction thermochemistry 진단이고, PCM/SMD는
  direct implicit-solution thermochemistry다.
- gas optimization/frequency와 same-geometry gas/continuum pair를 조립하는
  Born–Haber-style full cycle, conformer Boltzmann ensemble 및 계산된 기준전극
  cycle은 이 branch에 구현되어 있지 않다.

따라서 아래의 gas thermodynamic-cycle 식은 향후 구현 계약과 논문 해석을 위한
것이며, 현재 direct runner가 그 cycle을 수행한다는 뜻이 아니다.

## 2. 물리량과 phase 정의

reference charge를 Q, 그 상태의 최적화 구조를 `R_Q`라고 한다. energy 차감 항은 동일 XC, dispersion, basis, grid와 수치 설정을 사용한다. 같은 phase 안의 ΔSCF는 solvent model/parameters도 같아야 하며, gas↔continuum solvation pair는 **같은 geometry/electronic signature**에서 phase만 달라야 한다.

\[
EA_v = [E_Q(R_Q)-E_{Q-1}(R_Q)]\,27.211386\;\mathrm{eV}
\]

\[
IP_v = [E_{Q+1}(R_Q)-E_Q(R_Q)]\,27.211386\;\mathrm{eV}
\]

\[
EA_a = [E_Q(R_Q)-E_{Q-1}(R_{Q-1})]\,27.211386
\]

\[
IP_a = [E_{Q+1}(R_{Q+1})-E_Q(R_Q)]\,27.211386
\]

코드가 `ΔE_red=E_{Q-1}-E_Q`를 저장한다면 `ΔE_red=-EA_v`다. 이 부호를 result schema와 unit test에서 명시한다.

HOMO/LUMO는 `(phase, geometry, charge, 2S, alpha/beta)`가 고정된 Kohn–Sham orbital eigenvalue다. open-shell에서는 α/β frontier, SOMO와 orbital identity를 따로 기록한다. HOMO/LUMO는 ΔSCF IP/EA 또는 redox potential이 아니다.

vertical 값은 다음 세 종류를 섞지 않는다.

| 이름 | 고정되는 것 | solvent response | 용도 |
|---|---|---|---|
| `vertical_gas` | `R_Q` | 없음 | gas paired dataset/photoelectron 정의 |
| `vertical_nonequilibrium_pcm` | `R_Q`와 initial-state slow polarization | fast electronic polarization만 반응 | physical sudden solution IP/EA |
| `fixed_geometry_equilibrium_solvation` | `R_Q`만 | 각 charge에서 continuum 완전 평형 | schema-v2 Stage 3 diagnostic |

[PySCF 공식 solvent 문서](https://pyscf.org/user/solvent.html)는 vertical 과정에서 slow solvent 처리와 frozen density/potential 사용을 별도로 설명한다. 현재 Stage 3은 두 charge에 equilibrium PCM/SMD를 각각 붙이므로 `vertical_nonequilibrium_pcm`이 아니다. Stage 4는 target charge를 같은 equilibrium continuum에서 별도 최적화한 relaxed electronic 값이다. 해당 nonequilibrium 기능을 구현·검증하기 전에는 어느 값도 physical solution vertical로 이름을 바꾸지 않는다.

legacy/schema-v1 stage 5는 thermal term이 없는 adiabatic **electronic** EA/IP다. Canonical schema-v2 stage 5는 아래 별도 절의 direct implicit-solution RRHO/qRRHO lane이며, 두 결과를 같은 observable로 합치지 않는다. `adiabatic electronic`, `+ZPE 0 K`, `Gibbs 298 K`를 별도 observable로 보고한다.

## 3. 채택 method profile

### 3.1 wB97X production composite

| 항목 | geometry | final SPE |
|---|---|---|
| XC | wB97X-D3BJ | wB97X-D3BJ |
| basis | def2-SVPD | def2-TZVPD |
| grid | PySCF level 3 | PySCF level 3 |
| SCF tolerance | `1e-8` (`direct_scf_tol=1e-8`) | `1e-8` (`direct_scf_tol=1e-8`) |
| solvent | 선택한 SMD 또는 PCM을 양 상태에서 동일하게 사용 | 동일 |

이 composite는 대규모 cluster production용이다. `MULTI_LI_EC_SMD_11`의 nominal electronic method를 맞추는 **schema-v2 electronic/thermal sensitivity run**에서는 `--opt-basis def2-tzvpd --final-basis def2-tzvpd --adiabatic-opt-level low`로 두어 stage 1과 stage 4의 thermal Hamiltonian을 일치시킨다. 현재 stage 5는 `--adiabatic-opt-level high`를 거부한다. 이것만으로 gas-cycle, conformer ensemble, paper reference cycle 또는 exact source geometry까지 재현되지는 않는다.

### 3.2 B3LYP profile

- B3LYP/6-311++G(d,p)를 geometry와 SPE 모두에 사용한다.
- 검증 문헌 lane은 PCM, ε=89.78이다.
- 해당 논문은 PCM variant, cavity radii/scaling을 완전하게 명시하지 않았다. 따라서 geometry motif와 KS LUMO ranking을 우선 비교하고 absolute cross-code threshold를 강하게 두지 않는다.
- B3LYP/SMD cluster paper lane은 현재 없다.

## 4. solvent 선택과 재현 조건

### 4.1 SMD

wB97X 주 테스트셋의 paper condition:

```text
model = SMD
epsilon = 33.6
descriptors = [1.415, 1.415, 0.0, 0.735, 20.2, 33.6, 0.0, 0.0]
```

즉 ε만 바꾸는 일반 PCM과 달리 SMD는 8개 solvent descriptor와 cavity/CDS 구현이 모두 protocol이다. 현 코드는 EC-like descriptor vector 전체를 method signature에 넣는다.

### 4.2 PCM

wB97X comparison subset은 `C-PCM`, ε=33.6이다. B3LYP set은 Gaussian 09 “PCM”, EC ε=89.78로만 보고되어 variant가 불명확하다.

PCM exact-match checklist:

- PCM equation: C-PCM/IEF-PCM/COSMO/SS(V)PE
- static dielectric ε
- cavity radii table, scale, probe radius
- surface discretization/Lebedev order
- equilibrium/frozen setting
- solvent solver threshold
- PySCF/GPU4PySCF version

[PySCF solvent documentation](https://pyscf.org/user/solvent.html)은 C-PCM, IEF-PCM, SS(V)PE, COSMO와 SMD를 지원한다. 그러나 같은 model 이름만으로 Gaussian/ORCA cavity까지 같아지지는 않는다. 논문이 생략한 항목은 “unknown”으로 남기며 exact match로 승격하지 않는다.

### 4.3 일관성 gate

1. driver가 모든 stage에 같은 solvent option을 전달한다.
2. stage 1/2 JSON은 resolved method와 signature를 저장한다.
3. stage 3/4/5는 stage 2 signature와 runtime 요청을 비교하고 불일치 시 SCF 전에 실패한다.
4. 각 scientific log의 `REDOX_EFFECTIVE_METHOD` JSON block에서 resolved method, runtime solvent object, charge/spin, SCF class, software version을 확인한다.
5. result JSON의 `software_versions`와 `device`가 log 및 upstream energy JSON과 같아야 한다. 불일치하면 stage 1→2 및 stage 2→3/4/5 차감을 실행하지 않는다.
6. 같은 case의 Q와 Q±1 block에서 `method_signature`가 같아야 energy difference를 채택한다.

## 5. 구조·전자상태 protocol

1. 문헌 Cartesian 좌표가 있으면 그대로 seed와 고정-구조 test에 사용한다.
2. 좌표가 그림뿐이면 EC 및 Li/EC cluster seed dataset에서 조성에 맞는 구조를 선택하고 source/hash를 기록한다. 이는 paper geometry reproduction이 아니라 independent optimization이다.
3. Q와 Q−1/Q+1 각각 여러 cluster arrangement/conformer seed를 생성한다.
4. 각 state에서 even electron은 최소 `2S=0,2`, odd electron은 최소 `2S=1,3`을 시험한다. 자동 parity spin은 임시값일 뿐이다.
5. 최저 stable state와 저에너지 conformer들을 유지한다.
6. Li coordination, fragment 접촉, ring opening, ligand dissociation을 기록한다.

현재 코드는 3–5를 자동 완성하지 않는다. 특히 conformer search와 multiplicity scan은 외부에서 입력을 준비해야 한다.

### 5.1 Stage 4 수치 SCF recovery와 과학적 경계

Stage 4 geometry-point SCF는 production XC/basis/PCM에서 ordinary DIIS를 먼저
시도한다. 미수렴 시 같은 process 안에서 bounded damping/level shift(`0.2`, `0.5`)와
de-shift를 거쳐 마지막 zero-shift/zero-damping SCF가 수렴해야만 gradient를 계산한다.
Cycle 수만 늘린 동일 attempt를 Stage 4 outer retry로 반복하지 않는다.

Canonical ladder가 실패하면 composition이나 fragment 이름을 추론하지 않고 다음
density 경로를 순서대로 한 attempt에 하나씩 적용한다.

1. fresh atomic density
2. fresh Hückel density (`huckel`)
3. 같은 XC/PCM/geometry/state의 cheaper-basis density를 production basis로 투영
4. bounded Newton/CIAH density seed

Recovery policy `stage4-scf-recovery-v3`는 structured `scf_context`가 지목한 failure
phase에만 선택한 remedy를 적용한다. Geometry evaluation은 `geometry`, final
single-point는 `final_sp`이며, phase가 없는 legacy/unstructured failure만 `both`로
fail-safe routing한다. Geometry projection의 기본 source/target은
`def2-SVP`→`def2-SVPD`, final-SP projection은 `def2-TZVP`→`def2-TZVPD`다.
`pyscf.scf.addons.project_dm_nr2nr`로 density만 옮기며 atom/geometry/charge/spin,
Hermiticity와 electron count를 검증한다. Source energy는 diagnostic으로만 기록하고
energy difference나 gradient에 넣지 않는다. 4도 Newton energy를 채택하는 계산이
아니며, Newton density에서 ordinary production DIIS의 zero-shift cleanup을 다시
통과한 뒤에만 gradient를 허용한다. 최종 Stage 4 SPE는 항상 ordinary production
DIIS ladder로 별도 계산한다.

기본 fresh guess는 `atom`→`huckel`이다. `minao`와 `vsap`은 명시적으로 구성할 수
있지만, `vsap`은 설치된 GPU4PySCF UKS의 VSAP alias capability가 확인된 경우에만
opt-in이고 plain CPU-PySCF `sap`은 GPU recovery에서 선택하지 않는다. Newton/CIAH는
기본으로 켜진 마지막 bounded remedy지만, 실제 GPU4PySCF density fitting + UKS +
IEF-PCM 조합의 호환성과 수렴 이득은 GPU smoke에서 별도 확인해야 한다.

이 순서는 수치 convergence policy이고 electronic-state search policy가 아니다.
Converged SCF가 stable/lower root인지, SOMO가 어느 fragment에 있는지는 stability,
state-overlap, Löwdin/SOMO/spin-density evidence로 별도 판단한다. Cheap functional
preoptimization, smearing, MOM/state following은 현재 production recovery에 포함하지
않는다. PySCF의 일반 SCF convergence control과 density projection API는 각각
[SCF 사용 문서](https://pyscf.org/user/scf.html)와
[`pyscf.scf` API](https://pyscf.org/pyscf_api_docs/pyscf.scf.html)를 따른다.

### 5.2 Local-minimum frequency recovery

Stage 1/4 geometry optimizer의 gradient convergence만으로 minimum을 확정하지 않는다.
Stage 5가 각 state의 projected vibrational frequency를 검사하며 하나라도 `<=0 cm^-1`이면
thermal result를 실패 처리하고 diagnostic Hessian/mode 및 각 mode의 `±0.10 Å` seed를
성공 cache 밖에 저장한다. Frequency의 절댓값 치환, mode 삭제 또는 nonminimum에서의
RRHO/qRRHO 계산은 금지한다.

현재 handler coordinator의 v2 recovery는 두 phase다.

1. 매 round 현재 most-negative mode의 `+0.10 Å`와 `-0.10 Å` seed를 affected
   upstream state에서 각각 재최적화하고 Stage 5 Hessian을 다시 계산한다. Reference
   state면 Stage 1→2→4→5, target state면 Stage 4→5를 실행한다. Effective shared
   budget은 남은 handler/displacement-action/global budget과 hard cap 3의 최솟값이다.
2. 두 sign tree에서 local minimum을 얻지 못하고 그 effective budget을 모두 소진했을
   때만 별도 one-shot exact-initial-Hessian phase를 연다. Validated common reference를
   보존하는 target/Stage 4 endpoint를 reference/Stage 1보다 우선한다. 이후 동일 state
   안에서만 worst frequency가 0에 가까운 것, center electronic energy가 낮은 것,
   immutable ID 순으로 고르며 서로 다른 charge state의 절대 energy는 비교하지 않는다.
   선택 diagnostic의 most-negative mode `plus` nonzero seed를 사용한다. Mode 전체
   부호는 임의이므로 `plus`는 deterministic orientation일 뿐이다. 선택 priority/rank와
   sign rationale는 session/plan provenance에 저장한다.

Exact phase의 한도는 `--frequency-exact-hessian-max`(기본 1), exact action,
FrequencyFlattening handler 및 global correction budget의 잔여량을 모두 만족해야 1이다.
Stage 1/4의 시작점 production SCF가 mandatory unshifted cleanup까지 수렴한 뒤에만 같은
optimization XC/basis/solvent/dispersion method의 fresh Hessian을 계산한다. 이 Hessian은
Stage 5와 동일한 reviewed backend policy, finite/symmetry/component gate를 사용하고
project-level/full numerical fallback은 허용하지 않는다. Stage-local immutable
Cartesian artifact로 저장해 PySCF `hessian=True` bridge로 geomeTRIC에 전달하며 실제
factory/kernel consumption을 증명하지 못하면 결과를 거부한다. Optimization 후 Stage
5는 이 initial Hessian을 재사용해 minimum으로 가정하지 않고 독립적으로 same-phase
Hessian/frequency를 다시 계산한다.

Reference와 target이 한 tree에서 차례로 nonminimum일 수 있다. Reference-recovery
branch의 `reference_q`가 positive-frequency gate를 통과했지만 target이 실패하면 Stage
5 전체 success가 아니라 `success_reference_state_only` proof를 쓴다. 이 proof는
reference state JSON/NPZ와 실제 thermal protocol 및 mandatory reference-profile
path/SHA/signature, Stage 1/2 upstream, target diagnostic을 고정한다. Root의 양쪽 sign을
마친 뒤 full/reference-only candidate의 reference Gibbs를 같은 척도로 비교한다.
Reference-only minimum이 선택되면 모든 direction을 common-reference pending으로 두고,
다음 `FORCE=0`에서 그 Stage 1/2를 보존한 채 direction별 target Stage 4/5에 새 3+1
frequency budget을 준다. Pending proof는 reaction thermochemistry나 whole-stage success가
아니며 collector도 success로 집계하지 않는다.

Whole-stage reference recovery도 source direction만 먼저 갱신하지 않는다. Source의
인증된 full 1/2/4/5와 peer direction의 selected 1/2 + canonical 4/5 pending payload를
하나의 durable intent로 게시·reconcile해 모든 direction의 common reference를 맞춘다.

현재 reviewed Hessian capability policy는
`bench_mf_hessian_internal_component_fd_v3`이다. Hessian 객체의 `base`가 인증된
production SCF 객체와 동일한지 확인한 뒤, SCF의 `conv_tol_cpscf=1e-8`과 Hessian의
`max_cycle=100`, `level_shift=0`을 런타임에 설정하고 실제 유지된 값을 provenance에
기록한다. Exact initial Hessian 파일명에는 starting-geometry hash, method signature와
함께 calculation-attempt identity에서 만든 SHA-256 16자리 token을 넣어 attempt마다
고유하게 하고, 같은 경로의 다른 내용은 덮어쓰지 않는다. Hessian 계산 뒤 optimizer의
첫 평가에서는 backend 전에 freeze한 seed와 geometry SHA가 같고 좌표 최대 절대차가
`<=1e-8 Å`이며 production-SCF energy가 Hessian root를 `<=1e-7 Eh`로 재현해야 한다.
SHA, 좌표 또는 energy가 어긋나면 backend mutation/다른 시작점/root switch 가능성을
허용하지 않고 첫 gradient 전에 fail closed한다.

Exact branch의 authenticated frequency diagnostic/seed/parent와 geometry checkpoint는
서로 배타적이다. 선택적 SCF/OOM/preemption retry는 원래 seed의 pristine inputs를
replay한다. Checkpoint가 필요한 geometry correction은 기존 seed/Hessian과 혼합하지 않고
fail closed하며 새 authenticated seed/Hessian branch가 필요하다.

이 구현은 Gaussian `CalcFC`와 목적은 같지만 geomeTRIC/PySCF optimizer-identical
reproduction은 아니다. 또한 Stage 5 Hessian implementation 자체가 unsupported하거나
불완전할 때 alternate/transient backend를 선택하는 `HessianCapabilityHandler`와
구분한다. 그 backend-switch recipe는 현재 adapter에서 blocked이고, v2 bridge는 허용된
현재 same-method backend를 그대로 사용하므로 capability failure를 우회하지 않는다.

Positive-frequency gate를 통과한 pointer의 `minimum_validated=true`는 선택한
state/geometry의 harmonic **local** minimum만 의미한다. 두 sign 비교가 일부 실패한
displacement result는 `partial_sign_success`/`minimum_not_guaranteed`를 별도로 유지한다.
Exact-Hessian success가 `minimum_not_guaranteed=false`이더라도 conformer search,
multiplicity/root search 또는 global basin 탐색을 수행했다는 뜻은 아니다.

## 6. 298 K solution redox potential

redox potential 방법론의 장기 목표로는 gas geometry/frequency와 same-geometry
continuum single point를 조립하는 `thermodynamic_cycle`을 설계했다. 이는
Born–Haber-style 분해이며 thermal correction을 없애지 않는다. solution Hessian
대신 gas Hessian을 사용해 continuum cavity response의 비용·수치 잡음을 피할 수
있다는 것이 장점이다. 그러나 이 branch의 실행 가능한 production runner는 현재
direct PCM solution opt/Hessian 경로이고, 아래 full cycle은 아직 구현되지 않았다.

완전한 gas thermodynamic-cycle 기반 298 K solution redox potential로 가려면 다음
구성요소가 모두 필요하다. 이 목록은 현재 direct runner의 stage 번호가 아니라
미구현 full-cycle의 scientific requirement다.

1. 각 charge/conformer의 Hessian/frequency와 true-minimum 확인
2. ZPE, `Hcorr`, `TS`, raw RRHO 및 qRRHO correction
3. 1 atm↔1 M standard-state correction과 reaction molecularity
4. conformer Boltzmann ensemble
5. 같은 gas geometry·electronic method의 gas/continuum single point에서 `ΔGsolv` 계산
6. 동일 electrolyte 조건의 FeCp+/0 calibration과 Li/Li+ 변환

state/conformer `i`에 대한 cycle은 다음과 같다.

\[
\Delta G_{\mathrm{solv},i}=
E_{\mathrm{high}}^{\mathrm{SMD/PCM}}(R_i^{\mathrm{gas}})
-E_{\mathrm{high}}^{\mathrm{gas}}(R_i^{\mathrm{gas}})
\]

\[
\delta G_{\mathrm{thermal},i}^{\mathrm{gas}}=
G_{\mathrm{RRHO/qRRHO,low}}^{\mathrm{gas}}(R_i,T)
-E_{\mathrm{low}}^{\mathrm{gas}}(R_i)
\]

\[
G_i^{\circ,\mathrm{sol}} = E_{\mathrm{high}}^{\mathrm{gas}}(R_i)
+\delta G_{\mathrm{thermal},i}^{\mathrm{gas}}
+\Delta G_{\mathrm{solv},i}
+\delta G_{i}^{\circ,\mathrm{state}}
\]

\[
G_{\mathrm{ens}}=-RT\ln\sum_i g_i\exp[-G_i^\circ/(RT)]
\]

주 wB97X 문헌은 gas-phase harmonic frequency, SMD solvation-energy difference, FeCp+/0 experimental reference와 method correction을 사용한다. `298.15 K, 1 atm`은 논문 입력에서 확인된 값이 아니라 ORCA 6 기본값에 근거한 재현용 추론이다. 논문 SMD lane의 전체 shift 1.43 V를 다른 solvent/method에 보편 상수로 적용하지 않는다.

환원 `Ox+n e⁻→Red`에는 `ΔG_red=G_Red,ens-G_Ox,ens`를 사용한다. potential의 부호, `n`, energy unit과 reference scale은 calibration artifact의 식으로 명시한다. 고정 `4.44 V`, proton energy 또는 논문 `1.43 V`를 출처·조건 없이 전역 상수로 넣지 않는다.

target과 reference couple을 모두 같은 reduction convention으로 계산할 때는 다음 상대식으로 보고한다.

\[
E_{\mathrm{target}}^{(\mathrm{declared\ scale})}
=E_{\mathrm{ref,exp}}^{(\mathrm{same\ scale})}
-\frac{\Delta G_{\mathrm{red,target}}}{n_tF}
+\frac{\Delta G_{\mathrm{red,ref}}}{n_rF}
\]

reference의 solvent/electrolyte, 농도, 온도와 experimental potential scale을 함께 저장한다. 동일 조성의 1분자→1분자 electron transfer에서는 solute 1 atm→1 M 항이 상쇄될 수 있지만, 코드는 molecularity를 확인하여 각 항과 상쇄 결과를 명시적으로 기록한다.

raw harmonic RRHO와 qRRHO는 동일한 signed Hessian frequencies에서 나란히 계산·보존한다. PySCF bench-parity lane은 공개 구현이 호출하는 `pyscf.hessian.thermo.thermo`의 raw RRHO를 사용한다. Multi-Li ORCA 논문이 명시한 것은 gas-optimized geometry의 harmonic frequency로 얻은 ZPE/entropy까지이며 qRRHO flag는 미보고이므로 어느 convention도 paper-exact라고 부르지 않는다. Production robustness lane의 project qRRHO는 frequency scale `1.0`, `nu_ref=100 cm^-1`, numerical cutoff `1 cm^-1`, `T=298.15 K`, `p=1 atm`을 profile로 고정하고, `nu_ref=50/100/150 cm^-1` sensitivity는 같은 Hessian을 쓰되 각각 별도의 checksum-linked profile JSON으로만 수행한다. 50/150은 `project_sensitivity`이며 raw RRHO를 덮어쓰거나 같은 benchmark score에 섞지 않는다. `nu_ref`를 mode-exclusion cutoff와 혼동하지 않는다. 근거는 [PySCF RRHO benchmark](https://doi.org/10.1021/prechem.5c00258), [multi-Li 논문 v2](https://doi.org/10.26434/chemrxiv-2025-ndqzk-v2), [Grimme 2012](https://doi.org/10.1002/chem.201200497)이다.

### 6.1 direct solution과 gas cycle 선택

| 경로 | 필요한 계산 | 장점 | 위험/용도 |
|---|---|---|---|
| direct solution | state별 solution opt + solution Hessian + ensemble | solvent-induced geometry 변화 포함 | continuum Hessian/cavity response가 비싸고 noisy할 수 있음 |
| gas thermodynamic cycle | gas opt + gas Hessian + gas/solution SP + ensemble | solution Hessian 회피, component audit 용이, 주 문헌 cycle과 비교 가능 | gas ionic cluster 해리/재배열 가능 |

“solution geometry optimization of open-shell structures always fails and solution calculations are necessarily much more expensive”라고 일반화하지 않는다. continuum optimization이 어려운 case는 있지만 gas ionic cluster도 더 불안정할 수 있다. 대표 3 case로 wall time, SCF/geometry success rate, motif integrity를 비교한다. 목표가 실제 redox potential이면 어느 경로든 frequency/Hessian과 ensemble은 결국 필요하다.

### 6.2 gas-phase 사용 판정

| 목적 | gas 필요 | 현재 상태 |
|---|---|---|
| equilibrium SMD/PCM fixed-geometry ΔSCF, adiabatic electronic EA/IP 내부 검증 | 아니오 | legacy/schema-v1 electronic lane 또는 v2 stage 3/4로 실행 |
| gas vertical IP/EA 및 ECLiPF6 paired regression | 예 | schema-v2 gas stage 3 fixed-geometry ΔSCF 지원; paired regression fixture는 별도 필요 |
| physical solution vertical IP/EA | gas가 필수는 아님 | frozen/non-equilibrium PCM task 필요; 현 equilibrium stage와 다름 |
| B3LYP/PCM 구조 motif와 KS LUMO ranking | 아니오 | stage 1–2로 부분 회귀 |
| ChemRxiv Table 4/5 absolute potential | 예 | gas optimization/frequency·reaction ΔG 진단은 구현; solvation pair, ensemble, calibrated cycle은 미구현 |

`scripts/run_redox_pipeline_v2.py`의 `--solvent-model`은 `gas|smd|pcm`을 받는다.
`gas`에서는 solvent object를 만들지 않고 phase signature를 `gas`로 기록하며,
gas optimization/frequency와 reaction ΔG까지만 보고한다. 반면 handler 기반
`scripts/run_direct_solvation_pipeline.py`는 현재 PCM 전용이다. `ε=1` continuum는
cavity/model이 남으므로 gas substitute가 아니다. 향후 full-cycle 구현 항목은
[plan.md](plan.md), 현재 retry 실행 계약은
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)를 따른다.

`scripts/redox_thermo.py`의 ensemble helper는 아직 production ensemble에 연결되지 않았다. 반면 numerical cutoff와 Grimme entropy interpolation helper는 schema-v2 stage 5가 실제 Hessian/RRHO 결과에 적용한다. Full gas/continuum cycle, production conformer ensemble, gas-terminal electrode calibration은 여전히 미구현이다.

## 7. 보고 형식

각 case마다 다음을 분리 저장한다.

- electronic energies와 ΔSCF
- geometry/source/hash, charge, `2S`, SCF class
- XC/basis/grid/threshold
- SMD descriptors 또는 PCM method/ε/cavity runtime values
- software versions, CPU/GPU execution backend와 method signature
- frequency/ZPE/H/TS/qRRHO: legacy/schema-v1은 `not_computed`; schema-v2 stage 5는 state artifact에 저장
- conformer ensemble: 모든 현 lane에서 `not_computed`
- standard-state/reference electrode: v2 1→1 reaction의 per-species standard-state 항은 기록 후 상쇄; 기준전극은 필수 profile로 적용하고 path/SHA/signature와 부호식을 저장
- paper observable과 현재 결과의 comparability level

HOMO/LUMO는 screening 또는 B3LYP paper regression용 orbital observable로만 사용하며 EA/IP나 electrode potential로 이름을 바꾸지 않는다.

현재 stage result JSON과 `REDOX_EFFECTIVE_METHOD` log block에는 geometry hash, Q/2S, XC/basis/grid, SMD descriptor 또는 PCM 설정, method signature, software version과 CPU/GPU backend가 저장된다. Frequency/qRRHO와 reference calibration은 schema-v2 stage 5에서만 계산·적용된다. Generic collector는 conformer별 성공 결과에서 reference와 target의 sampled minimum을 독립 선택할 수 있지만, degeneracy와 Boltzmann weight를 사용한 thermodynamic conformer ensemble은 모든 현 lane에서 `false`/`not_computed`로 남는다.

신규 cycle에서는 다음을 별도 immutable artifact로 저장한다.

- gas optimization, gas frequency/Hessian, gas high-level SP
- 같은 gas geometry의 PCM/SMD SP와 `ΔGsolv`
- RRHO/qRRHO와 standard-state analysis
- state별 conformer ensemble
- reference calibration
- component artifact IDs와 coefficient/sign/unit을 가진 final `cycle_result.json`

미구현 gas-cycle의 목표 schema와 저장 경로는 [plan.md](plan.md)의
“JSON/metadata에 남길 정보”를 설계 기준으로 사용한다. 현재 실행 가능한
handler retry와 artifact 계약은
[direct_solvation_retry_policy.md](direct_solvation_retry_policy.md)가 우선한다.

## 8. 방법론 출처

- physical vertical process의 slow/frozen solvent polarization: [Tomasi et al., PCCP 2002](https://pubs.rsc.org/en/Content/ArticleLanding/2002/CP/B207281P), [PCM review](https://doi.org/10.1021/cr9904009)
- redox thermodynamic cycle, 표준상태와 reference convention: [Marenich et al., PCCP 2014](https://comp.chem.umn.edu/Truhlar/docs/1029.pdf)
- direct SMD와 gas-cycle 비교: [Ho, PCCP 2015](https://pubs.rsc.org/en/content/getauthorversionpdf/C4CP04538F)
- SMD의 electrostatic+CDS 정의: [Marenich, Cramer, Truhlar](https://doi.org/10.1021/jp810292n)
- 저주파 qRRHO: [Grimme 2012](https://doi.org/10.1002/chem.201200497)
- PySCF gas RRHO/Born–Haber workflow reference: [Benchmarking Foundation Potentials against Quantum Chemistry Methods for Predicting Molecular Redox Potentials](https://doi.org/10.1021/prechem.5c00258). 논문 workflow와 저자 공개 코드의 `thermo.thermo` 호출에서 raw PySCF RRHO를 확인했으며 qRRHO 후처리는 없다.
- PySCF PCM/SMD 및 frozen-solvent interface: [PySCF 공식 문서](https://pyscf.org/user/solvent.html)

## Schema-v2 direct implicit-solution thermochemistry

The Hessian/thermal execution contract was audited against the externally
supplied `bench_code/redox/utils/pyscf_utils.py` snapshot (not a repository or
runtime dependency), SHA-256
`6DBCE3113AE15843B2DCADF9AB74EAAD382576B5C3B12AADDBFB4B648EE497F8`:

| item | effective contract |
|---|---|
| KS construction | PySCF RKS/UKS → density fitting → `to_gpu()` → gas/no attachment, PCM, or SMD attachment |
| DFT grids | atom grid `(99,590)`; NLC grid `(50,194)` |
| SCF | `conv_tol=1e-8`, `direct_scf_tol=1e-8`, initial `max_cycle=50`; canonical damping/shift retry details are logged and a shifted retry must finish with an unshifted cleanup SCF. Stage-4 v3 outer recovery changes only the failure phase's density path (`atom`, `huckel`, geometry `SVP→SVPD` or final-SP `TZVP→TZVPD` projection, bounded Newton seed), never the accepted production Hamiltonian |
| density fitting | enabled; `def2-universal-jkfit` recorded in the resolved method |
| continuum surface | PCM/SMD `lebedev_order=29` unless an explicit, profile-matched PCM order is supplied |
| Hessian | Stage 5와 frequency-v2 Stage 1/4 initial Hessian 모두 capability policy `bench_mf_hessian_internal_component_fd_v3`의 GPU4PySCF `mf.Hessian().kernel()`, `auxbasis_response=2`; authenticated owner에서 CPSCF `conv_tol_cpscf=1e-8`, `max_cycle=100`, `level_shift=0`을 pin/검증/기록; no project/full numerical Hessian or fallback. Initial Hessian은 production SCF 뒤 계산해 attempt-token별 immutable artifact로 저장하고 PySCF `hessian=True` transport의 실제 사용 및 pre-Hessian seed 대비 첫 optimizer SHA equality/좌표차(`<=1e-8 Å`)/energy(`<=1e-7 Eh`) 연속성을 증명 |
| thermochemistry | PySCF `harmonic_analysis` and raw RRHO at profile-matched `T`/`P` (normally 298.15 K, 101325 Pa) |

The copied scope does not include the bench code's Sella optimizer; stages 1/4
retain geomeTRIC. It also does not copy the bench script's permissive behavior
after failed SCF/optimization or imaginary modes: the canonical lane fails
closed instead.  The LiEC runner may launch a new, bounded optimization attempt
from a provenance-validated geometry checkpoint as described in
`geometry_retry.md`; this does not relax the rule. Every individual attempt
still fails closed, and only a newly converged result is promoted. A displaced
imaginary-mode seed 자체는 accepted minimum이 아니지만, handler coordinator는 그
authenticated seed를 별도 branch의 upstream optimization 입력으로 실제 사용한다.
Default shared displacement tree를 소진하면 위 5.2절의 one-shot same-method exact initial
Hessian bridge가 실행될 수 있고, 어느 경로든 새 Stage 5 positive-frequency gate를
통과하기 전에는 canonical result로 승격하지 않는다.

The implemented v2 direct lane is

`solution opt(Q) + solution opt(Q±1) -> solution Hessian for each state ->`
`E_high,solution + [G_low,RRHO/qRRHO - E_low,solution]`.

For each selected thermal model,

`Delta G = (E_high,target - E_high,reference) +`
`[(G-E)_thermal,target - (G-E)_thermal,reference] + Delta G_standard-state`.

The reaction convention is always target minus reference. Reduction affinity
is `-Delta G`; oxidation free-energy IP is `+Delta G`. The 1 atm to 1 M
per-species term is recorded but cancels for this one-state-to-one-state
reaction. No gas energy or separately computed solvation term is permitted in
this lane. Translation/rotation remains ideal-gas RRHO applied to a continuum
solution Hessian and is labelled as that hybrid approximation.

The RRHO/qRRHO model and reference profile are mandatory user inputs. qRRHO
settings come only from the validated profile; the ORCA-compatible molecular
rotor inertia is derived separately for each optimized state as
`trace(principal moments)/3`. The numerical mode-exclusion cutoff remains
distinct from the interpolation reference frequency. The cutoff-filtered RRHO base supplies
ZPE/enthalpy for qRRHO, while raw RRHO from all positive projected modes is kept
as a separate audit value. `nu_ref=50/100/150 cm^-1` sensitivity must reuse the
same signed Hessian/frequencies and numerical cutoff, but each choice is an
explicit profile JSON; 50/150 are labelled `project_sensitivity` rather than a
paper setting.
Significant imaginary modes, unconverged center SCFs, excessive
center gradient, excessive Hessian antisymmetry, mixed thermal Hamiltonians,
and changed geometry hashes are hard failures. A project-level/full numerical
Hessian, an uneoptimized displaced geometry accepted as a thermal fallback,
CPU/semi-analytical Hessian, or unknown
backend component is forbidden. The accepted GPU4PySCF
`mf.Hessian().kernel` path may internally finite-difference only SMD CDS and
D3/D3BJ dispersion components. Each used component, its backend displacement
(SMD CDS `1e-4` bohr; D3 `1e-5` bohr), returned tensor evidence and total
assembly residual must be stored. Thus an active `wB97X-D3BJ` thermal Hessian
is allowed only with that D3 evidence; it is not described as fully analytic.
D4 is outside the audited allowlist and fails closed. The primary composite
protocol remains B3LYP thermal/geometry plus a
wB97X-D3BJ final electronic single point and is not paper-exact parity.

The first-optimizer energy comparison is a bounded root-switch safeguard, not
an SCF stability analysis or proof that the selected electronic root is the
global lowest root. Those electronic-state checks remain separate.

The validation paper's Table 5 uses gas-frequency Born–Haber thermochemistry.
Direct-solution Hessian results must not be scored as a reproduction of that
table; that comparison is outside this direct-solvation branch.

For one electron and `DeltaG = G_target-G_reference`, calibration is fixed as
`E_vs_ref = s*DeltaG/e - E_abs(reference)`, where `s=-1` for reduction and
`s=+1` for oxidation. For PCM/SMD, the absolute reference value, applicable
solvent identity/electrolyte, temperature/pressure, exact model parameters,
Lebedev/cavity, label, standard state and citation are mandatory profile fields.
The profile is required even for `thermal_model=rrho`; in that branch its
`thermal_qrrho` block is provenance-only and no qRRHO correction is applied.
PCM method/epsilon/Lebedev or SMD name/descriptors/Lebedev are exact machine
gates. `cavity_definition` is required source provenance but is not
machine-bound to a canonical runtime string. The profile cavity text must
be manually checked against the state JSON's `solvent_runtime` audit record; custom radii
tables are not selectable in the current CLI and therefore cannot be claimed as
paper-exact without a separate implementation. Gas thermochemistry also
requires a profile, but uses only its temperature/pressure and RRHO/qRRHO
provenance. Gas output contains reaction ΔG only and null calibration/potential;
it is not a direct-solvent potential or a Born–Haber-cycle reproduction.

Each state is stored below
`results_v2/stage5/states/<tag>/<state-label>/<artifact-id>/`, where the ID binds
charge/spin, geometry, electronic/thermal signatures, backend, and software
versions. The state JSON checksums its NPZ; the terminal reaction JSON checksums
both state JSON files. A mismatch is a resume/validation hard failure.

문헌 method name만 같아도 cavity, radii, discretization, nonequilibrium treatment 또는 non-electrostatic term이 다르면 exact cross-code condition은 아니다.
