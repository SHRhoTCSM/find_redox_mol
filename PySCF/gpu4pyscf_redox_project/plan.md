# Direct-solvent 구현과 Born–Haber 분리 계획

## 0. Repository 경계 — AS-IS와 TO-BE

**AS-IS:** 이 `PySCF/gpu4pyscf_redox_project`에는 legacy/schema-v1 electronic lane과, 새 번호 체계의 schema-v2 stage 1–5가 함께 있다. Schema-v2 stage 5는 `gas|pcm|smd` thermal phase를 upstream phase와 동일하게 실행하고 필수 reference profile로 T/P 및 RRHO/qRRHO provenance를 고정한다. PCM/SMD는 profile-calibrated 전위를 만들고 gas는 reaction ΔG만 만들며 calibration/potential은 `null`이다. Project/full numerical Hessian과 fallback은 금지하지만 GPU4PySCF backend 내부의 SMD CDS 및 D3/D3BJ 성분 수치미분은 증거와 함께 허용한다. D4는 감사 allowlist 밖이라 차단한다. Conformer ensemble은 아직 없다.

**TO-BE direct:** 이 repository의 gas phase는 backend/thermal 진단 및 gas reaction ΔG 범위로 제한하고, same-geometry gas/continuum solvation pair를 조립하는 Born–Haber cycle은 추가하지 않는다. 남은 일은 gas/PCM/SMD GPU integration fixture, 허용된 component provenance의 실제 artifact 검증, qRRHO sensitivity와 conformer ensemble 확장이다.

**TO-BE Born–Haber:** gas optimization/frequency, same-geometry gas/continuum SP, solvation pair, conformer ensemble, reference calibration과 potential 조립은 독립 sibling [PySCF_Born_Haber](../../PySCF_Born_Haber/README.md)에서만 개발한다. 아래 thermodynamic-cycle 감사·식·데이터 계획은 그 sibling으로 넘기는 scientific handoff이며, 이 direct repository에 같은 task를 다시 구현하라는 뜻이 아니다. 실제 구현 상태는 sibling의 `plan.md`가 authoritative하다.

## 1. 결론과 범위

목표 observable이 298 K solution redox potential이면 주 계산 경로는 **gas geometry/frequency + 같은 gas geometry의 gas/continuum single point + conformer ensemble + 기준전극 보정**으로 구성한 solution thermodynamic cycle로 둔다. 문서에서는 고전적인 고체 lattice cycle과 혼동하지 않도록 `thermodynamic_cycle`을 canonical 이름으로 쓰고, 설명할 때만 “Born–Haber-style cycle”이라고 부른다.

Legacy/schema-v1 stage 1–5는 버리지 않는다. 이 경로는 SMD/PCM 안에서 geometry와 electronic ΔSCF를 빠르게 확인하는 `electronic_diagnostic` lane으로 유지한다. Canonical schema-v2 stage 5의 direct-solution Hessian/RRHO/qRRHO와는 별도 경로다. Legacy lane은 다음 값을 만들지 않는다.

- gas energy 또는 gas optimized structure
- Hessian/frequency, ZPE, RRHO/qRRHO
- conformer free-energy ensemble
- 1 atm↔1 M bookkeeping
- reference-electrode calibration
- 298 K redox potential

따라서 이 계획의 gas-cycle/conformer/reference calibration이 구현되기 전에는 legacy stage 5 electronic EA/IP나 v2 stage 5 reaction ΔG를 논문 기준전극 전위와 직접 비교하지 않는다.

## 2. 관측량별 계산 정의

reference state의 charge를 `q`, 그 상태의 최적 구조를 `R_q`라고 한다.

| 관측량 | 계산 | phase 규칙 | 보고 이름 |
|---|---|---|---|
| HOMO/LUMO | 한 SCF의 orbital eigenvalue | gas, equilibrium PCM/SMD를 각각 별도 산출물로 저장 | `KS_HOMO`, `KS_LUMO`; open shell은 α/β/SOMO 분리 |
| gas vertical IP | `E(q+1;R_q)-E(q;R_q)` | 두 상태 모두 gas, 같은 좌표 | `VIP_gas_electronic` |
| gas vertical EA | `E(q;R_q)-E(q-1;R_q)` | 두 상태 모두 gas, 같은 좌표 | `VEA_gas_electronic` |
| solution physical vertical IP/EA | 위와 같은 고정 핵좌표 + initial-state slow solvent polarization 고정 | non-equilibrium/frozen PCM 필요 | `VIP/VEA_nonequilibrium_pcm` |
| legacy stage 3/4 또는 schema-v2 stage 3 | 같은 핵좌표에서 두 charge를 각각 equilibrium continuum로 재수렴 | equilibrium SMD/PCM | `fixed_geometry_equilibrium_solvation_delta_scf` |
| adiabatic electronic IP/EA | 각 charge의 독립 최적 구조에서 electronic energy 차 | phase와 geometry protocol을 이름에 포함 | `AIP/AEA_*_electronic` |
| 0 K adiabatic IP/EA | electronic 값 + ZPE 차 | 각 state minimum 필요 | `AIP/AEA_*_zpe_0K` |
| 298 K redox potential | state별 solution standard Gibbs free energy 차 + reference calibration | thermodynamic cycle 전체 필요 | `Ered_298K_vs_<reference>` |

코드가 reduction energy를 `ΔE_red=E(q-1)-E(q)`로 저장한다면 `ΔE_red=-VEA`다. 이 부호 관계를 schema와 unit test에 고정한다.

### vertical IP/EA에 implicit solvation이 반드시 필요한가

아니다. 무엇을 검증하는지에 따라 다르다.

- gas photoelectron/공개 gas paired dataset을 검증하면 gas가 맞다.
- 용액에서 순간적인 vertical electron transfer를 뜻하면 implicit solvent가 적절하지만, 핵뿐 아니라 느린 solvent polarization도 initial state에 고정한 non-equilibrium/frozen PCM이어야 한다.
- 현재처럼 각 charge에 평형 PCM/SMD를 독립 적용한 고정구조 ΔSCF는 유용한 screening 값이지만 physical vertical solution IP/EA와 같지 않다.
- SMD는 solvation free energy용 equilibrium model로 쓰고, frozen-solvent vertical 경로는 구현·검증된 PCM 기능으로 별도 둔다. SMD와 IEF-PCM 결과를 한 benchmark 점수로 합치지 않는다.

## 3. 첨부 `bench_code/redox` 감사 결과

감사 기준 경로는 `<bench_code>=C:/Users/rhosh.LGENSOL/Documents/claude_workspace/bench_code`다. 재검증 가능하도록 이번에 읽은 파일을 고정한다.

| 파일 | SHA-256 | 주요 근거 line |
|---|---|---|
| `run_redox.sh` | `89B8BDE7EB9B0D0A4E3A927B4ADAA2F179AC0285256C8F37AE96306134F2ED5A` | 154–157: result dir로 `pushd` 후 module 실행 |
| `redox/scripts/calc_redox.py` | `00B89B0A47DF0BA3186DD0C2CF6D55B9D06BF74BD8DE53BC99138A654276C3DA` | 326–352 SP dispatch; 357–403 solvation; 405–422 reference/조립식 |
| `redox/utils/pyscf_utils.py` | `6DBCE3113AE15843B2DCADF9AB74EAAD382576B5C3B12AADDBFB4B648EE497F8` | 163–164, 227–254 solvent 선택; 465–479, 500–512, 539–541 convergence/frequency |
| `redox/utils/mlip_utils.py` | `CF44D34B06389572E789F58C1F5EE07A1C2AE8F0BA8DBB879C46AE0890BAA2C6` | 32–33 spin metadata; 181–225 SP 반환형/단위 경로 |
| `redox/utils/run_crest.py` | `E0A08BFC3EC2DE5A1F74C77115461C2EE0790B8625432524A7BFFD61DA05506C` | 71–80 CREST energy parse fallback |

첨부 파일이 바뀌어 SHA-256이 달라지면 이 감사 결론을 그대로 적용하지 않고 다시 확인한다.

첨부 구현의 최종 조립식은 상태 `s`에 대해 대략 다음과 같다.

```text
ΔGsolv_s  = E_M06,SMD_s - E_M06,gas_s
δGtherm_s = G_tot,opt_s - E_elec,opt_s
Gcomp_s   = E_SP_s + δGtherm_s + ΔGsolv_s
ΔGred     = Gcomp_Red - Gcomp_Ox + proton_term
Ered      = -ΔGred/n_e - E_ref
```

이 형태는 `opt/frequency=gas`, `E_SP=gas`, solvation pair가 같은 gas geometry·같은 electronic method이고 reference convention이 맞을 때만 thermodynamic cycle이 된다. 현재 첨부 코드는 이 계약을 강제하지 않으므로 그대로 합치지 않는다.

### 구현 전에 반드시 고칠 항목

1. `protocol=thermodynamic_cycle`에서는 optimization/frequency와 high-level reference SP를 gas-only로 hard gate한다. `single_point.with_solvent=true` 상태에서 별도 `ΔGsolv`를 더하는 double counting을 금지한다.
2. 하드코딩된 M06-2X/6-31G*/SMD solvation pair를 제거하고, gas/IEF-PCM/SMD와 wB97X-D3BJ/def2-SVPD→TZVPD 또는 B3LYP/6-311++G(d,p)를 resolved configuration으로 받는다.
3. `Warning(...)` 객체 생성으로 끝내지 말고 SCF/geometry/frequency 실패를 artifact failure로 기록하고 downstream 조립을 막는다.
4. imaginary frequency 전체 목록과 mode를 저장한다. true-minimum gate, 재최적화 규칙, raw RRHO 및 qRRHO를 분리한다.
5. 최저 electronic conformer 하나만 고르지 않는다. 살아남은 모든 conformer에 composite `G_i`를 만든 뒤 state별 log-sum-exp ensemble을 계산한다.
6. Ox/Red 조성, `q_red=q_ox-n_e` 관계, electron parity, `multiplicity=2S+1`을 preflight에서 검증한다.
7. 고정 `4.44 V`, `11.4473 eV`, `1.43 V`를 전역 상수로 사용하지 않는다. reference couple, scale, solvent/electrolyte, 온도, 출처와 sign equation을 calibration artifact에 기록한다.
8. restart는 숫자 파일 존재가 아니라 geometry/config/upstream artifact hash와 승인된 environment compatibility policy를 모두 통과할 때만 허용한다.
9. MLIP single-point 반환형과 eV/Hartree 단위를 바로잡기 전까지 thermodynamic cycle의 energy source로 사용하지 않는다.
10. CREST energy parse 실패를 `0`으로 대체하지 않고 해당 candidate를 실패/제외 처리한다.

## 4. 목표 계산 DAG

```mermaid
flowchart TD
    C["case spec + source structure"] --> P["preflight: composition/Q/2S/sign"]
    P --> CS["state-specific conformer search"]
    CS --> GO["gas optimization"]
    GO --> GF["gas Hessian/frequencies"]
    GO --> GE["gas high-level SP"]
    GO --> SE["same-geometry SMD/PCM high-level SP"]
    GF --> TH["RRHO + qRRHO + standard state"]
    GE --> SG["state/conformer G"]
    SE --> SG
    TH --> SG
    SG --> EN["state conformer ensemble"]
    EN --> CY["reaction/cycle assembly"]
    REF["reference-couple calibration"] --> CY
    CY --> V["Ered at 298 K vs declared scale"]
```

각 state/conformer `i`에 대해 다음 항을 별도로 저장한다.

\[
\Delta G_{\mathrm{solv},i}=
E_{\mathrm{high}}^{\mathrm{continuum}}(R_i^{\mathrm{gas}})
-E_{\mathrm{high}}^{\mathrm{gas}}(R_i^{\mathrm{gas}})
\]

\[
\delta G_{\mathrm{thermal},i}^{\mathrm{gas}}=
G_{\mathrm{RRHO/qRRHO,low}}^{\mathrm{gas}}(R_i,T)
-E_{\mathrm{low}}^{\mathrm{gas}}(R_i)
\]

\[
G_i^{\circ,\mathrm{sol}}=
E_{\mathrm{high}}^{\mathrm{gas}}
+\delta G_{\mathrm{thermal},i}^{\mathrm{gas}}
+\Delta G_{\mathrm{solv},i}
+\delta G_i^{\circ,\mathrm{standard\ state}}
\]

\[
G_{\mathrm{state,ens}}=-RT\ln\sum_i g_i
\exp[-G_i^{\circ,\mathrm{sol}}/(RT)]
\]

환원 `Ox + n e⁻ → Red`에는 `ΔG_red=G_Red-G_Ox`를 사용한다. 최종 potential은 calibration artifact에 저장된 reference equation으로 변환한다. 코드에는 전자 1개의 eV와 V가 수치상 같다는 가정 대신 `n_e`, energy unit, Faraday constant/sign convention을 명시한다.

### harmonic frequencies, raw RRHO와 qRRHO

- harmonic frequency 계산과 thermochemistry model 선택은 같은 말이 아니다. raw RRHO와 qRRHO는 같은 signed Hessian frequencies를 소비하지만, raw RRHO는 모든 양의 진동 mode에 harmonic-oscillator entropy를 적용하고 qRRHO는 저주파 entropy를 rotor limit와 연속 보간한다.
- multi-Li ORCA 논문은 gas-optimized geometry에서 harmonic frequency로 ZPE와 entropy를 얻었다고 명시하지만 qRRHO flag, 기준주파수, numerical cutoff, scale factor를 보고하지 않았다. 따라서 그 논문이 raw RRHO 또는 qRRHO를 썼다고 단정하지 않고 cycle reproduction score도 direct 결과에 부여하지 않는다.
- PySCF 구현 검증의 bench-parity lane은 저자 공개 코드가 호출하는 `pyscf.hessian.thermo.thermo`의 raw RRHO를 사용한다. 이 값은 PySCF branch 구현 검증값이지 multi-Li ORCA 논문의 paper-exact thermochemistry라는 뜻이 아니다.
- production robustness lane은 project qRRHO postprocessor를 별도 결과로 산출한다. 기본 `nu_ref=100 cm^-1`, numerical cutoff `1 cm^-1`, scale `1.0`과 50/150 sensitivity는 profile에 명시하되 raw RRHO를 덮어쓰거나 같은 benchmark score에 섞지 않는다. qRRHO는 Hessian을 다시 계산하는 단계가 아니다.
- `50/100/150 cm^-1`는 mode를 삭제하는 cutoff가 아니라 qRRHO **보간 기준주파수** `nu_ref` sensitivity다. numerical mode-exclusion cutoff `1 cm^-1`와 별도 필드로 저장하고, 현재 direct lane에서는 각 `nu_ref`를 별도 checksum-linked profile JSON으로만 지정한다.
- signature에는 implementation/variant, `nu_ref`, damping exponent, rotor-inertia convention, numerical cutoff, frequency/ZPE scale factor, T/P와 standard state를 넣는다. 모든 state와 conformer에 같은 설정을 적용한다.
- imaginary frequency는 qRRHO로 고치거나 절댓값 처리하지 않는다. minimum gate를 먼저 통과시킨 뒤 conformer별 qRRHO를 계산하고 state ensemble을 조립한다.
- source input/output에서 `QuasiRRHO=false` 또는 다른 `%freq` 설정이 확인되면 paper regression lane만 그 값으로 갱신한다. raw RRHO와 qRRHO를 서로 덮어쓰거나 같은 benchmark score에 섞지 않는다.

근거: [주 검증 논문 v2](https://doi.org/10.26434/chemrxiv-2025-ndqzk-v2), [ORCA 6.0 frequency defaults](https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/frequencies.html), [ORCA qRRHO 설명](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/thermochemistry.html), [Grimme qRRHO](https://doi.org/10.1002/chem.201200497).

## 5. 코드 변경 단위

### Phase 0 — 현재 전자 lane 동결

- stage 1–5의 현재 schema/계산 결과를 `electronic_only` release profile로 고정한다.
- `stage3/4 vertical` 표시를 `fixed_geometry_equilibrium_solvation`으로 변경한다.
- direct SMD/PCM 결과와 thermodynamic-cycle component가 서로 입력으로 사용되지 않도록 namespace를 분리한다.

### Phase 1 — schema와 immutable artifact 저장소

다음 식별자를 도입한다.

- `case_id`, `structure_id`, `conformer_id`, `state_id`, `transition_id`
- `electronic_signature`: XC, dispersion, basis, grid, SCF 설정
- `phase_signature`: `gas` 또는 PCM/SMD 전체 설정
- `state_signature`: geometry hash, charge, `2S`, electron count
- `task_id`: task type + input artifact IDs + resolved scientific configuration. environment는 별도 signature로 두고 재사용 때 compatibility policy를 검사한다.
- `attempt_id`: 같은 task의 독립 실행
- `artifact_id`: 성공 attempt를 atomic finalize할 때만 생성한다. `artifact_id` 필드를 제외한 immutable canonical result payload와 output-file checksum manifest를 hash한 뒤 final `result.json`에 삽입하여 자기참조를 피한다.
- `environment_signature`: code revision, software/backend/hardware/thread 설정

권장 canonical layout:

```text
inputs/
  cases/<case_id>.json
  structures/<structure_id>.xyz
runs/<run_id>/
  run-manifest.json
  commands.jsonl
  task-attempts.jsonl
artifacts/<task_type>/<task_id>/<attempt_id>/
  attempt.json
  result.json  # succeeded attempt에만 atomic finalize
  stdout.log
  stderr.log
  files/{geometry.xyz,trajectory.xyz,hessian.npz,modes.npz}
index/{catalog.jsonl,catalog.sqlite}
validation/<validation_id>/{report.json,report.csv}
schemas/*.schema.json
```

현재 `results_stage*` 경로는 Windows에서 symlink 대신 최신 `artifact_id`를 가리키는 compatibility pointer JSON으로 유지한다. `tag`는 표시용이며 identity로 쓰지 않는다. 성공 artifact를 덮어쓰지 않고 새 attempt가 이전 attempt를 `supersedes`하도록 한다.

`attempt.json`은 `running|failed|interrupted|succeeded`, timestamps, exit code와 error를 기록하는 mutable lifecycle record다. 비성공 attempt에는 `artifact_id`와 final `result.json`이 없다. 성공 시 output을 검증한 뒤 immutable `result.json`과 completion marker를 atomic commit하고 `attempt.json`을 `succeeded`로 마감한다.

resume은 `task_id`만으로 허용하지 않는다. attempt의 `status=succeeded`, atomic completion marker, result/output checksum, upstream artifact IDs, `environment_signature` exact match 또는 사전에 승인된 compatibility policy를 모두 확인한다. `running|failed|interrupted` attempt는 재사용하지 않는다. backend/version을 바꾼 재현성 시험은 새 attempt로 실행하고 서로 다른 energy chain을 조용히 혼합하지 않는다.

### Phase 2 — 공통 SCF builder의 gas 지원

- `phase.kind`를 `gas|pcm|smd`로 만든다.
- gas이면 solvent object를 생성하지 않는다. `ε=1` 경로를 금지한다.
- resolved `mf.xc`, `mf.nlc`, `mf.disp`, D3BJ package/version 및 dispersion contribution을 저장한다.
- gas↔continuum solvation pair는 electronic/state/geometry signature가 같고 phase signature만 달라야 한다.
- physical solution vertical용 `nonequilibrium_pcm`은 equilibrium PCM과 별도 task type으로 구현하고 frozen slow-polarization source artifact를 기록한다.

### Phase 3 — gas optimization/frequency

- state×conformer별 gas optimization, 최종 clean SCF, stability, `<S²>`, gradient, fragment integrity를 hard gate한다.
- frequency artifact에는 full frequencies, eigenvectors/modes, Hessian checksum, imaginary-mode classification을 저장한다.
- Hessian은 raw artifact, RRHO/qRRHO는 이를 소비하는 재계산 가능한 분석 artifact로 분리한다.
- wB97X-D3BJ Hessian에 D3BJ second derivative가 포함되는지는 독립 문헌 frequency와 runtime class/version provenance로 검증한다. FD 비교는 금지한다.

### Phase 4 — thermochemistry/ensemble/reference

- 모든 retained conformer에 high gas SP와 same-geometry PCM/SMD SP를 수행한다.
- raw RRHO/qRRHO, standard-state term, degeneracy, ensemble weight를 저장한다.
- reference couple도 같은 cycle로 계산하거나, experimental calibration을 쓸 경우 source/conditions/method correction을 별도 artifact로 저장한다.
- `cycle_result.json`은 component artifact ID, 계수, 단위, 부호를 참조하여 다시 조립 가능해야 한다.

### Phase 5 — validator와 report

release profile을 분리한다.

- `electronic_only`
- `thermochemistry_complete`
- `paper_absolute_potential`

각 profile은 필요한 artifact가 없으면 실패한다. validator는 path 이름이 아니라 artifact DAG edge와 checksum을 검증한다.

## 6. JSON/metadata에 남길 정보

### case input

```json
{
  "schema_name": "redox.case",
  "schema_version": "2.0.0",
  "case_id": "liec1_seed01",
  "structure_id": "sha256:...",
  "states": {
    "oxidized": {"charge": 1, "spin_2s": 0},
    "reduced": {"charge": 0, "spin_2s": 1}
  },
  "transition": {"direction": "reduction", "n_electrons": 1},
  "structure_provenance": {
    "status": "source_exact|seed_from_source|reconstructed|unavailable",
    "source_record": "...",
    "source_sha256": "..."
  }
}
```

### 공통 result envelope

```json
{
  "schema_name": "redox.calculation",
  "schema_version": "2.0.0",
  "artifact_id": "sha256:...",
  "status": "succeeded",
  "task": {"type": "gas_frequency", "task_id": "...", "attempt_id": "...", "supersedes": null},
  "timing": {"created_at": "...", "started_at": "...", "finished_at": "..."},
  "execution": {"exit_code": 0, "completion_marker": "...", "error": null},
  "identity": {"case_id": "...", "conformer_id": "c01", "state_id": "q0_s0"},
  "state": {"charge": 0, "spin_2s": 0, "multiplicity": 1, "electron_count": 210},
  "method": {
    "electronic": {"xc": "wb97x-d3bj", "basis": "def2-svpd", "grid_level": 3},
    "phase": {"kind": "gas"}
  },
  "inputs": [{"role": "geometry", "artifact_id": "...", "sha256": "..."}],
  "results": {},
  "quality": {},
  "provenance": {
    "code_revision": "...",
    "software_versions": {},
    "backend": {},
    "argv": []
  },
  "artifacts": []
}
```

필수 계산별 추가 필드:

| task | 필수 result/quality |
|---|---|
| SCF/SP | total energy+unit, orbital α/β, SCF attempts/convergence/stability, `<S²>`, resolved dispersion |
| optimization | initial/final geometry hash, convergence criteria/values, final gradient, trajectory, integrity |
| frequency | Hessian/modes checksum, full frequencies, imaginary-mode decision; 온도 의존 thermochemistry는 포함하지 않음 |
| thermochemistry | frequency artifact ID, ZPE/Hcorr/TS, T/P, RRHO와 qRRHO 양쪽, implementation/`nu_ref`/numerical cutoff/scaling, standard state |
| solvation | paired gas/continuum artifact IDs, identical geometry/electronic signature check, `ΔGsolv` |
| ensemble | conformer IDs, degeneracy, relative G, weights, energy window, dedup rule |
| calibration | reference couple/scale, solvent/electrolyte/T, equation/sign, DOI, correction source |
| potential | Ox/Red ensemble IDs, `n_e`, all component coefficients, `ΔGred`, final V와 scale |

## 7. 검증 데이터셋 준비

### Tier A — acquisition-ready gas code-parity 후보

1. **ECLiPF6 paired cluster data**
   - 공개 위치: <https://github.com/leifjacobson/MLFF_test_data/tree/main/ECLiPF6>
   - exact Cartesian, charge, gas wB97X-D3BJ/def2-TZVPD energy/force/dipole가 있다.
   - 동일 좌표의 `dataset_i↔iii`와 `dataset_ii↔iv`를 coordinate hash로 pair한다.
   - 최소 10개를 size/charge/composition으로 층화하여 gas fixed-geometry VEA/detachment regression에 사용한다.
   - multiplicity가 JSON에 없으므로 electron parity와 source input을 audit한 뒤 활성 manifest에 넣는다.
   - `i↔ii`는 wB97X-3c/SMD geometry + gas TZVPD SP의 paper-composite relaxed EA이지 strict gas AEA가 아니다.

2. **Dajnowicz 2022 cluster data**
   - 공개 gas coordinates/energies/gradients는 single-point, force, D3BJ, parser 및 seed provenance 검증에 쓴다.
   - charge-state pair 또는 redox reference로 오해하지 않는다.

### Tier B — 부분 실행 가능한 orbital/structure regression

3. **B3LYP/6-311++G(d,p)/PCM Li–EC/PC 14**
   - 논문 LUMO와 SI motif/rank를 비교한다.
   - Cartesian과 PCM cavity가 없으므로 reconstructed seed를 source geometry라 부르지 않는다.
   - absolute LUMO equality, EA/IP 또는 potential gate로 사용하지 않는다.

### Tier C — redox-potential protocol target

4. **multi-Li EC SMD Table 5**
   - active 값은 현재 v2에 pin한다. 새 version이 있으면 좌표·method·값을 재감사한 뒤 별도 dataset version으로 이관한다.
   - LiEC3PF6를 제외한 10개 E1 값은 full cycle 완성 후 trend/protocol target으로 사용한다.
   - exact Cartesian/source input이 없으므로 현재는 numerical reproduction gate가 아니다.
   - LiEC3PF6는 조성상 `0 singlet→−1 doublet`으로 실행하되 source caption 충돌이 해결될 때까지 0.33 V absolute error에서 제외한다.

### 구조 수집 규칙

각 구조는 다음 네 상태 중 하나여야 한다.

- `source_exact`: source record에서 그대로 받은 Cartesian과 checksum
- `seed_from_source`: 다른 계산의 공개 구조를 초기 seed로 재사용
- `reconstructed`: figure/chemical intuition으로 만든 구조
- `unavailable`: 값은 있으나 구조 없음

reference structure와 seed structure locator를 항상 분리한다. 다운로드 시 원본 URL, 접근일, source version/commit, file SHA-256, record index를 보존한다. 최적화된 구조는 원본을 덮어쓰지 않고 새 `structure_id`로 저장하며 parent seed ID를 기록한다.

### 데이터셋 활성화 절차

1. source archive를 version/commit에 pin하고 checksum manifest를 만든다.
2. parser로 원자·좌표·charge·energy unit을 검증한다.
3. coordinate hash로 paired states를 묶는다.
4. formula/electron parity/multiplicity를 audit한다.
5. 10개 pilot을 층화 선택하고 선택 규칙을 저장한다.
6. source energy 차와 CSV reference를 독립 재계산한다.
7. 고정구조 PySCF 계산을 실행하고 spin density/SCF root를 확인한다.
8. 통과 후에만 `benchmark_manifest.json`의 active count에 포함한다.

## 8. 검증 순서와 초기 acceptance gate

이 수치는 보편적인 화학 정확도가 아니라 첫 구현의 engineering release gate다.

| 단계 | 볼 값 | 초기 gate |
|---|---|---:|
| 동일 backend replay | total E | `≤1e-7 Eh` |
| 저장 식 재조립 | ΔSCF/component closure | `≤1e-8 eV` |
| CPU↔GPU same geometry | total E | 목표 `1e-7`, 최대 `1e-6 Eh` |
| ECLiPF6 gas fixed-R cross-code | VEA/detachment | MAE `≤0.02 eV`, max `≤0.05 eV`, ≥95% stable/converged |
| exact settings/cavity solution cross-code | fixed-R ΔSCF | MAE `≤0.05 eV`, max `≤0.10 eV` |
| strict same-protocol AIP/AEA | electronic ΔSCF | MAE `≤0.05 eV`, max `≤0.10 eV`; same minimum |
| same-conformer optimized geometry | heavy-atom RMSD | `≤0.10 Å` initial target |
| B3LYP figure-only LUMO | ranking | provisional Spearman `ρ≥0.9`; absolute gate 없음 |
| full cycle exact-input code reproduction | potential | MAE `≤0.05 V`, max `≤0.10 V` |

paper input/cavity가 불완전하면 tight gate를 적용하지 않는다. 실험 onset/SEI 전압은 kinetics, electrode, salt, concentration의 영향을 받으므로 molecular equilibrium potential의 코드-reproduction gate와 별도 평가한다.

## 9. 구현 후 실행 순서

1. unit/schema/sign/hash/energy-equation tests
2. Dajnowicz 3–10 fixed-geometry gas SP/gradient replay
3. ECLiPF6 10 paired gas fixed-R ΔSCF
4. 대표 3 case의 gas opt/frequency 및 RRHO/qRRHO sensitivity
5. 같은 gas geometry의 gas↔PCM/SMD SP closure
6. Ox/Red state별 3개 이상 conformer ensemble
7. reference couple cycle 및 sign/scale unit test
8. small/medium/PF6-containing 3 case의 end-to-end potential
9. multi-Li 10 usable E1 case 전체 trend
10. grid/basis/conformer/cluster-shell sensitivity와 release report

gas ionic cluster가 해리되거나 source motif를 잃으면 cycle을 억지로 완성하지 않는다. 실패 artifact를 보존하고 direct-solution optimized geometry lane을 sensitivity 결과로 따로 보고한다.

## 10. 완료 조건

- gas phase가 solvent object 없는 실제 Hamiltonian으로 구현됨
- equilibrium PCM/SMD, non-equilibrium PCM, gas 결과가 명칭과 schema에서 분리됨
- 모든 subtraction/cycle edge가 compatible signature와 artifact hash로 검증됨
- SCF/optimization/frequency 실패가 downstream potential을 만들지 못함
- raw RRHO와 qRRHO가 별도 저장되고, 별도 profile JSON으로 `nu_ref=50/100/150 cm^-1` sensitivity를 재조립함
- 모든 retained conformer가 ensemble에 포함되거나 제외 이유가 있음
- reference scale/조건/식/출처가 machine-readable함
- ECLiPF6 최소 10 pair가 source hash와 spin audit를 갖고 실행됨
- full cycle 대표 3 case가 componentwise closure를 통과함
- exact structure가 없는 논문 case를 exact numerical benchmark라고 표시하지 않음
