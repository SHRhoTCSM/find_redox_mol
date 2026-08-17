# GPU4PySCF Born–Haber redox project scaffold

이 디렉터리는 direct-solvent `PySCF`와 분리된 독립 `PySCF_Born_Haber` 프로젝트 root다. 현재 구현된 것은 scientific config hard validation, task identity/DAG, 순수 Born–Haber 식과 schema다. PySCF geometry, Hessian, single-point backend는 아직 구현되지 않았으며 task의 `execute()`는 반드시 실패한다. 따라서 현재 상태를 “계산 가능” 또는 “논문 재현 완료”라고 부르면 안 된다.

## AS-IS

- direct `PySCF`에는 legacy/schema-v1 electronic lane과 canonical schema-v2 direct implicit-solvent lane이 있다. V2 stage 5는 solution Hessian과 RRHO/qRRHO reaction ΔG까지 계산하지만 gas energy, conformer ensemble과 기준전극 calibration은 사용하지 않는다.
- direct의 신규 결과는 `results_v2`에 분리되지만 terminal 결과는 여전히 tag/direction latest path이고, Born–Haber cycle에 필요한 state/conformer/task DAG 저장소와 동일하지 않다.
- 외부 참고 코드는 optimization/frequency/solvation/calibration이 한 driver에 결합되어 있고, 이 프로젝트의 목표 method와 provenance gate를 그대로 만족하지 않는다.
- 이 `PySCF_Born_Haber`에는 strict config/schema, task role/DAG와 순수 조립식만 구현되어 있다. 실제 PySCF/CREST backend와 artifact store는 아직 없으므로 scientific task 실행은 의도적으로 hard-block된다.

## TO-BE

```text
ingest
  -> gas_opt[state, conformer]
       -> gas_frequency -> thermo[RRHO/qRRHO variants]
       -> gas_sp -------\
       -> solution_sp ---+-> solvation_pair
thermo + gas_sp + solvation_pair
  -> ensemble[oxidized/reduced]
target ensembles[oxidized/reduced] ---------------------------\
reference ensembles[oxidized/reduced]
  -> calibration[computed_reference_cycle] -------------------+-> cycle -> validation/report
calibration[experimental_reference, no upstream artifact] ----/
```

Task 이름은 계산 의미를 나타내며 번호형 stage를 사용하지 않는다. gas/solution single point는 같은 gas geometry와 같은 electronic signature를 사용하고 phase만 달라야 한다.

현재 task builder가 강제하는 것은 upstream **role과 개수**뿐이다. `ArtifactRef`에 case/state/conformer, geometry hash, method/phase signature가 아직 없으므로 같은 geometry/method인지 실제로 비교할 수 없다. 모든 `execute()`는 이 metadata와 checksum gate가 구현될 때까지 hard-block된다. `TASK_DEPENDENCIES`의 calibration edge는 두 mode의 보수적 합집합이고, 정확한 mode별 role은 `calibration_input_roles_by_mode`와 calibration builder 계약을 따른다.

## 지원 범위

사용자가 요청한 다음 두 method family만 template에 둔다.

- `wB97X-D3BJ/def2-SVPD` geometry/frequency + `wB97X-D3BJ/def2-TZVPD` energy
- `B3LYP/6-311++G(d,p)` geometry/frequency/energy

이름이 유사한 다른 composite method를 자동 치환하지 않는다. 특히 참고 PDF에서 언급된 `wB97X-3c`를 채택하거나 이 template에 전달하지 않는다.

## config 원칙

`profiles/*.template.json`은 실행 config가 아니다. 다음 항목은 default 없이 모두 명시해야 한다.

- case/structure provenance와 Ox/Red `charge`, `spin_2s`, `n_electrons`
- geometry/frequency/energy별 XC, basis, dispersion, grid, SCF, density fitting
- 실제 gas와 SMD/PCM 종류 및 전체 descriptor/cavity parameter
- conformer source/sampling phase/window/dedup/최소 retained 수
- T/P, RRHO 또는 qRRHO implementation, damping exponent, rotor inertia, frequency scale, numerical cutoff, qRRHO reference frequencies, standard state
- reference scale, source, equation과 computed/experimental calibration 방식
- CPU/GPU, environment reuse policy, Hessian derivative mode 및 finite-difference 선택 시 displacement(bohr)

누락/null/`__REQUIRED__`는 `ConfigError`다. `epsilon=1` continuum를 gas로 해석하는 경로도 구현하지 않는다.

## 현재 실행 가능한 명령

패키지를 설치한 뒤 또는 `PYTHONPATH=src`에서 다음 inspection 명령만 사용한다.

```bash
python -m born_haber.cli show-dag
python -m born_haber.cli validate-config path/to/completed-config.json
python -m unittest discover -s tests -v
```

`run`, `gas-opt`, `frequency` 같은 scientific execution CLI는 backend와 validation gate가 구현되기 전까지 제공하지 않는다.

## TO-BE 결과 저장 계약 — 아직 구현되지 않음

아래 layout은 목표 저장소 설계이며 현재 디렉터리 생성, attempt lifecycle, atomic artifact commit, catalog 또는 resume 기능은 구현되어 있지 않다.

```text
inputs/{cases,structures,sources}/
runs/<run_id>/{run-manifest.json,resolved-config.json,commands.jsonl,events.jsonl}
attempts/<task_type>/<task_id>/<attempt_id>/{attempt.json,stdout.log,stderr.log,work/}
artifacts/<task_type>/<artifact_id>/{result.json,checksums.json,COMPLETE,files/}
index/catalog.sqlite
reports/<validation_id>/
```

- 구현 후 `task_id`는 task type, scientific config, upstream artifact IDs의 canonical hash가 된다.
- 구현 후 `attempt_id`는 동일 task의 독립 실행을 나타낸다.
- 구현 후 `artifact_id`는 성공 result와 output checksum을 검증한 뒤에만 생성한다.
- failed/interrupted/running attempt를 resume하지 않는 정책도 아직 저장 backend에서 구현해야 한다.
- direct project의 energy/result를 이 store에 자동 import하지 않는 정책을 유지한다. 원 seed structure만 source path와 SHA-256을 가진 명시적 `ingest` input으로 허용할 예정이다.

## 코드 지도

- `src/born_haber/config.py`: 모든 과학 선택의 fail-closed validator
- `src/born_haber/dag.py`: 보수적 static task-type 순서와 mode별 calibration role 계약
- `src/born_haber/tasks/`: immutable task specification, role/cardinality validator와 미구현 execution hard-block
- `src/born_haber/energy.py`: 순수 식, 부호, standard-state와 ensemble helper
- `src/born_haber/provenance.py`: canonical hash와 atomic JSON helper
- `schemas/`: machine-readable input/result/cycle 계약
- `profiles/`: 반드시 사용자가 완성해야 하는 method template
- `tests/`: PySCF 없이 실행 가능한 순수 unit test

문서 책임은 `protocol.md`(normative 계산 정의), `decision-log.md`(이유), `validation.md`(gate/금지), `test-set.md`(데이터 provenance), `plan.md`(미구현 작업)로 분리한다.
