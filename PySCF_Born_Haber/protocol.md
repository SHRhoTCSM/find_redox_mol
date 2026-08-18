# Born–Haber 계산 protocol

## AS-IS

현재 scaffold는 전자구조 계산을 수행하지 않는다. config, DAG와 아래 조립식만 구현되어 있으며 Hessian, RRHO/qRRHO, ensemble 또는 electrode calibration 값을 생성하지 않는다.

## TO-BE normative protocol

### 상태와 phase

환원은 `Ox + n e- -> Red`이며 다음 부호를 쓴다.

\[
\Delta G_{red}=G_{Red,ens}-G_{Ox,ens}
\]

`phase.kind=gas`는 solvent object가 전혀 없는 Hamiltonian이다. `phase.kind=smd|pcm`은 전체 solvent parameter가 signature에 포함된다. `epsilon=1` SMD/PCM은 gas가 아니다.

### conformer별 cycle

동일 gas-optimized geometry `R_i`에서 다음을 계산한다.

\[
\Delta G_{solv,i}=E_{high}^{solution}(R_i)-E_{high}^{gas}(R_i)
\]

\[
\delta G_{thermal,i}=G_{low}^{gas}(R_i,T,p)-E_{low}^{gas}(R_i)
\]

\[
G_i^{solution}=E_{high}^{gas}(R_i)+\delta G_{thermal,i}+\Delta G_{solv,i}+\Delta G_i^{standard-state}
\]

\[
G_{ens}=-RT\ln\sum_i g_i\exp[-G_i/(RT)]
\]

각 항은 artifact ID, 단위와 coefficient를 가진다. solution SP를 사용하면서 `Delta G_solv`를 다시 더하는 등의 double counting을 금지한다.

### method

method는 geometry, frequency와 high-level energy에 각각 명시한다. scaffold는 wB97X-D3BJ SVPD/TZVPD 및 B3LYP/6-311++G(d,p) template만 제공하지만 grid/SCF/density fitting/auxbasis/dispersion resolution을 추론하지 않는다. resolved backend의 `mf.xc`, `mf.nlc`, `mf.disp`, dispersion contribution과 derivative 포함 여부를 result에 기록해야 한다.

참고 PDF의 `wB97X-3c`는 본 protocol의 채택 method가 아니다.

### frequency와 thermochemistry

`gas_frequency`는 raw Hessian, signed frequencies, eigenvectors/modes, masses와 계산 quality만 저장한다. `thermo`가 해당 artifact를 소비해 RRHO 또는 qRRHO를 조립한다.

implementation, T/P, frequency scale, imaginary/numerical cutoff, qRRHO damping exponent, rotor inertia(`kg m^2`)와 reference frequency를 config에 반드시 명시한다. 50/100/150 cm-1을 돌릴지 여부도 사용자가 reference-frequency list로 결정한다. finite-difference Hessian을 고르면 displacement를 bohr로 명시한다. imaginary mode는 qRRHO로 숨기지 않고 minimum gate에서 먼저 처리한다.

### conformer ensemble

Ox와 Red의 conformer set은 독립적으로 생성·검증한다. sampling phase, energy window, dedup RMSD, degeneracy와 제외 이유를 저장한다. 전자에너지 최저 한 구조만 고르고 ensemble이라고 부르지 않는다.

### calibration

두 방식만 허용한다.

1. `computed_reference_cycle`: reference couple을 같은 cycle로 계산하고 experimental reference potential과 조립
2. `experimental_reference`: 출처·조건·정의가 있는 명시적 offset artifact 사용

`computed_reference_cycle` calibration task는 정확히 `reference_oxidized_ensemble`와 `reference_reduced_ensemble` 한 개씩을 입력으로 요구한다. `experimental_reference` calibration task는 upstream artifact를 받지 않는다. target `cycle`은 정확히 target `oxidized_ensemble`, target `reduced_ensemble`, `calibration` 한 개씩을 소비한다. static DAG의 calibration→ensemble 선행 관계는 두 mode의 보수적 합집합이며 이 mode별 role 계약을 대체하지 않는다.

computed reference의 상대 reduction 식은 다음이다.

\[
E_t=E_{ref,exp}-\frac{\Delta G_{red,t}}{n_t}+\frac{\Delta G_{red,ref}}{n_r}
\]

분자 event당 eV를 사용하므로 electron 수로 나눈 수치는 V다. 전역 `4.44 V`, proton energy 또는 출처 없는 shift는 사용하지 않는다.

### hard failure

SCF/optimization/stability/frequency/fragment integrity, gas–solution pair signature, output checksum 중 하나라도 실패하면 downstream ensemble이나 potential을 생성하지 않는다.

현재 scaffold는 role과 cardinality만 build 시점에 검사한다. `ArtifactRef`가 계산 metadata를 담지 않으므로 gas/solution 동일 geometry, method/phase compatibility, ensemble triplet 대응, calibration/reference 조건은 아직 검사할 수 없다. 이 조건을 통과했다고 가정해서는 안 되며, metadata schema와 validator가 구현될 때까지 모든 scientific `execute()`가 실패하는 것이 현재 normative 동작이다.

## Executable pure-EC lane (2026-08-18)

`run_liec_n_pcm.sh`는 Ox=Li+(EC)n(+1, singlet), Red=Li(EC)n(0, doublet)에 대해 gas SVPD optimization/frequency와 동일 gas geometry의 TZVPD gas/IEF-PCM(ε=33.6) SP를 실행한다. 모든 geometry gradient 직전에 SCF를 검사하고, 미수렴 시 같은 geometry에서 stabilized retry와 unshifted cleanup을 마친 뒤에만 gradient를 허용한다.

Li 기준식은 `E(vs Li/Li+)=-ΔGred/n-1.4 V`다. 최종 환원종의 Löwdin spin population, alpha SOMO cube, spin-density cube와 radical-fragment 판정은 같은 high-level PCM UKS density에서 생성한다.
