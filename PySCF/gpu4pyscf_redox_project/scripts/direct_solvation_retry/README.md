# Direct-solvation retry core

This package is the backend-neutral policy layer for automatic direct-solvation
retries.  It follows the Custodian/MISPR separation of responsibilities:

```text
stage result + log + artifacts
  -> typed FailureEvent(s)
  -> one budgeted CorrectionAction
  -> new immutable Attempt
  -> stage adapter executes the action
```

The package does not import PySCF and does not infer a molecule or fragment from
its formula. Composition, charge, spin, fragment definitions, method identity,
and expected electronic state are ordinary JSON metadata. Consequently, the
same records and handlers can be used for arbitrary cluster compositions.
This statement applies to the policy core. The current production adapter in
`../run_direct_solvation_pipeline.py` is composition-independent but PCM-only;
it does not currently expose SMD or gas execution.

## Minimal API

```python
from direct_solvation_retry import (
    ArtifactRecord,
    Attempt,
    CorrectionHistory,
    RetryEngine,
    RetryStateStore,
    StageEvidence,
)

attempt = Attempt(
    run_id=run_id,
    case_id=case_id,
    stage=stage_name,
    state_id=state_id,
    generation=generation,
    attempt_index=attempt_index,
    force_mode=force,
    restart_mode="pristine",
    input_artifacts=(input_artifact,),
    metadata={
        "composition": composition,
        "charge": charge,
        "spin": spin,
        "method_signature": method_signature,
    },
)

evidence = StageEvidence.from_files(
    result_json,
    log_path=log_path,
    runtime={"termination_reason": scheduler_reason},
    metadata={
        "safe_checkpoint_path": safe_checkpoint,
        "electronic_state_criteria": state_criteria,
    },
    capabilities={
        "scf_converged_geometry_trajectory": True,
        "available_prerequisites": ["verified_checkpoint_or_pristine_input"],
    },
    trajectory_summary=recent_progress,
)

decision = RetryEngine().evaluate(evidence, attempt, CorrectionHistory())
if decision.status == "retry":
    # Translate exactly one action_type/parameters record into supported stage
    # options, run a new attempt, and append its CorrectionRecord.
    dispatch(decision.action)
```

An adapter must not execute an action whose prerequisites are unavailable.
`RetryEngine` checks each prerequisite against a truthy key in
`evidence.capabilities` or the `available_prerequisites` collection and skips
unexecutable recipes.

## FORCE and immutable state

`RetryStateStore` keeps this append-only layout:

```text
retry-state/
  generations/generation-000/
    generation.json
    attempts/attempt-000/
      attempt.json
      completion.json
    corrections/correction-000.json
```

The expected call is:

```python
selection = store.select(
    force_mode=force,
    run_id=unique_runner_invocation_id,
    case_id=case_id,
    stage=stage,
    state_id=state_id,
    pristine_inputs=pristine_artifacts,
    metadata=physical_identity_metadata,
    current_result_valid=canonical_result_is_current_and_intact,
    continue_budget_lineage=correction_requires_pristine_restart,
)
attempt = store.create_attempt(
    selection,
    correction=decision.action if decision.status == "retry" else None,
    input_artifacts=retry_input_artifacts,
)
```

- The first `FORCE=1` call for a unique `run_id` creates a new generation from
  pristine input. Corrections in that same runner invocation retain the run ID
  and stay in the generation. A later explicit forced invocation needs a new
  run ID and creates another pristine generation.
- `FORCE=0` preserves the matching failed/interrupted lineage. The production
  runner replays an unfinished correction child from its durable action plan;
  after a terminal attempt it advances only through a handler-selected,
  budgeted correction. It does not grant a free checkpoint continuation on
  every invocation.
- A current successful result is skipped independently of numerical recovery
  adapter revision. A Stage-4 completion that is terminal under the *same*
  recovery policy remains a no-op. If an older Stage-4 terminal completion has
  a different or missing `recovery_policy_identity`, `FORCE=0` may open one
  pristine policy-migration generation so newly implemented recovery actions
  can run. That generation uses `continue_budget_lineage=True`; it inherits the
  cumulative correction history and does not reset exhausted budgets. Its
  completion records the new identity, preventing another free migration under
  the same policy.
- If an authenticated canonical success coexists with an older failed retry
  lineage, the runner binds that result to a new immutable success completion
  without launching another QC subprocess. This prevents a collector from
  treating the stale failure as the latest state.
- Frequency recovery has an additional durable session. Under `FORCE=0`, a
  legacy displacement-only session that already exhausted its effective tree
  budget (normally 3/3) may migrate once to the v2 exact-Hessian phase, but only
  when its terminal diagnostic, seed, parent and complete Stage 1/2/4/5 chain
  still match their hashes and semantic links. A charged `running` exact plan
  resumes without consuming another correction; an authenticated active pointer
  written just before a coordinator crash can reconcile the session to success.
  A terminal exact failure is not relaunched.
- Every generation stores a signature over sorted pristine artifact
  declarations and physical identity metadata. A changed path/SHA/method/state
  identity creates a linked pristine generation rather than reusing stale work.
- `current_result_valid=False` creates a pristine recovery generation only when
  the latest attempt had succeeded. It does not suppress a normal checkpoint
  retry after an expected failed/interrupted result.
- A correction-selected pristine restart sets
  `continue_budget_lineage=True`. If its pristine input identity is unchanged,
  the new generation keeps the prior `budget_lineage_id`, and
  `store.correction_history(selection.generation)` includes corrections from
  every linked generation. This bounds repeated rebuild/restart cycles. A new
  explicit `FORCE=1` invocation or changed input identity starts fresh budgets.
- Reapplying the same deterministic action to a different attempt creates a
  distinct correction record and consumes another application. Only the same
  `(source_attempt_id, action_id)` pair is idempotent.
- Attempt, completion, correction, and generation JSON files are never updated
  in place.

`metadata` passed to `select` is identity-bearing. Do not include timestamps,
process IDs, GPU utilization, or other volatile runtime values there; put those
in `StageEvidence.runtime` instead.

## Handler coverage

| Handler | Failure scope | First correction |
|---|---|---|
| `InputAndProvenanceHandler` | stale/mismatched input, method, state, upstream hash | rebuild trusted input manifest |
| `ArtifactCorruptionHandler` | missing, truncated, unreadable, wrong SHA | quarantine and regenerate from verified parent |
| `OOMHandler` | accelerator/host out of memory | exclusive accelerator reschedule |
| `WalltimePreemptionHandler` | scheduler limit or preemption | verified-checkpoint resume |
| `PCMBackendHandler` | cavity, response, solvent gradient/runtime failure | rebuild geometry-dependent PCM state |
| `HessianCapabilityHandler` | unsupported or invalid Stage-5 Hessian implementation | choose a profile-compatible backend, otherwise block; current adapter blocks both recipes |
| `CoordinateSystemHandler` | internal-coordinate/linear-angle transform failure | rebuild internal coordinates |
| `SCFConvergenceHandler` | required SCF did not converge | ordered SCF recipe with target-Hamiltonian cleanup |
| `ElectronicStateHandler` | explicit state/root/localization gate failed | stability/state-following/configured guesses |
| `GeometryStagnationHandler` | stalled/oscillating trajectory | safe frame with reduced trust; generic Hessian rebuild remains declarative |
| `GeometryMaxStepsHandler` | optimizer step budget exhausted | continue from safe SCF-converged frame |
| `FrequencyFlatteningHandler` | non-positive projected vibrational mode | both `+/-0.10 Å` displacement signs first, then one separately budgeted exact-initial-Hessian escalation after tree exhaustion |

Handlers return recipes; they do not claim that a backend supports them. A
PySCF/GPU4PySCF/geomeTRIC adapter must advertise capability and implement the
translation. In particular:

- level shifting/damping is acceptable only if a zero-shift, target-Hamiltonian
  cleanup SCF converges;
- SCF iteration, stabilization, and fresh-density actions are separate
  capabilities. An adapter must advertise only the control it implements;
  mapping several actions to one identical command is forbidden because it
  would waste retry budget on deterministic duplicate attempts;
- a converged SCF is not automatically the intended electronic root;
- a lower-level preoptimization/density is a seed and is never accepted as the
  target result;
- imaginary modes cannot be dropped or replaced by their absolute values;
- a profile that forbids a full numerical Hessian must not be weakened by a
  retry action;
- OOM and preemption actions may alter resources, not chemistry.
- If either interrupts an active Stage-4 SCF correction, the adapter carries
  forward its density/projection/Newton options and cleanup environment while
  rebinding only the newest authenticated geometry checkpoint.

For the current `../run_direct_solvation_pipeline.py` adapter, implemented
translations are input/provenance rebinding, artifact quarantine/regeneration,
exclusive-GPU rescheduling, checkpoint resume after preemption, process-level
PCM reinitialization, a bounded non-Stage-4 extended-SCF profile, safe geometry
continuation/reduced trust/Cartesian coordinates, and coordinator-managed `+/-`
mode-displacement recovery. The coordinator also implements the narrowly scoped
frequency-recovery v2 bridge that injects one authenticated, same-method fresh
initial Hessian into Stage 1 or Stage 4 after the displacement ledger is
exhausted.

Stage 4 has a separate SCF recovery ladder. Every individual process first
runs the canonical production SCF ladder: ordinary DIIS, mild then strong
damping/level shifting when necessary, gradual de-shifting, and mandatory
zero-shift/zero-damping cleanup. Only if that complete ladder fails does the
outer retry engine dispatch one physically distinct strategy per immutable
attempt, by default in this order:

1. fresh atomic density (`atom`);
2. fresh Hückel density (`huckel`);
3. same-XC/same-PCM phase-matched cheaper-basis density projected to the
   production basis;
4. one Newton/CIAH density seed.

Policy `stage4-scf-recovery-v3` reads the structured SCF context and applies the
selected action only to `geometry` for a geometry-evaluation failure or
`final_sp` for a final-single-point failure. A legacy/unstructured failure that
does not prove its subphase is routed to `both`. The default projected paths are
`def2-SVP -> def2-SVPD` for geometry and `def2-TZVP -> def2-TZVPD` for the final
single point.

The projected density is accepted only after atom/geometry/charge/spin,
Hermiticity, and electron-count checks. Its cheaper-basis energy is diagnostic
only. Newton/CIAH is also a seed, not an accepted energy. Every gradient and the
final Stage-4 energy still require an ordinary production-basis DIIS calculation
with zero shift and zero damping. These actions improve numerical convergence;
they do not prove stability or electronic-root/localization identity.

`vsap` remains an explicit opt-in only when the installed GPU4PySCF UKS
runtime exposes a working VSAP alias. It is not a default because affected
upstream builds expose an inconsistent open-shell alias. Plain CPU-PySCF
`sap` is never selected by the GPU recovery policy.

Newton/CIAH is the enabled final bounded remedy and is still followed by
ordinary production DIIS cleanup. GPU4PySCF provides concrete molecular
SCF/DFT Newton overrides, but the exact density-fitting + UKS + IEF-PCM
combination still requires a representative GPU integration smoke test.

The following recipes remain deliberately blocked because no faithful stage API
is exposed: walltime extension, memory batching, PCM-parameter tightening,
alternate or transient Hessian backend selection, SCF stability/MOM/state
following, cheap-functional preoptimization, and the generic geometry-
stagnation `rebuild_initial_hessian` action. A handler class being registered
therefore does not mean every recipe in that class is executable. The implemented
frequency bridge is not a general `_action_plan` translation and does not make
those blocked recipes available.

Frequency recovery is special orchestration rather than a direct `_action_plan`
translation. Each round selects the most-negative non-positive mode, runs both
displacement signs when budget permits, and repeats Stage 5. Its tree budget is
the minimum of the remaining handler, action and global correction budgets and
a hard cap of three rounds. A one-sign success remains explicitly
`partial_sign_success` and `minimum_not_guaranteed`.

If no candidate succeeds and the effective tree budget is fully consumed, the
v2 coordinator may use one separately bounded exact-Hessian correction. Its
effective limit is the minimum of `--frequency-exact-hessian-max` (default 1),
the exact-action limit, and the remaining handler/global limits. It selects an
authenticated target/Stage-4 endpoint before a reference/Stage-1 endpoint so
that a validated common reference is preserved. Only within the same state does
it rank by closest-to-zero worst nonpositive frequency, lower center electronic
energy, and endpoint ID; absolute energies are never compared across charge
states. From the selected endpoint's most-negative mode it uses the
deterministic `plus` `0.10 Å` seed; normal-mode sign is arbitrary, so this is not
a physical direction preference. The session/plan records the progress
priority, within-state rank, seed orientation, and arbitrary-sign rationale.

At the affected Stage 1/4, the production SCF must first reach its mandatory
unshifted solution. The stage then computes and validates a fresh Cartesian
Hessian with the same optimization XC/basis/PCM/D3 backend policy, stores an
immutable text artifact, and passes it through PySCF's `hessian=True` geomeTRIC
transport. The result is rejected unless the Hessian factory/kernel usage proves
that geomeTRIC consumed it. The current Hessian capability policy is
`bench_mf_hessian_internal_component_fd_v3`: it requires the Hessian owner to be
the authenticated SCF object, pins and verifies `conv_tol_cpscf=1e-8`,
Hessian `max_cycle=100`, and Hessian `level_shift=0`, and records the observed
runtime controls. Stage 5 subsequently computes its own same-phase Hessian and
must pass the strictly-positive frequency and finite-Gibbs gates.
Reference-state recovery runs Stage 1/2/4/5; target-state recovery runs Stage
4/5 while reusing authenticated Stage 1/2.

Reference and target minima can fail sequentially. If a reference-recovery
branch proves positive `reference_q` frequencies but Stage 5 then rejects the
target, Stage 5 writes a content-addressed `success_reference_state_only`
artifact rather than a whole-stage success. It binds the Stage 1/2/4/5 failure
chain, reference state JSON/NPZ, target diagnostic, and the exact reference
profile path, SHA, and signature used for scoring. Both root signs are completed;
full and reference-only candidates are compared by the same reference Gibbs
score. A lower reference-only candidate is published to every supported
direction as `new_common_reference_pending_direction_recompute`. The next
`FORCE=0` keeps selected Stage 1/2 and starts a fresh target Stage 4/5 session
with its own displacement-three plus exact-one budget. Durable in-flight sign
plans and pending-publication reconciliation prevent recharging or overwriting
completed branch stages after a coordinator crash; a new `FORCE=1` supersedes
the pending lineage.

A whole-Stage-5 reference recovery uses the same job-wide transaction boundary:
the intent contains the source direction's authenticated full 1/2/4/5 pointer
and every peer direction's selected 1/2 plus canonical 4/5 pending pointer before
the source pointer is exposed. Job-entry reconciliation completes the exact
payload set after a partial write, preventing mixed common references.

Each initial-Hessian path includes a SHA-256-derived 16-character token for the
calculation-attempt identity in addition to geometry and method identity. The
artifact is immutable: a differing pre-existing payload is not replaced. Before
the Hessian backend is called, the seed coordinates are frozen. Before the
optimizer's first gradient is allowed, its geometry SHA must equal that seed,
the maximum absolute Cartesian difference must be `<=1e-8 Å`, and its
production-SCF energy must reproduce the Hessian root within `1e-7 Eh`. The SHA
and coordinate gates jointly detect backend mutation or a different optimizer
start; any mismatch fails closed with root-consistency provenance.

An exact request remains bound to its original authenticated frequency
diagnostic/seed/parent triple and is never combined with a geometry checkpoint.
Optional SCF, OOM, or preemption retries replay that seed from pristine inputs.
A geometry correction that requires a checkpoint fails closed and needs a new
authenticated seed/Hessian branch rather than applying the old Hessian at new
coordinates.

This is CalcFC-like in purpose, not Gaussian optimizer identity. It is also
distinct from `HessianCapabilityHandler`: that handler concerns a failed or
unsupported Stage-5 Hessian backend and its alternate/transient backend actions
remain blocked. The optimizer bridge reuses the current allowed backend and
cannot bypass a capability failure. A success records the endpoint, durable
plan, immutable Hessian proof and Stage 1/2/4/5 hashes. `minimum_validated=true`
means only a harmonic local minimum for the selected state and geometry, never
a global conformer/basin/root claim.

## Evidence fields

The handlers understand the current stage failure forms, including
`error.scf_context`, `error.scf_attempts`,
`error.imaginary_frequency.displaced_seed_xyz`, stage-5 diagnostic JSON/NPZ
paths, `geometry_optimization`, and path/SHA artifact pairs. Additional generic
fields are:

- `trajectory_summary.classification`: `progressing`, `stalled`,
  `oscillating`, or `mixed_or_insufficient`;
- `runtime.termination_reason` and `runtime.scheduler_state`;
- `metadata.safe_checkpoint_path`, `metadata.electronic_state_criteria`, and
  `metadata.minimum_state_overlap`;
- `capabilities.compatible_hessian_backends`,
  `capabilities.optimizer_initial_hessian_capability`, and prerequisite keys used by the
  selected actions.

The ordinary StageExecutor deliberately does not advertise general
`optimizer_initial_hessian_capability`. The coordinator opens the exact bridge
only after validating the v2 frequency session and its independent budget; this
prevents an unrelated stagnation or Hessian-capability event from invoking it.

The registry reports all matching events for collection and diagnostics, but
the engine addresses only the highest-priority event and emits at most one
correction per attempt. Per-action, per-handler, repeated-failure, and global
budgets prevent an unbounded retry loop.
