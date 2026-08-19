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
| `HessianCapabilityHandler` | unsupported or invalid Hessian implementation | choose a profile-compatible backend, otherwise block |
| `CoordinateSystemHandler` | internal-coordinate/linear-angle transform failure | rebuild internal coordinates |
| `SCFConvergenceHandler` | required SCF did not converge | ordered SCF recipe with target-Hamiltonian cleanup |
| `ElectronicStateHandler` | explicit state/root/localization gate failed | stability/state-following/configured guesses |
| `GeometryStagnationHandler` | stalled/oscillating trajectory | safe frame with reduced trust |
| `GeometryMaxStepsHandler` | optimizer step budget exhausted | continue from safe SCF-converged frame |
| `FrequencyFlatteningHandler` | non-positive projected vibrational mode | exact-Hessian continuation or both displacement signs |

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

For the current `../run_direct_solvation_pipeline.py` adapter, implemented
translations are input/provenance rebinding, artifact quarantine/regeneration,
exclusive-GPU rescheduling, checkpoint resume after preemption, process-level
PCM reinitialization, one extended-SCF profile, configured Stage-4 initial
guesses, safe geometry continuation/reduced trust/Cartesian coordinates, and
coordinator-managed `+/-` mode-displacement recovery. The following recipes
remain deliberately blocked because no faithful stage API is exposed:
walltime extension, memory batching, PCM-parameter tightening, alternate or
transient Hessian backend selection, exact-Hessian/`calc_fc` optimizer restart,
SCF stability/MOM/state following, fresh-density or alternate SCF solvers,
lower-level preoptimization, and initial-Hessian rebuild. A handler class being
registered therefore does not mean every recipe in that class is executable.

Frequency recovery is special orchestration rather than a direct `_action_plan`
translation. Each round selects the most-negative non-positive mode, runs both
displacement signs when budget permits, and repeats Stage 5. Its tree budget is
the minimum of the remaining handler, action and global correction budgets and
a hard cap of three rounds. A one-sign success remains explicitly
`partial_sign_success` and `minimum_not_guaranteed`.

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

The registry reports all matching events for collection and diagnostics, but
the engine addresses only the highest-priority event and emits at most one
correction per attempt. Per-action, per-handler, repeated-failure, and global
budgets prevent an unbounded retry loop.
