from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from direct_solvation_retry import (
    ArtifactRecord,
    Attempt,
    AttemptCompletion,
    CorrectionAction,
    CorrectionHistory,
    CorrectionRecord,
    FailureEvent,
    RetryEngine,
    RetryPolicy,
    RetryStateStore,
    StageEvidence,
    declared_artifacts,
    default_registry,
    file_sha256,
    inspect_artifact,
)


HANDLER_NAMES = {
    "InputAndProvenanceHandler",
    "SCFConvergenceHandler",
    "ElectronicStateHandler",
    "GeometryMaxStepsHandler",
    "GeometryStagnationHandler",
    "CoordinateSystemHandler",
    "HessianCapabilityHandler",
    "FrequencyFlatteningHandler",
    "PCMBackendHandler",
    "OOMHandler",
    "WalltimePreemptionHandler",
    "ArtifactCorruptionHandler",
}


def _attempt(**overrides) -> Attempt:
    values = {
        "run_id": "run-001",
        "case_id": "mixed-solvent-cluster-17",
        "stage": "stage4_adiabatic_relaxation",
        "state_id": "target_charge_minus_one",
        "generation": 0,
        "attempt_index": 0,
        "force_mode": 0,
        "restart_mode": "pristine",
        "metadata": {
            "composition": {"component_A": 2, "component_B": 3, "cation_X": 1},
            "charge": 0,
            "spin": 1,
        },
    }
    values.update(overrides)
    return Attempt(**values)


def _failed(error_type: str, message: str, **extra):
    result = {
        "stage": "stage4_adiabatic_relaxation",
        "status": "failed",
        "error": {"type": error_type, "message": message},
    }
    result.update(extra)
    return result


def test_models_are_deeply_immutable_and_round_trip() -> None:
    attempt = _attempt()
    with pytest.raises(dataclasses.FrozenInstanceError):
        attempt.stage = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        attempt.metadata["charge"] = 7  # type: ignore[index]
    with pytest.raises(TypeError):
        attempt.metadata["composition"]["component_A"] = 99  # type: ignore[index]

    restored = Attempt.from_dict(attempt.to_dict())
    assert restored == attempt
    assert restored.attempt_id == attempt.attempt_id
    assert restored.metadata["composition"]["component_B"] == 3

    with pytest.raises(TypeError, match="input_artifacts"):
        _attempt(input_artifacts=({"role": "mutable-dict"},))
    with pytest.raises(TypeError, match="result_artifacts"):
        AttemptCompletion(
            attempt_id=attempt.attempt_id,
            status="failed",
            result_artifacts=({"role": "mutable-dict"},),
        )


def test_artifact_integrity_and_existing_path_sha_schemas(tmp_path: Path) -> None:
    xyz = tmp_path / "cluster.xyz"
    xyz.write_text("1\nexample\nH 0 0 0\n", encoding="utf-8")
    digest = file_sha256(xyz)
    result = {
        "input_xyz_path": str(xyz),
        "input_xyz_sha256": digest,
        "frequency": {
            "diagnostic_array_artifact": {
                "path": str(xyz),
                "sha256": digest,
            }
        },
    }
    records = declared_artifacts(result)
    assert {record.role for record in records} == {
        "frequency.diagnostic_array_artifact.path",
        "input_xyz_path",
    }
    assert all(not inspect_artifact(record) for record in records)

    xyz.write_text("1\nchanged\nH 0 0 0\n", encoding="utf-8")
    issues = inspect_artifact(records[0])
    assert issues[0].code == "sha256_mismatch"

    malformed = declared_artifacts(
        {"input_xyz_path": str(xyz), "input_xyz_sha256": "not-a-digest"}
    )[0]
    assert inspect_artifact(malformed)[0].code == "invalid_sha256_declaration"
    malformed_type = declared_artifacts(
        {"input_xyz_path": str(xyz), "input_xyz_sha256": 12345}
    )[0]
    assert inspect_artifact(malformed_type)[0].code == "invalid_sha256_declaration"


def test_stage_evidence_from_files_reports_corrupt_json(tmp_path: Path) -> None:
    result_path = tmp_path / "result.json"
    result_path.write_text('{"status":', encoding="utf-8")
    evidence = StageEvidence.from_files(
        result_path, capabilities={"verified_parent_artifact": True}
    )
    decision = RetryEngine().evaluate(evidence, _attempt(), CorrectionHistory())
    assert decision.status == "retry"
    assert decision.events[0].handler == "ArtifactCorruptionHandler"
    assert decision.action.action_type == "quarantine_and_regenerate_artifacts"


def test_default_registry_has_every_requested_handler_once() -> None:
    handlers = default_registry().handlers
    assert {handler.name for handler in handlers} == HANDLER_NAMES
    assert len(handlers) == len(HANDLER_NAMES)
    assert [handler.priority for handler in handlers] == sorted(
        (handler.priority for handler in handlers), reverse=True
    )


@pytest.mark.parametrize(
    ("result", "kwargs", "handler", "action"),
    [
        (
            {"stage": "wrong_stage", "status": "failed", "error": {}},
            {"capabilities": {"trusted_pristine_input": True}},
            "InputAndProvenanceHandler",
            "rebuild_input_and_provenance_manifest",
        ),
        (
            _failed(
                "SCFConvergenceError",
                "SCF did not converge after robust retry",
                error_extra=True,
            ),
            {
                "capabilities": {"backend_fresh_density_guess": True},
                "metadata": {"scf_recovery_fresh_guesses": ["atom", "huckel"]},
            },
            "SCFConvergenceHandler",
            "restart_with_fresh_density_guess",
        ),
        (
            {
                "stage": "stage4_adiabatic_relaxation",
                "status": "failed",
                "error": {"type": "ElectronicStateError", "message": "wrong electronic root"},
                "electronic_state_validation": {"status": "failed", "passed": False},
            },
            {"capabilities": {"backend_stability_analysis": True}},
            "ElectronicStateHandler",
            "stability_analysis_and_restart",
        ),
        (
            _failed("RuntimeError", "Geometry optimization did not converge: maxsteps"),
            {
                "trajectory_summary": {"classification": "progressing"},
                "capabilities": {"scf_converged_geometry_trajectory": True},
            },
            "GeometryMaxStepsHandler",
            "continue_from_safe_geometry_checkpoint",
        ),
        (
            _failed("RuntimeError", "Geometry optimization did not converge"),
            {
                "trajectory_summary": {"classification": "stalled"},
                "capabilities": {"scf_converged_geometry_trajectory": True},
            },
            "GeometryStagnationHandler",
            "reduce_optimizer_trust_radius",
        ),
        (
            _failed("OptimizerError", "Failed to build internal coordinates for a linear bend"),
            {"capabilities": {"verified_geometry_checkpoint": True}},
            "CoordinateSystemHandler",
            "rebuild_internal_coordinates",
        ),
        (
            _failed("RuntimeError", "Unsupported solvent Hessian backend"),
            {"capabilities": {"compatible_hessian_backends": ["native_pcm_hessian"]}},
            "HessianCapabilityHandler",
            "select_profile_compatible_hessian_backend",
        ),
        (
            _failed("PCMError", "PCM solver failed while constructing surface charge"),
            {},
            "PCMBackendHandler",
            "reinitialize_pcm_backend",
        ),
        (
            _failed("RuntimeError", "worker stopped"),
            {
                "log_text": "cupy.cuda.memory.OutOfMemoryError: out of memory",
                "capabilities": {
                    "scheduler_resource_control": True,
                    "verified_checkpoint_or_pristine_input": True,
                },
            },
            "OOMHandler",
            "reschedule_exclusive_accelerator",
        ),
        (
            {"stage": "stage4_adiabatic_relaxation", "status": "running"},
            {
                "runtime": {"termination_reason": "scheduler TIME LIMIT reached"},
                "capabilities": {"verified_checkpoint_or_pristine_input": True},
            },
            "WalltimePreemptionHandler",
            "resume_after_preemption",
        ),
    ],
)
def test_handlers_classify_structured_evidence_and_emit_declarative_actions(
    result, kwargs, handler, action
) -> None:
    # Correct the helper-only field without coupling the production handler to
    # this test fixture shorthand.
    if "error_extra" in result:
        result.pop("error_extra")
        result["error"]["scf_context"] = {"geometry_evaluation": 7, "attempts": []}
    evidence = StageEvidence.from_result(result, discover_artifacts=False, **kwargs)
    decision = RetryEngine().evaluate(evidence, _attempt(), CorrectionHistory())
    assert decision.status == "retry"
    assert decision.events[0].handler == handler
    assert decision.action.handler == handler
    assert decision.action.action_type == action
    assert decision.action.reason
    assert isinstance(decision.action.parameters.to_dict(), dict)


def test_frequency_handler_runs_displacements_before_exact_hessian() -> None:
    result = _failed("ImaginaryFrequencyError", "target failed the non-positive-frequency hard gate")
    result["stage"] = "stage5_thermochemistry"
    result["error"]["imaginary_frequency"] = {
        "state_label": "target_state",
        "classification": "one_significant_imaginary_mode",
        "nonpositive_frequencies_cm1": [-68.9],
        "diagnostic_npz_path": "/scratch/frequency.npz",
        "displaced_seed_xyz": [
            {
                "mode_index_zero_based": 0,
                "plus_xyz_path": "/scratch/mode.plus.xyz",
                "minus_xyz_path": "/scratch/mode.minus.xyz",
            }
        ],
    }
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={
            "optimizer_initial_hessian_capability": True,
            "verified_frequency_diagnostic": True,
            "mode_displacement_seeds": True,
        },
    )
    attempt = _attempt(stage="stage5_thermochemistry")
    decision = RetryEngine().evaluate(evidence, attempt)
    assert decision.events[0].handler == "FrequencyFlatteningHandler"
    assert decision.action.action_type == "frequency_flatten_from_mode_displacements"
    assert decision.action.parameters["affected_state"] == "target_state"
    assert decision.action.parameters["positive_frequency_gate_required"] is True

    exhausted_evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        metadata={"frequency_displacement_budget_exhausted": True},
        capabilities={
            "optimizer_initial_hessian_capability": True,
            "verified_frequency_diagnostic": True,
            "mode_displacement_seeds": True,
        },
    )
    history = CorrectionHistory(
        tuple(
            CorrectionRecord(
                source_attempt_id=attempt.attempt_id,
                failure=decision.events[0],
                action=decision.action,
                outcome="applied",
            )
            for _ in range(3)
        )
    )
    exact = RetryEngine().evaluate(exhausted_evidence, attempt, history)
    assert exact.status == "retry"
    assert exact.action.action_type == "frequency_flatten_with_exact_hessian"
    assert exact.action.parameters["fresh_same_method_hessian_required"] is True


def test_frequency_handler_falls_back_to_both_displacement_signs() -> None:
    result = _failed("ImaginaryFrequencyError", "imaginary frequency")
    result["stage"] = "stage5_thermochemistry"
    result["error"]["imaginary_frequency"] = {
        "state_label": "reference_state",
        "nonpositive_frequencies_cm1": [-12.0],
        "displaced_seed_xyz": [
            {"plus_xyz_path": "plus.xyz", "minus_xyz_path": "minus.xyz"}
        ],
    }
    decision = RetryEngine().evaluate(
        StageEvidence.from_result(
            result,
            discover_artifacts=False,
            capabilities={"mode_displacement_seeds": True},
        ),
        _attempt(stage="stage5_thermochemistry", state_id="reference_state"),
    )
    assert decision.action.action_type == "frequency_flatten_from_mode_displacements"
    assert decision.action.parameters["sign_policy"] == "optimize_plus_and_minus"
    assert decision.action.parameters["absolute_value_or_mode_drop_forbidden"] is True


def test_unsupported_hessian_is_blocked_instead_of_silently_changing_method() -> None:
    result = _failed("RuntimeError", "Unsupported solvent Hessian backend")
    result["stage"] = "stage5_thermochemistry"
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"compatible_hessian_backends": []},
    )
    decision = RetryEngine().evaluate(evidence, _attempt(stage="stage5_thermochemistry"))
    assert decision.status == "blocked"
    assert decision.events[0].handler == "HessianCapabilityHandler"


def test_engine_skips_actions_with_unavailable_prerequisites() -> None:
    result = {
        "stage": "stage4_adiabatic_relaxation",
        "status": "failed",
        "error": {"type": "ElectronicStateError", "message": "wrong electronic root"},
        "electronic_state_validation": {"passed": False},
    }
    unavailable = RetryEngine().evaluate(
        StageEvidence.from_result(result, discover_artifacts=False), _attempt()
    )
    assert unavailable.status == "blocked"
    assert "missing prerequisites" in unavailable.reason
    assert "backend_stability_analysis" in unavailable.reason

    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={
            "available_prerequisites": ["configured_electronic_guess_registry"]
        },
    )
    selected = RetryEngine().evaluate(evidence, _attempt())
    assert selected.status == "retry"
    assert selected.action.action_type == "alternate_configured_electronic_guess"


def test_electronic_guess_actions_follow_the_configured_registry_history() -> None:
    result = {
        "stage": "stage4_adiabatic_relaxation",
        "status": "failed",
        "error": {"type": "ElectronicStateError", "message": "wrong electronic root"},
        "electronic_state_validation": {"passed": False},
    }
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        metadata={
            "electronic_state_criteria": {
                "electronic_guesses": ["minao", "atom", "huckel"]
            }
        },
        capabilities={"configured_electronic_guess_registry": True},
    )
    engine = RetryEngine()
    history = CorrectionHistory()
    for expected_index in range(3):
        decision = engine.evaluate(evidence, _attempt(attempt_index=expected_index), history)
        assert decision.status == "retry"
        assert decision.action.action_type == "alternate_configured_electronic_guess"
        assert decision.action.parameters["guess_index"] == expected_index
        history = history.append(
            CorrectionRecord(
                source_attempt_id=f"attempt-{expected_index}",
                failure=decision.events[0],
                action=decision.action,
                outcome="applied",
            )
        )


def test_primary_handler_wins_over_historical_log_noise() -> None:
    evidence = StageEvidence.from_result(
        _failed("RuntimeError", "CUDA error: out of memory"),
        discover_artifacts=False,
        log_text="Earlier: SCF did not converge\nGeometry optimization did not converge",
        capabilities={
            "scheduler_resource_control": True,
            "verified_checkpoint_or_pristine_input": True,
        },
    )
    decision = RetryEngine().evaluate(evidence, _attempt())
    assert decision.events[0].handler == "OOMHandler"
    assert decision.action.action_type == "reschedule_exclusive_accelerator"


def test_orphaned_running_marker_uses_log_as_fallback_evidence() -> None:
    evidence = StageEvidence.from_result(
        {"stage": "stage4_adiabatic_relaxation", "status": "running"},
        discover_artifacts=False,
        log_text="SCF did not converge after the final cleanup attempt",
        capabilities={"backend_fresh_density_guess": True},
        metadata={"scf_recovery_fresh_guesses": ["atom", "huckel"]},
    )
    decision = RetryEngine().evaluate(evidence, _attempt())
    assert decision.status == "retry"
    assert decision.events[0].handler == "SCFConvergenceHandler"


def test_stage4_scf_recipe_advances_through_distinct_recovery_actions() -> None:
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["error"]["scf_context"] = {"attempts": [{"converged": False}]}
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={
            "backend_fresh_density_guess": True,
            "configured_lower_level_guess_method": True,
            "backend_alternate_scf_solver": True,
        },
        metadata={
            "scf_recovery_fresh_guesses": ["atom", "huckel"],
            "scf_recovery_seed_basis": "def2-svp",
            "scf_recovery_newton": True,
        },
    )
    attempt = _attempt()
    engine = RetryEngine()

    first = engine.evaluate(evidence, attempt)
    assert first.status == "retry"
    assert first.action.action_type == "restart_with_fresh_density_guess"
    assert first.action.parameters["guess"] == "atom"
    history = CorrectionHistory()
    decisions = [first]
    for decision in decisions:
        history = history.append(
            CorrectionRecord(
                source_attempt_id=attempt.attempt_id,
                failure=decision.events[0],
                action=decision.action,
            )
        )
    second = engine.evaluate(evidence, attempt, history)
    assert second.status == "retry"
    assert second.action.action_type == "restart_with_fresh_density_guess"
    assert second.action.parameters["guess"] == "huckel"
    assert len(history.records) == 1
    history = history.append(
        CorrectionRecord(
            source_attempt_id="source-huckel",
            failure=second.events[0],
            action=second.action,
        )
    )
    third = engine.evaluate(evidence, attempt, history)
    assert third.action.action_type == "lower_level_density_guess_then_target_cleanup"
    history = history.append(
        CorrectionRecord(
            source_attempt_id="source-seed",
            failure=third.events[0],
            action=third.action,
        )
    )
    fourth = engine.evaluate(evidence, attempt, history)
    assert fourth.action.action_type == "use_alternate_scf_solver"
    history = history.append(
        CorrectionRecord(
            source_attempt_id="source-newton",
            failure=fourth.events[0],
            action=fourth.action,
        )
    )
    terminal = engine.evaluate(evidence, attempt, history)
    assert terminal.status == "exhausted"
    assert terminal.action is None


def test_legacy_extended_scf_attempt_leaves_budget_for_all_v3_actions() -> None:
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["error"]["scf_context"] = {
        "scf_phase": "geometry_evaluation",
        "geometry_evaluation": 1,
    }
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={
            "backend_fresh_density_guess": True,
            "configured_lower_level_guess_method": True,
            "backend_alternate_scf_solver": True,
        },
        metadata={
            "scf_recovery_fresh_guesses": ["atom", "huckel"],
            "scf_recovery_seed_basis": "def2-svp",
            "scf_recovery_final_seed_basis": "def2-tzvp",
            "scf_recovery_newton": True,
        },
    )
    attempt = _attempt()
    legacy_failure = FailureEvent(
        handler="SCFConvergenceHandler",
        category="scf_convergence",
        stage=attempt.stage,
        state_id=attempt.state_id,
        message="legacy extended-cycle failure",
        priority=830,
    )
    legacy_action = CorrectionAction(
        handler="SCFConvergenceHandler",
        action_type="increase_scf_iterations",
        event_id=legacy_failure.event_id,
        reason="legacy bounded extended profile",
    )
    history = CorrectionHistory(
        (
            CorrectionRecord(
                source_attempt_id="legacy-source",
                failure=legacy_failure,
                action=legacy_action,
                outcome="applied",
            ),
        )
    )
    engine = RetryEngine()

    for index, expected in enumerate(
        (
            "restart_with_fresh_density_guess",
            "restart_with_fresh_density_guess",
            "lower_level_density_guess_then_target_cleanup",
            "use_alternate_scf_solver",
        )
    ):
        decision = engine.evaluate(evidence, attempt, history)
        assert decision.status == "retry"
        assert decision.action.action_type == expected
        history = history.append(
            CorrectionRecord(
                source_attempt_id=f"v3-source-{index}",
                failure=decision.events[0],
                action=decision.action,
                outcome="applied",
            )
        )

    assert history.count_handler("SCFConvergenceHandler") == 5
    terminal = engine.evaluate(evidence, attempt, history)
    assert terminal.status == "exhausted"
    assert terminal.action is None


@pytest.mark.parametrize(
    ("context", "expected_phase"),
    [
        ({"scf_phase": "geometry_evaluation", "geometry_evaluation": 1}, "geometry"),
        ({"scf_phase": "final_single_point"}, "final_sp"),
        ({"attempts": []}, "both"),
    ],
)
def test_stage4_scf_handler_targets_the_failed_subphase(
    context: dict, expected_phase: str
) -> None:
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["error"]["scf_context"] = context
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"backend_fresh_density_guess": True},
        metadata={"scf_recovery_fresh_guesses": ["atom"]},
    )

    decision = RetryEngine().evaluate(evidence, _attempt())

    assert decision.status == "retry"
    assert decision.action.action_type == "restart_with_fresh_density_guess"
    assert decision.action.parameters["apply_to_phase"] == expected_phase


def test_geometry_scf_failure_does_not_emit_lower_basis_action_from_final_seed_only() -> None:
    result = _failed("SCFConvergenceError", "Geometry-point SCF did not converge")
    result["error"]["scf_context"] = {
        "scf_phase": "geometry_evaluation",
        "geometry_evaluation": 1,
    }
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"configured_lower_level_guess_method": True},
        metadata={"scf_recovery_final_seed_basis": "def2-tzvp"},
    )

    decision = RetryEngine().evaluate(evidence, _attempt())

    assert decision.status == "blocked"
    assert decision.action is None
    assert decision.events[0].handler == "SCFConvergenceHandler"
    assert "no valid correction" in decision.reason


def test_final_sp_scf_failure_emits_lower_basis_action_from_final_seed_only() -> None:
    result = _failed("SCFConvergenceError", "Final single-point SCF did not converge")
    result["error"]["scf_context"] = {"scf_phase": "final_single_point"}
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"configured_lower_level_guess_method": True},
        metadata={"scf_recovery_final_seed_basis": "def2-tzvp"},
    )

    decision = RetryEngine().evaluate(evidence, _attempt())

    assert decision.status == "retry"
    assert decision.action.action_type == (
        "lower_level_density_guess_then_target_cleanup"
    )
    assert decision.action.parameters["apply_to_phase"] == "final_sp"
    assert decision.action.parameters["seed_basis"] is None
    assert decision.action.parameters["final_seed_basis"] == "def2-tzvp"


def test_non_stage4_scf_failure_keeps_one_bounded_extended_fallback() -> None:
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["stage"] = "stage2_frontier_screen_q"
    result["error"]["scf_context"] = {"attempts": [{"converged": False}]}
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"backend_scf_iteration_control": True},
    )
    attempt = _attempt(
        stage="stage2_frontier_screen_q",
        state_id="reference_charge_q",
    )

    first = RetryEngine().evaluate(evidence, attempt)

    assert first.status == "retry"
    assert first.action.action_type == "increase_scf_iterations"
    assert first.action.parameters["maximum_cycles"] == 600


def test_handler_and_global_budgets_fail_closed() -> None:
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["error"]["scf_context"] = {"attempts": []}
    evidence = StageEvidence.from_result(
        result,
        discover_artifacts=False,
        capabilities={"backend_fresh_density_guess": True},
        metadata={"scf_recovery_fresh_guesses": ["atom"]},
    )
    attempt = _attempt()
    permissive = RetryEngine()
    first = permissive.evaluate(evidence, attempt)
    history = CorrectionHistory(
        (
            CorrectionRecord(
                source_attempt_id=attempt.attempt_id,
                failure=first.events[0],
                action=first.action,
            ),
        )
    )
    engine = RetryEngine(policy=RetryPolicy(max_total_corrections=1))
    decision = engine.evaluate(evidence, attempt, history)
    assert decision.status == "exhausted"
    assert "global correction budget" in decision.reason


def test_success_is_accepted_only_when_no_integrity_handler_fires() -> None:
    success = StageEvidence.from_result(
        {"stage": "stage4_adiabatic_relaxation", "status": "success"},
        discover_artifacts=False,
    )
    assert RetryEngine().evaluate(success, _attempt()).status == "success"

    stale = StageEvidence.from_result(
        {"stage": "different_stage", "status": "success"},
        discover_artifacts=False,
        capabilities={"trusted_pristine_input": True},
    )
    decision = RetryEngine().evaluate(stale, _attempt())
    assert decision.status == "retry"
    assert decision.events[0].handler == "InputAndProvenanceHandler"


def test_force_generation_semantics_are_append_only(tmp_path: Path) -> None:
    pristine = tmp_path / "initial.xyz"
    pristine.write_text("1\ngeneric\nX 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(
        role="pristine_geometry",
        path=str(pristine),
        sha256=file_sha256(pristine),
    )
    store = RetryStateStore(tmp_path / "retry-state")

    first_selection = store.select(
        force_mode=1,
        run_id="forced-invocation-A",
        case_id="arbitrary-mixture-42",
        stage="geometry_optimization",
        state_id="charge_state_alpha",
        pristine_inputs=(artifact,),
        metadata={"composition": {"solvent_x": 4, "salt_y": 2}},
    )
    assert first_selection.mode == "create_pristine"
    assert first_selection.generation == 0
    first = store.create_attempt(first_selection)

    # The same forced runner invocation resumes rather than spawning another
    # pristine generation before it has a terminal result.
    resumed = store.select(
        force_mode=1,
        run_id="forced-invocation-A",
        case_id="arbitrary-mixture-42",
        stage="geometry_optimization",
        state_id="charge_state_alpha",
        pristine_inputs=(artifact,),
    )
    assert resumed.mode == "resume_existing"
    assert store.create_attempt(resumed) == first

    store.complete_attempt(AttemptCompletion(attempt_id=first.attempt_id, status="failed"))
    retry_selection = store.select(
        force_mode=1,
        run_id="forced-invocation-A",
        case_id="arbitrary-mixture-42",
        stage="geometry_optimization",
        state_id="charge_state_alpha",
        pristine_inputs=(artifact,),
    )
    assert retry_selection.mode == "create_checkpoint"
    assert retry_selection.generation == 0
    assert retry_selection.next_attempt_index == 1
    retry_attempt = store.create_attempt(
        retry_selection,
        input_artifacts=(artifact,),
        restart_mode="checkpoint",
    )
    assert retry_attempt.restart_mode == "checkpoint"
    assert retry_attempt.parent_attempt_id == first.attempt_id
    store.complete_attempt(AttemptCompletion(attempt_id=retry_attempt.attempt_id, status="success"))

    complete = store.select(
        force_mode=1,
        run_id="forced-invocation-A",
        case_id="arbitrary-mixture-42",
        stage="geometry_optimization",
        state_id="charge_state_alpha",
        pristine_inputs=(artifact,),
    )
    assert complete.mode == "complete"

    # A new explicit FORCE=1 invocation gets a new pristine generation while
    # preserving every record from generation zero.
    new_forced_run = store.select(
        force_mode=1,
        run_id="forced-invocation-B",
        case_id="arbitrary-mixture-42",
        stage="geometry_optimization",
        state_id="charge_state_alpha",
        pristine_inputs=(artifact,),
    )
    assert new_forced_run.mode == "create_pristine"
    assert new_forced_run.generation == 1
    assert len(list((tmp_path / "retry-state" / "generations").glob("generation-*"))) == 2


def test_force_zero_resumes_failure_across_runner_invocations(tmp_path: Path) -> None:
    source = tmp_path / "source.xyz"
    source.write_text("1\nsource\nQ 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(role="source", path=str(source), sha256=file_sha256(source))
    store = RetryStateStore(tmp_path / "resume-state")
    selection = store.select(
        force_mode=0,
        run_id="runner-one",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact,),
    )
    first = store.create_attempt(selection)
    store.complete_attempt(AttemptCompletion(attempt_id=first.attempt_id, status="interrupted"))

    continued = store.select(
        force_mode=0,
        run_id="runner-two",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact,),
        current_result_valid=False,
    )
    assert continued.mode == "create_checkpoint"
    assert continued.generation == 0
    assert continued.parent_completion is not None
    assert continued.parent_completion.status == "interrupted"
    second = store.create_attempt(continued)
    assert second.run_id == "runner-two"
    assert second.parent_attempt_id == first.attempt_id
    # Lineage continuity alone is not proof that the adapter bound a physical
    # checkpoint.  The safe default is an accurately declared pristine rerun.
    assert second.restart_mode == "pristine"

    attempt_record = (
        tmp_path
        / "resume-state"
        / "generations"
        / "generation-000"
        / "attempts"
        / "attempt-000"
        / "attempt.json"
    )
    stored = json.loads(attempt_record.read_text(encoding="utf-8"))
    assert stored["attempt_id"] == first.attempt_id
    assert stored["run_id"] == "runner-one"


def test_force_zero_starts_pristine_generation_when_input_identity_changes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.xyz"
    source.write_text("1\nsource-v1\nQ 0 0 0\n", encoding="utf-8")

    def artifact() -> ArtifactRecord:
        return ArtifactRecord(
            role="pristine_geometry",
            path=str(source),
            sha256=file_sha256(source),
        )

    store = RetryStateStore(tmp_path / "identity-state")
    initial = store.select(
        force_mode=0,
        run_id="run-v1",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact(),),
        metadata={"method_signature": "method-A", "charge": 0, "spin": 1},
    )
    first = store.create_attempt(initial)
    store.complete_attempt(AttemptCompletion(attempt_id=first.attempt_id, status="success"))

    source.write_text("1\nsource-v2\nQ 0 0 1\n", encoding="utf-8")
    changed_sha = store.select(
        force_mode=0,
        run_id="run-v2",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact(),),
        metadata={"method_signature": "method-A", "charge": 0, "spin": 1},
    )
    assert changed_sha.mode == "create_pristine"
    assert changed_sha.generation == 1
    assert changed_sha.parent_attempt is None
    second = store.create_attempt(changed_sha)
    assert second.restart_mode == "pristine"
    store.complete_attempt(AttemptCompletion(attempt_id=second.attempt_id, status="success"))

    changed_metadata = store.select(
        force_mode=0,
        run_id="run-v3",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact(),),
        metadata={"method_signature": "method-B", "charge": 0, "spin": 1},
    )
    assert changed_metadata.mode == "create_pristine"
    assert changed_metadata.generation == 2
    manifests = sorted(
        (tmp_path / "identity-state" / "generations").glob("generation-*/generation.json")
    )
    assert len(manifests) == 3
    loaded_manifests = [json.loads(path.read_text()) for path in manifests]
    assert all("pristine_input_identity" in value for value in loaded_manifests)
    assert len({value["budget_lineage_id"] for value in loaded_manifests}) == 3


def test_force_zero_invalid_success_creates_pristine_recovery_generation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.xyz"
    source.write_text("1\nsource\nR 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(
        role="pristine_geometry", path=str(source), sha256=file_sha256(source)
    )
    store = RetryStateStore(tmp_path / "invalid-success-state")
    initial = store.select(
        force_mode=0,
        run_id="run-1",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "fixed-method"},
    )
    attempt = store.create_attempt(initial)
    store.complete_attempt(AttemptCompletion(attempt_id=attempt.attempt_id, status="success"))

    assert store.select(
        force_mode=0,
        run_id="run-2",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "fixed-method"},
        current_result_valid=True,
    ).mode == "complete"

    recovery = store.select(
        force_mode=0,
        run_id="run-3",
        case_id="case",
        stage="stage",
        state_id="state",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "fixed-method"},
        current_result_valid=False,
    )
    assert recovery.mode == "create_pristine"
    assert recovery.generation == 1
    recovered_attempt = store.create_attempt(recovery)
    assert recovered_attempt.restart_mode == "pristine"
    manifest_path = (
        tmp_path
        / "invalid-success-state"
        / "generations"
        / "generation-001"
        / "generation.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["renewal_reason"] == "canonical_result_missing_or_invalid"
    assert manifest["previous_generation_id"] == initial.generation_id


def test_state_store_persists_correction_history_idempotently(tmp_path: Path) -> None:
    source = tmp_path / "input.xyz"
    source.write_text("1\ninput\nS 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(
        role="pristine_geometry", path=str(source), sha256=file_sha256(source)
    )
    store = RetryStateStore(tmp_path / "history-state")
    selection = store.select(
        force_mode=0,
        run_id="run",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
    )
    attempt = store.create_attempt(selection)
    result = _failed("SCFConvergenceError", "SCF did not converge")
    result["error"]["scf_context"] = {"attempts": []}
    decision = RetryEngine().evaluate(
        StageEvidence.from_result(
            result,
            discover_artifacts=False,
            capabilities={"backend_fresh_density_guess": True},
            metadata={"scf_recovery_fresh_guesses": ["atom"]},
        ),
        attempt,
    )
    record = CorrectionRecord(
        source_attempt_id=attempt.attempt_id,
        failure=decision.events[0],
        action=decision.action,
    )
    first_path = store.append_correction(record)
    second_path = store.append_correction(record)
    assert first_path == second_path
    history = store.correction_history(selection.generation)
    assert len(history.records) == 1
    assert history.records[0].action.action_id == decision.action.action_id


def test_repeated_action_on_distinct_attempts_advances_application_budget(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.xyz"
    source.write_text("1\ninput\nT 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(
        role="pristine_geometry", path=str(source), sha256=file_sha256(source)
    )
    store = RetryStateStore(tmp_path / "repeated-action-state")
    selection = store.select(
        force_mode=0,
        run_id="run-1",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
    )
    first_attempt = store.create_attempt(selection)
    evidence = StageEvidence.from_result(
        _failed("OutOfMemoryError", "CUDA error: out of memory"),
        discover_artifacts=False,
        capabilities={
            "scheduler_resource_control": True,
            "verified_checkpoint_or_pristine_input": True,
            "backend_memory_controls": True,
        },
    )
    engine = RetryEngine()
    first_decision = engine.evaluate(evidence, first_attempt)
    assert first_decision.action.action_type == "reschedule_exclusive_accelerator"
    first_path = store.append_correction(
        CorrectionRecord(
            source_attempt_id=first_attempt.attempt_id,
            failure=first_decision.events[0],
            action=first_decision.action,
        )
    )
    store.complete_attempt(
        AttemptCompletion(attempt_id=first_attempt.attempt_id, status="failed")
    )

    retry_selection = store.select(
        force_mode=0,
        run_id="run-2",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
        current_result_valid=False,
    )
    second_attempt = store.create_attempt(
        retry_selection, correction=first_decision.action
    )
    first_history = store.correction_history(selection.generation)
    second_decision = engine.evaluate(evidence, second_attempt, first_history)
    assert second_decision.action.action_type == "reschedule_exclusive_accelerator"
    assert second_decision.action.action_id == first_decision.action.action_id
    second_path = store.append_correction(
        CorrectionRecord(
            source_attempt_id=second_attempt.attempt_id,
            failure=second_decision.events[0],
            action=second_decision.action,
        )
    )

    assert second_path != first_path
    second_history = store.correction_history(selection.generation)
    assert len(second_history.records) == 2
    assert second_history.count_action(
        "OOMHandler", "reschedule_exclusive_accelerator"
    ) == 2
    exhausted_first_action = engine.evaluate(
        evidence, second_attempt, second_history
    )
    assert exhausted_first_action.status == "retry"
    assert (
        exhausted_first_action.action.action_type
        == "reduce_backend_memory_footprint"
    )


def test_correction_driven_pristine_restart_keeps_provenance_budget_bounded(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.xyz"
    source.write_text("1\ninput\nU 0 0 0\n", encoding="utf-8")
    artifact = ArtifactRecord(
        role="pristine_geometry", path=str(source), sha256=file_sha256(source)
    )
    store = RetryStateStore(tmp_path / "provenance-lineage-state")
    engine = RetryEngine()
    evidence = StageEvidence.from_result(
        {"stage": "wrong-stage", "status": "failed", "error": {}},
        discover_artifacts=False,
        capabilities={"trusted_pristine_input": True},
    )
    selection = store.select(
        force_mode=0,
        run_id="run-1",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "method-A"},
    )
    first_attempt = store.create_attempt(selection)
    first = engine.evaluate(evidence, first_attempt)
    assert first.action.action_type == "rebuild_input_and_provenance_manifest"
    store.append_correction(
        CorrectionRecord(
            source_attempt_id=first_attempt.attempt_id,
            failure=first.events[0],
            action=first.action,
        )
    )
    store.complete_attempt(
        AttemptCompletion(attempt_id=first_attempt.attempt_id, status="failed")
    )

    checkpoint = store.select(
        force_mode=0,
        run_id="run-2",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "method-A"},
        current_result_valid=False,
    )
    second_attempt = store.create_attempt(checkpoint, correction=first.action)
    second = engine.evaluate(
        evidence,
        second_attempt,
        store.correction_history(checkpoint.generation),
    )
    assert second.action.action_type == "restart_generation_from_pristine_input"
    store.append_correction(
        CorrectionRecord(
            source_attempt_id=second_attempt.attempt_id,
            failure=second.events[0],
            action=second.action,
        )
    )
    store.complete_attempt(
        AttemptCompletion(attempt_id=second_attempt.attempt_id, status="failed")
    )

    restarted = store.select(
        force_mode=1,
        run_id="run-2:correction-restart",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "method-A"},
        current_result_valid=False,
        continue_budget_lineage=True,
    )
    assert restarted.mode == "create_pristine"
    assert restarted.generation == 1
    restarted_attempt = store.create_attempt(restarted, correction=second.action)
    linked_history = store.correction_history(restarted.generation)
    assert len(linked_history.records) == 2
    bounded = engine.evaluate(evidence, restarted_attempt, linked_history)
    assert bounded.status == "exhausted"
    manifest = json.loads(
        (
            tmp_path
            / "provenance-lineage-state"
            / "generations"
            / "generation-001"
            / "generation.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["renewal_reason"] == "correction_restart_from_pristine_input"

    # A genuinely new explicit FORCE=1 invocation is an intentional budget
    # reset, unlike the correction-selected pristine restart above.
    store.complete_attempt(
        AttemptCompletion(attempt_id=restarted_attempt.attempt_id, status="failed")
    )
    explicit = store.select(
        force_mode=1,
        run_id="explicit-user-force",
        case_id="case",
        stage="stage4_adiabatic_relaxation",
        state_id="target",
        pristine_inputs=(artifact,),
        metadata={"method_signature": "method-A"},
        current_result_valid=False,
    )
    assert explicit.generation == 2
    assert store.correction_history(explicit.generation).records == ()
