from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import collect_direct_solvation_results as collector
import run_direct_solvation_pipeline as runner
from direct_solvation_metadata import WorkflowJob
from direct_solvation_retry import (
    Attempt,
    AttemptCompletion,
    CorrectionAction,
    RetryPolicy,
    RetryStateStore,
    StageEvidence,
)


def _protocol(tmp_path: Path, **overrides) -> runner.Protocol:
    profile = tmp_path / "reference_profile.json"
    profile.write_text("{}", encoding="utf-8")
    values = {
        "python": "fake-python",
        "device": "gpu",
        "opt_xc": "wb97x-d3bj",
        "opt_basis": "def2-svpd",
        "final_xc": "wb97x-d3bj",
        "final_basis": "def2-tzvpd",
        "pcm_method": "IEF-PCM",
        "pcm_eps": 33.6,
        "pcm_lebedev_order": 29,
        "maxsteps": 100,
        "geometry_retry_steps": 50,
        "geometry_retry_max": 3,
        "geometry_trend_window": 10,
        "geometry_retry_trust": 0.05,
        "geometry_retry_tmax": 0.15,
        "frontier_window": 3,
        "thermal_model": "both",
        "reference_profile_json": profile,
        "run_stage3": False,
        "run_stage5": True,
        "radical_analysis": False,
        "cube_resolution_bohr": 0.25,
        "cube_margin_bohr": 5.0,
        "radical_localization_threshold": 0.55,
        "radical_localization_margin": 0.15,
        "allow_extreme_charge": False,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
    }
    values.update(overrides)
    return runner.Protocol(**values)


def _job(tmp_path: Path, directions=("reduction",)) -> WorkflowJob:
    tmp_path.mkdir(parents=True, exist_ok=True)
    xyz = tmp_path / "input.xyz"
    xyz.write_text("1\ntest\nH 0 0 0\n", encoding="utf-8")
    metadata = tmp_path / "metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    return WorkflowJob(
        case_id="case01",
        conformer_id="conf01",
        tag="case01_conf01",
        metadata_json=metadata,
        xyz_path=xyz,
        directions=tuple(directions),
        composition={},
        electronic_state_policy={},
    )


def _request(tmp_path: Path, *, number: int = 2) -> runner.StageRequest:
    tmp_path.mkdir(parents=True, exist_ok=True)
    output = tmp_path / "stage_output"
    result = output / "json" / "result.json"
    source = tmp_path / "source.json"
    source.write_text('{"status":"success"}', encoding="utf-8")
    return runner.StageRequest(
        number=number,
        direction="reduction" if number >= 3 else None,
        state_id=f"state{number}",
        result_json=result,
        output_dir=output,
        log_path=tmp_path / "unused.log",
        command=["fake-stage"],
        input_artifacts=(runner._artifact(source, "upstream_stage"),),
        trajectory_xyz=None,
    )


def _write_result(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value), encoding="utf-8")


def test_atomic_json_thaws_nested_retry_metadata_but_rejects_unknown_types(
    tmp_path: Path,
) -> None:
    target = tmp_path / "nested_retry.json"
    payload = {
        "decision": runner.FrozenDict(
            {
                "status": "retry",
                "events": [{"details": {"guesses": ["minao", "atom"]}}],
            }
        )
    }

    runner._atomic_json(target, payload)

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "decision": {
            "status": "retry",
            "events": [{"details": {"guesses": ["minao", "atom"]}}],
        }
    }

    rejected = tmp_path / "unsupported.json"
    with pytest.raises(
        TypeError, match="Object of type object is not JSON serializable"
    ):
        runner._atomic_json(rejected, {"unsupported": object()})
    assert not rejected.exists()


def test_dry_run_preserves_existing_result_retry_tree_and_collector_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path / "inputs")
    protocol = _protocol(tmp_path)
    job_root = tmp_path / "project" / "jobs" / job.tag
    stage1 = job_root / "results_stage1" / "json" / f"{job.tag}.opt_q.json"
    result = job_root / "results_stage2" / "json" / f"{job.tag}.frontier_q.json"
    _write_result(stage1, {"stage": "stage1_opt", "status": "success", "tag": job.tag})
    _write_result(
        result,
        {"stage": "stage2_frontier", "status": "success", "tag": job.tag},
    )
    sentinel = job_root / "pipeline" / "preexisting.json"
    _write_result(sentinel, {"status": "preexisting"})
    before = {
        str(path.relative_to(job_root)): runner.file_sha256(path)
        for path in job_root.rglob("*")
        if path.is_file()
    }
    assert collector._latest_retry_stage_state(
        result_path=result,
        stage=2,
        tag=job.tag,
        direction="reduction",
    ) is None

    request = runner.StageRequest(
        number=2,
        direction=None,
        state_id="reference_q_final_energy",
        result_json=result,
        output_dir=result.parent.parent,
        log_path=job_root / "pipeline" / "stage2.log",
        command=["fake-stage2"],
        input_artifacts=(runner._artifact(stage1, "upstream_stage1"),),
        trajectory_xyz=None,
    )
    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        runner.RetryStateStore,
        "select",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must not select or create retry state")
        ),
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must not start a stage subprocess")
        ),
    )
    outcome = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=1,
        run_id="dry-run-no-state",
        retry_policy=RetryPolicy(),
        dry_run=True,
    ).run(request, {1: stage1, 2: result})

    after = {
        str(path.relative_to(job_root)): runner.file_sha256(path)
        for path in job_root.rglob("*")
        if path.is_file()
    }
    assert outcome.status == "dry_run"
    assert outcome.result["command"] == ["fake-stage2"]
    assert before == after
    assert not (job_root / "retry_engine").exists()
    assert collector._latest_retry_stage_state(
        result_path=result,
        stage=2,
        tag=job.tag,
        direction="reduction",
    ) is None


def test_execute_job_dry_run_does_not_create_project_or_lock_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path / "inputs")
    protocol = _protocol(tmp_path)
    project_root = tmp_path / "read_only_plan"
    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        runner,
        "_job_execution_lock",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must not create/acquire a job lock")
        ),
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dry-run must not start a stage subprocess")
        ),
    )

    record = runner.execute_job(
        job=job,
        project_root=project_root,
        protocol=protocol,
        force=1,
        run_id="read-only-plan",
        retry_policy=RetryPolicy(),
        dry_run=True,
    )

    assert record["status"] == "success"
    stages = record["directions"]["reduction"]["stages"]
    assert {stages[f"stage{number}"]["status"] for number in (1, 2, 4, 5)} == {
        "dry_run"
    }
    assert stages["stage1"]["plan"]["command"][-4:] == [
        "--geometry-attempt-id",
        "<dry-run-attempt-id>",
        "--retry-generation-id",
        "<dry-run-generation-id>",
    ]
    assert "--force-state-recompute" in stages["stage5"]["plan"]["command"]
    assert not project_root.exists()


def test_force_zero_reconciles_orphan_child_success_before_current_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path / "inputs")
    protocol = _protocol(tmp_path)
    job_root = tmp_path / "project" / "jobs" / job.tag
    paths = runner._canonical_paths(job_root, job.tag, "reduction")
    _write_result(
        paths[1],
        {"stage": runner.STAGE_NAME[1], "status": "success", "tag": job.tag},
    )
    _write_result(
        paths[2],
        {"stage": runner.STAGE_NAME[2], "status": "success", "tag": job.tag},
    )
    request = runner.StageRequest(
        number=2,
        direction=None,
        state_id="reference_q_final_energy",
        result_json=paths[2],
        output_dir=paths[2].parent.parent,
        log_path=job_root / "pipeline" / "stage2.log",
        command=["fake-stage2"],
        input_artifacts=(runner._artifact(paths[1], "upstream_stage1"),),
        trajectory_xyz=None,
    )
    state_root = job_root / "retry_engine" / request.name / request.state_id
    store = RetryStateStore(state_root)
    identity_metadata = {
        "tag": job.tag,
        "case_id": job.case_id,
        "conformer_id": job.conformer_id,
        "direction": request.direction,
        "protocol": protocol.retry_identity(
            request.number,
            direction=request.direction,
            electronic_state_policy=request.electronic_state_policy,
        ),
    }
    selection = store.select(
        force_mode=0,
        run_id="orphaned-coordinator",
        case_id=job.case_id,
        stage=request.name,
        state_id=request.state_id,
        pristine_inputs=request.input_artifacts,
        metadata=identity_metadata,
        current_result_valid=False,
    )
    unfinished = store.create_attempt(selection)
    assert not list(state_root.rglob("completion.json"))
    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("a reconciled orphan result must not rerun the stage")
        ),
    )

    outcome = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="replacement-coordinator",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, paths)

    assert outcome.status == "skipped_current"
    assert outcome.decision["reason"] == "orphan_child_current_result_reconciled"
    completions = list(state_root.rglob("completion.json"))
    assert len(completions) == 1
    completion = json.loads(completions[0].read_text(encoding="utf-8"))
    assert completion["attempt_id"] == unfinished.attempt_id
    assert completion["status"] == "success"
    assert len(completion["result_artifacts"]) == 1
    snapshot = Path(completion["result_artifacts"][0]["path"])
    assert runner.file_sha256(snapshot) == runner.file_sha256(paths[2])
    retry_state = collector._latest_retry_stage_state(
        result_path=paths[2],
        stage=2,
        tag=job.tag,
        direction="reduction",
    )
    assert retry_state is not None
    assert retry_state["status"] == "success"


def test_force_zero_reconciles_current_stage4_success_over_latest_failed_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=4)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    policy = RetryPolicy(handler_budgets={"SCFConvergenceHandler": 0})
    subprocess_calls = 0

    monkeypatch.setattr(
        runner,
        "_is_current",
        lambda request_value, *args: (
            runner._safe_load(request_value.result_json).get("status") == "success"
        ),
    )

    def terminal_scf(command, **kwargs):
        nonlocal subprocess_calls
        subprocess_calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "tag": job.tag,
                "error": {
                    "type": "SCFConvergenceError",
                    "message": "SCF did not converge",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", terminal_scf)
    first = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="failed-lineage-source",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert first.status == "exhausted"
    assert subprocess_calls == 1

    # Model a valid canonical result restored after the retry lineage recorded
    # a terminal failure.  FORCE=0 must bind that success immutably instead of
    # allowing the stale retry completion to trigger another QC calculation.
    _write_result(
        request.result_json,
        {"stage": request.name, "status": "success", "tag": job.tag},
    )
    canonical_sha = runner.file_sha256(request.result_json)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("authenticated current Stage4 success must not rerun QC")
        ),
    )

    second = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="current-success-reconciliation",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})

    assert second.status == "skipped_current"
    assert second.decision["reason"] == "authenticated_current_success_reconciled"
    assert subprocess_calls == 1
    state_root = job_root / "retry_engine" / request.name / request.state_id
    attempts = sorted(state_root.rglob("attempt.json"))
    completions = sorted(state_root.rglob("completion.json"))
    assert len(attempts) == 2
    assert len(completions) == 2
    latest_completion = json.loads(completions[-1].read_text(encoding="utf-8"))
    assert latest_completion["status"] == "success"
    assert latest_completion["summary"]["canonical_result_sha256"] == canonical_sha
    snapshot = Path(latest_completion["result_artifacts"][0]["path"])
    assert runner.file_sha256(snapshot) == canonical_sha

    third = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="current-success-followup",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert third.status == "skipped_current"
    assert subprocess_calls == 1
    assert len(list(state_root.rglob("attempt.json"))) == 2


def test_failed_result_artifact_is_a_tuple_and_scf_retry_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((list(command), dict(kwargs.get("env", {}))))
        if len(calls) == 1:
            kwargs["stdout"].write("SCF did not converge\n")
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "failed",
                    "error": {
                        "type": "SCFConvergenceError",
                        "message": "SCF did not converge",
                    },
                },
            )
            return SimpleNamespace(returncode=1)
        _write_result(
            request.result_json,
            {"stage": request.name, "status": "success"},
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    executor = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-scf",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )
    outcome = executor.run(request, {2: request.result_json})

    assert outcome.status == "success"
    assert len(calls) == 2
    assert calls[1][1]["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] == "extended"
    completions = sorted((tmp_path / "job" / "retry_engine").rglob("completion.json"))
    first = json.loads(completions[0].read_text(encoding="utf-8"))
    assert isinstance(first["result_artifacts"], list)
    assert len(first["result_artifacts"]) == 1


def test_force_zero_replays_one_durable_budget_charged_action_after_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    original_select = runner.RetryStateStore.select
    selections = 0

    def crash_before_child_selection(self, *args, **kwargs):
        nonlocal selections
        selections += 1
        if selections == 2:
            raise RuntimeError("simulated coordinator death after charged correction")
        return original_select(self, *args, **kwargs)

    def scf_failure(command, **kwargs):
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "error": {
                    "type": "SCFConvergenceError",
                    "message": "SCF did not converge",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", scf_failure)
    monkeypatch.setattr(runner.RetryStateStore, "select", crash_before_child_selection)
    with pytest.raises(RuntimeError, match="simulated coordinator death"):
        runner.StageExecutor(
            job=job,
            job_root=job_root,
            protocol=protocol,
            force=0,
            run_id="crashed-source",
            retry_policy=RetryPolicy(),
            dry_run=False,
        ).run(request, {2: request.result_json})

    correction_paths = list((job_root / "retry_engine").rglob("correction-*.json"))
    plan_paths = list((job_root / "retry_engine").rglob("applied_action_plan.json"))
    assert len(correction_paths) == 1
    assert len(plan_paths) == 1

    resumed_environments = []

    def resumed_success(command, **kwargs):
        resumed_environments.append(dict(kwargs["env"]))
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.RetryStateStore, "select", original_select)
    monkeypatch.setattr(runner.subprocess, "run", resumed_success)
    outcome = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="crash-recovery",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json})

    assert outcome.status == "success"
    assert len(resumed_environments) == 1
    assert resumed_environments[0]["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] == "extended"
    assert len(list((job_root / "retry_engine").rglob("correction-*.json"))) == 1
    attempts = sorted((job_root / "retry_engine").rglob("attempt.json"))
    assert len(attempts) == 2
    child = json.loads(attempts[1].read_text(encoding="utf-8"))
    correction = json.loads(correction_paths[0].read_text(encoding="utf-8"))
    assert child["correction_action_id"] == correction["action"]["action_id"]


def test_nonzero_exit_cannot_be_accepted_from_a_success_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)

    def fake_run(command, **kwargs):
        _write_result(
            request.result_json,
            {"stage": request.name, "status": "success"},
        )
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-nonzero-success-json",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json})

    assert outcome.status not in {"success", "skipped_current", "dry_run"}
    completions = list((tmp_path / "job" / "retry_engine").rglob("completion.json"))
    assert len(completions) == 1
    completion = json.loads(completions[0].read_text(encoding="utf-8"))
    assert completion["status"] == "failed"


def test_scf_retry_does_not_repeat_an_identical_extended_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    calls = []
    monkeypatch.delenv("DIRECT_SOLVATION_SCF_RETRY_PROFILE", raising=False)

    def fake_run(command, **kwargs):
        calls.append((list(command), dict(kwargs.get("env", {}))))
        kwargs["stdout"].write("SCF did not converge\n")
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "error": {
                    "type": "SCFConvergenceError",
                    "message": "SCF did not converge",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-scf-exhausted",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json})

    # Non-Stage-4 requests get exactly one bounded extended-profile retry.
    # Repeating the same failure exhausts that action instead of launching an
    # identical third calculation.
    assert outcome.status == "exhausted"
    assert len(calls) == 2
    assert "DIRECT_SOLVATION_SCF_RETRY_PROFILE" not in calls[0][1]
    assert calls[1][1]["DIRECT_SOLVATION_SCF_RETRY_PROFILE"] == "extended"
    assert "increase_scf_iterations budget exhausted" in outcome.decision["reason"]


def test_nonzero_exit_preserves_structured_imaginary_frequency_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=5)
    diagnostic_dir = tmp_path / "frequency_diagnostic"
    diagnostic = diagnostic_dir / "imaginary_frequency.json"
    plus = diagnostic_dir / "mode_0000_plus.xyz"
    minus = diagnostic_dir / "mode_0000_minus.xyz"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    plus.write_text("1\nplus\nH 0 0 0\n", encoding="utf-8")
    minus.write_text("1\nminus\nH 0 0 0\n", encoding="utf-8")
    _write_result(
        diagnostic,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "state_label": "reduction_q_minus_1",
            "diagnostic_json_path": str(diagnostic.resolve()),
            "displaced_seed_xyz": [
                {
                    "mode_index_zero_based": 0,
                    "frequency_cm1": -21.0,
                    "plus_xyz_path": str(plus.resolve()),
                    "plus_xyz_sha256": runner.file_sha256(plus),
                    "minus_xyz_path": str(minus.resolve()),
                    "minus_xyz_sha256": runner.file_sha256(minus),
                }
            ],
        },
    )

    def failed_frequency(command, **kwargs):
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "error": {
                    "type": "ImaginaryFrequencyError",
                    "message": "non-positive vibrational mode",
                    "imaginary_frequency": {
                        "state_label": "reduction_q_minus_1",
                        "diagnostic_json_path": str(diagnostic.resolve()),
                    },
                },
            },
        )
        return SimpleNamespace(returncode=1)

    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    monkeypatch.setattr(runner.subprocess, "run", failed_frequency)
    outcome = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="run-structured-frequency",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {5: request.result_json})

    assert outcome.status == "frequency_recovery_required"
    assert outcome.action is not None
    assert outcome.action.handler == "FrequencyFlatteningHandler"
    assert outcome.result["error"]["type"] == "ImaginaryFrequencyError"

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("durable frequency correction must be replayed without QC")
        ),
    )
    replayed = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="replay-structured-frequency",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {5: request.result_json})

    assert replayed.status == "frequency_recovery_required"
    assert replayed.action is not None
    assert replayed.action.handler == "FrequencyFlatteningHandler"
    replayed_decision = json.loads(
        json.dumps(replayed.decision, allow_nan=False)
    )
    assert replayed_decision["action"]["handler"] == "FrequencyFlatteningHandler"
    assert isinstance(replayed_decision["events"][0]["details"], dict)


def test_shared_frequency_ledger_gates_before_leaf_correction_is_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path / "inputs")
    protocol = _protocol(tmp_path)
    diagnostic_dir = tmp_path / "frequency_diagnostic"
    diagnostic = diagnostic_dir / "imaginary_frequency.json"
    plus = diagnostic_dir / "mode_0000_plus.xyz"
    minus = diagnostic_dir / "mode_0000_minus.xyz"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    plus.write_text("1\nplus\nH 0 0 0\n", encoding="utf-8")
    minus.write_text("1\nminus\nH 0 0 0\n", encoding="utf-8")
    _write_result(
        diagnostic,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "state_label": "reduction_q_minus_1",
            "diagnostic_json_path": str(diagnostic.resolve()),
            "displaced_seed_xyz": [
                {
                    "mode_index_zero_based": 0,
                    "frequency_cm1": -10.0,
                    "plus_xyz_path": str(plus.resolve()),
                    "plus_xyz_sha256": runner.file_sha256(plus),
                    "minus_xyz_path": str(minus.resolve()),
                    "minus_xyz_sha256": runner.file_sha256(minus),
                }
            ],
        },
    )

    def fail_with_frequency(request):
        def fake_run(command, **kwargs):
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "failed",
                    "error": {
                        "type": "ImaginaryFrequencyError",
                        "message": "non-positive mode",
                        "imaginary_frequency": {
                            "state_label": "reduction_q_minus_1",
                            "diagnostic_json_path": str(diagnostic.resolve()),
                        },
                    },
                },
            )
            return SimpleNamespace(returncode=1)

        return fake_run

    root = tmp_path / "job"
    root_request = _request(tmp_path / "root_request", number=5)
    monkeypatch.setattr(runner.subprocess, "run", fail_with_frequency(root_request))
    root_outcome = runner.StageExecutor(
        job=job,
        job_root=root,
        protocol=protocol,
        force=0,
        run_id="frequency-root",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(root_request, {5: root_request.result_json})
    assert root_outcome.status == "frequency_recovery_required"

    leaf_request = _request(tmp_path / "leaf_request", number=5)
    monkeypatch.setattr(runner.subprocess, "run", fail_with_frequency(leaf_request))
    ledger = runner.FrequencyCorrectionLedger(limit=1, used=1)
    leaf_outcome = runner.StageExecutor(
        job=job,
        job_root=root / "frequency_recovery" / "leaf",
        protocol=protocol,
        force=1,
        run_id="frequency-leaf",
        retry_policy=RetryPolicy(),
        dry_run=False,
        frequency_correction_ledger=ledger,
    ).run(leaf_request, {5: leaf_request.result_json})

    assert leaf_outcome.status == "exhausted"
    assert ledger.used == 1
    corrections = list(root.rglob("correction-*.json"))
    assert len(corrections) == 1
    correction = json.loads(corrections[0].read_text(encoding="utf-8"))
    assert correction["action"]["handler"] == "FrequencyFlatteningHandler"


class _RecordingAdmission:
    def __init__(self) -> None:
        self.modes = []

    @contextlib.contextmanager
    def normal(self):
        self.modes.append("normal")
        yield self

    @contextlib.contextmanager
    def exclusive(self):
        self.modes.append("exclusive")
        yield self


def test_gpu_threshold_serializes_idle_probes_before_normal_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admission = runner.GpuAdmissionController(
        max_parallel=2,
        utilization_threshold=10.0,
        poll_seconds=0.01,
    )
    first_probe = threading.Event()
    release_first_probe = threading.Event()
    second_probe = threading.Event()
    release_workers = threading.Event()
    entered = []
    count_lock = threading.Lock()
    probe_count = 0

    def fake_utilization():
        nonlocal probe_count
        with count_lock:
            probe_count += 1
            index = probe_count
        if index == 1:
            first_probe.set()
            assert release_first_probe.wait(timeout=2.0)
        else:
            second_probe.set()
        return 0.0

    monkeypatch.setattr(admission, "_gpu_utilization", fake_utilization)

    def worker(label: str) -> None:
        with admission.normal():
            entered.append(label)
            assert release_workers.wait(timeout=2.0)

    first = threading.Thread(target=worker, args=("first",), daemon=True)
    second = threading.Thread(target=worker, args=("second",), daemon=True)
    first.start()
    assert first_probe.wait(timeout=1.0)
    second.start()
    # A second waiter must not perform another idle-GPU probe while the first
    # launch decision is still in flight.
    assert not second_probe.wait(timeout=0.05)
    release_first_probe.set()
    assert second_probe.wait(timeout=1.0)
    release_workers.set()
    first.join(timeout=1.0)
    second.join(timeout=1.0)
    assert not first.is_alive()
    assert not second.is_alive()
    assert sorted(entered) == ["first", "second"]


def test_job_execution_lock_rejects_a_second_live_coordinator(
    tmp_path: Path,
) -> None:
    job_root = tmp_path / "project" / "jobs" / "tag"
    with runner._job_execution_lock(job_root, "owner-run"):
        with pytest.raises(RuntimeError, match="another coordinator"):
            with runner._job_execution_lock(job_root, "contending-run"):
                pytest.fail("a second coordinator acquired the same job lock")

    # The persistent lockfile is only an owner record; releasing the OS lock
    # must allow a later coordinator to acquire it safely.
    with runner._job_execution_lock(job_root, "later-run"):
        pass


def test_posix_stage_child_inherits_only_the_job_lock_fd() -> None:
    assert runner._job_lock_subprocess_kwargs(17, platform_name="posix") == {
        "pass_fds": (17,)
    }
    assert runner._job_lock_subprocess_kwargs(17, platform_name="nt") == {}


def test_geometry_checkpoint_helper_inherits_the_job_lock_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=1)
    request.trajectory_xyz = tmp_path / "trajectory.xyz"
    attempt = Attempt(
        run_id="run-helper-lock",
        case_id="case01",
        stage=request.name,
        state_id=request.state_id,
        generation=0,
        attempt_index=0,
        force_mode=0,
        restart_mode="pristine",
        metadata={"tag": "case01_conf01", "retry_generation_id": "generation-1"},
    )
    _write_result(
        request.result_json,
        {
            "stage": request.name,
            "status": "failed",
            "tag": "case01_conf01",
            "geometry_attempt_id": attempt.attempt_id,
            "retry_generation_id": "generation-1",
        },
    )
    observed = {}

    real_lock_kwargs = runner._job_lock_subprocess_kwargs

    def fake_lock_kwargs(fd, *, platform_name=None):
        assert platform_name is None
        assert fd == 17
        return {"pass_fds": (fd,)}

    def failed_helper(command, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(returncode=1, stdout="", stderr="failed")

    monkeypatch.setattr(runner, "_job_lock_subprocess_kwargs", fake_lock_kwargs)
    monkeypatch.setattr(runner.subprocess, "run", failed_helper)

    assert runner._prepare_geometry_checkpoint(
        request,
        attempt,
        _protocol(tmp_path),
        tmp_path / "retry-state",
        job_lock_fd=17,
    ) is None
    assert observed["pass_fds"] == (17,)
    assert real_lock_kwargs(None, platform_name="posix") == {}


def test_force_one_retires_active_frequency_pointer_before_canonical_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    project_root = tmp_path / "project"
    job_root = project_root / "jobs" / job.tag
    canonical = runner._canonical_paths(job_root, job.tag, "reduction")
    selected = {}
    for number, canonical_path in canonical.items():
        branch_path = (
            job_root
            / "frequency_recovery"
            / "old"
            / f"stage{number}"
            / canonical_path.name
        )
        _write_result(branch_path, {"stage": number, "status": "success"})
        selected[number] = branch_path
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    _write_result(
        pointer,
        {
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": "reduction",
            "stage_result_paths": {
                str(number): str(path.resolve()) for number, path in selected.items()
            },
            "stage_result_sha256": {
                str(number): runner.file_sha256(path)
                for number, path in selected.items()
            },
        },
    )
    original_digest = runner.file_sha256(pointer)
    observed_status = []

    def fake_execute(**kwargs):
        observed_status.append(
            json.loads(pointer.read_text(encoding="utf-8"))["status"]
        )
        return {"status": "success", "directions": {"reduction": {"status": "success"}}}

    monkeypatch.setattr(runner, "_execute_job_unlocked", fake_execute)
    runner.execute_job(
        job=job,
        project_root=project_root,
        protocol=_protocol(tmp_path),
        force=1,
        run_id="force-one-reset",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert observed_status == ["canonical_reset"]
    tombstone = json.loads(pointer.read_text(encoding="utf-8"))
    assert tombstone["retired_pointer_sha256"] == original_digest
    archive = Path(tombstone["retired_pointer_path"])
    assert archive.is_file()
    assert runner.file_sha256(archive) == original_digest
    assert runner._active_paths(job_root, job.tag, "reduction", force=0) == canonical


def test_force_zero_retires_stale_selected_chain_before_stage_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    project_root = tmp_path / "project"
    job_root = project_root / "jobs" / job.tag
    canonical = runner._canonical_paths(job_root, job.tag, "reduction")
    selected = {}
    original_hashes = {}
    for number, canonical_path in canonical.items():
        branch_path = (
            job_root
            / "frequency_recovery"
            / "stale"
            / f"stage{number}"
            / canonical_path.name
        )
        _write_result(
            branch_path,
            {"stage": runner.STAGE_NAME[number], "status": "success", "tag": job.tag},
        )
        selected[number] = branch_path
        original_hashes[number] = runner.file_sha256(branch_path)
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    _write_result(
        pointer,
        {
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": "reduction",
            "stage_result_paths": {
                str(number): str(path.resolve()) for number, path in selected.items()
            },
            "stage_result_sha256": {
                str(number): original_hashes[number] for number in selected
            },
        },
    )
    validated_numbers = []

    def fake_current(request, job_value, paths, protocol):
        validated_numbers.append(request.number)
        return request.number != 4

    executed_paths = []

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, paths):
            if request.number in {4, 5}:
                executed_paths.append(request.result_json)
            return runner.StageOutcome("success", request, {})

    monkeypatch.setattr(runner, "_is_current", fake_current)
    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    result = runner.execute_job(
        job=job,
        project_root=project_root,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="force-zero-stale-pointer",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert result["status"] == "success"
    assert validated_numbers == [1, 2, 4]
    assert executed_paths == [canonical[4], canonical[5]]
    assert json.loads(pointer.read_text(encoding="utf-8"))["status"] == "canonical_reset"
    assert all(
        runner.file_sha256(selected[number]) == original_hashes[number]
        for number in selected
    )


def test_pending_common_reference_keeps_only_current_reference_and_canonical_downstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    job_root = tmp_path / "project" / "jobs" / job.tag
    canonical = runner._canonical_paths(job_root, job.tag, "reduction")
    selected = dict(canonical)
    for number in (1, 2, 4, 5):
        branch = (
            job_root
            / "frequency_recovery"
            / "new-reference"
            / f"stage{number}"
            / canonical[number].name
        )
        _write_result(
            branch,
            {"stage": runner.STAGE_NAME[number], "status": "success", "tag": job.tag},
        )
        selected[number] = branch
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    _write_result(
        pointer,
        {
            "schema_version": 1,
            "status": "selected_frequency_recovery",
            "tag": job.tag,
            "direction": "reduction",
            "selection_policy": "new_common_reference_pending_direction_recompute",
            "state_label": "reference_q",
            "partial_sign_success": True,
            "minimum_not_guaranteed": True,
            "sign_outcomes": {"plus": {"status": "success"}, "minus": {"status": "failed"}},
            "stage_result_paths": {
                str(number): str(path.resolve()) for number, path in selected.items()
            },
            "stage_result_sha256": {
                str(number): runner.file_sha256(path)
                for number, path in selected.items()
                if path.is_file()
            },
        },
    )
    validated = []

    def current_reference_only(request, job_value, paths, protocol):
        validated.append(request.number)
        return True

    monkeypatch.setattr(runner, "_is_current", current_reference_only)
    mixed = runner._validated_active_paths(
        job=job,
        job_root=job_root,
        direction="reduction",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="pending-reference-resume",
    )

    assert validated == [1, 2]
    assert mixed[1] == selected[1]
    assert mixed[2] == selected[2]
    assert mixed[4] == canonical[4]
    assert mixed[5] == canonical[5]
    preserved = json.loads(pointer.read_text(encoding="utf-8"))
    assert preserved["partial_sign_success"] is True
    assert preserved["minimum_not_guaranteed"] is True

    class SuccessfulExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, paths):
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "success",
                    "tag": job.tag,
                    "direction": request.direction,
                },
            )
            return runner.StageOutcome("success", request, {})

    monkeypatch.setattr(runner, "StageExecutor", SuccessfulExecutor)
    result = runner.execute_job(
        job=job,
        project_root=tmp_path / "project",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="pending-reference-recompute",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )
    assert result["status"] == "success"
    recomputed = json.loads(pointer.read_text(encoding="utf-8"))
    assert recomputed["selection_policy"] == "recomputed_from_selected_common_reference"
    assert recomputed["partial_sign_success"] is True
    assert recomputed["minimum_not_guaranteed"] is True
    assert recomputed["sign_outcomes"]["minus"]["status"] == "failed"
    assert Path(recomputed["stage_result_paths"]["1"]) == selected[1]
    assert Path(recomputed["stage_result_paths"]["4"]) == canonical[4]


def test_oom_retry_is_executed_under_exclusive_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            kwargs["stdout"].write("CUDA error: out of memory\n")
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "failed",
                    "error": {"type": "RuntimeError", "message": "CUDA error: out of memory"},
                },
            )
            return SimpleNamespace(returncode=1)
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    admission = _RecordingAdmission()
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-oom",
        retry_policy=RetryPolicy(),
        dry_run=False,
        admission=admission,
    ).run(request, {2: request.result_json})

    assert outcome.status == "success"
    assert admission.modes == ["normal", "exclusive"]
    corrections = list((tmp_path / "job" / "retry_engine").rglob("correction-*.json"))
    correction = json.loads(corrections[0].read_text(encoding="utf-8"))
    assert correction["action"]["action_type"] == "reschedule_exclusive_accelerator"
    assert correction["outcome"] == "applied"


def test_corrupt_result_is_quarantined_before_regeneration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            _write_result(request.result_json, '{"status":')
            return SimpleNamespace(returncode=1)
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-corrupt",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json})

    assert outcome.status == "success"
    manifests = list((tmp_path / "job" / "retry_engine").rglob("quarantine_manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "quarantined"
    quarantined = Path(manifest["artifacts"][0]["quarantined_path"])
    assert quarantined.read_text(encoding="utf-8") == '{"status":'


def test_changed_input_is_rebound_into_a_new_generation_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    source = Path(request.input_artifacts[0].path)
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            source.write_text('{"status":"success","revision":2}', encoding="utf-8")
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "failed",
                    "error": {
                        "type": "StageCurrentError",
                        "message": "upstream provenance hash mismatch",
                    },
                },
            )
            return SimpleNamespace(returncode=1)
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    state_root = tmp_path / "job" / "retry_engine"
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-input-rebind",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json})

    assert outcome.status == "success"
    assert calls == 2
    manifests = sorted(state_root.rglob("generation.json"))
    assert len(manifests) == 2
    identities = [json.loads(path.read_text(encoding="utf-8")) for path in manifests]
    latest_inputs = identities[-1]["pristine_inputs"]
    assert latest_inputs[0]["sha256"] == runner.file_sha256(source)
    assert identities[0]["pristine_input_identity"] != identities[-1][
        "pristine_input_identity"
    ]


@pytest.mark.parametrize(("force", "expected"), [(0, False), (1, True)])
def test_stage5_force_controls_state_recompute_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force: int,
    expected: bool,
) -> None:
    root = tmp_path / f"force{force}"
    request = _request(root, number=5)
    seen = []

    def fake_run(command, **kwargs):
        seen.append(list(command))
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(root),
        job_root=root / "job",
        protocol=_protocol(root),
        force=force,
        run_id=f"run-force-{force}",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {5: request.result_json})

    assert outcome.status == "success"
    assert ("--force-state-recompute" in seen[0]) is expected


def test_stage5_force_recomputes_states_only_on_first_generation_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=5)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(list(command))
        if len(commands) == 1:
            kwargs["stdout"].write("CUDA error: out of memory\n")
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "failed",
                    "error": {
                        "type": "RuntimeError",
                        "message": "CUDA error: out of memory",
                    },
                },
            )
            return SimpleNamespace(returncode=1)
        _write_result(request.result_json, {"stage": request.name, "status": "success"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path),
        force=1,
        run_id="run-stage5-force-retry",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {5: request.result_json})

    assert outcome.status == "success"
    assert "--force-state-recompute" in commands[0]
    assert "--force-state-recompute" not in commands[1]


def test_geometry_retry_max_zero_never_launches_a_second_geometry_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=1)
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge: maxsteps",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path, geometry_retry_max=0),
        force=0,
        run_id="run-no-geometry-retry",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {1: request.result_json})

    assert calls == 1
    assert outcome.status in {"blocked", "exhausted"}


@pytest.mark.parametrize("checkpoint_available", [True, False])
def test_force_zero_resume_binds_only_a_verified_geometry_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_available: bool,
) -> None:
    request = _request(tmp_path, number=1)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    calls = []

    # Seed an immutable attempt without a completion to model coordinator
    # death.  This is the one FORCE=0 case that may continue without charging
    # a new scientific correction budget.
    state_root = job_root / "retry_engine" / request.name / request.state_id
    store = RetryStateStore(state_root)
    identity_metadata = {
        "tag": job.tag,
        "case_id": job.case_id,
        "conformer_id": job.conformer_id,
        "direction": request.direction,
        "protocol": protocol.retry_identity(
            request.number,
            direction=request.direction,
            electronic_state_policy=request.electronic_state_policy,
        ),
    }
    initial_selection = store.select(
        force_mode=0,
        run_id="resume-source-run",
        case_id=job.case_id,
        stage=request.name,
        state_id=request.state_id,
        pristine_inputs=request.input_artifacts,
        metadata=identity_metadata,
        current_result_valid=False,
    )
    store.create_attempt(
        initial_selection,
        metadata={
            "tag": job.tag,
            "retry_generation_id": initial_selection.generation_id,
        },
    )

    seed = tmp_path / "verified-restart.xyz"
    seed.write_text("1\nrestart\nH 0 0 0\n", encoding="utf-8")
    checkpoint_manifest = tmp_path / "verified-restart.json"
    checkpoint_manifest.write_text("{}", encoding="utf-8")
    def prepared_checkpoint(*args, **kwargs):
        if checkpoint_available:
            return {
                "checkpoint_xyz_path": str(seed),
                "attempt_checkpoint_json": str(checkpoint_manifest),
            }
        return None

    monkeypatch.setattr(runner, "_prepare_geometry_checkpoint", prepared_checkpoint)

    def resumed_success(command, **kwargs):
        calls.append(list(command))
        _write_result(
            request.result_json,
            {"stage": request.name, "status": "success", "tag": job.tag},
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", resumed_success)
    resumed = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="resume-followup-run",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {1: request.result_json})

    assert resumed.status == "success"
    resumed_command = calls[-1]
    attempt_paths = sorted(
        (job_root / "retry_engine").rglob("attempt-001/attempt.json")
    )
    assert len(attempt_paths) == 1
    attempt = json.loads(attempt_paths[0].read_text(encoding="utf-8"))
    roles = {record["role"] for record in attempt["input_artifacts"]}
    if checkpoint_available:
        assert attempt["restart_mode"] == "checkpoint"
        assert "--restart-xyz" in resumed_command
        assert roles >= {"geometry_retry_seed", "geometry_retry_checkpoint"}
    else:
        assert attempt["restart_mode"] == "pristine"
        assert "--restart-xyz" not in resumed_command
        assert "geometry_retry_seed" not in roles


def test_force_zero_terminal_failure_never_gets_a_free_checkpoint_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=1)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    subprocess_calls = 0
    checkpoint_calls = 0

    def first_failure(command, **kwargs):
        nonlocal subprocess_calls
        subprocess_calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "tag": job.tag,
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge: maxsteps",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", first_failure)
    first = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="terminal-source-run",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {1: request.result_json})
    assert first.status in {"blocked", "exhausted", "not_applicable"}

    def should_not_prepare(*args, **kwargs):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        raise AssertionError("terminal FORCE=0 must not prepare a free checkpoint")

    def should_not_run(command, **kwargs):
        raise AssertionError("terminal FORCE=0 must not launch another subprocess")

    monkeypatch.setattr(runner, "_prepare_geometry_checkpoint", should_not_prepare)
    monkeypatch.setattr(runner.subprocess, "run", should_not_run)
    outcomes = []
    for index in range(2):
        outcomes.append(
            runner.StageExecutor(
                job=job,
                job_root=job_root,
                protocol=protocol,
                force=0,
                run_id=f"terminal-followup-{index}",
                retry_policy=RetryPolicy(),
                dry_run=False,
            ).run(request, {1: request.result_json})
        )

    assert subprocess_calls == 1
    assert checkpoint_calls == 0
    assert all(
        outcome.status in {"blocked", "exhausted", "not_applicable"}
        for outcome in outcomes
    )
    for outcome in outcomes:
        persisted_decision = json.loads(
            json.dumps(outcome.decision, allow_nan=False)
        )
        assert persisted_decision["status"] == outcome.status
        assert isinstance(persisted_decision.get("events", []), list)
    assert len(list((job_root / "retry_engine").rglob("attempt.json"))) == 1


def test_force_zero_reopens_legacy_stage4_terminal_once_for_new_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=4)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    policy = RetryPolicy(handler_budgets={"SCFConvergenceHandler": 0})
    calls = 0

    monkeypatch.setattr(
        runner,
        "_is_current",
        lambda request_value, *args: (
            runner._safe_load(request_value.result_json).get("status") == "success"
        ),
    )

    def terminal_scf(command, **kwargs):
        nonlocal calls
        calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "tag": job.tag,
                "error": {
                    "type": "SCFConvergenceError",
                    "message": "SCF did not converge",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", terminal_scf)
    first = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="legacy-policy-source",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert first.status == "exhausted"

    # Model a terminal lineage produced before recovery-policy identity was
    # persisted.  The new adapter may reopen it once, while preserving the
    # original correction budget lineage.
    completion_path = next((job_root / "retry_engine").rglob("completion.json"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["summary"].pop("recovery_policy_identity", None)
    completion["summary"].pop("retry_decision", None)
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    assert "recovery_policy_identity" not in completion["summary"]
    assert "retry_decision" not in completion["summary"]

    def migrated_success(command, **kwargs):
        nonlocal calls
        calls += 1
        _write_result(
            request.result_json,
            {"stage": request.name, "status": "success", "tag": job.tag},
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", migrated_success)
    second = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="new-policy-migration",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert second.status == "success"
    assert calls == 2

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("current Stage4 success must remain skipped")
        ),
    )
    third = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="same-policy-followup",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert third.status == "skipped_current"

    generations = sorted((job_root / "retry_engine").rglob("generation.json"))
    assert len(generations) == 2
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in generations]
    assert manifests[1]["budget_lineage_id"] == manifests[0]["budget_lineage_id"]


def test_force_zero_failed_policy_migration_is_not_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=4)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    policy = RetryPolicy(handler_budgets={"SCFConvergenceHandler": 0})
    calls = 0

    monkeypatch.setattr(runner, "_is_current", lambda *args: False)

    def terminal_scf(command, **kwargs):
        nonlocal calls
        calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "failed",
                "tag": job.tag,
                "error": {
                    "type": "SCFConvergenceError",
                    "message": "SCF did not converge",
                },
            },
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(runner.subprocess, "run", terminal_scf)
    first = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="legacy-terminal",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert first.status == "exhausted"

    completion_path = next((job_root / "retry_engine").rglob("completion.json"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["summary"].pop("recovery_policy_identity", None)
    completion["summary"].pop("retry_decision", None)
    completion_path.write_text(json.dumps(completion), encoding="utf-8")

    second = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="new-policy-terminal",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert second.status == "exhausted"
    assert calls == 2
    migrated_completions = sorted(
        (job_root / "retry_engine").rglob("completion.json")
    )
    migrated_completion = json.loads(
        migrated_completions[-1].read_text(encoding="utf-8")
    )
    assert migrated_completion["summary"]["recovery_policy_identity"][
        "adapter_revision"
    ] == "stage4-scf-recovery-v3"

    third = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id="same-policy-terminal",
        retry_policy=policy,
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})
    assert third.status == "exhausted"
    assert calls == 2
    assert len(list((job_root / "retry_engine").rglob("generation.json"))) == 2
    assert len(list((job_root / "retry_engine").rglob("attempt.json"))) == 2


@pytest.mark.parametrize("completion_status", ["cancelled", "interrupted"])
def test_force_zero_does_not_migrate_legacy_nonfailure_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    completion_status: str,
) -> None:
    request = _request(tmp_path, number=4)
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    protocol = _protocol(tmp_path)
    state_root = job_root / "retry_engine" / request.name / request.state_id
    store = RetryStateStore(state_root)
    identity_metadata = {
        "tag": job.tag,
        "case_id": job.case_id,
        "conformer_id": job.conformer_id,
        "direction": request.direction,
        "protocol": protocol.retry_identity(
            request.number,
            direction=request.direction,
            electronic_state_policy=request.electronic_state_policy,
        ),
    }
    selection = store.select(
        force_mode=0,
        run_id=f"legacy-{completion_status}",
        case_id=job.case_id,
        stage=request.name,
        state_id=request.state_id,
        pristine_inputs=request.input_artifacts,
        metadata=identity_metadata,
        current_result_valid=False,
    )
    attempt = store.create_attempt(selection)
    store.complete_attempt(
        AttemptCompletion(
            attempt_id=attempt.attempt_id,
            status=completion_status,
            # Deliberately model a legacy completion with neither migration
            # field.  Absence alone must never turn cancellation/preemption
            # into authorization for a new QC calculation.
            summary={},
        )
    )

    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError(
                f"legacy {completion_status} completion must not launch QC"
            )
        ),
    )

    outcome = runner.StageExecutor(
        job=job,
        job_root=job_root,
        protocol=protocol,
        force=0,
        run_id=f"nonfailure-followup-{completion_status}",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {2: request.result_json, 4: request.result_json})

    assert outcome.status == "blocked"
    assert len(list(state_root.rglob("generation.json"))) == 1
    assert len(list(state_root.rglob("attempt.json"))) == 1
    completions = list(state_root.rglob("completion.json"))
    assert len(completions) == 1
    persisted = json.loads(completions[0].read_text(encoding="utf-8"))
    assert persisted["status"] == completion_status
    assert "retry_decision" not in persisted["summary"]
    assert "recovery_policy_identity" not in persisted["summary"]


def test_geometry_checkpoint_artifacts_are_bound_to_retry_attempt_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=1)
    seed = tmp_path / "seed.xyz"
    seed.write_text("1\nseed\nH 0 0 0\n", encoding="utf-8")
    manifest = tmp_path / "checkpoint.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner,
        "_prepare_geometry_checkpoint",
        lambda *args, **kwargs: {
            "checkpoint_xyz_path": str(seed),
            "attempt_checkpoint_json": str(manifest),
        },
    )
    attempt = Attempt(
        run_id="run-checkpoint",
        case_id="case01",
        stage=request.name,
        state_id=request.state_id,
        generation=0,
        attempt_index=0,
        force_mode=0,
        restart_mode="pristine",
        input_artifacts=request.input_artifacts,
        metadata={"tag": "case01_conf01"},
    )
    action = CorrectionAction(
        handler="GeometryMaxStepsHandler",
        action_type="continue_from_safe_geometry_checkpoint",
        event_id="event-1",
        reason="test",
    )
    plan = runner._action_plan(
        action,
        request,
        attempt,
        _protocol(tmp_path),
        tmp_path / "state",
        StageEvidence(),
        tmp_path / "attempt",
    )

    assert {record.role for record in plan.input_artifacts} >= {
        "upstream_stage",
        "geometry_retry_seed",
        "geometry_retry_checkpoint",
    }


def test_first_electronic_guess_correction_uses_first_configured_guess(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, number=4)
    request.electronic_state_policy.update(
        {"electronic_guesses": ["minao", "atom"]}
    )
    action = CorrectionAction(
        handler="ElectronicStateHandler",
        action_type="alternate_configured_electronic_guess",
        event_id="event-electronic-guess",
        reason="test",
    )

    def plan_for_source_attempt(index: int) -> runner.ActionPlan:
        attempt = Attempt(
            run_id="run-electronic-guess",
            case_id="case01",
            stage=request.name,
            state_id=request.state_id,
            generation=0,
            attempt_index=index,
            force_mode=0,
            restart_mode="pristine" if index == 0 else "checkpoint",
            input_artifacts=request.input_artifacts,
            metadata={"tag": "case01_conf01"},
        )
        return runner._action_plan(
            action,
            request,
            attempt,
            _protocol(tmp_path),
            tmp_path / "state",
            StageEvidence(),
            tmp_path / f"attempt-{index}",
        )

    # `_action_plan` receives the failed source attempt.  Thus source index 0
    # configures correction attempt 1 with the first guess, and source index 1
    # configures correction attempt 2 with the second guess.
    assert plan_for_source_attempt(0).command_args[-1] == "minao"
    assert plan_for_source_attempt(1).command_args[-1] == "atom"

    indexed_action = CorrectionAction(
        handler="ElectronicStateHandler",
        action_type="alternate_configured_electronic_guess",
        event_id="event-electronic-guess-indexed",
        reason="test",
        parameters={"guess_index": 1},
    )
    indexed_plan = runner._action_plan(
        indexed_action,
        request,
        Attempt(
            run_id="run-electronic-guess",
            case_id="case01",
            stage=request.name,
            state_id=request.state_id,
            generation=0,
            attempt_index=9,
            force_mode=0,
            restart_mode="checkpoint",
            input_artifacts=request.input_artifacts,
            metadata={"tag": "case01_conf01"},
        ),
        _protocol(tmp_path),
        tmp_path / "state",
        StageEvidence(),
        tmp_path / "attempt-indexed",
    )
    assert indexed_plan.command_args[-1] == "atom"


@pytest.mark.parametrize(
    ("action_type", "parameters", "expected_args"),
    [
        (
            "restart_with_fresh_density_guess",
            {"guess": "atom", "apply_to_phase": "final_sp"},
            ["--target-initial-guess", "atom"],
        ),
        (
            "lower_level_density_guess_then_target_cleanup",
            {"seed_basis": "def2-svp", "apply_to_phase": "final_sp"},
            ["--target-density-seed-basis", "def2-svp"],
        ),
        (
            "use_alternate_scf_solver",
            {"solver": "newton", "apply_to_phase": "final_sp"},
            ["--target-scf-solver", "newton"],
        ),
    ],
)
def test_stage4_scf_actions_materialize_distinct_bounded_commands(
    tmp_path: Path,
    action_type: str,
    parameters: dict,
    expected_args: list[str],
) -> None:
    request = _request(tmp_path, number=4)
    attempt = Attempt(
        run_id="run-stage4-scf",
        case_id="case01",
        stage=request.name,
        state_id=request.state_id,
        generation=0,
        attempt_index=0,
        force_mode=0,
        restart_mode="pristine",
        input_artifacts=request.input_artifacts,
        metadata={"tag": "case01_conf01"},
    )
    action = CorrectionAction(
        handler="SCFConvergenceHandler",
        action_type=action_type,
        event_id=f"event-{action_type}",
        reason="test",
        parameters=parameters,
    )

    plan = runner._action_plan(
        action,
        request,
        attempt,
        _protocol(tmp_path),
        tmp_path / "state",
        StageEvidence(),
        tmp_path / "attempt",
    )

    assert list(plan.command_args[:2]) == expected_args
    assert list(plan.command_args[2:4]) == [
        "--target-scf-recovery-phase",
        "final_sp",
    ]
    assert plan.environment == {"DIRECT_SOLVATION_SCF_RETRY_PROFILE": "standard"}


@pytest.mark.parametrize("handler", ["OOMHandler", "WalltimePreemptionHandler"])
def test_resource_retry_preserves_active_stage4_scf_recovery_plan(
    tmp_path: Path,
    handler: str,
) -> None:
    request = _request(tmp_path, number=4)
    resource_action = CorrectionAction(
        handler=handler,
        action_type=(
            "reschedule_exclusive_accelerator"
            if handler == "OOMHandler"
            else "resume_after_preemption"
        ),
        event_id=f"event-{handler}",
        reason="test resource-only retry",
    )
    resource_plan = runner.ActionPlan(
        command_args=(
            "--restart-xyz",
            "new-safe.xyz",
            "--restart-checkpoint-json",
            "new-safe.json",
        ),
        environment=(
            {"DIRECT_SOLVATION_EXCLUSIVE_GPU": "1"}
            if handler == "OOMHandler"
            else {}
        ),
        input_artifacts=request.input_artifacts,
        restart_mode="checkpoint",
        exclusive=handler == "OOMHandler",
    )

    combined = runner._preserve_scf_recovery_for_resource_retry(
        resource_plan,
        request=request,
        action=resource_action,
        previous_command_args=(
            "--target-scf-solver",
            "newton",
            "--target-scf-recovery-phase",
            "geometry",
            "--restart-xyz",
            "old-safe.xyz",
            "--restart-checkpoint-json",
            "old-safe.json",
        ),
        previous_environment={
            "DIRECT_SOLVATION_SCF_RETRY_PROFILE": "standard",
            "UNRELATED_TRANSIENT_SETTING": "must-not-leak",
        },
        # Model SCF -> OOM(exclusive) -> preemption.  The walltime layer must
        # retain exclusive admission as well as the original SCF remedy.
        previous_exclusive=handler == "WalltimePreemptionHandler",
    )

    assert combined.command_args == (
        "--target-scf-solver",
        "newton",
        "--target-scf-recovery-phase",
        "geometry",
        "--restart-xyz",
        "new-safe.xyz",
        "--restart-checkpoint-json",
        "new-safe.json",
    )
    assert "old-safe.xyz" not in combined.command_args
    assert combined.environment == {
        "DIRECT_SOLVATION_SCF_RETRY_PROFILE": "standard",
        "DIRECT_SOLVATION_EXCLUSIVE_GPU": "1",
    }
    assert combined.restart_mode == "checkpoint"
    assert combined.exclusive is True


def test_geometry_lower_basis_action_requires_geometry_seed(tmp_path: Path) -> None:
    request = _request(tmp_path, number=4)
    attempt = Attempt(
        run_id="run-stage4-geometry-seed-validation",
        case_id="case01",
        stage=request.name,
        state_id=request.state_id,
        generation=0,
        attempt_index=0,
        force_mode=0,
        restart_mode="pristine",
        input_artifacts=request.input_artifacts,
        metadata={"tag": "case01_conf01"},
    )
    action = CorrectionAction(
        handler="SCFConvergenceHandler",
        action_type="lower_level_density_guess_then_target_cleanup",
        event_id="event-geometry-final-seed-only",
        reason="test adapter fail-closed phase validation",
        parameters={
            "final_seed_basis": "def2-tzvp",
            "apply_to_phase": "geometry",
        },
    )

    with pytest.raises(
        runner.ActionExecutionError,
        match="no lower-basis density seed is configured for geometry",
    ):
        runner._action_plan(
            action,
            request,
            attempt,
            _protocol(tmp_path),
            tmp_path / "state",
            StageEvidence(),
            tmp_path / "attempt",
        )


def test_two_directions_share_stage1_and_stage2_and_stage3_is_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = {number: 0 for number in range(1, 6)}

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, paths):
            counts[request.number] += 1
            status = "blocked" if request.number == 3 else "success"
            return runner.StageOutcome(status, request, {})

    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    result = runner.execute_job(
        job=_job(tmp_path, directions=("reduction", "oxidation")),
        project_root=tmp_path / "project",
        protocol=_protocol(tmp_path, run_stage3=True),
        force=1,
        run_id="run-two-directions",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert counts == {1: 1, 2: 1, 3: 2, 4: 2, 5: 2}
    assert result["status"] == "success"
    assert all(
        direction["stages"]["stage3"]["status"] == "blocked"
        for direction in result["directions"].values()
    )


def test_execute_job_preserves_detailed_frequency_selection_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    job = _job(tmp_path)
    job_root = project_root / "jobs" / job.tag

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, paths):
            if request.number == 5:
                return runner.StageOutcome(
                    "frequency_recovery_required",
                    request,
                    {"error": {"imaginary_frequency": {}}},
                )
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "success",
                    "tag": job.tag,
                },
            )
            return runner.StageOutcome("success", request, {})

    def fake_recovery(**kwargs):
        selected = runner._canonical_paths(
            job_root / "frequency_recovery" / "selected", job.tag, "reduction"
        )
        for number in (1, 2, 4, 5):
            _write_result(
                selected[number],
                {
                    "stage": runner.STAGE_NAME[number],
                    "status": "success",
                    "tag": job.tag,
                },
            )
        runner._atomic_json(
            job_root / "pipeline" / "active_paths.reduction.json",
            {
                "schema_version": 1,
                "status": "selected_frequency_recovery",
                "tag": job.tag,
                "direction": "reduction",
                "selection_policy": "detailed_two_sign_selection",
                "state_label": "reduction_q_minus_1",
                "both_signs_succeeded": False,
                "partial_sign_success": True,
                "minimum_not_guaranteed": True,
                "sign_outcomes": {
                    "plus": {"status": "success"},
                    "minus": {"status": "failed"},
                },
                "stage_result_paths": {
                    str(key): str(value) for key, value in selected.items()
                },
                "stage_result_sha256": {
                    str(key): runner.file_sha256(value)
                    for key, value in selected.items()
                    if value.is_file()
                },
            },
        )
        return selected

    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        runner,
        "_frequency_seeds",
        lambda result: ("reduction_q_minus_1", [{}], tmp_path / "diagnostic.json"),
    )
    monkeypatch.setattr(runner, "_frequency_recovery", fake_recovery)
    result = runner.execute_job(
        job=job,
        project_root=project_root,
        protocol=_protocol(tmp_path),
        force=1,
        run_id="run-preserve-frequency-pointer",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert result["status"] == "success"
    pointer = json.loads(
        (job_root / "pipeline" / "active_paths.reduction.json").read_text(
            encoding="utf-8"
        )
    )
    assert pointer["selection_policy"] == "detailed_two_sign_selection"
    assert pointer["partial_sign_success"] is True
    assert pointer["minimum_not_guaranteed"] is True
    assert pointer["sign_outcomes"]["minus"]["status"] == "failed"


def test_shared_reference_frequency_warning_propagates_to_later_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    job = _job(tmp_path, directions=("reduction", "oxidation"))
    job_root = project_root / "jobs" / job.tag

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, paths):
            if request.number == 5 and request.direction == "reduction":
                return runner.StageOutcome(
                    "frequency_recovery_required",
                    request,
                    {"error": {"imaginary_frequency": {}}},
                )
            _write_result(
                request.result_json,
                {
                    "stage": request.name,
                    "status": "success",
                    "tag": job.tag,
                },
            )
            return runner.StageOutcome("success", request, {})

    def fake_reference_recovery(**kwargs):
        selected = runner._canonical_paths(
            job_root / "frequency_recovery" / "selected-reference",
            job.tag,
            "reduction",
        )
        for number in (1, 2, 4, 5):
            _write_result(
                selected[number],
                {
                    "stage": runner.STAGE_NAME[number],
                    "status": "success",
                    "tag": job.tag,
                },
            )
        runner._atomic_json(
            job_root / "pipeline" / "active_paths.reduction.json",
            {
                "schema_version": 1,
                "status": "selected_frequency_recovery",
                "tag": job.tag,
                "direction": "reduction",
                "selection_policy": "reference_one_sign_selection",
                "state_label": "reference_q",
                "both_signs_succeeded": False,
                "partial_sign_success": True,
                "minimum_not_guaranteed": True,
                "sign_outcomes": {
                    "plus": {"status": "success"},
                    "minus": {"status": "failed"},
                },
                "stage_result_paths": {
                    str(key): str(value) for key, value in selected.items()
                },
                "stage_result_sha256": {
                    str(key): runner.file_sha256(value)
                    for key, value in selected.items()
                    if value.is_file()
                },
            },
        )
        return selected

    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    monkeypatch.setattr(runner, "_is_current", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        runner,
        "_frequency_seeds",
        lambda result: ("reference_q", [{}], tmp_path / "diagnostic.json"),
    )
    monkeypatch.setattr(runner, "_frequency_recovery", fake_reference_recovery)
    result = runner.execute_job(
        job=job,
        project_root=project_root,
        protocol=_protocol(tmp_path),
        force=1,
        run_id="shared-reference-safety",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert result["status"] == "success"
    oxidation_pointer = json.loads(
        (job_root / "pipeline" / "active_paths.oxidation.json").read_text(
            encoding="utf-8"
        )
    )
    assert oxidation_pointer["state_label"] == "reference_q"
    assert oxidation_pointer["partial_sign_success"] is True
    assert oxidation_pointer["minimum_not_guaranteed"] is True
    assert oxidation_pointer["both_signs_succeeded"] is False
    assert oxidation_pointer["sign_outcomes"]["minus"]["status"] == "failed"
    assert oxidation_pointer["frequency_recovery_lineage"]["shared_reference"][
        "minimum_not_guaranteed"
    ] is True


def test_frequency_score_uses_requested_model_and_affected_state() -> None:
    result = {
        "state_gibbs_components": {
            "rrho": {
                "reference_gibbs_hartree": -100.0,
                "target_gibbs_hartree": -101.0,
            },
            "qrrho": {
                "reference_gibbs_hartree": -100.2,
                "target_gibbs_hartree": -101.3,
            },
        }
    }
    assert runner._frequency_candidate_score(
        result, state_label="reference_q", thermal_model="rrho"
    ) == (-100.0, "rrho")
    assert runner._frequency_candidate_score(
        result, state_label="reduction_q_minus_1", thermal_model="both"
    ) == (-101.3, "qrrho")


def test_frequency_recovery_accepts_one_positive_sign_and_binds_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    paths = runner._canonical_paths(job_root, job.tag, "reduction")
    for number in (1, 2, 4):
        _write_result(
            paths[number],
            {
                "stage": runner.STAGE_NAME[number],
                "status": "success",
                "tag": job.tag,
            },
        )

    diagnostic_dir = job_root / "diagnostics" / "target"
    diagnostic_path = diagnostic_dir / "imaginary_frequency.json"
    seeds = {}
    for sign in ("plus", "minus"):
        seed = diagnostic_dir / f"mode_0000_{sign}.xyz"
        seed.parent.mkdir(parents=True, exist_ok=True)
        seed.write_text("1\nseed\nH 0 0 0\n", encoding="utf-8")
        seeds[sign] = seed
    _write_result(
        diagnostic_path,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "tag": job.tag,
            "state_label": "reduction_q_minus_1",
            "diagnostic_json_path": str(diagnostic_path.resolve()),
            "displaced_seed_xyz": [
                {
                    "mode_index_zero_based": 0,
                    "frequency_cm1": -42.0,
                    "plus_xyz_path": str(seeds["plus"].resolve()),
                    "plus_xyz_sha256": runner.file_sha256(seeds["plus"]),
                    "minus_xyz_path": str(seeds["minus"].resolve()),
                    "minus_xyz_sha256": runner.file_sha256(seeds["minus"]),
                }
            ],
        },
    )
    failed = runner.StageOutcome(
        "frequency_recovery_required",
        _request(tmp_path / "failed", number=5),
        {
            "error": {
                "imaginary_frequency": {
                    "state_label": "reduction_q_minus_1",
                    "diagnostic_json_path": str(diagnostic_path.resolve()),
                }
            }
        },
    )
    affected_input_roles = []

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.branch_root = Path(kwargs["job_root"])

        def run(self, request, branch_paths):
            if request.number == 4:
                affected_input_roles.append(
                    (self.branch_root.name, {item.role for item in request.input_artifacts})
                )
                if self.branch_root.name.endswith("_minus"):
                    return runner.StageOutcome("blocked", request, {})
                _write_result(
                    request.result_json,
                    {
                        "stage": runner.STAGE_NAME[4],
                        "status": "success",
                        "tag": job.tag,
                    },
                )
                return runner.StageOutcome("success", request, {})
            assert request.number == 5
            _write_result(
                request.result_json,
                {
                    "stage": runner.STAGE_NAME[5],
                    "status": "success",
                    "tag": job.tag,
                    "state_gibbs_components": {
                        "qrrho": {
                            "reference_gibbs_hartree": -100.0,
                            "target_gibbs_hartree": -101.0,
                        }
                    },
                },
            )
            return runner.StageOutcome("success", request, {})

    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    selected = runner._frequency_recovery(
        job=job,
        job_root=job_root,
        direction="reduction",
        base_paths=paths,
        failed=failed,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-frequency",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert selected is not None
    assert "mode_0000_plus" in str(selected[5])
    pointer = json.loads(
        (job_root / "pipeline" / "active_paths.reduction.json").read_text(
            encoding="utf-8"
        )
    )
    assert pointer["partial_sign_success"] is True
    assert pointer["minimum_not_guaranteed"] is True
    assert pointer["frequency_tree_correction_budget"] == 3
    assert pointer["frequency_tree_corrections_used"] == 1
    assert pointer["sign_outcomes"]["plus"]["status"] == "success"
    assert pointer["sign_outcomes"]["minus"]["status"] == "failed"
    expected_roles = {
        "frequency_recovery_diagnostic",
        "frequency_recovery_seed",
        "frequency_recovery_parent",
    }
    assert all(expected_roles <= roles for _, roles in affected_input_roles)
    first_stage5 = selected[5]
    first_stage5_sha = runner.file_sha256(first_stage5)
    first_executor_count = len(affected_input_roles)
    selected_again = runner._frequency_recovery(
        job=job,
        job_root=job_root,
        direction="reduction",
        base_paths=paths,
        failed=failed,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="run-frequency-second-invocation",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )
    assert selected_again is not None
    # Re-entering the same already-charged FORCE=0 recovery session reuses the
    # authenticated immutable selection without resetting its tree budget or
    # launching a new plus/minus tree.
    assert selected_again[5] == first_stage5
    assert len(affected_input_roles) == first_executor_count
    assert first_stage5.is_file()
    assert runner.file_sha256(first_stage5) == first_stage5_sha


def test_nested_one_sign_recovery_warning_survives_two_outer_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    paths = runner._canonical_paths(job_root, job.tag, "reduction")
    for number in (1, 2, 4):
        _write_result(
            paths[number],
            {"stage": runner.STAGE_NAME[number], "status": "success", "tag": job.tag},
        )

    def diagnostic(name: str, mode: int) -> Path:
        root = job_root / "diagnostics" / name
        plus = root / f"mode_{mode:04d}_plus.xyz"
        minus = root / f"mode_{mode:04d}_minus.xyz"
        plus.parent.mkdir(parents=True, exist_ok=True)
        plus.write_text("1\nplus\nH 0 0 0\n", encoding="utf-8")
        minus.write_text("1\nminus\nH 0 0 0\n", encoding="utf-8")
        path = root / "imaginary_frequency.json"
        _write_result(
            path,
            {
                "stage": "stage5_imaginary_frequency_diagnostic",
                "status": "failed_nonpositive_frequency_hard_gate",
                "tag": job.tag,
                "state_label": "reduction_q_minus_1",
                "diagnostic_json_path": str(path.resolve()),
                "displaced_seed_xyz": [
                    {
                        "mode_index_zero_based": mode,
                        "frequency_cm1": -20.0 - mode,
                        "plus_xyz_path": str(plus.resolve()),
                        "plus_xyz_sha256": runner.file_sha256(plus),
                        "minus_xyz_path": str(minus.resolve()),
                        "minus_xyz_sha256": runner.file_sha256(minus),
                    }
                ],
            },
        )
        return path

    root_diagnostic = diagnostic("root", 0)
    nested_diagnostic = diagnostic("nested", 1)
    failed = runner.StageOutcome(
        "frequency_recovery_required",
        _request(tmp_path / "root-failure", number=5),
        {
            "error": {
                "imaginary_frequency": {
                    "state_label": "reduction_q_minus_1",
                    "diagnostic_json_path": str(root_diagnostic.resolve()),
                }
            }
        },
    )

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.branch_root = Path(kwargs["job_root"])

        def run(self, request, branch_paths):
            branch_text = str(self.branch_root)
            nested_round = "round_01" in branch_text
            minus_branch = self.branch_root.name.endswith("_minus")
            if request.number == 4:
                if nested_round and minus_branch:
                    return runner.StageOutcome("blocked", request, {})
                _write_result(
                    request.result_json,
                    {
                        "stage": runner.STAGE_NAME[4],
                        "status": "success",
                        "tag": job.tag,
                    },
                )
                return runner.StageOutcome("success", request, {})
            assert request.number == 5
            if not nested_round and not minus_branch:
                return runner.StageOutcome(
                    "frequency_recovery_required",
                    request,
                    {
                        "error": {
                            "imaginary_frequency": {
                                "state_label": "reduction_q_minus_1",
                                "diagnostic_json_path": str(nested_diagnostic.resolve()),
                            }
                        }
                    },
                )
            target = -102.0 if nested_round else -101.0
            _write_result(
                request.result_json,
                {
                    "stage": runner.STAGE_NAME[5],
                    "status": "success",
                    "tag": job.tag,
                    "state_gibbs_components": {
                        "qrrho": {
                            "reference_gibbs_hartree": -100.0,
                            "target_gibbs_hartree": target,
                        }
                    },
                },
            )
            return runner.StageOutcome("success", request, {})

    monkeypatch.setattr(runner, "StageExecutor", FakeExecutor)
    selected = runner._frequency_recovery(
        job=job,
        job_root=job_root,
        direction="reduction",
        base_paths=paths,
        failed=failed,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="nested-frequency-safety",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert selected is not None
    pointer = json.loads(
        (job_root / "pipeline" / "active_paths.reduction.json").read_text(
            encoding="utf-8"
        )
    )
    assert pointer["sign_outcomes"]["plus"]["status"] == "success"
    assert pointer["sign_outcomes"]["minus"]["status"] == "success"
    nested_safety = pointer["sign_outcomes"]["plus"][
        "nested_frequency_recovery_safety"
    ]
    assert nested_safety["partial_sign_success"] is True
    assert nested_safety["minimum_not_guaranteed"] is True
    assert nested_safety["sign_outcomes"]["minus"]["status"] == "failed"
    assert pointer["both_signs_succeeded"] is False
    assert pointer["partial_sign_success"] is True
    assert pointer["minimum_not_guaranteed"] is True


def test_failed_frequency_tree_is_durable_and_not_relaunched_by_force_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(tmp_path)
    job_root = tmp_path / "job"
    paths = runner._canonical_paths(job_root, job.tag, "reduction")
    for number in (1, 2, 4):
        _write_result(
            paths[number],
            {
                "stage": runner.STAGE_NAME[number],
                "status": "success",
                "tag": job.tag,
            },
        )
    diagnostic_dir = job_root / "diagnostics" / "failed-tree"
    diagnostic_path = diagnostic_dir / "imaginary_frequency.json"
    plus = diagnostic_dir / "mode_0000_plus.xyz"
    minus = diagnostic_dir / "mode_0000_minus.xyz"
    plus.parent.mkdir(parents=True, exist_ok=True)
    plus.write_text("1\nplus\nH 0 0 0\n", encoding="utf-8")
    minus.write_text("1\nminus\nH 0 0 0\n", encoding="utf-8")
    _write_result(
        diagnostic_path,
        {
            "stage": "stage5_imaginary_frequency_diagnostic",
            "status": "failed_nonpositive_frequency_hard_gate",
            "tag": job.tag,
            "state_label": "reduction_q_minus_1",
            "diagnostic_json_path": str(diagnostic_path.resolve()),
            "displaced_seed_xyz": [
                {
                    "mode_index_zero_based": 0,
                    "frequency_cm1": -8.0,
                    "plus_xyz_path": str(plus.resolve()),
                    "plus_xyz_sha256": runner.file_sha256(plus),
                    "minus_xyz_path": str(minus.resolve()),
                    "minus_xyz_sha256": runner.file_sha256(minus),
                }
            ],
        },
    )
    failed = runner.StageOutcome(
        "frequency_recovery_required",
        _request(tmp_path / "failed-tree-request", number=5),
        {
            "error": {
                "imaginary_frequency": {
                    "state_label": "reduction_q_minus_1",
                    "diagnostic_json_path": str(diagnostic_path.resolve()),
                }
            }
        },
    )
    calls = 0

    class AlwaysBlockedExecutor:
        def __init__(self, **kwargs):
            pass

        def run(self, request, branch_paths):
            nonlocal calls
            calls += 1
            return runner.StageOutcome("blocked", request, {})

    monkeypatch.setattr(runner, "StageExecutor", AlwaysBlockedExecutor)
    first = runner._frequency_recovery(
        job=job,
        job_root=job_root,
        direction="reduction",
        base_paths=paths,
        failed=failed,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="failed-frequency-tree-first",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )
    first_call_count = calls
    second = runner._frequency_recovery(
        job=job,
        job_root=job_root,
        direction="reduction",
        base_paths=paths,
        failed=failed,
        protocol=_protocol(tmp_path),
        force=0,
        run_id="failed-frequency-tree-second",
        retry_policy=RetryPolicy(),
        dry_run=False,
    )

    assert first is None
    assert second is None
    assert first_call_count == 2
    assert calls == first_call_count
    sessions = list(
        (job_root / "pipeline" / "frequency_recovery_sessions").glob("session_*.json")
    )
    assert len(sessions) == 1
    assert json.loads(sessions[0].read_text(encoding="utf-8"))["status"] == "failed"


def test_open_shell_current_result_requires_matching_radical_artifacts(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, number=4)
    radical_root = request.output_dir / "reduction" / "radical_analysis"
    spin_cube = radical_root / "spin.cube"
    somo_cube = radical_root / "somo.cube"
    spin_cube.parent.mkdir(parents=True, exist_ok=True)
    spin_cube.write_text("spin", encoding="utf-8")
    somo_cube.write_text("somo", encoding="utf-8")
    analysis_path = radical_root / "json" / "analysis.json"
    analysis = {
        "stage": "radical_fragment_analysis",
        "status": "success",
        "tag": "case01_conf01",
        "direction": "reduction",
        "cube_resolution_bohr": 0.25,
        "cube_margin_bohr": 5.0,
        "standard_lowdin_primary_assignment": {
            "thresholds": {
                "per_metric_localization_fraction": 0.55,
                "combined_score_margin": 0.15,
            }
        },
        "provenance": {
            "method_signature": "method-1",
            "relaxed_geometry_sha256": "geometry-1",
        },
        "spin_density_cube": {"status": "written", "path": str(spin_cube)},
        "somo_cubes": [{"path": str(somo_cube)}],
    }
    _write_result(analysis_path, analysis)
    result = {
        "tag": "case01_conf01",
        "target_state": {"spin": 1},
        "final_energy_method_signature": "method-1",
        "relaxed_geometry_sha256": "geometry-1",
        "radical_analysis_requested": True,
        "radical_analysis": {
            "status": "success",
            "analysis_json_path": str(analysis_path),
        },
    }
    protocol = _protocol(tmp_path, radical_analysis=True)

    assert runner._radical_artifacts_current(request, result, protocol)
    somo_cube.unlink()
    assert not runner._radical_artifacts_current(request, result, protocol)


def test_fresh_open_shell_stage4_cannot_succeed_without_requested_radical_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path, number=4)
    calls = 0

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        _write_result(
            request.result_json,
            {
                "stage": request.name,
                "status": "success",
                "target_state": {"spin": 1},
                "radical_analysis_requested": True,
                "radical_analysis": None,
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    outcome = runner.StageExecutor(
        job=_job(tmp_path),
        job_root=tmp_path / "job",
        protocol=_protocol(tmp_path, radical_analysis=True),
        force=0,
        run_id="run-missing-radical-artifacts",
        retry_policy=RetryPolicy(),
        dry_run=False,
    ).run(request, {4: request.result_json})

    assert calls == 1
    assert outcome.status == "not_applicable"


def test_manifest_defaults_apply_but_explicit_cli_wins(tmp_path: Path) -> None:
    parser = runner.build_parser()
    argv = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--project-root",
        str(tmp_path / "runs"),
        "--opt-xc",
        "cli-functional",
    ]
    args = parser.parse_args(argv)
    manifest = SimpleNamespace(
        path=tmp_path / "manifest.json",
        protocol={
            "opt_xc": "manifest-functional",
            "pcm_eps": 33.6,
            "scf_recovery_fresh_guesses": ["atom", "huckel"],
            "scf_recovery_seed_basis": "def2-svp",
            "scf_recovery_final_seed_basis": "def2-tzvp",
            "scf_recovery_newton": False,
        },
        retry_policy={"max_total_corrections": 7},
        execution={"max_parallel": 3},
    )
    runner._apply_manifest_defaults(args, manifest, parser, argv)

    assert args.opt_xc == "cli-functional"
    assert args.pcm_eps == 33.6
    assert args.max_total_corrections == 7
    assert args.max_parallel == 3
    assert args.scf_recovery_fresh_guesses == ["atom", "huckel"]
    assert args.scf_recovery_seed_basis == "def2-svp"
    assert args.scf_recovery_final_seed_basis == "def2-tzvp"
    assert args.scf_recovery_newton is False


def test_protocol_rejects_a_different_stage_python_environment(tmp_path: Path) -> None:
    profile = tmp_path / "profile.json"
    profile.write_text("{}", encoding="utf-8")
    alternate_python = tmp_path / "alternate-python"
    alternate_python.write_text("not the coordinator", encoding="utf-8")
    parser = runner.build_parser()
    args = parser.parse_args(
        [
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--project-root",
            str(tmp_path / "runs"),
            "--pcm-eps",
            "33.6",
            "--reference-profile-json",
            str(profile),
            "--python",
            str(alternate_python),
        ]
    )

    with pytest.raises(ValueError, match="coordinator interpreter"):
        runner._protocol_from_args(args)


def test_unknown_manifest_execution_key_fails_instead_of_being_ignored(
    tmp_path: Path,
) -> None:
    parser = runner.build_parser()
    argv = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--project-root",
        str(tmp_path / "runs"),
    ]
    args = parser.parse_args(argv)
    manifest = SimpleNamespace(
        path=tmp_path / "manifest.json",
        protocol={},
        retry_policy={},
        execution={"mystery_scheduler_knob": True},
    )
    with pytest.raises(ValueError, match="refuses to ignore"):
        runner._apply_manifest_defaults(args, manifest, parser, argv)


@pytest.mark.parametrize(
    ("retry_policy", "message"),
    [
        (
            {"handler_budgets": {"SCFConverganceHandler": 2}},
            "unknown retry handlers",
        ),
        (
            {"action_budgets": {"SCFConvergenceHandler": 2}},
            "KnownHandler:known_action_type",
        ),
        (
            {
                "action_budgets": {
                    "SCFConvergenceHandler:increase_scf_iteratons": 2
                }
            },
            "unknown retry actions",
        ),
    ],
)
def test_manifest_retry_budget_typos_fail_preflight(
    tmp_path: Path,
    retry_policy,
    message: str,
) -> None:
    parser = runner.build_parser()
    argv = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--project-root",
        str(tmp_path / "runs"),
    ]
    args = parser.parse_args(argv)
    manifest = SimpleNamespace(
        path=tmp_path / "manifest.json",
        protocol={},
        retry_policy=retry_policy,
        execution={},
    )
    with pytest.raises(ValueError, match=message):
        runner._apply_manifest_defaults(args, manifest, parser, argv)


def test_manifest_accepts_known_retry_budget_keys(tmp_path: Path) -> None:
    parser = runner.build_parser()
    argv = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--project-root",
        str(tmp_path / "runs"),
    ]
    args = parser.parse_args(argv)
    manifest = SimpleNamespace(
        path=tmp_path / "manifest.json",
        protocol={},
        retry_policy={
            "handler_budgets": {"SCFConvergenceHandler": 2},
            "action_budgets": {
                "SCFConvergenceHandler:increase_scf_iterations": 1
            },
        },
        execution={},
    )
    runner._apply_manifest_defaults(args, manifest, parser, argv)

    assert args.manifest_handler_budgets == {"SCFConvergenceHandler": 2}
    assert args.manifest_action_budgets == {
        "SCFConvergenceHandler:increase_scf_iterations": 1
    }
