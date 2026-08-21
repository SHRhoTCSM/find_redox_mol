from __future__ import annotations

import json
from pathlib import Path

import pytest

from collect_direct_solvation_results import (
    _active_frequency_pointer_summary,
    _pending_common_reference_recompute,
    _retry_history,
    collect,
)
from direct_solvation_retry import file_sha256
from direct_solvation_metadata import METADATA_SCHEMA, load_workflow_manifest


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _metadata(tmp_path: Path, tag: str) -> Path:
    xyz = tmp_path / f"{tag}.xyz"
    xyz.write_text("2\ncluster\nLi 0 0 0\nO 2 0 0\n", encoding="utf-8")
    path = tmp_path / f"{tag}.metadata.json"
    _write(
        path,
        {
            "schema_version": METADATA_SCHEMA,
            "tag": tag,
            "xyz_path": str(xyz),
            "reference_charge": 1,
            "reference_spin": 0,
            "reduction": {"charge": 0, "spin": 1},
            "oxidation": {"charge": 2, "spin": 1},
            "fragments": [
                {"fragment_id": "li1", "atom_indices": [0]},
                {"fragment_id": "solvent1", "atom_indices": [1]},
            ],
        },
    )
    return path


def _manifest(tmp_path: Path, tags: list[str]) -> Path:
    jobs = []
    for index, tag in enumerate(tags, start=1):
        jobs.append(
            {
                "case_id": "caseA",
                "conformer_id": f"conf{index:02d}",
                "tag": tag,
                "metadata_json": str(_metadata(tmp_path, tag)),
                "directions": ["reduction"],
            }
        )
    path = tmp_path / "manifest.json"
    _write(
        path,
        {
            "schema_version": "direct-solution-manifest-v1",
            "workflow_id": "test",
            "jobs": jobs,
        },
    )
    return path


def _success_artifacts(root: Path, tag: str, reference: float, target: float) -> None:
    method = {
        "xc": "wb97x-d3bj",
        "basis": "def2-tzvpd",
        "phase": "implicit_solution",
        "solvent_model": "pcm",
    }
    metadata_candidates = [
        ancestor / f"{tag}.metadata.json" for ancestor in (root, *root.parents)
    ]
    metadata_path = next(path for path in metadata_candidates if path.is_file())
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    xyz_path = Path(metadata["xyz_path"]).expanduser().resolve()
    stage1_path = root / "results_stage1" / "json" / f"{tag}.opt_q.json"
    _write(
        stage1_path,
        {
            "stage": "stage1_optimize_reference_q",
            "tag": tag,
            "status": "success",
            "input_metadata_json": str(metadata_path.resolve()),
            "input_metadata_sha256": file_sha256(metadata_path),
            "input_xyz_path": str(xyz_path),
            "input_xyz_sha256": file_sha256(xyz_path),
        },
    )


    stage2_path = root / "results_stage2" / "json" / f"{tag}.frontier_q.json"
    _write(
        stage2_path,
        {
            "stage": "stage2_frontier_screen_q",
            "tag": tag,
            "status": "success",
            "input_opt_json": str(stage1_path.resolve()),
            "input_opt_json_sha256": file_sha256(stage1_path),
            "reference_energy_hartree": reference,
            "reference_state": {"charge": 1, "spin": 0},
            "reference_energy_method": method,
            "reference_energy_method_signature": "high",
        },
    )
    stage4_path = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    _write(
        stage4_path,
        {
            "schema_version": 2,
            "stage": "stage4_adiabatic_relaxation",
            "tag": tag,
            "status": "success",
            "direction": "reduction",
            "input_frontier_json": str(stage2_path.resolve()),
            "input_frontier_json_sha256": file_sha256(stage2_path),
            "reference_state": {"charge": 1, "spin": 0},
            "target_state": {"charge": 0, "spin": 1},
            "reference_energy_reused_from_stage2": True,
            "reference_energy_hartree": reference,
            "target_relaxed_energy_hartree": target,
            "final_energy_method": method,
            "final_energy_method_signature": "high",
        },
    )
    calibration = {
        "equation_id": "test",
        "direction_multiplier": -1.0,
        "electron_count": 1,
        "absolute_reference_potential_V": 1.4,
    }
    _write(
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json",
        {
            "schema_version": 2,
            "stage": "stage5_direct_solution_thermochemistry",
            "tag": tag,
            "status": "success",
            "direction": "reduction",
            "input_frontier_json": str(stage2_path.resolve()),
            "input_frontier_json_sha256": file_sha256(stage2_path),
            "reaction_definition": "target_minus_reference",
            "temperature_K": 298.15,
            "thermal_phase": "pcm",
            "phase": "implicit_solution",
            "high_level_method_signature": "high",
            "thermal_method_signature": "low",
            "reference_profile_signature": "profile",
            "reference_electrode_calibration": calibration,
            "input_adiabatic_json": str(stage4_path.resolve()),
            "input_adiabatic_json_sha256": file_sha256(stage4_path),
            "state_gibbs_components": {
                "rrho": {
                    "reference_gibbs_hartree": reference + 0.02,
                    "target_gibbs_hartree": target + 0.02,
                },
                "qrrho": {
                    "reference_gibbs_hartree": reference + 0.01,
                    "target_gibbs_hartree": target + 0.01,
                }
            },
        },
    )


def _terminal_retry_state(
    root: Path,
    tag: str,
    *,
    stage: int,
    status: str,
) -> None:
    names = {
        1: ("stage1_optimize_reference_q", "reference_q"),
        2: ("stage2_frontier_screen_q", "reference_q_final_energy"),
        4: ("stage4_adiabatic_relaxation", "reduction_target"),
        5: ("stage5_direct_solution_thermochemistry", "reduction_thermochemistry"),
    }
    stage_name, state_id = names[stage]
    attempt_dir = (
        root
        / "retry_engine"
        / stage_name
        / state_id
        / "generations"
        / "generation-000"
        / "attempts"
        / "attempt-000"
    )
    _write(
        attempt_dir.parent.parent / "generation.json",
        {
            "generation": 0,
            "stage": stage_name,
            "state_id": state_id,
            "metadata": {"tag": tag, "direction": "reduction"},
        },
    )
    _write(
        attempt_dir / "attempt.json",
        {
            "attempt_id": f"attempt-{stage}",
            "stage": stage_name,
            "state_id": state_id,
        },
    )
    _write(
        attempt_dir / "completion.json",
        {
            "attempt_id": f"attempt-{stage}",
            "status": "failed",
            "result_artifacts": [],
            "summary": {
                "retry_decision": {
                    "status": status,
                    "reason": f"terminal {status} regression fixture",
                }
            },
        },
    )


def _attach_fresh_radical_analysis(root: Path, tag: str, fragment_id: str) -> None:
    stage4_path = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    stage4 = json.loads(stage4_path.read_text(encoding="utf-8"))
    relaxed_xyz = root / "results_stage4" / "reduction" / "xyz" / f"{tag}.xyz"
    relaxed_xyz.parent.mkdir(parents=True, exist_ok=True)
    relaxed_xyz.write_text("2\nrelaxed\nLi 0 0 0\nO 2 0 0\n", encoding="utf-8")
    analysis_root = root / "results_stage4" / "reduction" / "radical_analysis"
    spin_cube = analysis_root / "cube" / f"{tag}.spin.cube"
    somo_cube = analysis_root / "cube" / f"{tag}.somo.cube"
    spin_cube.parent.mkdir(parents=True, exist_ok=True)
    spin_cube.write_text("spin", encoding="utf-8")
    somo_cube.write_text("somo", encoding="utf-8")
    analysis_path = analysis_root / "json" / f"{tag}.radical_analysis.json"
    assignment = {
        "classification": "localized",
        "dominant_radical_fragment": {"fragment_id": fragment_id},
    }
    geometry_sha = file_sha256(relaxed_xyz)
    _write(
        analysis_path,
        {
            "stage": "radical_fragment_analysis",
            "status": "success",
            "tag": tag,
            "direction": "reduction",
            "xyz_path": str(relaxed_xyz.resolve()),
            "radical_fragment_assignment": assignment,
            "dominant_radical_fragment": assignment["dominant_radical_fragment"],
            "spin_density_cube": {"status": "written", "path": str(spin_cube)},
            "somo_cubes": [{"status": "written", "path": str(somo_cube)}],
            "provenance": {
                "method_signature": stage4["final_energy_method_signature"],
                "relaxed_geometry_sha256": geometry_sha,
                "input_frontier_json_sha256": stage4["input_frontier_json_sha256"],
                "target_state": stage4["target_state"],
            },
        },
    )
    stage4.update(
        {
            "relaxed_xyz_path": str(relaxed_xyz.resolve()),
            "relaxed_geometry_sha256": geometry_sha,
            "radical_analysis_requested": True,
            "radical_analysis": {
                "status": "success",
                "analysis_json_path": str(analysis_path.resolve()),
                "classification": "localized",
                "dominant_radical_fragment": {"fragment_id": fragment_id},
            },
        }
    )
    _write(stage4_path, stage4)
    stage5_path = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    stage5 = json.loads(stage5_path.read_text(encoding="utf-8"))
    stage5["input_adiabatic_json_sha256"] = file_sha256(stage4_path)
    _write(stage5_path, stage5)


def test_independent_state_minima_may_select_different_conformers(tmp_path: Path) -> None:
    tags = ["caseA_conf01", "caseA_conf02"]
    manifest = _manifest(tmp_path, tags)
    project = tmp_path / "run"
    _success_artifacts(project / "jobs" / tags[0], tags[0], -100.0, -99.0)
    _success_artifacts(project / "jobs" / tags[1], tags[1], -99.5, -100.5)
    result = collect(manifest, project)
    minimum = result["case_minima"][0]["models"]["electronic"]
    assert minimum["reference_selected_tag"] == tags[0]
    assert minimum["target_selected_tag"] == tags[1]
    assert minimum["reaction_delta_eV"] == pytest.approx(-0.5 * 27.211386245988)


def test_failed_stage_error_is_preserved(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _write(
        root / "results_stage1" / "json" / f"{tag}.opt_q.json",
        {
            "stage": "stage1_optimize_reference_q",
            "tag": tag,
            "status": "failed",
            "error": {"type": "SCFConvergenceError", "message": "not converged"},
        },
    )
    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["failure_stage"] == 1
    assert row["failure_type"] == "SCFConvergenceError"
    assert result["failure_count"] == 1


def test_terminal_retry_outcome_blocks_a_stale_canonical_success(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    root = project / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    _terminal_retry_state(root, tag, stage=4, status="exhausted")

    result = collect(manifest, project)
    row = result["rows"][0]
    assert row["status"] == "failed"
    assert row["stage4_status"] == "exhausted"
    assert row["target_electronic_hartree"] is None
    assert row["electronic_provenance_error"] == (
        "stage4_terminal_or_policy_status_exhausted"
    )
    assert row["failure_kind"] == "exhausted"
    assert row["terminal_stage_outcomes"]["4"]["source"] == "immutable_retry_state"
    assert "electronic" not in result["case_minima"][0]["models"]


def test_latest_runner_blocked_outcome_is_used_when_no_retry_tree_exists(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    root = project / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage4 = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    _write(
        root / "pipeline" / "latest_job_summary.json",
        {
            "case_id": "caseA",
            "conformer_id": "conf01",
            "tag": tag,
            "job_root": str(root.resolve()),
            "directions": {
                "reduction": {
                    "status": "failed",
                    "stages": {
                        "stage4": {
                            "status": "blocked",
                            "result_json": str(stage4.resolve()),
                            "decision": {
                                "status": "blocked",
                                "reason": "electronic-state guesses exhausted",
                            },
                        }
                    },
                }
            },
        },
    )

    row = collect(manifest, project)["rows"][0]
    assert row["status"] == "failed"
    assert row["stage4_status"] == "blocked"
    assert row["terminal_stage_outcomes"]["4"]["source"] == "latest_job_summary"


def test_electronic_state_policy_revalidates_fresh_radical_artifacts(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    root = project / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    _attach_fresh_radical_analysis(root, tag, "li1")
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_payload["jobs"][0]["electronic_state_policy"] = {
        "reduction": {
            "allowed_classifications": ["localized"],
            "allowed_dominant_fragment_ids": ["li1"],
        }
    }
    _write(manifest, manifest_payload)

    accepted = collect(manifest, project)["rows"][0]
    assert accepted["status"] == "success"
    assert accepted["electronic_state_policy_validation"]["status"] == "success"

    manifest_payload["jobs"][0]["electronic_state_policy"]["reduction"][
        "allowed_dominant_fragment_ids"
    ] = ["solvent1"]
    _write(manifest, manifest_payload)
    rejected = collect(manifest, project)["rows"][0]
    assert rejected["status"] == "failed"
    assert rejected["stage4_status"] == "electronic_state_rejected"
    assert rejected["target_electronic_hartree"] is None
    assert rejected["electronic_provenance_error"] == (
        "stage4_terminal_or_policy_status_electronic_state_rejected"
    )
    assert rejected["electronic_state_policy_validation"]["dominant_fragment_id"] == "li1"


def test_collector_follows_frequency_recovery_pointer_and_reports_retry_history(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    branch = root / "frequency_recovery" / "reduction" / "mode_0000_plus"
    _success_artifacts(branch, tag, -100.0, -100.5)
    active_paths = {
        "1": str(branch / "results_stage1" / "json" / f"{tag}.opt_q.json"),
        "2": str(branch / "results_stage2" / "json" / f"{tag}.frontier_q.json"),
        "4": str(
            branch
            / "results_stage4"
            / "reduction"
            / "json"
            / f"{tag}.adiabatic_reduction.json"
        ),
        "5": str(
            branch
            / "results_stage5"
            / "reduction"
            / "json"
            / f"{tag}.direct_solution_reduction.json"
        ),
    }
    active = {
        "status": "selected_frequency_recovery",
        "tag": tag,
        "direction": "reduction",
        "stage_result_sha256": {
            stage: file_sha256(Path(path)) for stage, path in active_paths.items()
        },
        "stage_result_paths": {
            **active_paths,
        },
        "both_signs_succeeded": False,
        "partial_sign_success": True,
        "minimum_not_guaranteed": True,
        "sign_outcomes": {
            "plus": {"status": "success"},
            "minus": {"status": "failed"},
        },
    }
    _write(root / "pipeline" / "active_paths.reduction.json", active)
    correction = {
        "action": {
            "handler": "FrequencyFlatteningHandler",
            "action_type": "frequency_flatten_from_mode_displacements",
        }
    }
    retry_generation = (
        branch
        / "retry_engine"
        / "stage5_direct_solution_thermochemistry"
        / "reduction_thermochemistry"
        / "generations"
        / "generation-000"
    )
    _write(
        retry_generation / "corrections" / "correction-000.json",
        correction,
    )
    _write(
        retry_generation / "generation.json",
        {
            "generation": 0,
            "stage": "stage5_direct_solution_thermochemistry",
            "state_id": "reduction_thermochemistry",
            "metadata": {"tag": tag, "direction": "reduction"},
        },
    )
    attempt_dir = retry_generation / "attempts" / "attempt-000"
    _write(
        attempt_dir / "attempt.json",
        {
            "attempt_id": "attempt-example",
            "stage": "stage5_direct_solution_thermochemistry",
            "state_id": "reduction_thermochemistry",
            "metadata": {"direction": "reduction"},
        },
    )
    selected_stage5 = Path(active_paths["5"])
    snapshot = attempt_dir / "stage_result.json"
    _write(snapshot, json.loads(selected_stage5.read_text(encoding="utf-8")))
    assert file_sha256(snapshot) == file_sha256(selected_stage5)
    _write(
        attempt_dir / "completion.json",
        {
            "attempt_id": "attempt-example",
            "status": "success",
            "result_artifacts": [
                {
                    "role": "stage_result",
                    "path": str(snapshot.resolve()),
                    "sha256": file_sha256(snapshot),
                }
            ],
            "summary": {"returncode": 0},
        },
    )

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["status"] == "success"
    assert row["retry_attempt_count"] == 1
    assert row["retry_correction_count"] == 1
    assert row["retry_handler_counts"] == {"FrequencyFlatteningHandler": 1}
    assert row["frequency_recovery_partial_sign_success"] is True
    assert row["frequency_recovery_minimum_not_guaranteed"] is True
    minimum = result["case_minima"][0]["models"]["electronic"]
    assert minimum["reaction_delta_eV"] == pytest.approx(-0.5 * 27.211386245988)
    assert result["case_minima"][0]["sampled_minimum_not_guaranteed"] is True
    assert result["case_minima"][0]["incomplete_frequency_recovery_tags"] == [tag]


def test_linked_hessian_pointer_authenticates_sources_and_reports_cycle_counts(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    root = project / "jobs" / tag
    branch = root / "frequency_recovery" / "reduction" / "linked_cycle_001"
    _success_artifacts(branch, tag, -100.0, -100.5)
    active_paths = {
        "1": str(branch / "results_stage1" / "json" / f"{tag}.opt_q.json"),
        "2": str(branch / "results_stage2" / "json" / f"{tag}.frontier_q.json"),
        "4": str(
            branch
            / "results_stage4"
            / "reduction"
            / "json"
            / f"{tag}.adiabatic_reduction.json"
        ),
        "5": str(
            branch
            / "results_stage5"
            / "reduction"
            / "json"
            / f"{tag}.direct_solution_reduction.json"
        ),
    }
    artifact = branch / "results_stage4" / "reduction" / "hessian" / "exact.txt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("1.0\n", encoding="utf-8")
    diagnostic_npz = (
        branch
        / "results_stage5"
        / "reduction"
        / "frequency_diagnostics"
        / "imaginary.npz"
    )
    diagnostic_npz.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_npz.write_bytes(b"authenticated-stage5-hessian")
    diagnostic_json = diagnostic_npz.with_suffix(".json")
    _write(
        diagnostic_json,
        {
            "diagnostic_array_artifact": {
                "path": str(diagnostic_npz.resolve()),
                "sha256": file_sha256(diagnostic_npz),
            }
        },
    )
    _write(
        root / "pipeline" / "active_paths.reduction.json",
        {
            "status": "selected_frequency_recovery",
            "tag": tag,
            "direction": "reduction",
            "minimum_validated": True,
            "exact_hessian_status": "success",
            "exact_hessian_proof": {
                "mode": "linked_stage5_exact_hessian",
                "source_artifact": {
                    "diagnostic_json_path": str(diagnostic_json.resolve()),
                    "diagnostic_json_sha256": file_sha256(diagnostic_json),
                    "diagnostic_npz_path": str(diagnostic_npz.resolve()),
                    "diagnostic_npz_sha256": file_sha256(diagnostic_npz),
                    "array_name": "hessian_hartree_per_bohr2",
                },
                "artifact": {
                    "path": str(artifact.resolve()),
                    "sha256": file_sha256(artifact),
                },
            },
            "linked_hessian_cycle_limit": 10,
            "linked_hessian_cycles_used": 3,
            "stage_result_paths": active_paths,
            "stage_result_sha256": {
                stage: file_sha256(Path(path))
                for stage, path in active_paths.items()
            },
        },
    )

    result = collect(manifest, project)
    row = result["rows"][0]
    assert row["frequency_recovery_linked_hessian_cycle_limit"] == 10
    assert row["frequency_recovery_linked_hessian_cycles_used"] == 3
    assert result["case_minima"][0][
        "frequency_recovery_linked_hessian_cycle_limit_by_tag"
    ] == {tag: 10}
    assert result["case_minima"][0][
        "frequency_recovery_linked_hessian_cycles_used_by_tag"
    ] == {tag: 3}

    diagnostic_npz.write_bytes(b"tampered-stage5-hessian")
    assert _active_frequency_pointer_summary(root, tag, "reduction") == {}


def test_retry_history_counts_shared_reference_attempt_for_each_direction(
    tmp_path: Path,
) -> None:
    root = tmp_path / "job"
    attempt_path = (
        root
        / "retry_engine"
        / "stage1_optimize_reference_q"
        / "reference_q"
        / "generations"
        / "generation-000"
        / "attempts"
        / "attempt-000"
        / "attempt.json"
    )
    _write(
        attempt_path,
        {
            "attempt_id": "shared-reference",
            "stage": "stage1_optimize_reference_q",
            "state_id": "reference_q",
            "metadata": {"direction": "reduction"},
        },
    )
    assert _retry_history(root, "reduction")["attempt_count"] == 1
    assert _retry_history(root, "oxidation")["attempt_count"] == 1


def test_stale_stage5_upstream_hash_is_excluded_from_thermal_minima(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage4 = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    payload = json.loads(stage4.read_text(encoding="utf-8"))
    payload["post_stage5_change"] = True
    _write(stage4, payload)

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["stage5_status"] == "stale_upstream"
    assert row["stage5_provenance_error"] == "stage5_stage4_hash_mismatch"
    assert "qrrho" not in result["case_minima"][0]["models"]


def test_stage2_must_bind_exact_selected_stage1(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage1 = root / "results_stage1" / "json" / f"{tag}.opt_q.json"
    payload = json.loads(stage1.read_text(encoding="utf-8"))
    payload["changed_after_stage2"] = True
    _write(stage1, payload)

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["status"] == "failed"
    assert row["stage2_status"] == "stale_upstream"
    assert row["stage2_provenance_error"] == "stage2_stage1_hash_mismatch"
    assert row["electronic_provenance_error"] == "stage2_stage1_hash_mismatch"
    assert row["stage5_status"] == "stale_upstream"
    assert row["reference_electronic_hartree"] is None
    assert row["target_electronic_hartree"] is None


def test_frequency_pointer_requires_matching_identity_and_hashes(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    branch = root / "frequency_recovery" / "reduction" / "mode_0000_plus"
    _success_artifacts(branch, tag, -100.0, -100.5)
    stage5 = (
        branch
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    _write(
        root / "pipeline" / "active_paths.reduction.json",
        {
            "status": "selected_frequency_recovery",
            "tag": "different_tag",
            "direction": "reduction",
            "stage_result_paths": {"5": str(stage5)},
            "stage_result_sha256": {"5": file_sha256(stage5)},
        },
    )

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["stage5_status"] == "missing"
    assert row["status"] == "failed"


def test_pending_common_reference_pointer_is_never_reported_success(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    branch = root / "frequency_recovery" / "new_reference"
    _success_artifacts(branch, tag, -100.0, -100.5)
    active_paths = {
        "1": str(branch / "results_stage1" / "json" / f"{tag}.opt_q.json"),
        "2": str(branch / "results_stage2" / "json" / f"{tag}.frontier_q.json"),
        "4": str(
            branch
            / "results_stage4"
            / "reduction"
            / "json"
            / f"{tag}.adiabatic_reduction.json"
        ),
        "5": str(
            branch
            / "results_stage5"
            / "reduction"
            / "json"
            / f"{tag}.direct_solution_reduction.json"
        ),
    }
    _write(
        root / "pipeline" / "active_paths.reduction.json",
        {
            "status": "selected_frequency_recovery",
            "tag": tag,
            "direction": "reduction",
            "selection_policy": "new_common_reference_pending_direction_recompute",
            "stage_result_paths": active_paths,
            "stage_result_sha256": {
                stage: file_sha256(Path(path)) for stage, path in active_paths.items()
            },
        },
    )

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["status"] == "failed"
    assert row["pending_common_reference_recompute"] is True
    assert row["stage4_status"] == "stale_upstream"
    assert row["stage5_status"] == "stale_upstream"
    assert row["stage5_provenance_error"] == (
        "new_common_reference_pending_direction_recompute"
    )
    pointer_path = root / "pipeline" / "active_paths.reduction.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["downstream_paths_sanitized"] = True
    pointer["stage_result_sha256"] = {
        stage: checksum
        for stage, checksum in pointer["stage_result_sha256"].items()
        if stage in {"1", "2"}
    }
    _write(pointer_path, pointer)
    assert _pending_common_reference_recompute(root, tag, "reduction")

    pointer["stage_result_sha256"]["2"] = "0" * 64
    _write(pointer_path, pointer)
    assert not _pending_common_reference_recompute(root, tag, "reduction")


def test_stage4_only_collection_does_not_treat_stage5_as_a_failure(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage5 = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    stage5.unlink()

    result = collect(manifest, tmp_path / "run", expect_stage5=False)
    row = result["rows"][0]
    assert row["status"] == "success"
    assert row["stage5_status"] == "not_requested"
    assert result["failure_count"] == 0
    assert result["case_minima"][0]["status"] == "success"
    assert "electronic" in result["case_minima"][0]["models"]


def test_stage4_only_collection_rejects_stale_electronic_chain(tmp_path: Path) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage4 = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    payload = json.loads(stage4.read_text(encoding="utf-8"))
    payload["input_frontier_json_sha256"] = "0" * 64
    _write(stage4, payload)

    result = collect(manifest, tmp_path / "run", expect_stage5=False)
    row = result["rows"][0]
    assert row["status"] == "failed"
    assert row["stage4_status"] == "stale_upstream"
    assert row["electronic_provenance_error"] == "stage4_stage2_hash_mismatch"
    assert "electronic" not in result["case_minima"][0]["models"]


def test_invalid_stage5_calibration_is_a_failed_row_not_collector_crash(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage5 = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    payload = json.loads(stage5.read_text(encoding="utf-8"))
    payload.pop("reference_electrode_calibration")
    _write(stage5, payload)

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert row["status"] == "failed"
    assert row["stage5_status"] == "invalid_contract"
    assert "lacks calibration" in row["stage5_contract_error"]


def test_missing_requested_thermal_model_is_a_failed_stage5_row(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    root = tmp_path / "run" / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage5 = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    payload = json.loads(stage5.read_text(encoding="utf-8"))
    payload["state_gibbs_components"].pop("rrho")
    _write(stage5, payload)

    result = collect(manifest, tmp_path / "run")
    row = result["rows"][0]
    assert result["expected_thermal_models"] == ["rrho", "qrrho"]
    assert row["status"] == "failed"
    assert row["stage5_status"] == "invalid_thermal_payload"
    assert "rrho" in row["stage5_thermal_error"]


def test_matching_resolved_run_summary_controls_expected_thermal_model(
    tmp_path: Path,
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    root = project / "jobs" / tag
    _success_artifacts(root, tag, -100.0, -100.5)
    stage5 = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    payload = json.loads(stage5.read_text(encoding="utf-8"))
    payload["state_gibbs_components"].pop("rrho")
    _write(stage5, payload)
    _write(
        project / "pipeline" / "latest_run_summary.json",
        {
            "schema_version": "direct-solution-run-summary-v1",
            "manifest": load_workflow_manifest(manifest).as_dict(),
            "manifest_file_sha256": file_sha256(manifest),
            "protocol": {"run_stage5": True, "thermal_model": "qrrho"},
        },
    )

    result = collect(manifest, project)
    assert result["expected_thermal_models"] == ["qrrho"]
    assert result["rows"][0]["status"] == "success"

    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_payload["execution"] = {"max_parallel": 2}
    manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
    stale_summary_result = collect(manifest, project)
    assert stale_summary_result["expected_thermal_models"] == ["rrho", "qrrho"]
    assert stale_summary_result["rows"][0]["status"] == "failed"


def test_cross_conformer_contract_mismatch_is_reported_without_crashing(
    tmp_path: Path,
) -> None:
    tags = ["caseA_conf01", "caseA_conf02"]
    manifest = _manifest(tmp_path, tags)
    project = tmp_path / "run"
    for index, tag in enumerate(tags):
        _success_artifacts(
            project / "jobs" / tag,
            tag,
            -100.0 + index,
            -100.5 + index,
        )
    root = project / "jobs" / tags[1]
    stage2 = root / "results_stage2" / "json" / f"{tags[1]}.frontier_q.json"
    stage4 = (
        root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tags[1]}.adiabatic_reduction.json"
    )
    stage5 = (
        root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tags[1]}.direct_solution_reduction.json"
    )
    stage2_data = json.loads(stage2.read_text(encoding="utf-8"))
    stage2_data["reference_energy_method"] = {
        **stage2_data["reference_energy_method"],
        "basis": "different-basis",
    }
    stage2_data["reference_energy_method_signature"] = "different-high"
    _write(stage2, stage2_data)
    stage4_data = json.loads(stage4.read_text(encoding="utf-8"))
    stage4_data["input_frontier_json_sha256"] = file_sha256(stage2)
    stage4_data["final_energy_method"] = dict(
        stage2_data["reference_energy_method"]
    )
    stage4_data["final_energy_method_signature"] = "different-high"
    _write(stage4, stage4_data)
    stage5_data = json.loads(stage5.read_text(encoding="utf-8"))
    stage5_data["input_frontier_json_sha256"] = file_sha256(stage2)
    stage5_data["input_adiabatic_json_sha256"] = file_sha256(stage4)
    stage5_data["high_level_method_signature"] = "different-high"
    _write(stage5, stage5_data)

    result = collect(manifest, project)
    case = result["case_minima"][0]
    assert case["status"] == "contract_mismatch"
    assert case["sampled_minimum_not_guaranteed"] is True
    assert case["aggregation_errors"]
    assert result["case_failure_count"] == 1


@pytest.mark.parametrize(
    ("source", "expected_error"),
    (
        ("metadata", "stage1_input_metadata_hash_mismatch"),
        ("xyz", "stage1_input_xyz_hash_mismatch"),
    ),
)
def test_stage1_is_bound_to_current_manifest_metadata_and_xyz(
    tmp_path: Path, source: str, expected_error: str
) -> None:
    tag = "caseA_conf01"
    manifest = _manifest(tmp_path, [tag])
    project = tmp_path / "run"
    _success_artifacts(project / "jobs" / tag, tag, -100.0, -100.5)
    assert collect(manifest, project)["rows"][0]["status"] == "success"

    metadata_path = tmp_path / f"{tag}.metadata.json"
    if source == "metadata":
        metadata_path.write_text(
            metadata_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        xyz_path = Path(metadata["xyz_path"])
        xyz_path.write_text(
            xyz_path.read_text(encoding="utf-8").replace("cluster", "cluster changed"),
            encoding="utf-8",
        )

    row = collect(manifest, project)["rows"][0]
    assert row["status"] == "failed"
    assert row["stage1_status"] == "stale_upstream"
    assert row["stage1_input_provenance_error"] == expected_error
    assert row["reference_electronic_hartree"] is None
