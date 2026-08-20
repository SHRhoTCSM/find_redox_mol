from __future__ import annotations

import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import collect_liec_n_pcm_results as collect  # noqa: E402


def test_liec_table4_benchmark_is_reduction_only() -> None:
    assert collect._benchmark_case_id(1, "reduction") == "pcm_smd_liec1_cpcm"
    assert collect._benchmark_case_id(1, "oxidation") is None


def test_load_benchmark_rows_accepts_utf8_bom(tmp_path: Path) -> None:
    benchmark_csv = tmp_path / "benchmark_cases.csv"
    benchmark_csv.write_text(
        "row_id,case_id,observable_variant,reference_value,source_doi,audit_note\n"
        "pcm_smd_liec1_cpcm,pcm_smd_liec1,CPCM,0.58,example-doi,note\n",
        encoding="utf-8-sig",
    )

    rows = collect._load_benchmark_rows(benchmark_csv)

    assert set(rows) == {"pcm_smd_liec1_cpcm"}
    assert rows["pcm_smd_liec1_cpcm"]["reference_value"] == "0.58"


def test_load_benchmark_rows_reports_missing_row_id_header(tmp_path: Path) -> None:
    benchmark_csv = tmp_path / "benchmark_cases.csv"
    benchmark_csv.write_text(
        "case_id,reference_value\npcm_smd_liec1,0.58\n",
        encoding="utf-8",
    )

    try:
        collect._load_benchmark_rows(benchmark_csv)
    except ValueError as exc:
        assert "must contain a row_id column" in str(exc)
    else:
        raise AssertionError("Missing row_id header was not rejected")


def _write_result(path: Path, tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tag": tag, "status": "success"}), encoding="utf-8")


def _write_authenticated_chain(
    root: Path, tag: str, direction: str = "reduction"
) -> dict[str, Path]:
    xyz_path = root / "input.xyz"
    stage1_path = root / "results_stage1" / "json" / f"{tag}.opt_q.json"
    stage2_path = root / "results_stage2" / "json" / f"{tag}.frontier_q.json"
    stage4_path = (
        root
        / "results_stage4"
        / direction
        / "json"
        / f"{tag}.adiabatic_{direction}.json"
    )
    stage5_path = (
        root
        / "results_stage5"
        / direction
        / "json"
        / f"{tag}.direct_solution_{direction}.json"
    )
    xyz_path.parent.mkdir(parents=True, exist_ok=True)
    xyz_path.write_text("1\nfixture\nLi 0 0 0\n", encoding="utf-8")
    stage1_path.parent.mkdir(parents=True, exist_ok=True)
    stage1_path.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "status": "success",
                "tag": tag,
                "input_xyz_path": str(xyz_path),
                "input_xyz_sha256": collect._file_sha256(xyz_path),
            }
        ),
        encoding="utf-8",
    )
    stage2_path.parent.mkdir(parents=True, exist_ok=True)
    stage2_path.write_text(
        json.dumps(
            {
                "stage": "stage2_frontier_screen_q",
                "status": "success",
                "tag": tag,
                "input_opt_json": str(stage1_path),
                "input_opt_json_sha256": collect._file_sha256(stage1_path),
            }
        ),
        encoding="utf-8",
    )
    stage4_path.parent.mkdir(parents=True, exist_ok=True)
    stage4_path.write_text(
        json.dumps(
            {
                "stage": "stage4_adiabatic_relaxation",
                "status": "success",
                "tag": tag,
                "direction": direction,
                "input_frontier_json": str(stage2_path),
                "input_frontier_json_sha256": collect._file_sha256(stage2_path),
            }
        ),
        encoding="utf-8",
    )
    stage5_path.parent.mkdir(parents=True, exist_ok=True)
    stage5_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "stage": "stage5_direct_solution_thermochemistry",
                "status": "success",
                "tag": tag,
                "direction": direction,
                "input_frontier_json": str(stage2_path),
                "input_frontier_json_sha256": collect._file_sha256(stage2_path),
                "input_adiabatic_json": str(stage4_path),
                "input_adiabatic_json_sha256": collect._file_sha256(stage4_path),
            }
        ),
        encoding="utf-8",
    )
    return {1: stage1_path, 2: stage2_path, 4: stage4_path, 5: stage5_path}


def _write_stage_result(
    job_root: Path,
    stage: str,
    tag: str,
    *,
    status: str = "success",
    direction: str = "reduction",
    error: dict | None = None,
) -> Path:
    paths = collect._blocking_stage_paths(job_root, tag, direction)
    path, recorded_stage = paths[stage]
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "stage": recorded_stage,
        "tag": tag,
        "status": status,
    }
    if stage in ("stage4", "stage5"):
        payload["direction"] = direction
    if error is not None:
        payload["error"] = error
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_pipeline_diagnostics_exposes_stage5_failure(tmp_path: Path) -> None:
    tag = "LiEC2_conf01"
    for stage in ("stage1", "stage2", "stage4"):
        _write_stage_result(tmp_path, stage, tag)
    failed = _write_stage_result(
        tmp_path,
        "stage5",
        tag,
        status="failed",
        error={
            "type": "ImaginaryFrequencyError",
            "message": "target failed the imaginary-frequency hard gate",
            "traceback": "line1\nline2",
            "imaginary_frequency": {
                "state_label": "reduction_q_minus_1",
                "classification": "fail_not_minimum",
                "gate_reason": "negative_projected_vibrational_frequency",
                "negative_frequencies_cm1": [-68.9],
                "diagnostic_json_path": "/tmp/frequency.json",
                "diagnostic_npz_path": "/tmp/frequency.npz",
                "displaced_seed_xyz": [
                    {
                        "mode_number_one_based": 1,
                        "plus_xyz_path": "/tmp/plus.xyz",
                        "minus_xyz_path": "/tmp/minus.xyz",
                    }
                ],
            },
        },
    )
    (tmp_path / "run.log").write_text(
        "[n=2] stage5 direct_solution_thermochemistry\nRuntimeError\n",
        encoding="utf-8",
    )

    diagnostic = collect._pipeline_failure_diagnostics(
        tmp_path, tag, "reduction", "failed"
    )

    assert diagnostic["failure_stage"] == "stage5"
    assert diagnostic["failure_category"] == "imaginary_frequency_gate"
    assert diagnostic["failure_error_message"].startswith("target failed")
    assert diagnostic["failure_result_json"] == str(failed.resolve())
    assert diagnostic["failure_state_label"] == "reduction_q_minus_1"
    assert diagnostic["failure_min_frequency_cm1"] == -68.9
    assert diagnostic["failure_imaginary_frequency_classification"] == (
        "fail_not_minimum"
    )
    assert diagnostic["failure_frequency_gate_reason"] == (
        "negative_projected_vibrational_frequency"
    )
    assert diagnostic["failure_frequency_diagnostic_json"] == "/tmp/frequency.json"
    assert diagnostic["failure_displaced_seed_xyz"][0]["plus_xyz_path"] == (
        "/tmp/plus.xyz"
    )

    malformed = json.loads(failed.read_text(encoding="utf-8"))
    malformed["error"]["imaginary_frequency"]["nonpositive_frequencies_cm1"] = [
        "not-a-number",
        10**400,
    ]
    malformed["error"]["imaginary_frequency"]["displaced_seed_xyz"] = 7
    failed.write_text(json.dumps(malformed), encoding="utf-8")
    diagnostic = collect._pipeline_failure_diagnostics(
        tmp_path, tag, "reduction", "failed"
    )
    assert diagnostic["failure_min_frequency_cm1"] is None
    assert diagnostic["failure_displaced_seed_xyz"] == []


def test_failure_category_recognizes_rrho_positive_frequency_message() -> None:
    category = collect._failure_category(
        "RuntimeError",
        "RRHO/qRRHO requires strictly positive projected vibrational frequencies",
        [],
    )

    assert category == "imaginary_frequency_gate"

    structured_category = collect._failure_category(
        "ImaginaryFrequencyError",
        "reference_q failed the non-positive-frequency hard gate",
        [],
    )
    assert structured_category == "imaginary_frequency_gate"


def test_geometry_maxsteps_is_not_mislabeled_by_incidental_scf_log() -> None:
    category = collect._failure_category(
        "RuntimeError",
        "Geometry optimization did not converge within 100 steps",
        ["converged SCF energy = -100.0", "SCF cycle 50"],
    )

    assert category == "geometry_optimization"


def test_pipeline_diagnostics_preserves_geometry_scf_context(tmp_path: Path) -> None:
    tag = "LiEC4_conf01"
    for stage in ("stage1", "stage2"):
        _write_stage_result(tmp_path, stage, tag)
    _write_stage_result(
        tmp_path,
        "stage4",
        tag,
        status="failed",
        error={
            "type": "SCFConvergenceError",
            "message": "Geometry-point SCF failed after robust retry",
            "scf_context": {
                "geometry_evaluation": 7,
                "gradient_evaluated": False,
            },
            "scf_attempts": [
                {"attempt": 1, "converged": False},
                {"attempt": 2, "converged": False},
            ],
        },
    )
    (tmp_path / "run.log").write_text(
        "[n=4] stage4 adiabatic_relaxation (reduction)\nTraceback\n",
        encoding="utf-8",
    )

    diagnostic = collect._pipeline_failure_diagnostics(
        tmp_path, tag, "reduction", "no_stage5_result"
    )

    assert diagnostic["failure_stage"] == "stage4"
    assert diagnostic["failure_category"] == "scf_convergence"
    assert diagnostic["failure_scf_geometry_evaluation"] == 7
    assert diagnostic["failure_scf_attempt_count"] == 2
    assert diagnostic["failure_scf_attempts"][-1] == {
        "attempt": 2,
        "converged": False,
    }
    assert diagnostic["failure_scf_last_attempt"] == {
        "attempt": 2,
        "converged": False,
    }
    assert diagnostic["stage5_status"] == "missing"
    assert diagnostic["stage_diagnostics"]["stage5"]["blocked_by"] == "stage4"


def test_pipeline_diagnostics_uses_log_when_stage_artifact_is_missing(
    tmp_path: Path,
) -> None:
    tag = "LiEC3_conf03"
    for stage in ("stage1", "stage2"):
        _write_stage_result(tmp_path, stage, tag)
    (tmp_path / "run.log").write_text(
        "[n=3] stage4 adiabatic_relaxation (reduction)\n"
        "torch.cuda.OutOfMemoryError: CUDA out of memory\n",
        encoding="utf-8",
    )

    diagnostic = collect._pipeline_failure_diagnostics(
        tmp_path, tag, "reduction", "no_stage5_result", log_tail_lines=8
    )

    assert diagnostic["failure_stage"] == "stage4"
    assert diagnostic["failure_source"] == "run_log"
    assert diagnostic["failure_category"] == "resource_oom_or_kill"
    assert "OutOfMemoryError" in diagnostic["failure_error_message"]


def test_finds_all_multiconformer_results_and_legacy_layout(tmp_path: Path) -> None:
    for index in range(1, 4):
        tag = f"LiEC2_conf{index:02d}"
        _write_result(
            tmp_path
            / "n2"
            / f"conformer_{index:02d}"
            / "results_stage5"
            / "reduction"
            / "json"
            / f"{tag}.direct_solution_reduction.json",
            tag,
        )
    _write_result(
        tmp_path
        / "n2"
        / "results_stage5"
        / "reduction"
        / "json"
        / "legacy.direct_solution_reduction.json",
        "legacy",
    )

    matches = collect._find_stage5_jsons(tmp_path, 2, "reduction")
    assert len(matches) == 4
    assert {collect._conformer_label(path) for path in matches} == {
        "conf01",
        "conf02",
        "conf03",
        "legacy",
    }


def test_finds_generic_handler_result_and_prefers_active_frequency_branch(
    tmp_path: Path,
) -> None:
    tag = "LiEC2_conf01_source"
    manifest_path = tmp_path / "prepared_inputs" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "n": 2,
                        "conformer_index": 1,
                        "tag": tag,
                        "case_id": "LiEC2",
                        "conformer_id": "conf01",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    job_root = tmp_path / "jobs" / tag
    canonical = (
        job_root
        / "results_stage5"
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    branch = job_root / "frequency_recovery" / "reduction" / "mode_0000_plus"
    selected_paths = _write_authenticated_chain(branch, tag)
    selected = selected_paths[5]
    _write_result(canonical, tag)
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "selection_policy": "lowest_state_free_energy_among_positive_frequency_plus_minus_branches",
                "both_signs_succeeded": False,
                "partial_sign_success": True,
                "minimum_not_guaranteed": True,
                "sign_outcomes": {
                    "plus": {"status": "success"},
                    "minus": {"status": "failed"},
                },
                "stage_result_paths": {
                    str(stage): str(path) for stage, path in selected_paths.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in selected_paths.items()
                },
            }
        ),
        encoding="utf-8",
    )

    matches = collect._find_stage5_jsons(tmp_path, 2, "reduction")
    assert matches == [selected.resolve()]
    safety = collect._authenticated_active_pointer_safety(
        job_root, tag, "reduction"
    )
    assert safety["partial_sign_success"] is True
    assert safety["minimum_not_guaranteed"] is True
    assert safety["sign_outcomes"]["minus"]["status"] == "failed"
    expected = collect._expected_jobs_by_n(tmp_path)[2][tag]
    assert collect._job_root_for_result(tmp_path, 2, expected, selected) == job_root.resolve()

    pointer_payload = json.loads(pointer.read_text(encoding="utf-8"))
    pointer_payload["stage_result_sha256"]["2"] = "0" * 64
    pointer.write_text(json.dumps(pointer_payload), encoding="utf-8")
    assert collect._find_stage5_jsons(tmp_path, 2, "reduction") == [canonical.resolve()]


def test_exact_hessian_pointer_safety_requires_immutable_proof_artifact(
    tmp_path: Path,
) -> None:
    tag = "LiEC2_conf01"
    job_root = tmp_path / "jobs" / tag
    branch = job_root / "frequency_recovery" / "reduction" / "exact"
    selected_paths = _write_authenticated_chain(branch, tag)
    artifact = branch / "results_stage4" / "reduction" / "hessian" / "exact.txt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("1.0 0.0 0.0\n0.0 1.0 0.0\n0.0 0.0 1.0\n", encoding="utf-8")
    reference_artifact = branch / "results_stage1" / "hessian" / "exact.txt"
    reference_artifact.parent.mkdir(parents=True, exist_ok=True)
    reference_artifact.write_text("2.0\n", encoding="utf-8")
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "selection_policy": "exact_initial_hessian_after_displacement_exhaustion",
                "minimum_validated": True,
                "minimum_not_guaranteed": False,
                "exact_hessian_status": "success",
                "exact_hessian_correction_budget": 1,
                "exact_hessian_corrections_used": 1,
                "exact_hessian_endpoint_id": "endpoint",
                "exact_hessian_proof": {
                    "artifact": {
                        "path": str(artifact.resolve()),
                        "sha256": collect._file_sha256(artifact),
                    }
                },
                "exact_hessian_recoveries": {
                    "1": {
                        "status": "success",
                        "minimum_validated": True,
                        "affected_stage": 1,
                        "proof": {
                            "artifact": {
                                "path": str(reference_artifact.resolve()),
                                "sha256": collect._file_sha256(reference_artifact),
                            }
                        },
                    },
                    "4": {
                        "status": "success",
                        "minimum_validated": True,
                        "affected_stage": 4,
                        "proof": {
                            "artifact": {
                                "path": str(artifact.resolve()),
                                "sha256": collect._file_sha256(artifact),
                            }
                        },
                    },
                },
                "stage_result_paths": {
                    str(stage): str(path) for stage, path in selected_paths.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in selected_paths.items()
                },
            }
        ),
        encoding="utf-8",
    )

    safety = collect._authenticated_active_pointer_safety(
        job_root, tag, "reduction"
    )
    assert safety["minimum_validated"] is True
    assert safety["exact_hessian_status"] == "success"
    assert safety["exact_hessian_corrections_used"] == 1

    reference_artifact.write_text("tampered-reference\n", encoding="utf-8")
    assert collect._authenticated_active_pointer_safety(
        job_root, tag, "reduction"
    ) == {}
    reference_artifact.write_text("2.0\n", encoding="utf-8")
    artifact.write_text("tampered\n", encoding="utf-8")
    assert collect._authenticated_active_pointer_safety(
        job_root, tag, "reduction"
    ) == {}


def test_current_manifest_exposes_expected_tags_by_n(tmp_path: Path) -> None:
    manifest = {
        "jobs": [
            {"n": n, "tag": f"LiEC{n}_conf{conformer:02d}"}
            for n in range(1, 5)
            for conformer in range(1, 4)
        ]
    }
    path = tmp_path / "prepared_inputs" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    expected = collect._expected_tags_by_n(tmp_path)
    assert set(expected) == {1, 2, 3, 4}
    assert expected[4] == {"LiEC4_conf01", "LiEC4_conf02", "LiEC4_conf03"}
    assert collect._conformer_label_from_tag("LiEC4_conf03_source") == "conf03"


def test_pending_common_reference_pointer_hides_stale_stage5(tmp_path: Path) -> None:
    tag = "LiEC2_conf01_source"
    manifest_path = tmp_path / "prepared_inputs" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "n": 2,
                        "conformer_index": 1,
                        "tag": tag,
                        "case_id": "LiEC2",
                        "conformer_id": "conf01",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    job_root = tmp_path / "jobs" / tag
    branch = job_root / "frequency_recovery" / "old_reference"
    selected_paths = _write_authenticated_chain(branch, tag)
    pointer_path = job_root / "pipeline" / "active_paths.reduction.json"
    pointer_path.parent.mkdir(parents=True)
    pointer_path.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "selection_policy": "new_common_reference_pending_direction_recompute",
                "stage_result_paths": {
                    str(stage): str(path) for stage, path in selected_paths.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in selected_paths.items()
                },
            }
        ),
        encoding="utf-8",
    )

    assert collect._active_pointer_pending_direction_recompute(
        job_root, tag, "reduction"
    )
    assert collect._find_stage5_jsons(tmp_path, 2, "reduction") == []
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["downstream_paths_sanitized"] = True
    pointer["stage_result_sha256"] = {
        stage: checksum
        for stage, checksum in pointer["stage_result_sha256"].items()
        if stage in {"1", "2"}
    }
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    assert collect._active_pointer_pending_direction_recompute(
        job_root, tag, "reduction"
    )

    pointer["stage_result_sha256"]["2"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    assert not collect._active_pointer_pending_direction_recompute(
        job_root, tag, "reduction"
    )


def test_manifest_join_keeps_a_missing_conformer_visible(tmp_path: Path) -> None:
    expected = {"LiEC3_conf01", "LiEC3_conf02", "LiEC3_conf03"}
    paths = []
    for tag in ("LiEC3_conf01", "LiEC3_conf03"):
        path = tmp_path / f"{tag}.direct_solution_reduction.json"
        _write_result(path, tag)
        paths.append(path)

    joined = dict(collect._join_expected_results(paths, expected))
    assert joined["LiEC3_conf01"] is not None
    assert joined["LiEC3_conf02"] is None
    assert joined["LiEC3_conf03"] is not None


def _successful_result(tag: str, reference: float, target: float) -> dict:
    return {
        "tag": tag,
        "status": "success",
        "direction": "reduction",
        "reaction_definition": "target_minus_reference",
        "temperature_K": 298.15,
        "thermal_phase": "pcm",
        "phase": "implicit_solution",
        "high_level_method_signature": "high",
        "thermal_method_signature": "thermal",
        "reference_profile_signature": "profile",
        "high_level_reference_energy_hartree": reference,
        "high_level_target_energy_hartree": target,
        "state_gibbs_components": {
            "rrho": {
                "reference_gibbs_hartree": reference + 0.01,
                "target_gibbs_hartree": target + 0.01,
            },
            "qrrho": {
                "reference_gibbs_hartree": reference + 0.02,
                "target_gibbs_hartree": target + 0.02,
            },
        },
        "reference_electrode_calibration": {
            "equation_id": "test",
            "direction_multiplier": -1.0,
            "electron_count": 1,
            "absolute_reference_potential_V": 1.4,
        },
    }


def test_stage5_row_observables_rejects_corrupt_success_fail_soft() -> None:
    valid = _successful_result("conf01", -10.0, -10.1)
    valid["reference_electrode_calibration"][
        "electrode_potential_V_by_model"
    ] = {"rrho": 0.2, "qrrho": 0.3}
    observed = collect._stage5_row_observables(valid, "conf01")
    assert observed["computed_V_vs_Li_rrho"] == 0.2
    assert observed["computed_V_vs_Li_qrrho"] == 0.3
    assert math.isfinite(observed["computed_V_vs_Li_electronic"])

    corruptions = []
    missing_calibration = _successful_result("missing", -10.0, -10.1)
    del missing_calibration["reference_electrode_calibration"]
    corruptions.append(missing_calibration)
    nonnumeric_energy = _successful_result("energy", -10.0, -10.1)
    nonnumeric_energy["high_level_target_energy_hartree"] = "not-a-number"
    corruptions.append(nonnumeric_energy)
    nonfinite_potential = _successful_result("potential", -10.0, -10.1)
    nonfinite_potential["reference_electrode_calibration"][
        "electrode_potential_V_by_model"
    ] = {"rrho": float("nan")}
    corruptions.append(nonfinite_potential)
    invalid_electron_count = _successful_result("electrons", -10.0, -10.1)
    invalid_electron_count["reference_electrode_calibration"]["electron_count"] = 0
    corruptions.append(invalid_electron_count)
    missing_requested_thermal = _successful_result("missing-thermal", -10.0, -10.1)
    missing_requested_thermal["thermal_model"] = "both"
    del missing_requested_thermal["state_gibbs_components"]["qrrho"]
    corruptions.append(missing_requested_thermal)
    nonfinite_thermal = _successful_result("nan-thermal", -10.0, -10.1)
    nonfinite_thermal["thermal_model"] = "rrho"
    nonfinite_thermal["state_gibbs_components"]["rrho"][
        "target_gibbs_hartree"
    ] = float("nan")
    corruptions.append(nonfinite_thermal)
    malformed_present_thermal = _successful_result("bad-present-thermal", -10.0, -10.1)
    malformed_present_thermal["thermal_model"] = "rrho"
    malformed_present_thermal["state_gibbs_components"]["qrrho"][
        "reference_gibbs_hartree"
    ] = None
    corruptions.append(malformed_present_thermal)

    for data in corruptions:
        try:
            collect._stage5_row_observables(data, str(data["tag"]))
        except ValueError:
            pass
        else:
            raise AssertionError(f"corrupt successful result was accepted: {data['tag']}")


def test_sampled_state_minima_selects_charge_states_independently() -> None:
    # conf02 is the lowest reference, while conf01 is the lowest target.
    results = [
        ("conf01", _successful_result("conf01", -10.0, -11.2)),
        ("conf02", _successful_result("conf02", -11.0, -11.1)),
    ]
    summary = collect._sampled_state_minima(4, results, 3, None)

    electronic = summary["models"]["electronic"]
    assert electronic["reference_selected_tag"] == "conf02"
    assert electronic["target_selected_tag"] == "conf01"
    assert math.isclose(
        electronic["reaction_delta_eV"], -0.2 * collect.HARTREE_TO_EV, abs_tol=1e-12
    )
    assert summary["successful_conformer_count"] == 2
    assert summary["expected_conformer_count"] == 3
    assert summary["status"] == "partial_success"
    assert summary["warning"] == "sampled_minimum_not_guaranteed"
    assert summary["electronic_reference_selected_tag"] == "conf02"
    assert summary["electronic_target_selected_tag"] == "conf01"


def test_sampled_state_minima_accepts_single_thermal_model() -> None:
    data = _successful_result("conf01", -10.0, -10.1)
    del data["state_gibbs_components"]["qrrho"]
    summary = collect._sampled_state_minima(1, [("conf01", data)], 1, None)

    assert "rrho" in summary["models"]
    assert "qrrho" not in summary["models"]
    assert "computed_V_vs_Li_qrrho" not in summary


def test_one_sign_frequency_recovery_marks_sampled_minimum_not_guaranteed() -> None:
    data = _successful_result("conf01", -10.0, -10.1)
    data["_collector_frequency_recovery"] = {
        "partial_sign_success": True,
        "minimum_not_guaranteed": True,
        "sign_outcomes": {
            "plus": {"status": "success"},
            "minus": {"status": "failed"},
        },
    }

    summary = collect._sampled_state_minima(1, [("conf01", data)], 1, None)

    assert summary["status"] == "success"
    assert summary["sampled_minimum_not_guaranteed"] is True
    assert summary["frequency_recovery_minimum_not_guaranteed"] is True
    assert summary["incomplete_frequency_recovery_tags"] == ["conf01"]
    assert summary["partial_sign_frequency_recovery_tags"] == ["conf01"]
    assert summary["frequency_recovery_sign_outcomes_by_tag"]["conf01"][
        "minus"
    ]["status"] == "failed"
    assert summary["warning"] == "sampled_minimum_not_guaranteed"


def test_collects_radical_assignment_and_visualization_paths(tmp_path: Path) -> None:
    tag = "LiEC2_conf01_source"
    job_root = tmp_path / "n2" / "conformer_01"
    radical_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    radical_path.parent.mkdir(parents=True)
    radical_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "stage": "radical_fragment_analysis",
                "tag": tag,
                "status": "success",
                "direction": "reduction",
                "radical_fragment_assignment": {
                    "classification": "ambiguous_or_mixed",
                    "reason": "rankings disagree",
                    "meta_lowdin_conservative_veto_applied": True,
                    "dominant_radical_fragment": {
                        "fragment_id": "ec1",
                        "name": "EC",
                        "formula": "C3H4O3",
                        "lowdin_aligned_spin_fraction": 0.61,
                        "somo_population_fraction": 0.54,
                    },
                },
                "standard_lowdin_primary_assignment": {
                    "classification": "localized",
                },
                "population_crosschecks": {
                    "meta_lowdin": {
                        "status": "success",
                        "radical_fragment_assignment": {
                            "classification": "localized",
                            "dominant_radical_fragment": {
                                "fragment_id": "li",
                                "name": "Li",
                                "formula": "Li",
                                "lowdin_aligned_spin_fraction": 0.72,
                                "somo_population_fraction": 0.69,
                            },
                        },
                        "agreement_with_standard_primary": {
                            "diagnostic": "disagreement",
                            "all_available_winner_assignments_agree": False,
                            "reason": "dominant fragments differ",
                        },
                    }
                },
                "visualization": {
                    "fragment_population_svg": "/run/populations.svg",
                    "pymol_script": "/run/spin_somo.pml",
                },
                "spin_density_cube": {
                    "status": "written",
                    "path": "/run/spin.cube",
                },
                "somo_cubes": [
                    {"status": "written", "path": "/run/somo.cube"}
                ],
            }
        ),
        encoding="utf-8",
    )

    fields = collect._radical_analysis_fields(job_root, tag, "reduction")
    assert fields["radical_analysis_status"] == "success"
    assert fields["radical_classification"] == "ambiguous_or_mixed"
    assert fields["radical_dominant_fragment_id"] == "ec1"
    assert fields["radical_dominant_fragment_label"] == "EC [C3H4O3]"
    assert fields["radical_dominant_lowdin_spin_fraction"] == 0.61
    assert fields["radical_dominant_somo_population_fraction"] == 0.54
    assert fields["radical_primary_standard_lowdin_classification"] == "localized"
    assert fields["radical_meta_lowdin_status"] == "success"
    assert fields["radical_meta_lowdin_classification"] == "localized"
    assert fields["radical_meta_lowdin_dominant_fragment_id"] == "li"
    assert fields["radical_meta_lowdin_dominant_fragment_label"] == "Li"
    assert fields["radical_meta_lowdin_dominant_spin_fraction"] == 0.72
    assert fields["radical_meta_lowdin_dominant_somo_population_fraction"] == 0.69
    assert fields["radical_standard_meta_lowdin_diagnostic"] == "disagreement"
    assert fields["radical_standard_meta_lowdin_agree"] is False
    assert fields["radical_standard_meta_lowdin_diagnostic_reason"] == (
        "dominant fragments differ"
    )
    assert fields["radical_meta_lowdin_conservative_veto_applied"] is True
    assert fields["radical_ambiguity_reason"] == "rankings disagree"
    assert fields["radical_population_svg"] == "/run/populations.svg"
    assert fields["radical_pymol_script"] == "/run/spin_somo.pml"
    assert fields["radical_cube_paths"] == ["/run/spin.cube", "/run/somo.cube"]


def test_radical_analysis_follows_authenticated_frequency_recovery_stage4(
    tmp_path: Path,
) -> None:
    tag = "LiEC1_conf03_SSIP_000020_0002"
    job_root = tmp_path / "jobs" / tag
    branch = (
        job_root
        / "frequency_recovery"
        / "reduction"
        / "recovery_round_00"
        / "mode_0000_plus"
    )
    selected_paths = _write_authenticated_chain(branch, tag)
    selected_radical = (
        selected_paths[4].parent.parent
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    stale_canonical_radical = (
        job_root
        / "results_stage4"
        / "reduction"
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )

    def write_radical(path: Path, fragment_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "stage": "radical_fragment_analysis",
                    "tag": tag,
                    "status": "success",
                    "direction": "reduction",
                    "radical_fragment_assignment": {
                        "classification": "localized",
                        "dominant_radical_fragment": {
                            "fragment_id": fragment_id,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    write_radical(selected_radical, "selected_branch")
    write_radical(stale_canonical_radical, "stale_canonical")

    stage4 = json.loads(selected_paths[4].read_text(encoding="utf-8"))
    stage4.update(
        {
            "radical_analysis_requested": True,
            "radical_analysis": {
                "status": "success",
                "analysis_json_path": str(selected_radical),
            },
        }
    )
    selected_paths[4].write_text(json.dumps(stage4), encoding="utf-8")
    stage5 = json.loads(selected_paths[5].read_text(encoding="utf-8"))
    stage5["input_adiabatic_json_sha256"] = collect._file_sha256(selected_paths[4])
    selected_paths[5].write_text(json.dumps(stage5), encoding="utf-8")

    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "stage_result_paths": {
                    str(stage): str(path) for stage, path in selected_paths.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in selected_paths.items()
                },
            }
        ),
        encoding="utf-8",
    )

    fields = collect._radical_analysis_fields(job_root, tag, "reduction")

    assert fields["radical_analysis_status"] == "success"
    assert fields["radical_dominant_fragment_id"] == "selected_branch"
    assert fields["radical_analysis_json"] == str(selected_radical.resolve())

    diagnostics = collect._pipeline_failure_diagnostics(
        job_root,
        tag,
        "reduction",
        "success",
    )
    assert diagnostics["stage1_status"] == "success"
    assert diagnostics["stage2_status"] == "success"
    assert diagnostics["stage3_status"] == "optional_not_requested_or_missing"
    assert diagnostics["stage4_status"] == "success"
    assert diagnostics["stage5_status"] == "success"
    assert diagnostics["failure_stage"] is None


def test_optional_stage3_is_bound_to_authenticated_selected_stage2(
    tmp_path: Path,
) -> None:
    tag = "LiEC2_conf01_SSIP"
    job_root = tmp_path / "jobs" / tag
    canonical = _write_authenticated_chain(job_root, tag)
    target_branch = _write_authenticated_chain(
        job_root / "frequency_recovery" / "target_only",
        tag,
    )

    # Target-only recovery keeps the canonical reference/Stage 2 but replaces
    # Stage 4/5.  Rebind those branch artifacts to the canonical Stage 2.
    stage4 = json.loads(target_branch[4].read_text(encoding="utf-8"))
    stage4["input_frontier_json"] = str(canonical[2])
    stage4["input_frontier_json_sha256"] = collect._file_sha256(canonical[2])
    target_branch[4].write_text(json.dumps(stage4), encoding="utf-8")
    stage5 = json.loads(target_branch[5].read_text(encoding="utf-8"))
    stage5["input_frontier_json"] = str(canonical[2])
    stage5["input_frontier_json_sha256"] = collect._file_sha256(canonical[2])
    stage5["input_adiabatic_json_sha256"] = collect._file_sha256(target_branch[4])
    target_branch[5].write_text(json.dumps(stage5), encoding="utf-8")
    selected = {
        1: canonical[1],
        2: canonical[2],
        4: target_branch[4],
        5: target_branch[5],
    }

    stage3_path = (
        job_root
        / "results_stage3"
        / "reduction"
        / "json"
        / f"{tag}.fixed_geometry_reduction.json"
    )
    stage3_path.parent.mkdir(parents=True, exist_ok=True)
    stage3_success = {
        "stage": "stage3_fixed_geometry_redox",
        "status": "success",
        "tag": tag,
        "direction": "reduction",
        "input_frontier_json": str(canonical[2]),
        "input_frontier_json_sha256": collect._file_sha256(canonical[2]),
    }
    stage3_path.write_text(json.dumps(stage3_success), encoding="utf-8")
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "stage_result_paths": {
                    str(stage): str(path) for stage, path in selected.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in selected.items()
                },
            }
        ),
        encoding="utf-8",
    )

    current = collect._optional_stage3_diagnostic(job_root, tag, "reduction")
    assert current["artifact_status"] == "success"

    stage3_path.write_text(
        json.dumps(
            {
                "stage": "stage3_fixed_geometry_redox",
                "status": "failed",
                "tag": tag,
                "direction": "reduction",
                "input_path": str(canonical[2]),
                "error": {"type": "SCFConvergenceError", "message": "failed"},
            }
        ),
        encoding="utf-8",
    )
    nonblocking_failure = collect._pipeline_failure_diagnostics(
        job_root,
        tag,
        "reduction",
        "success",
    )
    assert nonblocking_failure["stage3_status"] == "failed"
    assert nonblocking_failure["failure_stage"] is None
    stage3_path.write_text(json.dumps(stage3_success), encoding="utf-8")

    # A recovered reference selects a different Stage 2.  The canonical Stage
    # 3 remains visible as stale provenance, not as a current success.
    reference_branch = _write_authenticated_chain(
        job_root / "frequency_recovery" / "reference_changed",
        tag,
    )
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "selection_policy": "new_common_reference_pending_direction_recompute",
                "stage_result_paths": {
                    str(stage): str(reference_branch[stage]) for stage in (1, 2)
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(reference_branch[stage])
                    for stage in (1, 2)
                },
            }
        ),
        encoding="utf-8",
    )
    pending = collect._optional_stage3_diagnostic(job_root, tag, "reduction")
    assert pending["artifact_status"] == "stale_upstream"

    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "stage_result_paths": {
                    str(stage): str(path)
                    for stage, path in reference_branch.items()
                },
                "stage_result_sha256": {
                    str(stage): collect._file_sha256(path)
                    for stage, path in reference_branch.items()
                },
            }
        ),
        encoding="utf-8",
    )
    stale = collect._optional_stage3_diagnostic(job_root, tag, "reduction")
    assert stale["artifact_status"] == "stale_upstream"
    assert "selected Stage 2" in stale["upstream_error"]


def test_marks_spin_zero_radical_analysis_as_skipped(tmp_path: Path) -> None:
    tag = "closed_shell"
    job_root = tmp_path / "n1" / "conformer_01"
    stage4_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    stage4_path.parent.mkdir(parents=True)
    stage4_path.write_text(
        json.dumps(
            {
                "tag": tag,
                "status": "success",
                "radical_analysis_requested": True,
                "radical_analysis": {
                    "status": "skipped",
                    "reason": "Target state has spin=0.",
                },
            }
        ),
        encoding="utf-8",
    )

    fields = collect._radical_analysis_fields(job_root, tag, "reduction")
    assert fields["radical_analysis_status"] == "skipped"
    assert fields["radical_assignment_reason"] == "Target state has spin=0."
    assert fields["radical_analysis_json"] is None


def test_marks_requested_but_missing_radical_artifact(tmp_path: Path) -> None:
    tag = "missing_radical"
    job_root = tmp_path / "n3" / "conformer_02"
    stage4_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    stage4_path.parent.mkdir(parents=True)
    stage4_path.write_text(
        json.dumps(
            {
                "tag": tag,
                "status": "success",
                "radical_analysis_requested": True,
                "radical_analysis": {"status": "success"},
            }
        ),
        encoding="utf-8",
    )

    fields = collect._radical_analysis_fields(job_root, tag, "reduction")
    assert fields["radical_analysis_status"] == "missing_artifact"
    assert "no analysis JSON" in fields["radical_assignment_reason"]


def _write_stage4_control_and_stale_radical(
    job_root: Path, tag: str, stage4_payload: dict
) -> None:
    stage4_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "json"
        / f"{tag}.adiabatic_reduction.json"
    )
    stage4_path.parent.mkdir(parents=True)
    stage4_path.write_text(json.dumps({"tag": tag, **stage4_payload}), encoding="utf-8")
    radical_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    radical_path.parent.mkdir(parents=True)
    radical_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "stage": "radical_fragment_analysis",
                "tag": tag,
                "status": "success",
                "direction": "reduction",
                "radical_fragment_assignment": {"classification": "localized"},
            }
        ),
        encoding="utf-8",
    )


def test_failed_stage4_takes_precedence_over_stale_radical_json(tmp_path: Path) -> None:
    job_root = tmp_path / "failed"
    _write_stage4_control_and_stale_radical(
        job_root,
        "case",
        {"status": "failed", "error": {"message": "SCF failed"}},
    )
    fields = collect._radical_analysis_fields(job_root, "case", "reduction")
    assert fields["radical_analysis_status"] == "stage4_failed"
    assert fields["radical_assignment_reason"] == "SCF failed"
    assert fields["radical_analysis_json"] is None


def test_not_requested_stage4_takes_precedence_over_stale_radical_json(
    tmp_path: Path,
) -> None:
    job_root = tmp_path / "not_requested"
    _write_stage4_control_and_stale_radical(
        job_root,
        "case",
        {"status": "success", "radical_analysis_requested": False},
    )
    fields = collect._radical_analysis_fields(job_root, "case", "reduction")
    assert fields["radical_analysis_status"] == "not_requested"
    assert fields["radical_analysis_json"] is None
    assert fields["radical_meta_lowdin_status"] is None
    assert fields["radical_standard_meta_lowdin_agree"] is None


def test_skipped_stage4_takes_precedence_over_stale_radical_json(tmp_path: Path) -> None:
    job_root = tmp_path / "skipped"
    _write_stage4_control_and_stale_radical(
        job_root,
        "case",
        {
            "status": "success",
            "radical_analysis_requested": True,
            "radical_analysis": {"status": "skipped", "reason": "spin=0"},
        },
    )
    fields = collect._radical_analysis_fields(job_root, "case", "reduction")
    assert fields["radical_analysis_status"] == "skipped"
    assert fields["radical_assignment_reason"] == "spin=0"
    assert fields["radical_analysis_json"] is None


def test_rejects_wrong_radical_artifact_schema_and_stage(tmp_path: Path) -> None:
    tag = "wrong_contract"
    job_root = tmp_path / "wrong_contract"
    radical_path = (
        job_root
        / "results_stage4"
        / "reduction"
        / "radical_analysis"
        / "json"
        / f"{tag}.radical_analysis.json"
    )
    radical_path.parent.mkdir(parents=True)
    radical_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "not_radical_analysis",
                "tag": tag,
                "status": "success",
                "direction": "reduction",
            }
        ),
        encoding="utf-8",
    )
    try:
        collect._radical_analysis_fields(job_root, tag, "reduction")
    except ValueError as exc:
        assert "schema_version" in str(exc)
    else:
        raise AssertionError("Wrong radical artifact schema/stage must be rejected")

    radical_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "stage": "not_radical_analysis",
                "tag": tag,
                "status": "success",
                "direction": "reduction",
            }
        ),
        encoding="utf-8",
    )
    try:
        collect._radical_analysis_fields(job_root, tag, "reduction")
    except ValueError as exc:
        assert "Unexpected radical-analysis stage" in str(exc)
    else:
        raise AssertionError("Wrong radical artifact stage must be rejected")


def test_stage5_upstream_validation_rejects_changed_or_failed_stage4(
    tmp_path: Path,
) -> None:
    tag = "LiEC4_conf01"
    xyz_path = tmp_path / "input.xyz"
    metadata_path = tmp_path / "input.metadata.json"
    opt_path = tmp_path / "opt.json"
    frontier_path = tmp_path / "frontier.json"
    adiabatic_path = tmp_path / "adiabatic.json"
    stage5_path = tmp_path / "stage5.json"
    xyz_path.write_text("1\nfixture\nLi 0 0 0\n", encoding="utf-8")
    metadata_path.write_text(
        json.dumps({"tag": tag, "xyz_path": str(xyz_path)}), encoding="utf-8"
    )
    opt_path.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "status": "success",
                "tag": tag,
                "input_metadata_json": str(metadata_path),
                "input_metadata_sha256": collect._file_sha256(metadata_path),
                "input_xyz_path": str(xyz_path),
                "input_xyz_sha256": collect._file_sha256(xyz_path),
            }
        ),
        encoding="utf-8",
    )
    frontier_path.write_text(
        json.dumps(
            {
                "stage": "stage2_frontier_screen_q",
                "status": "success",
                "tag": tag,
                "input_opt_json": str(opt_path),
                "input_opt_json_sha256": collect._file_sha256(opt_path),
            }
        ),
        encoding="utf-8",
    )
    adiabatic_path.write_text(
        json.dumps(
            {
                "stage": "stage4_adiabatic_relaxation",
                "status": "success",
                "tag": tag,
                "direction": "reduction",
                "input_frontier_json": str(frontier_path),
                "input_frontier_json_sha256": collect._file_sha256(frontier_path),
            }
        ),
        encoding="utf-8",
    )
    stage5_data = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_thermochemistry",
        "status": "success",
        "tag": tag,
        "direction": "reduction",
        "input_frontier_json": str(frontier_path),
        "input_frontier_json_sha256": collect._file_sha256(frontier_path),
        "input_adiabatic_json": str(adiabatic_path),
        "input_adiabatic_json_sha256": collect._file_sha256(adiabatic_path),
    }
    stage5_path.write_text(json.dumps(stage5_data), encoding="utf-8")

    valid, reason = collect._validate_stage5_upstreams(
        stage5_data, stage5_path, tag=tag, direction="reduction"
    )
    assert valid is True
    assert reason is None
    expected_job = {
        "metadata_json": str(metadata_path),
        "metadata_sha256": collect._file_sha256(metadata_path),
        "xyz_path": str(xyz_path),
        "xyz_sha256": collect._file_sha256(xyz_path),
    }
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data,
        stage5_path,
        tag=tag,
        direction="reduction",
        expected_job=expected_job,
    )
    assert valid is True
    assert reason is None

    original_metadata = metadata_path.read_text(encoding="utf-8")
    metadata_path.write_text(original_metadata + "\n", encoding="utf-8")
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data,
        stage5_path,
        tag=tag,
        direction="reduction",
        expected_job=expected_job,
    )
    assert valid is False
    assert "prepared manifest metadata SHA256" in str(reason)
    metadata_path.write_text(original_metadata, encoding="utf-8")

    xyz_path.write_text("1\nchanged fixture\nLi 1 0 0\n", encoding="utf-8")
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data,
        stage5_path,
        tag=tag,
        direction="reduction",
        expected_job=expected_job,
    )
    assert valid is False
    assert "prepared manifest XYZ SHA256" in str(reason) or (
        "stage1 input XYZ SHA256 mismatch" in str(reason)
    )
    xyz_path.write_text("1\nfixture\nLi 0 0 0\n", encoding="utf-8")

    # Simulate FORCE rerun changing/failing stage 4 while an old successful
    # stage-5 JSON remains in place.
    adiabatic_path.write_text(
        json.dumps(
            {
                "stage": "stage4_adiabatic_relaxation",
                "status": "failed",
                "tag": tag,
                "direction": "reduction",
            }
        ),
        encoding="utf-8",
    )
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data, stage5_path, tag=tag, direction="reduction"
    )
    assert valid is False
    assert "SHA256 mismatch" in str(reason)

    # Even if a stale producer incorrectly copied the new hash, failed current
    # upstream status must still prevent acceptance.
    stage5_data["input_adiabatic_json_sha256"] = collect._file_sha256(adiabatic_path)
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data, stage5_path, tag=tag, direction="reduction"
    )
    assert valid is False
    assert "status='failed'" in str(reason)
