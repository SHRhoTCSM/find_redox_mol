from __future__ import annotations

import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import collect_liec_n_pcm_results as collect  # noqa: E402
import redox_reference as reference  # noqa: E402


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


def test_atomic_write_json_creates_parent_and_publishes_complete_payload(
    tmp_path: Path,
) -> None:
    target = tmp_path / "nested" / "summary.json"

    collect._atomic_write_json(target, {"status": "complete", "rows": [1, 2]})

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "complete",
        "rows": [1, 2],
    }
    assert not list(target.parent.glob(f".{target.name}.*.tmp"))


def test_atomic_write_json_replace_failure_preserves_previous_summary(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "summary.json"
    target.write_text('{"status":"previous"}\n', encoding="utf-8")

    def fail_replace(source, destination) -> None:
        raise OSError(f"simulated replace failure: {source} -> {destination}")

    monkeypatch.setattr(collect.os, "replace", fail_replace)
    try:
        collect._atomic_write_json(target, {"status": "new"})
    except OSError as exc:
        assert "simulated replace failure" in str(exc)
    else:
        raise AssertionError("replace failure did not propagate")

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "previous"
    }
    assert not list(tmp_path.glob(f".{target.name}.*.tmp"))


def test_summary_payload_declares_schema_v2() -> None:
    payload = collect._summary_payload(
        collection_contract=None,
        collection_contract_error=None,
        collection_comparability={"status": "not_applicable"},
        conformer_results=[{"tag": "case"}],
        sampled_state_minima=[{"n": 1}],
    )

    assert payload["schema_version"] == 2
    assert type(payload["schema_version"]) is int
    assert payload["conformer_results"] == [{"tag": "case"}]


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


def test_linked_hessian_pointer_authenticates_stage5_source_artifacts(
    tmp_path: Path,
) -> None:
    tag = "LiEC2_conf01"
    job_root = tmp_path / "jobs" / tag
    branch = job_root / "frequency_recovery" / "reduction" / "linked_cycle_001"
    selected_paths = _write_authenticated_chain(branch, tag)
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
    diagnostic_json.write_text(
        json.dumps(
            {
                "diagnostic_array_artifact": {
                    "path": str(diagnostic_npz.resolve()),
                    "sha256": collect._file_sha256(diagnostic_npz),
                }
            }
        ),
        encoding="utf-8",
    )
    proof = {
        "mode": "linked_stage5_exact_hessian",
        "source_artifact": {
            "diagnostic_json_path": str(diagnostic_json.resolve()),
            "diagnostic_json_sha256": collect._file_sha256(diagnostic_json),
            "diagnostic_npz_path": str(diagnostic_npz.resolve()),
            "diagnostic_npz_sha256": collect._file_sha256(diagnostic_npz),
            "array_name": "hessian_hartree_per_bohr2",
        },
        "artifact": {
            "path": str(artifact.resolve()),
            "sha256": collect._file_sha256(artifact),
        },
    }
    pointer = job_root / "pipeline" / "active_paths.reduction.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {
                "status": "selected_frequency_recovery",
                "tag": tag,
                "direction": "reduction",
                "minimum_validated": True,
                "exact_hessian_status": "success",
                "exact_hessian_proof": proof,
                "linked_hessian_cycle_limit": 10,
                "linked_hessian_cycles_used": 3,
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
    assert safety["linked_hessian_cycle_limit"] == 10
    assert safety["linked_hessian_cycles_used"] == 3

    diagnostic_npz.write_bytes(b"tampered-stage5-hessian")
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


def _successful_result(
    tag: str,
    reference_energy: float,
    target_energy: float,
    *,
    direction: str = "reduction",
    thermal_model: str = "both",
) -> dict:
    high_level_method = {
        "method_schema_version": 5,
        "level": "final",
        "xc": "wb97x-d3bj",
        "basis": "def2-tzvpd",
        "conv_tol": 1.0e-8,
        "max_cycle": 50,
        "solvent_model": "pcm",
        "phase": "implicit_solution",
        "pcm_method": "IEF-PCM",
        "pcm_eps": 18.5,
        "pcm_lebedev_order": 29,
    }
    thermal_method = {
        **high_level_method,
        "level": "geometry",
        "basis": "def2-svpd",
        "max_geometry_steps": 200,
    }
    thermal_qrrho = {
        "variant": "orca6_grimme_entropy_interpolation",
        "reference_frequency_cm1": 100.0,
        "alpha": 4.0,
        "numerical_frequency_cutoff_cm1": 1.0,
        "frequency_scale_factor": 1.0,
        "rotor_inertia": "state_isotropic_trace_principal_moments_over_3",
        "source_status": "project_qrrho",
        "source_citation": "fixture",
        "source_locator": "fixture",
    }
    reference_profile = reference.validate_reference_profile({
        "schema_version": "redox-reference-electrode-profile-v1",
        "profile_id": "fixture-profile",
        "calibration_mode": "absolute_reference_electrode_potential",
        "electron_count": 1,
        "reference_electrode": {
            "label": "Li+/Li",
            "absolute_potential_V": 1.4,
            "potential_zero": "electron_at_rest_in_vacuum",
        },
        "applicability": {
            "temperature_K": 298.15,
            "pressure_Pa": 101325.0,
            "phase": "implicit_solution",
            "solvent_models": ["pcm"],
            "solvent_identity": "ethylene carbonate",
            "electrolyte_context": "Li+(EC)n fixture",
            "pcm_method": "IEF-PCM",
            "pcm_eps": 18.5,
            "pcm_lebedev_order": 29,
            "cavity_definition": "PySCF PCM default cavity fixture",
            "standard_state": "1_mol_L",
        },
        "thermal_qrrho": thermal_qrrho,
        "provenance": {
            "citation": "unit-test fixture",
            "locator": "tests/unit/test_collect_liec_n_pcm_results.py",
            "value_origin": "synthetic regression fixture",
        },
    })
    state_gibbs_components = {
        "rrho": {
            "reference_gibbs_hartree": reference_energy + 0.01,
            "target_gibbs_hartree": target_energy + 0.01,
        },
        "qrrho": {
            "reference_gibbs_hartree": reference_energy + 0.02,
            "target_gibbs_hartree": target_energy + 0.02,
        },
    }
    requested_models = (
        ("rrho", "qrrho") if thermal_model == "both" else (thermal_model,)
    )
    state_gibbs_components = {
        model: state_gibbs_components[model] for model in requested_models
    }
    reaction_delta_g_eV_by_model = {
        model: (
            values["target_gibbs_hartree"]
            - values["reference_gibbs_hartree"]
        )
        * collect.HARTREE_TO_EV
        for model, values in state_gibbs_components.items()
    }
    calibration = reference.calibrate_reaction_delta_g(
        reaction_delta_g_eV_by_model,
        direction=direction,
        profile=reference_profile,
    )
    electrode_potentials = dict(calibration["electrode_potential_V_by_model"])
    return {
        "tag": tag,
        "status": "success",
        "direction": direction,
        "reaction_definition": "target_minus_reference",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "thermal_phase": "pcm",
        "thermal_model": thermal_model,
        "frequency_scale_factor": 1.0,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
        "thermal_qrrho": thermal_qrrho,
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "hessian_policy_id": "bench_mf_hessian_internal_component_fd_v3",
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "fragmented_target_override_used": False,
        "phase": "implicit_solution",
        "high_level_method": high_level_method,
        "high_level_method_signature": collect._method_payload_signature(
            high_level_method
        ),
        "thermal_method": thermal_method,
        "thermal_method_signature": collect._method_payload_signature(
            thermal_method
        ),
        "reference_profile": reference_profile,
        "reference_profile_signature": collect._method_payload_signature(
            reference_profile
        ),
        "high_level_reference_energy_hartree": reference_energy,
        "high_level_target_energy_hartree": target_energy,
        "reaction_delta_g_eV_by_model": reaction_delta_g_eV_by_model,
        "state_gibbs_components": state_gibbs_components,
        "reference_electrode_calibration": calibration,
        "electrode_potential_V_by_model": electrode_potentials,
        "electrode_potential_V": (
            electrode_potentials[requested_models[0]]
            if len(requested_models) == 1
            else None
        ),
        "electrode_potential_scalar_model": (
            requested_models[0] if len(requested_models) == 1 else None
        ),
    }


def _resign_reference_profile(data: dict) -> None:
    data["reference_profile_signature"] = collect._method_payload_signature(
        data["reference_profile"]
    )


def _refresh_reference_calibration(data: dict) -> None:
    reaction_values = {
        model: (
            values["target_gibbs_hartree"]
            - values["reference_gibbs_hartree"]
        )
        * collect.HARTREE_TO_EV
        for model, values in data["state_gibbs_components"].items()
    }
    calibration = reference.calibrate_reaction_delta_g(
        reaction_values,
        direction=data["direction"],
        profile=data["reference_profile"],
    )
    potentials = dict(calibration["electrode_potential_V_by_model"])
    data["reaction_delta_g_eV_by_model"] = reaction_values
    data["reference_electrode_calibration"] = calibration
    data["electrode_potential_V_by_model"] = potentials
    if data["thermal_model"] == "both":
        data["electrode_potential_V"] = None
        data["electrode_potential_scalar_model"] = None
    else:
        data["electrode_potential_V"] = potentials[data["thermal_model"]]
        data["electrode_potential_scalar_model"] = data["thermal_model"]


def test_successful_result_matches_stage5_reference_and_calibration_vocabulary() -> None:
    reduction = _successful_result("LiEC1_conf01", -10.0, -10.1)
    oxidation = _successful_result(
        "LiEC1_conf02",
        -10.0,
        -9.9,
        direction="oxidation",
        thermal_model="rrho",
    )

    profile = reduction["reference_profile"]
    assert profile["schema_version"] == "redox-reference-electrode-profile-v1"
    assert profile["calibration_mode"] == (
        "absolute_reference_electrode_potential"
    )
    assert profile["reference_electrode"]["potential_zero"] == (
        "electron_at_rest_in_vacuum"
    )
    assert reduction["reference_profile_signature"] == (
        reference.reference_profile_signature(profile)
    )
    assert reduction["reference_electrode_calibration"]["equation_id"] == (
        "target_minus_reference_delta_g_to_vs_reference_v1"
    )
    assert reduction["reference_electrode_calibration"][
        "direction_multiplier"
    ] == -1.0
    assert oxidation["reference_electrode_calibration"][
        "direction_multiplier"
    ] == 1.0
    assert collect._calibration_contract(oxidation)["direction_multiplier"] == 1.0


def test_calibration_contract_rejects_single_field_producer_redundancy_tamper() -> None:
    mutations = (
        ("equation_id", "tampered-equation"),
        ("reaction_definition", "reference_minus_target"),
        ("direction", "oxidation"),
        ("direction_multiplier", 1.0),
        ("electron_count", 2),
        ("reference_profile_id", "tampered-profile"),
        ("reference_electrode_label", "SHE"),
        ("absolute_reference_potential_V", 1.5),
        ("potential_zero", "tampered_zero"),
    )

    for field, replacement in mutations:
        data = _successful_result(f"tampered-{field}", -10.0, -10.1)
        data["reference_electrode_calibration"][field] = replacement
        try:
            collect._calibration_contract(data)
        except ValueError as exc:
            assert field in str(exc)
        else:
            raise AssertionError(
                f"single-field calibration tamper was accepted: {field}"
            )


def test_calibration_contract_rejects_single_field_thermal_provenance_tamper() -> None:
    mutations = (
        (("reference_profile_signature",), "0" * 64, "reference_profile_signature"),
        (("thermal_qrrho", "reference_frequency_cm1"), 50.0, "thermal_qrrho"),
        (("temperature_K",), 310.0, "temperature_K"),
        (("pressure_Pa",), 90000.0, "pressure_Pa"),
        (("frequency_scale_factor",), 0.99, "frequency_scale_factor"),
        (
            ("project_numerical_hessian_allowed",),
            True,
            "project_numerical_hessian_allowed",
        ),
        (
            ("backend_internal_component_finite_difference_allowed",),
            False,
            "backend_internal_component_finite_difference_allowed",
        ),
    )

    for path, replacement, expected_field in mutations:
        data = _successful_result(
            f"tampered-{expected_field}", -10.0, -10.1
        )
        target = data
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = replacement
        try:
            collect._calibration_contract(data)
        except ValueError as exc:
            assert expected_field in str(exc)
        else:
            raise AssertionError(
                f"single-field thermal provenance tamper was accepted: {path}"
            )


def test_collection_contract_reports_cross_n_method_signatures_without_combining() -> None:
    n1 = _successful_result("LiEC1_conf01", -10.0, -10.1)
    n2 = _successful_result("LiEC2_conf01", -20.0, -20.1)
    n2["high_level_method"]["basis"] = "def2-qzvpd"
    n2["thermal_method"]["basis"] = "def2-tzvpd"
    n2["high_level_method_signature"] = collect._method_payload_signature(
        n2["high_level_method"]
    )
    n2["thermal_method_signature"] = collect._method_payload_signature(
        n2["thermal_method"]
    )

    contract = collect._validated_collection_contract(
        {1: [("LiEC1_conf01", n1)], 2: [("LiEC2_conf01", n2)]}
    )

    assert contract["aggregation_scope"] == (
        "independent_state_minima_within_each_n_only"
    )
    assert contract["cross_n_energy_combination_performed"] is False
    assert contract["high_level_method_signature"] is None
    assert contract["thermal_method_signature"] is None
    assert contract["high_level_method_signatures_by_n"]["1"] != contract[
        "high_level_method_signatures_by_n"
    ]["2"]
    assert contract["thermal_method_signatures_by_n"]["1"] != contract[
        "thermal_method_signatures_by_n"
    ]["2"]
    assert contract["raw_high_level_method_signatures_by_n"] == {
        "1": [n1["high_level_method_signature"]],
        "2": [n2["high_level_method_signature"]],
    }
    assert contract["raw_thermal_method_signatures_by_n"] == {
        "1": [n1["thermal_method_signature"]],
        "2": [n2["thermal_method_signature"]],
    }
    assert contract["cross_n_comparison_status"] == (
        "physical_method_mismatch_reported_no_cross_n_energy_combination"
    )
    assert contract["warnings"]


def test_collection_contract_ignores_cross_n_retry_only_signature_difference() -> None:
    n1 = _successful_result("LiEC1_conf01", -10.0, -10.1)
    n2 = _successful_result("LiEC2_conf01", -20.0, -20.1)
    n2["thermal_method"]["max_geometry_steps"] = 600
    n2["thermal_method"]["protocol_initial_maxsteps"] = 200
    n2["thermal_method_signature"] = collect._method_payload_signature(
        n2["thermal_method"]
    )

    contract = collect._validated_collection_contract(
        {1: [(n1["tag"], n1)], 2: [(n2["tag"], n2)]}
    )

    assert contract["cross_n_comparison_status"] == (
        "same_physical_methods_and_thermal_protocol"
    )
    assert contract["warnings"] == []
    assert contract["thermal_method_signature"] is None
    assert contract["physical_thermal_method_signature"] is not None
    assert contract["thermal_method_signatures_by_n"] == {
        "1": n1["thermal_method_signature"],
        "2": n2["thermal_method_signature"],
    }
    assert contract["raw_thermal_method_signatures_by_n"] == {
        "1": [n1["thermal_method_signature"]],
        "2": [n2["thermal_method_signature"]],
    }


def test_same_n_contract_rejects_thermal_protocol_mismatch() -> None:
    first = _successful_result("LiEC2_conf01", -20.0, -20.1)
    second = _successful_result("LiEC2_conf02", -20.2, -20.3)
    second["thermal_model"] = "rrho"

    try:
        collect._validated_common_contract(
            2, [(first["tag"], first), (second["tag"], second)]
        )
    except ValueError as exc:
        assert "thermal_protocol_signature" in str(exc)
    else:
        raise AssertionError("same-n thermal protocol mismatch was accepted")


def test_cross_n_qrrho_profile_difference_is_comparability_warning() -> None:
    n1 = _successful_result("LiEC1_conf01", -10.0, -10.1)
    n2 = _successful_result("LiEC2_conf01", -20.0, -20.1)
    changed_qrrho = dict(n2["thermal_qrrho"])
    changed_qrrho["reference_frequency_cm1"] = 50.0
    changed_qrrho["source_status"] = "project_sensitivity"
    n2["thermal_qrrho"] = changed_qrrho
    n2["reference_profile"]["thermal_qrrho"] = changed_qrrho
    n2["reference_profile"]["profile_id"] = "fixture-profile-qrrho-50"
    _resign_reference_profile(n2)
    _refresh_reference_calibration(n2)

    contract = collect._validated_collection_contract(
        {1: [(n1["tag"], n1)], 2: [(n2["tag"], n2)]}
    )

    assert contract["cross_n_comparison_status"] == (
        "thermal_protocol_mismatch_reported_no_cross_n_energy_combination"
    )
    assert contract["thermal_protocol_uniformity_across_n"] is False
    assert contract["thermal_protocol_signatures_by_n"]["1"] != contract[
        "thermal_protocol_signatures_by_n"
    ]["2"]
    assert contract["reference_profile_signature"] is None
    assert contract["reference_profile_signatures_by_n"] == {
        "1": n1["reference_profile_signature"],
        "2": n2["reference_profile_signature"],
    }
    assert contract["calibration_profile_signature"] is not None
    assert len(contract["warnings"]) == 1
    assert "thermal protocol signatures differ" in contract["warnings"][0]


def test_thermal_protocol_signature_binds_stage5_policy_fields() -> None:
    base = _successful_result("LiEC3_conf01", -30.0, -30.1)
    base_signature = collect._calibration_contract(base)[
        "thermal_protocol_signature"
    ]
    variants = []

    thermal_model = json.loads(json.dumps(base))
    thermal_model["thermal_model"] = "rrho"
    variants.append(thermal_model)

    hessian_policy = json.loads(json.dumps(base))
    hessian_policy["hessian_policy_id"] = "different-hessian-policy"
    variants.append(hessian_policy)

    pressure = json.loads(json.dumps(base))
    pressure["pressure_Pa"] = 90000.0
    pressure["reference_profile"]["applicability"]["pressure_Pa"] = 90000.0
    _resign_reference_profile(pressure)
    variants.append(pressure)

    frequency_scale = json.loads(json.dumps(base))
    frequency_scale["frequency_scale_factor"] = 0.99
    frequency_scale["thermal_qrrho"]["frequency_scale_factor"] = 0.99
    frequency_scale["reference_profile"]["thermal_qrrho"][
        "frequency_scale_factor"
    ] = 0.99
    _resign_reference_profile(frequency_scale)
    variants.append(frequency_scale)

    qrrho = json.loads(json.dumps(base))
    qrrho["thermal_qrrho"]["reference_frequency_cm1"] = 150.0
    qrrho["reference_profile"]["thermal_qrrho"][
        "reference_frequency_cm1"
    ] = 150.0
    _resign_reference_profile(qrrho)
    variants.append(qrrho)

    hessian_gate = json.loads(json.dumps(base))
    hessian_gate["max_hessian_antisymmetry"] = 2.0e-5
    variants.append(hessian_gate)

    for variant in variants:
        assert collect._calibration_contract(variant)[
            "thermal_protocol_signature"
        ] != base_signature


def test_collection_contract_still_rejects_cross_n_calibration_mismatch() -> None:
    n1 = _successful_result("LiEC1_conf01", -10.0, -10.1)
    n2 = _successful_result("LiEC2_conf01", -20.0, -20.1)
    n2["reference_profile"]["profile_id"] = "fixture-profile-1.5V"
    n2["reference_profile"]["reference_electrode"][
        "absolute_potential_V"
    ] = 1.5
    _resign_reference_profile(n2)
    _refresh_reference_calibration(n2)

    try:
        collect._validated_collection_contract(
            {1: [("LiEC1_conf01", n1)], 2: [("LiEC2_conf01", n2)]}
        )
    except ValueError as exc:
        assert "different calibration/thermal contracts" in str(exc)
        assert "absolute_reference_potential_V" in str(exc)
    else:
        raise AssertionError("cross-n calibration mismatch was accepted")


def test_collection_contract_still_rejects_cross_n_temperature_and_pressure() -> None:
    for key, replacement in (("temperature_K", 310.0), ("pressure_Pa", 90000.0)):
        n1 = _successful_result("LiEC1_conf01", -10.0, -10.1)
        n2 = _successful_result("LiEC2_conf01", -20.0, -20.1)
        n2[key] = replacement
        n2["reference_profile"]["applicability"][key] = replacement
        _resign_reference_profile(n2)
        try:
            collect._validated_collection_contract(
                {1: [(n1["tag"], n1)], 2: [(n2["tag"], n2)]}
            )
        except ValueError as exc:
            assert key in str(exc)
        else:
            raise AssertionError(f"cross-n {key} mismatch was accepted")


def test_per_n_minimum_contract_still_rejects_physical_method_mismatch() -> None:
    first = _successful_result("LiEC2_conf01", -20.0, -20.1)
    second = _successful_result("LiEC2_conf02", -20.2, -20.3)
    second["thermal_method"]["basis"] = "different-basis"
    second["thermal_method_signature"] = collect._method_payload_signature(
        second["thermal_method"]
    )

    try:
        collect._validated_common_contract(
            2, [("LiEC2_conf01", first), ("LiEC2_conf02", second)]
        )
    except ValueError as exc:
        assert "Cannot combine n=2 conformers" in str(exc)
        assert "physical_thermal_method_signature" in str(exc)
    else:
        raise AssertionError("within-n method mismatch was accepted")


def test_per_n_contract_allows_retry_only_method_metadata_mismatch() -> None:
    first = _successful_result("LiEC2_conf01", -20.0, -20.1)
    second = _successful_result("LiEC2_conf02", -20.2, -20.3)
    second["high_level_method"].update(
        {"level": "recovered-final", "max_cycle": 250, "retry_generation_id": "r2"}
    )
    second["thermal_method"].update(
        {
            "max_geometry_steps": 600,
            "protocol_initial_maxsteps": 200,
            "optimizer_trust": 0.05,
        }
    )
    second["high_level_method_signature"] = collect._method_payload_signature(
        second["high_level_method"]
    )
    second["thermal_method_signature"] = collect._method_payload_signature(
        second["thermal_method"]
    )

    contract = collect._validated_common_contract(
        2, [(first["tag"], first), (second["tag"], second)]
    )

    assert contract["raw_method_signatures_uniform_within_n"] == {
        "high_level": False,
        "thermal": False,
    }
    assert contract["high_level_method_signature"] is None
    assert contract["thermal_method_signature"] is None
    assert contract["physical_high_level_method_signature"] == collect._method_payload_signature(
        collect._physical_method_payload(first["high_level_method"])
    )
    assert contract["physical_thermal_method_signature"] == collect._method_payload_signature(
        collect._physical_method_payload(first["thermal_method"])
    )
    assert set(contract["raw_method_signatures_by_tag"]) == {
        "LiEC2_conf01",
        "LiEC2_conf02",
    }


def test_per_n_contract_rejects_xc_basis_and_pcm_mismatches() -> None:
    mutations = (
        ("high_level_method", "xc", "pbe0"),
        ("thermal_method", "basis", "def2-qzvpd"),
        ("thermal_method", "pcm_eps", 37.0),
    )
    for method_key, setting, replacement in mutations:
        first = _successful_result("LiEC3_conf01", -30.0, -30.1)
        second = _successful_result("LiEC3_conf02", -30.2, -30.3)
        second[method_key][setting] = replacement
        signature_key = (
            "high_level_method_signature"
            if method_key == "high_level_method"
            else "thermal_method_signature"
        )
        second[signature_key] = collect._method_payload_signature(second[method_key])
        try:
            collect._validated_common_contract(
                3, [(first["tag"], first), (second["tag"], second)]
            )
        except ValueError as exc:
            assert "physical_" in str(exc)
        else:
            raise AssertionError(
                f"within-n physical mismatch {method_key}.{setting} was accepted"
            )


def test_collection_comparability_fields_are_flattened_for_renderers() -> None:
    contract = {
        "warnings": ["different physical methods across n"],
        "cross_n_comparison_status": (
            "physical_method_mismatch_reported_no_cross_n_energy_combination"
        ),
        "aggregation_scope": "within_n_only",
        "cross_n_energy_combination_performed": False,
    }
    diagnostic = collect._collection_comparability_diagnostic(
        contract, None, has_successful_results=True
    )
    rows = [{"status": "success"}]

    collect._annotate_collection_comparability(rows, diagnostic)

    assert diagnostic["status"] == "warning"
    assert rows[0]["status"] == "success"
    assert rows[0]["collection_comparability_status"] == "warning"
    assert rows[0]["collection_comparability_message"] == (
        "different physical methods across n"
    )
    assert rows[0]["cross_n_comparison_status"] == (
        "physical_method_mismatch_reported_no_cross_n_energy_combination"
    )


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
    data = _successful_result(
        "conf01", -10.0, -10.1, thermal_model="rrho"
    )
    summary = collect._sampled_state_minima(1, [("conf01", data)], 1, None)

    assert "rrho" in summary["models"]
    assert "qrrho" not in summary["models"]
    assert "computed_V_vs_Li_qrrho" not in summary


def test_one_sign_frequency_recovery_marks_sampled_minimum_not_guaranteed() -> None:
    data = _successful_result("conf01", -10.0, -10.1)
    data["_collector_frequency_recovery"] = {
        "partial_sign_success": True,
        "minimum_not_guaranteed": True,
        "linked_hessian_cycle_limit": 10,
        "linked_hessian_cycles_used": 2,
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
    assert summary["frequency_recovery_linked_hessian_cycle_limit_by_tag"] == {
        "conf01": 10
    }
    assert summary["frequency_recovery_linked_hessian_cycles_used_by_tag"] == {
        "conf01": 2
    }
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


def test_safe_radical_analysis_isolates_contract_error_to_one_row(
    tmp_path: Path,
) -> None:
    tag = "invalid_radical"
    job_root = tmp_path / tag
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
                "stage": "radical_fragment_analysis",
                "tag": tag,
                "status": "success",
                "direction": "reduction",
            }
        ),
        encoding="utf-8",
    )

    fields = collect._safe_radical_analysis_fields(job_root, tag, "reduction")

    assert fields["radical_analysis_status"] == "invalid_artifact"
    assert fields["radical_analysis_error"].startswith("ValueError:")
    assert "schema_version" in fields["radical_analysis_error"]
    assert fields["radical_analysis_json"] is None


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
