from __future__ import annotations

import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import collect_liec_n_pcm_results as collect  # noqa: E402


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
    opt_path = tmp_path / "opt.json"
    frontier_path = tmp_path / "frontier.json"
    adiabatic_path = tmp_path / "adiabatic.json"
    stage5_path = tmp_path / "stage5.json"
    xyz_path.write_text("1\nfixture\nLi 0 0 0\n", encoding="utf-8")
    opt_path.write_text(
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

    xyz_path.write_text("1\nchanged fixture\nLi 1 0 0\n", encoding="utf-8")
    valid, reason = collect._validate_stage5_upstreams(
        stage5_data, stage5_path, tag=tag, direction="reduction"
    )
    assert valid is False
    assert "stage1 input XYZ SHA256 mismatch" in str(reason)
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
