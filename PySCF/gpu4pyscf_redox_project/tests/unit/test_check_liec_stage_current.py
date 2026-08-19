from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import check_liec_stage_current as current  # noqa: E402


TAG = "LiEC2_conf01_fixture"
DIRECTION = "reduction"


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _write_xyz(path: Path, z: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"2\nfixture\nLi 0.0 0.0 {z:.10f}\nO 1.0 0.0 0.0\n",
        encoding="utf-8",
    )


def _geometry_optimization_record() -> dict:
    return {
        "converged": True,
        "maxsteps": 200,
        "convergence_thresholds": dict(current._expected_geometry_thresholds()),
        "optimizer_options": {},
        "scf_convergence_gate": {
            "enabled": True,
            "all_returned_gradients_scf_converged": True,
            "geometry_evaluations": 1,
            "scf_retry_attempts": 0,
            "evaluations": [
                {
                    "evaluation": 1,
                    "scf_converged": True,
                    "gradient_evaluated": True,
                    "attempts": [{"attempt": 1, "converged": True}],
                }
            ],
        },
    }


def _fixture(tmp_path: Path) -> tuple[current.ExpectedRun, dict[str, Path]]:
    versions = current.current_software_versions()
    expected = current.ExpectedRun(
        device="gpu",
        opt_xc="wb97x-d3bj",
        opt_basis="def2-svpd",
        final_xc="wb97x-d3bj",
        final_basis="def2-tzvpd",
        pcm_method="IEF-PCM",
        pcm_eps=33.6,
        pcm_lebedev_order=29,
        initial_maxsteps=200,
        thermal_model="both",
        thermal_phase="pcm",
    )
    input_xyz = tmp_path / "prepared" / "input.xyz"
    optimized_xyz = tmp_path / "stage1" / "optimized.xyz"
    relaxed_xyz = tmp_path / "stage4" / "relaxed.xyz"
    _write_xyz(input_xyz, 0.0)
    _write_xyz(optimized_xyz, 0.1)
    _write_xyz(relaxed_xyz, 0.2)

    metadata_path = tmp_path / "prepared" / "metadata.json"
    _write_json(metadata_path, {"tag": TAG, "xyz_path": "./input.xyz"})

    opt_method, final_method = current._expected_method_payloads(expected)
    reference_state = {"charge": 1, "spin": 0}
    states = {
        "reference_q": reference_state,
        "reduction_q_minus_1": {"charge": 0, "spin": 1},
        "oxidation_q_plus_1": {"charge": 2, "spin": 1},
    }
    stage1_path = tmp_path / "stage1" / "result.json"
    stage1 = {
        "schema_version": 1,
        "stage": "stage1_optimize_reference_q",
        "tag": TAG,
        "status": "success",
        "input_metadata_json": str(metadata_path.resolve()),
        "input_metadata_sha256": current.file_sha256(metadata_path),
        "input_xyz_path": str(input_xyz.resolve()),
        "input_xyz_sha256": current.file_sha256(input_xyz),
        "optimized_xyz_path": str(optimized_xyz.resolve()),
        "geometry_sha256": current.geometry_sha256(optimized_xyz),
        "geometry_optimization": _geometry_optimization_record(),
        "reference_state": reference_state,
        "states": states,
        "method": opt_method,
        "method_signature": current.settings_signature(opt_method),
        "software_versions": versions,
        "device": "gpu",
    }
    _write_json(stage1_path, stage1)

    stage2_path = tmp_path / "stage2" / "result.json"
    stage2 = {
        "schema_version": 1,
        "stage": "stage2_frontier_screen_q",
        "tag": TAG,
        "status": "success",
        "input_opt_json": str(stage1_path.resolve()),
        "input_opt_json_sha256": current.file_sha256(stage1_path),
        "optimized_xyz_path": str(optimized_xyz.resolve()),
        "geometry_sha256": current.geometry_sha256(optimized_xyz),
        "reference_state": reference_state,
        "states": states,
        "reference_energy_hartree": -100.0,
        "frontier": {"window": 3},
        "reference_energy_method": final_method,
        "reference_energy_method_signature": current.settings_signature(final_method),
        "software_versions": versions,
        "device": "gpu",
    }
    _write_json(stage2_path, stage2)

    stage4_path = tmp_path / "stage4" / "result.json"
    stage4 = {
        "schema_version": 2,
        "stage": "stage4_adiabatic_relaxation",
        "tag": TAG,
        "status": "success",
        "direction": DIRECTION,
        "input_frontier_json": str(stage2_path.resolve()),
        "input_frontier_json_sha256": current.file_sha256(stage2_path),
        "reference_xyz_path": str(optimized_xyz.resolve()),
        "reference_geometry_sha256": current.geometry_sha256(optimized_xyz),
        "initial_geometry_source": "stage1_optimized",
        "relaxed_xyz_path": str(relaxed_xyz.resolve()),
        "relaxed_geometry_sha256": current.geometry_sha256(relaxed_xyz),
        "geometry_optimization": _geometry_optimization_record(),
        "reference_state": reference_state,
        "target_state": states["reduction_q_minus_1"],
        "reference_energy_hartree": -100.0,
        "reference_energy_reused_from_stage2": True,
        "geometry_optimization_method": opt_method,
        "geometry_optimization_method_signature": current.settings_signature(opt_method),
        "final_energy_method": final_method,
        "final_energy_method_signature": current.settings_signature(final_method),
        "software_versions": versions,
        "device": "gpu",
    }
    _write_json(stage4_path, stage4)

    profile_path = tmp_path / "profile.json"
    profile = json.loads(
        (
            PROJECT_ROOT
            / "profiles"
            / "reference_electrode.LiEC_PCM_33p6_vacuum1p4V.json"
        ).read_text(encoding="utf-8")
    )
    _write_json(profile_path, profile)
    profile, profile_signature = current._normalized_reference_profile(
        profile_path, expected
    )
    qrrho_settings = profile["thermal_qrrho"]
    hessian_policy, qrrho_implementation_id = current._expected_thermal_constants()
    thermal_protocol = {
        "schema_version": 2,
        "thermal_phase": "pcm",
        "method": opt_method,
        "thermal_model": "both",
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "frequency_scale_factor": 1.0,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
        "qrrho_settings": qrrho_settings,
        "qrrho_implementation_id": qrrho_implementation_id,
        "hessian_policy_id": hessian_policy["policy_id"],
        "hessian_capability_policy": hessian_policy,
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "imaginary_frequency_policy": {
            "diagnostic_classifier_thresholds_cm1": [20.0, 50.0],
            "thermochemistry_hard_gate": "fail_on_any_nonpositive_frequency",
            "nonpositive_mode_abs_or_drop_allowed": False,
        },
    }
    state_paths = {}
    state_records = {}
    for prefix, label in (
        ("reference", "reference_q"),
        ("target", "reduction_q_minus_1"),
    ):
        npz_path = tmp_path / "stage5" / f"{prefix}.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        npz_path.write_bytes(f"{prefix}-frequency-data".encode())
        state_path = tmp_path / "stage5" / f"{prefix}.json"
        electronic_state = reference_state if prefix == "reference" else states[label]
        xyz_path = optimized_xyz if prefix == "reference" else relaxed_xyz
        geometry_hash = current.geometry_sha256(xyz_path)
        thermal_signature = current.settings_signature(thermal_protocol)
        artifact_identity = {
            "schema_version": 2,
            "stage": "stage5_direct_solution_state_thermochemistry",
            "tag": TAG,
            "state_label": label,
            "state": {
                "charge": electronic_state["charge"],
                "spin": electronic_state["spin"],
            },
            "thermal_phase": "pcm",
            "geometry_sha256": geometry_hash,
            "method_signature": current.settings_signature(opt_method),
            "thermal_signature": thermal_signature,
            "device": "gpu",
            "software_versions": versions,
        }
        state = {
            "schema_version": 2,
            "stage": "stage5_direct_solution_state_thermochemistry",
            "status": "success",
            "tag": TAG,
            "state_label": label,
            "state": electronic_state,
            "thermal_phase": "pcm",
            "device": "gpu",
            "artifact_id": current.settings_signature(artifact_identity),
            "artifact_identity": artifact_identity,
            "thermal_protocol": thermal_protocol,
            "thermal_signature": thermal_signature,
            "xyz_path": str(xyz_path.resolve()),
            "geometry_sha256": geometry_hash,
            "method": opt_method,
            "method_signature": current.settings_signature(opt_method),
            "thermochemistry_json_path": str(state_path.resolve()),
            "frequency_artifact_npz": str(npz_path.resolve()),
            "frequency_artifact_npz_sha256": current.file_sha256(npz_path),
            "software_versions": versions,
        }
        _write_json(state_path, state)
        state_paths[prefix] = state_path
        state_records[prefix] = state

    stage5_path = tmp_path / "stage5" / "result.json"
    stage5 = {
        "schema_version": 2,
        "stage": "stage5_direct_solution_thermochemistry",
        "tag": TAG,
        "status": "success",
        "direction": DIRECTION,
        "input_frontier_json": str(stage2_path.resolve()),
        "input_frontier_json_sha256": current.file_sha256(stage2_path),
        "input_adiabatic_json": str(stage4_path.resolve()),
        "input_adiabatic_json_sha256": current.file_sha256(stage4_path),
        "input_reference_profile_json": str(profile_path.resolve()),
        "input_reference_profile_json_sha256": current.file_sha256(profile_path),
        "reference_profile_signature": profile_signature,
        "reference_profile": profile,
        "reference_geometry_sha256": current.geometry_sha256(optimized_xyz),
        "target_geometry_sha256": current.geometry_sha256(relaxed_xyz),
        "thermal_model": "both",
        "thermal_phase": "pcm",
        "temperature_K": 298.15,
        "pressure_Pa": 101325.0,
        "frequency_scale_factor": 1.0,
        "max_center_gradient_au": 3.0e-4,
        "max_hessian_antisymmetry": 1.0e-5,
        "thermal_qrrho": qrrho_settings,
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "hessian_policy_id": hessian_policy["policy_id"],
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "fragmented_target_override_used": False,
        "high_level_method": final_method,
        "high_level_method_signature": current.settings_signature(final_method),
        "thermal_method": opt_method,
        "thermal_method_signature": current.settings_signature(opt_method),
        "reference_state_artifact_id": state_records["reference"]["artifact_id"],
        "target_state_artifact_id": state_records["target"]["artifact_id"],
        "reference_thermal_signature": state_records["reference"]["thermal_signature"],
        "target_thermal_signature": state_records["target"]["thermal_signature"],
        "reference_state_thermochemistry_json": str(state_paths["reference"].resolve()),
        "reference_state_thermochemistry_json_sha256": current.file_sha256(
            state_paths["reference"]
        ),
        "target_state_thermochemistry_json": str(state_paths["target"].resolve()),
        "target_state_thermochemistry_json_sha256": current.file_sha256(
            state_paths["target"]
        ),
        "software_versions": versions,
        "device": "gpu",
    }
    _write_json(stage5_path, stage5)
    return expected, {
        "metadata": metadata_path,
        "input_xyz": input_xyz,
        "stage1": stage1_path,
        "stage2": stage2_path,
        "stage4": stage4_path,
        "profile": profile_path,
        "reference_npz": Path(
            json.loads(state_paths["reference"].read_text())["frequency_artifact_npz"]
        ),
        "stage5": stage5_path,
    }


@pytest.mark.unit
def test_all_blocking_stage_artifacts_are_current(tmp_path: Path) -> None:
    expected, paths = _fixture(tmp_path)

    current.validate_stage_current(
        stage="stage1",
        result_json=paths["stage1"],
        tag=TAG,
        metadata_json=paths["metadata"],
        expected=expected,
    )
    current.validate_stage_current(
        stage="stage2",
        result_json=paths["stage2"],
        tag=TAG,
        stage1_json=paths["stage1"],
        expected=expected,
    )
    current.validate_stage_current(
        stage="stage4",
        result_json=paths["stage4"],
        tag=TAG,
        direction=DIRECTION,
        stage2_json=paths["stage2"],
        expected=expected,
    )
    current.validate_stage_current(
        stage="stage5",
        result_json=paths["stage5"],
        tag=TAG,
        direction=DIRECTION,
        stage2_json=paths["stage2"],
        stage4_json=paths["stage4"],
        reference_profile_json=paths["profile"],
        expected=expected,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stage", "mutation", "error_pattern"),
    [
        ("stage1", "gate_disabled", "SCF convergence gate is not enabled"),
        ("stage4", "missing_gate", "SCF convergence gate evidence is missing"),
        (
            "stage4",
            "unconverged_returned_gradient",
            "returned geometry gradient without converged SCF evidence",
        ),
        ("stage1", "changed_threshold", "convergence thresholds differ"),
        ("stage4", "missing_thresholds", "convergence thresholds differ"),
        (
            "stage1",
            "boolean_evaluation_count",
            "geometry_evaluations must be an integer",
        ),
        ("stage4", "empty_evaluations", "geometry_evaluations must be an integer"),
        ("stage1", "evaluation_count_mismatch", "evaluations length does not match"),
        ("stage4", "entry_scf_false", "evaluation 0 is not SCF-converged"),
        (
            "stage1",
            "entry_gradient_false",
            "evaluation 0 did not evaluate a gradient",
        ),
        ("stage4", "empty_attempts", "evaluation 0 has no SCF attempts"),
        ("stage1", "retry_count_mismatch", "scf_retry_attempts is inconsistent"),
    ],
)
def test_geometry_stage_reuse_requires_current_scf_gate_and_thresholds(
    tmp_path: Path, stage: str, mutation: str, error_pattern: str
) -> None:
    expected, paths = _fixture(tmp_path)
    result_path = paths[stage]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    optimization = result["geometry_optimization"]
    gate = optimization.get("scf_convergence_gate")
    if mutation == "gate_disabled":
        gate["enabled"] = False
    elif mutation == "missing_gate":
        optimization.pop("scf_convergence_gate")
    elif mutation == "unconverged_returned_gradient":
        gate["all_returned_gradients_scf_converged"] = False
    elif mutation == "changed_threshold":
        optimization["convergence_thresholds"]["convergence_grms"] *= 10.0
    elif mutation == "missing_thresholds":
        optimization.pop("convergence_thresholds")
    elif mutation == "boolean_evaluation_count":
        gate["geometry_evaluations"] = True
    elif mutation == "empty_evaluations":
        gate["geometry_evaluations"] = 0
        gate["evaluations"] = []
    elif mutation == "evaluation_count_mismatch":
        gate["geometry_evaluations"] = 2
    elif mutation == "entry_scf_false":
        gate["evaluations"][0]["scf_converged"] = False
    elif mutation == "entry_gradient_false":
        gate["evaluations"][0]["gradient_evaluated"] = False
    elif mutation == "empty_attempts":
        gate["evaluations"][0]["attempts"] = []
    elif mutation == "retry_count_mismatch":
        gate["scf_retry_attempts"] = 1
    else:  # pragma: no cover - parametrization is closed above
        raise AssertionError(mutation)
    _write_json(result_path, result)

    kwargs = {
        "stage": stage,
        "result_json": result_path,
        "tag": TAG,
        "expected": expected,
    }
    if stage == "stage1":
        kwargs["metadata_json"] = paths["metadata"]
    else:
        kwargs["direction"] = DIRECTION
        kwargs["stage2_json"] = paths["stage2"]
    with pytest.raises(current.StageCurrentError, match=error_pattern):
        current.validate_stage_current(**kwargs)


@pytest.mark.unit
def test_stage1_rejects_changed_prepared_xyz(tmp_path: Path) -> None:
    expected, paths = _fixture(tmp_path)
    _write_xyz(paths["input_xyz"], 9.0)

    with pytest.raises(current.StageCurrentError, match="SHA256 mismatch"):
        current.validate_stage_current(
            stage="stage1",
            result_json=paths["stage1"],
            tag=TAG,
            metadata_json=paths["metadata"],
            expected=expected,
        )


@pytest.mark.unit
def test_stage2_rejects_replaced_stage1_json(tmp_path: Path) -> None:
    expected, paths = _fixture(tmp_path)
    stage1 = json.loads(paths["stage1"].read_text(encoding="utf-8"))
    stage1["wall_time_sec"] = 99
    _write_json(paths["stage1"], stage1)

    with pytest.raises(current.StageCurrentError, match="SHA256 mismatch"):
        current.validate_stage_current(
            stage="stage2",
            result_json=paths["stage2"],
            tag=TAG,
            stage1_json=paths["stage1"],
            expected=expected,
        )


@pytest.mark.unit
def test_stage2_rejects_a_different_but_internally_signed_method(tmp_path: Path) -> None:
    expected, paths = _fixture(tmp_path)
    stage2 = json.loads(paths["stage2"].read_text(encoding="utf-8"))
    stage2["reference_energy_method"]["basis"] = "def2-qzvpd"
    stage2["reference_energy_method_signature"] = current.settings_signature(
        stage2["reference_energy_method"]
    )
    _write_json(paths["stage2"], stage2)

    with pytest.raises(current.StageCurrentError, match="basis mismatch"):
        current.validate_stage_current(
            stage="stage2",
            result_json=paths["stage2"],
            tag=TAG,
            stage1_json=paths["stage1"],
            expected=expected,
        )


@pytest.mark.unit
def test_stage4_rejects_direction_mismatch(tmp_path: Path) -> None:
    expected, paths = _fixture(tmp_path)

    with pytest.raises(current.StageCurrentError, match="direction mismatch"):
        current.validate_stage_current(
            stage="stage4",
            result_json=paths["stage4"],
            tag=TAG,
            direction="oxidation",
            stage2_json=paths["stage2"],
            expected=expected,
        )


@pytest.mark.unit
@pytest.mark.parametrize("artifact", ["profile", "reference_npz"])
def test_stage5_rejects_changed_profile_or_state_artifact(
    tmp_path: Path, artifact: str
) -> None:
    expected, paths = _fixture(tmp_path)
    paths[artifact].write_bytes(b"changed")

    with pytest.raises(current.StageCurrentError, match="SHA256 mismatch"):
        current.validate_stage_current(
            stage="stage5",
            result_json=paths["stage5"],
            tag=TAG,
            direction=DIRECTION,
            stage2_json=paths["stage2"],
            stage4_json=paths["stage4"],
            reference_profile_json=paths["profile"],
            expected=expected,
        )


@pytest.mark.unit
def test_validator_fails_closed_on_non_object_json(tmp_path: Path) -> None:
    result = tmp_path / "result.json"
    result.write_text("[]\n", encoding="utf-8")
    expected, paths = _fixture(tmp_path / "fixture")

    with pytest.raises(current.StageCurrentError, match="not a JSON object"):
        current.validate_stage_current(
            stage="stage1",
            result_json=result,
            tag=TAG,
            metadata_json=paths["metadata"],
            expected=expected,
        )
