from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import stage5_direct_solution_thermochemistry as stage5
from redox_frequency import ImaginaryFrequencyError


def _pcm_method() -> dict[str, object]:
    return {
        "xc": "b3lyp",
        "basis": "test",
        "solvent_model": "pcm",
        "pcm_method": "IEF-PCM",
        "pcm_eps": 33.6,
        "pcm_lebedev_order": 29,
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _reference_state_result(
    tmp_path: Path,
    *,
    tag: str = "case_conf01",
    geometry_hash: str = "stage1-geometry",
    frequencies: tuple[float, ...] = (31.0, 82.0, 412.0),
) -> dict[str, object]:
    method = _pcm_method()
    thermal_protocol = {
        "thermal_phase": "pcm",
        "thermal_model": "qrrho",
        "temperature_K": 298.15,
    }
    state_root = tmp_path / "state"
    npz_path = state_root / f"{tag}.reference_q.frequency_data.npz"
    json_path = state_root / f"{tag}.reference_q.thermochemistry.json"
    state_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, frequencies_cm1=np.asarray(frequencies, dtype=float))
    result: dict[str, object] = {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": stage5.STATE_STAGE_NAME,
        "status": "success",
        "artifact_id": "reference-state-artifact",
        "tag": tag,
        "state_label": "reference_q",
        "state": {"charge": 0, "spin": 0},
        "thermal_phase": "pcm",
        "geometry_sha256": geometry_hash,
        "method": method,
        "method_signature": stage5.settings_signature(method),
        "thermal_protocol": thermal_protocol,
        "thermal_signature": stage5.settings_signature(thermal_protocol),
        "frequencies_cm1": list(frequencies),
        "thermochemistry_json_path": str(json_path.resolve()),
        "frequency_artifact_npz": str(npz_path.resolve()),
        "frequency_artifact_npz_sha256": stage5.file_sha256(npz_path),
        "device": "gpu",
    }
    _write_json(json_path, result)
    return result


def _stage1_payload() -> dict[str, object]:
    method = _pcm_method()
    return {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": "stage1_optimize_reference_q",
        "status": "success",
        "tag": "case_conf01",
        "device": "gpu",
        "geometry_sha256": "stage1-geometry",
        "method": method,
        "method_signature": stage5.settings_signature(method),
    }


def _reference_profile_args(tmp_path: Path) -> dict[str, object]:
    path = tmp_path / "reference-profile.json"
    _write_json(path, {"profile": "test"})
    return {
        "reference_profile_path": path.resolve(),
        "reference_profile_sha256": stage5.file_sha256(path),
        "reference_profile_id": "test-reference-profile-signature",
    }


@pytest.mark.unit
def test_reference_partial_success_is_content_addressed_and_binds_positive_npz(
    tmp_path: Path,
) -> None:
    reference = _reference_state_result(tmp_path)
    stage1 = _stage1_payload()
    stage1_path = tmp_path / "stage1.json"
    frontier_path = tmp_path / "stage2.json"
    _write_json(stage1_path, stage1)
    _write_json(frontier_path, {"stage": "stage2_frontier_screen_q"})

    binding = stage5._write_reference_state_partial_success(
        output_dir=str(tmp_path / "stage5"),
        direction="reduction",
        tag="case_conf01",
        reference_result=reference,
        frontier_path=frontier_path.resolve(),
        frontier_sha256=stage5.file_sha256(frontier_path),
        stage1_path=stage1_path.resolve(),
        stage1_sha256=stage5.file_sha256(stage1_path),
        stage1=stage1,
        device="gpu",
        **_reference_profile_args(tmp_path),
    )
    artifact_path = Path(str(binding["artifact_json_path"]))
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert binding["status"] == "success_reference_state_only"
    assert binding["whole_stage5_success"] is False
    assert binding["artifact_json_sha256"] == stage5.file_sha256(artifact_path)
    assert artifact["stage"] == stage5.REFERENCE_PARTIAL_SUCCESS_STAGE_NAME
    assert artifact["status"] == "success_reference_state_only"
    assert artifact["whole_stage5_success"] is False
    assert artifact["state_label"] == "reference_q"
    assert artifact["stage1_geometry_sha256"] == "stage1-geometry"
    assert artifact["projected_vibrational_frequency_gate"] == {
        "finite": True,
        "strictly_positive": True,
        "count": 3,
    }
    assert all(
        value > 0.0 for value in artifact["projected_vibrational_frequencies_cm1"]
    )
    assert artifact["frequency_artifact_npz_sha256"] == binding[
        "frequency_artifact_npz_sha256"
    ]

    # A second publication resolves to exactly the same immutable proof.
    assert stage5._write_reference_state_partial_success(
        output_dir=str(tmp_path / "stage5"),
        direction="reduction",
        tag="case_conf01",
        reference_result=reference,
        frontier_path=frontier_path.resolve(),
        frontier_sha256=stage5.file_sha256(frontier_path),
        stage1_path=stage1_path.resolve(),
        stage1_sha256=stage5.file_sha256(stage1_path),
        stage1=stage1,
        device="gpu",
        **_reference_profile_args(tmp_path),
    ) == binding


@pytest.mark.unit
@pytest.mark.parametrize("frequencies", [(-1.0, 20.0), (float("nan"), 20.0), ()])
def test_reference_partial_success_rejects_nonpositive_or_unprovable_frequencies(
    tmp_path: Path,
    frequencies: tuple[float, ...],
) -> None:
    reference = _reference_state_result(tmp_path, frequencies=frequencies)
    stage1 = _stage1_payload()
    stage1_path = tmp_path / "stage1.json"
    frontier_path = tmp_path / "stage2.json"
    _write_json(stage1_path, stage1)
    _write_json(frontier_path, {})

    with pytest.raises(RuntimeError, match="finite, strictly positive"):
        stage5._write_reference_state_partial_success(
            output_dir=str(tmp_path / "stage5"),
            direction="reduction",
            tag="case_conf01",
            reference_result=reference,
            frontier_path=frontier_path.resolve(),
            frontier_sha256=stage5.file_sha256(frontier_path),
            stage1_path=stage1_path.resolve(),
            stage1_sha256=stage5.file_sha256(stage1_path),
            stage1=stage1,
            device="gpu",
            **_reference_profile_args(tmp_path),
        )


@pytest.mark.unit
def test_target_imaginary_failure_publishes_reference_partial_success_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tag = "case_conf01"
    output_dir = tmp_path / "stage5"
    method = _pcm_method()
    method_signature = stage5.settings_signature(method)
    stage1 = {
        **_stage1_payload(),
        "geometry_optimization": {"converged": True},
        "integrity": {"intact": True},
        "fragment_warnings": [],
    }
    stage1_path = tmp_path / "stage1.json"
    _write_json(stage1_path, stage1)
    frontier = {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": "stage2_frontier_screen_q",
        "status": "success",
        "tag": tag,
        "device": "gpu",
        "software_versions": {},
        "input_opt_json": str(stage1_path.resolve()),
        "input_opt_json_sha256": stage5.file_sha256(stage1_path),
        "reference_energy_method": method,
        "reference_energy_method_signature": method_signature,
        "reference_energy_hartree": -100.0,
        "reference_state": {"charge": 0, "spin": 0},
        "optimized_xyz_path": str(tmp_path / "reference.xyz"),
        "geometry_sha256": "stage1-geometry",
    }
    frontier_path = tmp_path / "stage2.json"
    _write_json(frontier_path, frontier)
    adiabatic = {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": "stage4_adiabatic_relaxation",
        "status": "success",
        "tag": tag,
        "direction": "reduction",
        "device": "gpu",
        "software_versions": {},
        "input_frontier_json": str(frontier_path.resolve()),
        "input_frontier_json_sha256": stage5.file_sha256(frontier_path),
        "final_energy_method": method,
        "final_energy_method_signature": method_signature,
        "geometry_optimization_method": method,
        "reference_energy_hartree": -100.0,
        "target_relaxed_energy_hartree": -100.1,
        "target_state": {"charge": -1, "spin": 1},
        "relaxed_xyz_path": str(tmp_path / "target.xyz"),
        "relaxed_geometry_sha256": "target-geometry",
        "geometry_optimization": {"converged": True},
        "integrity": {"intact": True},
    }
    adiabatic_path = tmp_path / "stage4.json"
    _write_json(adiabatic_path, adiabatic)

    monkeypatch.setattr(stage5, "require_software_versions_match", lambda *a, **k: None)
    monkeypatch.setattr(stage5, "require_execution_backend_match", lambda *a, **k: None)
    monkeypatch.setattr(stage5, "_resolved_thermal_method", lambda value, phase: dict(value))
    monkeypatch.setattr(
        stage5,
        "load_reference_profile",
        lambda *a, **k: {
            "thermal_qrrho": {
                "frequency_scale_factor": 1.0,
                "reference_frequency_cm1": 100.0,
                "alpha": 4.0,
                "numerical_frequency_cutoff_cm1": 1.0,
            }
        },
    )
    monkeypatch.setattr(stage5, "reference_profile_signature", lambda value: "profile")
    reference_profile_path = tmp_path / "reference-profile.json"
    _write_json(reference_profile_path, {})

    reference = _reference_state_result(tmp_path, tag=tag)

    def fake_compute(**kwargs: object) -> dict[str, object]:
        if kwargs["state_label"] == "reference_q":
            return reference
        raise ImaginaryFrequencyError(
            state_label="reduction_q_minus_1",
            classification="fail_material_imaginary_mode",
            frequencies_cm1=[-45.0, 20.0],
            negative_mode_indices=[0],
            diagnostic_json_path=str(tmp_path / "target-imaginary.json"),
            diagnostic_npz_path=str(tmp_path / "target-imaginary.npz"),
            displaced_seed_xyz=[],
        )

    monkeypatch.setattr(stage5, "compute_state_thermochemistry", fake_compute)

    with pytest.raises(ImaginaryFrequencyError):
        stage5.direct_solution_thermochemistry(
            frontier_json=str(frontier_path),
            adiabatic_json=str(adiabatic_path),
            reference_profile_json=str(reference_profile_path),
            output_dir=str(output_dir),
            direction="reduction",
            thermal_model="qrrho",
            thermal_phase="pcm",
        )

    failure_path = (
        output_dir / "reduction" / "json" / f"{tag}.direct_solution_reduction.json"
    )
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    binding = failure["reference_state_partial_success"]
    assert binding["status"] == "success_reference_state_only"
    assert binding["state_label"] == "reference_q"
    assert binding["whole_stage5_success"] is False
    artifact_path = Path(binding["artifact_json_path"])
    assert binding["artifact_json_sha256"] == stage5.file_sha256(artifact_path)
    assert binding["frequency_artifact_npz_sha256"] == stage5.file_sha256(
        binding["frequency_artifact_npz"]
    )
    assert failure["input_reference_profile_json_sha256"] == stage5.file_sha256(
        reference_profile_path
    )
    assert failure["reference_profile_signature"] == "profile"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["input_reference_profile_json_sha256"] == stage5.file_sha256(
        reference_profile_path
    )
    assert artifact["reference_profile_signature"] == "profile"
    assert failure["error"]["imaginary_frequency"]["state_label"] == (
        "reduction_q_minus_1"
    )
