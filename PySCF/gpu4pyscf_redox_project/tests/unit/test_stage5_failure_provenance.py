from __future__ import annotations

import json
from pathlib import Path

import pytest

import stage5_direct_solution_thermochemistry as stage5
from redox_frequency import ImaginaryFrequencyError


@pytest.mark.unit
def test_failure_preserves_upstream_artifact_binding_and_frequency_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier_path = tmp_path / "frontier.json"
    adiabatic_path = tmp_path / "adiabatic.json"
    output_dir = tmp_path / "results_stage5"
    tag = "case_conf01"

    frontier = {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": "stage2_frontier_screen_q",
        "tag": tag,
        "status": "success",
        "software_versions": {},
    }
    frontier_path.write_text(json.dumps(frontier), encoding="utf-8")
    frontier_sha256 = stage5.file_sha256(frontier_path)
    adiabatic = {
        "schema_version": stage5.SCHEMA_VERSION_V2,
        "stage": "stage4_adiabatic_relaxation",
        "tag": tag,
        "status": "success",
        "direction": "reduction",
        "input_frontier_json": str(frontier_path.resolve()),
        "input_frontier_json_sha256": frontier_sha256,
        "software_versions": {},
    }
    adiabatic_path.write_text(json.dumps(adiabatic), encoding="utf-8")
    adiabatic_sha256 = stage5.file_sha256(adiabatic_path)

    original_error = ImaginaryFrequencyError(
        state_label="reference_q",
        classification="warning_floppy_or_numerical",
        frequencies_cm1=[-12.0, 25.0],
        negative_mode_indices=[0],
        diagnostic_json_path=str(tmp_path / "imaginary.json"),
        diagnostic_npz_path=str(tmp_path / "imaginary.npz"),
        displaced_seed_xyz=[
            {
                "mode_index_zero_based": 0,
                "plus_xyz_path": str(tmp_path / "plus.xyz"),
                "minus_xyz_path": str(tmp_path / "minus.xyz"),
            }
        ],
    )

    def fail_version_validation(*args: object, **kwargs: object) -> None:
        raise original_error

    monkeypatch.setattr(stage5, "require_software_versions_match", fail_version_validation)

    with pytest.raises(ImaginaryFrequencyError) as raised:
        stage5.direct_solution_thermochemistry(
            frontier_json=str(frontier_path),
            adiabatic_json=str(adiabatic_path),
            reference_profile_json=str(tmp_path / "reference-profile.json"),
            output_dir=str(output_dir),
            direction="reduction",
            thermal_model="qrrho",
            thermal_phase="pcm",
        )
    assert raised.value is original_error

    failure_path = (
        output_dir
        / "reduction"
        / "json"
        / f"{tag}.direct_solution_reduction.json"
    )
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert failure["tag"] == tag
    assert failure["direction"] == "reduction"
    assert failure["input_frontier_json"] == str(frontier_path.resolve())
    assert failure["input_adiabatic_json"] == str(adiabatic_path.resolve())
    assert failure["input_frontier_json_sha256"] == frontier_sha256
    assert failure["input_adiabatic_json_sha256"] == adiabatic_sha256
    diagnostic = failure["error"]["imaginary_frequency"]
    assert diagnostic["state_label"] == "reference_q"
    assert diagnostic["diagnostic_json_path"] == str(tmp_path / "imaginary.json")
    assert diagnostic["diagnostic_npz_path"] == str(tmp_path / "imaginary.npz")
