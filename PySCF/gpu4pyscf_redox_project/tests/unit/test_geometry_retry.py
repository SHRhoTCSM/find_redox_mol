from __future__ import annotations

import json
from pathlib import Path

import pytest

from redox_common import (
    GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
    geometry_retry_method_signature,
)
from prepare_geometry_retry import (
    _rms_displacement,
    analyze_recent_progress,
    classify_failure,
    prepare_retry_checkpoint,
    read_xyz_trajectory,
    select_safe_frame,
)


def _write_trajectory(
    path: Path,
    energies: list[float | None],
    gradients=None,
    *,
    attempt_id: str | None = "attempt-0",
) -> None:
    gradients = gradients or [None] * len(energies)
    blocks = []
    for index, (energy, gradient) in enumerate(zip(energies, gradients)):
        gradient_text = (
            ""
            if gradient is None
            else (
                " gradient_metric=atom_norm"
                f" gradient_rms_au={gradient:.8e}"
                f" gradient_max_au={2*gradient:.8e}"
            )
        )
        energy_text = "n/a" if energy is None else f"{energy:.10f}"
        attempt_text = (
            f" geometry_attempt_id={attempt_id}" if attempt_id is not None else ""
        )
        blocks.append(
            "\n".join(
                [
                    "2",
                    f"fixture opt cycle={index} energy_Ha={energy_text}"
                    f"{gradient_text}{attempt_text}",
                    f"Li 0.0 0.0 {0.01 * index:.8f}",
                    "O  1.0 0.0 0.0",
                ]
            )
        )
    path.write_text("\n".join(blocks) + "\n", encoding="utf-8")


@pytest.mark.unit
def test_retry_selects_recent_lowest_energy_not_last_trial(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0, -10.2, -10.1], [0.3, 0.2, 0.25])

    frames = read_xyz_trajectory(trajectory)
    selected = select_safe_frame(frames, window=3)

    assert selected.frame_index == 1
    assert selected.energy_hartree == pytest.approx(-10.2)


@pytest.mark.unit
def test_retry_energy_tie_prefers_lower_gradient(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(
        trajectory,
        [-10.000000005, -10.000000000],
        [0.20, 0.05],
        attempt_id="attempt-a",
    )

    selected = select_safe_frame(read_xyz_trajectory(trajectory), window=2)

    assert selected.frame_index == 1


@pytest.mark.unit
def test_retry_rejects_window_without_finite_energy(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [None, None], [0.3, 0.2])

    with pytest.raises(ValueError, match="finite-energy"):
        select_safe_frame(read_xyz_trajectory(trajectory), window=2)


@pytest.mark.unit
def test_displacement_is_atom_norm_drms_not_3n_component_rms() -> None:
    assert _rms_displacement(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ) == pytest.approx(2.0**-0.5)


@pytest.mark.unit
def test_progress_prefers_gradient_or_energy_evidence(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0, -10.01, -10.02], [0.3, 0.2, 0.1])

    progress = analyze_recent_progress(read_xyz_trajectory(trajectory), window=3)

    assert progress["classification"] == "progressing"
    assert progress["optimizer_adjustment"] == "normal_trust_continuation"
    assert progress["gradient_rms_ratio_last_over_first"] == pytest.approx(1.0 / 3.0)


@pytest.mark.unit
def test_growing_gradient_overrides_decreasing_energy(tmp_path: Path) -> None:
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0, -10.01, -10.02], [0.1, 0.2, 0.5])

    progress = analyze_recent_progress(read_xyz_trajectory(trajectory), window=3)

    assert progress["energy_delta_hartree"] < 0.0
    assert progress["gradient_rms_ratio_last_over_first"] == pytest.approx(5.0)
    assert progress["classification"] == "oscillating"
    assert progress["optimizer_adjustment"] == "reduced_trust_continuation"


@pytest.mark.unit
def test_retry_failure_classifier_is_bounded() -> None:
    assert classify_failure(
        {
            "error": {
                "type": "RuntimeError",
                "message": "Geometry optimization did not converge within 100 steps",
            }
        }
    ) == "maxsteps"
    assert classify_failure(
        {
            "error": {
                "type": "SCFConvergenceError",
                "message": "failed",
                "scf_context": {"geometry_evaluation": 4},
            }
        }
    ) == "geometry_point_scf"
    assert classify_failure(
        {"error": {"type": "CUDARuntimeError", "message": "out of memory"}}
    ) is None


@pytest.mark.unit
def test_physical_retry_signature_ignores_only_optimizer_controls() -> None:
    base = {
        "xc": "wb97x-d3bj",
        "basis": "def2-svpd",
        "pcm_eps": 33.6,
        "max_geometry_steps": 100,
    }
    continued = dict(base, max_geometry_steps=50)
    changed_method = dict(base, basis="def2-tzvpd")

    assert geometry_retry_method_signature(base) == geometry_retry_method_signature(
        continued
    )
    assert geometry_retry_method_signature(base) != geometry_retry_method_signature(
        changed_method
    )


@pytest.mark.unit
def test_checkpoint_archives_failure_and_records_force_semantics(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}\n", encoding="utf-8")
    failed = tmp_path / "failed.json"
    failed.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": "fixture",
                "status": "failed",
                "input_path": str(source),
                "geometry_attempt_id": "attempt-0",
                "retry_generation_id": "generation-a",
                "geometry_retry_identity": {
                    "schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
                    "charge": 1,
                    "spin": 0,
                    "physical_method_signature": "method",
                    "device": "gpu",
                },
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 100 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0, -10.3, -10.2], [0.3, 0.1, 0.15])

    result = prepare_retry_checkpoint(
        failed_json=failed,
        trajectory_xyz=trajectory,
        checkpoint_dir=tmp_path / "retry",
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_direction=None,
        progress_window=20,
        force_mode=0,
        expected_attempt_id="attempt-0",
        retry_generation_id="generation-a",
        max_retries=2,
    )

    assert result is not None
    assert result["force_mode"] == 0
    assert result["compatibility_strength"] == "strict_physical_identity"
    assert result["geometry_retry_identity"]["physical_method_signature"] == "method"
    assert result["selected_frame_index"] == 1
    assert result["optimizer_state_restored"] is False
    assert result["electronic_density_restored"] is False
    assert Path(result["checkpoint_xyz_path"]).is_file()
    assert Path(result["archived_failed_result_json"]).is_file()
    assert Path(result["archived_trajectory_xyz"]).is_file()
    immutable_path = Path(result["attempt_checkpoint_json"])
    active_path = Path(result["active_checkpoint_json"])
    assert json.loads(immutable_path.read_text(encoding="utf-8")) == result
    assert json.loads(active_path.read_text(encoding="utf-8")) == result


@pytest.mark.unit
def test_checkpoint_is_idempotent_and_immutable_per_failed_attempt(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}\n", encoding="utf-8")
    failed = tmp_path / "failed.json"
    identity = {
        "schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
        "initial_geometry_sha256": "geometry",
    }

    def write_failure(attempt_id: str, retry_round: int) -> None:
        failed.write_text(
            json.dumps(
                {
                    "stage": "stage1_optimize_reference_q",
                    "tag": "fixture",
                    "status": "failed",
                    "input_path": str(source),
                    "geometry_attempt_id": attempt_id,
                    "retry_generation_id": "generation-a",
                    "geometry_retry_identity": identity,
                    "geometry_optimization_start": {"retry_round": retry_round},
                    "error": {
                        "type": "RuntimeError",
                        "message": "Geometry optimization did not converge within 50 steps",
                    },
                }
            ),
            encoding="utf-8",
        )

    checkpoint_dir = tmp_path / "retry"
    trajectory = tmp_path / "trajectory.xyz"
    write_failure("attempt-0", 0)
    _write_trajectory(trajectory, [-10.0, -10.1], attempt_id="attempt-0")
    first = prepare_retry_checkpoint(
        failed_json=failed,
        trajectory_xyz=trajectory,
        checkpoint_dir=checkpoint_dir,
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_direction=None,
        progress_window=20,
        force_mode=0,
        expected_attempt_id="attempt-0",
        retry_generation_id="generation-a",
        max_retries=2,
    )
    assert first is not None
    immutable_path = Path(first["attempt_checkpoint_json"])
    immutable_bytes = immutable_path.read_bytes()

    repeated = prepare_retry_checkpoint(
        failed_json=failed,
        trajectory_xyz=trajectory,
        checkpoint_dir=checkpoint_dir,
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_direction=None,
        progress_window=20,
        force_mode=0,
        expected_attempt_id="attempt-0",
        retry_generation_id="generation-a",
        max_retries=2,
    )
    assert repeated == first

    write_failure("attempt-1", 1)
    _write_trajectory(trajectory, [-10.1, -10.2], attempt_id="attempt-1")
    second = prepare_retry_checkpoint(
        failed_json=failed,
        trajectory_xyz=trajectory,
        checkpoint_dir=checkpoint_dir,
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_direction=None,
        progress_window=20,
        force_mode=0,
        expected_attempt_id="attempt-1",
        retry_generation_id="generation-a",
        max_retries=2,
    )
    assert second is not None
    assert second["retry_round"] == 2
    assert immutable_path.read_bytes() == immutable_bytes


@pytest.mark.unit
def test_checkpoint_requires_strict_identity_unless_explicitly_allowed(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}\n", encoding="utf-8")
    failed = tmp_path / "failed.json"
    failed.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": "legacy",
                "status": "failed",
                "input_path": str(source),
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 100 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0], attempt_id=None)
    kwargs = {
        "failed_json": failed,
        "trajectory_xyz": trajectory,
        "checkpoint_dir": tmp_path / "retry",
        "expected_stage": "stage1_optimize_reference_q",
        "expected_tag": "legacy",
        "expected_direction": None,
        "progress_window": 20,
        "force_mode": 1,
        "expected_attempt_id": "manual-import",
        "retry_generation_id": "legacy-generation",
        "max_retries": 1,
    }
    with pytest.raises(RuntimeError, match="not bound"):
        prepare_retry_checkpoint(**kwargs)

    imported = prepare_retry_checkpoint(**kwargs, allow_legacy_identity=True)
    assert imported is not None
    assert imported["legacy_identity_import"] is True
    assert imported["compatibility_strength"].startswith("legacy_")


@pytest.mark.unit
def test_retry_budget_persists_and_force1_generation_does_not_collide(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}\n", encoding="utf-8")
    failed = tmp_path / "failed.json"
    trajectory = tmp_path / "trajectory.xyz"
    checkpoint_dir = tmp_path / "retry"
    identity = {"schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION}

    def write_attempt(attempt_id: str, generation: str, retry_round: int) -> None:
        failed.write_text(
            json.dumps(
                {
                    "stage": "stage1_optimize_reference_q",
                    "tag": "fixture",
                    "status": "failed",
                    "input_path": str(source),
                    "geometry_attempt_id": attempt_id,
                    "retry_generation_id": generation,
                    "geometry_retry_identity": identity,
                    "geometry_optimization_start": {"retry_round": retry_round},
                    "error": {
                        "type": "RuntimeError",
                        "message": "Geometry optimization did not converge within 50 steps",
                    },
                }
            ),
            encoding="utf-8",
        )
        _write_trajectory(trajectory, [-1.0], attempt_id=attempt_id)

    def prepare(attempt_id: str, generation: str, force_mode: int):
        return prepare_retry_checkpoint(
            failed_json=failed,
            trajectory_xyz=trajectory,
            checkpoint_dir=checkpoint_dir,
            expected_stage="stage1_optimize_reference_q",
            expected_tag="fixture",
            expected_direction=None,
            progress_window=20,
            force_mode=force_mode,
            expected_attempt_id=attempt_id,
            retry_generation_id=generation,
            max_retries=1,
        )

    write_attempt("generation-a-attempt-0", "generation-a", 0)
    first = prepare("generation-a-attempt-0", "generation-a", 1)
    assert first is not None and first["retry_round"] == 1
    write_attempt("generation-a-attempt-1", "generation-a", 1)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        prepare("generation-a-attempt-1", "generation-a", 0)

    write_attempt("generation-b-attempt-0", "generation-b", 0)
    reset = prepare("generation-b-attempt-0", "generation-b", 1)
    assert reset is not None and reset["retry_round"] == 1
    assert reset["attempt_checkpoint_json"] != first["attempt_checkpoint_json"]


@pytest.mark.unit
def test_checkpoint_rejects_stale_failed_artifact_attempt_id(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}\n", encoding="utf-8")
    failed = tmp_path / "failed.json"
    failed.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": "fixture",
                "status": "failed",
                "input_path": str(source),
                "geometry_attempt_id": "old-attempt",
                "retry_generation_id": "generation-a",
                "geometry_retry_identity": {
                    "schema_version": GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION
                },
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 50 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-1.0], attempt_id="new-attempt")

    with pytest.raises(RuntimeError, match="different geometry attempt"):
        prepare_retry_checkpoint(
            failed_json=failed,
            trajectory_xyz=trajectory,
            checkpoint_dir=tmp_path / "retry",
            expected_stage="stage1_optimize_reference_q",
            expected_tag="fixture",
            expected_direction=None,
            progress_window=20,
            force_mode=0,
            expected_attempt_id="new-attempt",
            retry_generation_id="generation-a",
            max_retries=2,
        )


@pytest.mark.unit
def test_checkpoint_rejects_stage_or_direction_mismatch(tmp_path: Path) -> None:
    failed = tmp_path / "failed.json"
    source = tmp_path / "frontier.json"
    source.write_text("{}\n", encoding="utf-8")
    failed.write_text(
        json.dumps(
            {
                "stage": "stage4_adiabatic_relaxation",
                "tag": "fixture",
                "direction": "reduction",
                "status": "failed",
                "input_path": str(source),
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 100 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = tmp_path / "trajectory.xyz"
    _write_trajectory(trajectory, [-10.0, -10.1])

    with pytest.raises(ValueError, match="direction"):
        prepare_retry_checkpoint(
            failed_json=failed,
            trajectory_xyz=trajectory,
            checkpoint_dir=tmp_path / "retry",
            expected_stage="stage4_adiabatic_relaxation",
            expected_tag="fixture",
            expected_direction="oxidation",
            progress_window=20,
            force_mode=0,
            expected_attempt_id="attempt-0",
            retry_generation_id="generation-a",
            max_retries=2,
        )
