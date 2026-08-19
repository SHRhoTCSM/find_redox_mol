from __future__ import annotations

import json
from pathlib import Path

import pytest

from redox_common import file_sha256
from retire_geometry_retry import retire_active_checkpoint


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _success(*, generation: str, attempt: str) -> dict:
    return {
        "schema_version": 2,
        "stage": "stage1_optimize_reference_q",
        "tag": "fixture",
        "status": "success",
        "geometry_attempt_id": attempt,
        "retry_generation_id": generation,
    }


def _checkpoint(*, generation: str) -> dict:
    return {
        "schema_version": 2,
        "stage": "geometry_retry_checkpoint",
        "status": "ready",
        "source_stage": "stage1_optimize_reference_q",
        "tag": "fixture",
        "direction": None,
        "retry_generation_id": generation,
        "retry_round": 1,
    }


@pytest.mark.unit
def test_success_retires_completed_generation_pointer(tmp_path: Path) -> None:
    active = tmp_path / "retry" / "fixture.geometry_retry_checkpoint.json"
    success_json = tmp_path / "success.json"
    _write_json(active, _checkpoint(generation="generation-1"))
    _write_json(
        success_json,
        _success(generation="generation-1", attempt="generation-1:a1"),
    )
    active_sha = file_sha256(active)

    result = retire_active_checkpoint(
        active_checkpoint=active,
        success_json=success_json,
        retired_dir=tmp_path / "retry" / "retired",
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_attempt_id="generation-1:a1",
        expected_generation_id="generation-1",
    )

    assert result["retirement_action"] == "completed_generation"
    assert not active.exists()
    retired = Path(result["retired_checkpoint_json"])
    assert retired.is_file()
    assert file_sha256(retired) == active_sha
    assert Path(result["retirement_record_json"]).is_file()


@pytest.mark.unit
def test_success_retires_stale_pointer_from_older_generation(tmp_path: Path) -> None:
    active = tmp_path / "retry" / "fixture.geometry_retry_checkpoint.json"
    success_json = tmp_path / "success.json"
    _write_json(active, _checkpoint(generation="old-generation"))
    _write_json(
        success_json,
        _success(generation="new-generation", attempt="new-generation:a0"),
    )

    result = retire_active_checkpoint(
        active_checkpoint=active,
        success_json=success_json,
        retired_dir=tmp_path / "retry" / "retired",
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_attempt_id="new-generation:a0",
        expected_generation_id="new-generation",
    )

    assert result["retirement_action"] == "superseded_by_successful_generation"
    assert not active.exists()


@pytest.mark.unit
def test_retirement_rejects_stale_success_identity(tmp_path: Path) -> None:
    active = tmp_path / "retry" / "fixture.geometry_retry_checkpoint.json"
    success_json = tmp_path / "success.json"
    _write_json(active, _checkpoint(generation="generation-1"))
    _write_json(
        success_json,
        _success(generation="generation-1", attempt="generation-1:a0"),
    )

    with pytest.raises(ValueError, match="different geometry attempt"):
        retire_active_checkpoint(
            active_checkpoint=active,
            success_json=success_json,
            retired_dir=tmp_path / "retry" / "retired",
            expected_stage="stage1_optimize_reference_q",
            expected_tag="fixture",
            expected_attempt_id="generation-1:a1",
            expected_generation_id="generation-1",
        )

    assert active.is_file()


@pytest.mark.unit
def test_no_active_pointer_is_an_idempotent_noop(tmp_path: Path) -> None:
    success_json = tmp_path / "success.json"
    _write_json(
        success_json,
        _success(generation="generation-1", attempt="generation-1:a0"),
    )

    result = retire_active_checkpoint(
        active_checkpoint=tmp_path / "missing.json",
        success_json=success_json,
        retired_dir=tmp_path / "retired",
        expected_stage="stage1_optimize_reference_q",
        expected_tag="fixture",
        expected_attempt_id="generation-1:a0",
        expected_generation_id="generation-1",
    )

    assert result["retirement_action"] == "no_active_checkpoint"
