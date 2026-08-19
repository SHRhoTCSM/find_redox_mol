from __future__ import annotations

import json
from pathlib import Path

import pytest

from mark_stage_attempt import mark_stage_attempt
from redox_common import file_sha256


@pytest.mark.unit
def test_running_marker_archives_prior_result_and_breaks_stale_success(
    tmp_path: Path,
) -> None:
    result_json = tmp_path / "result.json"
    result_json.write_text(
        json.dumps({"stage": "stage1_optimize_reference_q", "status": "success"}),
        encoding="utf-8",
    )
    old_sha = file_sha256(result_json)

    marker = mark_stage_attempt(
        result_json=result_json,
        history_dir=tmp_path / "history",
        stage="stage1_optimize_reference_q",
        tag="fixture",
        run_id="run-1",
        attempt_id="stage1-0",
    )

    current = json.loads(result_json.read_text(encoding="utf-8"))
    assert current["status"] == "running"
    assert current["run_id"] == "run-1"
    assert current["attempt_id"] == "stage1-0"
    archived = Path(marker["previous_result"]["archived_path"])
    assert archived.is_file()
    assert file_sha256(archived) == old_sha
    assert marker["previous_result"]["archived_sha256"] == old_sha


@pytest.mark.unit
def test_running_marker_without_prior_result_is_valid(tmp_path: Path) -> None:
    result_json = tmp_path / "nested" / "result.json"

    marker = mark_stage_attempt(
        result_json=result_json,
        history_dir=tmp_path / "history",
        stage="stage4_adiabatic_relaxation",
        tag="fixture",
        direction="reduction",
        run_id="run-2",
        attempt_id="stage4-0",
    )

    assert marker["previous_result"] is None
    assert marker["direction"] == "reduction"
    assert json.loads(result_json.read_text(encoding="utf-8"))["status"] == "running"


@pytest.mark.unit
def test_running_marker_rejects_path_like_identifiers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id"):
        mark_stage_attempt(
            result_json=tmp_path / "result.json",
            history_dir=tmp_path / "history",
            stage="stage1_optimize_reference_q",
            tag="fixture",
            run_id="../escape",
            attempt_id="attempt-1",
        )
