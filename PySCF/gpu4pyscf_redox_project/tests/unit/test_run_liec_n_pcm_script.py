from __future__ import annotations

import re
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "run_liec_n_pcm.sh"


@pytest.mark.unit
def test_liec_runner_uses_shared_geometry_step_cap_for_both_relaxations() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'MAXSTEPS="${MAXSTEPS:-200}"' in text
    assert '--maxsteps "${stage1_steps}"' in text
    assert '--maxsteps "${stage4_steps}"' in text
    assert text.count('--protocol-initial-maxsteps "${MAXSTEPS}"') == 2


@pytest.mark.unit
def test_liec_runner_supports_exact_tag_allowlist() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'ONLY_TAGS="${ONLY_TAGS:-}"' in text
    assert 'if [[ "${candidate_tag}" == "${requested_tag}" ]]' in text
    assert "ONLY_TAGS contains an unknown exact tag" in text
    assert 'JOB_ROWS=("${SELECTED_JOB_ROWS[@]}")' in text


@pytest.mark.unit
def test_liec_runner_can_stop_before_expensive_thermochemistry() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'RUN_STAGE5="${RUN_STAGE5:-1}"' in text
    assert 'if [[ "${RUN_STAGE5}" != "1" ]]' in text
    assert "electronic-root debugging mode" in text
    assert "RUN_STAGE5 must be 0 or 1" in text


@pytest.mark.unit
def test_liec_runner_has_bounded_checkpointed_geometry_retry_contract() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'AUTO_GEOM_RETRY="${AUTO_GEOM_RETRY:-1}"' in text
    assert 'GEOM_RETRY_MAX="${GEOM_RETRY_MAX:-2}"' in text
    assert 'GEOM_CONTINUE_STEPS="${GEOM_CONTINUE_STEPS:-50}"' in text
    assert 'GEOM_TREND_WINDOW="${GEOM_TREND_WINDOW:-20}"' in text
    assert "scripts/prepare_geometry_retry.py" in text
    assert text.count("prepare_geometry_retry") >= 5
    assert "--restart-checkpoint-json" in text
    assert "retry budget exhausted" in text


@pytest.mark.unit
def test_liec_runner_maps_force_to_old_checkpoint_policy() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'if [[ "${FORCE}" == "0"' in text
    assert "FORCE=1 deliberately" in text
    assert "FORCE must be 0 or 1" in text


@pytest.mark.unit
def test_liec_runner_strictly_validates_blocking_stage_resume_artifacts() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert "scripts/check_liec_stage_current.py" in text
    for stage in ("stage1", "stage2", "stage4", "stage5"):
        assert re.search(rf"stage_output_current\s+\\?\s*{stage}\b", text)
    assert '--metadata-json "${metadata_json}"' in text
    assert '--stage1-json "${opt_json}"' in text
    assert '--stage2-json "${frontier_json}"' in text
    assert '--stage4-json "${adiabatic_json}"' in text
    assert '--reference-profile-json "${REFERENCE_PROFILE_JSON}"' in text

    # Stage 3 and the radical-analysis sidecar intentionally remain
    # status-only diagnostics; neither artifact contributes an energy reused
    # by a later blocking stage.
    assert 'stage_output_ok "${stage3_json}"' in text
    assert 'stage_output_ok "${radical_json}"' in text
