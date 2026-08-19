from __future__ import annotations

from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "run_liec_n_pcm.sh"


@pytest.mark.unit
def test_liec_runner_uses_shared_geometry_step_cap_for_both_relaxations() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'MAXSTEPS="${MAXSTEPS:-200}"' in text
    assert text.count('--maxsteps "${MAXSTEPS}"') == 2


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
