from __future__ import annotations

import re
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "run_liec_n_pcm.sh"
RESULT_SCRIPT = Path(__file__).resolve().parents[2] / "result_liec_n_pcm.sh"


@pytest.mark.unit
def test_liec_result_wrapper_writes_json_csv_minima_and_optional_png() -> None:
    text = RESULT_SCRIPT.read_text(encoding="utf-8")

    assert "set -euo pipefail" in text
    assert "scripts/collect_liec_n_pcm_results.py" in text
    assert "scripts/render_liec_n_pcm_summary.py" in text
    assert 'SUMMARY_JSON="${PROJECT_ROOT}/summary.json"' in text
    assert 'SUMMARY_CSV="${PROJECT_ROOT}/summary_stage_status.csv"' in text
    assert 'MINIMA_CSV="${PROJECT_ROOT}/summary_sampled_minima.csv"' in text
    assert 'SUMMARY_PNG="${PROJECT_ROOT}/summary_stage_status.png"' in text


@pytest.mark.unit
def test_liec_runner_defaults_to_generic_handler_and_keeps_legacy_ab_mode() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'RETRY_ENGINE="${RETRY_ENGINE:-handler}"' in text
    assert 'if [[ "${RETRY_ENGINE}" == "handler" ]]' in text
    assert "scripts/run_direct_solvation_pipeline.py" in text
    assert '--manifest "${PREPARED_MANIFEST}"' in text
    assert '--project-root "${PROJECT_ROOT}"' in text
    assert 'exec "${PYTHON_BIN}" "${HANDLER_ARGS[@]}"' in text
    assert "RETRY_ENGINE must be handler or legacy" in text
    assert "run_one_conformer()" in text


@pytest.mark.unit
def test_liec_runner_maps_manifest_direction_and_handler_protocol() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert '--direction "${DIRECTION}"' in text
    for option in (
        "--force",
        "--max-parallel",
        "--opt-xc",
        "--opt-basis",
        "--final-xc",
        "--final-basis",
        "--pcm-method",
        "--pcm-eps",
        "--pcm-lebedev-order",
        "--maxsteps",
        "--geometry-retry-steps",
        "--geometry-retry-max",
        "--geometry-trend-window",
        "--thermal-model",
        "--reference-profile-json",
        "--scf-recovery-fresh-guesses",
        "--scf-recovery-seed-basis",
        "--scf-recovery-final-seed-basis",
    ):
        assert option in text
    assert "HANDLER_ARGS+=(--run-stage3)" in text
    assert "HANDLER_ARGS+=(--no-run-stage3)" in text
    assert "HANDLER_ARGS+=(--run-stage5)" in text
    assert "HANDLER_ARGS+=(--no-run-stage5)" in text
    assert "HANDLER_ARGS+=(--radical-analysis)" in text
    assert "HANDLER_ARGS+=(--no-radical-analysis)" in text
    assert 'HANDLER_ARGS+=(--only-tags "${ONLY_TAG_LIST[@]}")' in text


@pytest.mark.unit
def test_liec_runner_maps_extreme_charge_and_handler_quality_controls() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'ALLOW_EXTREME_CHARGE="${ALLOW_EXTREME_CHARGE:-0}"' in text
    assert "ALLOW_EXTREME_CHARGE must be 0 or 1" in text
    assert "EXTREME_CHARGE_ARGS+=(--allow-extreme-charge)" in text
    assert 'HANDLER_ARGS+=(--allow-extreme-charge)' in text
    assert text.count('"${EXTREME_CHARGE_ARGS[@]}"') == 2
    assert '--max-center-gradient-au "${MAX_CENTER_GRADIENT_AU}"' in text
    assert '--max-hessian-antisymmetry "${MAX_HESSIAN_ANTISYMMETRY}"' in text
    assert '--gpu-utilization-threshold "${GPU_UTILIZATION_THRESHOLD}"' in text
    assert '--gpu-poll-seconds "${GPU_POLL_SECONDS}"' in text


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
    assert 'GEOM_RETRY_MAX="${GEOM_RETRY_MAX:-3}"' in text
    assert 'FREQUENCY_EXACT_HESSIAN_MAX="${FREQUENCY_EXACT_HESSIAN_MAX:-1}"' in text
    assert '--frequency-exact-hessian-max "${FREQUENCY_EXACT_HESSIAN_MAX}"' in text
    assert 'GEOM_CONTINUE_STEPS="${GEOM_CONTINUE_STEPS:-50}"' in text
    assert 'GEOM_TREND_WINDOW="${GEOM_TREND_WINDOW:-20}"' in text
    assert "scripts/prepare_geometry_retry.py" in text
    assert text.count("prepare_geometry_retry") >= 5
    assert "--restart-checkpoint-json" in text
    assert "retry budget exhausted" in text


@pytest.mark.unit
def test_liec_runner_exposes_bounded_stage4_scf_recovery_controls() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert 'SCF_RECOVERY_FRESH_GUESSES="${SCF_RECOVERY_FRESH_GUESSES:-atom huckel}"' in text
    assert 'SCF_RECOVERY_SEED_BASIS="${SCF_RECOVERY_SEED_BASIS:-def2-svp}"' in text
    assert (
        'SCF_RECOVERY_FINAL_SEED_BASIS="'
        '${SCF_RECOVERY_FINAL_SEED_BASIS:-def2-tzvp}"' in text
    )
    assert 'SCF_RECOVERY_NEWTON="${SCF_RECOVERY_NEWTON:-1}"' in text
    assert "SCF_RECOVERY_NEWTON must be 0 or 1" in text
    assert 'HANDLER_ARGS+=(--scf-recovery-newton)' in text
    assert 'HANDLER_ARGS+=(--no-scf-recovery-newton)' in text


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
