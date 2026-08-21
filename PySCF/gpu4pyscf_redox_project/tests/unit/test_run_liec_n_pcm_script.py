from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "run_liec_n_pcm.sh"
RESULT_SCRIPT = Path(__file__).resolve().parents[2] / "result_liec_n_pcm.sh"


def _fake_result_python(tmp_path: Path) -> Path:
    executable = tmp_path / "fake-python"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """import json
import os
from pathlib import Path
import sys


def option(name):
    return Path(sys.argv[sys.argv.index(name) + 1])


script = Path(sys.argv[1]).name
log = Path(os.environ["FAKE_RESULT_CALL_LOG"])
with log.open("a", encoding="utf-8") as handle:
    handle.write(script + "\\n")

if script == "collect_liec_n_pcm_results.py":
    exit_code = int(os.environ.get("FAKE_COLLECTOR_EXIT", "0"))
    if exit_code:
        raise SystemExit(exit_code)
    output = option("--output-json")
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("FAKE_COLLECTOR_OUTPUT_MODE", "normal")
    if mode != "missing":
        content = "" if mode == "empty" else json.dumps(
            {
                "collection_contract": None,
                "collection_contract_error": None,
                "conformer_results": [
                    {
                        "n": 1,
                        "conformer": "conf01",
                        "tag": "LiEC1_conf01",
                        "status": "failed",
                    }
                ],
                "sampled_state_minima": [
                    {
                        "n": 1,
                        "status": "no_successful_conformers",
                    }
                ],
            }
        )
        output.write_text(content, encoding="utf-8")
elif script == "render_liec_n_pcm_summary.py":
    exit_code = int(os.environ.get("FAKE_RENDERER_EXIT", "0"))
    if exit_code:
        raise SystemExit(exit_code)
    if not option("--input-json").is_file():
        raise SystemExit(97)
    outputs = (
        ("--output-csv", "FAKE_RENDERER_CSV_MODE"),
        ("--output-minima-csv", "FAKE_RENDERER_MINIMA_MODE"),
        ("--output-png", "FAKE_RENDERER_PNG_MODE"),
    )
    for name, mode_variable in outputs:
        output = option(name)
        output.parent.mkdir(parents=True, exist_ok=True)
        mode = os.environ.get(mode_variable, "normal")
        if mode != "missing":
            output.write_text("" if mode == "empty" else name, encoding="utf-8")
else:
    raise SystemExit(98)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


def _run_result_wrapper(
    tmp_path: Path,
    *,
    collector_exit: int = 0,
    renderer_exit: int = 0,
    collector_output_mode: str = "normal",
    renderer_csv_mode: str = "normal",
    renderer_minima_mode: str = "normal",
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    if os.name != "posix":
        pytest.skip("result wrapper execution is a POSIX shell integration test")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("result wrapper execution requires bash")
    fake_python = _fake_result_python(tmp_path)
    results = tmp_path / "results"
    call_log = tmp_path / "calls.log"
    environment = {
        **os.environ,
        "PYTHON_BIN": str(fake_python),
        "LIEC_RESULTS_ROOT": str(results),
        "DIRECTION": "reduction",
        "FAKE_RESULT_CALL_LOG": str(call_log),
        "FAKE_COLLECTOR_EXIT": str(collector_exit),
        "FAKE_RENDERER_EXIT": str(renderer_exit),
        "FAKE_COLLECTOR_OUTPUT_MODE": collector_output_mode,
        "FAKE_RENDERER_CSV_MODE": renderer_csv_mode,
        "FAKE_RENDERER_MINIMA_MODE": renderer_minima_mode,
    }
    completed = subprocess.run(
        [bash, str(RESULT_SCRIPT)],
        cwd=RESULT_SCRIPT.parent,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed, results, call_log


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
    assert 'history_root="${PROJECT_ROOT}/.result_history"' in text
    assert '! -s "${artifact}"' in text
    assert text.count("require_fresh_nonempty_regular_file") == 4


@pytest.mark.unit
def test_liec_result_wrapper_renders_summary_when_conformer_status_is_failed(
    tmp_path: Path,
) -> None:
    completed, results, call_log = _run_result_wrapper(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert call_log.read_text(encoding="utf-8").splitlines() == [
        "collect_liec_n_pcm_results.py",
        "render_liec_n_pcm_summary.py",
    ]
    for name in (
        "summary.json",
        "summary_stage_status.csv",
        "summary_sampled_minima.csv",
        "summary_stage_status.png",
    ):
        assert (results / name).is_file()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("collector_exit", "renderer_exit", "expected_exit", "expected_calls"),
    [
        (23, 0, 23, ["collect_liec_n_pcm_results.py"]),
        (
            0,
            31,
            31,
            ["collect_liec_n_pcm_results.py", "render_liec_n_pcm_summary.py"],
        ),
    ],
)
def test_liec_result_wrapper_propagates_tool_failures(
    tmp_path: Path,
    collector_exit: int,
    renderer_exit: int,
    expected_exit: int,
    expected_calls: list[str],
) -> None:
    completed, results, call_log = _run_result_wrapper(
        tmp_path,
        collector_exit=collector_exit,
        renderer_exit=renderer_exit,
    )

    assert completed.returncode == expected_exit
    assert call_log.read_text(encoding="utf-8").splitlines() == expected_calls
    if collector_exit:
        assert not (results / "summary.json").exists()
    else:
        assert (results / "summary.json").is_file()


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "collector_output_mode",
        "renderer_csv_mode",
        "renderer_minima_mode",
        "expected_calls",
    ),
    [
        ("missing", "normal", "normal", ["collect_liec_n_pcm_results.py"]),
        ("empty", "normal", "normal", ["collect_liec_n_pcm_results.py"]),
        (
            "normal",
            "missing",
            "normal",
            ["collect_liec_n_pcm_results.py", "render_liec_n_pcm_summary.py"],
        ),
        (
            "normal",
            "empty",
            "normal",
            ["collect_liec_n_pcm_results.py", "render_liec_n_pcm_summary.py"],
        ),
        (
            "normal",
            "normal",
            "missing",
            ["collect_liec_n_pcm_results.py", "render_liec_n_pcm_summary.py"],
        ),
        (
            "normal",
            "normal",
            "empty",
            ["collect_liec_n_pcm_results.py", "render_liec_n_pcm_summary.py"],
        ),
    ],
)
def test_liec_result_wrapper_rejects_rc0_without_required_fresh_outputs(
    tmp_path: Path,
    collector_output_mode: str,
    renderer_csv_mode: str,
    renderer_minima_mode: str,
    expected_calls: list[str],
) -> None:
    completed, _, call_log = _run_result_wrapper(
        tmp_path,
        collector_output_mode=collector_output_mode,
        renderer_csv_mode=renderer_csv_mode,
        renderer_minima_mode=renderer_minima_mode,
    )

    assert completed.returncode != 0
    assert call_log.read_text(encoding="utf-8").splitlines() == expected_calls
    assert "reported success but did not write" in completed.stderr
    assert "Result artifacts:" not in completed.stdout


@pytest.mark.unit
def test_liec_result_wrapper_archives_only_exact_previous_outputs_before_failure(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    results.mkdir()
    names = (
        "summary.json",
        "summary_stage_status.csv",
        "summary_sampled_minima.csv",
        "summary_stage_status.png",
    )
    for name in names:
        (results / name).write_text(f"old:{name}", encoding="utf-8")
    unrelated = results / "keep-me.txt"
    unrelated.write_text("unrelated", encoding="utf-8")

    completed, actual_results, _ = _run_result_wrapper(
        tmp_path,
        collector_exit=23,
    )

    assert completed.returncode == 23
    assert actual_results == results
    assert unrelated.read_text(encoding="utf-8") == "unrelated"
    assert all(not (results / name).exists() for name in names)
    archives = list((results / ".result_history").glob("result_*"))
    assert len(archives) == 1
    for name in names:
        assert (archives[0] / name).read_text(encoding="utf-8") == f"old:{name}"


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
    assert 'FREQUENCY_EXACT_HESSIAN_MAX="${FREQUENCY_EXACT_HESSIAN_MAX:-10}"' in text
    assert "FREQUENCY_EXACT_HESSIAN_MAX must be an integer in 0..10" in text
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
