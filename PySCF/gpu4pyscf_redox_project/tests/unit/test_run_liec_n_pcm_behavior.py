from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNNER = PROJECT_ROOT / "run_liec_n_pcm.sh"


def _usable_bash() -> str | None:
    candidate = shutil.which("bash")
    if candidate is None:
        return None
    try:
        probe = subprocess.run(
            [candidate, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if probe.returncode != 0 or "GNU bash" not in probe.stdout:
        return None
    return candidate


BASH = _usable_bash()
pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(BASH is None, reason="A working GNU bash is required"),
]


FAKE_PYTHON = textwrap.dedent(
    r"""#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path


def option(arguments, name, default=None):
    if name not in arguments:
        return default
    index = arguments.index(name)
    return arguments[index + 1]


def write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value), encoding="utf-8")


def append_log(*fields):
    log_path = Path(os.environ["FAKE_CALL_LOG"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\t".join(str(field) for field in fields) + "\n")


arguments = sys.argv[1:]
if not arguments:
    raise SystemExit(2)

if arguments[0] == "-c":
    # Preserve real ``python -c`` semantics so harmless runner-side JSON/config
    # snippets do not need to be duplicated in this fixture.
    sys.argv = ["-c", *arguments[2:]]
    exec(compile(arguments[1], "<runner-inline>", "exec"), {"__name__": "__main__"})
    raise SystemExit(0)

script = Path(arguments[0]).name
stage_args = arguments[1:]

if script == "check_liec_stage_current.py":
    if (
        option(stage_args, "--stage") == "stage1"
        and os.environ.get("FAKE_STAGE1_CURRENT_STALE") == "1"
    ):
        raise SystemExit(1)
    try:
        value = json.loads(
            Path(option(stage_args, "--result-json")).read_text(encoding="utf-8")
        )
    except Exception:
        raise SystemExit(1)
    raise SystemExit(0 if value.get("status") == "success" else 1)

if script == "mark_stage_attempt.py":
    result_path = Path(option(stage_args, "--result-json")).resolve()
    attempt_id = option(stage_args, "--attempt-id")
    stage = option(stage_args, "--stage")
    tag = option(stage_args, "--tag")
    marker = {
        "schema_version": 1,
        "stage": stage,
        "tag": tag,
        "status": "running",
        "run_id": option(stage_args, "--run-id"),
        "attempt_id": attempt_id,
    }
    direction = option(stage_args, "--direction")
    if direction is not None:
        marker["direction"] = direction
    write_json(result_path, marker)
    append_log("marker", stage, tag, f"attempt_id={attempt_id}")
    raise SystemExit(0)

if script == "retire_geometry_retry.py":
    active = Path(option(stage_args, "--active-checkpoint")).resolve()
    success = json.loads(
        Path(option(stage_args, "--success-json")).read_text(encoding="utf-8")
    )
    expected_attempt_id = option(stage_args, "--expected-attempt-id")
    expected_generation_id = option(stage_args, "--expected-generation-id")
    expected_stage = option(stage_args, "--expected-stage")
    expected_tag = option(stage_args, "--expected-tag")
    expected_direction = option(stage_args, "--expected-direction")
    if (
        success.get("status") != "success"
        or success.get("stage") != expected_stage
        or success.get("tag") != expected_tag
    ):
        raise SystemExit(1)
    if (
        expected_direction is not None
        and success.get("direction") != expected_direction
    ):
        raise SystemExit(1)
    if (
        expected_attempt_id is not None
        and success.get("geometry_attempt_id") != expected_attempt_id
    ):
        raise SystemExit(1)
    if (
        expected_generation_id is not None
        and success.get("retry_generation_id") != expected_generation_id
    ):
        raise SystemExit(1)
    action = "no_active_checkpoint"
    retired_checkpoint = None
    if active.is_file():
        checkpoint = json.loads(active.read_text(encoding="utf-8"))
        retired_dir = Path(option(stage_args, "--retired-dir")).resolve()
        retired_dir.mkdir(parents=True, exist_ok=True)
        retirement_id = hashlib.sha256(
            (
                str(success.get("retry_generation_id"))
                + ":"
                + str(success.get("geometry_attempt_id"))
            ).encode("utf-8")
        ).hexdigest()[:12]
        retired_checkpoint = retired_dir / (
            f"{expected_tag}.{retirement_id}."
            "geometry_retry_checkpoint.json"
        )
        active.replace(retired_checkpoint)
        record = retired_dir / (
            f"{expected_tag}.{retirement_id}."
            "geometry_retry_retirement.json"
        )
        write_json(
            record,
            {
                "stage": "geometry_retry_retirement",
                "status": "success",
                "retired_checkpoint_json": str(retired_checkpoint),
                "successful_geometry_attempt_id": success.get(
                    "geometry_attempt_id"
                ),
                "successful_retry_generation_id": success.get(
                    "retry_generation_id"
                ),
            },
        )
        action = (
            "completed_generation"
            if checkpoint.get("retry_generation_id")
            == success.get("retry_generation_id")
            else "superseded_by_successful_generation"
        )
    append_log(
        "retire",
        expected_tag,
        f"action={action}",
        f"generation_id={success.get('retry_generation_id')}",
    )
    print(
        json.dumps(
            {
                "retirement_action": action,
                "retired_checkpoint_json": (
                    str(retired_checkpoint) if retired_checkpoint else None
                ),
            }
        )
    )
    raise SystemExit(0)

if script == "prepare_liec_n_conformers.py":
    output_root = Path(option(stage_args, "--output-root")).resolve()
    jobs = []
    for n_value in range(1, 5):
        for conformer in range(1, 4):
            tag = f"LiEC{n_value}_conf{conformer:02d}_fixture"
            metadata = output_root / "fake_inputs" / f"{tag}.json"
            write_json(metadata, {"tag": tag})
            jobs.append(
                {
                    "n": n_value,
                    "conformer_index": conformer,
                    "tag": tag,
                    "metadata_json": str(metadata.resolve()),
                }
            )
    manifest = output_root / "manifest.json"
    write_json(manifest, {"jobs": jobs})
    append_log("prepare")
    print(manifest)
    raise SystemExit(0)

if script == "run_direct_solvation_pipeline.py":
    append_log("handler", *stage_args)
    raise SystemExit(0)

if script == "prepare_geometry_retry.py":
    tag = option(stage_args, "--expected-tag")
    checkpoint_dir = Path(option(stage_args, "--checkpoint-dir")).resolve()
    expected_attempt_id = option(stage_args, "--expected-attempt-id")
    generation_id = option(stage_args, "--retry-generation-id")
    max_retries = int(option(stage_args, "--max-retries"))
    force_mode = int(option(stage_args, "--force-mode"))
    legacy_import = "--allow-legacy-identity" in stage_args
    failed = json.loads(
        Path(option(stage_args, "--failed-json")).read_text(encoding="utf-8")
    )
    if failed.get("status") != "failed":
        raise SystemExit(1)
    if not legacy_import and (
        failed.get("geometry_attempt_id") != expected_attempt_id
        or failed.get("retry_generation_id") != generation_id
        or failed.get("geometry_retry_identity", {}).get("schema_version") != 2
    ):
        raise SystemExit(1)
    active = checkpoint_dir / f"{tag}.geometry_retry_checkpoint.json"
    previous = (
        json.loads(active.read_text(encoding="utf-8")) if active.is_file() else None
    )
    if previous is not None and previous.get("retry_generation_id") == generation_id:
        if previous.get("source_geometry_attempt_id") == expected_attempt_id:
            print(json.dumps(previous))
            raise SystemExit(0)
        retry_round = int(previous["retry_round"]) + 1
    else:
        if previous is not None and force_mode == 0:
            raise SystemExit(1)
        retry_round = 1
    if retry_round > max_retries:
        raise SystemExit(1)
    generation_digest = hashlib.sha256(generation_id.encode("utf-8")).hexdigest()[:12]
    attempt_root = (
        checkpoint_dir
        / f"generation_{generation_digest}"
        / f"attempt_{retry_round:02d}"
    )
    seed = attempt_root / f"{tag}.retry_seed.xyz"
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text("1\nfake retry seed\nH 0.0 0.0 0.0\n", encoding="utf-8")
    attempt_json = attempt_root / f"{tag}.geometry_retry_checkpoint.json"
    checkpoint = {
        "schema_version": 2,
        "stage": "geometry_retry_checkpoint",
        "status": "ready",
        "source_stage": option(stage_args, "--expected-stage"),
        "tag": tag,
        "retry_generation_id": generation_id,
        "retry_round": retry_round,
        "max_retries": max_retries,
        "source_geometry_attempt_id": expected_attempt_id,
        "source_input_path": failed["input_path"],
        "source_input_sha256": hashlib.sha256(
            Path(failed["input_path"]).read_bytes()
        ).hexdigest(),
        "geometry_retry_identity": failed.get("geometry_retry_identity"),
        "compatibility_strength": (
            "legacy_input_stage_tag_identity_only"
            if legacy_import
            else "strict_physical_identity"
        ),
        "legacy_identity_import": legacy_import,
        "checkpoint_xyz_path": str(seed.resolve()),
        "checkpoint_xyz_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
        "optimizer_adjustment": "normal_trust_continuation",
        "attempt_checkpoint_json": str(attempt_json.resolve()),
        "active_checkpoint_json": str(active.resolve()),
    }
    write_json(attempt_json, checkpoint)
    write_json(active, checkpoint)
    append_log(
        "checkpoint",
        tag,
        f"source_attempt_id={expected_attempt_id}",
        f"generation_id={generation_id}",
        f"retry_round={retry_round}",
        f"force_mode={force_mode}",
        f"legacy_import={int(legacy_import)}",
    )
    print(json.dumps(checkpoint))
    raise SystemExit(0)

if script == "stage1_optimize_reference_q.py":
    metadata = Path(stage_args[0]).resolve()
    tag = json.loads(metadata.read_text(encoding="utf-8"))["tag"]
    output_dir = Path(option(stage_args, "--output-dir")).resolve()
    restart = int("--restart-xyz" in stage_args)
    maxsteps = option(stage_args, "--maxsteps")
    attempt_id = option(stage_args, "--geometry-attempt-id")
    generation_id = option(stage_args, "--retry-generation-id")
    restart_checkpoint = option(stage_args, "--restart-checkpoint-json", "")
    legacy_checkpoint = int("--allow-legacy-retry-checkpoint" in stage_args)
    retry_round = (
        int(
            json.loads(Path(restart_checkpoint).read_text(encoding="utf-8"))[
                "retry_round"
            ]
        )
        if restart_checkpoint
        else 0
    )
    append_log(
        "stage1",
        tag,
        f"restart={restart}",
        f"maxsteps={maxsteps}",
        f"attempt_id={attempt_id}",
        f"generation_id={generation_id}",
        f"restart_checkpoint={restart_checkpoint}",
        f"legacy_checkpoint={legacy_checkpoint}",
    )

    state_dir = Path(os.environ["FAKE_STATE_DIR"])
    state_dir.mkdir(parents=True, exist_ok=True)
    count_path = state_dir / f"{tag}.stage1_count"
    count = int(count_path.read_text(encoding="utf-8")) + 1 if count_path.exists() else 1
    count_path.write_text(str(count), encoding="utf-8")
    fail_tag = os.environ.get("FAKE_STAGE1_FAIL_TAG", "")
    fail_count = int(os.environ.get("FAKE_STAGE1_FAIL_COUNT", "0"))
    result_path = output_dir / "json" / f"{tag}.opt_q.json"
    if tag == fail_tag and count <= fail_count:
        trajectory = output_dir / "xyz" / f"{tag}.q_opt_trajectory.xyz"
        trajectory.parent.mkdir(parents=True, exist_ok=True)
        trajectory.write_text(
            "1\nfixture opt cycle=0 energy_Ha=-1.0 gradient_rms_au=2e-2 "
            f"gradient_max_au=3e-2 gradient_metric=atom_norm geometry_attempt_id={attempt_id}\n"
            "H 0.0 0.0 0.0\n"
            "1\nfixture opt cycle=1 energy_Ha=-1.1 gradient_rms_au=1e-2 "
            f"gradient_max_au=2e-2 gradient_metric=atom_norm geometry_attempt_id={attempt_id}\n"
            "H 0.0 0.0 0.1\n",
            encoding="utf-8",
        )
        write_json(
            result_path,
            {
                "stage": "stage1_optimize_reference_q",
                "tag": tag,
                "status": "failed",
                "input_path": str(metadata),
                "geometry_attempt_id": attempt_id,
                "retry_generation_id": generation_id,
                "geometry_retry_identity": {
                    "schema_version": 2,
                    "fixture_physical_identity": tag,
                },
                "geometry_optimization_start": {
                    "retry_round": retry_round,
                    "retry_generation_id": generation_id,
                },
                "error": {
                    "type": "RuntimeError",
                    "message": f"Geometry optimization did not converge within {maxsteps} steps",
                },
            },
        )
        raise SystemExit(1)
    write_json(
        result_path,
        {
            "stage": "stage1_optimize_reference_q",
            "tag": tag,
            "status": "success",
            "geometry_attempt_id": attempt_id,
            "retry_generation_id": generation_id,
        },
    )
    raise SystemExit(0)

if script == "stage2_frontier_screen_q.py":
    stage1 = json.loads(Path(stage_args[0]).read_text(encoding="utf-8"))
    tag = stage1["tag"]
    output_dir = Path(option(stage_args, "--output-dir")).resolve()
    append_log("stage2", tag)
    write_json(
        output_dir / "json" / f"{tag}.frontier_q.json",
        {"stage": "stage2_frontier_screen_q", "tag": tag, "status": "success"},
    )
    raise SystemExit(0)

if script == "stage3_fixed_geometry_redox.py":
    raise RuntimeError("Stage 3 must be disabled in the runner behavior fixture")

if script == "stage4_adiabatic_relaxation.py":
    frontier = json.loads(Path(stage_args[0]).read_text(encoding="utf-8"))
    tag = frontier["tag"]
    direction = option(stage_args, "--direction")
    output_dir = Path(option(stage_args, "--output-dir")).resolve()
    attempt_id = option(stage_args, "--geometry-attempt-id")
    generation_id = option(stage_args, "--retry-generation-id")
    append_log(
        "stage4",
        tag,
        f"allow_extreme_charge={int('--allow-extreme-charge' in stage_args)}",
    )
    write_json(
        output_dir / direction / "json" / f"{tag}.adiabatic_{direction}.json",
        {
            "stage": "stage4_adiabatic_relaxation",
            "tag": tag,
            "status": "success",
            "direction": direction,
            "geometry_attempt_id": attempt_id,
            "retry_generation_id": generation_id,
        },
    )
    raise SystemExit(0)

if script == "stage5_direct_solution_thermochemistry.py":
    raise RuntimeError("Stage 5 must be disabled in the runner behavior fixture")

raise RuntimeError(f"Unrecognized fake command: {script}")
"""
)


def _write_fake_python(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(FAKE_PYTHON)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _tag(n_value: int, conformer: int) -> str:
    return f"LiEC{n_value}_conf{conformer:02d}_fixture"


def _metadata_path(project: Path, tag: str) -> Path:
    return project / "prepared_inputs" / "fake_inputs" / f"{tag}.json"


def _job_root(project: Path, n_value: int, conformer: int) -> Path:
    return project / f"n{n_value}" / f"conformer_{conformer:02d}"


def _stage1_retry_root(
    project: Path, *, n_value: int, conformer: int, tag: str
) -> Path:
    return (
        _job_root(project, n_value, conformer)
        / "results_stage1"
        / "geometry_retry"
        / tag
    )


def _prepopulate_failed_stage1(
    project: Path, *, n_value: int, conformer: int
) -> None:
    tag = _tag(n_value, conformer)
    attempt_id = "prior-attempt"
    generation_id = "prior-generation"
    metadata = _metadata_path(project, tag)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps({"tag": tag}), encoding="utf-8")
    stage1_root = _job_root(project, n_value, conformer) / "results_stage1"
    failed = stage1_root / "json" / f"{tag}.opt_q.json"
    failed.parent.mkdir(parents=True, exist_ok=True)
    failed.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": tag,
                "status": "failed",
                "input_path": str(metadata.resolve()),
                "geometry_attempt_id": attempt_id,
                "retry_generation_id": generation_id,
                "geometry_retry_identity": {
                    "schema_version": 2,
                    "fixture_physical_identity": tag,
                },
                "geometry_optimization_start": {
                    "retry_round": 0,
                    "retry_generation_id": generation_id,
                },
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 200 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = stage1_root / "xyz" / f"{tag}.q_opt_trajectory.xyz"
    trajectory.parent.mkdir(parents=True, exist_ok=True)
    trajectory.write_text(
        "1\nold opt cycle=0 energy_Ha=-1.0 gradient_rms_au=2e-2 "
        "gradient_max_au=3e-2 gradient_metric=atom_norm "
        f"geometry_attempt_id={attempt_id}\nH 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    old_retry = stage1_root / "geometry_retry" / tag
    attempt_root = old_retry / "fake_generation" / "attempt_01"
    attempt_root.mkdir(parents=True, exist_ok=True)
    old_seed = attempt_root / f"{tag}.retry_seed.xyz"
    old_seed.write_text("1\nold seed\nH 1.0 0.0 0.0\n", encoding="utf-8")
    active = old_retry / f"{tag}.geometry_retry_checkpoint.json"
    immutable = attempt_root / f"{tag}.geometry_retry_checkpoint.json"
    checkpoint = {
        "schema_version": 2,
        "stage": "geometry_retry_checkpoint",
        "status": "ready",
        "source_stage": "stage1_optimize_reference_q",
        "tag": tag,
        "retry_generation_id": generation_id,
        "retry_round": 1,
        "max_retries": 1,
        "source_geometry_attempt_id": attempt_id,
        "failed_result_json_sha256": hashlib.sha256(failed.read_bytes()).hexdigest(),
        "source_input_path": str(metadata.resolve()),
        "source_input_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
        "geometry_retry_identity": {
            "schema_version": 2,
            "fixture_physical_identity": tag,
        },
        "compatibility_strength": "strict_physical_identity",
        "legacy_identity_import": False,
        "checkpoint_xyz_path": str(old_seed.resolve()),
        "checkpoint_xyz_sha256": hashlib.sha256(old_seed.read_bytes()).hexdigest(),
        "optimizer_adjustment": "reduced_trust_continuation",
        "attempt_checkpoint_json": str(immutable.resolve()),
        "active_checkpoint_json": str(active.resolve()),
    }
    immutable.write_text(json.dumps(checkpoint), encoding="utf-8")
    active.write_text(json.dumps(checkpoint), encoding="utf-8")


def _prepopulate_success_with_active_stage1(
    project: Path, *, n_value: int, conformer: int
) -> None:
    _prepopulate_failed_stage1(
        project, n_value=n_value, conformer=conformer
    )
    tag = _tag(n_value, conformer)
    result = (
        _job_root(project, n_value, conformer)
        / "results_stage1"
        / "json"
        / f"{tag}.opt_q.json"
    )
    result.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": tag,
                "status": "success",
                "geometry_attempt_id": "prior-generation:a1",
                "retry_generation_id": "prior-generation",
            }
        ),
        encoding="utf-8",
    )


def _prepopulate_legacy_failed_stage1(
    project: Path, *, n_value: int, conformer: int
) -> None:
    tag = _tag(n_value, conformer)
    metadata = _metadata_path(project, tag)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps({"tag": tag}), encoding="utf-8")
    stage1_root = _job_root(project, n_value, conformer) / "results_stage1"
    failed = stage1_root / "json" / f"{tag}.opt_q.json"
    failed.parent.mkdir(parents=True, exist_ok=True)
    failed.write_text(
        json.dumps(
            {
                "stage": "stage1_optimize_reference_q",
                "tag": tag,
                "status": "failed",
                "input_path": str(metadata.resolve()),
                "error": {
                    "type": "RuntimeError",
                    "message": "Geometry optimization did not converge within 200 steps",
                },
            }
        ),
        encoding="utf-8",
    )
    trajectory = stage1_root / "xyz" / f"{tag}.q_opt_trajectory.xyz"
    trajectory.parent.mkdir(parents=True, exist_ok=True)
    trajectory.write_text(
        "1\nlegacy opt cycle=0 energy_Ha=-1.0\nH 0.0 0.0 0.0\n",
        encoding="utf-8",
    )


def _run(
    tmp_path: Path,
    *,
    force: int,
    tags: list[str],
    fail_tag: str = "",
    fail_count: int = 0,
    retry_max: int = 2,
    pipeline_run_id: str = "fixture-run",
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    assert BASH is not None
    project = tmp_path / "run"
    project.mkdir(parents=True, exist_ok=True)
    fake_python = tmp_path / "fake_python"
    _write_fake_python(fake_python)
    call_log = tmp_path / "calls.tsv"
    state_dir = tmp_path / "fake_state"
    sources = []
    for index in range(3):
        source = tmp_path / f"source_{index}.json"
        source.write_text("{}\n", encoding="utf-8")
        sources.append(source)
    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": str(fake_python),
            "SOURCE_STAGE1_JSONS": " ".join(str(path) for path in sources),
            "ONLY_TAGS": " ".join(tags),
            "FORCE": str(force),
            "PIPELINE_RUN_ID": pipeline_run_id,
            "AUTO_GEOM_RETRY": "1",
            "GEOM_RETRY_MAX": str(retry_max),
            "GEOM_CONTINUE_STEPS": "50",
            "GEOM_TREND_WINDOW": "20",
            "GEOM_RETRY_TRUST": "0.05",
            "GEOM_RETRY_TMAX": "0.15",
            "RUN_STAGE3": "0",
            "RUN_STAGE5": "0",
            "RUN_RADICAL_ANALYSIS": "0",
            "MAX_PARALLEL": "1",
            "ALLOW_EXTREME_CHARGE": "0",
            "GPU_UTILIZATION_THRESHOLD": "",
            "GPU_POLL_SECONDS": "10.0",
            "MAX_CENTER_GRADIENT_AU": "3.0e-4",
            "MAX_HESSIAN_ANTISYMMETRY": "1.0e-5",
            # Existing behavior fixtures exercise the preserved shell engine.
            # Dedicated dispatch tests below override this to the new default.
            "RETRY_ENGINE": "legacy",
            "CUDA_COMPAT": "",
            "FAKE_CALL_LOG": str(call_log),
            "FAKE_STATE_DIR": str(state_dir),
            "FAKE_STAGE1_FAIL_TAG": fail_tag,
            "FAKE_STAGE1_FAIL_COUNT": str(fail_count),
        }
    )
    if extra_env:
        env.update(extra_env)
    completed = subprocess.run(
        [BASH, str(RUNNER), str(project)],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        check=False,
    )
    return completed, call_log, project


def _stage1_calls(call_log: Path, tag: str) -> list[dict[str, Any]]:
    if not call_log.is_file():
        return []
    calls = []
    for line in call_log.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or fields[:2] != ["stage1", tag]:
            continue
        calls.append(
            {
                key: value
                for key, value in (field.split("=", 1) for field in fields[2:])
            }
        )
    return calls


def _stage1_marker_attempt_ids(call_log: Path, tag: str) -> list[str]:
    if not call_log.is_file():
        return []
    attempt_ids = []
    for line in call_log.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if (
            len(fields) != 4
            or fields[0] != "marker"
            or fields[1] not in {"stage1", "stage1_optimize_reference_q"}
            or fields[2] != tag
        ):
            continue
        attempt_ids.append(fields[3].split("=", 1)[1])
    return attempt_ids


def _checkpoint_calls(call_log: Path, tag: str) -> list[dict[str, str]]:
    if not call_log.is_file():
        return []
    calls = []
    for line in call_log.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or fields[:2] != ["checkpoint", tag]:
            continue
        calls.append(
            {
                key: value
                for key, value in (field.split("=", 1) for field in fields[2:])
            }
        )
    return calls


def _stage4_calls(call_log: Path, tag: str) -> list[dict[str, str]]:
    if not call_log.is_file():
        return []
    calls = []
    for line in call_log.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or fields[:2] != ["stage4", tag]:
            continue
        calls.append(
            {
                key: value
                for key, value in (field.split("=", 1) for field in fields[2:])
            }
        )
    return calls


def test_empty_retry_engine_uses_default_generic_handler(tmp_path: Path) -> None:
    tag = _tag(1, 1)
    completed, call_log, project = _run(
        tmp_path,
        force=1,
        tags=[tag],
        extra_env={"RETRY_ENGINE": ""},
    )

    assert completed.returncode == 0, completed.stdout
    lines = call_log.read_text(encoding="utf-8").splitlines()
    handler_calls = [line.split("\t")[1:] for line in lines if line.startswith("handler\t")]
    assert len(handler_calls) == 1
    arguments = handler_calls[0]
    assert arguments[arguments.index("--manifest") + 1] == str(
        (project / "prepared_inputs" / "manifest.json").resolve()
    )
    assert arguments[arguments.index("--project-root") + 1] == str(project)
    assert arguments[arguments.index("--force") + 1] == "1"
    assert "--no-run-stage3" in arguments
    assert "--no-run-stage5" in arguments
    assert "--no-radical-analysis" in arguments
    assert arguments[arguments.index("--only-tags") + 1 :] == [tag]
    assert _stage1_calls(call_log, tag) == []


def test_invalid_retry_engine_fails_before_preparation(tmp_path: Path) -> None:
    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[_tag(1, 1)],
        extra_env={"RETRY_ENGINE": "unknown"},
    )

    assert completed.returncode == 2
    assert "RETRY_ENGINE must be handler or legacy" in completed.stdout
    assert not call_log.exists()


def test_handler_receives_extreme_charge_gpu_and_stage5_quality_controls(
    tmp_path: Path,
) -> None:
    completed, call_log, _ = _run(
        tmp_path,
        force=0,
        tags=[_tag(2, 1)],
        extra_env={
            "RETRY_ENGINE": "handler",
            "ALLOW_EXTREME_CHARGE": "1",
            "GPU_UTILIZATION_THRESHOLD": "35",
            "GPU_POLL_SECONDS": "2.5",
            "MAX_CENTER_GRADIENT_AU": "2.0e-4",
            "MAX_HESSIAN_ANTISYMMETRY": "2.0e-6",
        },
    )

    assert completed.returncode == 0, completed.stdout
    handler_line = next(
        line
        for line in call_log.read_text(encoding="utf-8").splitlines()
        if line.startswith("handler\t")
    )
    arguments = handler_line.split("\t")[1:]
    assert "--allow-extreme-charge" in arguments
    assert arguments[arguments.index("--gpu-utilization-threshold") + 1] == "35"
    assert arguments[arguments.index("--gpu-poll-seconds") + 1] == "2.5"
    assert arguments[arguments.index("--max-center-gradient-au") + 1] == "2.0e-4"
    assert arguments[arguments.index("--max-hessian-antisymmetry") + 1] == "2.0e-6"


def test_invalid_extreme_charge_acknowledgement_fails_before_preparation(
    tmp_path: Path,
) -> None:
    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[_tag(1, 1)],
        extra_env={"ALLOW_EXTREME_CHARGE": "yes"},
    )

    assert completed.returncode == 2
    assert "ALLOW_EXTREME_CHARGE must be 0 or 1" in completed.stdout
    assert not call_log.exists()


def test_legacy_stage4_receives_extreme_charge_acknowledgement(tmp_path: Path) -> None:
    tag = _tag(1, 1)
    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[tag],
        extra_env={"ALLOW_EXTREME_CHARGE": "1"},
    )

    assert completed.returncode == 0, completed.stdout
    assert _stage4_calls(call_log, tag) == [{"allow_extreme_charge": "1"}]


def test_force_one_ignores_old_checkpoint_on_initial_attempt(tmp_path: Path) -> None:
    tag = _tag(1, 1)
    project = tmp_path / "run"
    _prepopulate_failed_stage1(project, n_value=1, conformer=1)

    completed, call_log, project = _run(
        tmp_path,
        force=1,
        tags=[tag],
        fail_tag=tag,
        fail_count=1,
        retry_max=1,
    )

    assert completed.returncode == 0, completed.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["0", "1"]
    assert calls[0]["generation_id"] != "prior-generation"
    assert len({call["attempt_id"] for call in calls}) == 2
    assert len({call["generation_id"] for call in calls}) == 1
    assert _stage1_marker_attempt_ids(call_log, tag) == [
        call["attempt_id"] for call in calls
    ]
    retry_root = _stage1_retry_root(
        project, n_value=1, conformer=1, tag=tag
    )
    active = retry_root / f"{tag}.geometry_retry_checkpoint.json"
    assert not active.exists()
    retired = retry_root / "retired"
    assert len(list(retired.glob("*.geometry_retry_checkpoint.json"))) == 1
    assert len(list(retired.glob("*.geometry_retry_retirement.json"))) == 1
    assert Path(calls[1]["restart_checkpoint"]).is_file()


def test_force_zero_starts_from_prior_failed_checkpoint(tmp_path: Path) -> None:
    tag = _tag(1, 1)
    project = tmp_path / "run"
    _prepopulate_failed_stage1(project, n_value=1, conformer=1)

    completed, call_log, _ = _run(
        tmp_path,
        force=0,
        tags=[tag],
        retry_max=1,
    )

    assert completed.returncode == 0, completed.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["1"]
    assert [call["maxsteps"] for call in calls] == ["50"]
    assert calls[0]["generation_id"] == "prior-generation"
    assert calls[0]["attempt_id"] != "prior-attempt"
    assert "attempt_01" in Path(calls[0]["restart_checkpoint"]).parts
    assert _stage1_marker_attempt_ids(call_log, tag) == [calls[0]["attempt_id"]]


def test_retired_success_allows_new_force_zero_retry_generation(
    tmp_path: Path,
) -> None:
    tag = _tag(1, 1)
    first, call_log, project = _run(
        tmp_path,
        force=1,
        tags=[tag],
        fail_tag=tag,
        fail_count=1,
        retry_max=1,
        pipeline_run_id="generation-one",
    )
    assert first.returncode == 0, first.stdout

    retry_root = _stage1_retry_root(
        project, n_value=1, conformer=1, tag=tag
    )
    active = retry_root / f"{tag}.geometry_retry_checkpoint.json"
    assert not active.exists()

    second, _, _ = _run(
        tmp_path,
        force=0,
        tags=[tag],
        fail_tag=tag,
        # The persistent fake call count is 2 after the first invocation, so
        # attempt 3 fails and attempt 4 succeeds in this new generation.
        fail_count=3,
        retry_max=1,
        pipeline_run_id="generation-two",
        extra_env={"FAKE_STAGE1_CURRENT_STALE": "1"},
    )

    assert second.returncode == 0, second.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["0", "1", "0", "1"]
    first_generations = {call["generation_id"] for call in calls[:2]}
    second_generations = {call["generation_id"] for call in calls[2:]}
    assert first_generations == {"generation-one:s1:1:1"}
    assert second_generations == {"generation-two:s1:1:1"}
    assert not active.exists()
    retired = retry_root / "retired"
    assert len(list(retired.glob("*.geometry_retry_checkpoint.json"))) == 2
    assert len(list(retired.glob("*.geometry_retry_retirement.json"))) == 2


def test_success_crash_window_is_retired_before_stale_force_zero_rerun(
    tmp_path: Path,
) -> None:
    tag = _tag(1, 1)
    project = tmp_path / "run"
    _prepopulate_success_with_active_stage1(
        project, n_value=1, conformer=1
    )

    completed, call_log, _ = _run(
        tmp_path,
        force=0,
        tags=[tag],
        fail_tag=tag,
        fail_count=1,
        retry_max=1,
        pipeline_run_id="post-crash-generation",
        extra_env={"FAKE_STAGE1_CURRENT_STALE": "1"},
    )

    assert completed.returncode == 0, completed.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["0", "1"]
    assert {call["generation_id"] for call in calls} == {
        "post-crash-generation:s1:1:1"
    }
    retry_root = _stage1_retry_root(
        project, n_value=1, conformer=1, tag=tag
    )
    assert not (retry_root / f"{tag}.geometry_retry_checkpoint.json").exists()
    retired = retry_root / "retired"
    assert len(list(retired.glob("*.geometry_retry_checkpoint.json"))) == 2
    assert len(list(retired.glob("*.geometry_retry_retirement.json"))) == 2


def test_force_zero_legacy_failure_restarts_from_initial_by_default(
    tmp_path: Path,
) -> None:
    tag = _tag(1, 1)
    _prepopulate_legacy_failed_stage1(
        tmp_path / "run", n_value=1, conformer=1
    )

    completed, call_log, _ = _run(
        tmp_path,
        force=0,
        tags=[tag],
        retry_max=1,
    )

    assert completed.returncode == 0, completed.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["0"]
    assert calls[0]["legacy_checkpoint"] == "0"
    assert _checkpoint_calls(call_log, tag) == []


def test_force_zero_legacy_opt_in_migrates_with_force_one_checkpoint(
    tmp_path: Path,
) -> None:
    tag = _tag(1, 1)
    _prepopulate_legacy_failed_stage1(
        tmp_path / "run", n_value=1, conformer=1
    )

    completed, call_log, _ = _run(
        tmp_path,
        force=0,
        tags=[tag],
        retry_max=1,
        extra_env={"ALLOW_LEGACY_GEOM_RETRY": "1"},
    )

    assert completed.returncode == 0, completed.stdout
    calls = _stage1_calls(call_log, tag)
    assert [call["restart"] for call in calls] == ["1"]
    assert calls[0]["legacy_checkpoint"] == "1"
    checkpoint_calls = _checkpoint_calls(call_log, tag)
    assert [call["force_mode"] for call in checkpoint_calls] == ["1"]
    assert [call["legacy_import"] for call in checkpoint_calls] == ["1"]


def test_retry_exhaustion_is_initial_plus_n_and_queue_continues(tmp_path: Path) -> None:
    failing_tag = _tag(1, 1)
    following_tag = _tag(1, 2)

    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[failing_tag, following_tag],
        fail_tag=failing_tag,
        fail_count=99,
        retry_max=2,
    )

    assert completed.returncode == 1, completed.stdout
    failed_calls = _stage1_calls(call_log, failing_tag)
    assert [call["restart"] for call in failed_calls] == ["0", "1", "1"]
    assert len({call["attempt_id"] for call in failed_calls}) == 3
    assert len({call["generation_id"] for call in failed_calls}) == 1
    assert _stage1_marker_attempt_ids(call_log, failing_tag) == [
        call["attempt_id"] for call in failed_calls
    ]
    assert len(_stage1_calls(call_log, following_tag)) == 1
    assert "exit status 1" in completed.stdout


@pytest.mark.parametrize(
    ("extra_env", "expected_message"),
    [
        ({"GEOM_TREND_WINDOW": "1"}, "GEOM_TREND_WINDOW must be at least 2"),
        (
            {"GEOM_RETRY_TRUST": "0.20", "GEOM_RETRY_TMAX": "0.10"},
            "trust <= tmax",
        ),
    ],
)
def test_invalid_retry_configuration_fails_before_preparation(
    tmp_path: Path, extra_env: dict[str, str], expected_message: str
) -> None:
    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[_tag(1, 1)],
        extra_env=extra_env,
    )

    assert completed.returncode == 2
    assert expected_message in completed.stdout
    assert not call_log.exists()


def test_minimum_retry_configuration_boundaries_are_accepted(tmp_path: Path) -> None:
    completed, call_log, _ = _run(
        tmp_path,
        force=1,
        tags=[_tag(1, 1)],
        extra_env={
            "GEOM_TREND_WINDOW": "2",
            "GEOM_RETRY_TRUST": "0.10",
            "GEOM_RETRY_TMAX": "0.10",
        },
    )

    assert completed.returncode == 0, completed.stdout
    assert call_log.exists()
