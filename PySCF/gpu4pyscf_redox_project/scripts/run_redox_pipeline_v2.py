#!/usr/bin/env python3
"""Canonical schema-v2 redox driver.

Legacy stage-3/4/5 scripts remain readable but are never selected here.
Schema-v2 artifacts are isolated below ``<project-root>/results_v2``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from redox_common import (
    OPT_SETTINGS,
    atomic_write_json,
    file_sha256,
    load_json,
    normalize_metadata,
    resolved_method_settings,
    settings_signature,
)
from stage2_frontier_screen_q import FRONTIER_SETTINGS
from redox_frequency import HESSIAN_CAPABILITY_POLICY
from redox_reference import load_reference_profile, reference_profile_signature


SCRIPT_DIR = Path(__file__).resolve().parent
STAGE_SCRIPTS = {
    1: SCRIPT_DIR / "stage1_optimize_reference_q.py",
    2: SCRIPT_DIR / "stage2_frontier_screen_q.py",
    3: SCRIPT_DIR / "stage3_fixed_geometry_redox.py",
    4: SCRIPT_DIR / "stage4_adiabatic_relaxation.py",
    5: SCRIPT_DIR / "stage5_direct_solution_thermochemistry.py",
}
V2_STAGE_NAMES = {
    3: "stage3_fixed_geometry_redox",
    4: "stage4_adiabatic_relaxation",
    5: "stage5_direct_solution_thermochemistry",
}
KNOWN_OUTPUT_SUFFIXES = (
    ".opt_q.json",
    ".frontier_q.json",
    ".vertical_qm1.json",
    ".vertical_qp1.json",
    ".adiabatic_reduction.json",
    ".adiabatic_oxidation.json",
    "pipeline_summary.json",
)
CUDA_COMPAT_DEFAULT = "/usr/local/cuda-12.8/compat"


# --- Inlined from run_redox_pipeline.py (schema-v1 driver) -----------------
# Copied rather than imported so this module has no dependency on
# run_redox_pipeline.py, which is scheduled for removal.


def build_subprocess_env(
    cuda_compat: str | None = CUDA_COMPAT_DEFAULT,
) -> dict[str, str]:

    env = os.environ.copy()

    if cuda_compat:
        compat_path = Path(cuda_compat).expanduser().resolve()

        if compat_path.is_dir():
            current = env.get("LD_LIBRARY_PATH", "")

            entries = [str(compat_path)]
            if current:
                entries.append(current)

            env["LD_LIBRARY_PATH"] = os.pathsep.join(entries)

    env["PYTHONUTF8"] = "1"
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["NUMEXPR_NUM_THREADS"] = "6"
    env["OPENBLAS_NUM_THREADS"] = "6"

    return env


def valid_software_provenance(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    required = {"pyscf", "gpu4pyscf", "numpy"}
    if not required.issubset(value):
        return False
    return all(
        isinstance(value.get(package), Mapping)
        and {"distribution", "version"}.issubset(value[package])
        for package in required
    )


def probe_child_software_versions(python_executable: str) -> Dict[str, Any]:
    """Read provenance from the exact interpreter used for stage subprocesses."""
    marker = "REDOX_SOFTWARE_VERSIONS="
    code = (
        "import json; "
        "from redox_common import software_versions; "
        f"print({marker!r} + json.dumps(software_versions(), sort_keys=True))"
    )
    try:
        completed = subprocess.run(
            [python_executable, "-c", code],
            cwd=str(SCRIPT_DIR),
            env=build_subprocess_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            f"Cannot probe stage interpreter {python_executable!r}: {exc}"
        ) from exc
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
            if valid_software_provenance(payload):
                return dict(payload)
            break
    raise RuntimeError(
        f"Stage interpreter provenance probe failed (exit={completed.returncode}): "
        f"{completed.stdout[-2000:]}"
    )


@dataclass(frozen=True)
class ClusterJob:
    tag: str
    metadata_json: Path
    xyz_path: Optional[Path] = None


def discover_jobs(metadata_dir: Path, metadata_glob: str) -> List[ClusterJob]:
    paths = sorted(path for path in metadata_dir.glob(metadata_glob) if path.is_file())
    jobs: List[ClusterJob] = []
    errors: List[str] = []
    tags: Dict[str, Path] = {}
    for path in paths:
        if any(path.name.endswith(suffix) for suffix in KNOWN_OUTPUT_SUFFIXES):
            continue
        try:
            normalized = normalize_metadata(load_json(path), path)
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        tag = str(normalized["tag"])
        if tag in tags:
            raise RuntimeError(
                f"Duplicate tag '{tag}' from {tags[tag]} and {path}. Add unique 'tag' fields."
            )
        tags[tag] = path
        xyz_path = Path(str(normalized["xyz_path"])).resolve()
        jobs.append(ClusterJob(tag=tag, metadata_json=path.resolve(), xyz_path=xyz_path))
    if not jobs:
        detail = "\n".join(errors[:10])
        raise RuntimeError(f"No valid cluster metadata JSON files found.\n{detail}")
    if errors:
        print(f"[warning] skipped {len(errors)} invalid JSON files", file=sys.stderr)
        for message in errors[:10]:
            print(f"  {message}", file=sys.stderr)
    return jobs


def discover_jobs_from_csv(csv_path: Path) -> List[ClusterJob]:
    """Build cluster jobs from a CSV listing 'metadata_file,cluster_file' rows.

    Each metadata_file JSON is loaded and normalized as usual; cluster_file is
    used as the expected XYZ path and cross-checked against the path embedded
    in the metadata JSON (mismatches are reported as warnings, not errors).
    """
    csv_path = Path(csv_path).resolve()
    jobs: List[ClusterJob] = []
    errors: List[str] = []
    tags: Dict[str, Path] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or (
            "metadata_file" not in reader.fieldnames or "cluster_file" not in reader.fieldnames
        ):
            raise RuntimeError(
                f"{csv_path} must have a header with 'metadata_file' and 'cluster_file' columns."
            )
        for row_num, row in enumerate(reader, start=2):
            metadata_value = (row.get("metadata_file") or "").strip()
            cluster_value = (row.get("cluster_file") or "").strip()
            if not metadata_value:
                continue
            metadata_path = Path(metadata_value)
            if not metadata_path.is_absolute():
                metadata_path = (csv_path.parent / metadata_path).resolve()
            else:
                metadata_path = metadata_path.resolve()
            try:
                normalized = normalize_metadata(load_json(metadata_path), metadata_path)
            except Exception as exc:
                errors.append(f"row {row_num} ({metadata_path}): {type(exc).__name__}: {exc}")
                continue
            tag = str(normalized["tag"])
            if tag in tags:
                raise RuntimeError(
                    f"Duplicate tag '{tag}' from {tags[tag]} and {metadata_path}. Add unique 'tag' fields."
                )
            tags[tag] = metadata_path
            xyz_path = Path(str(normalized["xyz_path"])).resolve()
            if cluster_value:
                expected_xyz_path = Path(cluster_value)
                if not expected_xyz_path.is_absolute():
                    expected_xyz_path = (csv_path.parent / expected_xyz_path).resolve()
                else:
                    expected_xyz_path = expected_xyz_path.resolve()
                if expected_xyz_path != xyz_path:
                    print(
                        f"[warning] row {row_num}: cluster_file {expected_xyz_path} does not match "
                        f"metadata xyz path {xyz_path}; using metadata xyz path",
                        file=sys.stderr,
                    )
            jobs.append(ClusterJob(tag=tag, metadata_json=metadata_path, xyz_path=xyz_path))
    if not jobs:
        detail = "\n".join(errors[:10])
        raise RuntimeError(f"No valid cluster metadata rows found in {csv_path}.\n{detail}")
    if errors:
        print(f"[warning] skipped {len(errors)} invalid CSV rows", file=sys.stderr)
        for message in errors[:10]:
            print(f"  {message}", file=sys.stderr)
    return jobs


def run_command(
    command: Sequence[str],
    log_path: Path,
    dry_run: bool,
    progress_message: Optional[str] = None,
) -> int:
    env = build_subprocess_env()

    if progress_message:
        print(progress_message)
    printable = " ".join(command)
    print(printable)
    if dry_run:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(f"$ {printable}\n")
        handle.flush()
        process = subprocess.run(
            list(command),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            env=env,
        )
    return int(process.returncode)


# --- End inlined block ------------------------------------------------------


def parse_stages(value: str) -> List[int]:
    if value.strip().lower() == "all":
        return [1, 2, 3, 4, 5]
    stages = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not stages or any(stage not in {1, 2, 3, 4, 5} for stage in stages):
        raise argparse.ArgumentTypeError("--stages must be 'all' or a comma list from 1..5")
    return stages


def stage_paths(v2_root: Path, tag: str, direction: str) -> Dict[int, Path]:
    return {
        1: v2_root / "stage1" / "json" / f"{tag}.opt_q.json",
        2: v2_root / "stage2" / "json" / f"{tag}.frontier_q.json",
        3: v2_root / "stage3" / direction / "json" / f"{tag}.fixed_geometry_{direction}.json",
        4: v2_root / "stage4" / direction / "json" / f"{tag}.adiabatic_{direction}.json",
        5: v2_root / "stage5" / direction / "json" / f"{tag}.direct_solution_{direction}.json",
    }


def _successful(
    path: Path,
    stage: int,
    direction: Optional[str] = None,
    expected: Optional[Mapping[str, Any]] = None,
) -> bool:
    if not path.exists():
        return False
    try:
        result = load_json(path)
    except Exception:
        return False
    if result.get("status") != "success":
        return False
    if stage >= 3:
        valid = (
            result.get("schema_version") == 2
            and result.get("stage") == V2_STAGE_NAMES[stage]
            and result.get("direction") == direction
        )
    else:
        valid = result.get("stage") == (
            "stage1_optimize_reference_q" if stage == 1 else "stage2_frontier_screen_q"
        )
    if expected:
        def nested_value(payload: Mapping[str, Any], dotted_key: str) -> Any:
            value: Any = payload
            for part in dotted_key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    return None
                value = value[part]
            return value

        valid = valid and all(
            nested_value(result, key) == value for key, value in expected.items()
        )
    if valid and stage == 5:
        for state_name in ("reference", "target"):
            state_path = Path(str(result.get(f"{state_name}_state_thermochemistry_json", "")))
            stored_sha = result.get(f"{state_name}_state_thermochemistry_json_sha256")
            if not state_path.is_file() or not stored_sha:
                valid = False
                break
            try:
                if file_sha256(state_path) != stored_sha:
                    valid = False
                    break
            except OSError:
                valid = False
                break
    return bool(valid)


def _directions(mode: str, reference_charge: int) -> List[str]:
    if mode == "none":
        return []
    if mode in {"reduction", "oxidation"}:
        return [mode]
    if mode == "both":
        return ["reduction", "oxidation"]
    if reference_charge > 0:
        return ["reduction"]
    if reference_charge < 0:
        return ["oxidation"]
    return ["reduction", "oxidation"]


def _reference_charge(job: ClusterJob, frontier_path: Path) -> int:
    if frontier_path.exists():
        result = load_json(frontier_path)
        return int(result["reference_state"]["charge"])
    normalized = normalize_metadata(load_json(job.metadata_json), job.metadata_json)
    return int(normalized["states"]["reference_q"]["charge"])


def _solvent_args(args: argparse.Namespace, *, include_generic_eps: bool = False) -> List[str]:
    values = ["--solvent-model", args.solvent_model]
    if include_generic_eps and args.solvent_eps is not None:
        values.extend(["--solvent-eps", str(args.solvent_eps)])
    if args.solvent_model == "pcm":
        if args.pcm_method is not None:
            values.extend(["--pcm-method", args.pcm_method])
        if args.pcm_eps is not None:
            values.extend(["--pcm-eps", str(args.pcm_eps)])
        if args.pcm_lebedev_order is not None:
            values.extend(["--pcm-lebedev-order", str(args.pcm_lebedev_order)])
    return values


def _method_args(xc: Optional[str], basis: Optional[str]) -> List[str]:
    values: List[str] = []
    if xc is not None:
        values.extend(["--xc", xc])
    if basis is not None:
        values.extend(["--basis", basis])
    return values


def _resolved_methods(args: argparse.Namespace) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve the exact stage-1/stage-2 method payloads."""
    opt = dict(OPT_SETTINGS)
    final = dict(FRONTIER_SETTINGS)
    if args.opt_xc is not None:
        opt["xc"] = str(args.opt_xc)
    if args.opt_basis is not None:
        opt["basis"] = str(args.opt_basis)
    if args.final_xc is not None:
        final["xc"] = str(args.final_xc)
    if args.final_basis is not None:
        final["basis"] = str(args.final_basis)
    if args.solvent_eps is not None:
        opt["solvent_eps"] = float(args.solvent_eps)
        final["solvent_eps"] = float(args.solvent_eps)
    common = {
        "solvent_model": args.solvent_model,
        "solvent_eps": args.solvent_eps,
        "pcm_method": args.pcm_method,
        "pcm_eps": args.pcm_eps,
        "pcm_lebedev_order": args.pcm_lebedev_order,
    }
    opt = resolved_method_settings(opt, **common)
    final = resolved_method_settings(final, **common)
    return opt, final


def _expected_method_signatures(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve the exact stage-1/stage-2 methods used for resume invalidation."""
    opt, final = _resolved_methods(args)
    return settings_signature(opt), settings_signature(final)


def _run(
    command: Sequence[str],
    *,
    log_path: Path,
    args: argparse.Namespace,
    label: str,
) -> bool:
    code = run_command(command, log_path, args.dry_run, progress_message=label)
    if code != 0:
        if args.stop_on_error:
            raise RuntimeError(f"{label} failed with exit code {code}; see {log_path}")
        print(f"[error] {label} failed with exit code {code}; see {log_path}", file=sys.stderr)
        return False
    return True


def execute_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    stages = parse_stages(args.stages)
    stage5_mode = (
        args.stage5_direction_mode or args.stage4_direction_mode or args.direction_mode
    )
    stage5_requested = 5 in stages and stage5_mode != "none"
    thermal_phase = getattr(args, "thermal_phase", None) or args.solvent_model
    if stage5_requested and args.thermal_model is None:
        raise ValueError(
            "Stage 5 requires an explicit --thermal-model choice."
        )
    if stage5_requested and thermal_phase != args.solvent_model:
        raise ValueError(
            "--thermal-phase must match --solvent-model. Mixing gas and solution "
            "electronic/thermal terms is prohibited."
        )
    if stage5_requested and args.device != "gpu":
        raise ValueError(
            "Stage 5 uses the GPU4PySCF bench Hessian contract; --device cpu is "
            "not accepted for thermal calculations."
        )
    reference_profile = None
    reference_profile_path = None
    reference_profile_sha256 = None
    reference_profile_id = None
    if stage5_requested:
        if args.reference_profile_json is None:
            raise ValueError(
                "Stage 5 requires --reference-profile-json; no electrode or qRRHO "
                "defaults are inferred."
            )
        reference_profile_path = Path(args.reference_profile_json).resolve()
        thermal_method, _ = _resolved_methods(args)
        profile_validation: Dict[str, Any] = {
            "phase": "gas" if thermal_phase == "gas" else "implicit_solution",
            "temperature_K": float(args.temperature_k),
            "pressure_Pa": float(args.pressure_pa),
        }
        if thermal_phase != "gas":
            profile_validation["solvent_model"] = thermal_phase
            if thermal_phase == "pcm":
                profile_validation.update(
                    {
                        "pcm_method": str(thermal_method["pcm_method"]),
                        "pcm_eps": float(thermal_method["pcm_eps"]),
                        "pcm_lebedev_order": int(
                            thermal_method["pcm_lebedev_order"]
                        ),
                    }
                )
            else:  # SMD
                profile_validation.update(
                    {
                        "smd_solvent_name": str(
                            thermal_method["smd_solvent_name"]
                        ),
                        "smd_descriptors": list(
                            thermal_method["smd_descriptors"]
                        ),
                        "smd_lebedev_order": int(
                            thermal_method["smd_lebedev_order"]
                        ),
                    }
                )
        reference_profile = load_reference_profile(
            reference_profile_path,
            **profile_validation,
        )
        reference_profile_sha256 = file_sha256(reference_profile_path)
        reference_profile_id = reference_profile_signature(reference_profile)
    if stage5_requested and args.adiabatic_opt_level != "low":
        raise ValueError(
            "Stage 5 currently requires --adiabatic-opt-level low so the reference "
            "and target Hessians use the same-phase stage-1/stage-4 thermal "
            "Hamiltonian. A high-level target optimization must be run as a separate "
            "sensitivity lane until a dedicated --thermal-xc/--thermal-basis contract "
            "is implemented."
        )

    if args.input_csv:
        input_csv = Path(args.input_csv).resolve()
        jobs = discover_jobs_from_csv(input_csv)
        project_root = Path(args.project_root).resolve() if args.project_root else input_csv.parent
    else:
        project_root = (
            Path(args.project_root).resolve()
            if args.project_root
            else SCRIPT_DIR.parent.resolve()
        )
        metadata_dir = (
            Path(args.metadata_dir).resolve()
            if args.metadata_dir
            else project_root / "inputs" / "metadata"
        )
        jobs = discover_jobs(metadata_dir, args.metadata_glob)
    v2_root = project_root / "results_v2"
    pipeline_logs = v2_root / "pipeline" / "logs"
    expected_opt_method, expected_final_method = _resolved_methods(args)
    expected_opt_signature = settings_signature(expected_opt_method)
    expected_final_signature = settings_signature(expected_final_method)
    if args.adiabatic_opt_level == "low":
        expected_stage4_opt_signature = expected_opt_signature
    else:
        expected_stage4_method = dict(expected_final_method)
        expected_stage4_method["max_geometry_steps"] = 200
        expected_stage4_opt_signature = settings_signature(expected_stage4_method)
    expected_software_versions = probe_child_software_versions(args.python)
    expected_stage1 = {
        "device": args.device,
        "method_signature": expected_opt_signature,
        "software_versions": expected_software_versions,
    }
    expected_stage2 = {
        "device": args.device,
        "reference_energy_method_signature": expected_final_signature,
        "software_versions": expected_software_versions,
        "frontier.window": int(args.frontier_window),
    }
    summary: Dict[str, Any] = {
        "schema_version": 2,
        "driver": "run_redox_pipeline_v2",
        "legacy_stage_scripts_used": False,
        "project_root": str(project_root),
        "results_root": str(v2_root),
        "stages": stages,
        "direction_modes": {
            "stage3": args.stage3_direction_mode or args.direction_mode,
            "stage4": args.stage4_direction_mode or args.direction_mode,
            "stage5": args.stage5_direction_mode or args.stage4_direction_mode or args.direction_mode,
        },
        "thermal_model": args.thermal_model,
        "thermal_phase": thermal_phase if stage5_requested else None,
        "hessian_mode": (
            "mf_hessian_backend_component_fd_allowed" if stage5_requested else None
        ),
        "hessian_policy_id": (
            HESSIAN_CAPABILITY_POLICY["policy_id"] if stage5_requested else None
        ),
        "project_numerical_hessian_allowed": False if stage5_requested else None,
        "backend_internal_component_finite_difference_allowed": (
            True if stage5_requested else None
        ),
        "reference_profile_json": (
            str(reference_profile_path) if reference_profile_path is not None else None
        ),
        "reference_profile_json_sha256": reference_profile_sha256,
        "reference_profile_signature": reference_profile_id,
        "expected_method_signatures": {
            "stage1_geometry": expected_opt_signature,
            "stage2_final_energy": expected_final_signature,
        },
        "expected_software_versions": expected_software_versions,
        "jobs": {},
        "failures": [],
        "started_at": time.time(),
    }

    for job in jobs:
        record: Dict[str, Any] = {}
        summary["jobs"][job.tag] = record
        generic_paths = stage_paths(v2_root, job.tag, "reduction")
        normalized_job = normalize_metadata(load_json(job.metadata_json), job.metadata_json)
        input_xyz_path = Path(str(normalized_job["xyz_path"])).resolve()
        job_stage1_expected = {
            **expected_stage1,
            "input_metadata_json": str(job.metadata_json.resolve()),
            "input_metadata_sha256": file_sha256(job.metadata_json),
            "input_xyz_path": str(input_xyz_path),
            "input_xyz_sha256": file_sha256(input_xyz_path),
        }

        if 1 in stages:
            output = generic_paths[1]
            if _successful(output, 1, expected=job_stage1_expected) and not args.force:
                record["stage1"] = "skipped_current"
            else:
                command = [
                    args.python,
                    str(STAGE_SCRIPTS[1]),
                    str(job.metadata_json),
                    "--output-dir",
                    str(v2_root / "stage1"),
                    "--device",
                    args.device,
                    *_solvent_args(args, include_generic_eps=True),
                    *_method_args(args.opt_xc, args.opt_basis),
                ]
                if args.no_trajectory:
                    command.append("--no-trajectory")
                record["stage1"] = "success" if _run(
                    command,
                    log_path=pipeline_logs / f"{job.tag}.01_opt.log",
                    args=args,
                    label=f"[v2 stage1] {job.tag}",
                ) else "failed"
                if record["stage1"] == "failed":
                    summary["failures"].append(
                        {"tag": job.tag, "stage": 1, "reason": "subprocess_failed"}
                    )

        if 2 in stages:
            output = generic_paths[2]
            if not args.dry_run and not _successful(
                generic_paths[1], 1, expected=job_stage1_expected
            ):
                record["stage2"] = "blocked_missing_stage1"
                summary["failures"].append(
                    {
                        "tag": job.tag,
                        "stage": 2,
                        "reason": "missing_or_invalid_stage1",
                        "path": str(generic_paths[1]),
                    }
                )
            else:
                current_stage1 = (
                    load_json(generic_paths[1]) if generic_paths[1].exists() else {}
                )
                job_stage2_expected = {
                    **expected_stage2,
                    "input_opt_json": str(generic_paths[1].resolve()),
                    "input_opt_json_sha256": (
                        file_sha256(generic_paths[1])
                        if generic_paths[1].is_file()
                        else None
                    ),
                    "geometry_sha256": current_stage1.get("geometry_sha256"),
                }
            if record.get("stage2") == "blocked_missing_stage1":
                pass
            elif _successful(output, 2, expected=job_stage2_expected) and not args.force:
                record["stage2"] = "skipped_current"
            else:
                command = [
                    args.python,
                    str(STAGE_SCRIPTS[2]),
                    str(generic_paths[1]),
                    "--output-dir",
                    str(v2_root / "stage2"),
                    "--device",
                    args.device,
                    "--window",
                    str(args.frontier_window),
                    *_solvent_args(args, include_generic_eps=True),
                    *_method_args(args.final_xc, args.final_basis),
                ]
                record["stage2"] = "success" if _run(
                    command,
                    log_path=pipeline_logs / f"{job.tag}.02_frontier.log",
                    args=args,
                    label=f"[v2 stage2] {job.tag}",
                ) else "failed"
                if record["stage2"] == "failed":
                    summary["failures"].append(
                        {"tag": job.tag, "stage": 2, "reason": "subprocess_failed"}
                    )

        frontier_path = generic_paths[2]
        current_stage1 = load_json(generic_paths[1]) if generic_paths[1].exists() else {}
        job_stage2_expected = {
            **expected_stage2,
            "input_opt_json": str(generic_paths[1].resolve()),
            "input_opt_json_sha256": (
                file_sha256(generic_paths[1])
                if generic_paths[1].is_file()
                else None
            ),
            "geometry_sha256": current_stage1.get("geometry_sha256"),
        }
        if not args.dry_run and any(stage in stages for stage in (3, 4, 5)):
            if not _successful(frontier_path, 2, expected=job_stage2_expected):
                record["downstream"] = "blocked_missing_stage2"
                summary["failures"].append(
                    {
                        "tag": job.tag,
                        "stage": "3-5",
                        "reason": "missing_or_invalid_stage2",
                        "path": str(frontier_path),
                    }
                )
                continue
        reference_charge = _reference_charge(job, frontier_path)
        modes = {
            3: args.stage3_direction_mode or args.direction_mode,
            4: args.stage4_direction_mode or args.direction_mode,
            5: args.stage5_direction_mode or args.stage4_direction_mode or args.direction_mode,
        }

        for stage in (3, 4, 5):
            if stage not in stages:
                continue
            for direction in _directions(modes[stage], reference_charge):
                paths = stage_paths(v2_root, job.tag, direction)
                key = f"stage{stage}_{direction}"
                expected: Dict[str, Any] = {
                    "device": args.device,
                    "software_versions": expected_software_versions,
                }
                if stage in {3, 4}:
                    expected["input_frontier_json"] = str(frontier_path.resolve())
                    if frontier_path.exists():
                        expected["input_frontier_json_sha256"] = file_sha256(frontier_path)
                    if stage == 4:
                        expected["geometry_optimization_method.level"] = (
                            "geometry" if args.adiabatic_opt_level == "low" else "final"
                        )
                        expected["geometry_optimization_method_signature"] = (
                            expected_stage4_opt_signature
                        )
                else:
                    if reference_profile is None or reference_profile_path is None:
                        raise RuntimeError("validated reference profile is unavailable")
                    profile_qrrho = dict(reference_profile["thermal_qrrho"])
                    expected.update(
                        {
                            "input_frontier_json": str(frontier_path.resolve()),
                            "input_adiabatic_json": str(paths[4].resolve()),
                            "thermal_model": args.thermal_model,
                            "thermal_phase": thermal_phase,
                            "phase": (
                                "gas"
                                if thermal_phase == "gas"
                                else "implicit_solution"
                            ),
                            "hessian_mode": "mf_hessian_backend_component_fd_allowed",
                            "hessian_policy_id": HESSIAN_CAPABILITY_POLICY[
                                "policy_id"
                            ],
                            "temperature_K": float(args.temperature_k),
                            "pressure_Pa": float(args.pressure_pa),
                            "frequency_scale_factor": float(
                                profile_qrrho["frequency_scale_factor"]
                            ),
                            "max_center_gradient_au": float(args.max_center_gradient_au),
                            "max_hessian_antisymmetry": float(args.max_hessian_antisymmetry),
                            "thermal_qrrho": profile_qrrho,
                            "project_numerical_hessian_allowed": False,
                            "backend_internal_component_finite_difference_allowed": True,
                            "input_reference_profile_json": str(reference_profile_path),
                            "input_reference_profile_json_sha256": (
                                reference_profile_sha256
                            ),
                            "reference_profile_signature": reference_profile_id,
                            "reported_scope": (
                                "gas_phase_free_energy_only"
                                if thermal_phase == "gas"
                                else (
                                    "direct_solution_reaction_free_energy_and_profile_"
                                    "calibrated_electrode_potential_no_conformer_ensemble"
                                )
                            ),
                            "gas_phase_energy_used": thermal_phase == "gas",
                            "separate_solvation_free_energy_added": False,
                        }
                    )
                    if frontier_path.exists() and paths[4].exists():
                        expected["input_frontier_json_sha256"] = file_sha256(frontier_path)
                        expected["input_adiabatic_json_sha256"] = file_sha256(paths[4])
                        try:
                            stage4_result = load_json(paths[4])
                        except Exception:
                            stage4_result = None
                        if isinstance(stage4_result, Mapping):
                            integrity = stage4_result.get("integrity")
                            intact = integrity.get("intact") if isinstance(integrity, Mapping) else None
                            expected["fragmented_target_override_used"] = bool(
                                intact is False and args.allow_fragmented_target
                            )
                if _successful(paths[stage], stage, direction, expected) and not args.force:
                    record[key] = "skipped_current"
                    continue
                if stage == 3:
                    command = [
                        args.python,
                        str(STAGE_SCRIPTS[3]),
                        str(frontier_path),
                        "--direction",
                        direction,
                        "--output-dir",
                        str(v2_root / "stage3"),
                        "--device",
                        args.device,
                        *_solvent_args(args),
                    ]
                elif stage == 4:
                    command = [
                        args.python,
                        str(STAGE_SCRIPTS[4]),
                        str(frontier_path),
                        "--direction",
                        direction,
                        "--output-dir",
                        str(v2_root / "stage4"),
                        "--device",
                        args.device,
                        "--opt-level",
                        args.adiabatic_opt_level,
                        *_solvent_args(args),
                        *_method_args(args.opt_xc, args.opt_basis),
                    ]
                    if args.no_trajectory:
                        command.append("--no-trajectory")
                else:
                    if not args.dry_run and not _successful(paths[4], 4, direction):
                        record[key] = "blocked_missing_stage4"
                        summary["failures"].append(
                            {
                                "tag": job.tag,
                                "stage": 5,
                                "direction": direction,
                                "reason": "missing_or_invalid_stage4",
                                "path": str(paths[4]),
                            }
                        )
                        continue
                    command = [
                        args.python,
                        str(STAGE_SCRIPTS[5]),
                        str(frontier_path),
                        str(paths[4]),
                        "--direction",
                        direction,
                        "--thermal-model",
                        args.thermal_model,
                        "--thermal-phase",
                        thermal_phase,
                        "--reference-profile-json",
                        str(reference_profile_path),
                        "--output-dir",
                        str(v2_root / "stage5"),
                        "--device",
                        args.device,
                        "--temperature-k",
                        str(args.temperature_k),
                        "--pressure-pa",
                        str(args.pressure_pa),
                        "--max-center-gradient-au",
                        str(args.max_center_gradient_au),
                        "--max-hessian-antisymmetry",
                        str(args.max_hessian_antisymmetry),
                    ]
                    if args.allow_fragmented_target:
                        command.append("--allow-fragmented-target")
                    if args.force:
                        command.append("--force-state-recompute")
                if args.allow_extreme_charge:
                    if stage in {3, 4}:
                        command.append("--allow-extreme-charge")
                record[key] = "success" if _run(
                    command,
                    log_path=pipeline_logs / f"{job.tag}.{stage:02d}_{direction}.log",
                    args=args,
                    label=f"[v2 stage{stage} {direction}] {job.tag}",
                ) else "failed"
                if record[key] == "failed":
                    summary["failures"].append(
                        {
                            "tag": job.tag,
                            "stage": stage,
                            "direction": direction,
                            "reason": "subprocess_failed",
                        }
                    )

    summary["wall_time_sec"] = time.time() - summary["started_at"]
    summary["status"] = "failed" if summary["failures"] else "completed"
    summary_path = v2_root / "pipeline" / "latest_summary.json"
    if not args.dry_run:
        atomic_write_json(summary_path, summary)
    if summary["failures"] and not args.dry_run:
        raise RuntimeError(
            f"schema-v2 pipeline failed or had invalid prerequisites; see {summary_path}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Canonical schema-v2 phase-consistent redox pipeline"
    )
    parser.add_argument("--input-csv", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--metadata-glob", default="**/*.json")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--stages", default="all")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--frontier-window", type=int, default=3)
    parser.add_argument(
        "--opt-xc",
        default=None,
        help=(
            "Geometry/thermal XC. The native D3/D3BJ Hessian component is allowed "
            "and explicitly recorded by the GPU4PySCF bench policy; D4 is blocked."
        ),
    )
    parser.add_argument("--opt-basis", default=None)
    parser.add_argument(
        "--final-xc",
        default=None,
        help="Final electronic-energy XC; wb97x-d3bj remains allowed here.",
    )
    parser.add_argument("--final-basis", default=None)
    parser.add_argument(
        "--solvent-model", choices=["gas", "smd", "pcm"], default="smd"
    )
    parser.add_argument("--solvent-eps", type=float, default=None)
    parser.add_argument("--pcm-method", default=None)
    parser.add_argument("--pcm-eps", type=float, default=None)
    parser.add_argument("--pcm-lebedev-order", type=int, default=None)
    parser.add_argument(
        "--direction-mode",
        choices=["safe", "reduction", "oxidation", "both", "none"],
        default="safe",
    )
    parser.add_argument(
        "--stage3-direction-mode",
        choices=["safe", "reduction", "oxidation", "both", "none"],
        default=None,
    )
    parser.add_argument(
        "--stage4-direction-mode",
        choices=["safe", "reduction", "oxidation", "both", "none"],
        default=None,
    )
    parser.add_argument(
        "--stage5-direction-mode",
        choices=["safe", "reduction", "oxidation", "both", "none"],
        default=None,
    )
    parser.add_argument("--adiabatic-opt-level", choices=["low", "high"], default="low")
    parser.add_argument(
        "--thermal-model",
        choices=["rrho", "qrrho", "both"],
        default=None,
        help="Required only when stage 5 is requested; no scientific default is inferred.",
    )
    parser.add_argument(
        "--thermal-phase",
        choices=["gas", "pcm", "smd"],
        default=None,
        help=(
            "Stage-5 thermal phase. Defaults to --solvent-model and, when "
            "provided, must exactly match it; mixed-phase assembly is blocked."
        ),
    )
    parser.add_argument(
        "--reference-profile-json",
        default=None,
        help=(
            "Required when stage 5 is requested. Supplies the sourced qRRHO "
            "convention and, for PCM/SMD only, reference-electrode calibration."
        ),
    )
    parser.add_argument("--temperature-k", type=float, default=298.15)
    parser.add_argument("--pressure-pa", type=float, default=101325.0)
    parser.add_argument("--max-center-gradient-au", type=float, default=3.0e-4)
    parser.add_argument("--max-hessian-antisymmetry", type=float, default=1.0e-5)
    parser.add_argument("--allow-fragmented-target", action="store_true")
    parser.add_argument("--allow-extreme-charge", action="store_true")
    parser.add_argument("--no-trajectory", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    result = execute_pipeline(build_parser().parse_args())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
