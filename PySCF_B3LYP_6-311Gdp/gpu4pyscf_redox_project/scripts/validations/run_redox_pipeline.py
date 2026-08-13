#!/usr/bin/env python3
"""Inspect prior outputs and run only the required GPU4PySCF workflow stages.

The driver is intentionally sequential by default so multiple subprocesses do
not compete for the same GPU.  Each stage is a separate process, which releases
GPU memory cleanly after every cluster and makes interrupted calculations easy
to resume.

Selection policy
----------------
Stage 1: every input metadata JSON without a current successful opt_q output.
Stage 2: every successful stage-1 output without a matching frontier_q output.
Stage 3: successful frontier outputs selected by lowest LUMO; default = all.
Stage 4: successful frontier outputs selected by highest HOMO; default = all.
Stage 5: successful vertical results selected by largest EA (reduction) or
         smallest IP (oxidation); default = top 5%, reduction only.

All fractions, top-N limits, and energy cutoffs are configurable from the CLI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from redox_common import (
    OPT_SETTINGS,
    PROJECT_ROOT,
    atomic_write_json,
    file_sha256,
    load_json,
    normalize_metadata,
    settings_signature,
)
from stage2_frontier_screen_q import FRONTIER_SETTINGS

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE_SCRIPTS = {
    1: SCRIPT_DIR / "stage1_optimize_reference_q.py",
    2: SCRIPT_DIR / "stage2_frontier_screen_q.py",
    3: SCRIPT_DIR / "stage3_vertical_reduction_qm1.py",
    4: SCRIPT_DIR / "stage4_vertical_oxidation_qp1.py",
    5: SCRIPT_DIR / "stage5_adiabatic_relaxation.py",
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


@dataclass(frozen=True)
class ClusterJob:
    tag: str
    metadata_json: Path


def safe_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return load_json(path)
    except Exception:
        return None


def is_success(result: Optional[Mapping[str, Any]]) -> bool:
    return bool(result and result.get("status") == "success")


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
        jobs.append(ClusterJob(tag=tag, metadata_json=path.resolve()))
    if not jobs:
        detail = "\n".join(errors[:10])
        raise RuntimeError(f"No valid cluster metadata JSON files found.\n{detail}")
    if errors:
        print(f"[warning] skipped {len(errors)} invalid JSON files", file=sys.stderr)
        for message in errors[:10]:
            print(f"  {message}", file=sys.stderr)
    return jobs


def stage_paths(project_root: Path, tag: str) -> Dict[str, Path]:
    """Return canonical paths under results_stage1 ... results_stage5."""
    stage1 = project_root / "results_stage1"
    stage2 = project_root / "results_stage2"
    stage3 = project_root / "results_stage3"
    stage4 = project_root / "results_stage4"
    stage5 = project_root / "results_stage5"
    return {
        "opt_dir": stage1,
        "opt_json": stage1 / "json" / f"{tag}.opt_q.json",
        "frontier_dir": stage2,
        "frontier_json": stage2 / "json" / f"{tag}.frontier_q.json",
        "vertical_reduction_dir": stage3,
        "vertical_reduction_json": stage3 / "json" / f"{tag}.vertical_qm1.json",
        "vertical_oxidation_dir": stage4,
        "vertical_oxidation_json": stage4 / "json" / f"{tag}.vertical_qp1.json",
        "adiabatic_dir": stage5,
        "adiabatic_reduction_json": stage5 / "reduction" / "json" / f"{tag}.adiabatic_reduction.json",
        "adiabatic_oxidation_json": stage5 / "oxidation" / "json" / f"{tag}.adiabatic_oxidation.json",
    }


def valid_stage1(job: ClusterJob, path: Path, expected_method_signature: str) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        input_xyz_path = Path(str(result["input_xyz_path"])).resolve()
        return (
            Path(str(result["input_metadata_json"])).resolve() == job.metadata_json
            and result.get("input_metadata_sha256") == file_sha256(job.metadata_json)
            and input_xyz_path.is_file()
            and result.get("input_xyz_sha256") == file_sha256(input_xyz_path)
            and Path(str(result["optimized_xyz_path"])).is_file()
            and result.get("method_signature") == expected_method_signature
        )
    except Exception:
        return False


def valid_stage2(
    opt_result: Mapping[str, Any],
    path: Path,
    expected_method_signature: str,
    expected_window: int,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        return (
            result.get("geometry_sha256") == opt_result.get("geometry_sha256")
            and Path(str(result["optimized_xyz_path"])).is_file()
            and "reference_energy_hartree" in result
            and result.get("reference_energy_method_signature") == expected_method_signature
            and int(result.get("frontier", {}).get("window", -1)) == int(expected_window)
        )
    except Exception:
        return False


def valid_vertical(frontier_result: Mapping[str, Any], path: Path, energy_key: str) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    return bool(
        result.get("geometry_sha256") == frontier_result.get("geometry_sha256")
        and result.get("method_signature") == frontier_result.get("reference_energy_method_signature")
        and result.get("reference_energy_reused_from_stage2") is True
        and energy_key in result
    )


def valid_adiabatic(
    frontier_result: Mapping[str, Any],
    path: Path,
    energy_key: str,
    *,
    require_spin_cube: bool = False,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    base_valid = bool(
        result.get("reference_geometry_sha256") == frontier_result.get("geometry_sha256")
        and result.get("final_energy_method_signature")
        == frontier_result.get("reference_energy_method_signature")
        and result.get("reference_energy_reused_from_stage2") is True
        and Path(str(result.get("relaxed_xyz_path", ""))).is_file()
        and energy_key in result
    )
    if not base_valid or not require_spin_cube:
        return base_valid
    cube_info = result.get("spin_density_cube")
    return bool(
        isinstance(cube_info, Mapping)
        and cube_info.get("status") == "written"
        and Path(str(cube_info.get("path", ""))).is_file()
    )


def parse_stages(value: str) -> List[int]:
    if value.strip().lower() == "all":
        return [1, 2, 3, 4, 5]
    stages: List[int] = []
    for token in value.split(","):
        stage = int(token.strip())
        if stage not in {1, 2, 3, 4, 5}:
            raise ValueError(f"Invalid stage: {stage}")
        if stage not in stages:
            stages.append(stage)
    return stages


def limit_ranked(
    records: Sequence[Tuple[ClusterJob, float]],
    descending: bool,
    fraction: float,
    top_n: Optional[int],
) -> List[Tuple[ClusterJob, float]]:
    ranked = sorted(records, key=lambda item: item[1], reverse=descending)
    if top_n is not None:
        count = max(0, min(len(ranked), int(top_n)))
    else:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("Selection fraction must be between 0 and 1.")
        count = int(math.ceil(len(ranked) * fraction)) if fraction > 0 and ranked else 0
    return ranked[:count]


def select_vertical_reduction(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    fraction: float,
    top_n: Optional[int],
    lumo_max: Optional[float],
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        frontier = safe_load(stage_paths(project_root, job.tag)["frontier_json"])
        if not is_success(frontier):
            continue
        try:
            lumo = float(frontier["frontier"]["global"]["lumo"]["energy_eV"])
        except Exception:
            continue
        if lumo_max is None or lumo <= lumo_max:
            records.append((job, lumo))
    # Lower LUMO first.
    return limit_ranked(records, descending=False, fraction=fraction, top_n=top_n)


def select_vertical_oxidation(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    fraction: float,
    top_n: Optional[int],
    homo_min: Optional[float],
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        frontier = safe_load(stage_paths(project_root, job.tag)["frontier_json"])
        if not is_success(frontier):
            continue
        try:
            homo = float(frontier["frontier"]["global"]["homo"]["energy_eV"])
        except Exception:
            continue
        if homo_min is None or homo >= homo_min:
            records.append((job, homo))
    # Higher HOMO first.
    return limit_ranked(records, descending=True, fraction=fraction, top_n=top_n)


def select_adiabatic_reduction(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    fraction: float,
    top_n: Optional[int],
    ea_min: Optional[float],
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        result = safe_load(stage_paths(project_root, job.tag)["vertical_reduction_json"])
        if not is_success(result):
            continue
        try:
            ea = float(result["vertical_ea_eV"])
        except Exception:
            continue
        if ea_min is None or ea >= ea_min:
            records.append((job, ea))
    # Larger vertical EA first.
    return limit_ranked(records, descending=True, fraction=fraction, top_n=top_n)


def select_adiabatic_oxidation(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    fraction: float,
    top_n: Optional[int],
    ip_max: Optional[float],
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        result = safe_load(stage_paths(project_root, job.tag)["vertical_oxidation_json"])
        if not is_success(result):
            continue
        try:
            ip = float(result["vertical_ip_eV"])
        except Exception:
            continue
        if ip_max is None or ip <= ip_max:
            records.append((job, ip))
    # Smaller vertical IP first.
    return limit_ranked(records, descending=False, fraction=fraction, top_n=top_n)


CUDA_COMPAT_DEFAULT = "/usr/local/cuda-12.8/compat"


def build_subprocess_env(cuda_compat: Optional[str] = CUDA_COMPAT_DEFAULT) -> Dict[str, str]:
    """Build the environment inherited by every stage subprocess.

    The CUDA forward-compatibility directory must be visible in the child
    process *before* CuPy/GPU4PySCF is imported.  Merely creating a local
    ``env`` dictionary in the driver has no effect unless it is passed to
    ``subprocess.run(env=...)``.
    """
    env = os.environ.copy()
    if cuda_compat:
        compat_path = Path(cuda_compat).expanduser().resolve()
        if compat_path.is_dir():
            current = env.get("LD_LIBRARY_PATH", "")
            entries = [str(compat_path)]
            if current:
                entries.append(current)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(entries)
        else:
            print(
                f"[warning] CUDA compatibility directory not found: {compat_path}",
                file=sys.stderr,
            )

    env["PYTHONUTF8"] = "1"
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["NUMEXPR_NUM_THREADS"] = "6"
    env["OPENBLAS_NUM_THREADS"] = "6"
    return env


def run_command(
    command: Sequence[str],
    log_path: Path,
    dry_run: bool,
    cuda_compat: Optional[str] = CUDA_COMPAT_DEFAULT,
) -> int:
    printable = " ".join(command)
    print(printable)
    if dry_run:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = build_subprocess_env(cuda_compat)
    with open(log_path, "w", encoding="utf-8") as handle:
        process = subprocess.run(
            list(command),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            env=env,
        )
    return int(process.returncode)


def cap_records(records: Sequence[Any], max_jobs: Optional[int]) -> Sequence[Any]:
    if max_jobs is None:
        return records
    return records[: max(0, int(max_jobs))]


def execute_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    started_at = time.time()
    project_root = Path(args.project_root).resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    metadata_dir = (
        Path(args.metadata_dir) if args.metadata_dir else project_root / "inputs" / "metadata"
    ).resolve()
    metadata_dir.mkdir(parents=True, exist_ok=True)
    jobs = discover_jobs(metadata_dir, args.metadata_glob)
    stages = parse_stages(args.stages)
    python_executable = str(Path(args.python).resolve()) if os.path.sep in args.python else args.python

    expected_opt_settings = dict(OPT_SETTINGS)
    expected_frontier_settings = dict(FRONTIER_SETTINGS)
    if args.solvent_eps is not None:
        expected_opt_settings["solvent_eps"] = float(args.solvent_eps)
        expected_frontier_settings["solvent_eps"] = float(args.solvent_eps)
    expected_opt_signature = settings_signature(expected_opt_settings)
    expected_frontier_signature = settings_signature(expected_frontier_settings)

    summary: Dict[str, Any] = {
        "status": "running",
        "metadata_dir": str(metadata_dir),
        "metadata_glob": args.metadata_glob,
        "project_root": str(project_root),
        "device": args.device,
        "stages": stages,
        "cluster_count": len(jobs),
        "selection": {
            "vertical_reduction_fraction": args.vertical_reduction_fraction,
            "vertical_reduction_top_n": args.vertical_reduction_top_n,
            "vertical_oxidation_fraction": args.vertical_oxidation_fraction,
            "vertical_oxidation_top_n": args.vertical_oxidation_top_n,
            "adiabatic_mode": args.adiabatic_mode,
            "adiabatic_fraction": args.adiabatic_fraction,
            "adiabatic_top_n": args.adiabatic_top_n,
            "adiabatic_ea_min": args.adiabatic_ea_min,
            "adiabatic_ip_max": args.adiabatic_ip_max,
        },
        "stage_stats": {},
        "failures": [],
    }
    summary_path = project_root / "pipeline" / "pipeline_summary.json"

    def record_failure(stage: int, tag: str, returncode: int, log_path: Path) -> None:
        summary["failures"].append(
            {"stage": stage, "tag": tag, "returncode": returncode, "driver_log": str(log_path)}
        )
        atomic_write_json(summary_path, summary)
        if args.stop_on_error:
            raise RuntimeError(f"Stage {stage} failed for {tag}; see {log_path}")

    if 1 in stages:
        selected: List[ClusterJob] = []
        skipped = 0
        for job in jobs:
            paths = stage_paths(project_root, job.tag)
            if not args.force and valid_stage1(job, paths["opt_json"], expected_opt_signature):
                skipped += 1
            else:
                selected.append(job)
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        completed = 0
        for job in selected:
            paths = stage_paths(project_root, job.tag)
            command = [
                python_executable,
                str(STAGE_SCRIPTS[1]),
                str(job.metadata_json),
                "--output-dir",
                str(paths["opt_dir"]),
                "--device",
                args.device,
            ]
            if args.solvent_eps is not None:
                command.extend(["--solvent-eps", str(args.solvent_eps)])
            driver_log = project_root / "pipeline" / "logs" / "01_opt" / f"{job.tag}.log"
            rc = run_command(command, driver_log, args.dry_run)
            if rc != 0:
                record_failure(1, job.tag, rc, driver_log)
            elif not args.dry_run:
                completed += 1
        summary["stage_stats"]["1"] = {
            "selected": len(selected), "completed": completed, "skipped_current": skipped
        }
        atomic_write_json(summary_path, summary)

    if 2 in stages:
        selected = []
        skipped = 0
        blocked = 0
        for job in jobs:
            paths = stage_paths(project_root, job.tag)
            opt_result = safe_load(paths["opt_json"])
            if not is_success(opt_result):
                blocked += 1
                continue
            if not args.force and valid_stage2(
                opt_result,
                paths["frontier_json"],
                expected_frontier_signature,
                args.frontier_window,
            ):
                skipped += 1
            else:
                selected.append(job)
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        completed = 0
        for job in selected:
            paths = stage_paths(project_root, job.tag)
            command = [
                python_executable,
                str(STAGE_SCRIPTS[2]),
                str(paths["opt_json"]),
                "--output-dir",
                str(paths["frontier_dir"]),
                "--device",
                args.device,
                "--window",
                str(args.frontier_window),
            ]
            if args.solvent_eps is not None:
                command.extend(["--solvent-eps", str(args.solvent_eps)])
            driver_log = project_root / "pipeline" / "logs" / "02_frontier" / f"{job.tag}.log"
            rc = run_command(command, driver_log, args.dry_run)
            if rc != 0:
                record_failure(2, job.tag, rc, driver_log)
            elif not args.dry_run:
                completed += 1
        summary["stage_stats"]["2"] = {
            "selected": len(selected), "completed": completed,
            "skipped_current": skipped, "blocked_by_stage1": blocked,
        }
        atomic_write_json(summary_path, summary)

    if 3 in stages:
        ranked = select_vertical_reduction(
            jobs,
            project_root,
            fraction=args.vertical_reduction_fraction,
            top_n=args.vertical_reduction_top_n,
            lumo_max=args.lumo_max,
        )
        selected: List[Tuple[ClusterJob, float]] = []
        skipped = 0
        for job, score in ranked:
            paths = stage_paths(project_root, job.tag)
            frontier = safe_load(paths["frontier_json"])
            if frontier is None:
                continue
            if not args.force and valid_vertical(
                frontier, paths["vertical_reduction_json"], "vertical_ea_eV"
            ):
                skipped += 1
            else:
                selected.append((job, score))
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        completed = 0
        for job, _ in selected:
            paths = stage_paths(project_root, job.tag)
            command = [
                python_executable,
                str(STAGE_SCRIPTS[3]),
                str(paths["frontier_json"]),
                "--output-dir",
                str(paths["vertical_reduction_dir"]),
                "--device",
                args.device,
            ]
            driver_log = project_root / "pipeline" / "logs" / "03_vertical_reduction" / f"{job.tag}.log"
            rc = run_command(command, driver_log, args.dry_run)
            if rc != 0:
                record_failure(3, job.tag, rc, driver_log)
            elif not args.dry_run:
                completed += 1
        summary["stage_stats"]["3"] = {
            "eligible": len(ranked), "selected": len(selected), "completed": completed,
            "skipped_current": skipped,
            "ranking": "lowest_global_LUMO_first",
        }
        atomic_write_json(summary_path, summary)

    if 4 in stages:
        ranked = select_vertical_oxidation(
            jobs,
            project_root,
            fraction=args.vertical_oxidation_fraction,
            top_n=args.vertical_oxidation_top_n,
            homo_min=args.homo_min,
        )
        selected = []
        skipped = 0
        for job, score in ranked:
            paths = stage_paths(project_root, job.tag)
            frontier = safe_load(paths["frontier_json"])
            if frontier is None:
                continue
            if not args.force and valid_vertical(
                frontier, paths["vertical_oxidation_json"], "vertical_ip_eV"
            ):
                skipped += 1
            else:
                selected.append((job, score))
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        completed = 0
        for job, _ in selected:
            paths = stage_paths(project_root, job.tag)
            command = [
                python_executable,
                str(STAGE_SCRIPTS[4]),
                str(paths["frontier_json"]),
                "--output-dir",
                str(paths["vertical_oxidation_dir"]),
                "--device",
                args.device,
            ]
            driver_log = project_root / "pipeline" / "logs" / "04_vertical_oxidation" / f"{job.tag}.log"
            rc = run_command(command, driver_log, args.dry_run)
            if rc != 0:
                record_failure(4, job.tag, rc, driver_log)
            elif not args.dry_run:
                completed += 1
        summary["stage_stats"]["4"] = {
            "eligible": len(ranked), "selected": len(selected), "completed": completed,
            "skipped_current": skipped,
            "ranking": "highest_global_HOMO_first",
        }
        atomic_write_json(summary_path, summary)

    if 5 in stages and args.adiabatic_mode != "none":
        modes = [args.adiabatic_mode] if args.adiabatic_mode in {"reduction", "oxidation"} else ["reduction", "oxidation"]
        for mode in modes:
            if mode == "reduction":
                ranked = select_adiabatic_reduction(
                    jobs, project_root, args.adiabatic_fraction, args.adiabatic_top_n, args.adiabatic_ea_min
                )
                output_key = "adiabatic_reduction_json"
                energy_key = "adiabatic_ea_eV"
                ranking_name = "largest_vertical_EA_first"
            else:
                ranked = select_adiabatic_oxidation(
                    jobs, project_root, args.adiabatic_fraction, args.adiabatic_top_n, args.adiabatic_ip_max
                )
                output_key = "adiabatic_oxidation_json"
                energy_key = "adiabatic_ip_eV"
                ranking_name = "smallest_vertical_IP_first"

            selected = []
            skipped = 0
            for job, score in ranked:
                paths = stage_paths(project_root, job.tag)
                frontier = safe_load(paths["frontier_json"])
                if frontier is None:
                    continue
                if not args.force and valid_adiabatic(
                    frontier,
                    paths[output_key],
                    energy_key,
                    require_spin_cube=args.write_stage5_spin_cube,
                ):
                    skipped += 1
                else:
                    selected.append((job, score))
            selected = list(cap_records(selected, args.max_jobs_per_stage))
            completed = 0
            for job, _ in selected:
                paths = stage_paths(project_root, job.tag)
                command = [
                    python_executable,
                    str(STAGE_SCRIPTS[5]),
                    str(paths["frontier_json"]),
                    "--output-dir",
                    str(paths["adiabatic_dir"]),
                    "--mode",
                    mode,
                    "--device",
                    args.device,
                    "--opt-level",
                    args.adiabatic_opt_level,
                ]
                if args.write_stage5_spin_cube:
                    command.extend([
                        "--write-spin-cube",
                        "--cube-resolution-bohr",
                        str(args.cube_resolution_bohr),
                        "--cube-margin-bohr",
                        str(args.cube_margin_bohr),
                    ])
                driver_log = project_root / "pipeline" / "logs" / "05_adiabatic" / f"{job.tag}.{mode}.log"
                rc = run_command(command, driver_log, args.dry_run)
                if rc != 0:
                    record_failure(5, job.tag, rc, driver_log)
                elif not args.dry_run:
                    completed += 1
            summary["stage_stats"][f"5_{mode}"] = {
                "eligible": len(ranked), "selected": len(selected), "completed": completed,
                "skipped_current": skipped, "ranking": ranking_name,
            }
            atomic_write_json(summary_path, summary)

    summary["status"] = "dry_run" if args.dry_run else (
        "completed_with_failures" if summary["failures"] else "completed"
    )
    summary["wall_time_sec"] = time.time() - started_at
    atomic_write_json(summary_path, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resume-aware six-script driver for large GPU4PySCF cluster screening."
    )
    parser.add_argument(
        "--metadata-dir",
        default=None,
        help="Input metadata directory; default: <project-root>/inputs/metadata",
    )
    parser.add_argument(
        "--metadata-glob",
        default="**/*.json",
        help="Recursive glob relative to metadata-dir; default: **/*.json",
    )
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="Project root containing inputs/ and results_stage1 ... results_stage5",
    )
    parser.add_argument("--stages", default="all", help="all or comma list such as 1,2,3")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--solvent-eps", type=float, default=None)
    parser.add_argument("--frontier-window", type=int, default=3)

    parser.add_argument("--vertical-reduction-fraction", type=float, default=1.0)
    parser.add_argument("--vertical-reduction-top-n", type=int, default=None)
    parser.add_argument("--lumo-max", type=float, default=None, help="Optional LUMO eV cutoff")
    parser.add_argument("--vertical-oxidation-fraction", type=float, default=1.0)
    parser.add_argument("--vertical-oxidation-top-n", type=int, default=None)
    parser.add_argument("--homo-min", type=float, default=None, help="Optional HOMO eV cutoff")

    parser.add_argument(
        "--adiabatic-mode",
        choices=["reduction", "oxidation", "both", "none"],
        default="reduction",
    )
    parser.add_argument("--adiabatic-fraction", type=float, default=0.05)
    parser.add_argument("--adiabatic-top-n", type=int, default=None)
    parser.add_argument("--adiabatic-ea-min", type=float, default=None)
    parser.add_argument("--adiabatic-ip-max", type=float, default=None)
    parser.add_argument("--adiabatic-opt-level", choices=["low", "high"], default="low")
    parser.add_argument(
        "--write-stage5-spin-cube",
        action="store_true",
        help="Generate rho_alpha-rho_beta cube from each final stage-5 open-shell SPE",
    )
    parser.add_argument("--cube-resolution-bohr", type=float, default=0.25)
    parser.add_argument("--cube-margin-bohr", type=float, default=5.0)

    parser.add_argument("--force", action="store_true", help="Recalculate even current successful outputs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--max-jobs-per-stage",
        type=int,
        default=None,
        help="Useful for a small pilot run before full production",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = execute_pipeline(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
