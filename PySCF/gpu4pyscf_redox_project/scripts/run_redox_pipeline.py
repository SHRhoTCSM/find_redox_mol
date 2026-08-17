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
Stage 5: by default, current frontier outputs are ranked per safe redox
         direction (lowest LUMO for reduction, highest HOMO for oxidation),
         and the top 5% of each eligible direction is relaxed.

All fractions, top-N limits, and energy cutoffs are configurable from the CLI.
"""

from __future__ import annotations

import argparse
import csv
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
    geometry_sha256,
    is_extremizing_direction,
    load_json,
    normalize_metadata,
    read_xyz,
    resolved_method_settings,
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
CUDA_COMPAT_DEFAULT = "/usr/local/cuda-12.8/compat"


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


def valid_stage1(
    job: ClusterJob,
    path: Path,
    expected_method_signature: str,
    expected_software_versions: Mapping[str, Any],
    expected_device: str,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        input_xyz_path = Path(str(result["input_xyz_path"])).resolve()
        optimized_xyz_path = Path(str(result["optimized_xyz_path"]))
        elements, coordinates = read_xyz(optimized_xyz_path)
        return (
            Path(str(result["input_metadata_json"])).resolve() == job.metadata_json
            and result.get("input_metadata_sha256") == file_sha256(job.metadata_json)
            and input_xyz_path.is_file()
            and result.get("input_xyz_sha256") == file_sha256(input_xyz_path)
            and optimized_xyz_path.is_file()
            and geometry_sha256(elements, coordinates) == result.get("geometry_sha256")
            and result.get("method_signature") == expected_method_signature
            and settings_signature(result.get("method", {})) == expected_method_signature
            and valid_software_provenance(result.get("software_versions"))
            and result.get("software_versions") == expected_software_versions
            and result.get("device") == expected_device
            and result.get("geometry_optimization", {}).get("converged") is True
        )
    except Exception:
        return False


def valid_stage2(
    opt_result: Mapping[str, Any],
    path: Path,
    expected_method_signature: str,
    expected_window: int,
    expected_software_versions: Mapping[str, Any],
    expected_device: str,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        optimized_xyz_path = Path(str(result["optimized_xyz_path"]))
        elements, coordinates = read_xyz(optimized_xyz_path)
        return (
            result.get("geometry_sha256") == opt_result.get("geometry_sha256")
            and optimized_xyz_path.is_file()
            and geometry_sha256(elements, coordinates) == result.get("geometry_sha256")
            and result.get("reference_state") == opt_result.get("reference_state")
            and result.get("states") == opt_result.get("states")
            and Path(str(result.get("input_opt_json", ""))).resolve()
            == Path(str(opt_result.get("output_json_path", ""))).resolve()
            and "reference_energy_hartree" in result
            and result.get("reference_energy_method_signature") == expected_method_signature
            and settings_signature(result.get("reference_energy_method", {}))
            == expected_method_signature
            and valid_software_provenance(result.get("software_versions"))
            and result.get("software_versions") == opt_result.get("software_versions")
            and result.get("software_versions") == expected_software_versions
            and result.get("device") == opt_result.get("device")
            and result.get("device") == expected_device
            and int(result.get("frontier", {}).get("window", -1)) == int(expected_window)
        )
    except Exception:
        return False


def valid_vertical(
    frontier_result: Mapping[str, Any],
    path: Path,
    energy_key: str,
    expected_software_versions: Mapping[str, Any],
    expected_device: str,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        elements, coordinates = read_xyz(str(result["optimized_xyz_path"]))
        expected_signature = frontier_result.get("reference_energy_method_signature")
        state_key = (
            "reduction_q_minus_1" if energy_key == "vertical_ea_eV"
            else "oxidation_q_plus_1"
        )
        return bool(
            result.get("geometry_sha256") == frontier_result.get("geometry_sha256")
            and geometry_sha256(elements, coordinates) == result.get("geometry_sha256")
            and result.get("reference_state") == frontier_result.get("reference_state")
            and result.get("target_state") == frontier_result.get("states", {}).get(state_key)
            and result.get("reference_energy_hartree")
            == frontier_result.get("reference_energy_hartree")
            and result.get("method_signature") == expected_signature
            and settings_signature(result.get("method", {})) == expected_signature
            and result.get("solvent_model")
            == frontier_result.get("reference_energy_method", {}).get("solvent_model")
            and valid_software_provenance(result.get("software_versions"))
            and result.get("software_versions") == frontier_result.get("software_versions")
            and result.get("software_versions") == expected_software_versions
            and result.get("device") == frontier_result.get("device")
            and result.get("device") == expected_device
            and result.get("reference_energy_reused_from_stage2") is True
            and energy_key in result
        )
    except Exception:
        return False


def valid_adiabatic(
    frontier_result: Mapping[str, Any],
    path: Path,
    energy_key: str,
    expected_optimization_signature: str,
    expected_mode: str,
    expected_software_versions: Mapping[str, Any],
    expected_device: str,
) -> bool:
    result = safe_load(path)
    if not is_success(result):
        return False
    try:
        relaxed_path = Path(str(result["relaxed_xyz_path"]))
        elements, coordinates = read_xyz(relaxed_path)
        expected_final_signature = frontier_result.get("reference_energy_method_signature")
        state_key = (
            "reduction_q_minus_1" if expected_mode == "reduction"
            else "oxidation_q_plus_1"
        )
        return bool(
            result.get("mode") == expected_mode
            and result.get("initial_geometry_source") == "stage1_optimized"
            and result.get("reference_geometry_sha256") == frontier_result.get("geometry_sha256")
            and result.get("reference_state") == frontier_result.get("reference_state")
            and result.get("target_state") == frontier_result.get("states", {}).get(state_key)
            and result.get("reference_energy_hartree")
            == frontier_result.get("reference_energy_hartree")
            and result.get("final_energy_method_signature") == expected_final_signature
            and settings_signature(result.get("final_energy_method", {}))
            == expected_final_signature
            and result.get("geometry_optimization_method_signature")
            == expected_optimization_signature
            and settings_signature(result.get("geometry_optimization_method", {}))
            == expected_optimization_signature
            and result.get("solvent_model")
            == frontier_result.get("reference_energy_method", {}).get("solvent_model")
            and valid_software_provenance(result.get("software_versions"))
            and result.get("software_versions") == frontier_result.get("software_versions")
            and result.get("software_versions") == expected_software_versions
            and result.get("device") == frontier_result.get("device")
            and result.get("device") == expected_device
            and result.get("reference_energy_reused_from_stage2") is True
            and relaxed_path.is_file()
            and geometry_sha256(elements, coordinates)
            == result.get("relaxed_geometry_sha256")
            and result.get("geometry_optimization", {}).get("converged") is True
            and energy_key in result
        )
    except Exception:
        return False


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


def _reference_charge(frontier: Mapping[str, Any]) -> Optional[int]:
    try:
        return int(frontier["reference_state"]["charge"])
    except Exception:
        return None


def _direction_allowed(
    reference_charge: Optional[int], mode: str, allow_extreme: bool, force_safe: bool
) -> bool:
    """Whether ``mode`` should run for a job of this reference charge.

    ``force_safe`` (adiabatic-mode 'safe') never runs the extremizing direction.
    Otherwise the extremizing direction runs only when ``allow_extreme`` is set.
    Unknown charge is treated as safe so a malformed record is not silently
    dropped by this gate (other validation still applies downstream).
    """
    if reference_charge is None:
        return True
    if not is_extremizing_direction(reference_charge, mode):
        return True
    if force_safe:
        return False
    return allow_extreme


def select_vertical_reduction(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    fraction: float,
    top_n: Optional[int],
    lumo_max: Optional[float],
    allow_extreme_charge: bool = False,
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        frontier = safe_load(stage_paths(project_root, job.tag)["frontier_json"])
        if not is_success(frontier):
            continue
        if not _direction_allowed(
            _reference_charge(frontier), "reduction", allow_extreme_charge, force_safe=False
        ):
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
    allow_extreme_charge: bool = False,
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        frontier = safe_load(stage_paths(project_root, job.tag)["frontier_json"])
        if not is_success(frontier):
            continue
        if not _direction_allowed(
            _reference_charge(frontier), "oxidation", allow_extreme_charge, force_safe=False
        ):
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
    allow_extreme_charge: bool = False,
    force_safe: bool = False,
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        result = safe_load(stage_paths(project_root, job.tag)["vertical_reduction_json"])
        if not is_success(result):
            continue
        if not _direction_allowed(
            _reference_charge(result), "reduction", allow_extreme_charge, force_safe
        ):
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
    allow_extreme_charge: bool = False,
    force_safe: bool = False,
) -> List[Tuple[ClusterJob, float]]:
    records: List[Tuple[ClusterJob, float]] = []
    for job in jobs:
        result = safe_load(stage_paths(project_root, job.tag)["vertical_oxidation_json"])
        if not is_success(result):
            continue
        if not _direction_allowed(
            _reference_charge(result), "oxidation", allow_extreme_charge, force_safe
        ):
            continue
        try:
            ip = float(result["vertical_ip_eV"])
        except Exception:
            continue
        if ip_max is None or ip <= ip_max:
            records.append((job, ip))
    # Smaller vertical IP first.
    return limit_ranked(records, descending=False, fraction=fraction, top_n=top_n)

def select_adiabatic_from_frontier(
    jobs: Sequence[ClusterJob],
    project_root: Path,
    mode: str,
    fraction: float,
    top_n: Optional[int],
    lumo_max: Optional[float],
    homo_min: Optional[float],
    allow_extreme_charge: bool = False,
    force_safe: bool = False,
) -> List[Tuple[ClusterJob, float]]:
    """Stage 3/4 없이 stage 2 성공만으로 stage 5 후보를 고른다."""
    records: List[Tuple[ClusterJob, float]] = []
    state_key = "reduction_q_minus_1" if mode == "reduction" else "oxidation_q_plus_1"
    for job in jobs:
        frontier = safe_load(stage_paths(project_root, job.tag)["frontier_json"])
        if not is_success(frontier):
            continue
        if not _direction_allowed(
            _reference_charge(frontier), mode, allow_extreme_charge, force_safe
        ):
            continue
        try:
            orbital = "lumo" if mode == "reduction" else "homo"
            score = float(frontier["frontier"]["global"][orbital]["energy_eV"])
            # stage 5가 요구하는 키를 미리 확인해 런타임 실패를 줄인다.
            frontier["states"][state_key]["charge"]
            frontier["reference_state"]["charge"]
        except Exception:
            continue
        if mode == "reduction":
            if lumo_max is not None and score > lumo_max:
                continue
        else:
            if homo_min is not None and score < homo_min:
                continue
        records.append((job, score))
    # reduction: 낮은 LUMO 우선 / oxidation: 높은 HOMO 우선
    return limit_ranked(
        records, descending=(mode == "oxidation"), fraction=fraction, top_n=top_n
    )

def describe_job(stage: int, index: int, total: int, job: ClusterJob) -> str:
    xyz_display = job.xyz_path if job.xyz_path is not None else "?"
    return (
        f"[stage {stage}] ({index}/{total}) tag={job.tag}\n"
        f"  metadata: {job.metadata_json}\n"
        f"  xyz     : {xyz_display}"
    )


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


def cap_records(records: Sequence[Any], max_jobs: Optional[int]) -> Sequence[Any]:
    if max_jobs is None:
        return records
    max_jobs = int(max_jobs)
    if max_jobs <= 0:
        return records
    return records[:max_jobs]


def xc_basis_command_args(args: argparse.Namespace) -> List[str]:
    """--xc/--basis 오버라이드를 각 stage 스크립트에 전달할 CLI 인자로 변환한다.

    이 두 옵션은 xc/basis가 다른 계산조건(예: B3LYP/6-311++G(d,p))을 별도
    디렉토리 트리(PySCF_B3LYP_6-311Gdp/)로 복제하지 않고 같은 코드베이스에서
    돌리기 위한 것이다.
    """
    extra: List[str] = []
    if args.xc is not None:
        extra.extend(["--xc", str(args.xc)])
    if args.basis is not None:
        extra.extend(["--basis", str(args.basis)])
    return extra


def solvent_model_command_args(args: argparse.Namespace) -> List[str]:
    """--solvent-model/--pcm-* 옵션을 각 stage 스크립트에 전달할 CLI 인자로 변환한다."""
    extra: List[str] = ["--solvent-model", args.solvent_model]
    if args.solvent_model == "pcm":
        if args.pcm_method is not None:
            extra.extend(["--pcm-method", str(args.pcm_method)])
        if args.pcm_eps is not None:
            extra.extend(["--pcm-eps", str(args.pcm_eps)])
        if args.pcm_lebedev_order is not None:
            extra.extend(["--pcm-lebedev-order", str(args.pcm_lebedev_order)])
    return extra


def execute_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    started_at = time.time()
    if args.input_csv:
        input_csv = Path(args.input_csv).resolve()
        project_root = (
            Path(args.project_root).resolve() if args.project_root else input_csv.parent
        )
        project_root.mkdir(parents=True, exist_ok=True)
        jobs = discover_jobs_from_csv(input_csv)
        metadata_dir = input_csv.parent
    else:
        project_root = Path(args.project_root or PROJECT_ROOT).resolve()
        project_root.mkdir(parents=True, exist_ok=True)
        metadata_dir = (
            Path(args.metadata_dir) if args.metadata_dir else project_root / "inputs" / "metadata"
        ).resolve()
        metadata_dir.mkdir(parents=True, exist_ok=True)
        jobs = discover_jobs(metadata_dir, args.metadata_glob)
    stages = parse_stages(args.stages)
    python_executable = str(Path(args.python).resolve()) if os.path.sep in args.python else args.python
    expected_software_versions = probe_child_software_versions(python_executable)
    total_jobs = len(jobs)
    print(f"Loaded {total_jobs} cluster job(s).")
    if args.input_csv:
        print(f"  input csv   : {input_csv}")
    print(f"  metadata dir: {metadata_dir}")
    print(f"  project root: {project_root}")
    print(f"  stage python : {python_executable}")
    print(f"  software     : {json.dumps(expected_software_versions, sort_keys=True)}")

    expected_opt_settings = dict(OPT_SETTINGS)
    expected_frontier_settings = dict(FRONTIER_SETTINGS)
    if args.solvent_eps is not None:
        expected_opt_settings["solvent_eps"] = float(args.solvent_eps)
        expected_frontier_settings["solvent_eps"] = float(args.solvent_eps)
    if args.xc is not None:
        expected_opt_settings["xc"] = str(args.xc)
        expected_frontier_settings["xc"] = str(args.xc)
    if args.basis is not None:
        expected_opt_settings["basis"] = str(args.basis)
        expected_frontier_settings["basis"] = str(args.basis)
    expected_opt_settings = resolved_method_settings(
        expected_opt_settings,
        solvent_model=args.solvent_model,
        solvent_eps=args.solvent_eps,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
    )
    expected_frontier_settings = resolved_method_settings(
        expected_frontier_settings,
        solvent_model=args.solvent_model,
        solvent_eps=args.solvent_eps,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
    )
    expected_opt_signature = settings_signature(expected_opt_settings)
    expected_frontier_signature = settings_signature(expected_frontier_settings)
    if args.adiabatic_opt_level == "low":
        expected_adiabatic_opt_settings = dict(expected_opt_settings)
    else:
        expected_adiabatic_opt_settings = dict(expected_frontier_settings)
        expected_adiabatic_opt_settings["max_geometry_steps"] = 200
    expected_adiabatic_opt_signature = settings_signature(expected_adiabatic_opt_settings)

    summary: Dict[str, Any] = {
        "status": "running",
        "input_csv": str(input_csv) if args.input_csv else None,
        "metadata_dir": str(metadata_dir),
        "metadata_glob": args.metadata_glob,
        "project_root": str(project_root),
        "device": args.device,
        "stage_python": python_executable,
        "software_versions": expected_software_versions,
        "stages": stages,
        "cluster_count": len(jobs),
        "effective_methods": {
            "geometry": expected_opt_settings,
            "final_energy": expected_frontier_settings,
            "adiabatic_geometry": expected_adiabatic_opt_settings,
        },
        "resolved_options": vars(args),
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
            if not args.force and valid_stage1(
                job,
                paths["opt_json"],
                expected_opt_signature,
                expected_software_versions,
                args.device,
            ):
                skipped += 1
            else:
                selected.append(job)
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        total_selected = len(selected)
        completed = 0
        for idx, job in enumerate(selected, start=1):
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
            command.extend(solvent_model_command_args(args))
            command.extend(xc_basis_command_args(args))
            if args.no_trajectory:
                command.append("--no-trajectory")
            driver_log = project_root / "pipeline" / "logs" / "01_opt" / f"{job.tag}.log"
            rc = run_command(
                command, driver_log, args.dry_run,
                progress_message=describe_job(1, idx, total_selected, job),
            )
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
        invalid_successful_stage1: List[str] = []
        for job in jobs:
            paths = stage_paths(project_root, job.tag)
            opt_result = safe_load(paths["opt_json"])
            if not is_success(opt_result) or not valid_stage1(
                job,
                paths["opt_json"],
                expected_opt_signature,
                expected_software_versions,
                args.device,
            ):
                if is_success(opt_result):
                    invalid_successful_stage1.append(job.tag)
                blocked += 1
                continue
            if not args.force and valid_stage2(
                opt_result,
                paths["frontier_json"],
                expected_frontier_signature,
                args.frontier_window,
                expected_software_versions,
                args.device,
            ):
                skipped += 1
            else:
                selected.append(job)
        if invalid_successful_stage1 and 1 not in stages and not args.dry_run:
            summary["status"] = "failed"
            summary["blocked_invalid_upstream"] = [
                {"tag": tag, "required_stage": 1, "requested_stage": 2}
                for tag in invalid_successful_stage1
            ]
            atomic_write_json(summary_path, summary)
            raise RuntimeError(
                "Stage 2 cannot reuse successful but non-current stage-1 results "
                f"for {len(invalid_successful_stage1)} job(s). Include --stages 1,2 "
                "with the requested method/software/device."
            )
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        total_selected = len(selected)
        completed = 0
        for idx, job in enumerate(selected, start=1):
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
            command.extend(solvent_model_command_args(args))
            command.extend(xc_basis_command_args(args))
            driver_log = project_root / "pipeline" / "logs" / "02_frontier" / f"{job.tag}.log"
            rc = run_command(
                command, driver_log, args.dry_run,
                progress_message=describe_job(2, idx, total_selected, job),
            )
            if rc != 0:
                record_failure(2, job.tag, rc, driver_log)
            elif not args.dry_run:
                completed += 1
        summary["stage_stats"]["2"] = {
            "selected": len(selected), "completed": completed,
            "skipped_current": skipped, "blocked_by_stage1": blocked,
        }
        atomic_write_json(summary_path, summary)

    # Every downstream calculation must belong to the current input -> stage 1
    # -> stage 2 chain.  This prevents a failed/new stage 1 run from silently
    # feeding an older successful stage 2 JSON into stages 3-5.
    current_jobs: List[ClusterJob] = []
    invalid_successful_upstream: List[Dict[str, Any]] = []
    for job in jobs:
        paths = stage_paths(project_root, job.tag)
        opt_result = safe_load(paths["opt_json"])
        if not valid_stage1(
            job,
            paths["opt_json"],
            expected_opt_signature,
            expected_software_versions,
            args.device,
        ):
            if is_success(opt_result):
                invalid_successful_upstream.append(
                    {"tag": job.tag, "invalid_stage": 1}
                )
            continue
        if opt_result is None:
            continue
        frontier_result = safe_load(paths["frontier_json"])
        if valid_stage2(
            opt_result,
            paths["frontier_json"],
            expected_frontier_signature,
            args.frontier_window,
            expected_software_versions,
            args.device,
        ):
            current_jobs.append(job)
        elif is_success(frontier_result):
            invalid_successful_upstream.append(
                {"tag": job.tag, "invalid_stage": 2}
            )
    requested_downstream = sorted(set(stages).intersection({3, 4, 5}))
    if requested_downstream and invalid_successful_upstream and not args.dry_run:
        summary["status"] = "failed"
        summary["blocked_invalid_upstream"] = invalid_successful_upstream
        atomic_write_json(summary_path, summary)
        raise RuntimeError(
            "Downstream stages cannot reuse successful but non-current upstream "
            f"results for {len(invalid_successful_upstream)} job(s). Include stages "
            "1 and 2 with the requested method/software/device."
        )
    summary["current_frontier_count"] = len(current_jobs)
    atomic_write_json(summary_path, summary)

    if 3 in stages:
        ranked = select_vertical_reduction(
            current_jobs,
            project_root,
            fraction=args.vertical_reduction_fraction,
            top_n=args.vertical_reduction_top_n,
            lumo_max=args.lumo_max,
            allow_extreme_charge=args.allow_extreme_charge,
        )
        selected: List[Tuple[ClusterJob, float]] = []
        skipped = 0
        for job, score in ranked:
            paths = stage_paths(project_root, job.tag)
            frontier = safe_load(paths["frontier_json"])
            if frontier is None:
                continue
            if not args.force and valid_vertical(
                frontier,
                paths["vertical_reduction_json"],
                "vertical_ea_eV",
                expected_software_versions,
                args.device,
            ):
                skipped += 1
            else:
                selected.append((job, score))
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        total_selected = len(selected)
        completed = 0
        for idx, (job, _) in enumerate(selected, start=1):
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
            command.extend(solvent_model_command_args(args))
            if args.allow_extreme_charge:
                command.append("--allow-extreme-charge")
            driver_log = project_root / "pipeline" / "logs" / "03_vertical_reduction" / f"{job.tag}.log"
            rc = run_command(
                command, driver_log, args.dry_run,
                progress_message=describe_job(3, idx, total_selected, job),
            )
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
            current_jobs,
            project_root,
            fraction=args.vertical_oxidation_fraction,
            top_n=args.vertical_oxidation_top_n,
            homo_min=args.homo_min,
            allow_extreme_charge=args.allow_extreme_charge,
        )
        selected = []
        skipped = 0
        for job, score in ranked:
            paths = stage_paths(project_root, job.tag)
            frontier = safe_load(paths["frontier_json"])
            if frontier is None:
                continue
            if not args.force and valid_vertical(
                frontier,
                paths["vertical_oxidation_json"],
                "vertical_ip_eV",
                expected_software_versions,
                args.device,
            ):
                skipped += 1
            else:
                selected.append((job, score))
        selected = list(cap_records(selected, args.max_jobs_per_stage))
        total_selected = len(selected)
        completed = 0
        for idx, (job, _) in enumerate(selected, start=1):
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
            command.extend(solvent_model_command_args(args))
            if args.allow_extreme_charge:
                command.append("--allow-extreme-charge")
            driver_log = project_root / "pipeline" / "logs" / "04_vertical_oxidation" / f"{job.tag}.log"
            rc = run_command(
                command, driver_log, args.dry_run,
                progress_message=describe_job(4, idx, total_selected, job),
            )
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
        # "safe" (default) and "both" both consider each direction; "safe"
        # additionally refuses the charge-extremizing direction per job
        # (force_safe), so Q>0 gets reduction, Q<0 gets oxidation, Q==0 gets both.
        force_safe = args.adiabatic_mode == "safe"
        if args.adiabatic_mode in {"reduction", "oxidation"}:
            modes = [args.adiabatic_mode]
        else:  # "both" or "safe"
            modes = ["reduction", "oxidation"]
        for mode in modes:
            if args.adiabatic_source == "frontier":
                ranked = select_adiabatic_from_frontier(
                    current_jobs, project_root, mode,
                    args.adiabatic_fraction, args.adiabatic_top_n,
                    args.lumo_max, args.homo_min,
                    allow_extreme_charge=args.allow_extreme_charge,
                    force_safe=force_safe,
                )
                ranking_name = (
                    "lowest_global_LUMO_first" if mode == "reduction"
                    else "highest_global_HOMO_first"
                )
                output_key = f"adiabatic_{mode}_json"
                energy_key = "adiabatic_ea_eV" if mode == "reduction" else "adiabatic_ip_eV"

            elif mode == "reduction":
                ranked = select_adiabatic_reduction(
                    current_jobs, project_root, args.adiabatic_fraction, args.adiabatic_top_n, args.adiabatic_ea_min,
                    allow_extreme_charge=args.allow_extreme_charge,
                    force_safe=force_safe,
                )
                output_key = "adiabatic_reduction_json"
                energy_key = "adiabatic_ea_eV"
                ranking_name = "largest_vertical_EA_first"
            else:
                ranked = select_adiabatic_oxidation(
                    current_jobs, project_root, args.adiabatic_fraction, args.adiabatic_top_n, args.adiabatic_ip_max,
                    allow_extreme_charge=args.allow_extreme_charge,
                    force_safe=force_safe,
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
                    expected_adiabatic_opt_signature,
                    mode,
                    expected_software_versions,
                    args.device,
                ):
                    skipped += 1
                else:
                    selected.append((job, score))
            selected = list(cap_records(selected, args.max_jobs_per_stage))
            total_selected = len(selected)
            completed = 0
            for idx, (job, _) in enumerate(selected, start=1):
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
                command.extend(solvent_model_command_args(args))
                if args.adiabatic_opt_level == "low":
                    # stage 5 ignores --xc/--basis when --opt-level high (it inherits
                    # stage 2's method there), so only pass them through for "low".
                    command.extend(xc_basis_command_args(args))
                if args.allow_extreme_charge:
                    command.append("--allow-extreme-charge")
                if args.no_trajectory:
                    command.append("--no-trajectory")
                driver_log = project_root / "pipeline" / "logs" / "05_adiabatic" / f"{job.tag}.{mode}.log"
                rc = run_command(
                    command, driver_log, args.dry_run,
                    progress_message=describe_job(5, idx, total_selected, job),
                )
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
        description="Resume-aware five-stage driver for large GPU4PySCF cluster screening."
    )
    parser.add_argument(
        "--input-csv",
        default=None,
        help=(
            "CSV file with 'metadata_file,cluster_file' columns listing the clusters to "
            "process. When given, jobs are read from this list instead of scanning "
            "--metadata-dir, and --project-root defaults to the CSV's directory so that "
            "results_stage1 ... results_stage5 are written next to it."
        ),
    )
    parser.add_argument(
        "--metadata-dir",
        default=None,
        help="Input metadata directory; default: <project-root>/inputs/metadata. Ignored if --input-csv is given.",
    )
    parser.add_argument(
        "--metadata-glob",
        default="**/*.json",
        help="Recursive glob relative to metadata-dir; default: **/*.json",
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help=(
            "Project root containing inputs/ and results_stage1 ... results_stage5; "
            "default: the --input-csv directory when given, otherwise the repository default."
        ),
    )
    parser.add_argument("--stages", default="all", help="all or comma list such as 1,2,3")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--solvent-eps", type=float, default=None)
    parser.add_argument("--frontier-window", type=int, default=3)
    parser.add_argument(
        "--xc",
        default=None,
        help=(
            "Exchange-correlation functional override passed through to stage 1/2 "
            "(and stage 5 when --adiabatic-opt-level low). Use this instead of a "
            "separate duplicated project tree (e.g. PySCF_B3LYP_6-311Gdp/) to run a "
            "different xc/basis condition; default: OPT_SETTINGS/FRONTIER_SETTINGS in "
            "redox_common.py."
        ),
    )
    parser.add_argument(
        "--basis",
        default=None,
        help=(
            "Basis set override passed through to stage 1/2 (and stage 5 when "
            "--adiabatic-opt-level low); default: OPT_SETTINGS/FRONTIER_SETTINGS in "
            "redox_common.py."
        ),
    )
    parser.add_argument(
        "--solvent-model",
        choices=["smd", "pcm"],
        default="smd",
        help=(
            "Solvent model passed through to every stage that builds an mf object: "
            "'smd' (default, custom EC descriptors) or 'pcm' (IEF-PCM)."
        ),
    )
    parser.add_argument(
        "--pcm-method",
        default=None,
        help="PCM variant when --solvent-model pcm is used (default: IEF-PCM).",
    )
    parser.add_argument(
        "--pcm-eps",
        type=float,
        default=None,
        help="Dielectric constant for PCM (default: 20.0).",
    )
    parser.add_argument(
        "--pcm-lebedev-order",
        type=int,
        default=None,
        help="Lebedev grid order for PCM cavity discretization (default: 29).",
    )
    parser.add_argument(
        "--no-trajectory",
        action="store_true",
        help="Disable saving geometry optimization trajectory XYZ files in stage 1 and stage 5.",
    )

    parser.add_argument("--vertical-reduction-fraction", type=float, default=1.0)
    parser.add_argument("--vertical-reduction-top-n", type=int, default=None)
    parser.add_argument("--lumo-max", type=float, default=None, help="Optional LUMO eV cutoff")
    parser.add_argument("--vertical-oxidation-fraction", type=float, default=1.0)
    parser.add_argument("--vertical-oxidation-top-n", type=int, default=None)
    parser.add_argument("--homo-min", type=float, default=None, help="Optional HOMO eV cutoff")

    parser.add_argument(
        "--adiabatic-mode",
        choices=["safe", "reduction", "oxidation", "both", "none"],
        default="safe",
        help=(
            "safe (default): run only the non-extremizing direction per cluster "
            "(Q>0 -> reduction, Q<0 -> oxidation, Q==0 -> both). "
            "reduction/oxidation: force that direction. both: run both directions. "
            "none: skip stage 5. The extremizing direction still requires "
            "--allow-extreme-charge except under 'safe', which never runs it."
        ),
    )
    parser.add_argument("--adiabatic-fraction", type=float, default=0.05)
    parser.add_argument("--adiabatic-top-n", type=int, default=None)
    parser.add_argument("--adiabatic-ea-min", type=float, default=None)
    parser.add_argument("--adiabatic-ip-max", type=float, default=None)
    parser.add_argument("--adiabatic-opt-level", choices=["low", "high"], default="low")

    parser.add_argument("--force", action="store_true", help="Recalculate even current successful outputs")
    parser.add_argument(
        "--allow-extreme-charge",
        action="store_true",
        help=(
            "Allow the charge-extremizing redox direction (reducing an anion Q<0 or "
            "oxidizing a cation Q>0) in stages 3/4/5. Disabled by default because it "
            "is the fragile, poorly-convergent direction prone to fragmentation. Has "
            "no effect under --adiabatic-mode safe, which never runs it."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--max-jobs-per-stage",
        type=int,
        default=None,
        help=(
            "Maximum number of jobs to run per stage after skip/filtering; 0 or a negative "
            "value means no limit."
        ),
    )
    parser.add_argument(
        "--adiabatic-source",
        choices=["vertical", "frontier"],
        default="frontier",
        help=(
            "frontier(기본): stage 2가 성공한 job을 LUMO(reduction)/HOMO(oxidation) 순위로 직접 "
            "stage 5로 넘긴다(stage 3/4 불필요)."
            "vertical: stage 3/4의 vertical EA/IP 결과가 있는 job만 stage 5로 넘긴다. "
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = execute_pipeline(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
