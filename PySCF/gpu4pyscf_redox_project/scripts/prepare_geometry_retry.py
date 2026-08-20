#!/usr/bin/env python3
"""Create a safe, provenance-linked geometry retry checkpoint.

This helper deliberately does not run quantum chemistry.  It classifies a
failed stage-1/stage-4 optimization, inspects only SCF-converged trajectory
frames emitted by the optimizer callback, archives the failed attempt, and
selects a conservative restart geometry.  The shell runner can then launch a
fresh Mole/MF/geomeTRIC process from that geometry.

For max-step failures, the last evaluated frame is not assumed to be safe: it
can be a trial step that geomeTRIC would otherwise reject.  The restart point
is the lowest-energy frame in the recent trend window (ties prefer lower
gradient and then the newer frame).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from redox_common import (
    GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION,
    GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION,
    atomic_write_json,
    file_sha256,
    load_json,
    normalize_metadata,
    read_xyz,
    write_xyz,
)


RETRYABLE_STAGES = {
    "stage1_optimize_reference_q",
    "stage4_adiabatic_relaxation",
}
_FIELD_PATTERN = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


@dataclass(frozen=True)
class TrajectoryFrame:
    frame_index: int
    elements: Tuple[str, ...]
    xyz_angstrom: Tuple[Tuple[float, float, float], ...]
    comment: str
    energy_hartree: Optional[float]
    gradient_rms_au: Optional[float]
    gradient_max_au: Optional[float]
    gradient_metric: Optional[str]
    geometry_attempt_id: Optional[str]


def _finite_float(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _comment_fields(comment: str) -> Dict[str, str]:
    return {match.group(1): match.group(2) for match in _FIELD_PATTERN.finditer(comment)}


def read_xyz_trajectory(path: Path) -> List[TrajectoryFrame]:
    """Read a multi-frame XYZ without accepting partial/corrupt final frames."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    frames: List[TrajectoryFrame] = []
    cursor = 0
    expected_elements: Optional[Tuple[str, ...]] = None
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        try:
            natm = int(lines[cursor].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid XYZ atom count at line {cursor + 1}: {path}"
            ) from exc
        if natm <= 0 or cursor + 2 + natm > len(lines):
            # A process killed while writing the last frame must not make an
            # earlier complete checkpoint unusable.
            break
        comment = lines[cursor + 1]
        elements: List[str] = []
        xyz: List[Tuple[float, float, float]] = []
        complete = True
        for line in lines[cursor + 2 : cursor + 2 + natm]:
            fields = line.split()
            if len(fields) < 4:
                complete = False
                break
            coords = tuple(_finite_float(value) for value in fields[1:4])
            if any(value is None for value in coords):
                complete = False
                break
            elements.append(fields[0])
            xyz.append((float(coords[0]), float(coords[1]), float(coords[2])))
        if not complete:
            break
        element_tuple = tuple(elements)
        if expected_elements is None:
            expected_elements = element_tuple
        elif element_tuple != expected_elements:
            raise ValueError(f"Atom ordering changed inside trajectory: {path}")
        parsed = _comment_fields(comment)
        frames.append(
            TrajectoryFrame(
                frame_index=len(frames),
                elements=element_tuple,
                xyz_angstrom=tuple(xyz),
                comment=comment,
                energy_hartree=_finite_float(parsed.get("energy_Ha")),
                gradient_rms_au=_finite_float(parsed.get("gradient_rms_au")),
                gradient_max_au=_finite_float(parsed.get("gradient_max_au")),
                gradient_metric=parsed.get("gradient_metric"),
                geometry_attempt_id=parsed.get("geometry_attempt_id"),
            )
        )
        cursor += 2 + natm
    return frames


def _rms_displacement(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Geometry sizes differ while computing retry diagnostics")
    squared_atom_norms = 0.0
    atom_count = 0
    for left_atom, right_atom in zip(left, right):
        if len(left_atom) != 3 or len(right_atom) != 3:
            raise ValueError("Geometry rows must contain exactly three coordinates")
        squared_atom_norms += sum(
            (float(a) - float(b)) ** 2 for a, b in zip(left_atom, right_atom)
        )
        atom_count += 1
    # geomeTRIC-style DRMS: RMS of each atom's Cartesian displacement norm,
    # not RMS over the 3N scalar components.
    return math.sqrt(squared_atom_norms / atom_count)


def analyze_recent_progress(
    frames: Sequence[TrajectoryFrame], window: int
) -> Dict[str, Any]:
    if window < 2:
        raise ValueError("progress window must be at least 2")
    recent = list(frames[-window:])
    energies = [frame.energy_hartree for frame in recent]
    gradients = [frame.gradient_rms_au for frame in recent]
    finite_energies = [value for value in energies if value is not None]
    finite_gradients = [value for value in gradients if value is not None]
    step_rms = [
        _rms_displacement(left.xyz_angstrom, right.xyz_angstrom)
        for left, right in zip(recent, recent[1:])
    ]
    energy_delta = (
        finite_energies[-1] - finite_energies[0]
        if len(finite_energies) >= 2
        else None
    )
    gradient_ratio = (
        finite_gradients[-1] / finite_gradients[0]
        if len(finite_gradients) >= 2 and finite_gradients[0] > 0.0
        else None
    )
    median_step = (
        sorted(step_rms)[len(step_rms) // 2] if step_rms else None
    )

    gradient_progress = gradient_ratio is not None and gradient_ratio <= 0.90
    gradient_diverging = gradient_ratio is not None and gradient_ratio >= 1.20
    energy_progress = energy_delta is not None and energy_delta <= -1.0e-5
    nearly_static = median_step is not None and median_step <= 1.0e-4
    energy_flat = energy_delta is not None and abs(energy_delta) <= 1.0e-6
    gradient_flat = gradient_ratio is None or gradient_ratio >= 0.98
    # A lower electronic energy alone is not evidence that the optimizer is
    # approaching stationarity.  In floppy clusters a trial sequence can keep
    # lowering E while its gradient grows sharply (the LiEC4_conf03 failure is
    # one observed example).  Gradient divergence therefore overrides the
    # energy-only signal and routes the next attempt to reduced trust.
    if gradient_diverging:
        classification = "oscillating"
        optimizer_adjustment = "reduced_trust_continuation"
    elif gradient_progress or energy_progress:
        classification = "progressing"
        optimizer_adjustment = "normal_trust_continuation"
    elif nearly_static and energy_flat and gradient_flat:
        classification = "stalled"
        optimizer_adjustment = "reduced_trust_continuation"
    else:
        classification = "mixed_or_insufficient"
        optimizer_adjustment = "reduced_trust_continuation"

    return {
        "window_requested": int(window),
        "window_used": len(recent),
        "gradient_trend_available": len(finite_gradients) >= 2,
        "energy_trend_available": len(finite_energies) >= 2,
        "energy_delta_hartree": energy_delta,
        "gradient_rms_ratio_last_over_first": gradient_ratio,
        "displacement_metric": "atom_norm_drms",
        "median_atom_norm_step_drms_angstrom": median_step,
        # Backward-readable alias.  Its value now has the scientifically
        # intended atom-norm DRMS definition documented above.
        "median_cartesian_step_rms_angstrom": median_step,
        "classification": classification,
        "optimizer_adjustment": optimizer_adjustment,
    }


def select_safe_frame(
    frames: Sequence[TrajectoryFrame], window: int
) -> TrajectoryFrame:
    if not frames:
        raise ValueError("No complete trajectory frame is available")
    recent = list(frames[-window:])
    with_energy = [frame for frame in recent if frame.energy_hartree is not None]
    if not with_energy:
        raise ValueError(
            "No finite-energy trajectory frame is available in the retry window"
        )

    minimum_energy = min(float(frame.energy_hartree) for frame in with_energy)
    # Energy differences below this scale are not a meaningful reason to pick
    # a much rougher geometry.  Within the tie band, prefer the lower GRMS and
    # then the newer evaluated point.
    energy_tied = [
        frame
        for frame in with_energy
        if float(frame.energy_hartree) <= minimum_energy + 1.0e-8
    ]

    def rank(frame: TrajectoryFrame) -> Tuple[float, int]:
        gradient = (
            frame.gradient_rms_au
            if frame.gradient_rms_au is not None
            else float("inf")
        )
        return (float(gradient), -frame.frame_index)

    return min(energy_tied, key=rank)


def classify_failure(result: Mapping[str, Any]) -> Optional[str]:
    error = result.get("error") if isinstance(result.get("error"), Mapping) else {}
    error_type = str(error.get("type", ""))
    message = str(error.get("message", "")).lower()
    if any(
        token in message
        for token in ("out of memory", "cudaerrormemoryallocation", "sigkill")
    ):
        return None
    if error_type == "SCFConvergenceError" and isinstance(
        error.get("scf_context"), Mapping
    ):
        return "geometry_point_scf"
    if "geometry optimization did not converge" in message or (
        "geometric" in message and "converged=false" in message
    ):
        return "maxsteps"
    return None


def _fallback_geometry(result: Mapping[str, Any], source_path: Path) -> Tuple[List[str], Any]:
    start = result.get("geometry_optimization_start")
    if isinstance(start, Mapping) and start.get("restart_xyz_path"):
        restart = Path(str(start["restart_xyz_path"])).expanduser().resolve()
        if not restart.is_file():
            raise FileNotFoundError(f"Recorded retry start geometry is missing: {restart}")
        expected_sha = start.get("restart_xyz_sha256")
        if expected_sha and file_sha256(restart) != expected_sha:
            raise RuntimeError("Recorded retry start geometry hash mismatch")
        return read_xyz(restart)
    stage = str(result.get("stage", ""))
    if stage == "stage1_optimize_reference_q":
        raw = load_json(source_path)
        normalized = normalize_metadata(raw, source_path)
        return read_xyz(str(normalized["xyz_path"]))
    if stage == "stage4_adiabatic_relaxation":
        frontier = load_json(source_path)
        return read_xyz(str(frontier["optimized_xyz_path"]))
    raise ValueError(f"No fallback geometry resolver for stage {stage!r}")


def prepare_retry_checkpoint(
    *,
    failed_json: Path,
    trajectory_xyz: Path,
    checkpoint_dir: Path,
    expected_stage: str,
    expected_tag: str,
    expected_direction: Optional[str],
    progress_window: int,
    force_mode: int,
    expected_attempt_id: str,
    retry_generation_id: str,
    max_retries: int,
    allow_legacy_identity: bool = False,
) -> Optional[Dict[str, Any]]:
    if progress_window < 2:
        raise ValueError("progress_window must be at least 2")
    if force_mode not in {0, 1}:
        raise ValueError("force_mode must be 0 or 1")
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    expected_attempt_id = str(expected_attempt_id).strip()
    retry_generation_id = str(retry_generation_id).strip()
    if not expected_attempt_id:
        raise ValueError("expected_attempt_id must be a non-empty unique identifier")
    if not retry_generation_id:
        raise ValueError("retry_generation_id must be a non-empty identifier")
    if not _IDENTIFIER_PATTERN.fullmatch(expected_attempt_id):
        raise ValueError("expected_attempt_id contains unsupported characters")
    if not _IDENTIFIER_PATTERN.fullmatch(retry_generation_id):
        raise ValueError("retry_generation_id contains unsupported characters")

    result = load_json(failed_json)
    if result.get("status") != "failed":
        return None
    if result.get("stage") != expected_stage or result.get("tag") != expected_tag:
        raise ValueError("Failed result stage/tag does not match retry request")
    if expected_stage == "stage4_adiabatic_relaxation":
        if expected_direction not in {"reduction", "oxidation"}:
            raise ValueError("Stage 4 retry requires an expected direction")
        if result.get("direction") != expected_direction:
            raise ValueError("Failed result direction does not match retry request")
    if expected_stage not in RETRYABLE_STAGES:
        raise ValueError(f"Stage is not geometry-retry capable: {expected_stage}")

    artifact_attempt_id = result.get("geometry_attempt_id")
    artifact_generation_id = result.get("retry_generation_id")
    if artifact_attempt_id is not None and str(artifact_attempt_id) != expected_attempt_id:
        raise RuntimeError(
            "Failed result belongs to a different geometry attempt; refusing a stale artifact"
        )
    if (
        artifact_generation_id is not None
        and str(artifact_generation_id) != retry_generation_id
    ):
        raise RuntimeError(
            "Failed result belongs to a different retry generation; refusing a stale artifact"
        )
    artifact_is_bound = (
        str(artifact_attempt_id or "") == expected_attempt_id
        and str(artifact_generation_id or "") == retry_generation_id
    )

    raw_identity = result.get("geometry_retry_identity")
    identity_is_strict = (
        isinstance(raw_identity, Mapping)
        and raw_identity.get("schema_version")
        == GEOMETRY_RETRY_IDENTITY_SCHEMA_VERSION
    )
    if not allow_legacy_identity and not artifact_is_bound:
        raise RuntimeError(
            "Failed result is not bound to the expected attempt/generation. "
            "Rerun the stage with attempt IDs; legacy import requires explicit opt-in."
        )
    if not allow_legacy_identity and not identity_is_strict:
        raise RuntimeError(
            "Failed result lacks the current strict geometry-retry identity schema"
        )

    failure_kind = classify_failure(result)
    if failure_kind is None:
        return None

    source_path = Path(str(result.get("input_path", ""))).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Retry source input is missing: {source_path}")
    frames = read_xyz_trajectory(trajectory_xyz) if trajectory_xyz.is_file() else []
    if frames:
        frame_attempt_ids = {frame.geometry_attempt_id for frame in frames}
        mismatched_ids = {
            value
            for value in frame_attempt_ids
            if value is not None and value != expected_attempt_id
        }
        if mismatched_ids:
            raise RuntimeError(
                "Trajectory contains frames from a different geometry attempt"
            )
        if not allow_legacy_identity and frame_attempt_ids != {expected_attempt_id}:
            raise RuntimeError(
                "Trajectory is not completely bound to the expected geometry attempt"
            )
    progress = analyze_recent_progress(frames, progress_window) if frames else {
        "window_requested": int(progress_window),
        "window_used": 0,
        "gradient_trend_available": False,
        "energy_trend_available": False,
        "displacement_metric": "atom_norm_drms",
        "median_atom_norm_step_drms_angstrom": None,
        "median_cartesian_step_rms_angstrom": None,
        "classification": "no_safe_trajectory_frame",
        "optimizer_adjustment": "normal_trust_continuation",
    }
    if frames:
        selected = select_safe_frame(frames, progress_window)
        elems = list(selected.elements)
        xyz = [list(row) for row in selected.xyz_angstrom]
        selected_index: Optional[int] = selected.frame_index
        selected_energy = selected.energy_hartree
        seed_source = "recent_lowest_energy_scf_converged_trajectory_frame"
    elif failure_kind == "geometry_point_scf":
        elems, xyz = _fallback_geometry(result, source_path)
        selected_index = None
        selected_energy = None
        seed_source = "canonical_stage_input_after_geometry_point_scf_failure"
    else:
        raise ValueError("Max-step failure has no complete trajectory frame")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    active_json = checkpoint_dir / f"{expected_tag}.geometry_retry_checkpoint.json"
    previous_round = 0
    previous: Optional[Dict[str, Any]] = None
    if active_json.is_file():
        previous = load_json(active_json)
        previous_generation = previous.get("retry_generation_id")
        if previous_generation == retry_generation_id:
            if int(previous.get("max_retries", -1)) != int(max_retries):
                raise RuntimeError(
                    "max_retries cannot change within an existing retry generation"
                )
            previous_round = int(previous.get("retry_round", 0))

            # Checkpoint preparation is idempotent for one failed attempt.  A
            # repeated runner invocation returns the already-finalized
            # immutable manifest and does not consume another retry slot.
            if (
                previous.get("source_geometry_attempt_id") == expected_attempt_id
                and previous.get("failed_result_json_sha256") == file_sha256(failed_json)
            ):
                attempt_json = Path(
                    str(previous.get("attempt_checkpoint_json", ""))
                ).expanduser().resolve()
                if not attempt_json.is_file():
                    raise RuntimeError(
                        "Active retry pointer references a missing immutable checkpoint"
                    )
                immutable = load_json(attempt_json)
                if immutable != previous:
                    raise RuntimeError(
                        "Active retry pointer differs from its immutable checkpoint"
                    )
                return dict(immutable)

            retry_start = result.get("geometry_optimization_start")
            source_round = (
                int(retry_start.get("retry_round", 0))
                if isinstance(retry_start, Mapping)
                else 0
            )
            if source_round != previous_round:
                raise RuntimeError(
                    "Failed result retry round does not follow the active checkpoint"
                )
        elif force_mode == 0:
            raise RuntimeError(
                "FORCE=0 cannot reset an existing retry generation; reuse its "
                "retry_generation_id or start a new FORCE=1 generation"
            )
    retry_round = previous_round + 1
    if retry_round > max_retries:
        raise RuntimeError(
            f"Geometry retry budget exhausted ({previous_round}/{max_retries})"
        )

    generation_digest = hashlib.sha256(retry_generation_id.encode("utf-8")).hexdigest()[:24]
    generation_root = checkpoint_dir / f"generation_{generation_digest}"
    generation_root.mkdir(parents=True, exist_ok=True)
    attempt_root = generation_root / f"attempt_{retry_round:02d}"
    # Never reuse or overwrite a previous attempt, even after an interrupted
    # archive operation.  A partial directory needs explicit operator review.
    attempt_root.mkdir(parents=False, exist_ok=False)
    archived_failed = attempt_root / failed_json.name
    archived_trajectory = attempt_root / trajectory_xyz.name
    shutil.copyfile(failed_json, archived_failed)
    if trajectory_xyz.is_file():
        shutil.copyfile(trajectory_xyz, archived_trajectory)

    checkpoint_xyz = attempt_root / f"{expected_tag}.retry_seed.xyz"
    write_xyz(
        checkpoint_xyz,
        elems,
        xyz,
        comment=(
            f"geometry retry seed; stage={expected_stage}; generation={retry_generation_id}; "
            f"round={retry_round}; "
            f"failure_kind={failure_kind}; source={seed_source}"
        ),
    )
    attempt_json = attempt_root / f"{expected_tag}.geometry_retry_checkpoint.json"
    checkpoint: Dict[str, Any] = {
        "schema_version": GEOMETRY_RETRY_CHECKPOINT_SCHEMA_VERSION,
        "stage": "geometry_retry_checkpoint",
        "status": "ready",
        "source_stage": expected_stage,
        "tag": expected_tag,
        "direction": expected_direction,
        "force_mode": int(force_mode),
        "retry_generation_id": retry_generation_id,
        "retry_round": int(retry_round),
        "max_retries": int(max_retries),
        "failure_kind": failure_kind,
        "source_geometry_attempt_id": expected_attempt_id,
        "failure_artifact_attempt_bound": bool(artifact_is_bound),
        "failed_result_json": str(failed_json.resolve()),
        "failed_result_json_sha256": file_sha256(failed_json),
        "archived_failed_result_json": str(archived_failed.resolve()),
        "source_input_path": str(source_path),
        "source_input_sha256": file_sha256(source_path),
        "geometry_retry_identity": dict(raw_identity) if isinstance(raw_identity, Mapping) else None,
        "compatibility_strength": (
            "strict_physical_identity"
            if identity_is_strict and artifact_is_bound
            else "legacy_input_stage_tag_identity_only"
        ),
        "legacy_identity_import": not (identity_is_strict and artifact_is_bound),
        "trajectory_xyz": str(trajectory_xyz.resolve()),
        "trajectory_xyz_sha256": (
            file_sha256(trajectory_xyz) if trajectory_xyz.is_file() else None
        ),
        "archived_trajectory_xyz": (
            str(archived_trajectory.resolve()) if trajectory_xyz.is_file() else None
        ),
        "selected_frame_index": selected_index,
        "selected_energy_hartree": selected_energy,
        "seed_source": seed_source,
        "legacy_trajectory_import": bool(frames)
        and any(
            frame.gradient_metric != "atom_norm"
            or frame.geometry_attempt_id != expected_attempt_id
            for frame in frames
        ),
        "optimizer_state_restored": False,
        "electronic_density_restored": False,
        "progress": progress,
        "optimizer_adjustment": progress["optimizer_adjustment"],
        "checkpoint_xyz_path": str(checkpoint_xyz.resolve()),
        "checkpoint_xyz_sha256": file_sha256(checkpoint_xyz),
        # These paths are part of the finalized payload.  The attempt manifest
        # is written exactly once; only the active pointer is replaced later.
        "attempt_checkpoint_json": str(attempt_json.resolve()),
        "active_checkpoint_json": str(active_json.resolve()),
    }
    atomic_write_json(attempt_json, checkpoint)
    atomic_write_json(active_json, checkpoint)
    return checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-json", type=Path, required=True)
    parser.add_argument("--trajectory-xyz", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--expected-stage", choices=sorted(RETRYABLE_STAGES), required=True)
    parser.add_argument("--expected-tag", required=True)
    parser.add_argument("--expected-direction", choices=["reduction", "oxidation"])
    parser.add_argument("--progress-window", type=int, default=20)
    parser.add_argument("--force-mode", type=int, choices=[0, 1], required=True)
    parser.add_argument("--expected-attempt-id", required=True)
    parser.add_argument("--retry-generation-id", required=True)
    parser.add_argument("--max-retries", type=int, required=True)
    parser.add_argument(
        "--allow-legacy-identity",
        action="store_true",
        help=(
            "Explicitly import an old unbound failure/trajectory. Disabled by "
            "default because old callback frames are not attempt-authenticated."
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = prepare_retry_checkpoint(
        failed_json=args.failed_json,
        trajectory_xyz=args.trajectory_xyz,
        checkpoint_dir=args.checkpoint_dir,
        expected_stage=args.expected_stage,
        expected_tag=args.expected_tag,
        expected_direction=args.expected_direction,
        progress_window=args.progress_window,
        force_mode=args.force_mode,
        expected_attempt_id=args.expected_attempt_id,
        retry_generation_id=args.retry_generation_id,
        max_retries=args.max_retries,
        allow_legacy_identity=args.allow_legacy_identity,
    )
    if checkpoint is None:
        print("failure is not eligible for automatic geometry retry", file=sys.stderr)
        return 2
    print(json.dumps(checkpoint, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
