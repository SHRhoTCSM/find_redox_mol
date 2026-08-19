"""Strict validation for Stage-5 frequency-flattening recovery seeds."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

from redox_common import file_sha256, load_json, read_xyz


FREQUENCY_DIAGNOSTIC_STAGE = "stage5_imaginary_frequency_diagnostic"


def _same_state(actual: Any, expected: Mapping[str, Any]) -> bool:
    if not isinstance(actual, Mapping):
        return False
    try:
        return (
            int(actual.get("charge")) == int(expected["charge"])
            and int(actual.get("spin")) == int(expected["spin"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def validate_frequency_recovery_seed(
    *,
    diagnostic_json: str,
    seed_xyz: str,
    parent_result_json: str,
    expected_parent_stage: str,
    expected_tag: str,
    expected_state_label: str,
    expected_state: Mapping[str, Any],
    expected_geometry_sha256: str,
    expected_method_signature: str,
    expected_device: str,
    expected_direction: str | None = None,
) -> Tuple[Sequence[str], Any, Dict[str, Any]]:
    """Authenticate a displaced seed against its diagnostic and parent result."""

    diagnostic_path = Path(diagnostic_json).expanduser().resolve()
    seed_path = Path(seed_xyz).expanduser().resolve()
    parent_path = Path(parent_result_json).expanduser().resolve()
    diagnostic = load_json(diagnostic_path)
    parent = load_json(parent_path)
    if diagnostic.get("stage") != FREQUENCY_DIAGNOSTIC_STAGE:
        raise RuntimeError("Frequency recovery diagnostic stage mismatch")
    if diagnostic.get("status") != "failed_nonpositive_frequency_hard_gate":
        raise RuntimeError("Frequency recovery requires a failed non-positive-mode diagnostic")
    if diagnostic.get("tag") != expected_tag or parent.get("tag") != expected_tag:
        raise RuntimeError("Frequency recovery tag mismatch")
    if parent.get("stage") != expected_parent_stage or parent.get("status") != "success":
        raise RuntimeError("Frequency recovery parent must be a successful upstream stage result")
    if diagnostic.get("state_label") != expected_state_label:
        raise RuntimeError("Frequency recovery state label mismatch")
    if not _same_state(diagnostic.get("state"), expected_state):
        raise RuntimeError("Frequency recovery charge/spin mismatch")
    if diagnostic.get("geometry_sha256") != expected_geometry_sha256:
        raise RuntimeError("Frequency recovery diagnostic geometry mismatch")
    parent_geometry = (
        parent.get("geometry_sha256")
        if expected_parent_stage == "stage1_optimize_reference_q"
        else parent.get("relaxed_geometry_sha256")
    )
    if parent_geometry != expected_geometry_sha256:
        raise RuntimeError("Frequency recovery parent geometry mismatch")
    if diagnostic.get("method_signature") != expected_method_signature:
        raise RuntimeError("Frequency recovery method signature mismatch")
    parent_method = (
        parent.get("method_signature")
        if expected_parent_stage == "stage1_optimize_reference_q"
        else parent.get("geometry_optimization_method_signature")
    )
    if parent_method != expected_method_signature:
        raise RuntimeError("Frequency recovery parent method mismatch")
    if diagnostic.get("device") != expected_device or parent.get("device") != expected_device:
        raise RuntimeError("Frequency recovery device mismatch")
    if expected_direction is not None:
        if parent.get("direction") != expected_direction:
            raise RuntimeError("Frequency recovery parent direction mismatch")
        if expected_state_label not in {
            "reduction_q_minus_1" if expected_direction == "reduction" else "oxidation_q_plus_1"
        }:
            raise RuntimeError("Frequency recovery target label/direction mismatch")

    matched: Mapping[str, Any] | None = None
    records = diagnostic.get("displaced_seed_xyz")
    if not isinstance(records, list):
        raise RuntimeError("Frequency diagnostic contains no displaced seeds")
    for record in records:
        if not isinstance(record, Mapping):
            continue
        for sign in ("plus", "minus"):
            raw_path = record.get(f"{sign}_xyz_path")
            if isinstance(raw_path, str) and Path(raw_path).expanduser().resolve() == seed_path:
                if file_sha256(seed_path) != record.get(f"{sign}_xyz_sha256"):
                    raise RuntimeError("Frequency recovery seed hash mismatch")
                matched = {**dict(record), "selected_sign": sign}
                break
        if matched is not None:
            break
    if matched is None:
        raise RuntimeError("Selected XYZ is not an authenticated diagnostic seed")
    elems, coords = read_xyz(seed_path)
    return elems, coords, {
        "source": "stage5_frequency_flattening_seed",
        "diagnostic_json_path": str(diagnostic_path),
        "diagnostic_json_sha256": file_sha256(diagnostic_path),
        "parent_result_json_path": str(parent_path),
        "parent_result_json_sha256": file_sha256(parent_path),
        "seed_xyz_path": str(seed_path),
        "seed_xyz_sha256": file_sha256(seed_path),
        "state_label": expected_state_label,
        "mode_index_zero_based": matched.get("mode_index_zero_based"),
        "frequency_cm1": matched.get("frequency_cm1"),
        "selected_sign": matched.get("selected_sign"),
        "optimizer_state_restored": False,
        "electronic_density_restored": False,
    }
