"""Strict validation for Stage-5 frequency-flattening recovery seeds."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from redox_common import file_sha256, geometry_sha256, load_json, read_xyz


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
    """Authenticate a displaced seed or the exact Stage-5 Hessian center.

    A center seed is accepted only when the diagnostic binds both its XYZ and
    compressed-array artifact.  The returned record then carries the immutable
    NPZ path/hash needed by :func:`redox_common.run_geometry_optimization` to
    transport the already computed Stage-5 Hessian without recomputing it.
    """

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

    center_record = diagnostic.get("center_geometry_xyz")
    if isinstance(center_record, Mapping):
        raw_center_path = center_record.get("path")
        if (
            isinstance(raw_center_path, str)
            and Path(raw_center_path).expanduser().resolve() == seed_path
        ):
            expected_center_sha256 = center_record.get("sha256")
            if (
                not isinstance(expected_center_sha256, str)
                or file_sha256(seed_path) != expected_center_sha256
            ):
                raise RuntimeError("Frequency recovery center seed hash mismatch")
            if center_record.get("geometry_sha256") != expected_geometry_sha256:
                raise RuntimeError("Frequency recovery center seed geometry mismatch")

            elems, coords = read_xyz(seed_path)
            center_geometry_sha256 = geometry_sha256(elems, np.asarray(coords, dtype=float))
            if center_geometry_sha256 != expected_geometry_sha256:
                raise RuntimeError("Frequency recovery center XYZ geometry hash mismatch")

            array_record = diagnostic.get("diagnostic_array_artifact")
            if not isinstance(array_record, Mapping):
                raise RuntimeError("Frequency recovery diagnostic contains no array artifact")
            raw_npz_path = array_record.get("path")
            expected_npz_sha256 = array_record.get("sha256")
            if not isinstance(raw_npz_path, str) or not isinstance(
                expected_npz_sha256, str
            ):
                raise RuntimeError("Frequency recovery diagnostic array provenance is invalid")
            npz_path = Path(raw_npz_path).expanduser().resolve()
            if not npz_path.is_file() or file_sha256(npz_path) != expected_npz_sha256:
                raise RuntimeError("Frequency recovery diagnostic NPZ hash mismatch")

            try:
                with np.load(npz_path, allow_pickle=False) as archive:
                    required_arrays = {
                        "hessian_hartree_per_bohr2",
                        "center_coordinates_angstrom",
                        "center_elements",
                    }
                    if not required_arrays.issubset(set(archive.files)):
                        missing = sorted(required_arrays - set(archive.files))
                        raise RuntimeError(
                            "Frequency recovery diagnostic NPZ is missing: "
                            + ", ".join(missing)
                        )
                    stored_coordinates = np.asarray(
                        archive["center_coordinates_angstrom"], dtype=float
                    )
                    stored_elements = [
                        str(value) for value in np.asarray(archive["center_elements"]).tolist()
                    ]
                    hessian = np.asarray(
                        archive["hessian_hartree_per_bohr2"], dtype=float
                    )
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    "Frequency recovery diagnostic NPZ cannot be read safely"
                ) from exc

            coordinates = np.asarray(coords, dtype=float)
            natm = len(elems)
            if (
                stored_elements != list(elems)
                or stored_coordinates.shape != coordinates.shape
                or not np.all(np.isfinite(stored_coordinates))
                or float(np.max(np.abs(stored_coordinates - coordinates))) > 1.0e-8
            ):
                raise RuntimeError("Frequency recovery NPZ center geometry mismatch")
            if (
                hessian.shape != (natm, natm, 3, 3)
                or not np.all(np.isfinite(hessian))
            ):
                raise RuntimeError("Frequency recovery diagnostic Hessian is invalid")

            try:
                center_energy = float(diagnostic["center_electronic_energy_hartree"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Frequency recovery diagnostic center energy is invalid"
                ) from exc
            if not math.isfinite(center_energy):
                raise RuntimeError("Frequency recovery diagnostic center energy is non-finite")
            center_scf = diagnostic.get("center_scf")
            if not isinstance(center_scf, Mapping) or center_scf.get("converged") is not True:
                raise RuntimeError("Frequency recovery diagnostic center SCF is not converged")

            return elems, coords, {
                "source": "stage5_linked_exact_hessian",
                "diagnostic_json_path": str(diagnostic_path),
                "diagnostic_json_sha256": file_sha256(diagnostic_path),
                "diagnostic_npz_path": str(npz_path),
                "diagnostic_npz_sha256": expected_npz_sha256,
                "parent_result_json_path": str(parent_path),
                "parent_result_json_sha256": file_sha256(parent_path),
                "seed_xyz_path": str(seed_path),
                "seed_xyz_sha256": expected_center_sha256,
                "center_geometry_sha256": center_geometry_sha256,
                "state_label": expected_state_label,
                "method_signature": expected_method_signature,
                "center_electronic_energy_hartree": center_energy,
                "center_scf": dict(center_scf),
                "hessian": dict(diagnostic.get("hessian", {})),
                "selected_sign": "center",
                "mode_index_zero_based": None,
                "frequency_cm1": None,
                "optimizer_state_restored": False,
                "electronic_density_restored": False,
                "hessian_recomputed": False,
            }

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
