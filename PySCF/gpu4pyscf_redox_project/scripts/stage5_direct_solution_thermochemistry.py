#!/usr/bin/env python3
"""Schema-v2 stage 5: phase-consistent RRHO/qRRHO correction.

PCM and SMD runs combine high-level solution electronic energies from stages
2/4 with same-phase state-specific thermal corrections.  Gas runs are allowed
only when the upstream electronic and geometry stages are also gas phase; they
report reaction free energies but never a solution reference-electrode
potential.  No branch adds a separate solvation free energy.

The project never constructs a whole numerical Hessian.  It calls the native
``mf.Hessian()`` core used by the supplied GPU4PySCF bench code.  Backend-
internal finite differences needed for an SMD CDS or D3/D3BJ dispersion
component are allowed and recorded explicitly.  An explicit, strictly
validated reference profile remains mandatory; no reference value or qRRHO
convention is inferred.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from redox_common import (
    HARTREE2EV,
    SCHEMA_VERSION_V2,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    default_v2_stage_output_dir,
    file_sha256,
    geometry_sha256,
    load_json,
    make_mf,
    read_xyz,
    resolved_method_settings,
    require_execution_backend_match,
    require_software_versions_match,
    result_failure,
    run_scf_with_retry,
    settings_signature,
    software_versions,
    solvent_runtime_snapshot,
    write_xyz,
)
from redox_frequency import (
    HESSIAN_CAPABILITY_POLICY,
    ImaginaryFrequencyError,
    analytic_hessian,
    atomic_write_npz,
    center_gradient,
    harmonic_mode_analysis,
    normal_mode_displacement_seeds,
    rotational_data,
    rrho_from_harmonic_frequencies,
    symmetrize_and_validate_hessian,
    thermo_value,
)
from redox_reference import (
    calibrate_reaction_delta_g,
    load_reference_profile,
    reference_profile_signature,
)
from redox_thermo import (
    QRRHO_IMPLEMENTATION_ID,
    classify_imaginary_frequencies,
    grimme_qrrho_correction_hartree,
    reaction_standard_state_correction_eV,
    standard_state_correction_kcal_mol,
)


STAGE_NAME = "stage5_direct_solution_thermochemistry"
STATE_STAGE_NAME = "stage5_direct_solution_state_thermochemistry"
IMAGINARY_DIAGNOSTIC_STAGE_NAME = "stage5_imaginary_frequency_diagnostic"
REFERENCE_PARTIAL_SUCCESS_STAGE_NAME = "stage5_reference_state_partial_success"
THERMAL_PHASES = {"gas", "pcm", "smd"}


def _physical_method(method: Mapping[str, Any]) -> Dict[str, Any]:
    """Remove workflow labels that do not change the electronic Hamiltonian."""
    result = dict(method)
    result.pop("max_geometry_steps", None)
    result.pop("level", None)
    return result


def _resolved_thermal_method(
    method: Mapping[str, Any], thermal_phase: str
) -> Dict[str, Any]:
    """Resolve a bench-compatible method without changing the upstream phase."""
    if thermal_phase not in THERMAL_PHASES:
        raise ValueError(f"Unsupported thermal phase: {thermal_phase}")
    upstream_phase = str(method.get("solvent_model", "")).lower()
    if upstream_phase != thermal_phase:
        raise RuntimeError(
            "Stage 5 forbids mixing an electronic/geometry phase with a different "
            "thermal phase: "
            f"upstream={upstream_phase!r}, thermal={thermal_phase!r}."
        )
    return resolved_method_settings(
        method,
        solvent_model=thermal_phase,
        solvent_eps=(
            float(method["solvent_eps"])
            if thermal_phase == "smd" and method.get("solvent_eps") is not None
            else None
        ),
        pcm_method=(
            str(method["pcm_method"])
            if thermal_phase == "pcm" and method.get("pcm_method") is not None
            else None
        ),
        pcm_eps=(
            float(method["pcm_eps"])
            if thermal_phase == "pcm" and method.get("pcm_eps") is not None
            else None
        ),
        pcm_lebedev_order=(
            int(method["pcm_lebedev_order"])
            if thermal_phase == "pcm" and method.get("pcm_lebedev_order") is not None
            else None
        ),
    )


def _real_frequency_list(value: Any) -> Sequence[float]:
    if isinstance(value, Mapping) and "real" in value:
        imaginary = np.asarray(value.get("imag", []), dtype=float)
        if imaginary.size and float(np.max(np.abs(imaginary))) > 1.0e-8:
            raise RuntimeError("Frequency analysis returned unresolved complex frequencies.")
        value = value["real"]
    array = np.asarray(value, dtype=float).reshape(-1)
    if not np.all(np.isfinite(array)):
        raise RuntimeError("Frequency list contains non-finite values.")
    return [float(item) for item in array]


def _required_mode_count(natm: int, rotor_type: str) -> int:
    if natm <= 1:
        return 0
    return 3 * natm - (5 if rotor_type == "linear" else 6)


def _real_mode_array(value: Any, *, label: str) -> np.ndarray:
    if isinstance(value, Mapping) and "real" in value:
        imaginary = np.asarray(value.get("imag", []), dtype=float)
        if imaginary.size and float(np.max(np.abs(imaginary))) > 1.0e-8:
            raise RuntimeError(f"{label} contains unresolved complex values.")
        value = value["real"]
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise RuntimeError(f"{label} contains non-finite values.")
    return array


def _write_imaginary_frequency_diagnostics(
    *,
    tag: str,
    state_label: str,
    state: Mapping[str, Any],
    state_identity: Mapping[str, Any],
    artifact_id: str,
    diagnostic_root: Path,
    elems: Sequence[str],
    xyz_angstrom: np.ndarray,
    geometry_hash: str,
    method: Mapping[str, Any],
    method_signature: str,
    thermal_phase: str,
    thermal_protocol: Mapping[str, Any],
    thermal_signature: str,
    center_energy: float,
    center_scf: Mapping[str, Any],
    center_gradient_array: np.ndarray,
    center_gradient_info: Mapping[str, Any],
    hessian: np.ndarray,
    hessian_record: Mapping[str, Any],
    analysis: Mapping[str, Any],
    frequencies_cm1: Sequence[float],
    classification: str,
    gate_reason: str,
    device: str,
    max_atom_displacement_angstrom: float = 0.10,
) -> Dict[str, Any]:
    """Persist non-minimum evidence without touching successful cache files."""
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    frequencies = np.asarray(frequencies_cm1, dtype=float).reshape(-1)
    nonpositive_indices = np.flatnonzero(frequencies <= 0.0)
    negative_indices = np.flatnonzero(frequencies < 0.0)
    zero_indices = np.flatnonzero(frequencies == 0.0)
    if nonpositive_indices.size == 0:
        raise ValueError("Frequency diagnostics require a non-positive mode")
    normalized_modes = _real_mode_array(
        analysis.get("norm_mode", []), label="normalized harmonic modes"
    )
    expected_mode_shape = (frequencies.size, len(elems), 3)
    if normalized_modes.shape != expected_mode_shape:
        raise RuntimeError(
            "Normalized-mode array does not match frequencies/geometry: "
            f"{normalized_modes.shape} != {expected_mode_shape}"
        )

    diagnostic_npz_path = diagnostic_root / (
        f"{tag}.{state_label}.imaginary_frequency_diagnostic.npz"
    )
    diagnostic_json_path = diagnostic_root / (
        f"{tag}.{state_label}.imaginary_frequency_diagnostic.json"
    )
    center_xyz_path = diagnostic_root / f"{tag}.{state_label}.center_geometry.xyz"
    write_xyz(
        center_xyz_path,
        elems,
        xyz_angstrom,
        comment=(
            f"authenticated Stage-5 Hessian center; {state_label}; "
            f"geometry_sha256={geometry_hash}; linked exact-Hessian recovery only"
        ),
    )
    center_xyz_sha256 = file_sha256(center_xyz_path)
    seed_records = []
    seed_displacements = []
    seed_plus_coordinates = []
    seed_minus_coordinates = []
    for raw_index in nonpositive_indices:
        mode_index = int(raw_index)
        plus_xyz, minus_xyz, displacement, displacement_info = (
            normal_mode_displacement_seeds(
                xyz_angstrom,
                normalized_modes[mode_index],
                max_atom_displacement_angstrom=max_atom_displacement_angstrom,
            )
        )
        stem = f"{tag}.{state_label}.imaginary_mode_{mode_index:04d}"
        plus_path = diagnostic_root / f"{stem}.plus_0p10A.xyz"
        minus_path = diagnostic_root / f"{stem}.minus_0p10A.xyz"
        comment_base = (
            f"diagnostic seed only; {state_label}; mode_index={mode_index}; "
            f"frequency_cm-1={frequencies[mode_index]:.10f}; "
            "must be reoptimized in the upstream state-specific stage"
        )
        write_xyz(plus_path, elems, plus_xyz, comment=f"{comment_base}; sign=plus")
        write_xyz(minus_path, elems, minus_xyz, comment=f"{comment_base}; sign=minus")
        seed_displacements.append(displacement)
        seed_plus_coordinates.append(plus_xyz)
        seed_minus_coordinates.append(minus_xyz)
        seed_records.append(
            {
                "mode_index_zero_based": mode_index,
                "mode_number_one_based": mode_index + 1,
                "frequency_cm1": float(frequencies[mode_index]),
                **displacement_info,
                "plus_xyz_path": str(plus_path.resolve()),
                "plus_xyz_sha256": file_sha256(plus_path),
                "minus_xyz_path": str(minus_path.resolve()),
                "minus_xyz_sha256": file_sha256(minus_path),
                "purpose": "upstream_reoptimization_seed_only",
            }
        )

    arrays = {
        "hessian_hartree_per_bohr2": np.asarray(hessian, dtype=float),
        "center_coordinates_angstrom": np.asarray(xyz_angstrom, dtype=float),
        "center_elements": np.asarray([str(element) for element in elems]),
        "frequencies_cm1": frequencies,
        "normalized_modes": normalized_modes,
        "center_gradient_hartree_per_bohr": np.asarray(
            center_gradient_array, dtype=float
        ),
        "nonpositive_mode_indices": np.asarray(nonpositive_indices, dtype=int),
        "negative_mode_indices": np.asarray(negative_indices, dtype=int),
        "zero_mode_indices": np.asarray(zero_indices, dtype=int),
        "seed_displacements_angstrom": np.asarray(seed_displacements, dtype=float),
        "seed_plus_coordinates_angstrom": np.asarray(
            seed_plus_coordinates, dtype=float
        ),
        "seed_minus_coordinates_angstrom": np.asarray(
            seed_minus_coordinates, dtype=float
        ),
    }
    atomic_write_npz(diagnostic_npz_path, **arrays)
    diagnostic_npz_sha256 = file_sha256(diagnostic_npz_path)

    analysis_without_modes = dict(analysis)
    analysis_without_modes.pop("norm_mode", None)
    diagnostic = {
        "schema_version": SCHEMA_VERSION_V2,
        "stage": IMAGINARY_DIAGNOSTIC_STAGE_NAME,
        "status": "failed_nonpositive_frequency_hard_gate",
        "artifact_id": artifact_id,
        "artifact_identity": dict(state_identity),
        "tag": tag,
        "state_label": state_label,
        "state": dict(state),
        "phase": "gas" if thermal_phase == "gas" else "implicit_solution",
        "thermal_phase": thermal_phase,
        "geometry_sha256": geometry_hash,
        "method": dict(method),
        "method_signature": method_signature,
        "thermal_protocol": dict(thermal_protocol),
        "thermal_signature": thermal_signature,
        "center_electronic_energy_hartree": float(center_energy),
        "center_scf": dict(center_scf),
        "center_gradient": dict(center_gradient_info),
        "hessian": dict(hessian_record),
        "frequency_analysis_without_normalized_modes": analysis_without_modes,
        "frequencies_cm1": frequencies.tolist(),
        "imaginary_frequency_classification": str(classification),
        "nonpositive_frequency_gate_reason": str(gate_reason),
        "nonpositive_mode_indices": nonpositive_indices.astype(int).tolist(),
        "nonpositive_frequencies_cm1": frequencies[nonpositive_indices].tolist(),
        "negative_mode_indices": negative_indices.astype(int).tolist(),
        "negative_frequencies_cm1": frequencies[negative_indices].tolist(),
        "zero_mode_indices": zero_indices.astype(int).tolist(),
        "nonpositive_mode_abs_or_drop_applied": False,
        "negative_mode_abs_or_drop_applied": False,
        "rrho_qrrho_evaluated": False,
        "diagnostic_array_artifact": {
            "path": str(diagnostic_npz_path.resolve()),
            "sha256": diagnostic_npz_sha256,
            "format": "numpy_npz_compressed",
            "arrays": {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in arrays.items()
            },
        },
        "center_geometry_xyz": {
            "path": str(center_xyz_path.resolve()),
            "sha256": center_xyz_sha256,
            "geometry_sha256": geometry_hash,
            "purpose": "stage5_linked_exact_hessian_initial_geometry",
        },
        "displaced_seed_xyz": seed_records,
        "recovery_policy": {
            "stage5_reoptimization_performed": False,
            "linked_exact_hessian_available": True,
            "seed_max_atom_displacement_angstrom": float(
                max_atom_displacement_angstrom
            ),
            "required_action": (
                "Restart the affected state-specific upstream optimization at the "
                "authenticated center geometry with this Stage-5 exact Hessian as "
                "its initial Hessian, then recompute Stage 5. Displaced seeds are "
                "retained only for legacy recovery compatibility."
            ),
        },
        "software_versions": software_versions(),
        "device": device,
        "diagnostic_json_path": str(diagnostic_json_path.resolve()),
    }
    atomic_write_json(diagnostic_json_path, diagnostic)
    return diagnostic


def _thermal_signature(
    *,
    method: Mapping[str, Any],
    thermal_phase: str,
    thermal_model: str,
    temperature_K: float,
    pressure_Pa: float,
    frequency_scale_factor: float,
    max_center_gradient_au: float,
    max_hessian_antisymmetry: float,
    qrrho_settings: Mapping[str, Any],
) -> Tuple[Dict[str, Any], str]:
    payload = {
        "schema_version": SCHEMA_VERSION_V2,
        "thermal_phase": thermal_phase,
        "method": dict(method),
        "thermal_model": thermal_model,
        "hessian_mode": "mf_hessian_backend_component_fd_allowed",
        "temperature_K": float(temperature_K),
        "pressure_Pa": float(pressure_Pa),
        "frequency_scale_factor": float(frequency_scale_factor),
        "max_center_gradient_au": float(max_center_gradient_au),
        "max_hessian_antisymmetry": float(max_hessian_antisymmetry),
        "qrrho_settings": dict(qrrho_settings),
        "qrrho_implementation_id": QRRHO_IMPLEMENTATION_ID,
        "hessian_policy_id": HESSIAN_CAPABILITY_POLICY["policy_id"],
        "hessian_capability_policy": dict(HESSIAN_CAPABILITY_POLICY),
        "project_numerical_hessian_allowed": False,
        "backend_internal_component_finite_difference_allowed": True,
        "imaginary_frequency_policy": {
            "diagnostic_classifier_thresholds_cm1": [20.0, 50.0],
            "thermochemistry_hard_gate": "fail_on_any_nonpositive_frequency",
            "nonpositive_mode_abs_or_drop_allowed": False,
        },
    }
    return payload, settings_signature(payload)


def _cached_hessian_evidence_is_valid(
    hessian: Any,
    *,
    method: Mapping[str, Any],
    thermal_phase: str,
) -> bool:
    """Validate the complete approved component contract before cache reuse."""
    if not isinstance(hessian, Mapping):
        return False
    if hessian.get("capability_policy") != HESSIAN_CAPABILITY_POLICY:
        return False

    method_text = " ".join(
        str(method.get(key, "")).strip().lower()
        for key in ("xc", "disp", "dispersion")
    )
    if "d4" in method_text:
        return False
    expected_components = []
    if thermal_phase == "smd":
        expected_components.append("smd_cds")
    if "d3" in method_text:
        expected_components.append("d3_dispersion")
    if hessian.get("backend_internal_fd_components") != expected_components:
        return False
    if hessian.get("backend_internal_finite_difference") is not bool(
        expected_components
    ):
        return False
    expected_displacements = {
        component: float(
            HESSIAN_CAPABILITY_POLICY["backend_internal_fd_displacement_bohr"][
                component
            ]
        )
        for component in expected_components
    }
    if hessian.get("backend_internal_fd_displacements_bohr") != expected_displacements:
        return False

    provenance = hessian.get("component_provenance")
    if not isinstance(provenance, Mapping):
        return False
    numerically_evaluated = {
        str(name)
        for name, record in provenance.items()
        if isinstance(record, Mapping) and record.get("finite_difference") is True
    }
    if numerically_evaluated != set(expected_components):
        return False
    for component in expected_components:
        record = provenance.get(component)
        if not isinstance(record, Mapping):
            return False
        evidence = record.get("backend_inclusion_evidence")
        if not isinstance(evidence, Mapping):
            return False
        if component == "smd_cds":
            tensor = evidence.get("de_cds")
        else:
            tensor = evidence
        if not isinstance(tensor, Mapping) or tensor.get("finite") is not True:
            return False

    if thermal_phase in {"pcm", "smd"}:
        pcm_record = provenance.get("pcm_electrostatic_response")
        if not isinstance(pcm_record, Mapping):
            return False
        pcm_evidence = pcm_record.get("backend_inclusion_evidence")
        if not isinstance(pcm_evidence, Mapping):
            return False
        for field in ("de_solute", "de_solvent"):
            tensor = pcm_evidence.get(field)
            if not isinstance(tensor, Mapping) or tensor.get("finite") is not True:
                return False
        assembly = hessian.get("solvent_hessian_assembly_evidence")
        if (
            not isinstance(assembly, Mapping)
            or assembly.get("reconstructs_returned_hessian") is not True
            or not math.isfinite(float(assembly.get("relative_residual", math.nan)))
            or float(assembly["relative_residual"])
            > float(assembly.get("maximum_relative_residual", -1.0))
        ):
            return False
    return True


def _cached_state_is_valid(
    result: Mapping[str, Any],
    *,
    artifact_id: str,
    tag: str,
    state_label: str,
    state: Mapping[str, Any],
    geometry_hash: str,
    method_signature: str,
    thermal_signature: str,
    thermal_phase: str,
    device: str,
    state_json_path: Path,
    artifact_path: Path,
) -> bool:
    expected_state = {"charge": int(state["charge"]), "spin": int(state["spin"])}
    cached_state = result.get("state")
    hessian = result.get("hessian")
    thermal_protocol = result.get("thermal_protocol")
    qrrho_required = (
        isinstance(thermal_protocol, Mapping)
        and thermal_protocol.get("thermal_model") in {"qrrho", "both"}
    )
    qrrho = result.get("qrrho")
    hessian_valid = (
        isinstance(hessian, Mapping)
        and hessian.get("mode") == "mf_hessian_backend_component_fd_allowed"
        and hessian.get("hessian_api") == "mf.Hessian().kernel"
        and hessian.get("thermal_phase") == thermal_phase
        and hessian.get("project_numerical_hessian") is False
        and hessian.get("full_numerical_hessian") is False
        and hessian.get("finite_difference_fallback_allowed") is False
        and isinstance(result.get("method"), Mapping)
        and _cached_hessian_evidence_is_valid(
            hessian,
            method=result["method"],
            thermal_phase=thermal_phase,
        )
    )
    qrrho_valid = (
        not qrrho_required
        or (
            isinstance(qrrho, Mapping)
            and qrrho.get("implementation_id") == QRRHO_IMPLEMENTATION_ID
        )
    )
    return (
        result.get("schema_version") == SCHEMA_VERSION_V2
        and result.get("stage") == STATE_STAGE_NAME
        and result.get("status") == "success"
        and result.get("artifact_id") == artifact_id
        and result.get("tag") == tag
        and result.get("state_label") == state_label
        and isinstance(cached_state, Mapping)
        and {"charge": cached_state.get("charge"), "spin": cached_state.get("spin")}
        == expected_state
        and result.get("phase")
        == ("gas" if thermal_phase == "gas" else "implicit_solution")
        and result.get("thermal_phase") == thermal_phase
        and result.get("geometry_sha256") == geometry_hash
        and result.get("method_signature") == method_signature
        and result.get("thermal_signature") == thermal_signature
        and result.get("device") == device
        and result.get("software_versions") == software_versions()
        and result.get("separate_solvation_free_energy_added") is False
        and result.get("project_displaced_geometries_evaluated") is False
        and hessian_valid
        and qrrho_valid
        and result.get("thermochemistry_json_path") == str(state_json_path.resolve())
        and result.get("frequency_artifact_npz") == str(artifact_path.resolve())
        and artifact_path.is_file()
        and result.get("frequency_artifact_npz_sha256") == file_sha256(artifact_path)
    )


def _write_reference_state_partial_success(
    *,
    output_dir: str,
    direction: str,
    tag: str,
    reference_result: Mapping[str, Any],
    frontier_path: Path,
    frontier_sha256: str,
    stage1_path: Path,
    stage1_sha256: str,
    stage1: Mapping[str, Any],
    device: str,
    reference_profile_path: Path,
    reference_profile_sha256: str,
    reference_profile_id: str,
) -> Dict[str, Any]:
    """Write a content-addressed proof for reference-only Stage-5 success.

    This artifact deliberately does not represent reaction thermochemistry.  It
    only freezes the already completed ``reference_q`` harmonic calculation so
    a later target-state recovery can retain the authenticated Stage-1 side of
    the sequential Stage-1 -> Stage-4 recovery chain.
    """
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("Partial reference success requires a redox direction")
    if (
        reference_result.get("schema_version") != SCHEMA_VERSION_V2
        or reference_result.get("stage") != STATE_STAGE_NAME
        or reference_result.get("status") != "success"
        or reference_result.get("tag") != tag
        or reference_result.get("state_label") != "reference_q"
    ):
        raise RuntimeError(
            "Reference partial-success source is not a successful reference_q artifact"
        )

    state = reference_result.get("state")
    method = reference_result.get("method")
    thermal_protocol = reference_result.get("thermal_protocol")
    if not isinstance(state, Mapping) or not isinstance(method, Mapping):
        raise RuntimeError(
            "Reference partial-success source lacks state/method provenance"
        )
    if not isinstance(thermal_protocol, Mapping):
        raise RuntimeError(
            "Reference partial-success source lacks thermal protocol provenance"
        )
    if (
        not reference_profile_path.is_file()
        or file_sha256(reference_profile_path) != reference_profile_sha256
        or not reference_profile_id
    ):
        raise RuntimeError(
            "Reference partial-success profile provenance changed during Stage 5"
        )
    method_signature = str(reference_result.get("method_signature") or "")
    thermal_signature = str(reference_result.get("thermal_signature") or "")
    if method_signature != settings_signature(method):
        raise RuntimeError("Reference partial-success method payload/signature mismatch")
    if thermal_signature != settings_signature(thermal_protocol):
        raise RuntimeError("Reference partial-success thermal payload/signature mismatch")
    if reference_result.get("device") != device or stage1.get("device") != device:
        raise RuntimeError("Reference partial-success device provenance mismatch")
    if (
        not frontier_path.is_file()
        or file_sha256(frontier_path) != frontier_sha256
        or not stage1_path.is_file()
        or file_sha256(stage1_path) != stage1_sha256
    ):
        raise RuntimeError(
            "Reference partial-success upstream Stage-1/2 binding changed during Stage 5"
        )
    stored_stage1 = load_json(stage1_path)
    for field in (
        "schema_version",
        "stage",
        "status",
        "tag",
        "device",
        "geometry_sha256",
        "method",
        "method_signature",
    ):
        if stored_stage1.get(field) != stage1.get(field):
            raise RuntimeError(
                f"Reference partial-success in-memory/Stage-1 JSON mismatch for {field}"
            )

    stage1_method = stage1.get("method")
    stage1_method_signature = str(stage1.get("method_signature") or "")
    if not isinstance(
        stage1_method, Mapping
    ) or stage1_method_signature != settings_signature(stage1_method):
        raise RuntimeError("Stage-1 method payload/signature mismatch in partial success")
    stage1_geometry_sha256 = str(stage1.get("geometry_sha256") or "")
    if (
        not stage1_geometry_sha256
        or reference_result.get("geometry_sha256") != stage1_geometry_sha256
    ):
        raise RuntimeError(
            "Reference partial-success geometry is not the authenticated Stage-1 geometry"
        )

    frequencies = np.asarray(
        reference_result.get("frequencies_cm1", []), dtype=float
    ).reshape(-1)
    if frequencies.size == 0 or not np.all(np.isfinite(frequencies)) or not np.all(
        frequencies > 0.0
    ):
        raise RuntimeError(
            "Reference partial-success proof requires finite, strictly positive "
            "projected frequencies"
        )

    source_json_path = Path(
        str(reference_result.get("thermochemistry_json_path", ""))
    ).resolve()
    frequency_npz_path = Path(
        str(reference_result.get("frequency_artifact_npz", ""))
    ).resolve()
    if not source_json_path.is_file() or not frequency_npz_path.is_file():
        raise RuntimeError("Reference partial-success source JSON/NPZ artifact is missing")
    source_json_sha256 = file_sha256(source_json_path)
    frequency_npz_sha256 = file_sha256(frequency_npz_path)
    if frequency_npz_sha256 != reference_result.get(
        "frequency_artifact_npz_sha256"
    ):
        raise RuntimeError(
            "Reference partial-success NPZ checksum does not match its state JSON"
        )
    source_json = load_json(source_json_path)
    for field in (
        "schema_version",
        "stage",
        "status",
        "artifact_id",
        "tag",
        "state_label",
        "state",
        "thermal_phase",
        "geometry_sha256",
        "method",
        "method_signature",
        "thermal_protocol",
        "thermal_signature",
        "frequencies_cm1",
        "device",
        "frequency_artifact_npz",
        "frequency_artifact_npz_sha256",
    ):
        if source_json.get(field) != reference_result.get(field):
            raise RuntimeError(
                f"Reference partial-success in-memory/source JSON mismatch for {field}"
            )
    try:
        with np.load(frequency_npz_path, allow_pickle=False) as frequency_data:
            npz_frequencies = np.asarray(
                frequency_data["frequencies_cm1"], dtype=float
            ).reshape(-1)
    except Exception as exc:
        raise RuntimeError(
            "Reference partial-success NPZ frequency binding is unreadable"
        ) from exc
    if (
        npz_frequencies.shape != frequencies.shape
        or not np.array_equal(npz_frequencies, frequencies)
        or not np.all(np.isfinite(npz_frequencies))
        or not np.all(npz_frequencies > 0.0)
    ):
        raise RuntimeError(
            "Reference partial-success NPZ does not bind the same finite positive frequencies"
        )

    identity = {
        "schema_version": SCHEMA_VERSION_V2,
        "stage": REFERENCE_PARTIAL_SUCCESS_STAGE_NAME,
        "tag": tag,
        "direction": direction,
        "state_label": "reference_q",
        "state": {"charge": int(state["charge"]), "spin": int(state["spin"])},
        "reference_state_artifact_id": str(reference_result.get("artifact_id") or ""),
        "input_frontier_json": str(frontier_path.resolve()),
        "input_frontier_json_sha256": frontier_sha256,
        "input_stage1_json": str(stage1_path.resolve()),
        "input_stage1_json_sha256": stage1_sha256,
        "stage1_geometry_sha256": stage1_geometry_sha256,
        "stage1_method_signature": stage1_method_signature,
        "reference_method_signature": method_signature,
        "reference_thermal_signature": thermal_signature,
        "input_reference_profile_json": str(reference_profile_path.resolve()),
        "input_reference_profile_json_sha256": reference_profile_sha256,
        "reference_profile_signature": reference_profile_id,
        "device": device,
        "source_state_json_sha256": source_json_sha256,
        "frequency_artifact_npz_sha256": frequency_npz_sha256,
    }
    partial_success_artifact_id = settings_signature(identity)
    artifact_root = (
        Path(output_dir)
        / direction
        / "partial_success"
        / tag
        / partial_success_artifact_id
    )
    artifact_json_path = artifact_root / f"{tag}.reference_q.partial_success.json"
    payload = {
        **identity,
        "status": "success_reference_state_only",
        "whole_stage5_success": False,
        "partial_success_artifact_id": partial_success_artifact_id,
        "reference_state_artifact_id": str(reference_result["artifact_id"]),
        "state": dict(state),
        "stage1_geometry_sha256": stage1_geometry_sha256,
        "stage1_method": dict(stage1_method),
        "stage1_method_signature": stage1_method_signature,
        "reference_thermal_method": dict(method),
        "reference_method_signature": method_signature,
        "thermal_phase": str(reference_result.get("thermal_phase") or ""),
        "thermal_protocol": dict(thermal_protocol),
        "reference_thermal_signature": thermal_signature,
        "projected_vibrational_frequencies_cm1": frequencies.tolist(),
        "projected_vibrational_frequency_gate": {
            "finite": True,
            "strictly_positive": True,
            "count": int(frequencies.size),
        },
        "source_state_thermochemistry_json": str(source_json_path),
        "source_state_thermochemistry_json_sha256": source_json_sha256,
        "frequency_artifact_npz": str(frequency_npz_path),
        "frequency_artifact_npz_sha256": frequency_npz_sha256,
        "artifact_json_path": str(artifact_json_path.resolve()),
        "purpose": "reference_state_only_proof_for_sequential_frequency_recovery",
    }
    artifact_root.mkdir(parents=True, exist_ok=True)
    if artifact_json_path.exists():
        existing = load_json(artifact_json_path)
        if existing != payload:
            raise RuntimeError(
                "Content-addressed reference partial-success artifact conflicts "
                "with existing content"
            )
    else:
        atomic_write_json(artifact_json_path, payload)
    artifact_json_sha256 = file_sha256(artifact_json_path)
    return {
        "status": "success_reference_state_only",
        "whole_stage5_success": False,
        "state_label": "reference_q",
        "partial_success_artifact_id": partial_success_artifact_id,
        "artifact_json_path": str(artifact_json_path.resolve()),
        "artifact_json_sha256": artifact_json_sha256,
        "frequency_artifact_npz": str(frequency_npz_path),
        "frequency_artifact_npz_sha256": frequency_npz_sha256,
    }


def compute_state_thermochemistry(
    *,
    tag: str,
    state_label: str,
    state: Mapping[str, Any],
    xyz_path: str,
    expected_geometry_hash: str,
    method: Mapping[str, Any],
    output_dir: str,
    device: str,
    thermal_phase: str,
    thermal_model: str,
    temperature_K: float,
    pressure_Pa: float,
    frequency_scale_factor: float,
    max_center_gradient_au: float,
    max_hessian_antisymmetry: float,
    qrrho_settings: Mapping[str, Any],
    force_recompute: bool,
) -> Dict[str, Any]:
    elems, xyz = read_xyz(xyz_path)
    geometry_hash = geometry_sha256(elems, xyz)
    if geometry_hash != expected_geometry_hash:
        raise RuntimeError(f"{state_label} geometry hash does not match its upstream JSON.")

    method_signature = settings_signature(method)
    thermal_protocol, thermal_signature = _thermal_signature(
        method=method,
        thermal_phase=thermal_phase,
        thermal_model=thermal_model,
        temperature_K=temperature_K,
        pressure_Pa=pressure_Pa,
        frequency_scale_factor=frequency_scale_factor,
        max_center_gradient_au=max_center_gradient_au,
        max_hessian_antisymmetry=max_hessian_antisymmetry,
        qrrho_settings=qrrho_settings,
    )
    state_identity = {
        "schema_version": SCHEMA_VERSION_V2,
        "stage": STATE_STAGE_NAME,
        "tag": tag,
        "state_label": state_label,
        "state": {"charge": int(state["charge"]), "spin": int(state["spin"])},
        "thermal_phase": thermal_phase,
        "geometry_sha256": geometry_hash,
        "method_signature": method_signature,
        "thermal_signature": thermal_signature,
        "device": device,
        "software_versions": software_versions(),
    }
    artifact_id = settings_signature(state_identity)
    state_root = Path(output_dir) / "states" / tag / state_label / artifact_id
    diagnostic_root = (
        Path(output_dir) / "diagnostics" / tag / state_label / artifact_id
    )
    logs_dir = state_root / "logs"
    state_json_path = state_root / f"{tag}.{state_label}.thermochemistry.json"
    artifact_path = state_root / f"{tag}.{state_label}.frequency_data.npz"
    center_log_path = logs_dir / f"{tag}.{state_label}.center.log"
    state_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if state_json_path.exists() and not force_recompute:
        try:
            cached = load_json(state_json_path)
        except Exception as exc:
            raise RuntimeError(
                "Existing signature-addressed state JSON is unreadable; refuse to "
                "overwrite it without --force-state-recompute: "
                f"{state_json_path}"
            ) from exc
        if _cached_state_is_valid(
            cached,
            artifact_id=artifact_id,
            tag=tag,
            state_label=state_label,
            state=state,
            geometry_hash=geometry_hash,
            method_signature=method_signature,
            thermal_signature=thermal_signature,
            thermal_phase=thermal_phase,
            device=device,
            state_json_path=state_json_path,
            artifact_path=artifact_path,
        ):
            return dict(cached)
        raise RuntimeError(
            "Existing signature-addressed state artifact failed its identity/checksum "
            "contract; refuse to overwrite it without --force-state-recompute: "
            f"{state_json_path}"
        )

    mol = build_mol(
        elems,
        xyz,
        charge=int(state["charge"]),
        spin=int(state["spin"]),
        basis=str(method["basis"]),
        log_path=center_log_path,
    )
    mf = make_mf(
        mol,
        settings=method,
        device=device,
        solvent_eps=(
            float(method["solvent_eps"])
            if method.get("solvent_eps") is not None
            else None
        ),
        solvent_model=thermal_phase,
        pcm_method=method.get("pcm_method"),
        pcm_eps=method.get("pcm_eps"),
        pcm_lebedev_order=method.get("pcm_lebedev_order"),
    )
    solvent_runtime = solvent_runtime_snapshot(mf)
    center_energy, center_scf = run_scf_with_retry(mf)
    gradient, gradient_info = center_gradient(mf)
    if gradient_info["max_abs_component_au"] > float(max_center_gradient_au):
        raise RuntimeError(
            f"{state_label} is not stationary enough for thermochemistry: max |gradient| "
            f"{gradient_info['max_abs_component_au']:.6e} > {max_center_gradient_au:.6e} au."
        )

    raw_hessian, hessian_provenance = analytic_hessian(mf)
    if hessian_provenance.get("thermal_phase") != thermal_phase:
        raise RuntimeError(
            "Runtime Hessian phase does not match the signed thermal method: "
            f"{hessian_provenance.get('thermal_phase')!r} != {thermal_phase!r}."
        )
    hessian, symmetry = symmetrize_and_validate_hessian(
        raw_hessian,
        len(elems),
        max_relative_antisymmetry=float(max_hessian_antisymmetry),
    )
    hessian_record = {**hessian_provenance, "symmetry": symmetry}
    analysis, scaled_freq_au, scaled_freq_cm1 = harmonic_mode_analysis(
        mf,
        hessian,
        temperature_K=float(temperature_K),
        pressure_Pa=float(pressure_Pa),
        frequency_scale_factor=float(frequency_scale_factor),
        qrrho_numerical_cutoff_cm1=float(
            qrrho_settings["numerical_frequency_cutoff_cm1"]
        ),
    )
    frequencies = _real_frequency_list(scaled_freq_cm1)
    imaginary_class = classify_imaginary_frequencies(frequencies)
    negative_mode_indices = [
        index for index, frequency in enumerate(frequencies) if frequency < 0.0
    ]
    zero_mode_indices = [
        index for index, frequency in enumerate(frequencies) if frequency == 0.0
    ]
    nonpositive_mode_indices = [
        index for index, frequency in enumerate(frequencies) if frequency <= 0.0
    ]
    if zero_mode_indices:
        imaginary_class = (
            f"{imaginary_class}_with_exact_zero_mode"
            if negative_mode_indices
            else "fail_exact_zero_projected_vibrational_frequency"
        )
    gate_reason = (
        "negative_and_exact_zero_projected_vibrational_frequencies"
        if negative_mode_indices and zero_mode_indices
        else (
            "negative_projected_vibrational_frequency"
            if negative_mode_indices
            else "exact_zero_projected_vibrational_frequency"
        )
    )
    if nonpositive_mode_indices:
        diagnostic = _write_imaginary_frequency_diagnostics(
            tag=tag,
            state_label=state_label,
            state=state,
            state_identity=state_identity,
            artifact_id=artifact_id,
            diagnostic_root=diagnostic_root,
            elems=elems,
            xyz_angstrom=xyz,
            geometry_hash=geometry_hash,
            method=method,
            method_signature=method_signature,
            thermal_phase=thermal_phase,
            thermal_protocol=thermal_protocol,
            thermal_signature=thermal_signature,
            center_energy=center_energy,
            center_scf=center_scf,
            center_gradient_array=gradient,
            center_gradient_info=gradient_info,
            hessian=hessian,
            hessian_record=hessian_record,
            analysis=analysis,
            frequencies_cm1=frequencies,
            classification=imaginary_class,
            gate_reason=gate_reason,
            device=device,
        )
        raise ImaginaryFrequencyError(
            state_label=state_label,
            classification=imaginary_class,
            frequencies_cm1=frequencies,
            negative_mode_indices=negative_mode_indices,
            nonpositive_mode_indices=nonpositive_mode_indices,
            gate_reason=gate_reason,
            diagnostic_json_path=diagnostic["diagnostic_json_path"],
            diagnostic_npz_path=diagnostic["diagnostic_array_artifact"]["path"],
            displaced_seed_xyz=diagnostic["displaced_seed_xyz"],
        )
    rrho, cutoff_rrho = rrho_from_harmonic_frequencies(
        mf,
        scaled_freq_au,
        scaled_freq_cm1,
        temperature_K=float(temperature_K),
        pressure_Pa=float(pressure_Pa),
        qrrho_numerical_cutoff_cm1=float(
            qrrho_settings["numerical_frequency_cutoff_cm1"]
        ),
    )
    rotation = rotational_data(mf.mol)
    state_isotropic_rotor_inertia = float(
        sum(float(value) for value in rotation["principal_moments_kg_m2"]) / 3.0
    )
    if not math.isfinite(state_isotropic_rotor_inertia) or state_isotropic_rotor_inertia <= 0:
        raise RuntimeError(
            f"{state_label} has an invalid state-isotropic rotor inertia: "
            f"{state_isotropic_rotor_inertia}"
        )
    rotation["state_isotropic_rotor_inertia_kg_m2"] = state_isotropic_rotor_inertia
    rotation["state_isotropic_rotor_inertia_definition"] = (
        "trace_principal_moments_over_3"
    )
    expected_modes = _required_mode_count(len(elems), str(rotation["rotor_type"]))
    if len(frequencies) != expected_modes:
        raise RuntimeError(
            f"Frequency count {len(frequencies)} does not match expected {expected_modes} "
            f"for a {rotation['rotor_type']} {len(elems)}-atom structure; "
            f"principal_moments_kg_m2={rotation['principal_moments_kg_m2']}, "
            f"linearity_ratio={rotation['linearity_ratio_min_over_max']}."
        )

    rrho_g_minus_e = thermo_value(rrho, "G_tot") - thermo_value(rrho, "E_elec")
    if not math.isfinite(rrho_g_minus_e):
        raise RuntimeError("Raw RRHO correction is non-finite.")
    if abs(thermo_value(rrho, "E_elec") - float(center_energy)) > 1.0e-6:
        raise RuntimeError("RRHO electronic energy does not match the converged center SCF.")
    corrections = {"rrho": float(rrho_g_minus_e)}
    qrrho_record = None
    if thermal_model in {"qrrho", "both"}:
        if cutoff_rrho is None:
            raise RuntimeError("qRRHO cutoff-filtered RRHO base was not computed.")
        cutoff_rrho_g_minus_e = thermo_value(cutoff_rrho, "G_tot") - thermo_value(
            cutoff_rrho, "E_elec"
        )
        if not math.isfinite(cutoff_rrho_g_minus_e):
            raise RuntimeError("Cutoff-filtered RRHO correction is non-finite.")
        qrrho_record = grimme_qrrho_correction_hartree(
            cutoff_rrho_g_minus_e,
            frequencies,
            float(temperature_K),
            float(qrrho_settings["reference_frequency_cm1"]),
            float(qrrho_settings["alpha"]),
            state_isotropic_rotor_inertia,
            float(qrrho_settings["numerical_frequency_cutoff_cm1"]),
        )
        qrrho_record["parameter_source_status"] = qrrho_settings["source_status"]
        qrrho_record["parameter_source_citation"] = qrrho_settings["source_citation"]
        qrrho_record["parameter_source_locator"] = qrrho_settings["source_locator"]
        corrections["qrrho"] = float(qrrho_record["qrrho_g_minus_e_hartree"])
        if not math.isfinite(corrections["qrrho"]):
            raise RuntimeError("qRRHO correction is non-finite.")

    norm_modes = analysis.get("norm_mode", [])
    atomic_write_npz(
        artifact_path,
        hessian_hartree_per_bohr2=hessian,
        frequencies_cm1=np.asarray(frequencies, dtype=float),
        normalized_modes=np.asarray(norm_modes),
        center_gradient_hartree_per_bohr=gradient,
    )
    artifact_sha256 = file_sha256(artifact_path)
    result = {
        "schema_version": SCHEMA_VERSION_V2,
        "stage": STATE_STAGE_NAME,
        "artifact_id": artifact_id,
        "artifact_identity": state_identity,
        "tag": tag,
        "status": "success",
        "state_label": state_label,
        "state": dict(state),
        "phase": "gas" if thermal_phase == "gas" else "implicit_solution",
        "thermal_phase": thermal_phase,
        "xyz_path": str(Path(xyz_path).resolve()),
        "geometry_sha256": geometry_hash,
        "method": dict(method),
        "method_signature": method_signature,
        "solvent_runtime": solvent_runtime,
        "thermal_protocol": thermal_protocol,
        "thermal_signature": thermal_signature,
        "thermochemistry_engines": {
            "frequency_engine": "pyscf.hessian.thermo.harmonic_analysis",
            "rrho_engine": "pyscf.hessian.thermo.thermo",
            "qrrho_engine": QRRHO_IMPLEMENTATION_ID,
            "qrrho_native_to_pyscf": False,
        },
        "center_electronic_energy_hartree": float(center_energy),
        "center_scf": center_scf,
        "center_gradient": gradient_info,
        "hessian": hessian_record,
        "frequency_analysis": analysis,
        "frequencies_cm1": frequencies,
        "imaginary_frequency_classification": imaginary_class,
        "rotational_data": rotation,
        "raw_rrho": rrho,
        "qrrho": qrrho_record,
        "thermal_corrections_g_minus_e_hartree": corrections,
        "cutoff_filtered_rrho": cutoff_rrho,
        "thermochemistry_json_path": str(state_json_path.resolve()),
        "frequency_artifact_npz": str(artifact_path.resolve()),
        "frequency_artifact_npz_sha256": artifact_sha256,
        "software_versions": software_versions(),
        "device": device,
        "solvent_attached_to_center": thermal_phase != "gas",
        "project_displaced_geometries_evaluated": False,
        "backend_internal_displaced_components_evaluated": bool(
            hessian_provenance["backend_internal_finite_difference"]
        ),
        "separate_solvation_free_energy_added": False,
        "partition_function_scope": (
            "gas_phase_ideal_gas_rrho"
            if thermal_phase == "gas"
            else "continuum_solution_hessian_plus_ideal_gas_rrho_hybrid"
        ),
        "center_log_path": str(center_log_path.resolve()),
    }
    atomic_write_json(state_json_path, result)
    append_catalog_entry(output_dir, result, state_json_path)
    return result


def direct_solution_thermochemistry(
    *,
    frontier_json: str,
    adiabatic_json: str,
    reference_profile_json: str,
    output_dir: str,
    direction: str,
    thermal_model: str,
    thermal_phase: str,
    device: str = "gpu",
    temperature_K: float = 298.15,
    pressure_Pa: float = 101325.0,
    max_center_gradient_au: float = 3.0e-4,
    max_hessian_antisymmetry: float = 1.0e-5,
    allow_fragmented_target: bool = False,
    force_state_recompute: bool = False,
) -> Dict[str, Any]:
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("direction must be reduction or oxidation")
    if thermal_model not in {"rrho", "qrrho", "both"}:
        raise ValueError("thermal_model must be rrho, qrrho, or both")
    if thermal_phase not in THERMAL_PHASES:
        raise ValueError("thermal_phase must be gas, pcm, or smd")
    if device != "gpu":
        raise ValueError(
            "Stage 5 uses the GPU4PySCF bench Hessian contract; --device cpu is "
            "not accepted for thermal calculations."
        )
    if temperature_K <= 0 or pressure_Pa <= 0:
        raise ValueError("temperature and pressure must be positive")

    started_at = time.time()
    frontier_path = Path(frontier_json).resolve()
    adiabatic_path = Path(adiabatic_json).resolve()
    frontier = load_json(frontier_path)
    adiabatic = load_json(adiabatic_path)
    # Freeze both upstream bindings before any validation or expensive work.
    # The exception path must not re-read or re-hash an artifact and thereby
    # mask the original Stage-5 failure (or accidentally bind a changed file).
    frontier_sha256 = file_sha256(frontier_path)
    adiabatic_sha256 = file_sha256(adiabatic_path)
    tag = str(frontier.get("tag", Path(frontier_json).stem))
    direction_root = Path(output_dir) / direction
    json_path = direction_root / "json" / f"{tag}.direct_solution_{direction}.json"
    reference_state_partial_success: Optional[Dict[str, Any]] = None
    reference_profile_path = Path(reference_profile_json).resolve()
    reference_profile_sha256: Optional[str] = None
    reference_profile_id: Optional[str] = None
    try:
        if frontier.get("status") != "success" or frontier.get("stage") != "stage2_frontier_screen_q":
            raise RuntimeError("frontier_json must be a successful stage-2 result")
        if (
            adiabatic.get("schema_version") != SCHEMA_VERSION_V2
            or adiabatic.get("status") != "success"
            or adiabatic.get("stage") != "stage4_adiabatic_relaxation"
            or adiabatic.get("direction") != direction
        ):
            raise RuntimeError("adiabatic_json must be the matching successful schema-v2 stage 4")
        if adiabatic.get("tag") != tag:
            raise RuntimeError("Stage 2 and stage 4 tags do not match")
        if (
            adiabatic.get("input_frontier_json") != str(frontier_path)
            or adiabatic.get("input_frontier_json_sha256") != frontier_sha256
        ):
            raise RuntimeError(
                "Stage 4 was not derived from this exact stage-2 artifact; path/SHA256 "
                "mismatch prevents mixed or stale energy subtraction."
            )
        require_software_versions_match(frontier.get("software_versions"), source="stage 2")
        require_software_versions_match(adiabatic.get("software_versions"), source="stage 4")
        require_execution_backend_match(frontier.get("device"), device, source="stage 2")
        require_execution_backend_match(adiabatic.get("device"), device, source="stage 4")
        if adiabatic.get("final_energy_method_signature") != frontier.get(
            "reference_energy_method_signature"
        ):
            raise RuntimeError("Stage 2/reference and stage 4/target final methods differ")
        high_reference_method = dict(frontier["reference_energy_method"])
        high_target_method = dict(adiabatic["final_energy_method"])
        if settings_signature(high_reference_method) != frontier.get(
            "reference_energy_method_signature"
        ) or settings_signature(high_target_method) != adiabatic.get(
            "final_energy_method_signature"
        ):
            raise RuntimeError("Stored high-level method payload/signature mismatch.")
        if (
            str(high_reference_method.get("solvent_model", "")).lower()
            != thermal_phase
            or str(high_target_method.get("solvent_model", "")).lower()
            != thermal_phase
        ):
            raise RuntimeError(
                "High-level electronic energies and thermal corrections must use "
                f"the same phase ({thermal_phase})."
            )
        if abs(
            float(adiabatic["reference_energy_hartree"])
            - float(frontier["reference_energy_hartree"])
        ) > 1.0e-10:
            raise RuntimeError("Stage 4 did not reuse this exact stage-2 reference energy")
        if not bool(adiabatic.get("geometry_optimization", {}).get("converged")):
            raise RuntimeError("Stage 4 target geometry optimization is not converged")
        if not bool(adiabatic.get("integrity", {}).get("intact")) and not allow_fragmented_target:
            raise RuntimeError(
                "Stage 4 target changed covalent connectivity. Pass --allow-fragmented-target "
                "only after deciding how fragment translational entropy is to be treated."
            )

        stage1_path = Path(str(frontier["input_opt_json"])).resolve()
        stage1_sha256 = file_sha256(stage1_path)
        if stage1_sha256 != frontier.get("input_opt_json_sha256"):
            raise RuntimeError(
                "Stage 1 JSON changed after stage 2; thermal geometry/method provenance "
                "is stale. Rerun stages 1-2."
            )
        stage1 = load_json(stage1_path)
        if stage1.get("status") != "success" or stage1.get("stage") != "stage1_optimize_reference_q":
            raise RuntimeError("Stage 2 does not point to a successful stage-1 result")
        require_software_versions_match(stage1.get("software_versions"), source="stage 1")
        require_execution_backend_match(stage1.get("device"), device, source="stage 1")
        if not bool(stage1.get("geometry_optimization", {}).get("converged")):
            raise RuntimeError("Stage 1 reference geometry optimization is not converged")
        if not bool(stage1.get("integrity", {}).get("intact")):
            raise RuntimeError(
                "Stage 1 reference geometry changed covalent connectivity; direct-solution "
                "thermochemistry is blocked because its molecularity/partition-function "
                "definition is no longer the declared input cluster."
            )
        if stage1.get("fragment_warnings"):
            raise RuntimeError(
                "Stage 1 contains fragment metadata warnings; resolve atom ownership before "
                "state thermochemistry or redox free-energy assembly."
            )

        upstream_reference_method = dict(stage1["method"])
        upstream_target_method = dict(adiabatic["geometry_optimization_method"])
        reference_physical = _physical_method(upstream_reference_method)
        target_physical = _physical_method(upstream_target_method)
        if settings_signature(reference_physical) != settings_signature(target_physical):
            raise RuntimeError(
                "Reference and target thermal Hamiltonians differ. Re-run stage 1/4 with "
                "the same XC, basis, grids, convergence settings, and solvent definition."
            )
        reference_method = _resolved_thermal_method(
            upstream_reference_method, thermal_phase
        )
        target_method = _resolved_thermal_method(upstream_target_method, thermal_phase)
        if settings_signature(_physical_method(reference_method)) != settings_signature(
            _physical_method(target_method)
        ):
            raise RuntimeError("Resolved reference and target thermal methods differ.")

        profile_validation: Dict[str, Any] = {
            "phase": "gas" if thermal_phase == "gas" else "implicit_solution",
            "temperature_K": float(temperature_K),
            "pressure_Pa": float(pressure_Pa),
        }
        if thermal_phase != "gas":
            profile_validation["solvent_model"] = thermal_phase
            if thermal_phase == "pcm":
                profile_validation.update(
                    {
                        "pcm_method": str(reference_method["pcm_method"]),
                        "pcm_eps": float(reference_method["pcm_eps"]),
                        "pcm_lebedev_order": int(
                            reference_method["pcm_lebedev_order"]
                        ),
                    }
                )
            else:  # SMD
                profile_validation.update(
                    {
                        "smd_solvent_name": str(
                            reference_method["smd_solvent_name"]
                        ),
                        "smd_descriptors": list(
                            reference_method["smd_descriptors"]
                        ),
                        "smd_lebedev_order": int(
                            reference_method["smd_lebedev_order"]
                        ),
                    }
                )
        reference_profile = load_reference_profile(
            reference_profile_json,
            **profile_validation,
        )
        qrrho_settings = dict(reference_profile["thermal_qrrho"])
        frequency_scale_factor = float(qrrho_settings["frequency_scale_factor"])
        reference_profile_sha256 = file_sha256(reference_profile_path)
        reference_profile_id = reference_profile_signature(reference_profile)

        reference_result = compute_state_thermochemistry(
            tag=tag,
            state_label="reference_q",
            state=frontier["reference_state"],
            xyz_path=str(frontier["optimized_xyz_path"]),
            expected_geometry_hash=str(frontier["geometry_sha256"]),
            method=reference_method,
            output_dir=output_dir,
            device=device,
            thermal_phase=thermal_phase,
            thermal_model=thermal_model,
            temperature_K=temperature_K,
            pressure_Pa=pressure_Pa,
            frequency_scale_factor=frequency_scale_factor,
            max_center_gradient_au=max_center_gradient_au,
            max_hessian_antisymmetry=max_hessian_antisymmetry,
            qrrho_settings=qrrho_settings,
            force_recompute=force_state_recompute,
        )
        target_label = "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
        try:
            target_result = compute_state_thermochemistry(
                tag=tag,
                state_label=target_label,
                state=adiabatic["target_state"],
                xyz_path=str(adiabatic["relaxed_xyz_path"]),
                expected_geometry_hash=str(adiabatic["relaxed_geometry_sha256"]),
                method=target_method,
                output_dir=output_dir,
                device=device,
                thermal_phase=thermal_phase,
                thermal_model=thermal_model,
                temperature_K=temperature_K,
                pressure_Pa=pressure_Pa,
                frequency_scale_factor=frequency_scale_factor,
                max_center_gradient_au=max_center_gradient_au,
                max_hessian_antisymmetry=max_hessian_antisymmetry,
                qrrho_settings=qrrho_settings,
                force_recompute=force_state_recompute,
            )
        except ImaginaryFrequencyError as exc:
            # A target-state hard gate must not erase the independently valid
            # reference minimum.  Freeze its proof before publishing failure.
            if exc.diagnostics.get("state_label") == target_label:
                try:
                    reference_state_partial_success = (
                        _write_reference_state_partial_success(
                            output_dir=output_dir,
                            direction=direction,
                            tag=tag,
                            reference_result=reference_result,
                            frontier_path=frontier_path,
                            frontier_sha256=frontier_sha256,
                            stage1_path=stage1_path,
                            stage1_sha256=stage1_sha256,
                            stage1=stage1,
                            device=device,
                            reference_profile_path=reference_profile_path,
                            reference_profile_sha256=reference_profile_sha256,
                            reference_profile_id=reference_profile_id,
                        )
                    )
                except Exception as preservation_exc:
                    exc.diagnostics["reference_state_partial_success_preservation"] = {
                        "status": "failed_closed",
                        "error_type": type(preservation_exc).__name__,
                        "message": str(preservation_exc),
                    }
            raise

        selected_models = [thermal_model] if thermal_model != "both" else ["rrho", "qrrho"]
        high_reference = float(frontier["reference_energy_hartree"])
        high_target = float(adiabatic["target_relaxed_energy_hartree"])
        if not math.isfinite(high_reference) or not math.isfinite(high_target):
            raise RuntimeError("High-level electronic energies must be finite.")
        standard_state = (
            0.0
            if thermal_phase == "gas"
            else reaction_standard_state_correction_eV(
                0,
                temperature_K=float(temperature_K),
                concentration_mol_L=1.0,
                pressure_atm=float(pressure_Pa) / 101325.0,
            )
        )
        reaction_values = {}
        state_gibbs = {}
        aliases = {}
        for model in selected_models:
            reference_correction = float(
                reference_result["thermal_corrections_g_minus_e_hartree"][model]
            )
            target_correction = float(
                target_result["thermal_corrections_g_minus_e_hartree"][model]
            )
            if not math.isfinite(reference_correction) or not math.isfinite(target_correction):
                raise RuntimeError(f"{model} thermal correction is non-finite.")
            reference_g = high_reference + reference_correction
            target_g = high_target + target_correction
            delta_g = (target_g - reference_g) * HARTREE2EV + standard_state
            if not all(math.isfinite(value) for value in (reference_g, target_g, delta_g)):
                raise RuntimeError(f"{model} state/reaction Gibbs value is non-finite.")
            reaction_values[model] = float(delta_g)
            state_gibbs[model] = {
                "reference_gibbs_hartree": reference_g,
                "target_gibbs_hartree": target_g,
            }
            aliases[model] = float(-delta_g if direction == "reduction" else delta_g)

        calibration = None
        calibrated_potentials = None
        scalar_potential = None
        if thermal_phase != "gas":
            calibration = calibrate_reaction_delta_g(
                reaction_values,
                direction=direction,
                profile=reference_profile,
            )
            calibrated_potentials = dict(
                calibration["electrode_potential_V_by_model"]
            )
            scalar_potential = (
                float(calibrated_potentials[selected_models[0]])
                if len(selected_models) == 1
                else None
            )

        result = {
            "schema_version": SCHEMA_VERSION_V2,
            "stage": STAGE_NAME,
            "tag": tag,
            "status": "success",
            "direction": direction,
            "input_frontier_json": str(frontier_path),
            "input_adiabatic_json": str(adiabatic_path),
            "input_frontier_json_sha256": frontier_sha256,
            "input_adiabatic_json_sha256": adiabatic_sha256,
            "reference_geometry_sha256": str(frontier["geometry_sha256"]),
            "target_geometry_sha256": str(adiabatic["relaxed_geometry_sha256"]),
            "thermal_model": thermal_model,
            "thermal_phase": thermal_phase,
            "hessian_mode": "mf_hessian_backend_component_fd_allowed",
            "hessian_policy_id": HESSIAN_CAPABILITY_POLICY["policy_id"],
            "temperature_K": float(temperature_K),
            "pressure_Pa": float(pressure_Pa),
            "frequency_scale_factor": float(frequency_scale_factor),
            "max_center_gradient_au": float(max_center_gradient_au),
            "max_hessian_antisymmetry": float(max_hessian_antisymmetry),
            "thermal_qrrho": qrrho_settings,
            "project_numerical_hessian_allowed": False,
            "backend_internal_component_finite_difference_allowed": True,
            "phase": "gas" if thermal_phase == "gas" else "implicit_solution",
            "reaction_definition": "target_minus_reference",
            "assembly_equation": (
                "G_state = E_high,state(same_phase) + "
                "[G_thermal,state(same_phase) - E_thermal,state(same_phase)]"
            ),
            "phase_mixing_allowed": False,
            "reaction_delta_g_eV_by_model": reaction_values,
            (
                "reduction_free_energy_affinity_eV_by_model"
                if direction == "reduction"
                else "oxidation_free_energy_ip_eV_by_model"
            ): aliases,
            "state_gibbs_components": state_gibbs,
            "high_level_reference_energy_hartree": high_reference,
            "high_level_target_energy_hartree": high_target,
            "high_level_method": high_reference_method,
            "high_level_method_signature": frontier["reference_energy_method_signature"],
            "thermal_method": reference_method,
            "thermal_method_signature": settings_signature(reference_method),
            "reference_thermal_signature": reference_result["thermal_signature"],
            "target_thermal_signature": target_result["thermal_signature"],
            "backend_internal_finite_difference_by_state": {
                "reference": {
                    "used": bool(
                        reference_result["hessian"][
                            "backend_internal_finite_difference"
                        ]
                    ),
                    "components": list(
                        reference_result["hessian"][
                            "backend_internal_fd_components"
                        ]
                    ),
                },
                "target": {
                    "used": bool(
                        target_result["hessian"][
                            "backend_internal_finite_difference"
                        ]
                    ),
                    "components": list(
                        target_result["hessian"][
                            "backend_internal_fd_components"
                        ]
                    ),
                },
            },
            "reference_state_artifact_id": reference_result["artifact_id"],
            "target_state_artifact_id": target_result["artifact_id"],
            "reference_state_thermochemistry_json": reference_result[
                "thermochemistry_json_path"
            ],
            "target_state_thermochemistry_json": target_result[
                "thermochemistry_json_path"
            ],
            "reference_state_thermochemistry_json_sha256": file_sha256(
                reference_result["thermochemistry_json_path"]
            ),
            "target_state_thermochemistry_json_sha256": file_sha256(
                target_result["thermochemistry_json_path"]
            ),
            "standard_state": {
                "target": (
                    "gas_pressure_Pa" if thermal_phase == "gas" else "1_mol_L"
                ),
                "source_pressure_Pa": float(pressure_Pa),
                "per_species_1atm_to_1M_kcal_mol": (
                    None
                    if thermal_phase == "gas"
                    else standard_state_correction_kcal_mol(
                        float(temperature_K),
                        1.0,
                        float(pressure_Pa) / 101325.0,
                    )
                ),
                "delta_molecularity": 0,
                "reaction_correction_eV": standard_state,
                "note": (
                    "Gas-phase Gibbs energies use the requested pressure; no 1 M "
                    "solution conversion is applied."
                    if thermal_phase == "gas"
                    else "The per-species term cancels for this one-state-to-one-state redox reaction."
                ),
            },
            "corrections": {
                "frequency_hessian_computed": True,
                "rrho_available": "rrho" in reference_result["thermal_corrections_g_minus_e_hartree"],
                "qrrho_applied": thermal_model in {"qrrho", "both"},
                "conformer_ensemble_applied": False,
                "standard_state_correction_applied": thermal_phase != "gas",
                "reference_electrode_correction_applied": thermal_phase != "gas",
            },
            "input_reference_profile_json": str(reference_profile_path),
            "input_reference_profile_json_sha256": reference_profile_sha256,
            "reference_profile_signature": reference_profile_id,
            "reference_profile": reference_profile,
            "reference_profile_usage": (
                "thermal_qrrho_and_provenance_only_no_gas_phase_calibration"
                if thermal_phase == "gas"
                else "thermal_qrrho_provenance_and_solution_electrode_calibration"
            ),
            "reference_electrode_calibration": calibration,
            "electrode_potential_V_by_model": calibrated_potentials,
            "electrode_potential_V": scalar_potential,
            "electrode_potential_scalar_model": (
                selected_models[0]
                if thermal_phase != "gas" and len(selected_models) == 1
                else None
            ),
            "reported_scope": (
                "gas_phase_free_energy_only"
                if thermal_phase == "gas"
                else (
                    "direct_solution_reaction_free_energy_and_profile_calibrated_"
                    "electrode_potential_no_conformer_ensemble"
                )
            ),
            "separate_solvation_free_energy_added": False,
            "gas_phase_energy_used": thermal_phase == "gas",
            "partition_function_scope": (
                "gas_phase_ideal_gas_rrho"
                if thermal_phase == "gas"
                else "continuum_solution_hessian_plus_ideal_gas_rrho_hybrid"
            ),
            "fragmented_target_override_used": bool(
                not adiabatic.get("integrity", {}).get("intact")
                and allow_fragmented_target
            ),
            "software_versions": software_versions(),
            "device": device,
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
        append_catalog_entry(output_dir, result, json_path)
        return result
    except Exception as exc:
        failed = result_failure(
            STAGE_NAME,
            tag,
            str(frontier_path),
            started_at,
            exc,
        )
        if isinstance(exc, ImaginaryFrequencyError):
            failed["error"]["imaginary_frequency"] = dict(exc.diagnostics)
        if reference_state_partial_success is not None:
            failed["reference_state_partial_success"] = dict(
                reference_state_partial_success
            )
        failed.update(
            {
                "schema_version": SCHEMA_VERSION_V2,
                "input_frontier_json": str(frontier_path),
                "input_adiabatic_json": str(adiabatic_path),
                "input_frontier_json_sha256": frontier_sha256,
                "input_adiabatic_json_sha256": adiabatic_sha256,
                "direction": direction,
                "thermal_model": thermal_model,
                "thermal_phase": thermal_phase,
                "hessian_mode": "mf_hessian_backend_component_fd_allowed",
                "hessian_policy_id": HESSIAN_CAPABILITY_POLICY["policy_id"],
                "input_reference_profile_json": str(
                    reference_profile_path
                ),
                "input_reference_profile_json_sha256": reference_profile_sha256,
                "reference_profile_signature": reference_profile_id,
            }
        )
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Schema-v2 phase-consistent RRHO/qRRHO reaction free energy."
    )
    parser.add_argument("frontier_json", help="Successful stage-2 frontier JSON")
    parser.add_argument("adiabatic_json", help="Matching schema-v2 stage-4 JSON")
    parser.add_argument(
        "--reference-profile-json",
        required=True,
        help="Strict reference-electrode/qRRHO profile JSON; no defaults are inferred.",
    )
    parser.add_argument("--direction", choices=["reduction", "oxidation"], required=True)
    parser.add_argument("--thermal-model", choices=["rrho", "qrrho", "both"], required=True)
    parser.add_argument(
        "--thermal-phase",
        choices=sorted(THERMAL_PHASES),
        required=True,
        help="Must exactly match the upstream gas/PCM/SMD electronic phase.",
    )
    parser.add_argument("--output-dir", default=str(default_v2_stage_output_dir(5)))
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--temperature-k", type=float, default=298.15)
    parser.add_argument("--pressure-pa", type=float, default=101325.0)
    parser.add_argument("--max-center-gradient-au", type=float, default=3.0e-4)
    parser.add_argument("--max-hessian-antisymmetry", type=float, default=1.0e-5)
    parser.add_argument("--allow-fragmented-target", action="store_true")
    parser.add_argument("--force-state-recompute", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = direct_solution_thermochemistry(
        frontier_json=args.frontier_json,
        adiabatic_json=args.adiabatic_json,
        reference_profile_json=args.reference_profile_json,
        output_dir=args.output_dir,
        direction=args.direction,
        thermal_model=args.thermal_model,
        thermal_phase=args.thermal_phase,
        device=args.device,
        temperature_K=args.temperature_k,
        pressure_Pa=args.pressure_pa,
        max_center_gradient_au=args.max_center_gradient_au,
        max_hessian_antisymmetry=args.max_hessian_antisymmetry,
        allow_fragmented_target=args.allow_fragmented_target,
        force_state_recompute=args.force_state_recompute,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
