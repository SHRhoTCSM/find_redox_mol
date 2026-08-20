#!/usr/bin/env python3
"""Integrity validator for schema-v2 direction and thermochemistry artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from redox_common import (  # noqa: E402
    HARTREE2EV,
    file_sha256,
    load_json,
    settings_signature,
)
from redox_frequency import LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD  # noqa: E402
from redox_reference import (  # noqa: E402
    calibrate_reaction_delta_g,
    load_reference_profile,
    reference_profile_signature,
)
from redox_thermo import grimme_qrrho_correction_hartree  # noqa: E402


THERMAL_PHASES = {"gas", "pcm", "smd"}
HESSIAN_MODE = "mf_hessian_backend_component_fd_allowed"
HESSIAN_POLICY_ID = "bench_mf_hessian_internal_component_fd_v3"
BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR = {
    "smd_cds": 1.0e-4,
    "d3_dispersion": 1.0e-5,
}


def _require(condition: bool, message: str, errors: List[str]) -> None:
    if not condition:
        errors.append(message)


def _finite_float(value: Any, label: str, errors: List[str]) -> Optional[float]:
    if isinstance(value, bool):
        errors.append(f"{label} is not a finite number")
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        errors.append(f"{label} is not a finite number")
        return None
    if not math.isfinite(result):
        errors.append(f"{label} is not a finite number")
        return None
    return result


def _close(left: float, right: float, *, abs_tol: float = 1.0e-9) -> bool:
    return math.isclose(left, right, rel_tol=1.0e-10, abs_tol=abs_tol)


def _numeric_version_at_least(observed: Any, required: tuple[int, ...]) -> bool:
    """Compare the leading numeric components of a package version."""

    if not isinstance(observed, str):
        return False
    pieces: List[int] = []
    for token in observed.split("."):
        digits = ""
        for character in token:
            if character.isdigit():
                digits += character
            else:
                break
        if not digits:
            break
        pieces.append(int(digits))
    if not pieces:
        return False
    width = max(len(pieces), len(required))
    return tuple(pieces + [0] * (width - len(pieces))) >= tuple(
        list(required) + [0] * (width - len(required))
    )


def _gpu4pyscf_version(
    software_versions: Any, label: str, errors: List[str]
) -> Optional[str]:
    if not isinstance(software_versions, Mapping):
        errors.append(f"{label}: software_versions is not an object")
        return None
    gpu_record = software_versions.get("gpu4pyscf")
    if not isinstance(gpu_record, Mapping):
        errors.append(f"{label}: software_versions.gpu4pyscf is not an object")
        return None
    version = gpu_record.get("version")
    _require(
        _numeric_version_at_least(version, (1, 3, 1)),
        f"{label}: gpu4pyscf version must be >= 1.3.1",
        errors,
    )
    return version if isinstance(version, str) else None


def _expected_backend_internal_fd_components(
    method: Mapping[str, Any], thermal_phase: str, label: str, errors: List[str]
) -> Set[str]:
    """Derive permitted backend-internal numerical components independently.

    The project/full Hessian is never numerical. GPU4PySCF's named SMD CDS and
    SMD CDS/D3 component implementations are a different, explicitly allowed
    scope. D4 is identified but remains outside the audited allowlist.
    Producer-side booleans are not trusted without matching method evidence.
    """

    components: Set[str] = set()
    if thermal_phase == "smd":
        components.add("smd_cds")
    resolved = " ".join(
        str(method.get(field, "")).strip().lower()
        for field in ("xc", "disp", "dispersion")
    )
    if "d4" in resolved:
        errors.append(
            f"{label}: D4 dispersion is outside the audited Hessian allowlist"
        )
    elif "d3" in resolved:
        components.add("d3_dispersion")
    raw_dispersion = str(
        method.get("disp", method.get("dispersion", ""))
    ).strip().lower()
    if raw_dispersion not in {"", "none", "false", "0"} and not any(
        token in resolved for token in ("d3", "d4")
    ):
        errors.append(
            f"{label}: active dispersion is not the audited D3 component"
        )
    return components


def _valid_component_array_evidence(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("finite") is True
        and isinstance(value.get("sha256_float64_le"), str)
        and len(value["sha256_float64_le"]) == 64
        and isinstance(value.get("normalized_shape"), list)
    )


def _safe_load(path: Path, label: str, errors: List[str]) -> Optional[Dict[str, Any]]:
    try:
        value = load_json(path)
    except Exception as exc:
        errors.append(f"invalid {label} JSON: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(value, Mapping):
        errors.append(f"invalid {label} JSON: top-level value is not an object")
        return None
    return dict(value)


def _successful_v2(
    result: Mapping[str, Any],
    stage: str,
    tag: str,
    direction: str,
    errors: List[str],
) -> None:
    _require(result.get("schema_version") == 2, f"{stage}: schema_version != 2", errors)
    _require(result.get("stage") == stage, f"stage mismatch: expected {stage}", errors)
    _require(result.get("tag") == tag, f"{stage}: tag mismatch", errors)
    _require(result.get("status") == "success", f"{stage}: status is not success", errors)
    _require(result.get("direction") == direction, f"{stage}: direction mismatch", errors)


def _absolute_file_reference(
    result: Mapping[str, Any],
    *,
    path_field: str,
    sha_field: str,
    label: str,
    errors: List[str],
    expected_path: Optional[Path] = None,
) -> Optional[Path]:
    raw_path = result.get(path_field)
    if not isinstance(raw_path, str) or not raw_path:
        errors.append(f"{label}: missing {path_field}")
        return None
    try:
        path = Path(raw_path)
    except (TypeError, ValueError, OSError) as exc:
        errors.append(f"{label}: invalid {path_field}: {type(exc).__name__}: {exc}")
        return None
    if not path.is_absolute():
        errors.append(f"{label}: {path_field} is not absolute: {raw_path}")
        return None
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        errors.append(f"{label}: cannot resolve {path_field}: {type(exc).__name__}: {exc}")
        return None
    if expected_path is not None:
        try:
            matches_expected = resolved == expected_path.resolve()
        except (OSError, RuntimeError):
            matches_expected = False
        _require(matches_expected, f"{label}: {path_field} does not point to the expected artifact", errors)
    if not resolved.is_file():
        errors.append(f"{label}: missing file referenced by {path_field}: {resolved}")
        return resolved
    expected_sha = result.get(sha_field)
    _require(
        isinstance(expected_sha, str) and len(expected_sha) == 64,
        f"{label}: missing or invalid {sha_field}",
        errors,
    )
    if isinstance(expected_sha, str):
        try:
            actual_sha = file_sha256(resolved)
        except Exception as exc:
            errors.append(f"{label}: cannot hash {path_field}: {type(exc).__name__}: {exc}")
        else:
            _require(actual_sha == expected_sha, f"{label}: {sha_field} mismatch", errors)
    return resolved


def _state_charge_spin_matches(
    observed: Any,
    expected: Any,
    label: str,
    errors: List[str],
) -> None:
    if not isinstance(observed, Mapping) or not isinstance(expected, Mapping):
        errors.append(f"{label}: state is not an object")
        return
    for field in ("charge", "spin"):
        _require(field in observed, f"{label}: missing state.{field}", errors)
        _require(
            observed.get(field) == expected.get(field),
            f"{label}: state.{field} does not match upstream",
            errors,
        )


def _method_signature_matches(
    method: Any,
    signature: Any,
    label: str,
    errors: List[str],
) -> None:
    if not isinstance(method, Mapping):
        errors.append(f"{label}: method is not an object")
        return
    _require(
        isinstance(signature, str) and settings_signature(method) == signature,
        f"{label}: method_signature does not match method",
        errors,
    )


def _expected_models(thermal_model: Any, errors: List[str]) -> Set[str]:
    if thermal_model == "rrho":
        return {"rrho"}
    if thermal_model == "qrrho":
        return {"qrrho"}
    if thermal_model == "both":
        return {"rrho", "qrrho"}
    errors.append("stage5: thermal_model must be rrho, qrrho, or both")
    return set()


def _validate_frequency_contract(
    state: Mapping[str, Any], label: str, errors: List[str]
) -> None:
    raw_frequencies = state.get("frequencies_cm1")
    if not isinstance(raw_frequencies, Sequence) or isinstance(raw_frequencies, (str, bytes)):
        errors.append(f"{label}: frequencies_cm1 is not a list")
        return
    frequencies: List[float] = []
    for index, value in enumerate(raw_frequencies):
        frequency = _finite_float(value, f"{label}: frequencies_cm1[{index}]", errors)
        if frequency is not None:
            frequencies.append(frequency)
            _require(
                frequency > 0.0,
                f"{label}: non-positive frequency at index {index}",
                errors,
            )

    rotation = state.get("rotational_data")
    if not isinstance(rotation, Mapping):
        errors.append(f"{label}: rotational_data is not an object")
        return
    masses = rotation.get("masses_amu")
    rotor_type = rotation.get("rotor_type")
    if not isinstance(masses, Sequence) or isinstance(masses, (str, bytes)) or not masses:
        errors.append(f"{label}: rotational_data.masses_amu is missing")
        return
    _require(rotor_type in {"linear", "nonlinear"}, f"{label}: invalid rotor_type", errors)
    principal = rotation.get("principal_moments_kg_m2")
    if not isinstance(principal, Sequence) or isinstance(principal, (str, bytes)) or len(principal) != 3:
        errors.append(f"{label}: rotational_data.principal_moments_kg_m2 is invalid")
    else:
        moments = [
            _finite_float(value, f"{label}: principal_moments_kg_m2[{index}]", errors)
            for index, value in enumerate(principal)
        ]
        stored_isotropic = _finite_float(
            rotation.get("state_isotropic_rotor_inertia_kg_m2"),
            f"{label}: state isotropic rotor inertia",
            errors,
        )
        if all(value is not None for value in moments) and stored_isotropic is not None:
            absolute_moments = [abs(float(value)) for value in moments]
            largest_moment = max(absolute_moments)
            if largest_moment <= 0.0:
                errors.append(f"{label}: principal moments cannot classify the rotor")
            else:
                expected_ratio = min(absolute_moments) / largest_moment
                expected_rotor_type = (
                    "linear"
                    if expected_ratio < LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD
                    else "nonlinear"
                )
                _require(
                    rotor_type == expected_rotor_type,
                    f"{label}: rotor_type disagrees with principal-moment ratio",
                    errors,
                )
                if "linearity_ratio_min_over_max" in rotation:
                    stored_ratio = _finite_float(
                        rotation.get("linearity_ratio_min_over_max"),
                        f"{label}: linearity ratio",
                        errors,
                    )
                    if stored_ratio is not None:
                        _require(
                            _close(stored_ratio, expected_ratio, abs_tol=1.0e-15),
                            f"{label}: stored linearity ratio is inconsistent",
                            errors,
                        )
                if "linearity_ratio_threshold" in rotation:
                    stored_threshold = _finite_float(
                        rotation.get("linearity_ratio_threshold"),
                        f"{label}: linearity ratio threshold",
                        errors,
                    )
                    if stored_threshold is not None:
                        _require(
                            _close(
                                stored_threshold,
                                LINEAR_ROTOR_MOMENT_RATIO_THRESHOLD,
                                abs_tol=1.0e-15,
                            ),
                            f"{label}: linearity ratio threshold mismatch",
                            errors,
                        )
            expected_isotropic = sum(float(value) for value in moments) / 3.0
            _require(
                _close(stored_isotropic, expected_isotropic, abs_tol=1.0e-50),
                f"{label}: state isotropic rotor inertia is not trace(I)/3",
                errors,
            )
            _require(stored_isotropic > 0.0, f"{label}: rotor inertia is not positive", errors)
        _require(
            rotation.get("state_isotropic_rotor_inertia_definition")
            == "trace_principal_moments_over_3",
            f"{label}: rotor inertia definition mismatch",
            errors,
        )
    natm = len(masses)
    expected_count = 0 if natm <= 1 else 3 * natm - (5 if rotor_type == "linear" else 6)
    _require(
        len(raw_frequencies) == expected_count,
        f"{label}: frequency mode count {len(raw_frequencies)} != {expected_count}",
        errors,
    )


def _validate_frequency_npz(
    path: Optional[Path], state: Mapping[str, Any], label: str, errors: List[str]
) -> None:
    if path is None or not path.is_file():
        return
    rotation = state.get("rotational_data")
    masses = rotation.get("masses_amu") if isinstance(rotation, Mapping) else None
    if not isinstance(masses, Sequence) or isinstance(masses, (str, bytes)):
        return
    natm = len(masses)
    try:
        with np.load(path, allow_pickle=False) as artifact:
            required = {
                "hessian_hartree_per_bohr2",
                "frequencies_cm1",
                "normalized_modes",
                "center_gradient_hartree_per_bohr",
            }
            _require(
                required.issubset(set(artifact.files)),
                f"{label}: frequency NPZ is missing required arrays",
                errors,
            )
            if not required.issubset(set(artifact.files)):
                return
            hessian = np.asarray(artifact["hessian_hartree_per_bohr2"], dtype=float)
            frequencies = np.asarray(artifact["frequencies_cm1"], dtype=float).reshape(-1)
            modes = np.asarray(artifact["normalized_modes"])
            gradient = np.asarray(
                artifact["center_gradient_hartree_per_bohr"], dtype=float
            )
    except Exception as exc:
        errors.append(f"{label}: cannot read frequency NPZ: {type(exc).__name__}: {exc}")
        return
    _require(
        hessian.shape == (natm, natm, 3, 3) and np.all(np.isfinite(hessian)),
        f"{label}: Hessian NPZ shape/data mismatch",
        errors,
    )
    _require(
        gradient.shape == (natm, 3) and np.all(np.isfinite(gradient)),
        f"{label}: center-gradient NPZ shape/data mismatch",
        errors,
    )
    _require(
        modes.ndim >= 1 and modes.shape[0] == frequencies.size,
        f"{label}: normalized-mode count differs from frequency count",
        errors,
    )
    json_frequencies = state.get("frequencies_cm1")
    try:
        json_frequency_array = np.asarray(json_frequencies, dtype=float).reshape(-1)
        frequencies_match = (
            json_frequency_array.shape == frequencies.shape
            and np.allclose(json_frequency_array, frequencies, rtol=0.0, atol=1.0e-10)
        )
    except Exception:
        frequencies_match = False
    _require(
        frequencies_match,
        f"{label}: frequency NPZ values differ from state JSON",
        errors,
    )


def _validate_state_artifact(
    terminal: Mapping[str, Any],
    *,
    path_field: str,
    sha_field: str,
    artifact_id_field: str,
    tag: str,
    state_label: str,
    expected_geometry_hash: Any,
    expected_state: Any,
    expected_method_signature: Optional[Any],
    expected_thermal_signature: Any,
    expected_thermal_phase: str,
    expected_models: Set[str],
    expected_qrrho_cutoff: Optional[float],
    expected_thermal_settings: Mapping[str, Any],
    errors: List[str],
) -> Optional[Dict[str, Any]]:
    path = _absolute_file_reference(
        terminal,
        path_field=path_field,
        sha_field=sha_field,
        label=f"stage5 {state_label}",
        errors=errors,
    )
    if path is None or not path.is_file():
        return None
    state = _safe_load(path, f"stage5 {state_label} thermochemistry", errors)
    if state is None:
        return None

    _require(state.get("schema_version") == 2, f"{state_label}: schema_version != 2", errors)
    _require(
        state.get("stage") == "stage5_direct_solution_state_thermochemistry",
        f"{state_label}: state stage mismatch",
        errors,
    )
    _require(state.get("tag") == tag, f"{state_label}: tag mismatch", errors)
    _require(state.get("status") == "success", f"{state_label}: status is not success", errors)
    _require(state.get("state_label") == state_label, f"{state_label}: state_label mismatch", errors)
    _require(state.get("device") == "gpu", f"{state_label}: device must be gpu", errors)
    _require(
        state.get("device") == terminal.get("device"),
        f"{state_label}: device differs from stage5",
        errors,
    )
    state_versions = state.get("software_versions")
    terminal_versions = terminal.get("software_versions")
    _require(
        isinstance(state_versions, Mapping) and state_versions == terminal_versions,
        f"{state_label}: software_versions differs from stage5",
        errors,
    )
    state_gpu_version = _gpu4pyscf_version(state_versions, state_label, errors)
    expected_state_phase = (
        "gas" if expected_thermal_phase == "gas" else "implicit_solution"
    )
    _require(
        state.get("phase") == expected_state_phase
        and state.get("thermal_phase") == expected_thermal_phase,
        f"{state_label}: phase/thermal_phase mismatch",
        errors,
    )
    _require(
        state.get("separate_solvation_free_energy_added") is False,
        f"{state_label}: separate solvation correction is not forbidden",
        errors,
    )
    _require(
        state.get("geometry_sha256") == expected_geometry_hash,
        f"{state_label}: geometry_sha256 does not match upstream",
        errors,
    )
    _state_charge_spin_matches(state.get("state"), expected_state, state_label, errors)
    _method_signature_matches(
        state.get("method"), state.get("method_signature"), state_label, errors
    )
    state_method = state.get("method")
    solvent_runtime = state.get("solvent_runtime")
    if not isinstance(state_method, Mapping) or not isinstance(solvent_runtime, Mapping):
        errors.append(f"{state_label}: method/solvent runtime provenance is missing")
    else:
        _require(
            state_method.get("solvent_model") == expected_thermal_phase,
            f"{state_label}: method solvent_model differs from thermal_phase",
            errors,
        )
        if expected_thermal_phase == "gas":
            _require(
                solvent_runtime.get("attached") is False,
                f"{state_label}: gas state has an attached solvent runtime",
                errors,
            )
        else:
            _require(
                solvent_runtime.get("attached") is True,
                f"{state_label}: solvent runtime is not attached",
                errors,
            )
            if expected_thermal_phase == "pcm":
                for method_field, runtime_field in (
                    ("pcm_method", "method"),
                    ("pcm_eps", "eps"),
                    ("pcm_lebedev_order", "lebedev_order"),
                ):
                    _require(
                        state_method.get(method_field)
                        == solvent_runtime.get(runtime_field),
                        f"{state_label}: solvent runtime {runtime_field} differs from method",
                        errors,
                    )
            else:
                _require(
                    solvent_runtime.get("solvent_descriptors")
                    == state_method.get("smd_descriptors"),
                    f"{state_label}: SMD runtime descriptors differ from method",
                    errors,
                )
                if state_method.get("smd_lebedev_order") is not None:
                    _require(
                        solvent_runtime.get("lebedev_order")
                        == state_method.get("smd_lebedev_order"),
                        f"{state_label}: SMD runtime Lebedev order differs from method",
                        errors,
                    )
            _require(
                "radii_table" in solvent_runtime,
                f"{state_label}: solvent runtime radii-table provenance is missing",
                errors,
            )
    if expected_method_signature is not None:
        _require(
            state.get("method_signature") == expected_method_signature,
            f"{state_label}: method_signature does not match stage4",
            errors,
        )

    hessian = state.get("hessian")
    if not isinstance(hessian, Mapping):
        errors.append(f"{state_label}: hessian provenance is not an object")
    else:
        for field, expected in (
            ("mode", "mf_hessian_backend_component_fd_allowed"),
            ("hessian_api", "mf.Hessian().kernel"),
            ("thermal_phase", expected_thermal_phase),
            ("is_gpu_backend", True),
            ("auxbasis_response", 2),
            ("project_numerical_hessian", False),
            ("full_numerical_hessian", False),
            ("finite_difference_fallback_allowed", False),
            ("allowlist_match", True),
        ):
            _require(
                hessian.get(field) is expected
                if isinstance(expected, bool)
                else hessian.get(field) == expected,
                f"{state_label}: hessian.{field} must be {expected!r}",
                errors,
            )
        _require(
            hessian.get("gpu4pyscf_version") == state_gpu_version,
            f"{state_label}: hessian gpu4pyscf_version differs from software_versions",
            errors,
        )
        capability_policy = hessian.get("capability_policy")
        cpscf_controls = hessian.get("cpscf_runtime_controls")
        _require(
            isinstance(capability_policy, Mapping)
            and capability_policy.get("policy_id")
            == HESSIAN_POLICY_ID
            and capability_policy.get("project_numerical_hessian_allowed") is False
            and capability_policy.get("full_numerical_hessian_allowed") is False
            and capability_policy.get("finite_difference_fallback_allowed") is False
            and capability_policy.get(
                "backend_internal_component_finite_difference_allowed"
            )
            is True,
            f"{state_label}: Hessian capability policy mismatch",
            errors,
        )
        _require(
            isinstance(cpscf_controls, Mapping)
            and cpscf_controls.get("conv_tol_cpscf") == 1.0e-8
            and cpscf_controls.get("max_cycle") == 100
            and cpscf_controls.get("level_shift") == 0.0
            and cpscf_controls.get("conv_tol_owner")
            == "authenticated_scf_object"
            and cpscf_controls.get("hessian_base_is_scf_object") is True
            and isinstance(capability_policy, Mapping)
            and capability_policy.get("cpscf_conv_tol") == 1.0e-8
            and capability_policy.get("cpscf_max_cycle") == 100
            and capability_policy.get("cpscf_level_shift") == 0.0,
            f"{state_label}: Hessian CPSCF runtime controls mismatch",
            errors,
        )
        expected_components = (
            _expected_backend_internal_fd_components(
                state_method, expected_thermal_phase, state_label, errors
            )
            if isinstance(state_method, Mapping)
            else set()
        )
        raw_components = hessian.get("backend_internal_fd_components")
        observed_components = (
            set(raw_components)
            if isinstance(raw_components, list)
            and all(isinstance(item, str) for item in raw_components)
            else set()
        )
        _require(
            observed_components == expected_components,
            f"{state_label}: backend-internal FD component list mismatch",
            errors,
        )
        _require(
            hessian.get("backend_internal_finite_difference")
            is bool(expected_components),
            f"{state_label}: backend-internal FD boolean mismatch",
            errors,
        )
        expected_d3 = "d3_dispersion" in expected_components
        _require(
            hessian.get("dispersion_active") is expected_d3
            and hessian.get("dispersion_family")
            == ("d3" if expected_d3 else None),
            f"{state_label}: dispersion activity/family provenance mismatch",
            errors,
        )
        expected_displacements = {
            name: BACKEND_INTERNAL_FD_DISPLACEMENT_BOHR[name]
            for name in expected_components
        }
        _require(
            hessian.get("backend_internal_fd_displacements_bohr")
            == expected_displacements,
            f"{state_label}: backend-internal FD displacement map mismatch",
            errors,
        )
        component_provenance = hessian.get("component_provenance")
        if not isinstance(component_provenance, Mapping):
            errors.append(f"{state_label}: Hessian component_provenance is missing")
        else:
            for component in expected_components:
                record = component_provenance.get(component)
                _require(
                    isinstance(record, Mapping)
                    and record.get("finite_difference") is True
                    and record.get("displacement_bohr")
                    == expected_displacements[component],
                    f"{state_label}: {component} internal-FD provenance mismatch",
                    errors,
                )
                if component == "d3_dispersion" and isinstance(
                    record, Mapping
                ):
                    evidence = record.get("backend_inclusion_evidence")
                    _require(
                        _valid_component_array_evidence(evidence),
                        f"{state_label}: {component} inclusion evidence is missing",
                        errors,
                    )
            for component, record in component_provenance.items():
                if isinstance(record, Mapping) and record.get("finite_difference") is True:
                    _require(
                        component in expected_components,
                        f"{state_label}: unapproved internal-FD component {component!r}",
                        errors,
                    )
            if expected_thermal_phase in {"pcm", "smd"}:
                pcm_record = component_provenance.get(
                    "pcm_electrostatic_response"
                )
                pcm_evidence = (
                    pcm_record.get("backend_inclusion_evidence")
                    if isinstance(pcm_record, Mapping)
                    else None
                )
                _require(
                    isinstance(pcm_evidence, Mapping)
                    and pcm_evidence.get("recognized_solvent_wrapper") is True
                    and _valid_component_array_evidence(
                        pcm_evidence.get("de_solvent")
                    )
                    and _valid_component_array_evidence(pcm_evidence.get("de_solute")),
                    f"{state_label}: solvent Hessian component evidence is incomplete",
                    errors,
                )
                assembly = hessian.get("solvent_hessian_assembly_evidence")
                _require(
                    isinstance(assembly, Mapping)
                    and assembly.get("reconstructs_returned_hessian") is True
                    and isinstance(assembly.get("relative_residual"), (int, float))
                    and float(assembly["relative_residual"]) <= 1.0e-10,
                    f"{state_label}: solvent Hessian assembly evidence is invalid",
                    errors,
                )
                if expected_thermal_phase == "smd":
                    smd_record = component_provenance.get("smd_cds")
                    smd_evidence = (
                        smd_record.get("backend_inclusion_evidence")
                        if isinstance(smd_record, Mapping)
                        else None
                    )
                    _require(
                        isinstance(smd_evidence, Mapping)
                        and smd_evidence.get("recognized_solvent_wrapper") is True
                        and _valid_component_array_evidence(
                            smd_evidence.get("de_cds")
                        ),
                        f"{state_label}: SMD CDS inclusion evidence is incomplete",
                        errors,
                    )
    engines = state.get("thermochemistry_engines")
    _require(
        isinstance(engines, Mapping)
        and engines.get("frequency_engine")
        == "pyscf.hessian.thermo.harmonic_analysis"
        and engines.get("rrho_engine") == "pyscf.hessian.thermo.thermo"
        and engines.get("qrrho_engine")
        == "project_grimme_entropy_postprocessor_v1"
        and engines.get("qrrho_native_to_pyscf") is False,
        f"{state_label}: thermochemistry engine provenance mismatch",
        errors,
    )
    _require(
        isinstance(state.get("raw_rrho"), Mapping),
        f"{state_label}: raw PySCF RRHO record is missing",
        errors,
    )
    _require(
        state.get("project_displaced_geometries_evaluated") is False,
        f"{state_label}: project_displaced_geometries_evaluated must be false",
        errors,
    )
    if isinstance(hessian, Mapping):
        _require(
            state.get("backend_internal_displaced_components_evaluated")
            is bool(hessian.get("backend_internal_finite_difference")),
            f"{state_label}: backend-internal displacement provenance mismatch",
            errors,
        )

    artifact_id = state.get("artifact_id")
    identity = state.get("artifact_identity")
    _require(
        isinstance(artifact_id, str) and len(artifact_id) == 64,
        f"{state_label}: missing or invalid artifact_id",
        errors,
    )
    _require(
        terminal.get(artifact_id_field) == artifact_id,
        f"{state_label}: artifact_id does not match stage5",
        errors,
    )
    if isinstance(identity, Mapping) and isinstance(artifact_id, str):
        _require(
            settings_signature(identity) == artifact_id,
            f"{state_label}: artifact_id does not match artifact_identity",
            errors,
        )
        for field, expected in (
            ("schema_version", 2),
            ("stage", "stage5_direct_solution_state_thermochemistry"),
            ("tag", tag),
            ("state_label", state_label),
            ("thermal_phase", expected_thermal_phase),
            ("geometry_sha256", state.get("geometry_sha256")),
            ("method_signature", state.get("method_signature")),
            ("thermal_signature", state.get("thermal_signature")),
            ("device", state.get("device")),
            ("software_versions", state.get("software_versions")),
        ):
            _require(
                identity.get(field) == expected,
                f"{state_label}: artifact_identity.{field} mismatch",
                errors,
            )
        _state_charge_spin_matches(
            identity.get("state"), state.get("state"), f"{state_label} artifact identity", errors
        )
    else:
        errors.append(f"{state_label}: artifact_identity is not an object")
    if isinstance(artifact_id, str):
        _require(path.parent.name == artifact_id, f"{state_label}: JSON path is not artifact-addressed", errors)
    thermochemistry_path = state.get("thermochemistry_json_path")
    try:
        internal_path_matches = (
            isinstance(thermochemistry_path, str)
            and Path(thermochemistry_path).is_absolute()
            and Path(thermochemistry_path).resolve() == path.resolve()
        )
    except (OSError, RuntimeError, ValueError):
        internal_path_matches = False
    _require(
        internal_path_matches,
        f"{state_label}: thermochemistry_json_path does not identify this artifact",
        errors,
    )

    protocol = state.get("thermal_protocol")
    if not isinstance(protocol, Mapping):
        errors.append(f"{state_label}: thermal_protocol is not an object")
    else:
        _require(
            settings_signature(protocol) == state.get("thermal_signature"),
            f"{state_label}: thermal_signature does not match thermal_protocol",
            errors,
        )
        for field, expected in expected_thermal_settings.items():
            _require(
                protocol.get(field) == expected,
                f"{state_label}: thermal_protocol.{field} does not match stage5",
                errors,
            )
        if "qrrho" in expected_models:
            qrrho_settings = protocol.get("qrrho_settings")
            if not isinstance(qrrho_settings, Mapping):
                errors.append(f"{state_label}: qrrho_settings is not an object")
                cutoff = None
            else:
                cutoff = _finite_float(
                    qrrho_settings.get("numerical_frequency_cutoff_cm1"),
                    f"{state_label}: qrrho numerical cutoff",
                    errors,
                )
            if cutoff is not None:
                _require(cutoff > 0.0, f"{state_label}: qRRHO numerical cutoff is not positive", errors)
                if expected_qrrho_cutoff is not None:
                    _require(
                        _close(cutoff, expected_qrrho_cutoff),
                        f"{state_label}: qRRHO numerical cutoff does not match stage5",
                        errors,
                    )
    _require(
        state.get("thermal_signature") == expected_thermal_signature,
        f"{state_label}: thermal_signature does not match stage5",
        errors,
    )

    frequency_artifact_path = _absolute_file_reference(
        state,
        path_field="frequency_artifact_npz",
        sha_field="frequency_artifact_npz_sha256",
        label=state_label,
        errors=errors,
    )
    _validate_frequency_contract(state, state_label, errors)
    _validate_frequency_npz(frequency_artifact_path, state, state_label, errors)
    recomputed_qrrho_g_minus_e: Optional[float] = None
    if "qrrho" in expected_models:
        qrrho = state.get("qrrho")
        rotation = state.get("rotational_data")
        if not isinstance(qrrho, Mapping) or not isinstance(rotation, Mapping):
            errors.append(f"{state_label}: qRRHO/rotational provenance is missing")
        else:
            terminal_qrrho = terminal.get("thermal_qrrho")
            if not isinstance(terminal_qrrho, Mapping):
                errors.append(f"{state_label}: stage5 thermal_qrrho is not an object")
                terminal_qrrho = {}
            _require(
                qrrho.get("model") == terminal_qrrho.get("variant"),
                f"{state_label}: qRRHO model differs from stage5 settings",
                errors,
            )
            _require(
                qrrho.get("implementation_id")
                == "project_grimme_entropy_postprocessor_v1",
                f"{state_label}: qRRHO implementation_id mismatch",
                errors,
            )
            for state_field, terminal_field in (
                ("reference_frequency_cm1", "reference_frequency_cm1"),
                ("alpha", "alpha"),
                ("numerical_frequency_cutoff_cm1", "numerical_frequency_cutoff_cm1"),
            ):
                observed = _finite_float(
                    qrrho.get(state_field), f"{state_label}: qRRHO {state_field}", errors
                )
                expected = _finite_float(
                    terminal_qrrho.get(terminal_field),
                    f"stage5 thermal_qrrho.{terminal_field}",
                    errors,
                )
                if observed is not None and expected is not None:
                    _require(
                        _close(observed, expected),
                        f"{state_label}: qRRHO {state_field} differs from stage5 settings",
                        errors,
                    )
            for state_field, terminal_field in (
                ("parameter_source_status", "source_status"),
                ("parameter_source_citation", "source_citation"),
                ("parameter_source_locator", "source_locator"),
            ):
                _require(
                    qrrho.get(state_field) == terminal_qrrho.get(terminal_field),
                    f"{state_label}: qRRHO {state_field} differs from stage5 settings",
                    errors,
                )
            qrrho_inertia = _finite_float(
                qrrho.get("state_isotropic_rotor_inertia_kg_m2"),
                f"{state_label}: qRRHO state rotor inertia",
                errors,
            )
            rotation_inertia = _finite_float(
                rotation.get("state_isotropic_rotor_inertia_kg_m2"),
                f"{state_label}: rotational state rotor inertia",
                errors,
            )
            if qrrho_inertia is not None and rotation_inertia is not None:
                _require(
                    _close(qrrho_inertia, rotation_inertia, abs_tol=1.0e-50),
                    f"{state_label}: qRRHO did not use this state's isotropic inertia",
                    errors,
                )
            qrrho_base = _finite_float(
                qrrho.get("cutoff_filtered_rrho_g_minus_e_hartree"),
                f"{state_label}: qRRHO cutoff-filtered RRHO base",
                errors,
            )
            protocol = state.get("thermal_protocol")
            temperature = _finite_float(
                protocol.get("temperature_K") if isinstance(protocol, Mapping) else None,
                f"{state_label}: qRRHO temperature",
                errors,
            )
            if (
                qrrho_base is not None
                and temperature is not None
                and rotation_inertia is not None
                and isinstance(terminal_qrrho, Mapping)
            ):
                try:
                    recomputed = grimme_qrrho_correction_hartree(
                        qrrho_base,
                        [float(value) for value in state.get("frequencies_cm1", [])],
                        temperature,
                        float(terminal_qrrho["reference_frequency_cm1"]),
                        float(terminal_qrrho["alpha"]),
                        rotation_inertia,
                        float(terminal_qrrho["numerical_frequency_cutoff_cm1"]),
                    )
                except Exception as exc:
                    errors.append(
                        f"{state_label}: qRRHO recomputation failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                else:
                    recomputed_qrrho_g_minus_e = float(
                        recomputed["qrrho_g_minus_e_hartree"]
                    )
                    stored_qrrho = _finite_float(
                        qrrho.get("qrrho_g_minus_e_hartree"),
                        f"{state_label}: stored qRRHO correction",
                        errors,
                    )
                    if stored_qrrho is not None:
                        _require(
                            _close(
                                stored_qrrho,
                                recomputed_qrrho_g_minus_e,
                                abs_tol=1.0e-12,
                            ),
                            f"{state_label}: stored qRRHO differs from frequency/inertia recomputation",
                            errors,
                        )
            _require(
                terminal_qrrho.get("rotor_inertia")
                == "state_isotropic_trace_principal_moments_over_3"
                and qrrho.get("rotor_inertia_definition")
                == "trace_principal_moments_over_3",
                f"{state_label}: qRRHO rotor inertia policy differs from stage5 settings",
                errors,
            )

    corrections = state.get("thermal_corrections_g_minus_e_hartree")
    if not isinstance(corrections, Mapping):
        errors.append(f"{state_label}: thermal correction map is missing")
    else:
        _require(
            set(corrections) == expected_models,
            f"{state_label}: thermal correction model keys do not match thermal_model",
            errors,
        )
        for model in expected_models:
            _finite_float(corrections.get(model), f"{state_label}: {model} correction", errors)
        if recomputed_qrrho_g_minus_e is not None and "qrrho" in corrections:
            stored_correction = _finite_float(
                corrections.get("qrrho"), f"{state_label}: qrrho correction", errors
            )
            if stored_correction is not None:
                _require(
                    _close(
                        stored_correction,
                        recomputed_qrrho_g_minus_e,
                        abs_tol=1.0e-12,
                    ),
                    f"{state_label}: qRRHO correction map differs from recomputation",
                    errors,
                )
    return state


def _validate_stage3(
    value: Mapping[str, Any],
    frontier: Optional[Mapping[str, Any]],
    *,
    tag: str,
    direction: str,
    errors: List[str],
) -> None:
    _successful_v2(value, "stage3_fixed_geometry_redox", tag, direction, errors)
    delta = _finite_float(value.get("reaction_delta_e_eV"), "stage3 reaction_delta_e_eV", errors)
    alias_field = "fixed_geometry_ea_eV" if direction == "reduction" else "fixed_geometry_ip_eV"
    alias = _finite_float(value.get(alias_field), f"stage3 {alias_field}", errors)
    if delta is not None and alias is not None:
        expected_alias = -delta if direction == "reduction" else delta
        _require(_close(alias, expected_alias), "stage3 reaction sign and EA/IP alias are inconsistent", errors)
    _method_signature_matches(value.get("method"), value.get("method_signature"), "stage3", errors)
    if frontier is not None:
        _require(
            value.get("device") == frontier.get("device"),
            "stage3 device differs from stage2",
            errors,
        )
        _require(
            value.get("software_versions") == frontier.get("software_versions"),
            "stage3 software_versions differs from stage2",
            errors,
        )
        _require(value.get("tag") == frontier.get("tag"), "stage3 tag differs from stage2", errors)
        _require(
            value.get("geometry_sha256") == frontier.get("geometry_sha256"),
            "stage3 geometry differs from stage2",
            errors,
        )
        _require(
            value.get("method_signature") == frontier.get("reference_energy_method_signature"),
            "stage3 method differs from stage2",
            errors,
        )
        _state_charge_spin_matches(
            value.get("reference_state"), frontier.get("reference_state"), "stage3 reference", errors
        )
        state_key = "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
        states = frontier.get("states")
        expected_target = states.get(state_key) if isinstance(states, Mapping) else None
        _state_charge_spin_matches(value.get("target_state"), expected_target, "stage3 target", errors)


def _validate_stage4(
    value: Mapping[str, Any],
    frontier: Optional[Mapping[str, Any]],
    *,
    tag: str,
    direction: str,
    errors: List[str],
) -> None:
    _successful_v2(value, "stage4_adiabatic_relaxation", tag, direction, errors)
    optimization = value.get("geometry_optimization")
    _require(
        isinstance(optimization, Mapping) and optimization.get("converged") is True,
        "stage4 geometry optimization is not converged",
        errors,
    )
    _require(
        value.get("separate_solvation_free_energy_added") is False,
        "stage4 contains a separate solvation correction",
        errors,
    )
    _method_signature_matches(
        value.get("geometry_optimization_method"),
        value.get("geometry_optimization_method_signature"),
        "stage4 geometry optimization",
        errors,
    )
    _method_signature_matches(
        value.get("final_energy_method"), value.get("final_energy_method_signature"), "stage4 final", errors
    )
    if frontier is not None:
        _require(
            value.get("reference_geometry_sha256") == frontier.get("geometry_sha256"),
            "stage4 reference geometry differs from stage2",
            errors,
        )
        _require(
            value.get("final_energy_method_signature")
            == frontier.get("reference_energy_method_signature"),
            "stage4 final method differs from stage2",
            errors,
        )
        _state_charge_spin_matches(
            value.get("reference_state"), frontier.get("reference_state"), "stage4 reference", errors
        )
        state_key = "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
        states = frontier.get("states")
        expected_target = states.get(state_key) if isinstance(states, Mapping) else None
        _state_charge_spin_matches(value.get("target_state"), expected_target, "stage4 target", errors)


def _validate_stage5(
    value: Mapping[str, Any],
    *,
    frontier: Optional[Mapping[str, Any]],
    stage4: Optional[Mapping[str, Any]],
    stage4_path: Path,
    tag: str,
    direction: str,
    errors: List[str],
) -> None:
    _successful_v2(value, "stage5_direct_solution_thermochemistry", tag, direction, errors)
    _require(value.get("device") == "gpu", "stage5 device must be gpu", errors)
    _gpu4pyscf_version(value.get("software_versions"), "stage5", errors)
    thermal_phase = value.get("thermal_phase")
    _require(
        thermal_phase in THERMAL_PHASES,
        "stage5 thermal_phase must be gas, pcm, or smd",
        errors,
    )
    if thermal_phase not in THERMAL_PHASES:
        thermal_phase = "invalid"
    expected_overall_phase = "gas" if thermal_phase == "gas" else "implicit_solution"
    _require(
        value.get("phase") == expected_overall_phase,
        "stage5 overall phase differs from thermal_phase",
        errors,
    )
    _require(
        value.get("gas_phase_energy_used") is (thermal_phase == "gas"),
        "stage5 gas_phase_energy_used differs from thermal_phase",
        errors,
    )
    _require(
        value.get("separate_solvation_free_energy_added") is False,
        "stage5 added a separate solvation correction",
        errors,
    )
    _require(
        value.get("hessian_mode") == HESSIAN_MODE
        and value.get("hessian_policy_id") == HESSIAN_POLICY_ID
        and value.get("project_numerical_hessian_allowed") is False
        and value.get("backend_internal_component_finite_difference_allowed")
        is True,
        "stage5 Hessian policy/provenance mismatch",
        errors,
    )
    _require(
        value.get("reaction_definition") == "target_minus_reference",
        "stage5 reaction_definition is not target_minus_reference",
        errors,
    )
    _absolute_file_reference(
        value,
        path_field="input_adiabatic_json",
        sha_field="input_adiabatic_json_sha256",
        label="stage5",
        errors=errors,
        expected_path=stage4_path,
    )
    reference_profile_path = _absolute_file_reference(
        value,
        path_field="input_reference_profile_json",
        sha_field="input_reference_profile_json_sha256",
        label="stage5 reference profile",
        errors=errors,
    )
    reference_profile: Optional[Dict[str, Any]] = None
    if reference_profile_path is not None and reference_profile_path.is_file():
        stage5_thermal_method = (
            stage4.get("geometry_optimization_method")
            if isinstance(stage4, Mapping)
            else None
        )
        if not isinstance(stage5_thermal_method, Mapping):
            stage5_thermal_method = {}
        try:
            profile_arguments: Dict[str, Any] = {
                "temperature_K": float(value.get("temperature_K")),
                "pressure_Pa": float(value.get("pressure_Pa")),
                "phase": expected_overall_phase,
            }
            if thermal_phase != "gas":
                profile_arguments["solvent_model"] = thermal_phase
                if thermal_phase == "pcm":
                    profile_arguments.update(
                        {
                            "pcm_method": stage5_thermal_method.get("pcm_method"),
                            "pcm_eps": stage5_thermal_method.get(
                                "pcm_eps", stage5_thermal_method.get("solvent_eps")
                            ),
                            "pcm_lebedev_order": stage5_thermal_method.get(
                                "pcm_lebedev_order"
                            ),
                        }
                    )
                else:
                    profile_arguments.update(
                        {
                            "smd_solvent_name": stage5_thermal_method.get(
                                "smd_solvent_name"
                            ),
                            "smd_descriptors": stage5_thermal_method.get(
                                "smd_descriptors"
                            ),
                            "smd_lebedev_order": stage5_thermal_method.get(
                                "smd_lebedev_order"
                            ),
                        }
                    )
            reference_profile = load_reference_profile(
                reference_profile_path,
                **profile_arguments,
            )
        except Exception as exc:
            errors.append(
                f"stage5 reference profile failed strict validation: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            _require(
                value.get("reference_profile") == reference_profile,
                "stage5 embedded reference_profile differs from its input file",
                errors,
            )
            _require(
                value.get("reference_profile_signature")
                == reference_profile_signature(reference_profile),
                "stage5 reference_profile_signature mismatch",
                errors,
            )
            _require(
                value.get("thermal_qrrho") == reference_profile.get("thermal_qrrho"),
                "stage5 thermal_qrrho differs from the required reference profile",
                errors,
            )
            expected_profile_usage = (
                "thermal_qrrho_and_provenance_only_no_gas_phase_calibration"
                if thermal_phase == "gas"
                else "thermal_qrrho_provenance_and_solution_electrode_calibration"
            )
            _require(
                value.get("reference_profile_usage") == expected_profile_usage,
                "stage5 reference_profile_usage differs from phase policy",
                errors,
            )

    if frontier is not None:
        frontier_method = frontier.get("reference_energy_method")
        _require(
            isinstance(frontier_method, Mapping)
            and frontier_method.get("solvent_model") == thermal_phase,
            "stage5 thermal_phase differs from stage2 electronic phase",
            errors,
        )
        _require(
            value.get("reference_geometry_sha256") == frontier.get("geometry_sha256"),
            "stage5 reference geometry differs from stage2",
            errors,
        )
        _require(
            value.get("high_level_method_signature")
            == frontier.get("reference_energy_method_signature"),
            "stage5 high-level method differs from stage2",
            errors,
        )
        ref_high = _finite_float(
            value.get("high_level_reference_energy_hartree"),
            "stage5 high-level reference energy",
            errors,
        )
        upstream_ref = _finite_float(
            frontier.get("reference_energy_hartree"), "stage2 reference energy", errors
        )
        if ref_high is not None and upstream_ref is not None:
            _require(_close(ref_high, upstream_ref, abs_tol=1.0e-12), "stage5 reference energy differs from stage2", errors)
    if stage4 is not None:
        stage4_thermal_method = stage4.get("geometry_optimization_method")
        _require(
            isinstance(stage4_thermal_method, Mapping)
            and stage4_thermal_method.get("solvent_model") == thermal_phase,
            "stage5 thermal_phase differs from stage4 geometry phase",
            errors,
        )
        _require(
            value.get("device") == stage4.get("device"),
            "stage5 device differs from stage4",
            errors,
        )
        _require(
            value.get("software_versions") == stage4.get("software_versions"),
            "stage5 software_versions differs from stage4",
            errors,
        )
        _require(
            value.get("target_geometry_sha256") == stage4.get("relaxed_geometry_sha256"),
            "stage5 target geometry differs from stage4",
            errors,
        )
        _require(
            value.get("high_level_method_signature") == stage4.get("final_energy_method_signature"),
            "stage5 high-level method differs from stage4",
            errors,
        )
        target_high = _finite_float(
            value.get("high_level_target_energy_hartree"), "stage5 high-level target energy", errors
        )
        upstream_target = _finite_float(
            stage4.get("target_relaxed_energy_hartree"), "stage4 target energy", errors
        )
        if target_high is not None and upstream_target is not None:
            _require(_close(target_high, upstream_target, abs_tol=1.0e-12), "stage5 target energy differs from stage4", errors)

    expected_models = _expected_models(value.get("thermal_model"), errors)
    state_models = {"rrho"}
    if "qrrho" in expected_models:
        state_models.add("qrrho")
    cutoff: Optional[float] = None
    if "qrrho" in expected_models:
        terminal_qrrho = value.get("thermal_qrrho")
        cutoff = _finite_float(
            terminal_qrrho.get("numerical_frequency_cutoff_cm1")
            if isinstance(terminal_qrrho, Mapping)
            else None,
            "stage5 qrrho numerical cutoff",
            errors,
        )
        if cutoff is not None:
            _require(cutoff > 0.0, "stage5 qRRHO numerical cutoff is not positive", errors)

    reference_state = frontier.get("reference_state") if frontier is not None else None
    target_state = stage4.get("target_state") if stage4 is not None else None
    thermal_setting_fields = (
        "thermal_phase",
        "thermal_model",
        "hessian_mode",
        "temperature_K",
        "pressure_Pa",
        "frequency_scale_factor",
        "max_center_gradient_au",
        "max_hessian_antisymmetry",
        "project_numerical_hessian_allowed",
        "backend_internal_component_finite_difference_allowed",
    )
    expected_thermal_settings = {field: value.get(field) for field in thermal_setting_fields}
    expected_thermal_settings["qrrho_settings"] = value.get("thermal_qrrho")
    expected_thermal_settings["qrrho_implementation_id"] = (
        "project_grimme_entropy_postprocessor_v1"
    )
    expected_thermal_settings["hessian_policy_id"] = HESSIAN_POLICY_ID
    reference_result = _validate_state_artifact(
        value,
        path_field="reference_state_thermochemistry_json",
        sha_field="reference_state_thermochemistry_json_sha256",
        artifact_id_field="reference_state_artifact_id",
        tag=tag,
        state_label="reference_q",
        expected_geometry_hash=value.get("reference_geometry_sha256"),
        expected_state=reference_state,
        expected_method_signature=None,
        expected_thermal_signature=value.get("reference_thermal_signature"),
        expected_thermal_phase=thermal_phase,
        expected_models=state_models,
        expected_qrrho_cutoff=cutoff,
        expected_thermal_settings=expected_thermal_settings,
        errors=errors,
    )
    target_label = "reduction_q_minus_1" if direction == "reduction" else "oxidation_q_plus_1"
    expected_target_method = (
        stage4.get("geometry_optimization_method_signature") if stage4 is not None else None
    )
    target_result = _validate_state_artifact(
        value,
        path_field="target_state_thermochemistry_json",
        sha_field="target_state_thermochemistry_json_sha256",
        artifact_id_field="target_state_artifact_id",
        tag=tag,
        state_label=target_label,
        expected_geometry_hash=value.get("target_geometry_sha256"),
        expected_state=target_state,
        expected_method_signature=expected_target_method,
        expected_thermal_signature=value.get("target_thermal_signature"),
        expected_thermal_phase=thermal_phase,
        expected_models=state_models,
        expected_qrrho_cutoff=cutoff,
        expected_thermal_settings=expected_thermal_settings,
        errors=errors,
    )
    terminal_internal_fd = value.get("backend_internal_finite_difference_by_state")
    if not isinstance(terminal_internal_fd, Mapping):
        errors.append("stage5 backend_internal_finite_difference_by_state is missing")
    else:
        for terminal_label, state_result in (
            ("reference", reference_result),
            ("target", target_result),
        ):
            terminal_record = terminal_internal_fd.get(terminal_label)
            hessian_record = (
                state_result.get("hessian")
                if isinstance(state_result, Mapping)
                else None
            )
            if not isinstance(terminal_record, Mapping) or not isinstance(
                hessian_record, Mapping
            ):
                errors.append(
                    f"stage5 {terminal_label} backend-internal FD summary is invalid"
                )
                continue
            expected_component_list = hessian_record.get(
                "backend_internal_fd_components"
            )
            _require(
                terminal_record.get("used")
                is bool(hessian_record.get("backend_internal_finite_difference"))
                and terminal_record.get("components") == expected_component_list,
                f"stage5 {terminal_label} backend-internal FD summary mismatch",
                errors,
            )
    if reference_profile is not None and thermal_phase != "gas":
        applicability = reference_profile["applicability"]
        for state_name, state_result in (
            ("reference", reference_result),
            ("target", target_result),
        ):
            if state_result is None:
                continue
            state_method = state_result.get("method")
            if not isinstance(state_method, Mapping):
                errors.append(f"stage5 {state_name} thermal method is not an object")
                continue
            expected_method_fields = {
                "solvent_model": applicability["solvent_models"][0]
            }
            if thermal_phase == "pcm":
                expected_method_fields.update(
                    {
                        "pcm_method": applicability["pcm_method"],
                        "pcm_eps": applicability["pcm_eps"],
                        "pcm_lebedev_order": applicability["pcm_lebedev_order"],
                    }
                )
            else:
                expected_method_fields.update(
                    {
                        "smd_solvent_name": applicability["smd_solvent_name"],
                        "smd_descriptors": applicability["smd_descriptors"],
                        "smd_lebedev_order": applicability["smd_lebedev_order"],
                    }
                )
            for field, expected in expected_method_fields.items():
                _require(
                    state_method.get(field) == expected,
                    f"stage5 {state_name} thermal method {field} differs from the reference profile",
                    errors,
                )

    reaction = value.get("reaction_delta_g_eV_by_model")
    components = value.get("state_gibbs_components")
    alias_field = (
        "reduction_free_energy_affinity_eV_by_model"
        if direction == "reduction"
        else "oxidation_free_energy_ip_eV_by_model"
    )
    aliases = value.get(alias_field)
    for mapping_value, label in (
        (reaction, "reaction_delta_g_eV_by_model"),
        (components, "state_gibbs_components"),
        (aliases, alias_field),
    ):
        _require(isinstance(mapping_value, Mapping), f"stage5 {label} is missing", errors)
        if isinstance(mapping_value, Mapping):
            _require(set(mapping_value) == expected_models, f"stage5 {label} model keys mismatch", errors)

    high_reference = _finite_float(
        value.get("high_level_reference_energy_hartree"), "stage5 high-level reference energy", errors
    )
    high_target = _finite_float(
        value.get("high_level_target_energy_hartree"), "stage5 high-level target energy", errors
    )
    standard_state = value.get("standard_state")
    standard_correction = _finite_float(
        standard_state.get("reaction_correction_eV") if isinstance(standard_state, Mapping) else None,
        "stage5 standard-state reaction correction",
        errors,
    )
    ref_corrections = (
        reference_result.get("thermal_corrections_g_minus_e_hartree")
        if reference_result is not None
        else None
    )
    target_corrections = (
        target_result.get("thermal_corrections_g_minus_e_hartree")
        if target_result is not None
        else None
    )
    if not all(
        isinstance(item, Mapping)
        for item in (reaction, components, aliases, ref_corrections, target_corrections)
    ) or high_reference is None or high_target is None or standard_correction is None:
        return

    for model in expected_models:
        reference_correction = _finite_float(
            ref_corrections.get(model), f"reference_q: {model} correction", errors
        )
        target_correction = _finite_float(
            target_corrections.get(model), f"{target_label}: {model} correction", errors
        )
        model_components = components.get(model)
        if not isinstance(model_components, Mapping):
            errors.append(f"stage5 state_gibbs_components.{model} is not an object")
            continue
        reference_g = _finite_float(
            model_components.get("reference_gibbs_hartree"),
            f"stage5 {model} reference Gibbs component",
            errors,
        )
        target_g = _finite_float(
            model_components.get("target_gibbs_hartree"),
            f"stage5 {model} target Gibbs component",
            errors,
        )
        delta_g = _finite_float(reaction.get(model), f"stage5 {model} reaction Gibbs", errors)
        alias = _finite_float(aliases.get(model), f"stage5 {model} alias", errors)
        if None in (reference_correction, target_correction, reference_g, target_g, delta_g, alias):
            continue
        expected_reference_g = high_reference + reference_correction
        expected_target_g = high_target + target_correction
        _require(
            _close(reference_g, expected_reference_g, abs_tol=1.0e-12),
            f"stage5 {model} reference Gibbs component cannot be recomputed",
            errors,
        )
        _require(
            _close(target_g, expected_target_g, abs_tol=1.0e-12),
            f"stage5 {model} target Gibbs component cannot be recomputed",
            errors,
        )
        expected_delta_g = (expected_target_g - expected_reference_g) * HARTREE2EV + standard_correction
        _require(
            _close(delta_g, expected_delta_g),
            f"stage5 {model} reaction Gibbs cannot be recomputed",
            errors,
        )
        expected_alias = -delta_g if direction == "reduction" else delta_g
        _require(_close(alias, expected_alias), f"stage5 {model} alias sign is inconsistent", errors)

    if reference_profile is None:
        errors.append("stage5 cannot validate thermal/reference provenance without a profile")
        return
    corrections_record = value.get("corrections")
    if thermal_phase == "gas":
        _require(
            value.get("reference_electrode_calibration") is None
            and value.get("electrode_potential_V_by_model") is None
            and value.get("electrode_potential_V") is None
            and value.get("electrode_potential_scalar_model") is None,
            "gas stage5 must not apply or report an electrode calibration",
            errors,
        )
        _require(
            isinstance(corrections_record, Mapping)
            and corrections_record.get("reference_electrode_correction_applied")
            is False
            and corrections_record.get("standard_state_correction_applied") is False,
            "gas stage5 correction flags are inconsistent",
            errors,
        )
        _require(
            value.get("reported_scope") == "gas_phase_free_energy_only",
            "gas stage5 reported_scope mismatch",
            errors,
        )
        return
    _require(
        isinstance(corrections_record, Mapping)
        and corrections_record.get("reference_electrode_correction_applied") is True
        and corrections_record.get("standard_state_correction_applied") is True,
        "solution stage5 correction flags are inconsistent",
        errors,
    )
    _require(
        value.get("reported_scope")
        == (
            "direct_solution_reaction_free_energy_and_profile_calibrated_"
            "electrode_potential_no_conformer_ensemble"
        ),
        "solution stage5 reported_scope mismatch",
        errors,
    )
    try:
        expected_calibration = calibrate_reaction_delta_g(
            reaction,
            direction=direction,
            profile=reference_profile,
        )
    except Exception as exc:
        errors.append(
            f"stage5 electrode calibration cannot be recomputed: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    _require(
        value.get("reference_electrode_calibration") == expected_calibration,
        "stage5 reference_electrode_calibration does not match the signed equation",
        errors,
    )
    expected_potentials = expected_calibration["electrode_potential_V_by_model"]
    observed_potentials = value.get("electrode_potential_V_by_model")
    _require(
        isinstance(observed_potentials, Mapping)
        and set(observed_potentials) == expected_models,
        "stage5 electrode_potential_V_by_model keys mismatch",
        errors,
    )
    if isinstance(observed_potentials, Mapping):
        for model in expected_models:
            observed = _finite_float(
                observed_potentials.get(model),
                f"stage5 {model} electrode potential",
                errors,
            )
            if observed is not None:
                _require(
                    _close(observed, expected_potentials[model]),
                    f"stage5 {model} electrode potential sign/offset is inconsistent",
                    errors,
                )
    if len(expected_models) == 1:
        only_model = next(iter(expected_models))
        scalar = _finite_float(
            value.get("electrode_potential_V"),
            "stage5 scalar electrode potential",
            errors,
        )
        if scalar is not None:
            _require(
                _close(scalar, expected_potentials[only_model]),
                "stage5 scalar electrode potential mismatch",
                errors,
            )
        _require(
            value.get("electrode_potential_scalar_model") == only_model,
            "stage5 scalar model mismatch",
            errors,
        )
    else:
        _require(
            value.get("electrode_potential_V") is None
            and value.get("electrode_potential_scalar_model") is None,
            "stage5 must not choose a primary model when thermal_model=both",
            errors,
        )


def validate_tag(results_root: Path, tag: str, direction: str) -> Dict[str, Any]:
    paths = {
        "stage3": results_root / "stage3" / direction / "json" / f"{tag}.fixed_geometry_{direction}.json",
        "stage4": results_root / "stage4" / direction / "json" / f"{tag}.adiabatic_{direction}.json",
        "stage5": results_root / "stage5" / direction / "json" / f"{tag}.direct_solution_{direction}.json",
    }
    errors: List[str] = []
    loaded: Dict[str, Dict[str, Any]] = {}
    for label, path in paths.items():
        if not path.is_file():
            errors.append(f"missing {label}: {path}")
            continue
        value = _safe_load(path, label, errors)
        if value is not None:
            loaded[label] = value

    frontier_paths: Dict[str, Path] = {}
    for label in ("stage3", "stage4", "stage5"):
        value = loaded.get(label)
        if value is None:
            continue
        path = _absolute_file_reference(
            value,
            path_field="input_frontier_json",
            sha_field="input_frontier_json_sha256",
            label=label,
            errors=errors,
        )
        if path is not None:
            frontier_paths[label] = path

    frontier: Optional[Dict[str, Any]] = None
    if frontier_paths:
        canonical = {str(path.resolve()) for path in frontier_paths.values()}
        _require(len(canonical) == 1, "stage3/4/5 do not reference the same stage2 JSON", errors)
        frontier_path = next(iter(frontier_paths.values()))
        if frontier_path.is_file():
            frontier = _safe_load(frontier_path, "stage2 upstream", errors)
            if frontier is not None:
                _require(frontier.get("stage") == "stage2_frontier_screen_q", "upstream is not stage2", errors)
                _require(frontier.get("status") == "success", "stage2 upstream is not successful", errors)
                _require(frontier.get("tag") == tag, "stage2 upstream tag mismatch", errors)

    if "stage3" in loaded:
        try:
            _validate_stage3(loaded["stage3"], frontier, tag=tag, direction=direction, errors=errors)
        except Exception as exc:  # validation must report corrupt artifacts, never crash
            errors.append(f"invalid stage3 contract: {type(exc).__name__}: {exc}")
    if "stage4" in loaded:
        try:
            _validate_stage4(loaded["stage4"], frontier, tag=tag, direction=direction, errors=errors)
        except Exception as exc:
            errors.append(f"invalid stage4 contract: {type(exc).__name__}: {exc}")
    if "stage5" in loaded:
        try:
            _validate_stage5(
                loaded["stage5"],
                frontier=frontier,
                stage4=loaded.get("stage4"),
                stage4_path=paths["stage4"],
                tag=tag,
                direction=direction,
                errors=errors,
            )
        except Exception as exc:
            errors.append(f"invalid stage5 contract: {type(exc).__name__}: {exc}")

    return {
        "schema_version": 2,
        "tag": tag,
        "direction": direction,
        "status": "valid" if not errors else "invalid",
        "paths": {key: str(value.resolve()) for key, value in paths.items()},
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate schema-v2 redox artifacts")
    parser.add_argument(
        "--results-root",
        default=str(SCRIPT_DIR.parent / "results_v2"),
        help="Directory containing stage3/, stage4/, and stage5/",
    )
    parser.add_argument("--tag", required=True)
    parser.add_argument("--direction", choices=["reduction", "oxidation"], required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = validate_tag(Path(args.results_root), args.tag, args.direction)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["status"] == "valid" else 1)


if __name__ == "__main__":
    main()
