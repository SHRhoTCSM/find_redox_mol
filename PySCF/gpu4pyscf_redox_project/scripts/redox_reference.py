#!/usr/bin/env python3
"""Strict thermal/reference profile loading and potential calibration.

The same required profile supplies temperature, pressure, raw-RRHO/qRRHO
provenance, and (for solution assemblies) an absolute reference-electrode
calibration.  A gas-phase terminal consumes the thermal provenance but must not
apply the electrode offset.  No numerical reference value, sign, or solvent
applicability is inferred by the code.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


REFERENCE_PROFILE_SCHEMA_VERSION = "redox-reference-electrode-profile-v1"
CALIBRATION_MODE = "absolute_reference_electrode_potential"
POTENTIAL_ZERO = "electron_at_rest_in_vacuum"
EQUATION_ID = "target_minus_reference_delta_g_to_vs_reference_v1"

_TOP_LEVEL_KEYS = {
    "schema_version",
    "profile_id",
    "calibration_mode",
    "electron_count",
    "reference_electrode",
    "applicability",
    "thermal_qrrho",
    "provenance",
}
_REFERENCE_KEYS = {"label", "absolute_potential_V", "potential_zero"}
_APPLICABILITY_COMMON_KEYS = {
    "phase",
    "temperature_K",
    "pressure_Pa",
    "solvent_models",
    "solvent_identity",
    "electrolyte_context",
    "standard_state",
}
_PCM_APPLICABILITY_KEYS = {
    "pcm_method",
    "pcm_eps",
    "pcm_lebedev_order",
    "cavity_definition",
}
_SMD_APPLICABILITY_KEYS = {
    "smd_solvent_name",
    "smd_descriptors",
    "smd_lebedev_order",
    "cavity_definition",
}
_APPLICABILITY_KEYS = (
    _APPLICABILITY_COMMON_KEYS
    | _PCM_APPLICABILITY_KEYS
    | _SMD_APPLICABILITY_KEYS
)
_THERMAL_QRRHO_KEYS = {
    "variant",
    "reference_frequency_cm1",
    "alpha",
    "numerical_frequency_cutoff_cm1",
    "frequency_scale_factor",
    "rotor_inertia",
    "source_status",
    "source_citation",
    "source_locator",
}
_PROVENANCE_REQUIRED_KEYS = {"citation", "locator", "value_origin"}
_PROVENANCE_ALLOWED_KEYS = _PROVENANCE_REQUIRED_KEYS | {"notes"}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is forbidden: {value}")


def _object_without_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _require_exact_keys(
    value: Any,
    *,
    label: str,
    required: set[str],
    allowed: set[str] | None = None,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    accepted = required if allowed is None else allowed
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - accepted)
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{label} contains unknown fields: {unknown}")
    return value


def _require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _require_sourced_string(value: Any, label: str) -> str:
    result = _require_nonempty_string(value, label)
    if "INVALID_TEMPLATE" in result.upper():
        raise ValueError(f"{label} still contains an INVALID_TEMPLATE placeholder")
    return result


def _require_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def validate_reference_profile(
    value: Any,
    *,
    temperature_K: float | None = None,
    pressure_Pa: float | None = None,
    phase: str | None = None,
    solvent_model: str | None = None,
    pcm_method: str | None = None,
    pcm_eps: float | None = None,
    pcm_lebedev_order: int | None = None,
    smd_solvent_name: str | None = None,
    smd_descriptors: Sequence[float] | None = None,
    smd_lebedev_order: int | None = None,
) -> Dict[str, Any]:
    """Validate and normalize a reference-electrode profile.

    Compatibility checks are performed when the stage phase, temperature and
    solvent model are supplied. Exact temperature matching is intentional: a
    profile for another thermodynamic state must be a different, explicitly
    sourced input rather than a silent extrapolation. ``phase='gas'`` is the
    thermal-provenance-only mode: solution applicability is still validated as
    sourced profile data, but is not matched to a gas Hamiltonian and the
    caller must not apply electrode calibration.
    """

    profile = _require_exact_keys(
        value,
        label="reference profile",
        required=_TOP_LEVEL_KEYS,
    )
    if profile.get("schema_version") != REFERENCE_PROFILE_SCHEMA_VERSION:
        raise ValueError(
            "reference profile schema_version must be "
            f"{REFERENCE_PROFILE_SCHEMA_VERSION!r}"
        )
    profile_id = _require_sourced_string(profile.get("profile_id"), "profile_id")
    if profile.get("calibration_mode") != CALIBRATION_MODE:
        raise ValueError(
            f"calibration_mode must be {CALIBRATION_MODE!r}; computed-cycle and "
            "free-form offset modes are not implemented in this direct lane"
        )
    electron_count_raw = profile.get("electron_count")
    if isinstance(electron_count_raw, bool) or not isinstance(electron_count_raw, int):
        raise ValueError("electron_count must be the integer 1")
    if electron_count_raw != 1:
        raise ValueError("Only one-electron stage-5 transitions are supported")

    reference = _require_exact_keys(
        profile.get("reference_electrode"),
        label="reference_electrode",
        required=_REFERENCE_KEYS,
    )
    reference_label = _require_sourced_string(
        reference.get("label"), "reference_electrode.label"
    )
    absolute_potential = _require_finite_number(
        reference.get("absolute_potential_V"),
        "reference_electrode.absolute_potential_V",
    )
    if reference.get("potential_zero") != POTENTIAL_ZERO:
        raise ValueError(
            f"reference_electrode.potential_zero must be {POTENTIAL_ZERO!r}"
        )

    raw_applicability = profile.get("applicability")
    if not isinstance(raw_applicability, Mapping):
        raise ValueError("applicability must be a JSON object")
    raw_models = raw_applicability.get("solvent_models")
    if raw_models == ["pcm"]:
        model_required_keys = _PCM_APPLICABILITY_KEYS
    elif raw_models == ["smd"]:
        model_required_keys = _SMD_APPLICABILITY_KEYS
    else:
        raise ValueError(
            "applicability.solvent_models must be exactly ['pcm'] or ['smd']"
        )
    applicability = _require_exact_keys(
        raw_applicability,
        label="applicability",
        required=_APPLICABILITY_COMMON_KEYS | model_required_keys,
        allowed=_APPLICABILITY_COMMON_KEYS | model_required_keys,
    )
    if applicability.get("phase") != "implicit_solution":
        raise ValueError("applicability.phase must be 'implicit_solution'")
    profile_temperature = _require_finite_number(
        applicability.get("temperature_K"), "applicability.temperature_K"
    )
    if profile_temperature <= 0.0:
        raise ValueError("applicability.temperature_K must be positive")
    profile_pressure = _require_finite_number(
        applicability.get("pressure_Pa"), "applicability.pressure_Pa"
    )
    if profile_pressure <= 0.0:
        raise ValueError("applicability.pressure_Pa must be positive")
    raw_solvent_models = list(raw_models)
    solvent_identity = _require_sourced_string(
        applicability.get("solvent_identity"), "applicability.solvent_identity"
    )
    electrolyte_context = _require_sourced_string(
        applicability.get("electrolyte_context"), "applicability.electrolyte_context"
    )
    normalized_model_fields: Dict[str, Any]
    if raw_solvent_models == ["pcm"]:
        profile_pcm_method = _require_sourced_string(
            applicability.get("pcm_method"), "applicability.pcm_method"
        )
        profile_pcm_eps = _require_finite_number(
            applicability.get("pcm_eps"), "applicability.pcm_eps"
        )
        if profile_pcm_eps <= 0.0:
            raise ValueError("applicability.pcm_eps must be positive")
        raw_lebedev = applicability.get("pcm_lebedev_order")
        if isinstance(raw_lebedev, bool) or not isinstance(raw_lebedev, int):
            raise ValueError(
                "applicability.pcm_lebedev_order must be a positive integer"
            )
        if raw_lebedev <= 0:
            raise ValueError("applicability.pcm_lebedev_order must be positive")
        normalized_model_fields = {
            "pcm_method": profile_pcm_method,
            "pcm_eps": profile_pcm_eps,
            "pcm_lebedev_order": raw_lebedev,
        }
    else:
        profile_smd_name = _require_sourced_string(
            applicability.get("smd_solvent_name"),
            "applicability.smd_solvent_name",
        )
        raw_descriptors = applicability.get("smd_descriptors")
        if (
            not isinstance(raw_descriptors, Sequence)
            or isinstance(raw_descriptors, (str, bytes))
            or len(raw_descriptors) != 8
        ):
            raise ValueError("applicability.smd_descriptors must contain 8 numbers")
        profile_smd_descriptors = [
            _require_finite_number(value, f"applicability.smd_descriptors[{index}]")
            for index, value in enumerate(raw_descriptors)
        ]
        raw_lebedev = applicability.get("smd_lebedev_order")
        if isinstance(raw_lebedev, bool) or not isinstance(raw_lebedev, int):
            raise ValueError(
                "applicability.smd_lebedev_order must be a positive integer"
            )
        if raw_lebedev <= 0:
            raise ValueError("applicability.smd_lebedev_order must be positive")
        normalized_model_fields = {
            "smd_solvent_name": profile_smd_name,
            "smd_descriptors": profile_smd_descriptors,
            "smd_lebedev_order": raw_lebedev,
        }
    cavity_definition = _require_sourced_string(
        applicability.get("cavity_definition"), "applicability.cavity_definition"
    )
    if applicability.get("standard_state") != "1_mol_L":
        raise ValueError("applicability.standard_state must be '1_mol_L'")

    provenance = _require_exact_keys(
        profile.get("provenance"),
        label="provenance",
        required=_PROVENANCE_REQUIRED_KEYS,
        allowed=_PROVENANCE_ALLOWED_KEYS,
    )
    normalized_provenance = {
        field: _require_sourced_string(provenance.get(field), f"provenance.{field}")
        for field in sorted(_PROVENANCE_REQUIRED_KEYS)
    }
    if "notes" in provenance:
        normalized_provenance["notes"] = _require_sourced_string(
            provenance.get("notes"), "provenance.notes"
        )

    if temperature_K is not None:
        requested_temperature = _require_finite_number(
            temperature_K, "stage temperature_K"
        )
        if not math.isclose(
            requested_temperature,
            profile_temperature,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        ):
            raise ValueError(
                "Reference profile temperature does not match stage 5: "
                f"{profile_temperature} K != {requested_temperature} K"
            )
    if pressure_Pa is not None:
        requested_pressure = _require_finite_number(pressure_Pa, "stage pressure_Pa")
        if not math.isclose(
            requested_pressure, profile_pressure, rel_tol=0.0, abs_tol=1.0e-6
        ):
            raise ValueError(
                "Reference profile pressure does not match stage 5: "
                f"{profile_pressure} Pa != {requested_pressure} Pa"
            )
    requested_phase = None if phase is None else str(phase).strip().lower()
    if requested_phase not in {None, "gas", "implicit_solution"}:
        raise ValueError("stage phase must be 'gas' or 'implicit_solution'")
    calibration_applicability_required = (
        requested_phase == "implicit_solution"
        or (requested_phase is None and solvent_model is not None)
    )
    if calibration_applicability_required:
        normalized_requested_model = (
            None if solvent_model is None else str(solvent_model).strip().lower()
        )
        if normalized_requested_model not in {"pcm", "smd"}:
            raise ValueError(
                "solution profile validation requires solvent_model='pcm' or 'smd'"
            )
        if normalized_requested_model == "pcm" and any(
            field is None
            for field in (pcm_method, pcm_eps, pcm_lebedev_order)
        ):
            raise ValueError(
                "solution PCM profile validation requires method, epsilon, and "
                "Lebedev order"
            )
        if normalized_requested_model == "smd" and any(
            field is None
            for field in (smd_solvent_name, smd_descriptors, smd_lebedev_order)
        ):
            raise ValueError(
                "solution SMD profile validation requires solvent name, all eight "
                "descriptors, and Lebedev order"
            )
    if (
        calibration_applicability_required
        and solvent_model is not None
        and str(solvent_model).lower() not in raw_solvent_models
    ):
        raise ValueError(
            f"Reference profile does not allow solvent_model={solvent_model!r}; "
            f"allowed={raw_solvent_models}"
        )
    if (
        calibration_applicability_required
        and raw_solvent_models == ["pcm"]
        and pcm_method is not None
        and str(pcm_method) != normalized_model_fields["pcm_method"]
    ):
        raise ValueError(
            "Reference profile PCM method does not match stage 5: "
            f"{normalized_model_fields['pcm_method']!r} != {str(pcm_method)!r}"
        )
    if (
        calibration_applicability_required
        and raw_solvent_models == ["pcm"]
        and pcm_eps is not None
    ):
        requested_eps = _require_finite_number(pcm_eps, "stage pcm_eps")
        if not math.isclose(
            requested_eps,
            float(normalized_model_fields["pcm_eps"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "Reference profile PCM epsilon does not match stage 5: "
                f"{normalized_model_fields['pcm_eps']} != {requested_eps}"
            )
    if (
        calibration_applicability_required
        and raw_solvent_models == ["pcm"]
        and pcm_lebedev_order is not None
    ):
        if isinstance(pcm_lebedev_order, bool) or not isinstance(pcm_lebedev_order, int):
            raise ValueError("stage pcm_lebedev_order must be an integer")
        if pcm_lebedev_order != normalized_model_fields["pcm_lebedev_order"]:
            raise ValueError(
                "Reference profile PCM Lebedev order does not match stage 5: "
                f"{normalized_model_fields['pcm_lebedev_order']} != {pcm_lebedev_order}"
            )
    if calibration_applicability_required and raw_solvent_models == ["smd"]:
        if (
            smd_solvent_name is not None
            and str(smd_solvent_name) != normalized_model_fields["smd_solvent_name"]
        ):
            raise ValueError(
                "Reference profile SMD solvent name does not match stage 5: "
                f"{normalized_model_fields['smd_solvent_name']!r} != "
                f"{str(smd_solvent_name)!r}"
            )
        if smd_descriptors is not None:
            if (
                isinstance(smd_descriptors, (str, bytes))
                or len(smd_descriptors) != 8
            ):
                raise ValueError("stage smd_descriptors must contain 8 numbers")
            requested_descriptors = [
                _require_finite_number(value, f"stage smd_descriptors[{index}]")
                for index, value in enumerate(smd_descriptors)
            ]
            if any(
                not math.isclose(left, right, rel_tol=0.0, abs_tol=1.0e-12)
                for left, right in zip(
                    requested_descriptors,
                    normalized_model_fields["smd_descriptors"],
                )
            ):
                raise ValueError(
                    "Reference profile SMD descriptors do not match stage 5"
                )
        if smd_lebedev_order is not None:
            if isinstance(smd_lebedev_order, bool) or not isinstance(
                smd_lebedev_order, int
            ):
                raise ValueError("stage smd_lebedev_order must be an integer")
            if smd_lebedev_order != normalized_model_fields["smd_lebedev_order"]:
                raise ValueError(
                    "Reference profile SMD Lebedev order does not match stage 5: "
                    f"{normalized_model_fields['smd_lebedev_order']} != "
                    f"{smd_lebedev_order}"
                )

    qrrho = _require_exact_keys(
        profile.get("thermal_qrrho"),
        label="thermal_qrrho",
        required=_THERMAL_QRRHO_KEYS,
    )
    if qrrho.get("variant") != "orca6_grimme_entropy_interpolation":
        raise ValueError(
            "thermal_qrrho.variant must be "
            "'orca6_grimme_entropy_interpolation'"
        )
    expected_qrrho_numbers = {
        "alpha": 4.0,
        "numerical_frequency_cutoff_cm1": 1.0,
        "frequency_scale_factor": 1.0,
    }
    reference_frequency = _require_finite_number(
        qrrho.get("reference_frequency_cm1"),
        "thermal_qrrho.reference_frequency_cm1",
    )
    if reference_frequency not in {50.0, 100.0, 150.0}:
        raise ValueError(
            "thermal_qrrho.reference_frequency_cm1 must be one of the locked "
            "project profiles 50, 100, or 150 cm^-1"
        )
    normalized_qrrho_numbers: Dict[str, float] = {}
    for field, expected in expected_qrrho_numbers.items():
        observed = _require_finite_number(qrrho.get(field), f"thermal_qrrho.{field}")
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(
                f"thermal_qrrho.{field} must be the locked project value {expected}; "
                f"observed {observed}"
            )
        normalized_qrrho_numbers[field] = observed
    if qrrho.get("rotor_inertia") != "state_isotropic_trace_principal_moments_over_3":
        raise ValueError(
            "thermal_qrrho.rotor_inertia must be "
            "'state_isotropic_trace_principal_moments_over_3'; a fixed/manual "
            "rotor inertia is forbidden"
        )
    source_status = qrrho.get("source_status")
    if source_status not in {
        "paper_inferred_not_explicit",
        "project_qrrho",
        "project_sensitivity",
    }:
        raise ValueError(
            "thermal_qrrho.source_status must be 'paper_inferred_not_explicit', "
            "'project_qrrho', or 'project_sensitivity'"
        )
    if source_status in {"paper_inferred_not_explicit", "project_qrrho"} and reference_frequency != 100.0:
        raise ValueError(
            "The base qRRHO profile must use reference_frequency_cm1=100; "
            "50/150 cm^-1 require source_status='project_sensitivity'"
        )
    qrrho_source_citation = _require_nonempty_string(
        qrrho.get("source_citation"), "thermal_qrrho.source_citation"
    )
    qrrho_source_locator = _require_nonempty_string(
        qrrho.get("source_locator"), "thermal_qrrho.source_locator"
    )

    return {
        "schema_version": REFERENCE_PROFILE_SCHEMA_VERSION,
        "profile_id": profile_id,
        "calibration_mode": CALIBRATION_MODE,
        "electron_count": 1,
        "reference_electrode": {
            "label": reference_label,
            "absolute_potential_V": absolute_potential,
            "potential_zero": POTENTIAL_ZERO,
        },
        "applicability": {
            "phase": "implicit_solution",
            "temperature_K": profile_temperature,
            "pressure_Pa": profile_pressure,
            "solvent_models": list(raw_solvent_models),
            "solvent_identity": solvent_identity,
            "electrolyte_context": electrolyte_context,
            **normalized_model_fields,
            "cavity_definition": cavity_definition,
            "standard_state": "1_mol_L",
        },
        "thermal_qrrho": {
            "variant": "orca6_grimme_entropy_interpolation",
            "reference_frequency_cm1": reference_frequency,
            **normalized_qrrho_numbers,
            "rotor_inertia": "state_isotropic_trace_principal_moments_over_3",
            "source_status": source_status,
            "source_citation": qrrho_source_citation,
            "source_locator": qrrho_source_locator,
        },
        "provenance": normalized_provenance,
    }


def load_reference_profile(
    path: str | Path,
    *,
    temperature_K: float | None = None,
    pressure_Pa: float | None = None,
    phase: str | None = None,
    solvent_model: str | None = None,
    pcm_method: str | None = None,
    pcm_eps: float | None = None,
    pcm_lebedev_order: int | None = None,
    smd_solvent_name: str | None = None,
    smd_descriptors: Sequence[float] | None = None,
    smd_lebedev_order: int | None = None,
) -> Dict[str, Any]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"Reference profile JSON does not exist: {source}")
    try:
        with source.open("r", encoding="utf-8") as handle:
            raw = json.load(
                handle,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid reference profile JSON {source}: {exc}") from exc
    return validate_reference_profile(
        raw,
        temperature_K=temperature_K,
        pressure_Pa=pressure_Pa,
        phase=phase,
        solvent_model=solvent_model,
        pcm_method=pcm_method,
        pcm_eps=pcm_eps,
        pcm_lebedev_order=pcm_lebedev_order,
        smd_solvent_name=smd_solvent_name,
        smd_descriptors=smd_descriptors,
        smd_lebedev_order=smd_lebedev_order,
    )


def reference_profile_signature(profile: Mapping[str, Any]) -> str:
    normalized = validate_reference_profile(profile)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def calibrate_reaction_delta_g(
    reaction_delta_g_eV_by_model: Mapping[str, Any],
    *,
    direction: str,
    profile: Mapping[str, Any],
) -> Dict[str, Any]:
    """Convert target-minus-reference molecular Delta-G values to V vs reference.

    For the one-electron states used by this pipeline:

    reduction: E(vs ref) = -DeltaG/n - E_abs(reference)
    oxidation: E(vs ref) = +DeltaG/n - E_abs(reference)

    DeltaG is in eV per redox event, so division by electron count yields V.
    """

    normalized = validate_reference_profile(profile)
    if direction not in {"reduction", "oxidation"}:
        raise ValueError("direction must be reduction or oxidation")
    if (
        not isinstance(reaction_delta_g_eV_by_model, Mapping)
        or not reaction_delta_g_eV_by_model
    ):
        raise ValueError("reaction_delta_g_eV_by_model must be a non-empty object")
    electron_count = int(normalized["electron_count"])
    multiplier = -1.0 if direction == "reduction" else 1.0
    reference_absolute = float(
        normalized["reference_electrode"]["absolute_potential_V"]
    )
    candidate_absolute: Dict[str, float] = {}
    relative: Dict[str, float] = {}
    for model, raw_delta_g in reaction_delta_g_eV_by_model.items():
        model_name = _require_nonempty_string(model, "thermal model key")
        delta_g = _require_finite_number(
            raw_delta_g, f"reaction_delta_g[{model_name}]"
        )
        absolute_value = multiplier * delta_g / electron_count
        relative_value = absolute_value - reference_absolute
        if not math.isfinite(absolute_value) or not math.isfinite(relative_value):
            raise ValueError(f"Non-finite calibrated potential for {model_name}")
        candidate_absolute[model_name] = float(absolute_value)
        relative[model_name] = float(relative_value)
    return {
        "equation_id": EQUATION_ID,
        "reaction_definition": "target_minus_reference",
        "direction": direction,
        "direction_multiplier": multiplier,
        "electron_count": electron_count,
        "equation": (
            "E_vs_reference_V = direction_multiplier * "
            "reaction_delta_g_eV / electron_count - "
            "absolute_reference_potential_V"
        ),
        "reference_profile_id": normalized["profile_id"],
        "reference_electrode_label": normalized["reference_electrode"]["label"],
        "absolute_reference_potential_V": reference_absolute,
        "potential_zero": POTENTIAL_ZERO,
        "candidate_absolute_potential_V_by_model": candidate_absolute,
        "electrode_potential_V_by_model": relative,
    }
